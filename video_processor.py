"""
Video Processor module.
Burns subtitles into video or adds subtitle track using FFmpeg.
"""

import os
import platform
import subprocess
import re
from config import FFMPEG_PATH, FONTS_DIR, SUBTITLE_FONT_OVERRIDE, SUBTITLE_STYLE, OUTPUT_DIR
from languages import LANGUAGE_SCRIPT

# Font per script and OS. Each name is a font that ships with that OS (or
# with the common Noto packages on Linux), so non-Latin subtitles render as
# text instead of empty boxes. libass still falls back per glyph when it can.
_FONTS: dict[str, dict[str, str]] = {
    "Windows": {
        "default": "Segoe UI", "kana_or_han": "Yu Gothic UI", "han": "Microsoft YaHei",
        "hangul": "Malgun Gothic", "thai": "Leelawadee UI", "devanagari": "Nirmala UI",
        "tamil": "Nirmala UI", "kannada": "Nirmala UI", "bengali": "Nirmala UI",
    },
    "Darwin": {
        "default": "Helvetica Neue", "arabic": "Geeza Pro", "hebrew": "Arial Hebrew",
        "kana_or_han": "Hiragino Sans", "han": "PingFang SC", "hangul": "Apple SD Gothic Neo",
        "thai": "Thonburi", "devanagari": "Kohinoor Devanagari", "tamil": "Tamil Sangam MN",
        "kannada": "Kannada Sangam MN", "bengali": "Kohinoor Bangla", "armenian": "Mshtakan",
        "georgian": "Helvetica Neue",
    },
    "Linux": {
        "default": "Noto Sans", "arabic": "Noto Sans Arabic", "hebrew": "Noto Sans Hebrew",
        "kana_or_han": "Noto Sans CJK JP", "han": "Noto Sans CJK SC", "hangul": "Noto Sans CJK KR",
        "thai": "Noto Sans Thai", "devanagari": "Noto Sans Devanagari", "tamil": "Noto Sans Tamil",
        "kannada": "Noto Sans Kannada", "bengali": "Noto Sans Bengali", "armenian": "Noto Sans Armenian",
        "georgian": "Noto Sans Georgian",
    },
}


def font_for(language: str | None, system: str | None = None) -> str:
    """Pick a font that can draw `language` on this OS (SUBTITLE_FONT wins)."""
    if SUBTITLE_FONT_OVERRIDE:
        return SUBTITLE_FONT_OVERRIDE
    fonts = _FONTS.get(system or platform.system(), _FONTS["Linux"])
    script = LANGUAGE_SCRIPT.get(language or "", "default")
    return fonts.get(script, fonts["default"])


def _build_style_string(language: str | None = None) -> str:
    """Build the ASS force_style string from config, with a font for `language`."""
    style = dict(SUBTITLE_STYLE, FontName=font_for(language))
    return ",".join(f"{k}={v}" for k, v in style.items())


def _escape_path_for_filter(path: str) -> str:
    """
    Escape a file path for use in FFmpeg filter strings.
    FFmpeg filters need forward slashes and special character escaping.
    """
    # Convert backslashes to forward slashes
    escaped = path.replace("\\", "/")
    # Escape colons (except drive letter)
    if len(escaped) > 1 and escaped[1] == ":":
        # Keep drive letter colon, escape others
        escaped = escaped[0] + "\\:" + escaped[2:].replace(":", "\\:")
    # Escape single quotes
    escaped = escaped.replace("'", "\\'")
    return escaped


def burn_subtitles(
    video_path: str,
    srt_path: str,
    output_path: str = None,
    progress_callback=None,
    language: str | None = None,
    duration: float | None = None,
) -> str:
    """
    Burn subtitles (hardsub) into the video using FFmpeg's subtitles filter.
    
    Args:
        video_path: Path to the input video file.
        srt_path: Path to the SRT subtitle file.
        output_path: Optional output path. Auto-generated if None.
        progress_callback: Optional callback(message, progress_fraction).
        language: Subtitle language code, used to pick a font that has its glyphs.
        duration: Video length in seconds, for a real progress bar.
        
    Returns:
        Path to the output video with burned-in subtitles.
    """
    if output_path is None:
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(OUTPUT_DIR, f"{base_name}_subtitled.mp4")
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Escape SRT path for FFmpeg filter
    srt_escaped = _escape_path_for_filter(srt_path)
    style_string = _build_style_string(language)
    
    # Build FFmpeg command. Fonts dropped into fonts/ are used first.
    subtitle_filter = f"subtitles='{srt_escaped}'"
    if os.path.isdir(FONTS_DIR) and any(f.lower().endswith((".ttf", ".otf", ".ttc")) for f in os.listdir(FONTS_DIR)):
        subtitle_filter += f":fontsdir='{_escape_path_for_filter(FONTS_DIR)}'"
    subtitle_filter += f":force_style='{style_string}'"
    
    cmd = [
        FFMPEG_PATH,
        "-y",                          # Overwrite output
        "-i", video_path,              # Input video
        "-vf", subtitle_filter,        # Subtitle filter
        "-c:v", "libx264",             # H.264 video codec
        "-crf", "23",                  # Quality (lower = better, 23 is default)
        "-preset", "medium",           # Encoding speed/quality tradeoff
        "-c:a", "copy",                # Copy audio without re-encoding
        output_path
    ]
    
    if progress_callback:
        progress_callback("Burning subtitles into video...", 0.1)
    
    try:
        # Run FFmpeg and capture progress
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            # FFmpeg writes UTF-8; the Windows default code page would crash
            # on non-English file names.
            encoding="utf-8",
            errors="replace",
        )
        
        stderr_output = []
        
        # Read stderr for progress updates
        for line in process.stderr:
            stderr_output.append(line)
            
            # Parse FFmpeg progress from stderr
            if progress_callback and "time=" in line:
                time_match = re.search(r"time=(\d{2}):(\d{2}):(\d{2})", line)
                if time_match:
                    h, m, s = map(int, time_match.groups())
                    current_time = h * 3600 + m * 60 + s
                    fraction = min(current_time / duration, 0.99) if duration else 0.5
                    progress_callback(
                        f"Processing... {h:02d}:{m:02d}:{s:02d} encoded",
                        0.1 + 0.9 * fraction
                    )
        
        process.wait()
        
        if process.returncode != 0:
            error_text = "".join(stderr_output[-20:])  # Last 20 lines
            raise RuntimeError(f"FFmpeg failed:\n{error_text}")
        
    except FileNotFoundError:
        raise RuntimeError(
            "FFmpeg not found! Install FFmpeg (see README), or put the ffmpeg and ffprobe "
            "programs in the 'ffmpeg_bin' folder next to app.py."
        )
    
    if not os.path.exists(output_path):
        raise RuntimeError("FFmpeg produced no output file.")
    
    if progress_callback:
        progress_callback("Subtitles burned into video successfully!", 1.0)
    
    return output_path


def add_subtitle_track(
    video_path: str,
    srt_path: str,
    output_path: str = None,
    language: str = "eng"
) -> str:
    """
    Add SRT as a soft subtitle track (can be toggled on/off in players).
    
    Args:
        video_path: Path to the input video.
        srt_path: Path to the SRT file.
        output_path: Optional output path.
        language: ISO 639-2 language code for the subtitle track.
        
    Returns:
        Path to the output video with subtitle track.
    """
    if output_path is None:
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        ext = os.path.splitext(video_path)[1] or ".mp4"
        output_path = os.path.join(OUTPUT_DIR, f"{base_name}_softsub{ext}")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Determine subtitle codec based on container
    ext = os.path.splitext(output_path)[1].lower()
    sub_codec = "mov_text" if ext == ".mp4" else "srt"
    
    cmd = [
        FFMPEG_PATH,
        "-y",
        "-i", video_path,
        "-i", srt_path,
        "-map", "0:v",          # Video from first input
        "-map", "0:a",          # Audio from first input
        "-map", "1",            # Subtitles from second input
        "-c", "copy",           # Copy all streams
        "-c:s", sub_codec,      # Subtitle codec
        "-metadata:s:s:0", f"language={language}",
        output_path
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"FFmpeg softsub failed: {e.stderr}")
    
    return output_path
