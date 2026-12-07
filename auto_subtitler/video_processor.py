"""
Video Processor module.
Burns subtitles into video or adds subtitle track using FFmpeg.
"""

import os
import platform
import subprocess
import re
from dataclasses import asdict, dataclass
from .config import FFMPEG_PATH, FONTS_DIR, SUBTITLE_FONT_OVERRIDE, SUBTITLE_STYLE, OUTPUT_DIR
from .languages import LANGUAGE_SCRIPT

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


# --- Layout: how big the text is and how much fits on a line -----------------
#
# FFmpeg renders SRT through libass with a virtual canvas 384x288 units
# (PlayResX x PlayResY). Font size is in those units and scales with the
# video HEIGHT, but the room for text scales with the video WIDTH. A size
# that suits 16:9 is therefore huge on a 9:16 phone video: in a real test,
# 18 units became 80 px on a 720x1280 video, about 18 characters per line,
# and a 42-character subtitle wrapped onto four lines over the picture.
#
# subtitle_layout() picks a font size and a line width from the video's
# actual size, and the same numbers are used to wrap the SRT, to give the
# translator its character budget and to burn the video, so libass never has
# to re-wrap a line we already wrapped.

PLAY_RES_X = 384
PLAY_RES_Y = 288
BASE_FONT_SIZE = float(SUBTITLE_STYLE.get("FontSize", 18))
SIDE_MARGIN = 10              # libass default MarginL/MarginR, in PlayResX units
NARROW_FONT_WIDTH_SHARE = 0.06  # on narrow videos, text height = 6% of the width
AVERAGE_GLYPH_EM = 0.5        # average glyph width / font height (Latin, Arabic, Cyrillic)
MAX_LINE_CHARS = 42           # broadcast standard; never wider, even on wide videos
MIN_LINE_CHARS = 16


@dataclass(frozen=True)
class SubtitleLayout:
    max_chars_per_line: int
    font_size: float   # in PlayResY units, for force_style
    outline: float
    shadow: float
    width: int | None = None    # displayed video size this layout was made for
    height: int | None = None
    max_lines: int = 2

    @property
    def max_cue_chars(self) -> int:
        """Two lines: the most a cue can hold."""
        return self.max_lines * self.max_chars_per_line

    @property
    def orientation(self) -> str:
        if not self.width or not self.height:
            return "unknown"
        if self.width < self.height * 0.9:
            return "vertical"
        return "square" if self.width < self.height * 1.1 else "horizontal"

    def describe(self) -> str:
        """For the status line and the log."""
        size = f"{self.width}x{self.height} ({self.orientation})" if self.width else "size unknown, 16:9 assumed"
        return f"{size}: up to {self.max_lines} lines of {self.max_chars_per_line} characters, font size {self.font_size:g}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "SubtitleLayout | None":
        try:
            return cls(**data) if data else None
        except TypeError:
            return None


DEFAULT_LAYOUT = SubtitleLayout(MAX_LINE_CHARS, BASE_FONT_SIZE, 2.0, 1.0)


def subtitle_layout(width: int | None, height: int | None) -> SubtitleLayout:
    """Font size and characters per line that suit a video of this size."""
    if not width or not height:
        return DEFAULT_LAYOUT
    base_px = BASE_FONT_SIZE * height / PLAY_RES_Y
    font_px = min(base_px, NARROW_FONT_WIDTH_SHARE * width) if width < height * 1.3 else base_px
    font_px = max(font_px, 0.02 * height)  # never unreadably small
    room_px = width * (1 - 2 * SIDE_MARGIN / PLAY_RES_X)
    chars = int(room_px / (font_px * AVERAGE_GLYPH_EM))
    chars = max(MIN_LINE_CHARS, min(MAX_LINE_CHARS, chars))
    font_size = round(font_px * PLAY_RES_Y / height, 1)
    scale = font_size / BASE_FONT_SIZE
    outline = round(float(SUBTITLE_STYLE.get("Outline", 2)) * scale, 1)
    shadow = round(float(SUBTITLE_STYLE.get("Shadow", 1)) * scale, 1)
    return SubtitleLayout(chars, font_size, max(outline, 0.5), shadow, width, height)


def _build_style_string(language: str | None = None, layout: SubtitleLayout | None = None) -> str:
    """Build the ASS force_style string from config, with a font for `language`."""
    style = dict(SUBTITLE_STYLE, FontName=font_for(language))
    if layout is not None:
        style.update(
            FontSize=f"{layout.font_size:g}", Outline=f"{layout.outline:g}", Shadow=f"{layout.shadow:g}",
        )
    return ",".join(f"{k}={v}" for k, v in style.items())


RLM = "\u200f"  # RIGHT-TO-LEFT MARK


def mark_rtl_lines(srt_text: str) -> str:
    """
    Put a right-to-left mark at both ends of every subtitle text line.

    libass lays out each line with a left-to-right base direction, so the
    punctuation that ENDS an Arabic or Hebrew line ("ذهبية،", "عتيقة.") is
    drawn on the right, where the line visually starts. Seen in a real
    burn. A mark on each side makes the punctuation sit between two RTL
    characters, so it is drawn on the left where it belongs. Numbers and
    time lines are left alone; running it twice changes nothing.
    """
    out = []
    for line in srt_text.splitlines():
        stripped = line.strip(RLM)
        if not stripped.strip() or "-->" in stripped or stripped.strip().isdigit():
            out.append(stripped)
        else:
            out.append(f"{RLM}{stripped}{RLM}")
    return "\n".join(out) + ("\n" if srt_text.endswith("\n") else "")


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
    layout: SubtitleLayout | None = None,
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
        layout: Font size and outline for this video's size (subtitle_layout).
        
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
    style_string = _build_style_string(language, layout)
    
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
