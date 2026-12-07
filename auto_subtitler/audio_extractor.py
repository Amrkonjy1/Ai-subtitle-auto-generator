"""
Audio Extractor module.
Extracts audio from video files using FFmpeg and splits into chunks
for Groq Whisper API (25MB file size limit).
"""

import os
import subprocess
import json
import math
from dataclasses import dataclass
from .config import FFMPEG_PATH, FFPROBE_PATH, TEMP_DIR, MAX_AUDIO_CHUNK_SIZE_MB, CHUNK_DURATION_MINUTES


@dataclass(frozen=True)
class AudioChunk:
    """
    One slice of the extracted audio.

    `start` is the real position of the slice in the source video. Carrying it
    with the file (instead of recomputing `index * chunk_length` later) means a
    missing or shorter chunk can never shift the timestamps of later chunks.
    """
    path: str
    start: float  # seconds from the start of the video


def get_video_duration(video_path: str) -> float:
    """Get the duration of a video file in seconds using ffprobe."""
    cmd = [
        FFPROBE_PATH,
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        video_path
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
        info = json.loads(result.stdout)
        return float(info["format"]["duration"])
    except FileNotFoundError as e:
        raise RuntimeError("ffprobe was not found. See the README for how to install FFmpeg.") from e
    except (subprocess.CalledProcessError, KeyError, ValueError) as e:
        raise RuntimeError(f"Failed to get video duration: {e}")


def get_video_size(video_path: str) -> tuple[int, int]:
    """
    Width and height of the video as it is displayed.

    Phone videos are often stored landscape with a rotation flag; FFmpeg
    applies the rotation before the subtitles filter, so the displayed size
    is what decides how much text fits on a line.
    """
    cmd = [
        FFPROBE_PATH, "-v", "quiet", "-print_format", "json",
        "-select_streams", "v:0", "-show_streams", video_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
        stream = json.loads(result.stdout)["streams"][0]
        width, height = int(stream["width"]), int(stream["height"])
    except FileNotFoundError as e:
        raise RuntimeError("ffprobe was not found. See the README for how to install FFmpeg.") from e
    except (subprocess.CalledProcessError, KeyError, IndexError, ValueError) as e:
        raise RuntimeError(f"Failed to read the video size: {e}") from e

    rotation = 0.0
    try:
        rotation = float((stream.get("tags") or {}).get("rotate", 0) or 0)
    except ValueError:
        pass
    for side in stream.get("side_data_list") or []:
        if "rotation" in side:
            try:
                rotation = float(side["rotation"])
            except (TypeError, ValueError):
                pass
    if round(abs(rotation)) % 180 == 90:
        width, height = height, width
    return width, height


def extract_full_audio(video_path: str, output_path: str = None, work_dir: str = TEMP_DIR) -> str:
    """
    Extract audio from video as 16kHz mono WAV (optimal for Whisper).
    
    Args:
        video_path: Path to the input video file.
        output_path: Optional path for the output WAV. Auto-generated if None.
        
    Returns:
        Path to the extracted WAV file.
    """
    if output_path is None:
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(work_dir, f"{base_name}_audio.wav")
    
    cmd = [
        FFMPEG_PATH,
        "-y",                    # Overwrite output
        "-i", video_path,        # Input video
        "-vn",                   # Disable video
        "-acodec", "pcm_s16le",  # WAV PCM format
        "-ar", "16000",          # 16kHz sample rate (Whisper optimal)
        "-ac", "1",              # Mono channel
        output_path
    ]
    
    try:
        subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    except FileNotFoundError as e:
        raise RuntimeError("FFmpeg was not found. See the README for how to install it.") from e
    except subprocess.CalledProcessError as e:
        if "does not contain any stream" in (e.stderr or "") or "matches no streams" in (e.stderr or ""):
            raise RuntimeError("This video has no audio track, so there is nothing to transcribe.") from e
        raise RuntimeError(f"FFmpeg audio extraction failed: {e.stderr}")
    
    if not os.path.exists(output_path):
        raise RuntimeError("Audio extraction produced no output file.")
    
    return output_path


def split_audio_into_chunks(audio_path: str, chunk_duration_sec: int = None) -> list[AudioChunk]:
    """
    Split a WAV audio file into chunks that fit within Groq's size limit.
    
    For 16kHz mono 16-bit PCM WAV:
    - 1 second = 16000 samples × 2 bytes = 32,000 bytes ≈ 31.25 KB
    - 10 minutes = 18.75 MB (safely under 25MB)
    
    Args:
        audio_path: Path to the full WAV audio file.
        chunk_duration_sec: Duration of each chunk in seconds. Auto-calculated if None.
        
    Returns:
        List of AudioChunk (path + real start offset), in time order.
    """
    if chunk_duration_sec is None:
        chunk_duration_sec = CHUNK_DURATION_MINUTES * 60  # 10 minutes default
    
    # Get total audio duration
    duration = get_video_duration(audio_path)
    
    # Check if file is small enough to skip chunking
    file_size_mb = os.path.getsize(audio_path) / (1024 * 1024)
    if file_size_mb <= MAX_AUDIO_CHUNK_SIZE_MB:
        return [AudioChunk(path=audio_path, start=0.0)]
    
    # Calculate number of chunks needed
    num_chunks = math.ceil(duration / chunk_duration_sec)
    chunk_paths = []
    
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    
    for i in range(num_chunks):
        start_time = i * chunk_duration_sec
        chunk_path = os.path.join(os.path.dirname(audio_path), f"{base_name}_chunk_{i:03d}.wav")
        
        cmd = [
            FFMPEG_PATH,
            "-y",
            "-i", audio_path,
            "-ss", str(start_time),
            "-t", str(chunk_duration_sec),
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            chunk_path
        ]
        
        try:
            subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
        except subprocess.CalledProcessError as e:
            # Fail loudly: skipping a chunk would silently drop up to
            # `chunk_duration_sec` of subtitles from the middle of the video.
            raise RuntimeError(
                f"FFmpeg failed to cut audio chunk {i + 1}/{num_chunks}: {e.stderr}"
            ) from e

        # A trailing chunk can be header-only (44 bytes) when the duration is
        # an exact multiple of the chunk length. That one is safe to skip.
        if os.path.exists(chunk_path) and os.path.getsize(chunk_path) > 44:
            chunk_paths.append(AudioChunk(path=chunk_path, start=float(start_time)))
    
    if not chunk_paths:
        raise RuntimeError("Audio chunking produced no valid chunks.")
    
    return chunk_paths


def extract_and_chunk(video_path: str, progress_callback=None, work_dir: str = TEMP_DIR) -> tuple[list[AudioChunk], float]:
    """
    Full extraction pipeline: extract audio from video and split into chunks.
    
    Args:
        video_path: Path to the input video file.
        progress_callback: Optional callback(message, progress_fraction) for UI updates.
        work_dir: Folder for the extracted audio (one per run, see jobs.py).
        
    Returns:
        Tuple of (list of AudioChunk, total duration in seconds).
    """
    if progress_callback:
        progress_callback("Getting video information...", 0.0)
    
    duration = get_video_duration(video_path)
    
    if progress_callback:
        progress_callback(f"Extracting audio ({duration:.0f}s video)...", 0.1)
    
    audio_path = extract_full_audio(video_path, work_dir=work_dir)
    
    if progress_callback:
        progress_callback("Splitting audio into chunks...", 0.5)
    
    chunks = split_audio_into_chunks(audio_path)
    
    if progress_callback:
        progress_callback(f"Audio ready: {len(chunks)} chunk(s)", 1.0)
    
    return chunks, duration
