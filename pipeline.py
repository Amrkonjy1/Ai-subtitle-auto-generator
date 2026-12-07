"""
Pipeline module.
Orchestrates the full auto-subtitling workflow:
  Extract audio → Transcribe → Translate → Generate SRT → Burn subtitles
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass

from audio_extractor import extract_and_chunk, cleanup_temp_files
from config import SUPPORTED_LANGUAGES, OUTPUT_DIR
from srt_generator import generate_srt, merge_short_segments, seconds_to_srt_time, srt_to_text, text_to_srt_file
from transcriber import transcribe_audio
from translator import translate_segments, UNTRANSLATED_FLAG
from video_processor import burn_subtitles

REVIEW_HEADERS = ["#", "Time", "Original", "Subtitle", "Warnings"]


@dataclass
class TranscriptionResult:
    """Everything phase 1 produces for the review step."""
    srt_content: str
    detected_lang: str
    srt_path: str
    source_srt_path: str | None  # original-language SRT, when translated
    segments: list
    untranslated: int

    def review_rows(self) -> list[list]:
        """One row per cue, numbered like the SRT, for the review table."""
        rows = []
        for number, seg in enumerate(self.segments, start=1):
            start = str(seconds_to_srt_time(seg.start))[:8]
            rows.append([number, start, seg.source_text or "", seg.text, ", ".join(seg.flags)])
        return rows


def run_transcription_pipeline(
    video_path: str,
    target_lang: str,
    source_lang: str = None,
    progress_callback=None,
    vocabulary: str = "",
) -> TranscriptionResult:
    """
    Run the transcription and translation pipeline (Phase 1).
    Produces an SRT file for user review.
    
    Args:
        video_path: Path to the input video file.
        target_lang: Target language code (e.g., "ar", "en").
        source_lang: Source language code. If None, auto-detected.
        progress_callback: Optional callback(message, progress_fraction).
        vocabulary: Names and terms the user expects in the video.
        
    Returns:
        TranscriptionResult with the SRT, both texts per line and review flags.
    """
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    # Step 1: Extract audio and split into chunks
    _progress(progress_callback, "Step 1/4: Extracting audio from video...", 0.0)
    audio_chunks, duration = extract_and_chunk(
        video_path,
        progress_callback=lambda msg, p: _progress(progress_callback, f"{msg}", p * 0.15)
    )
    
    # Step 2: Transcribe with Groq Whisper API
    _progress(progress_callback, "Step 2/4: Transcribing audio (Groq Whisper)...", 0.15)
    segments, detected_lang = transcribe_audio(
        audio_chunks,
        language=source_lang,
        progress_callback=lambda msg, p: _progress(progress_callback, f"{msg}", 0.15 + p * 0.35),
        vocabulary=vocabulary,
    )
    
    if not segments:
        raise RuntimeError("Transcription produced no segments. The audio may be silent or corrupted.")

    for seg in segments:
        seg.source_text = seg.text
    
    # Step 3: Translate if needed. Both sides are ISO-639-1 codes here
    # (transcriber normalises Whisper's language names), so this comparison
    # is meaningful. An "unknown" detection is translated, to be safe.
    needs_translation = bool(target_lang) and target_lang != detected_lang
    
    if needs_translation:
        _progress(progress_callback, f"Step 3/4: Translating {len(segments)} segments ({detected_lang} → {target_lang})...", 0.50)
        segments = copy.deepcopy(segments)
        segments = translate_segments(
            segments,
            source_lang=detected_lang,
            target_lang=target_lang,
            progress_callback=lambda msg, p: _progress(progress_callback, f"{msg}", 0.50 + p * 0.35),
            user_terms=vocabulary,
        )
    else:
        _progress(progress_callback, "Step 3/4: No translation needed (same language).", 0.85)
    
    # Step 4: Generate SRT files. Merge once here so the review table, the
    # translated SRT and the original-language SRT all share cue numbers.
    _progress(progress_callback, "Step 4/4: Generating SRT file...", 0.85)
    segments = merge_short_segments(segments)
    srt_path = generate_srt(segments, video_name=video_name, merge=False)
    srt_content = srt_to_text(srt_path)

    source_srt_path = None
    if needs_translation:
        originals = [copy.copy(seg) for seg in segments]
        for seg in originals:
            seg.text = seg.source_text
        source_srt_path = generate_srt(
            originals, output_path=os.path.join(OUTPUT_DIR, f"{video_name}.{detected_lang}.srt"), merge=False
        )
    
    untranslated = sum(1 for seg in segments if UNTRANSLATED_FLAG in seg.flags)
    flagged = sum(1 for seg in segments if seg.flags)
    detected_lang_name = SUPPORTED_LANGUAGES.get(detected_lang, detected_lang)
    warning = (
        f" WARNING: {untranslated} line(s) could not be translated and are still in the source language."
        if untranslated else ""
    )
    if flagged:
        warning += f" {flagged} line(s) have warnings in the review table."
    _progress(
        progress_callback,
        f"Done! Detected language: {detected_lang_name}. "
        f"Generated {len(segments)} subtitle segments.{warning} "
        f"Review the SRT below and click 'Burn Subtitles' when ready.",
        1.0
    )
    
    return TranscriptionResult(
        srt_content=srt_content,
        detected_lang=detected_lang,
        srt_path=srt_path,
        source_srt_path=source_srt_path,
        segments=segments,
        untranslated=untranslated,
    )


def run_burn_pipeline(
    video_path: str,
    srt_content: str,
    progress_callback=None
) -> tuple[str, str]:
    """
    Run the subtitle burning pipeline (Phase 2).
    Takes reviewed/edited SRT and burns it into the video.
    
    Args:
        video_path: Path to the original video file.
        srt_content: The (potentially edited) SRT content as text.
        progress_callback: Optional callback(message, progress_fraction).
        
    Returns:
        Tuple of (output_video_path, srt_file_path).
    """
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    # Save the (potentially edited) SRT content
    srt_path = os.path.join(OUTPUT_DIR, f"{video_name}.srt")
    text_to_srt_file(srt_content, srt_path)
    
    # Burn subtitles into video
    _progress(progress_callback, "Burning subtitles into video...", 0.1)
    output_video = burn_subtitles(
        video_path,
        srt_path,
        progress_callback=lambda msg, p: _progress(progress_callback, f"{msg}", 0.1 + p * 0.9)
    )
    
    _progress(progress_callback, "Video with subtitles is ready!", 1.0)
    
    # Clean up temp files
    try:
        cleanup_temp_files()
    except Exception:
        pass  # Non-critical
    
    return output_video, srt_path


def _progress(callback, message, fraction):
    """Safe progress callback wrapper."""
    if callback:
        callback(message, fraction)
