"""
Pipeline module.
Orchestrates the full auto-subtitling workflow:
  Extract audio → Transcribe → Translate → Generate SRT → Burn subtitles
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass

import logging

from .audio_extractor import extract_and_chunk, get_video_duration, get_video_size
from .config import SUPPORTED_LANGUAGES
from .jobs import cleanup_temp, new_job
from .srt_generator import (
    generate_srt, merge_short_segments, parse_srt_text, seconds_to_srt_time, srt_to_text, text_to_srt_file,
)
from .segmenter import resegment
from .transcriber import transcribe_audio
from .translator import translate_segments, UNTRANSLATED_FLAG
from .languages import is_rtl
from .video_processor import DEFAULT_LAYOUT, SubtitleLayout, burn_subtitles, mark_rtl_lines, subtitle_layout

logger = logging.getLogger(__name__)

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
    output_dir: str  # this run's folder; phase 2 writes the video next to the SRT
    target_lang: str
    layout: SubtitleLayout = DEFAULT_LAYOUT  # line width and font size for this video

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
    translation_mode: str | None = None,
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
        translation_mode: "lines" or "sentences"; None uses TRANSLATION_MODE.
        
    Returns:
        TranscriptionResult with the SRT, both texts per line and review flags.
    """
    job = new_job(video_path)
    video_name = job.video_name
    logger.info("Job %s: target=%s source=%s", job.id, target_lang, source_lang or "auto")
    # Step 1: Study the video first. Its displayed size decides the font size,
    # the line width and so how much text a cue can hold, and every later
    # step (cue cutting, translation budgets, wrapping, burning) uses it.
    _progress(progress_callback, "Step 1/5: Studying the video (size and orientation)...", 0.0)
    layout = video_layout(video_path)
    logger.info("Layout for %s: %s", video_name, layout.describe())
    _progress(progress_callback, f"Step 1/5: Video is {layout.describe()}", 0.02)

    try:
        # Step 2: Extract audio and split into chunks
        _progress(progress_callback, "Step 2/5: Extracting audio from video...", 0.02)
        audio_chunks, duration = extract_and_chunk(
            video_path,
            progress_callback=lambda msg, p: _progress(progress_callback, f"{msg}", p * 0.15),
            work_dir=job.temp_dir,
        )

        # Step 2: Transcribe with Groq Whisper API
        _progress(progress_callback, "Step 3/5: Transcribing audio (Groq Whisper)...", 0.15)
        segments, detected_lang = transcribe_audio(
            audio_chunks,
            language=source_lang,
            progress_callback=lambda msg, p: _progress(progress_callback, f"{msg}", 0.15 + p * 0.35),
            vocabulary=vocabulary,
        )
    finally:
        # The extracted audio is only needed until transcription is done.
        cleanup_temp(job)
    
    if not segments:
        raise RuntimeError("Transcription produced no segments. The audio may be silent or corrupted.")

    # Cut cues at sentence and clause ends, sized for this video, before
    # anything is translated: the translator then gets whole thoughts.
    before = len(segments)
    segments = resegment(segments, max_chars=layout.max_cue_chars)
    logger.info("Re-segmented %d Whisper segments into %d cues", before, len(segments))

    for seg in segments:
        seg.source_text = seg.text
    
    # Step 3: Translate if needed. Both sides are ISO-639-1 codes here
    # (transcriber normalises Whisper's language names), so this comparison
    # is meaningful. An "unknown" detection is translated, to be safe.
    needs_translation = bool(target_lang) and target_lang != detected_lang
    
    if needs_translation:
        _progress(progress_callback, f"Step 4/5: Translating {len(segments)} segments ({detected_lang} → {target_lang})...", 0.50)
        segments = copy.deepcopy(segments)
        segments = translate_segments(
            segments,
            source_lang=detected_lang,
            target_lang=target_lang,
            progress_callback=lambda msg, p: _progress(progress_callback, f"{msg}", 0.50 + p * 0.35),
            user_terms=vocabulary,
            mode=translation_mode,
            max_cue_chars=layout.max_cue_chars,
        )
    else:
        _progress(progress_callback, "Step 4/5: No translation needed (same language).", 0.85)
    
    # Step 4: Generate SRT files. Merge once here so the review table, the
    # translated SRT and the original-language SRT all share cue numbers.
    _progress(progress_callback, "Step 5/5: Generating SRT file...", 0.85)
    segments = merge_short_segments(segments)
    srt_path = generate_srt(
        segments, output_path=os.path.join(job.output_dir, f"{video_name}.{target_lang}.srt"), merge=False,
        max_chars_per_line=layout.max_chars_per_line,
    )
    srt_content = srt_to_text(srt_path)

    source_srt_path = None
    if needs_translation:
        originals = [copy.copy(seg) for seg in segments]
        for seg in originals:
            seg.text = seg.source_text
        source_srt_path = generate_srt(
            originals, output_path=os.path.join(job.output_dir, f"{video_name}.{detected_lang}.srt"), merge=False,
            max_chars_per_line=layout.max_chars_per_line,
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
        output_dir=job.output_dir,
        target_lang=target_lang,
        layout=layout,
    )


def video_layout(video_path: str) -> SubtitleLayout:
    """The subtitle layout for this video, or the 16:9 default if it cannot be probed."""
    try:
        return subtitle_layout(*get_video_size(video_path))
    except RuntimeError as exc:
        logger.warning("Could not read the video size (%s); using the 16:9 layout", exc)
        return DEFAULT_LAYOUT


def validate_srt(srt_content: str) -> int:
    """
    Check edited SRT before spending minutes re-encoding the video.

    Returns the number of cues. Raises ValueError with a message a user can
    act on (FFmpeg's own error for a broken SRT is cryptic, and some damage
    just makes subtitles silently disappear).
    """
    try:
        cues = parse_srt_text(srt_content)
    except Exception as exc:
        raise ValueError(f"The subtitle text is not valid SRT: {exc}") from exc
    if not cues:
        raise ValueError("No subtitles found. Each block needs a number, a 'start --> end' time line and text.")
    for cue in cues:
        if cue.end <= cue.start:
            raise ValueError(f"Subtitle {cue.index} ends before it starts ({cue.start} --> {cue.end}).")
    return len(cues)


def run_burn_pipeline(
    video_path: str,
    srt_content: str,
    progress_callback=None,
    output_dir: str | None = None,
    language: str | None = None,
    layout: SubtitleLayout | None = None,
) -> tuple[str, str]:
    """
    Run the subtitle burning pipeline (Phase 2).
    Takes reviewed/edited SRT and burns it into the video.
    
    Args:
        video_path: Path to the original video file.
        srt_content: The (potentially edited) SRT content as text.
        progress_callback: Optional callback(message, progress_fraction).
        output_dir: The run folder from phase 1 (a new one is made if None).
        language: Subtitle language code, used to choose a font.
        layout: The layout phase 1 measured, so the burn matches the wrapping
            the subtitles were made for. Measured again if None.
        
    Returns:
        Tuple of (output_video_path, srt_file_path).
    """
    validate_srt(srt_content)

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    if output_dir is None:
        job = new_job(video_path)
        cleanup_temp(job)
        output_dir = job.output_dir

    # Save the (potentially edited) SRT content next to the generated one.
    suffix = f".{language}" if language else ""
    srt_path = os.path.join(output_dir, f"{video_name}{suffix}.final.srt")
    text_to_srt_file(srt_content, srt_path)

    # The renderer needs direction marks for Arabic/Hebrew punctuation; the
    # SRT the user downloads stays exactly as they reviewed it.
    burn_srt_path = srt_path
    if is_rtl(language):
        burn_srt_path = os.path.join(output_dir, f"{video_name}{suffix}.burn.srt")
        text_to_srt_file(mark_rtl_lines(srt_content), burn_srt_path)

    try:
        duration = get_video_duration(video_path)
    except RuntimeError:
        duration = None  # progress bar falls back to an estimate
    
    # Burn subtitles into video
    _progress(progress_callback, "Burning subtitles into video...", 0.1)
    output_video = burn_subtitles(
        video_path,
        burn_srt_path,
        output_path=os.path.join(output_dir, f"{video_name}_subtitled.mp4"),
        progress_callback=lambda msg, p: _progress(progress_callback, f"{msg}", p),
        language=language,
        duration=duration,
        layout=layout or video_layout(video_path),
    )
    
    _progress(progress_callback, "Video with subtitles is ready!", 1.0)
    return output_video, srt_path


def _progress(callback, message, fraction):
    """Safe progress callback wrapper."""
    if callback:
        callback(message, fraction)
