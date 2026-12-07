"""
Transcriber module.
Uses Groq Whisper API for cloud-based speech-to-text with timestamps.
Handles chunked audio files and merges results with offset correction.
"""

import difflib
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any
from groq import Groq
from .config import GROQ_API_KEY, WHISPER_MODEL
from .audio_extractor import AudioChunk
from .cache import DiskCache, default_cache, file_digest, make_key
from .languages import normalize_language

logger = logging.getLogger(__name__)


@dataclass
class TranscriptSegment:
    """A single transcribed segment with timing information."""
    start: float  # Start time in seconds
    end: float    # End time in seconds
    text: str     # Transcribed text
    # Machine-readable problems found while processing this line, e.g.
    # "untranslated". Shown to the reviewer; never written into the subtitle.
    flags: list[str] = field(default_factory=list)
    # Original-language text, kept after translation for side-by-side review.
    source_text: str = ""
    # [token, start, end] for each space-separated token of `text`, with
    # punctuation kept, timed from Whisper's word timestamps. Used to re-cut
    # cues at sentence boundaries (segmenter.py). Empty when unavailable.
    words: list = field(default_factory=list)

    def __repr__(self):
        return f"[{self.start:.2f}s -> {self.end:.2f}s] {self.text}"


# Whisper's own decoding thresholds (openai/whisper transcribe.py defaults).
# A segment that is probably silence AND was decoded with low confidence is
# almost always a hallucination ("Thanks for watching!" over music).
NO_SPEECH_THRESHOLD = 0.6
LOGPROB_THRESHOLD = -1.0
# Highly repetitive text compresses very well; Whisper treats > 2.4 as a
# decoding failure (the classic repeated-phrase loop).
COMPRESSION_RATIO_THRESHOLD = 2.4
LOW_CONFIDENCE_FLAG = "unclear audio"

# Groq's `prompt` is limited to 224 tokens; stay well under it in characters.
MAX_VOCABULARY_PROMPT_CHARS = 600


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read a field from a dict or an SDK object (Groq returns either)."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def vocabulary_prompt(terms: str) -> str | None:
    """
    Turn user-supplied names and terms into a Whisper prompt.

    Whisper conditions on the prompt as if it were preceding speech, so a
    comma-separated list of names makes it far more likely to spell them
    right. Truncated to stay under Groq's 224-token limit.
    """
    items = [t.strip() for t in terms.replace("\n", ",").split(",") if t.strip()]
    if not items:
        return None
    prompt = ""
    for item in items:
        candidate = f"{prompt}, {item}" if prompt else item
        if len(candidate) > MAX_VOCABULARY_PROMPT_CHARS:
            break
        prompt = candidate
    return prompt or None


def transcribe_chunk(
    audio_path: str,
    client: Groq,
    language: str = None,
    time_offset: float = 0.0,
    prompt: str | None = None,
) -> tuple[list[TranscriptSegment], str]:
    """
    Transcribe a single audio chunk using Groq Whisper API.
    
    Args:
        audio_path: Path to the audio file (WAV, max 25MB).
        client: Initialized Groq client.
        language: Optional ISO-639-1 code to force (skips auto-detection).
        time_offset: Offset in seconds to add to all timestamps (for chunked audio).
        
    Returns:
        Tuple of (list of TranscriptSegments, detected ISO-639-1 code or None).
    """
    with open(audio_path, "rb") as f:
        kwargs = {
            "file": (os.path.basename(audio_path), f.read()),
            "model": WHISPER_MODEL,
            "response_format": "verbose_json",
            # Word timings let segmenter.py cut cues at sentence ends instead
            # of wherever Whisper's ~30 s decoding windows happened to break.
            "timestamp_granularities": ["word", "segment"],
        }
        
        # If language is specified, skip auto-detection for better accuracy
        if language:
            kwargs["language"] = language
        if prompt:
            kwargs["prompt"] = prompt
        
        transcription = client.audio.transcriptions.create(**kwargs)
    
    return parse_transcription(transcription, time_offset)


def parse_transcription(transcription: Any, time_offset: float = 0.0) -> tuple[list[TranscriptSegment], str | None]:
    """
    Convert a Groq `verbose_json` transcription into segments.

    Kept separate from the HTTP call so it can be unit-tested with a fake
    response. Whisper reports the language as a name ("english"); it is
    normalised to an ISO code here, at the boundary, so nothing downstream
    ever sees the name.
    """
    detected_lang = normalize_language(_field(transcription, "language"))
    all_words = [
        (str(_field(w, "word", "") or "").strip(), float(_field(w, "start", 0.0)), float(_field(w, "end", 0.0)))
        for w in (_field(transcription, "words") or [])
    ]
    all_words = [w for w in all_words if w[0]]

    segments = []
    for seg in _field(transcription, "segments") or []:
        text = (_field(seg, "text") or "").strip()
        if not text:
            continue

        no_speech = _field(seg, "no_speech_prob")
        logprob = _field(seg, "avg_logprob")
        compression = _field(seg, "compression_ratio")
        if (no_speech is not None and logprob is not None
                and no_speech > NO_SPEECH_THRESHOLD and logprob < LOGPROB_THRESHOLD):
            logger.info("Dropped likely hallucination at %.1fs: %r", float(_field(seg, "start", 0.0)) + time_offset, text)
            continue

        flags = []
        if (logprob is not None and logprob < LOGPROB_THRESHOLD) or (
                compression is not None and compression > COMPRESSION_RATIO_THRESHOLD):
            flags.append(LOW_CONFIDENCE_FLAG)

        seg_start = float(_field(seg, "start", 0.0))
        seg_end = float(_field(seg, "end", 0.0))
        inside = [w for w in all_words if seg_start <= (w[1] + w[2]) / 2 < seg_end]
        words = align_words(text, inside, seg_start, seg_end) if all_words else []
        segments.append(TranscriptSegment(
            start=seg_start + time_offset,
            end=seg_end + time_offset,
            text=text,
            flags=flags,
            words=[[tok, round(a + time_offset, 3), round(b + time_offset, 3)] for tok, a, b in words],
        ))

    if not segments:
        full_text = (_field(transcription, "text") or "").strip()
        if full_text:
            # No segment timestamps: use the reported duration if there is one
            # rather than inventing a fixed 30 s cue.
            duration = float(_field(transcription, "duration", 0.0) or 0.0) or 5.0
            segments.append(TranscriptSegment(
                start=time_offset, end=time_offset + duration, text=full_text
            ))

    return segments, detected_lang


_WORD_CHARS = re.compile(r"[\W_]+", re.UNICODE)


def _normalize_token(token: str) -> str:
    return _WORD_CHARS.sub("", token).lower()


def align_words(
    text: str,
    words: list[tuple[str, float, float]],
    seg_start: float,
    seg_end: float,
) -> list[tuple[str, float, float]]:
    """
    Time every space-separated token of `text` using Whisper's word list.

    Whisper's word list drops punctuation ("deserts" for "deserts,") and can
    tokenise differently from the segment text ("don't" vs "don" "'t"), so
    the two are aligned by their normalised spelling. A token with no
    matching word gets a time interpolated between its timed neighbours, in
    proportion to its length. Returns [] for text without spaces (Chinese,
    Japanese, Thai), where tokens cannot be matched to words reliably.
    """
    tokens = text.split()
    if len(tokens) < 2 and len(text) > 12:
        return []  # one long unspaced run: no usable token boundaries
    if not tokens:
        return []

    times: list[tuple[float, float] | None] = [None] * len(tokens)
    norm_tokens = [_normalize_token(t) for t in tokens]
    norm_words = [_normalize_token(w[0]) for w in words]
    matcher = difflib.SequenceMatcher(a=norm_tokens, b=norm_words, autojunk=False)
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            word = words[block.b + k]
            times[block.a + k] = (word[1], word[2])

    # Interpolate the gaps: a run of untimed tokens shares the time between
    # the previous timed token's end and the next timed token's start.
    result: list[tuple[str, float, float]] = []
    i = 0
    while i < len(tokens):
        if times[i] is not None:
            a, b = times[i]
            result.append((tokens[i], a, b))
            i += 1
            continue
        j = i
        while j < len(tokens) and times[j] is None:
            j += 1
        left = result[-1][2] if result else seg_start
        right = times[j][0] if j < len(tokens) else seg_end
        right = max(right, left)
        lengths = [max(len(t), 1) for t in tokens[i:j]]
        total = sum(lengths)
        cursor = left
        for t, n in zip(tokens[i:j], lengths):
            step = (right - left) * n / total
            result.append((t, cursor, cursor + step))
            cursor += step
        i = j

    # Word timestamps can overlap slightly; keep them monotonic.
    cleaned = []
    last_end = seg_start
    for tok, a, b in result:
        a = max(a, last_end)
        b = max(b, a)
        cleaned.append((tok, a, b))
        last_end = b
    return cleaned


def transcribe_audio(
    audio_chunks: list[AudioChunk],
    language: str = None,
    progress_callback=None,
    client: Groq | None = None,
    vocabulary: str = "",
    cache: DiskCache | None = None,
) -> tuple[list[TranscriptSegment], str]:
    """
    Transcribe multiple audio chunks and merge results.
    
    Args:
        audio_chunks: AudioChunk list; each carries its real start offset.
        language: Optional ISO-639-1 code. If None, auto-detects from first chunk.
        progress_callback: Optional callback(message, progress_fraction) for UI updates.
        client: Optional Groq client (injected in tests).
        vocabulary: Names and terms (comma or newline separated) to bias spelling.
        cache: Where finished chunks are stored, so a re-run resumes.
        
    Returns:
        Tuple of (merged segments, detected ISO-639-1 code or "unknown").
    """
    client = client or Groq(api_key=GROQ_API_KEY)
    cache = cache or default_cache
    language = normalize_language(language)
    prompt = vocabulary_prompt(vocabulary)
    
    all_segments = []
    detected_language = None
    
    for i, chunk in enumerate(audio_chunks):
        progress = (i / len(audio_chunks))
        if progress_callback:
            progress_callback(
                f"Transcribing chunk {i + 1}/{len(audio_chunks)}...",
                progress
            )
        
        # For the first chunk, let Whisper auto-detect if no language specified
        # For subsequent chunks, use the detected language for consistency
        chunk_lang = language or detected_language
        
        try:
            key = make_key("whisper-v2", WHISPER_MODEL, file_digest(chunk.path), chunk_lang, prompt, chunk.start)
            cached = cache.get("transcription", key)
            if cached is not None:
                segments = [TranscriptSegment(**s) for s in cached["segments"]]
                lang = cached["language"]
            else:
                segments, lang = transcribe_chunk(
                    chunk.path, client, chunk_lang, chunk.start, prompt
                )
                cache.set("transcription", key, {"language": lang, "segments": [asdict(s) for s in segments]})
            
            # Store detected language from first chunk
            if detected_language is None and lang:
                detected_language = lang
            
            all_segments.extend(segments)
            
        except Exception as e:
            error_msg = str(e)
            if "413" in error_msg or "too large" in error_msg.lower():
                raise RuntimeError(
                    f"Audio chunk {i + 1} exceeds Groq's file size limit. "
                    "Try using a shorter chunk duration."
                )
            raise RuntimeError(f"Transcription failed on chunk {i + 1}: {error_msg}") from e
    
    if progress_callback:
        progress_callback(
            f"Transcription complete: {len(all_segments)} segments in '{detected_language}'",
            1.0
        )
    
    # Clean up any overlapping segments from chunk boundaries
    all_segments = _merge_boundary_segments(all_segments)
    
    return all_segments, detected_language or language or "unknown"


def _merge_boundary_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """
    Clean up segments that might overlap at chunk boundaries.
    If two consecutive segments overlap in time, adjust the boundary.
    """
    if len(segments) <= 1:
        return segments
    
    cleaned = [segments[0]]
    for seg in segments[1:]:
        prev = cleaned[-1]
        
        # Fix overlapping timestamps
        if seg.start < prev.end:
            # If they overlap significantly and have similar text, skip the duplicate
            overlap = prev.end - seg.start
            if overlap > 2.0 and _text_similarity(prev.text, seg.text) > 0.5:
                continue  # Skip duplicate
            else:
                # Just adjust the boundary
                seg.start = prev.end
        
        if seg.start < seg.end and seg.text.strip():
            cleaned.append(seg)
    
    return cleaned


def _text_similarity(text1: str, text2: str) -> float:
    """Simple word-overlap similarity between two strings."""
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    
    if not words1 or not words2:
        return 0.0
    
    intersection = words1 & words2
    union = words1 | words2
    
    return len(intersection) / len(union)
