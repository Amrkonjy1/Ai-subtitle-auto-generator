"""
Translator module.
Uses Google Gemini API for context-aware subtitle translation.

How a video is translated:
  1. A one-off "brief" call reads the whole transcript and returns a
     summary, register and glossary. Every batch gets the same brief, so
     names and terms stay consistent across the whole video.
  2. Lines are sent in batches with their on-screen duration and a
     character budget, so the model condenses instead of overflowing.
  3. Every response is validated per line before it is accepted: right id,
     not empty, in the target script, not just a copy of the source. Only
     failing lines are re-asked. A line that still fails keeps its source
     text and gets a review flag; nothing is ever replaced by placeholder text.
"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx
from google import genai
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field, ValidationError

from config import (
    GEMINI_API_KEY, GEMINI_MODEL,
    TRANSLATION_BATCH_SIZE, TRANSLATION_CONTEXT_WINDOW,
    TRANSLATION_MAX_ATTEMPTS, SUPPORTED_LANGUAGES,
)
from cache import DiskCache, default_cache, make_key
from languages import WHISPER_LANGUAGES, char_budget, script_matches

logger = logging.getLogger(__name__)

# Review flags, shown next to the line in the review table.
UNTRANSLATED_FLAG = "untranslated"
CHECK_FLAG = "check translation"
TOO_LONG_FLAG = "too long to read"

# The brief reads the whole transcript. ~60k characters is about an hour of
# speech, far below the model's context window but enough to bound cost.
BRIEF_MAX_CHARS = 60_000
TOO_LONG_TOLERANCE = 1.2


# --- Response schemas ---------------------------------------------------------

class TranslatedLine(BaseModel):
    """A single translated line, keyed by the id we sent."""
    id: int
    text: str


class TranslationBatch(BaseModel):
    """Batch of translated lines."""
    lines: list[TranslatedLine]


class GlossaryEntry(BaseModel):
    source: str = Field(description="Name or term exactly as it appears in the transcript")
    target: str = Field(description="How to write it in the target language, used every time")


class TranslationBrief(BaseModel):
    summary: str = Field(description="2-3 sentences: what the video is about")
    genre: str = Field(description="e.g. tutorial, vlog, interview, lecture, drama, gaming")
    tone: str = Field(description="Register: tone and formality to use in the target language, incl. dialect choice")
    speakers: str = Field(description="Who speaks and how they address the audience, if known")
    glossary: list[GlossaryEntry] = Field(description="Names, brands and recurring terms with one fixed translation each")


class TranslationError(RuntimeError):
    """Translation cannot continue (bad key, unknown model, nothing translated)."""


@dataclass
class LineRequest:
    """One line to translate, with what the validator needs to check it."""
    text: str
    seconds: float
    max_chars: int


@dataclass
class LineResult:
    text: str
    flags: list[str] = field(default_factory=list)


# --- Prompt building ------------------------------------------------------------

def _get_language_name(lang_code: str | None) -> str:
    """Convert language code to display name."""
    if not lang_code or lang_code == "unknown":
        return "the source language"
    return SUPPORTED_LANGUAGES.get(lang_code) or WHISPER_LANGUAGES.get(lang_code, lang_code).title()


# Conventions a generic prompt gets wrong. Short on purpose: each rule here
# should fix an error seen in real output, measured with quality/evaluate.py.
LANGUAGE_NOTES: dict[str, str] = {
    "ar": "Use Modern Standard Arabic unless the brief asks for a dialect. Use Arabic punctuation (، ؛ ؟). Do not add diacritics (tashkeel) except to avoid ambiguity.",
    "fa": "Use Persian punctuation (، ؛ ؟) and Persian letters (ی ک), not Arabic forms.",
    "ur": "Use Urdu punctuation (، ؟ ۔).",
    "he": "Write without niqqud (vowel points).",
    "ja": "Do not put spaces between words. Use Japanese punctuation (、。！？). Choose polite (desu/masu) or plain form to match the register and keep it consistent.",
    "zh": "Use Simplified Chinese unless the brief says Traditional. Use full-width punctuation. No spaces between words.",
    "ko": "Use standard spacing. Match the speech level (formal, polite or casual) to the register and keep it consistent.",
    "de": "Choose du or Sie to match the register and keep it consistent. German runs long: condense hard.",
    "fr": "Choose tu or vous to match the register and keep it consistent. Use a space before ? ! : ; as French typography requires.",
    "es": "Use neutral Spanish unless the brief names a region. Use opening ¿ and ¡.",
    "pt": "Use Brazilian Portuguese unless the brief says European Portuguese.",
    "tr": "Choose sen or siz to match the register and keep it consistent.",
}


def build_system_instruction(source_lang: str | None, target_lang: str, brief: TranslationBrief | None) -> str:
    """Rules and video-wide context. Identical for every batch of a video."""
    source_name = _get_language_name(source_lang)
    target_name = _get_language_name(target_lang)

    text = f"""You are a professional subtitle translator from {source_name} to {target_name}.

RULES:
1. Subtitles are read while the video plays. Each line has "seconds" on screen and "max_chars", the most characters a viewer can read in that time. Stay within max_chars: condense, drop filler words, hesitations and repetitions, but never drop meaning.
2. Translate meaning, not words. Adapt idioms naturally. Preserve the speaker's tone, register and emotion.
3. A sentence may be split across several lines. Translate each line so it reads naturally where it is cut, keeping the information in the line where it was said.
4. Use the glossary below for every name and term it lists. Keep other proper nouns and brand names as-is unless {target_name} has a well-known equivalent.
5. Sound labels like "[Music]" or "[Applause]" are translated as labels.
6. Return exactly one entry per input line, with the same "id". Never renumber, merge, split or skip lines. Never leave a line in {source_name} unless it is a name.
7. Output only the subtitle text: no notes, quotes, or explanations."""

    note = LANGUAGE_NOTES.get(target_lang)
    if note:
        text += f"\n\n{target_name.upper()} CONVENTIONS: {note}"

    if brief:
        text += f"""

ABOUT THIS VIDEO:
Summary: {brief.summary}
Genre: {brief.genre}
Register to use: {brief.tone}
Speakers: {brief.speakers}"""
        if brief.glossary:
            terms = "\n".join(f"- {g.source} => {g.target}" for g in brief.glossary)
            text += f"\n\nGLOSSARY (always use these):\n{terms}"

    return text


def _build_translation_prompt(
    lines: dict[int, LineRequest],
    prev_context: list[tuple[str, str]] | None = None,
    next_context: list[str] | None = None,
) -> str:
    """The per-batch part: neighbouring context and the lines themselves."""
    parts = []
    if prev_context:
        pairs = "\n".join(f"{src} => {tgt}" for src, tgt in prev_context)
        parts.append(f"PREVIOUS LINES (source => translation, context only, do NOT output):\n{pairs}")
    if next_context:
        parts.append("NEXT LINES (context only, do NOT output):\n" + "\n".join(next_context))

    payload = [
        {"id": line_id, "seconds": round(req.seconds, 1), "max_chars": req.max_chars, "text": req.text}
        for line_id, req in lines.items()
    ]
    parts.append("LINES TO TRANSLATE:\n" + "\n".join(json.dumps(p, ensure_ascii=False) for p in payload))
    parts.append('Return {"lines": [{"id": <same id>, "text": <translation>}, ...]} with one entry per line.')
    return "\n\n".join(parts)


# --- Validation ------------------------------------------------------------------

def validate_batch(expected_ids: set[int], returned: list[TranslatedLine]) -> dict[int, str]:
    """
    Keep only translations we can trust to belong to the right line.

    If the response contains an id we did not ask for, or the same id twice,
    the model has renumbered the lines (for example counted from 0 instead of
    our ids). Any partial mapping would then put text under the wrong
    timestamps, so the whole response is rejected and the lines are re-asked.
    Otherwise every non-empty translation for an expected id is accepted and
    only the missing ones need another request.
    """
    seen: set[int] = set()
    for line in returned:
        if line.id not in expected_ids or line.id in seen:
            logger.warning(
                "Rejected translation batch: unexpected or duplicate id %s (expected %s..%s)",
                line.id, min(expected_ids), max(expected_ids),
            )
            return {}
        seen.add(line.id)

    return {line.id: line.text.strip() for line in returned if line.text and line.text.strip()}


def check_line(source: str, translation: str, target_lang: str) -> str | None:
    """
    Return why a translation looks wrong, or None if it looks fine.

    Cheap, deterministic checks only; quality judgement is quality/evaluate.py's job.
    """
    if script_matches(translation, target_lang) is False:
        return "not in the target script"
    normalized_src = " ".join(source.lower().split())
    normalized_tgt = " ".join(translation.lower().split())
    if normalized_src == normalized_tgt and len(normalized_src.split()) >= 3:
        # Short lines ("OK", "Netflix!") can legitimately stay the same.
        return "identical to the source"
    return None


# --- API calls --------------------------------------------------------------------

def _parse_response(response: Any, schema: type[BaseModel]) -> Any:
    """Read the structured result, falling back to the raw JSON text."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema):
        return parsed
    text = (getattr(response, "text", None) or "").strip()
    if not text:
        raise ValueError("empty response")
    return schema.model_validate(json.loads(text))


def _is_retryable(exc: Exception) -> bool:
    """
    Decide whether another attempt can succeed.

    Rate limits (429), timeouts and server errors (5xx) are transient. Other
    4xx errors (bad key, unknown model, invalid request) will fail the same
    way every time, so retrying only wastes time and quota.
    """
    if isinstance(exc, genai_errors.ClientError):
        return exc.code in (408, 429)
    if isinstance(exc, genai_errors.APIError):  # ServerError and friends
        return True
    return isinstance(exc, (httpx.TransportError, TimeoutError, ConnectionError))


def _backoff_seconds(attempt: int, rate_limited: bool) -> float:
    """Exponential backoff with jitter: 10/20/40 s for 429, 2/4/8 s otherwise."""
    base = 10.0 if rate_limited else 2.0
    return base * (2 ** attempt) + random.uniform(0, 1)


def _generate(client: Any, contents: str, schema: type[BaseModel], system_instruction: str | None) -> Any:
    config: dict[str, Any] = {"response_mime_type": "application/json", "response_schema": schema}
    if system_instruction:
        config["system_instruction"] = system_instruction
    # Temperature is left at the model default on purpose: Google recommends
    # 1.0 for Gemini 3 models and warns that lower values can cause looping.
    response = client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=config)
    return _parse_response(response, schema)


def translate_lines(
    client: Any,
    lines: dict[int, LineRequest],
    build_prompt: Callable[[dict[int, LineRequest]], str],
    target_lang: str,
    system_instruction: str | None = None,
    max_attempts: int = TRANSLATION_MAX_ATTEMPTS,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[int, LineResult]:
    """
    Translate `lines`, re-asking only the lines that fail validation.

    Returns id -> LineResult for every line that got a translation. Lines
    missing from the result could not be translated; the caller decides what
    to show for them. This function never invents placeholder text.
    """
    pending = dict(lines)
    results: dict[int, LineResult] = {}
    last_rejected: dict[int, str] = {}

    for attempt in range(max_attempts):
        if not pending:
            break

        try:
            batch = _generate(client, build_prompt(pending), TranslationBatch, system_instruction)
        except (ValueError, ValidationError) as exc:  # includes JSONDecodeError
            # The model answered but not in the expected shape: ask again now.
            logger.warning("Unusable translation response (attempt %d): %s", attempt + 1, exc)
            continue
        except Exception as exc:
            if not _is_retryable(exc):
                raise TranslationError(f"Gemini request failed: {exc}") from exc
            if attempt == max_attempts - 1:
                logger.warning("Translation request failed on final attempt: %s", exc)
                break
            rate_limited = isinstance(exc, genai_errors.ClientError) and exc.code == 429
            wait = _backoff_seconds(attempt, rate_limited)
            logger.warning("Translation request failed (attempt %d): %s. Retrying in %.0fs", attempt + 1, exc, wait)
            sleep(wait)
            continue

        for line_id, text in validate_batch(set(pending), batch.lines).items():
            request = pending[line_id]
            problem = check_line(request.text, text, target_lang)
            if problem:
                logger.info("Line %d rejected (%s): %r", line_id, problem, text)
                last_rejected[line_id] = text
                continue
            flags = [TOO_LONG_FLAG] if len(text) > request.max_chars * TOO_LONG_TOLERANCE else []
            results[line_id] = LineResult(text, flags)
            del pending[line_id]

    # A line the model kept answering the same way (e.g. a name, or a phrase
    # that is the same in both languages) is better shown and flagged for
    # review than thrown away.
    for line_id in list(pending):
        if line_id in last_rejected:
            results[line_id] = LineResult(last_rejected[line_id], [CHECK_FLAG])
            del pending[line_id]

    if pending:
        logger.warning("%d line(s) left untranslated: ids %s", len(pending), sorted(pending))
    return results


def _sample_transcript(texts: list[str], max_chars: int = BRIEF_MAX_CHARS) -> str:
    """The whole transcript if it fits; otherwise evenly spaced lines from all of it."""
    full = "\n".join(texts)
    if len(full) <= max_chars:
        return full
    average = max(len(full) // max(len(texts), 1), 1)
    keep = max(max_chars // (average + 1), 1)
    step = len(texts) / keep
    return "\n".join(texts[int(i * step)] for i in range(keep))


def build_brief(
    client: Any,
    texts: list[str],
    source_lang: str | None,
    target_lang: str,
    user_terms: str = "",
) -> TranslationBrief | None:
    """
    One call over the whole transcript to fix tone and terminology up front.

    Without it, each batch only sees 30 lines and a name can be translated
    three different ways over a long video. Optional by design: on any
    failure, translation continues without a brief.
    """
    source_name = _get_language_name(source_lang)
    target_name = _get_language_name(target_lang)
    prompt = f"""Read this {source_name} video transcript. A translator will subtitle it in {target_name}.
Prepare a translation brief: summary, genre, the register to use in {target_name}, who speaks, and a glossary of the names, brands and recurring terms with the single {target_name} form to use for each. Fix obvious speech-recognition misspellings of names in the glossary's source column only if certain.
"""
    if user_terms.strip():
        prompt += f"\nThe user says these names and terms appear (use their spelling):\n{user_terms.strip()}\n"
    prompt += f"\nTRANSCRIPT:\n{_sample_transcript(texts)}"

    try:
        return _generate(client, prompt, TranslationBrief, None)
    except Exception as exc:
        if isinstance(exc, genai_errors.ClientError) and exc.code in (401, 403, 404):
            # Same key and model are used for translation: fail with the real reason.
            raise TranslationError(f"Gemini request failed: {exc}") from exc
        logger.warning("Translation brief failed, continuing without it: %s", exc)
        return None


# --- Orchestration ----------------------------------------------------------------

def translate_segments(
    segments: list,
    source_lang: str,
    target_lang: str,
    progress_callback=None,
    client: Any = None,
    sleep: Callable[[float], None] = time.sleep,
    user_terms: str = "",
    use_brief: bool = True,
    cache: DiskCache | None = None,
) -> list:
    """
    Translate all segments using Gemini API in context-aware batches.

    Args:
        segments: List of TranscriptSegment objects with .text attribute.
        source_lang: Source language code (e.g., "en").
        target_lang: Target language code (e.g., "ar").
        progress_callback: Optional callback(message, progress_fraction).
        client: Optional Gemini client (injected in tests).
        sleep: Sleep function used for backoff (injected in tests).
        user_terms: Names and terms the user typed, used for the glossary.
        use_brief: Build a whole-video brief first (one extra call).

    Returns:
        The same segments with .text translated and .source_text set to the
        original. A line that could not be translated keeps its source text
        and gets the "untranslated" flag.

    Raises:
        TranslationError: on a non-retryable API error, or if no line at all
        could be translated.
    """
    for seg in segments:
        if not getattr(seg, "source_text", ""):
            seg.source_text = seg.text

    # Skip if same language
    if source_lang == target_lang:
        if progress_callback:
            progress_callback("Source and target language are the same — skipping translation.", 1.0)
        return segments

    if not segments:
        return segments

    client = client or genai.Client(api_key=GEMINI_API_KEY)
    cache = cache or default_cache

    brief = None
    if use_brief:
        if progress_callback:
            progress_callback("Reading the whole transcript to build a glossary...", 0.0)
        texts = [s.text for s in segments]
        brief_key = make_key("brief-v1", GEMINI_MODEL, texts, source_lang, target_lang, user_terms)
        cached = cache.get("brief", brief_key)
        if cached is not None:
            brief = TranslationBrief.model_validate(cached)
        else:
            brief = build_brief(client, texts, source_lang, target_lang, user_terms)
            if brief:
                cache.set("brief", brief_key, brief.model_dump())
    system_instruction = build_system_instruction(source_lang, target_lang, brief)

    batch_size = TRANSLATION_BATCH_SIZE
    context_window = TRANSLATION_CONTEXT_WINDOW
    total_batches = (len(segments) + batch_size - 1) // batch_size

    translated: dict[int, LineResult] = {}  # segment index -> result

    for batch_idx in range(total_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(segments))

        if progress_callback:
            progress_callback(
                f"Translating batch {batch_idx + 1}/{total_batches} "
                f"(segments {start_idx + 1}-{end_idx}/{len(segments)})...",
                0.05 + 0.95 * batch_idx / total_batches
            )

        # Ids are global (segment index + 1), not batch positions. A model that
        # "helpfully" renumbers from 0 or 1 then produces ids we did not send,
        # which validate_batch detects instead of silently shifting lines.
        lines = {
            i + 1: LineRequest(
                text=segments[i].text,
                seconds=segments[i].end - segments[i].start,
                max_chars=char_budget(segments[i].end - segments[i].start, target_lang),
            )
            for i in range(start_idx, end_idx)
        }

        prev_context = [
            (segments[i].text, translated[i].text)
            for i in range(max(0, start_idx - context_window), start_idx)
            if i in translated
        ]
        next_context = [segments[i].text for i in range(end_idx, min(end_idx + context_window, len(segments)))]

        def build_prompt(pending: dict[int, LineRequest]) -> str:
            return _build_translation_prompt(pending, prev_context, next_context)

        batch_key = make_key("batch-v1", GEMINI_MODEL, target_lang, system_instruction, build_prompt(lines))
        cached = cache.get("translation", batch_key)
        if cached is not None:
            results = {int(k): LineResult(v["text"], v["flags"]) for k, v in cached.items()}
        else:
            results = translate_lines(
                client, lines, build_prompt, target_lang,
                system_instruction=system_instruction, sleep=sleep,
            )
            if len(results) == len(lines):  # only complete batches are worth replaying
                cache.set("translation", batch_key, {k: {"text": v.text, "flags": v.flags} for k, v in results.items()})
        for line_id, result in results.items():
            translated[line_id - 1] = result

    if not translated:
        raise TranslationError(
            "No line could be translated. Gemini may be rate limiting this key; try again later."
        )

    # Apply translations; flag (never placeholder) the lines that failed.
    failed = 0
    for i, seg in enumerate(segments):
        result = translated.get(i)
        new_flags = result.flags if result else [UNTRANSLATED_FLAG]
        if result:
            seg.text = result.text
        else:
            failed += 1
        for flag in new_flags:
            if flag not in seg.flags:
                seg.flags.append(flag)

    if progress_callback:
        message = f"Translation complete: {len(translated)}/{len(segments)} segments translated."
        if failed:
            message += f" {failed} line(s) could not be translated and were kept in the source language."
        progress_callback(message, 1.0)

    return segments
