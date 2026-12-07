"""
Translator module.
Uses Google Gemini API for context-aware subtitle translation.
Sends segments in batches with surrounding context for consistency.
Uses Pydantic structured output, and validates every response before
accepting it: a line is only ever replaced by a translation that was
returned for *that line's id*.
"""

from __future__ import annotations

import json
import logging
import random
import time
from typing import Any, Callable

import httpx
from google import genai
from google.genai import errors as genai_errors
from pydantic import BaseModel, ValidationError

from config import (
    GEMINI_API_KEY, GEMINI_MODEL,
    TRANSLATION_BATCH_SIZE, TRANSLATION_CONTEXT_WINDOW,
    TRANSLATION_MAX_ATTEMPTS, SUPPORTED_LANGUAGES,
)
from languages import WHISPER_LANGUAGES

logger = logging.getLogger(__name__)

UNTRANSLATED_FLAG = "untranslated"


class TranslatedLine(BaseModel):
    """A single translated line, keyed by the id we sent."""
    id: int
    text: str


class TranslationBatch(BaseModel):
    """Batch of translated lines."""
    lines: list[TranslatedLine]


class TranslationError(RuntimeError):
    """Translation cannot continue (bad key, unknown model, nothing translated)."""


def _get_language_name(lang_code: str | None) -> str:
    """Convert language code to display name."""
    if not lang_code or lang_code == "unknown":
        return "the source language"
    return SUPPORTED_LANGUAGES.get(lang_code) or WHISPER_LANGUAGES.get(lang_code, lang_code).title()


def _build_translation_prompt(
    lines: dict[int, str],
    source_lang: str,
    target_lang: str,
    prev_context: list[tuple[str, str]] | None = None,
    next_context: list[str] | None = None,
) -> str:
    """Build the translation prompt with context for a batch of lines."""
    source_name = _get_language_name(source_lang)
    target_name = _get_language_name(target_lang)

    lines_text = "\n".join(f"{line_id}: {text}" for line_id, text in lines.items())

    prompt = f"""You are a professional subtitle translator specializing in {source_name} to {target_name} translation.

Translate the following subtitle lines from {source_name} to {target_name}.

CRITICAL RULES:
1. Keep translations CONCISE — these are on-screen subtitles with limited space (max ~42 characters per line)
2. Preserve the speaker's tone, register, and emotion
3. Adapt idioms and expressions naturally — do NOT translate them literally
4. Keep proper nouns, brand names, and technical terms as-is unless there is a well-known {target_name} equivalent
5. Maintain consistent terminology across all lines (same names, terms)
6. If a line contains only a sound effect or non-speech (like "[Music]", "[Applause]"), translate the label appropriately
7. Return exactly one entry per line, using the SAME id number that line has below. Do not renumber, merge, split or skip lines
8. Each translation should be natural and fluent in {target_name}"""

    if prev_context:
        pairs = "\n".join(f"{src} => {tgt}" for src, tgt in prev_context)
        prompt += f"""

PREVIOUS LINES (source => translation, for reference only — do NOT include in output):
{pairs}"""

    if next_context:
        prompt += f"""

UPCOMING LINES (not yet translated, for reference only — do NOT include in output):
""" + "\n".join(next_context)

    prompt += f"""

LINES TO TRANSLATE (id: original text):
{lines_text}

Return a JSON object with a "lines" array. Each element must have "id" (the id shown above) and "text" (the {target_name} translation)."""

    return prompt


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


def _parse_response(response: Any) -> list[TranslatedLine]:
    """Read the structured result, falling back to the raw JSON text."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, TranslationBatch):
        return parsed.lines

    text = (getattr(response, "text", None) or "").strip()
    if not text:
        raise ValueError("empty response")
    return TranslationBatch.model_validate(json.loads(text)).lines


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


def translate_lines(
    client: Any,
    lines: dict[int, str],
    build_prompt: Callable[[dict[int, str]], str],
    max_attempts: int = TRANSLATION_MAX_ATTEMPTS,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[int, str]:
    """
    Translate `lines` (id -> source text), re-asking only lines that fail.

    Returns id -> translation for every line that got a valid translation.
    Lines missing from the result could not be translated; the caller decides
    what to show for them. This function never invents placeholder text.
    """
    pending = dict(lines)
    results: dict[int, str] = {}

    for attempt in range(max_attempts):
        if not pending:
            break

        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=build_prompt(pending),
                config={
                    "response_mime_type": "application/json",
                    "response_schema": TranslationBatch,
                },
            )
            returned = _parse_response(response)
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

        accepted = validate_batch(set(pending), returned)
        results.update(accepted)
        for line_id in accepted:
            pending.pop(line_id, None)

    if pending:
        logger.warning("%d line(s) left untranslated: ids %s", len(pending), sorted(pending))
    return results


def translate_segments(
    segments: list,
    source_lang: str,
    target_lang: str,
    progress_callback=None,
    client: Any = None,
    sleep: Callable[[float], None] = time.sleep,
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

    Returns:
        The same segments with .text translated. A line that could not be
        translated keeps its source text and gets the "untranslated" flag.

    Raises:
        TranslationError: on a non-retryable API error, or if no line at all
        could be translated.
    """
    # Skip if same language
    if source_lang == target_lang:
        if progress_callback:
            progress_callback("Source and target language are the same — skipping translation.", 1.0)
        return segments

    if not segments:
        return segments

    client = client or genai.Client(api_key=GEMINI_API_KEY)

    batch_size = TRANSLATION_BATCH_SIZE
    context_window = TRANSLATION_CONTEXT_WINDOW
    total_batches = (len(segments) + batch_size - 1) // batch_size

    translated_texts: dict[int, str] = {}  # segment index -> translated text

    for batch_idx in range(total_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(segments))

        if progress_callback:
            progress_callback(
                f"Translating batch {batch_idx + 1}/{total_batches} "
                f"(segments {start_idx + 1}-{end_idx}/{len(segments)})...",
                batch_idx / total_batches
            )

        # Ids are global (segment index + 1), not batch positions. A model that
        # "helpfully" renumbers from 0 or 1 then produces ids we did not send,
        # which validate_batch detects instead of silently shifting lines.
        lines = {i + 1: segments[i].text for i in range(start_idx, end_idx)}

        prev_context = [
            (segments[i].text, translated_texts[i])
            for i in range(max(0, start_idx - context_window), start_idx)
            if i in translated_texts
        ]
        next_context = [segments[i].text for i in range(end_idx, min(end_idx + context_window, len(segments)))]

        def build_prompt(pending: dict[int, str]) -> str:
            return _build_translation_prompt(pending, source_lang, target_lang, prev_context, next_context)

        results = translate_lines(client, lines, build_prompt, sleep=sleep)
        for line_id, text in results.items():
            translated_texts[line_id - 1] = text

    if not translated_texts:
        raise TranslationError(
            "No line could be translated. Gemini may be rate limiting this key; try again later."
        )

    # Apply translations; flag (never placeholder) the lines that failed.
    failed = 0
    for i, seg in enumerate(segments):
        if i in translated_texts:
            seg.text = translated_texts[i]
        else:
            failed += 1
            if UNTRANSLATED_FLAG not in seg.flags:
                seg.flags.append(UNTRANSLATED_FLAG)

    if progress_callback:
        message = f"Translation complete: {len(translated_texts)}/{len(segments)} segments translated."
        if failed:
            message += f" {failed} line(s) could not be translated and were kept in the source language."
        progress_callback(message, 1.0)

    return segments
