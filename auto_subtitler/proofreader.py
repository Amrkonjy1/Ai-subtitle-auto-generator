"""
Second pass over a finished translation: a subtitle editor's review.

Why: a single translation pass produces lines that are each plausible but
contain the errors a human editor catches at once. A real Arabic test run
had a misspelt word (أهرمات for أهرامات), a wrong word form (البسامة for
المبتسمة) and a word-for-word calque (المياه صافية الكريستال). The
deterministic checks in translator.py (right script, not a copy of the
source) cannot see any of these.

How: the whole video is reviewed in batches of consecutive cues, each with
its source line, current translation and character budget, plus the same
brief and conventions the translator had. The model returns ONLY the lines
it changes, with the reason. An edit is applied only if it passes the same
checks as a translation (right line id, non-empty, target script, not a
copy of the source) and does not make the line overflow its budget.

Proofreading never fails a run: on any error the translation is kept as it
was and the log says why. Set PROOFREAD=0 in .env to skip it.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable

from pydantic import BaseModel, Field

from .cache import DiskCache, make_key
from .config import PROOFREAD_BATCH_SIZE
from .translator import (
    TOO_LONG_FLAG, TOO_LONG_TOLERANCE, UNTRANSLATED_FLAG, _generate, _get_language_name, check_line, run_with_retries,
)
from . import translator

logger = logging.getLogger(__name__)

PROOFREAD_MAX_ATTEMPTS = 2  # optional pass: do not spend long retrying it


class LineEdit(BaseModel):
    id: int
    text: str = Field(description="The corrected subtitle line")
    issue: str = Field(description="What was wrong, in a few words, e.g. 'spelling', 'grammar: agreement', 'mistranslation'")


class ProofreadBatch(BaseModel):
    edits: list[LineEdit]


def proofread_rules(source_lang: str | None, target_lang: str) -> str:
    source = _get_language_name(source_lang)
    target = _get_language_name(target_lang)
    return f"""

PROOFREADING TASK:
You are now the senior {target} subtitle editor reviewing another translator's work, line by line against the {source} source.
Fix every line that has:
- a spelling mistake, typo or wrong letter form;
- a grammar error (agreement, case, word form, verb tense, word order);
- a mistranslation, omission or addition of meaning compared with the source;
- unnatural, word-for-word phrasing a native {target} speaker would not use;
- inconsistency with the glossary or with how a name was written in other lines;
- wrong punctuation for {target}.
Rules:
- Lines are consecutive cues of one video; a sentence may continue on the next line. Keep each line's content in that line: never move words between lines.
- Each corrected line must fit its max_chars.
- Do NOT rewrite lines that are already correct, and do not make stylistic changes for their own sake.
- Return {{"edits": [{{"id": <line id>, "text": <corrected line>, "issue": <what was wrong>}}]}} with ONLY the lines you changed. Return {{"edits": []}} if every line is correct."""


def build_proofread_prompt(rows: dict[int, dict]) -> str:
    lines = "\n".join(json.dumps({"id": i, **row}, ensure_ascii=False) for i, row in rows.items())
    return "LINES TO REVIEW (source, current translation, max_chars):\n" + lines


def proofread_segments(
    segments: list,
    client: Any,
    source_lang: str | None,
    target_lang: str,
    system_instruction: str,
    cache: DiskCache,
    budget: Callable[[float], int],
    sleep: Callable[[float], None] = time.sleep,
    progress_callback=None,
    batch_size: int = PROOFREAD_BATCH_SIZE,
) -> int:
    """
    Correct translated `segments` in place. Returns how many lines changed.

    Lines flagged "untranslated" are skipped: they still hold source text and
    the reviewer must see them as they are.
    """
    instruction = system_instruction + proofread_rules(source_lang, target_lang)
    indices = [i for i, seg in enumerate(segments) if UNTRANSLATED_FLAG not in seg.flags and seg.text.strip()]
    if not indices:
        return 0

    changed = 0
    batches = [indices[k:k + batch_size] for k in range(0, len(indices), batch_size)]
    for b, batch_indices in enumerate(batches):
        if progress_callback:
            progress_callback(f"Proofreading batch {b + 1}/{len(batches)}...", b / len(batches))
        rows = {
            i + 1: {
                "source": segments[i].source_text or segments[i].text,
                "translation": segments[i].text,
                "max_chars": budget(segments[i].end - segments[i].start),
            }
            for i in batch_indices
        }
        prompt = build_proofread_prompt(rows)
        key = make_key("proofread-v1", translator.MODEL_CHAIN.primary, target_lang, instruction, prompt)
        cached = cache.get("proofread", key)
        if cached is not None:
            edits = {int(k): v for k, v in cached.items()}
        else:
            edits = _request_edits(client, rows, prompt, instruction, target_lang, sleep)
            if edits is None:
                continue  # failed: keep this batch as translated
            cache.set("proofread", key, {str(k): v for k, v in edits.items()})

        for line_id, (text, issue) in edits.items():
            seg = segments[line_id - 1]
            logger.info("Proofread line %d (%s): %r -> %r", line_id, issue, seg.text, text)
            seg.text = text
            limit = rows[line_id]["max_chars"]
            if len(text) <= limit * TOO_LONG_TOLERANCE and TOO_LONG_FLAG in seg.flags:
                seg.flags.remove(TOO_LONG_FLAG)
            changed += 1
    return changed


def _request_edits(
    client: Any,
    rows: dict[int, dict],
    prompt: str,
    instruction: str,
    target_lang: str,
    sleep: Callable[[float], None],
) -> dict[int, tuple[str, str]] | None:
    """One batch: id -> (corrected text, issue) for the edits that pass the checks. None on failure."""
    batch_key = 0  # run_with_retries works on items; the whole batch is one item

    def request(_pending):
        return _generate(client, prompt, ProofreadBatch, instruction)

    def accept(response: ProofreadBatch, _pending):
        edits: dict[int, tuple[str, str]] = {}
        seen: set[int] = set()
        for edit in response.edits:
            row = rows.get(edit.id)
            text = " ".join(edit.text.split())
            if row is None or edit.id in seen or not text:
                logger.info("Proofreader edit ignored: unknown, duplicate or empty line id %s", edit.id)
                continue
            seen.add(edit.id)
            if text == row["translation"]:
                continue
            problem = check_line(row["source"], text, target_lang)
            if problem:
                logger.info("Proofreader edit for line %d rejected (%s): %r", edit.id, problem, text)
                continue
            limit = row["max_chars"] * TOO_LONG_TOLERANCE
            if len(text) > limit and len(text) > len(row["translation"]):
                logger.info("Proofreader edit for line %d rejected (longer than the line can hold): %r", edit.id, text)
                continue
            edits[edit.id] = (text, edit.issue.strip() or "edited")
        return {batch_key: edits}, {}

    try:
        result = run_with_retries({batch_key: None}, request, accept, max_attempts=PROOFREAD_MAX_ATTEMPTS, sleep=sleep)
    except Exception as exc:  # noqa: BLE001 - proofreading must never fail the run
        logger.warning("Proofreading skipped for a batch: %s", exc)
        return None
    if batch_key not in result:
        logger.warning("Proofreading skipped for a batch: no usable answer")
        return None
    return result[batch_key]
