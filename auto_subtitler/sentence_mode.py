"""
Sentence-level translation (TRANSLATION_MODE=sentences).

Why: Whisper cuts segments where the speaker pauses, often mid-sentence.
Line mode asks for one translation per fragment, but Arabic, Japanese,
Turkish, German or Hindi cannot be cut at the same point as English: the
verb moves, the clause order flips. The model then either distorts the
meaning or crams words into the wrong cue.

How: consecutive segments are grouped into sentences, each sentence is
translated as one unit, and the model divides its own translation into
exactly as many parts as there were cues. Cue timings never change, so
sync stays exactly as Whisper measured it. If the model returns the wrong
number of parts, the translation is split by the cues' durations instead.

Trade-off: a cue may now show a piece of meaning slightly before or after
it is spoken, in exchange for grammatical subtitles. Measure it on your
golden set (`python -m quality.evaluate run golden --mode sentences`)
before making it the default.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel

from .cache import DiskCache, make_key
from .config import GEMINI_MODEL, TRANSLATION_BATCH_SIZE
from .languages import char_budget
from .srt_generator import _text_width, _tokenize
from .translator import (
    CHECK_FLAG, TOO_LONG_FLAG, TOO_LONG_TOLERANCE, LineResult,
    _generate, _get_language_name, check_line, ids_are_trustworthy, run_with_retries,
)

logger = logging.getLogger(__name__)

TIMING_ESTIMATED_FLAG = "split estimated"

# A segment ending with one of these (optionally followed by a closing quote
# or bracket) ends a sentence. Covers Latin, Arabic, CJK and Devanagari marks.
_SENTENCE_END = re.compile(r"[.!?…。！？؟।]['\"”’»)\]」』]*$")

MAX_CUES_PER_GROUP = 4      # longer groups give the model too much freedom to move text
MAX_GROUP_SECONDS = 15.0
MAX_GAP_SECONDS = 1.5       # a pause this long ends the sentence even without punctuation
CONTEXT_GROUPS = 2


class TranslatedGroup(BaseModel):
    id: int
    parts: list[str]


class GroupBatch(BaseModel):
    groups: list[TranslatedGroup]


@dataclass
class GroupRequest:
    segment_indices: list[int]
    texts: list[str]
    seconds: list[float]
    max_chars: list[int]

    @property
    def source(self) -> str:
        return " ".join(self.texts)


# --- Grouping and splitting (pure functions, unit-tested) ----------------------

def group_into_sentences(
    segments: list,
    max_cues: int = MAX_CUES_PER_GROUP,
    max_seconds: float = MAX_GROUP_SECONDS,
    max_gap: float = MAX_GAP_SECONDS,
) -> list[list[int]]:
    """
    Group consecutive segment indices into sentence-sized units.

    A group closes when a segment ends with sentence punctuation, when the
    next segment starts after a long pause, or when the group reaches the
    cue or duration limit (so one run-on speaker cannot produce a group the
    size of the whole video).
    """
    groups: list[list[int]] = []
    current: list[int] = []
    for i, seg in enumerate(segments):
        current.append(i)
        is_last = i == len(segments) - 1
        ends_sentence = bool(_SENTENCE_END.search(seg.text.strip()))
        if is_last or ends_sentence or len(current) >= max_cues:
            groups.append(current)
            current = []
            continue
        nxt = segments[i + 1]
        gap = nxt.start - seg.end
        too_long = nxt.end - segments[current[0]].start > max_seconds
        if gap > max_gap or too_long:
            groups.append(current)
            current = []
    return groups


def split_by_timing(text: str, weights: list[float]) -> list[str]:
    """
    Split `text` into len(weights) parts proportional to the weights (cue
    durations), cutting only between words (or between characters for
    scripts without spaces). Every part is non-empty when there are at least
    as many words as parts.
    """
    count = len(weights)
    if count == 1:
        return [text.strip()]

    units = _tokenize(" ".join(text.split()), split_wider_than=8)
    if not units:
        return [""] * count

    widths = [_text_width(u) + (1 if space else 0) for u, space in units]
    total = sum(widths)
    total_weight = sum(weights) or float(count)

    # Cut points: the unit boundary closest to each cumulative target,
    # kept strictly increasing so no part is empty when possible.
    cuts = []
    cumulative = 0.0
    for k in range(count - 1):
        cumulative += weights[k]
        target = total * cumulative / total_weight
        running, best, best_err = 0, 0, float("inf")
        for j, w in enumerate(widths, start=1):
            running += w
            err = abs(running - target)
            if err < best_err:
                best, best_err = j, err
        low = (cuts[-1] if cuts else 0) + 1
        high = len(units) - (count - 1 - k)
        cuts.append(min(max(best, low), high) if low <= high else min(low, len(units)))

    parts = []
    start = 0
    for cut in cuts + [len(units)]:
        piece = ""
        for unit, space in units[start:cut]:
            piece += (" " if space and piece else "") + unit
        parts.append(piece)
        start = max(start, cut)
    return parts


# --- Prompt and validation ------------------------------------------------------

def sentence_mode_rules(target_lang: str) -> str:
    target_name = _get_language_name(target_lang)
    return f"""

SENTENCE MODE:
Each item is one sentence (or a few short ones) that the video shows as several cues in a row. Translate the whole item as natural, grammatical {target_name}. Then divide YOUR translation into exactly as many "parts" as the item has cues, in order: part 1 is shown during cue 1, and so on.
- Keep each piece of meaning as close as {target_name} grammar allows to the cue where it is spoken, but prefer natural {target_name} over word-for-word alignment.
- Every part must be non-empty and fit that cue's max_chars.
- Return {{"groups": [{{"id": <same id>, "parts": ["...", "..."]}}]}} with one entry per item."""


def build_group_prompt(
    groups: dict[int, GroupRequest],
    prev_context: list[tuple[str, str]],
    next_context: list[str],
) -> str:
    parts = []
    if prev_context:
        parts.append("PREVIOUS SENTENCES (source => translation, context only, do NOT output):\n"
                     + "\n".join(f"{s} => {t}" for s, t in prev_context))
    if next_context:
        parts.append("NEXT SENTENCES (context only, do NOT output):\n" + "\n".join(next_context))
    rows = []
    for group_id, req in groups.items():
        cues = [
            {"seconds": round(sec, 1), "max_chars": mc, "text": txt}
            for txt, sec, mc in zip(req.texts, req.seconds, req.max_chars)
        ]
        rows.append(json.dumps({"id": group_id, "cues": cues}, ensure_ascii=False))
    parts.append("ITEMS TO TRANSLATE:\n" + "\n".join(rows))
    return "\n\n".join(parts)


def _result_for(req: GroupRequest, parts: list[str], extra_flags: list[str]) -> list[LineResult]:
    results = []
    for text, max_chars in zip(parts, req.max_chars):
        flags = list(extra_flags)
        if len(text) > max_chars * TOO_LONG_TOLERANCE:
            flags.append(TOO_LONG_FLAG)
        results.append(LineResult(text, flags))
    return results


def accept_groups(batch: GroupBatch, pending: dict[int, GroupRequest], target_lang: str):
    """Validate a batch of sentence translations; see run_with_retries."""
    accepted: dict[int, list[LineResult]] = {}
    rejected: dict[int, list[LineResult]] = {}
    if not ids_are_trustworthy(set(pending), [g.id for g in batch.groups]):
        return accepted, rejected

    for group in batch.groups:
        req = pending[group.id]
        parts = [p.strip() for p in group.parts]
        joined = " ".join(p for p in parts if p)
        if not joined:
            continue
        flags: list[str] = []
        if len(parts) != len(req.texts) or not all(parts):
            # Keep the translation, place it by timing instead of trusting the
            # model's division. Flagged so the reviewer checks the cut points.
            logger.info("Group %d: %d parts for %d cues, splitting by timing", group.id, len(parts), len(req.texts))
            parts = split_by_timing(joined, req.seconds)
            flags.append(TIMING_ESTIMATED_FLAG)

        problem = check_line(req.source, joined, target_lang)
        if problem:
            logger.info("Group %d rejected (%s): %r", group.id, problem, joined)
            rejected[group.id] = _result_for(req, parts, [CHECK_FLAG])
            continue
        accepted[group.id] = _result_for(req, parts, flags)
    return accepted, rejected


# --- Orchestration ----------------------------------------------------------------

def translate_in_sentences(
    segments: list,
    client: Any,
    target_lang: str,
    system_instruction: str,
    cache: DiskCache,
    sleep: Callable[[float], None] = time.sleep,
    progress_callback=None,
    budget: Callable[[float], int] | None = None,
    on_error: Callable[[Exception], None] | None = None,
) -> dict[int, LineResult]:
    """Translate `segments` sentence by sentence. Returns segment index -> result."""
    budget = budget or (lambda seconds: char_budget(seconds, target_lang))
    groups = group_into_sentences(segments)
    requests = {
        g + 1: GroupRequest(
            segment_indices=indices,
            texts=[segments[i].text for i in indices],
            seconds=[segments[i].end - segments[i].start for i in indices],
            max_chars=[budget(segments[i].end - segments[i].start) for i in indices],
        )
        for g, indices in enumerate(groups)
    }
    instruction = system_instruction + sentence_mode_rules(target_lang)

    # Batches hold whole groups, about TRANSLATION_BATCH_SIZE cues each.
    batches: list[list[int]] = [[]]
    cues_in_batch = 0
    for group_id, req in requests.items():
        if cues_in_batch >= TRANSLATION_BATCH_SIZE:
            batches.append([])
            cues_in_batch = 0
        batches[-1].append(group_id)
        cues_in_batch += len(req.texts)

    done: dict[int, list[LineResult]] = {}
    for b, group_ids in enumerate(batches):
        if progress_callback:
            progress_callback(
                f"Translating sentences, batch {b + 1}/{len(batches)}...",
                0.05 + 0.95 * b / len(batches),
            )
        batch = {gid: requests[gid] for gid in group_ids}
        first = group_ids[0]
        prev_context = [
            (requests[g].source, " ".join(r.text for r in done[g]))
            for g in range(max(1, first - CONTEXT_GROUPS), first) if g in done
        ]
        last = group_ids[-1]
        next_context = [requests[g].source for g in range(last + 1, last + 1 + CONTEXT_GROUPS) if g in requests]

        def build_prompt(pending: dict[int, GroupRequest]) -> str:
            return build_group_prompt(pending, prev_context, next_context)

        key = make_key("sentences-v1", GEMINI_MODEL, target_lang, instruction, build_prompt(batch))
        cached = cache.get("translation", key)
        if cached is not None:
            results = {int(k): [LineResult(p["text"], p["flags"]) for p in v] for k, v in cached.items()}
        else:
            results = run_with_retries(
                batch,
                lambda pending: _generate(client, build_prompt(pending), GroupBatch, instruction),
                lambda response, pending: accept_groups(response, pending, target_lang),
                sleep=sleep,
                on_error=on_error,
            )
            if len(results) == len(batch):
                cache.set("translation", key, {
                    k: [{"text": r.text, "flags": r.flags} for r in v] for k, v in results.items()
                })
        done.update(results)

    by_segment: dict[int, LineResult] = {}
    for group_id, parts in done.items():
        for seg_index, result in zip(requests[group_id].segment_indices, parts):
            by_segment[seg_index] = result
    return by_segment


def absorb_empty_cues(segments: list) -> list:
    """
    A cue whose part came back empty (the translation had fewer words than
    cues) is folded into the previous cue, so no blank subtitle is shown and
    no screen time is lost.
    """
    result = []
    for seg in segments:
        if seg.text.strip() or not result:
            result.append(seg)
            continue
        prev = result[-1]
        prev.end = seg.end
        if getattr(seg, "source_text", ""):
            prev.source_text = f"{prev.source_text} {seg.source_text}".strip()
        for flag in seg.flags:
            if flag not in prev.flags:
                prev.flags.append(flag)
    if result and not result[0].text.strip() and len(result) > 1:
        # Leading empty cue: give its time to the next one instead.
        first, second = result[0], result[1]
        second.start = first.start
        second.source_text = f"{first.source_text} {second.source_text}".strip()
        result = result[1:]
    return result
