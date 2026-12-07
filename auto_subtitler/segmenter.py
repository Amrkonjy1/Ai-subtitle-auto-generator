"""
Re-cut Whisper's segments into subtitle cues at natural boundaries.

Why: Whisper segments end where its decoder window ends, not where the
speaker ends a sentence. In a real test, "...Welcome to Egypt and land like
nowhere" was one cue and "else on earth. Egypt is a country..." the next, so
both the reader and the translator got half-sentences. Translating a
fragment is where most grammar errors in the target language came from.

How: every token of the transcript carries its own time (from Whisper's
word timestamps, see transcriber.align_words). Cues are rebuilt from the
tokens with the rules professional subtitle guidelines use:

  - a cue ends at the end of a sentence, so sentences are not split when
    they fit on screen;
  - a cue never exceeds `max_chars` (two lines at the video's line width)
    or MAX_CUE_SECONDS; a sentence that does not fit is split into balanced
    parts, preferably after a comma, semicolon or colon, else before a word
    that starts a clause ("and", "but", "which"...), never leaving a
    one-word orphan when a balanced cut exists;
  - a pause longer than MAX_PAUSE_SECONDS ends the cue, because the next
    words belong to a new thought (and showing text over silence is wrong);
  - very short sentences ("Yes. Of course.") share a cue instead of
    flashing by.

Then the timing is polished: cues linger up to LINGER_SECONDS after the
last word, are at least MIN_CUE_SECONDS long when the gap allows, and keep
a small gap before the next cue so the change is visible.

Segments without token timings (scripts written without spaces, or a
response without word timestamps) are kept exactly as Whisper cut them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .srt_generator import _text_width
from .transcriber import TranscriptSegment

MAX_CUE_SECONDS = 7.0       # Netflix and BBC guidelines: at most ~7 s on screen
MIN_CUE_SECONDS = 1.0       # shorter cues cannot be read
MAX_PAUSE_SECONDS = 1.0     # a pause this long starts a new cue
LINGER_SECONDS = 0.5        # keep text up a little after the last word
MIN_GAP_SECONDS = 0.08      # ~2 frames between cues so the change is visible
SHORT_SENTENCE_RATIO = 1 / 3  # a sentence shorter than this share of max_chars may share a cue

_SENTENCE_END = re.compile(r"[.!?…。！？؟।]['\"”’»)\]」』]*$")
_CLAUSE_END = re.compile(r"[,;:،؛—–]['\"”’»)\]]*$")
_WORD = re.compile(r"[\W_]+", re.UNICODE)


@dataclass
class _Token:
    text: str
    start: float
    end: float
    flags: list[str] = field(default_factory=list)


def _width(tokens: list[_Token]) -> int:
    return _text_width(" ".join(t.text for t in tokens))


def _to_segment(tokens: list[_Token]) -> TranscriptSegment:
    flags: list[str] = []
    for tok in tokens:
        for flag in tok.flags:
            if flag not in flags:
                flags.append(flag)
    return TranscriptSegment(
        start=tokens[0].start,
        end=tokens[-1].end,
        text=" ".join(t.text for t in tokens),
        flags=flags,
        words=[[t.text, t.start, t.end] for t in tokens],
    )


# Words a clause usually starts with: cutting before them reads naturally.
_CLAUSE_STARTERS = {
    "and", "but", "or", "so", "because", "which", "that", "who", "whom", "whose", "when", "where",
    "while", "if", "then", "although", "though", "since", "until", "unless", "as", "after", "before",
    "y", "pero", "o", "que", "porque", "cuando", "donde", "et", "mais", "ou", "parce", "quand", "où",
    "und", "aber", "oder", "weil", "dass", "wenn", "als", "e", "ma", "perché", "quando", "mas", "quando",
}
CUT_PENALTY_CLAUSE = 0.0    # after , ; : and similar
CUT_PENALTY_STARTER = 0.15  # before "and", "but", "which"...
CUT_PENALTY_PLAIN = 0.4     # anywhere else
PAUSE_BONUS_SECONDS = 0.25  # a short pause between the words also marks a boundary


def _cut_cost(tokens: list[_Token], i: int) -> float:
    """Cost of cutting between tokens[i-1] and tokens[i]: imbalance plus boundary quality."""
    left, right = _width(tokens[:i]), _width(tokens[i:])
    imbalance = abs(left - right) / max(left + right, 1)
    before = tokens[i - 1].text
    after = _WORD.sub("", tokens[i].text).lower()
    if _CLAUSE_END.search(before) or _SENTENCE_END.search(before):
        penalty = CUT_PENALTY_CLAUSE
    elif after in _CLAUSE_STARTERS:
        penalty = CUT_PENALTY_STARTER
    else:
        penalty = CUT_PENALTY_PLAIN
    if tokens[i].start - tokens[i - 1].end >= PAUSE_BONUS_SECONDS:
        penalty -= 0.1
    return imbalance + penalty


def _fits(tokens: list[_Token], max_chars: int) -> bool:
    return _width(tokens) <= max_chars and tokens[-1].end - tokens[0].start <= MAX_CUE_SECONDS


def _split_long(tokens: list[_Token], max_chars: int) -> list[list[_Token]]:
    """Split a sentence that does not fit into balanced cues, cutting at the best boundary."""
    if len(tokens) < 2 or _fits(tokens, max_chars):
        return [tokens]
    best = min(range(1, len(tokens)), key=lambda i: _cut_cost(tokens, i))
    return _split_long(tokens[:best], max_chars) + _split_long(tokens[best:], max_chars)


def _sentences(tokens: list[_Token]) -> list[list[_Token]]:
    """Split at sentence ends and at pauses long enough to start a new thought."""
    sentences: list[list[_Token]] = []
    current: list[_Token] = []
    for tok in tokens:
        if current and tok.start - current[-1].end > MAX_PAUSE_SECONDS:
            sentences.append(current)
            current = []
        current.append(tok)
        if _SENTENCE_END.search(tok.text):
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences


def _cut_tokens(tokens: list[_Token], max_chars: int) -> list[list[_Token]]:
    """Split one stretch of timed tokens into cues (see module docstring)."""
    cues: list[list[_Token]] = []
    for sentence in _sentences(tokens):
        for cue in _split_long(sentence, max_chars):
            prev = cues[-1] if cues else None
            # Very short sentences ("Yes. Of course.") share a cue when they fit together.
            if (
                prev is not None
                and _SENTENCE_END.search(prev[-1].text)
                and min(_width(prev), _width(cue)) < max_chars * SHORT_SENTENCE_RATIO
                and min(prev[-1].end - prev[0].start, cue[-1].end - cue[0].start) < MIN_CUE_SECONDS * 1.5
                and cue[0].start - prev[-1].end <= MAX_PAUSE_SECONDS
                and _fits(prev + cue, max_chars)
            ):
                cues[-1] = prev + cue
            else:
                cues.append(cue)
    return cues


def polish_timing(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Linger after the last word, enforce a minimum duration, keep a visible gap."""
    for i, seg in enumerate(segments):
        limit = segments[i + 1].start - MIN_GAP_SECONDS if i + 1 < len(segments) else float("inf")
        target = max(seg.end + LINGER_SECONDS, seg.start + MIN_CUE_SECONDS)
        seg.end = max(seg.end, min(target, limit))
    return segments


def resegment(segments: list[TranscriptSegment], max_chars: int) -> list[TranscriptSegment]:
    """
    Rebuild cues from token timings. Segments without them pass through
    unchanged and also end the stretch before them, so text never moves
    across such a segment.
    """
    result: list[TranscriptSegment] = []
    stretch: list[_Token] = []

    def flush() -> None:
        if stretch:
            result.extend(_to_segment(cue) for cue in _cut_tokens(stretch, max_chars))
            stretch.clear()

    for seg in segments:
        usable = seg.words and all(_text_width(w[0]) <= max_chars for w in seg.words)
        if not usable:
            flush()
            result.append(seg)
            continue
        for text, start, end in seg.words:
            stretch.append(_Token(text, float(start), float(end), list(seg.flags)))
    flush()
    return polish_timing(result)
