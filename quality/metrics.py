"""
Subtitle quality metrics.

Two kinds of measurement, because they answer different questions:

* Reference-based (needs a human subtitle file for the same clip):
  chrF, a character n-gram F-score. It is the standard automatic metric for
  morphologically rich languages such as Arabic or Turkish, where word-level
  BLEU punishes every prefix and suffix difference. Two flavours:
    - chrf_document: all text in order. Measures wording only.
    - chrf_timed: text compared per time window. Also drops when lines land
      under the wrong timestamps, which is exactly the "drift" bug class.

* Reference-free (works on any output):
  reading speed (characters per second), line length, line count, and
  lines whose script does not match the target language (left untranslated).

None of these replaces watching the video. They make regressions visible and
let two prompt or model variants be compared on numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import pysrt
from sacrebleu.metrics import CHRF

from auto_subtitler.languages import reading_speed_limit, script_matches
from auto_subtitler.srt_generator import _text_width

# Common professional limits: reading speed per language comes from
# languages.reading_speed_limit (17 cps for alphabetic scripts), and
# 42 columns per line, where CJK characters count as two columns.
MAX_LINE_WIDTH = 42
MAX_LINES = 2
TIMED_WINDOW_SECONDS = 30.0


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return max(self.end - self.start, 0.001)

    @property
    def flat_text(self) -> str:
        return " ".join(self.text.split())


def load_srt(path: str) -> list[Cue]:
    return cues_from_srt(pysrt.open(path, encoding="utf-8"))


def parse_srt(text: str) -> list[Cue]:
    return cues_from_srt(pysrt.from_string(text))


def cues_from_srt(items) -> list[Cue]:
    return [
        Cue(item.start.ordinal / 1000.0, item.end.ordinal / 1000.0, item.text)
        for item in items
        if item.text.strip()
    ]


@dataclass
class Report:
    cues: int
    cps_violations: int
    line_width_violations: int
    line_count_violations: int
    wrong_script_lines: int | None  # None when the target script is not checkable
    mean_cps: float
    chrf_document: float | None = None
    chrf_timed: float | None = None
    examples: dict[str, list[str]] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def reading_speed(cue: Cue) -> float:
    """Characters per second, counting spaces, as subtitle guidelines do."""
    return len(cue.flat_text) / cue.duration


def _windows(cues: list[Cue], seconds: float, count: int) -> list[str]:
    buckets = [[] for _ in range(count)]
    for cue in cues:
        midpoint = (cue.start + cue.end) / 2
        index = min(int(midpoint // seconds), count - 1)
        buckets[index].append(cue.flat_text)
    return [" ".join(bucket) for bucket in buckets]


def chrf_document(hypothesis: list[Cue], reference: list[Cue]) -> float:
    hyp = " ".join(c.flat_text for c in hypothesis)
    ref = " ".join(c.flat_text for c in reference)
    return round(CHRF().corpus_score([hyp], [[ref]]).score, 2)


def chrf_timed(hypothesis: list[Cue], reference: list[Cue], window: float = TIMED_WINDOW_SECONDS) -> float:
    end = max([c.end for c in hypothesis + reference] or [0.0])
    count = max(1, int(end // window) + 1)
    hyp = _windows(hypothesis, window, count)
    ref = _windows(reference, window, count)
    # Windows empty on both sides carry no information.
    pairs = [(h, r) for h, r in zip(hyp, ref) if h or r]
    if not pairs:
        return 0.0
    return round(CHRF().corpus_score([h for h, _ in pairs], [[r for _, r in pairs]]).score, 2)


def evaluate(
    hypothesis: list[Cue],
    target_lang: str | None,
    reference: list[Cue] | None = None,
    max_examples: int = 5,
) -> Report:
    """Score one subtitle track; reference-based scores only if a reference is given."""
    examples: dict[str, list[str]] = {"cps": [], "line_width": [], "line_count": [], "wrong_script": []}

    def note(kind: str, cue: Cue, detail: str) -> None:
        if len(examples[kind]) < max_examples:
            examples[kind].append(f"{cue.start:7.2f}s {detail}: {cue.flat_text[:80]}")

    cps_bad = width_bad = count_bad = 0
    script_bad = 0
    script_checkable = False
    speeds = []

    max_cps = reading_speed_limit(target_lang)
    for cue in hypothesis:
        cps = reading_speed(cue)
        speeds.append(cps)
        if cps > max_cps:
            cps_bad += 1
            note("cps", cue, f"{cps:.1f} cps")

        lines = cue.text.split("\n")
        if len(lines) > MAX_LINES:
            count_bad += 1
            note("line_count", cue, f"{len(lines)} lines")
        widest = max(_text_width(line) for line in lines)
        if widest > MAX_LINE_WIDTH:
            width_bad += 1
            note("line_width", cue, f"{widest} cols")

        matches = script_matches(cue.text, target_lang)
        if matches is not None:
            script_checkable = True
            if not matches:
                script_bad += 1
                note("wrong_script", cue, "wrong script")

    report = Report(
        cues=len(hypothesis),
        cps_violations=cps_bad,
        line_width_violations=width_bad,
        line_count_violations=count_bad,
        wrong_script_lines=script_bad if script_checkable else None,
        mean_cps=round(sum(speeds) / len(speeds), 2) if speeds else 0.0,
        examples={k: v for k, v in examples.items() if v},
    )
    if reference is not None:
        report.chrf_document = chrf_document(hypothesis, reference)
        report.chrf_timed = chrf_timed(hypothesis, reference)
    return report
