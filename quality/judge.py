"""
Model-as-judge rubric for fluency and accuracy.

chrF says how close the wording is to ONE human reference, but a good
translation can use different words. A second model reading source and
translation side by side catches what chrF cannot: wrong meaning, unnatural
phrasing, wrong register. It is noisier than chrF, so use it to compare
variants on the same clips, never as an absolute grade.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from auto_subtitler.config import GEMINI_JUDGE_MODEL
from quality.metrics import Cue
from auto_subtitler.translator import _get_language_name

MAX_PAIRS = 80


class JudgeScore(BaseModel):
    accuracy: int = Field(description="1-5: meaning preserved, nothing added or lost")
    fluency: int = Field(description="1-5: reads like natural, native subtitles")
    readability: int = Field(description="1-5: concise enough to read at subtitle speed")
    worst_lines: list[str] = Field(description="Up to 5 worst translations, quoted, with a short reason")
    summary: str


def align(source: list[Cue], target: list[Cue]) -> list[tuple[str, str]]:
    """Pair each target cue with the source text it overlaps most in time."""
    pairs = []
    for cue in target:
        best, best_overlap = "", 0.0
        for src in source:
            overlap = min(cue.end, src.end) - max(cue.start, src.start)
            if overlap > best_overlap:
                best, best_overlap = src.flat_text, overlap
        pairs.append((best, cue.flat_text))
    return pairs


def judge(client, source: list[Cue], target: list[Cue], source_lang: str, target_lang: str) -> JudgeScore:
    pairs = align(source, target)[:MAX_PAIRS]
    body = "\n".join(f"{i + 1}. {s}\n   => {t}" for i, (s, t) in enumerate(pairs))
    prompt = f"""You are a senior subtitle quality reviewer. Rate these {_get_language_name(source_lang)} to {_get_language_name(target_lang)} subtitle translations.
Score strictly, using the whole 1-5 range: 5 means a professional subtitler would ship it unchanged.

{body}"""
    response = client.models.generate_content(
        model=GEMINI_JUDGE_MODEL,
        contents=prompt,
        config={"response_mime_type": "application/json", "response_schema": JudgeScore},
    )
    if isinstance(getattr(response, "parsed", None), JudgeScore):
        return response.parsed
    return JudgeScore.model_validate_json(response.text)
