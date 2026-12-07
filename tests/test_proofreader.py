"""The editor pass fixes lines and never makes things worse."""
import json
from types import SimpleNamespace

from tests.fakes import FakeGemini, echo_translation, gemini_error
from auto_subtitler import cache as cache_mod
from auto_subtitler.proofreader import proofread_segments
from auto_subtitler.transcriber import TranscriptSegment
from auto_subtitler.translator import TOO_LONG_FLAG, UNTRANSLATED_FLAG, translate_segments

NO_SLEEP = lambda seconds: None
NO_CACHE = cache_mod.DiskCache("unused", enabled=False)


def _edits(*edits):
    payload = {"edits": [{"id": i, "text": t, "issue": issue} for i, t, issue in edits]}
    return SimpleNamespace(parsed=None, text=json.dumps(payload, ensure_ascii=False))


def _translated(pairs):
    segs = []
    for n, (src, tgt) in enumerate(pairs):
        seg = TranscriptSegment(n * 3.0, n * 3.0 + 3.0, tgt, source_text=src)
        segs.append(seg)
    return segs


def _run(segments, client, target="ar", budget=lambda s: 60):
    return proofread_segments(segments, client, "en", target, "SYSTEM", NO_CACHE, budget, NO_SLEEP)


def test_spelling_fix_is_applied_and_correct_lines_are_untouched():
    segs = _translated([("giant pyramids", "أهرمات ضخمة"), ("the Nile River", "نهر النيل")])
    client = FakeGemini([_edits((1, "أهرامات ضخمة", "spelling"))])
    assert _run(segs, client) == 1
    assert [s.text for s in segs] == ["أهرامات ضخمة", "نهر النيل"]
    # The reviewer sees source, current translation and budget for every line.
    assert '"source": "giant pyramids"' in client.prompts[0]
    assert "PROOFREADING TASK" in client.configs[0]["system_instruction"]


def test_edits_that_fail_the_checks_are_ignored():
    segs = _translated([("hello there my friend", "مرحبا يا صديقي"), ("good morning", "صباح الخير")])
    client = FakeGemini([_edits(
        (1, "hello there my friend", "copied source"),  # wrong script
        (7, "شيء", "unknown id"),
        (2, "صباح الخير " * 20, "far too long"),
    )])
    assert _run(segs, client) == 0
    assert [s.text for s in segs] == ["مرحبا يا صديقي", "صباح الخير"]


def test_untranslated_lines_are_not_sent():
    segs = _translated([("one", "uno"), ("two", "two")])
    segs[1].flags.append(UNTRANSLATED_FLAG)
    client = FakeGemini([_edits()])
    _run(segs, client, target="es")
    assert '"source": "two"' not in client.prompts[0]


def test_a_failing_proofread_keeps_the_translation():
    segs = _translated([("one", "uno")])
    client = FakeGemini([gemini_error(403)])
    assert _run(segs, client, target="es") == 0
    assert segs[0].text == "uno"


def test_a_shortened_line_loses_its_too_long_flag():
    segs = _translated([("a long sentence", "una frase muy muy larga que no cabe")])
    segs[0].flags.append(TOO_LONG_FLAG)
    client = FakeGemini([_edits((1, "una frase larga", "too long"))])
    _run(segs, client, target="es", budget=lambda s: 20)
    assert segs[0].flags == []


def test_translate_segments_runs_the_proofreader_when_enabled():
    segs = [TranscriptSegment(0, 2, "line 1"), TranscriptSegment(2, 4, "line 2")]
    client = FakeGemini([echo_translation(), _edits((2, "T:2 corregido", "grammar"))])
    out = translate_segments(segs, "en", "es", client=client, sleep=NO_SLEEP, use_brief=False, proofread=True)
    assert [s.text for s in out] == ["T:1", "T:2 corregido"]
