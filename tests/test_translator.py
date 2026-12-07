from types import SimpleNamespace

import pytest

from tests.fakes import (
    FakeGemini, brief_response, echo_translation, gemini_error, gemini_response,
    ids_in_prompt, lines_in_prompt,
)
from auto_subtitler.transcriber import TranscriptSegment
from auto_subtitler.translator import (
    CHECK_FLAG, TOO_LONG_FLAG, UNTRANSLATED_FLAG,
    LineRequest, TranslatedLine, TranslationError,
    build_system_instruction, check_line, translate_lines, translate_segments, validate_batch,
)

NO_SLEEP = lambda seconds: None


def _segments(n, seconds=2.0):
    return [TranscriptSegment(i * seconds, (i + 1) * seconds, f"line {i + 1}") for i in range(n)]


def _requests(texts, max_chars=40):
    return {i + 1: LineRequest(text=t, seconds=2.0, max_chars=max_chars) for i, t in enumerate(texts)}


def _prompt(pending):
    import json
    return "LINES TO TRANSLATE:\n" + "\n".join(
        json.dumps({"id": i, "text": r.text, "max_chars": r.max_chars}) for i, r in pending.items()
    )


def _translate(client, texts, target="es", **kw):
    return translate_lines(client, _requests(texts, **kw), _prompt, target, sleep=NO_SLEEP)


# --- validate_batch --------------------------------------------------------

def test_validate_batch_accepts_matching_ids_in_any_order():
    returned = [TranslatedLine(id=3, text="c"), TranslatedLine(id=2, text="b")]
    assert validate_batch({2, 3}, returned) == {2: "b", 3: "c"}


def test_validate_batch_rejects_renumbered_response():
    # We asked for 1..3; the model counted from 0. Accepting ids 1 and 2
    # would put every line under the previous line's timestamps.
    returned = [TranslatedLine(id=i, text=f"x{i}") for i in range(0, 3)]
    assert validate_batch({1, 2, 3}, returned) == {}


def test_validate_batch_rejects_duplicate_ids():
    returned = [TranslatedLine(id=1, text="a"), TranslatedLine(id=1, text="b")]
    assert validate_batch({1, 2}, returned) == {}


def test_validate_batch_drops_empty_translations_only():
    returned = [TranslatedLine(id=1, text="  "), TranslatedLine(id=2, text="ok")]
    assert validate_batch({1, 2}, returned) == {2: "ok"}


# --- check_line --------------------------------------------------------------

def test_check_line_rejects_english_left_in_arabic_output():
    assert check_line("Let's get started", "Let's get started", "ar") == "not in the target script"


def test_check_line_rejects_copied_sentence_but_allows_short_names():
    assert check_line("we are going home now", "we are going home now", "es") == "identical to the source"
    assert check_line("Netflix!", "Netflix!", "es") is None


# --- translate_lines -------------------------------------------------------

def test_missing_lines_are_re_asked_alone():
    client = FakeGemini([gemini_response([(1, "uno")]), gemini_response([(2, "dos")])])
    result = _translate(client, ["one", "two"])
    assert {k: v.text for k, v in result.items()} == {1: "uno", 2: "dos"}
    assert ids_in_prompt(client.prompts[1]) == [2]


def test_untranslated_line_is_re_asked_and_then_accepted():
    client = FakeGemini([
        gemini_response([(1, "Welcome back everyone")]),   # left in English
        gemini_response([(1, "أهلاً بكم من جديد")]),
    ])
    result = _translate(client, ["Welcome back everyone"], target="ar")
    assert result[1].text == "أهلاً بكم من جديد"
    assert result[1].flags == []


def test_line_that_keeps_failing_checks_is_kept_with_review_flag():
    stubborn = lambda p: gemini_response([(1, "we are going home")])
    client = FakeGemini([stubborn] * 4)
    result = _translate(client, ["we are going home"])
    assert result[1].text == "we are going home"
    assert result[1].flags == [CHECK_FLAG]


def test_translation_far_over_budget_is_flagged():
    client = FakeGemini([gemini_response([(1, "x" * 60)])])
    result = _translate(client, ["short"], max_chars=20)
    assert result[1].flags == [TOO_LONG_FLAG]


def test_rate_limit_on_last_attempt_returns_no_placeholder():
    # Regression: a 429 on the final retry used to return
    # "[Translation failed]" for every line, which then got burned in.
    client = FakeGemini([gemini_error(429)] * 4)
    assert _translate(client, ["a", "b"]) == {}


def test_rate_limit_backs_off_then_succeeds():
    waits = []
    client = FakeGemini([gemini_error(429), echo_translation()])
    result = translate_lines(client, _requests(["a"]), _prompt, "es", sleep=waits.append)
    assert result[1].text == "T:1"
    assert len(waits) == 1 and waits[0] >= 10


def test_non_retryable_error_fails_fast():
    client = FakeGemini([gemini_error(403)])
    with pytest.raises(TranslationError):
        _translate(client, ["a"])
    assert len(client.prompts) == 1


def test_malformed_json_is_retried():
    client = FakeGemini([SimpleNamespace(parsed=None, text="not json"), echo_translation()])
    assert _translate(client, ["a"])[1].text == "T:1"


# --- translate_segments ----------------------------------------------------

def test_translate_segments_uses_global_ids_across_batches(monkeypatch):
    from auto_subtitler import translator
    monkeypatch.setattr(translator, "TRANSLATION_BATCH_SIZE", 2)
    client = FakeGemini([echo_translation(), echo_translation()])
    segments = translate_segments(_segments(4), "en", "es", client=client, sleep=NO_SLEEP, use_brief=False)
    assert [s.text for s in segments] == ["T:1", "T:2", "T:3", "T:4"]
    assert [s.source_text for s in segments] == ["line 1", "line 2", "line 3", "line 4"]
    assert ids_in_prompt(client.prompts[1]) == [3, 4]


def test_each_line_carries_its_timing_budget():
    client = FakeGemini([echo_translation()])
    segs = [TranscriptSegment(0.0, 1.0, "short one"), TranscriptSegment(1.0, 4.0, "longer one")]
    translate_segments(segs, "en", "es", client=client, sleep=NO_SLEEP, use_brief=False)
    sent = lines_in_prompt(client.prompts[0])
    assert [(l["seconds"], l["max_chars"]) for l in sent] == [(1.0, 17), (3.0, 51)]


def test_renumbered_batch_never_shifts_lines():
    def renumbered(prompt):
        ids = ids_in_prompt(prompt)
        return gemini_response([(k, f"mal{k}") for k in range(len(ids))])

    # First answer translates line 1 correctly; every retry for lines 2-3 is
    # renumbered and must be rejected.
    client = FakeGemini([lambda p: gemini_response([(1, "uno")])] + [renumbered] * 3)
    out = translate_segments(_segments(3), "en", "es", client=client, sleep=NO_SLEEP, use_brief=False)
    assert out[0].text == "uno"
    assert [s.text for s in out[1:]] == ["line 2", "line 3"]
    assert all(UNTRANSLATED_FLAG in s.flags for s in out[1:])
    assert UNTRANSLATED_FLAG not in out[0].flags


def test_translate_segments_raises_when_nothing_could_be_translated():
    client = FakeGemini([gemini_error(429)] * 4)
    with pytest.raises(TranslationError):
        translate_segments(_segments(2), "en", "es", client=client, sleep=NO_SLEEP, use_brief=False)


def test_same_language_skips_the_api():
    client = FakeGemini([])
    segs = translate_segments(_segments(2), "en", "en", client=client)
    assert [s.text for s in segs] == ["line 1", "line 2"]
    assert client.prompts == []


def test_previous_context_includes_source_and_translation(monkeypatch):
    from auto_subtitler import translator
    monkeypatch.setattr(translator, "TRANSLATION_BATCH_SIZE", 2)
    client = FakeGemini([echo_translation(), echo_translation()])
    translate_segments(_segments(4), "en", "es", client=client, sleep=NO_SLEEP, use_brief=False)
    assert "line 2 => T:2" in client.prompts[1]


# --- brief -------------------------------------------------------------------

def test_brief_glossary_is_sent_with_every_batch(monkeypatch):
    from auto_subtitler import translator
    monkeypatch.setattr(translator, "TRANSLATION_BATCH_SIZE", 2)
    client = FakeGemini([brief_response(), echo_translation(), echo_translation()])
    translate_segments(_segments(4), "en", "es", client=client, sleep=NO_SLEEP, user_terms="Marco")
    assert "Marco" in client.prompts[0]                      # user terms reach the brief
    for config in client.configs[1:]:
        assert "Marco => ماركو" in config["system_instruction"]


def test_failed_brief_does_not_stop_translation():
    client = FakeGemini([gemini_error(500), echo_translation()])
    segs = translate_segments(_segments(1), "en", "es", client=client, sleep=NO_SLEEP)
    assert segs[0].text == "T:1"


def test_system_instruction_has_language_conventions():
    text = build_system_instruction("en", "ar", None)
    assert "Modern Standard Arabic" in text
    assert "max_chars" in text


# --- model fallback and error messages ---------------------------------------

def test_overloaded_primary_model_falls_back_without_losing_lines(monkeypatch):
    from google.genai import errors as genai_errors
    from auto_subtitler import translator
    from auto_subtitler.gemini_models import ModelChain

    monkeypatch.setattr(translator, "MODEL_CHAIN", ModelChain(["big", "lite"]))
    overloaded = genai_errors.ServerError(503, {"error": {"code": 503, "message": "high demand"}})
    client = FakeGemini([overloaded, echo_translation()])
    models = []
    original = client.generate_content

    def record(model, contents, config=None):
        models.append(model)
        return original(model, contents, config)

    client.generate_content = record
    out = translate_segments(_segments(2), "en", "es", client=client, sleep=NO_SLEEP, use_brief=False)
    assert [s.text for s in out] == ["T:1", "T:2"]
    assert models == ["big", "lite"]


def test_nothing_translated_says_why_in_plain_words():
    from google.genai import errors as genai_errors
    overloaded = genai_errors.ServerError(503, {"error": {"code": 503, "message": "high demand"}})
    client = FakeGemini([overloaded] * 4)
    with pytest.raises(TranslationError, match="overloaded"):
        translate_segments(_segments(2), "en", "es", client=client, sleep=NO_SLEEP, use_brief=False)


def test_line_budget_is_capped_by_the_video_width():
    client = FakeGemini([echo_translation()])
    long_cue = [TranscriptSegment(0, 6, "a fairly long line of speech here")]
    translate_segments(long_cue, "en", "es", client=client, sleep=NO_SLEEP, use_brief=False, max_cue_chars=50)
    assert lines_in_prompt(client.prompts[0])[0]["max_chars"] == 50
