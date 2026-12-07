import pytest

from tests.fakes import FakeGemini, echo_translation, gemini_error, gemini_response, ids_in_prompt
from transcriber import TranscriptSegment
from translator import (
    TranslatedLine, TranslationError, UNTRANSLATED_FLAG,
    translate_lines, translate_segments, validate_batch,
)

NO_SLEEP = lambda seconds: None


def _segments(n):
    return [TranscriptSegment(float(i), float(i) + 1, f"line {i + 1}") for i in range(n)]


def _prompt(pending):
    return "LINES TO TRANSLATE\n" + "\n".join(f"{i}: {t}" for i, t in pending.items())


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


# --- translate_lines -------------------------------------------------------

def test_missing_lines_are_re_asked_alone():
    client = FakeGemini([
        gemini_response([(1, "one")]),         # line 2 missing
        gemini_response([(2, "two")]),
    ])
    result = translate_lines(client, {1: "a", 2: "b"}, _prompt, sleep=NO_SLEEP)
    assert result == {1: "one", 2: "two"}
    assert ids_in_prompt(client.prompts[1]) == [2]


def test_rate_limit_on_last_attempt_returns_no_placeholder():
    # Regression: a 429 on the final retry used to return
    # "[Translation failed]" for every line, which then got burned in.
    client = FakeGemini([gemini_error(429)] * 3)
    result = translate_lines(client, {1: "a", 2: "b"}, _prompt, max_attempts=3, sleep=NO_SLEEP)
    assert result == {}


def test_rate_limit_backs_off_then_succeeds():
    waits = []
    client = FakeGemini([gemini_error(429), echo_translation()])
    result = translate_lines(client, {1: "a"}, _prompt, sleep=waits.append)
    assert result == {1: "T:1"}
    assert len(waits) == 1 and waits[0] >= 10


def test_non_retryable_error_fails_fast():
    client = FakeGemini([gemini_error(403)])
    with pytest.raises(TranslationError):
        translate_lines(client, {1: "a"}, _prompt, sleep=NO_SLEEP)
    assert len(client.prompts) == 1


def test_malformed_json_is_retried():
    from types import SimpleNamespace
    client = FakeGemini([SimpleNamespace(parsed=None, text="not json"), echo_translation()])
    assert translate_lines(client, {1: "a"}, _prompt, sleep=NO_SLEEP) == {1: "T:1"}


# --- translate_segments ----------------------------------------------------

def test_translate_segments_uses_global_ids_across_batches(monkeypatch):
    import translator
    monkeypatch.setattr(translator, "TRANSLATION_BATCH_SIZE", 2)
    client = FakeGemini([echo_translation(), echo_translation()])
    segments = translate_segments(_segments(4), "en", "ar", client=client, sleep=NO_SLEEP)
    assert [s.text for s in segments] == ["T:1", "T:2", "T:3", "T:4"]
    assert ids_in_prompt(client.prompts[1]) == [3, 4]


def test_renumbered_batch_never_shifts_lines():
    # Model always answers with ids 0..n-1. Nothing may be applied, and the
    # lines keep their source text with a review flag.
    def renumbered(prompt):
        ids = ids_in_prompt(prompt)
        return gemini_response([(k, f"wrong{k}") for k in range(len(ids))])

    # First answer translates line 1 correctly; every retry for lines 2-3 is
    # renumbered and must be rejected.
    segs = _segments(3)
    client = FakeGemini([lambda p: gemini_response([(1, "uno")])] + [renumbered] * 3)
    out = translate_segments(segs, "en", "es", client=client, sleep=NO_SLEEP)
    assert out[0].text == "uno"
    assert [s.text for s in out[1:]] == ["line 2", "line 3"]
    assert all(UNTRANSLATED_FLAG in s.flags for s in out[1:])
    assert UNTRANSLATED_FLAG not in out[0].flags


def test_translate_segments_raises_when_nothing_could_be_translated():
    client = FakeGemini([gemini_error(429)] * 4)
    with pytest.raises(TranslationError):
        translate_segments(_segments(2), "en", "ar", client=client, sleep=NO_SLEEP)


def test_same_language_skips_the_api():
    client = FakeGemini([])
    segs = translate_segments(_segments(2), "en", "en", client=client)
    assert [s.text for s in segs] == ["line 1", "line 2"]
    assert client.prompts == []


def test_previous_context_includes_source_and_translation(monkeypatch):
    import translator
    monkeypatch.setattr(translator, "TRANSLATION_BATCH_SIZE", 2)
    client = FakeGemini([echo_translation(), echo_translation()])
    translate_segments(_segments(4), "en", "ar", client=client, sleep=NO_SLEEP)
    assert "line 2 => T:2" in client.prompts[1]
