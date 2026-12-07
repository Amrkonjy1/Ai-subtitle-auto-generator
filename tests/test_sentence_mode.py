import json
from types import SimpleNamespace

from auto_subtitler.sentence_mode import (
    TIMING_ESTIMATED_FLAG, absorb_empty_cues, group_into_sentences, split_by_timing,
)
from tests.fakes import FakeGemini, gemini_error
from auto_subtitler.transcriber import TranscriptSegment
from auto_subtitler.translator import CHECK_FLAG, UNTRANSLATED_FLAG, translate_segments

NO_SLEEP = lambda s: None


def seg(start, end, text):
    return TranscriptSegment(start, end, text)


def items_in_prompt(prompt):
    section = prompt.split("ITEMS TO TRANSLATE:", 1)[1]
    return [json.loads(row) for row in section.splitlines() if row.startswith("{")]


def group_response(groups):
    return SimpleNamespace(parsed=None, text=json.dumps(
        {"groups": [{"id": i, "parts": parts} for i, parts in groups]}, ensure_ascii=False))


# --- grouping ---------------------------------------------------------------

def test_fragments_are_grouped_until_the_sentence_ends():
    segments = [
        seg(0, 2, "Today we're going to talk about"),
        seg(2, 4, "how to make bread"),
        seg(4, 6, "at home."),
        seg(6, 8, "It's easy!"),
    ]
    assert group_into_sentences(segments) == [[0, 1, 2], [3]]


def test_long_pause_closes_a_group_without_punctuation():
    segments = [seg(0, 2, "and then"), seg(5, 7, "we left")]
    assert group_into_sentences(segments) == [[0], [1]]


def test_run_on_speech_is_capped_by_cue_count():
    segments = [seg(i, i + 1, f"word{i}") for i in range(9)]
    groups = group_into_sentences(segments, max_cues=4)
    assert groups == [[0, 1, 2, 3], [4, 5, 6, 7], [8]]


def test_cjk_and_arabic_sentence_marks_end_groups():
    assert group_into_sentences([seg(0, 1, "行きましょう。"), seg(1, 2, "はい")]) == [[0], [1]]
    assert group_into_sentences([seg(0, 1, "هل أنت بخير؟"), seg(1, 2, "نعم")]) == [[0], [1]]


# --- split by timing ---------------------------------------------------------

def test_split_follows_durations_and_keeps_every_word():
    text = "one two three four five six seven eight nine ten"
    parts = split_by_timing(text, [1.0, 4.0])
    assert " ".join(parts).split() == text.split()
    assert len(parts[0].split()) < len(parts[1].split())
    assert all(parts)


def test_split_without_spaces_keeps_every_character():
    text = "今日はとても良い天気ですね明日も晴れるといいですね"
    parts = split_by_timing(text, [1, 1, 1])
    assert "".join(parts) == text
    assert all(parts)


def test_split_with_fewer_words_than_cues_leaves_empty_parts():
    parts = split_by_timing("Yes", [1, 1])
    assert "".join(parts) == "Yes" and len(parts) == 2


def test_empty_cues_are_folded_into_the_previous_one():
    a, b, c = seg(0, 1, "نعم"), seg(1, 2, ""), seg(2, 3, "لا")
    a.source_text, b.source_text, c.source_text = "Yes", "indeed", "No"
    out = absorb_empty_cues([a, b, c])
    assert [(s.start, s.end, s.text) for s in out] == [(0, 2, "نعم"), (2, 3, "لا")]
    assert out[0].source_text == "Yes indeed"


# --- translate_segments(mode="sentences") ------------------------------------

def _segments():
    return [
        seg(0.0, 2.0, "Today we're going to talk about"),
        seg(2.0, 4.0, "how to make bread at home."),
        seg(4.0, 6.0, "Let's start."),
    ]


def test_sentence_is_sent_as_one_item_and_parts_keep_original_timings():
    def answer(prompt):
        items = items_in_prompt(prompt)
        assert [len(i["cues"]) for i in items] == [2, 1]
        assert items[0]["cues"][0]["max_chars"] == 34
        return group_response([(1, ["سنتحدث اليوم عن طريقة", "صنع الخبز في المنزل."]), (2, ["لنبدأ."])])

    client = FakeGemini([answer])
    out = translate_segments(_segments(), "en", "ar", client=client, sleep=NO_SLEEP, use_brief=False, mode="sentences")
    assert [(s.start, s.end, s.text) for s in out] == [
        (0.0, 2.0, "سنتحدث اليوم عن طريقة"), (2.0, 4.0, "صنع الخبز في المنزل."), (4.0, 6.0, "لنبدأ."),
    ]
    assert all(not s.flags for s in out)
    assert "SENTENCE MODE" in client.configs[0]["system_instruction"]


def test_wrong_number_of_parts_is_split_by_timing_and_flagged():
    client = FakeGemini([group_response([(1, ["سنتحدث اليوم عن طريقة صنع الخبز في المنزل."]), (2, ["لنبدأ."])])])
    out = translate_segments(_segments(), "en", "ar", client=client, sleep=NO_SLEEP, use_brief=False, mode="sentences")
    assert " ".join(s.text for s in out[:2]).split() == "سنتحدث اليوم عن طريقة صنع الخبز في المنزل.".split()
    assert all(TIMING_ESTIMATED_FLAG in s.flags for s in out[:2])
    assert out[2].flags == []


def test_renumbered_groups_are_rejected_and_reasked():
    client = FakeGemini([
        group_response([(0, ["x", "y"]), (1, ["z"])]),             # renumbered from 0
        group_response([(1, ["أ", "ب"]), (2, ["ج"])]),
    ])
    out = translate_segments(_segments(), "en", "ar", client=client, sleep=NO_SLEEP, use_brief=False, mode="sentences")
    assert [s.text for s in out] == ["أ", "ب", "ج"]


def test_untranslatable_group_keeps_source_and_flags_every_cue():
    client = FakeGemini([group_response([(2, ["لنبدأ."])])] + [gemini_error(429)] * 3)
    out = translate_segments(_segments(), "en", "ar", client=client, sleep=NO_SLEEP, use_brief=False, mode="sentences")
    assert out[0].text == "Today we're going to talk about"
    assert UNTRANSLATED_FLAG in out[0].flags and UNTRANSLATED_FLAG in out[1].flags
    assert out[2].text == "لنبدأ."


def test_group_left_in_english_is_reasked_then_flagged():
    english = group_response([(1, ["Today we're going to talk about", "how to make bread at home."]), (2, ["لنبدأ."])])
    again = group_response([(1, ["Today we're going to talk about", "how to make bread at home."])])
    client = FakeGemini([english, again, again, again])
    out = translate_segments(_segments(), "en", "ar", client=client, sleep=NO_SLEEP, use_brief=False, mode="sentences")
    assert CHECK_FLAG in out[0].flags and CHECK_FLAG in out[1].flags
