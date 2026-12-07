"""Cues are re-cut at sentence and clause boundaries from word timings."""
from auto_subtitler.segmenter import MAX_CUE_SECONDS, MIN_CUE_SECONDS, resegment
from auto_subtitler.transcriber import TranscriptSegment, align_words


def _timed(start, end, text):
    """A Whisper-like segment whose words (punctuation stripped) share the time evenly."""
    tokens = text.split()
    step = (end - start) / len(tokens)
    words = [(t.strip(".,?!").lower(), start + i * step, start + (i + 1) * step - 0.05) for i, t in enumerate(tokens)]
    return TranscriptSegment(start, end, text, words=[list(w) for w in align_words(text, words, start, end)])


def test_sentence_split_across_whisper_segments_is_joined():
    # Regression from a real run: "...land like nowhere" / "else on earth. Egypt is..."
    segments = [
        _timed(0, 4, "Welcome to Egypt and land like nowhere"),
        _timed(4, 8, "else on earth. Egypt is a country of wonders."),
    ]
    texts = [c.text for c in resegment(segments, max_chars=84)]
    assert texts == ["Welcome to Egypt and land like nowhere else on earth.", "Egypt is a country of wonders."]


def test_long_sentence_is_split_at_a_comma_not_mid_phrase():
    text = "When we arrived in the old city after a very long drive, the markets were already closing for the night"
    cues = resegment([_timed(0, 6, text)], max_chars=74)
    assert [c.text for c in cues] == [
        "When we arrived in the old city after a very long drive,",
        "the markets were already closing for the night",
    ]


def test_no_one_word_orphan_when_a_sentence_barely_overflows():
    text = "so make sure to watch all the episodes and this adventure is just the beginning"
    cues = resegment([_timed(0, 5, text)], max_chars=74)
    assert len(cues) == 2
    assert all(len(c.text.split()) >= 3 for c in cues)
    assert cues[1].text.startswith("and ")


def test_every_word_is_kept_in_order():
    segments = [_timed(0, 3, "One two three, four five."), _timed(3, 9, "Six seven eight nine ten eleven twelve.")]
    out = resegment(segments, max_chars=20)
    assert " ".join(c.text for c in out).split() == "One two three, four five. Six seven eight nine ten eleven twelve.".split()
    assert all(len(c.text) <= 20 for c in out)


def test_cue_never_exceeds_max_duration():
    slow = _timed(0, 20, "this is said very slowly and goes on for a long time without any punctuation at all")
    for cue in resegment([slow], max_chars=200):
        assert cue.end - cue.start <= MAX_CUE_SECONDS + 0.5  # + linger


def test_long_pause_starts_a_new_cue():
    a = _timed(0, 1.5, "and then")
    b = _timed(4.0, 5.5, "nothing happened")
    assert [c.text for c in resegment([a, b], max_chars=84)] == ["and then", "nothing happened"]


def test_short_cues_get_minimum_duration_and_keep_a_gap():
    a = _timed(0.0, 0.4, "Yes!")
    b = _timed(3.0, 4.0, "That is right.")
    out = resegment([a, b], max_chars=84)
    assert out[0].end - out[0].start >= MIN_CUE_SECONDS
    assert out[0].end < out[1].start


def test_segments_without_word_timings_pass_through():
    plain = TranscriptSegment(0, 2, "今日はいい天気ですね。")
    assert [c.text for c in resegment([plain], max_chars=40)] == ["今日はいい天気ですね。"]


def test_flags_follow_their_words():
    seg = _timed(0, 3, "mumbled words here.")
    seg.flags = ["unclear audio"]
    out = resegment([seg, _timed(3, 6, "Clear speech now.")], max_chars=84)
    assert out[0].flags == ["unclear audio"]
    assert out[1].flags == []


def test_align_words_keeps_punctuation_and_interpolates_unmatched_tokens():
    words = [("hello", 0.0, 0.5), ("world", 0.6, 1.0), ("again", 2.0, 2.5)]
    aligned = align_words("Hello, world! Oh, again.", words, 0.0, 3.0)
    assert [t for t, _, _ in aligned] == ["Hello,", "world!", "Oh,", "again."]
    oh = aligned[2]
    assert 1.0 <= oh[1] <= oh[2] <= 2.0  # placed between its neighbours
