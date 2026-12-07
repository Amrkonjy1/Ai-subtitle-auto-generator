from auto_subtitler.srt_generator import wrap_text, merge_short_segments, _text_width
from auto_subtitler.transcriber import TranscriptSegment


def _words(text):
    return text.split()


def test_short_text_is_unchanged():
    assert wrap_text("Hello there") == "Hello there"


def test_never_drops_words_when_text_overflows_two_lines():
    # Regression: the old implementation lost a word here ("dark").
    text = ("It was a dark and stormy night and the rain fell in torrents except "
            "at occasional intervals when it was checked by a violent gust")
    wrapped = wrap_text(text)
    assert _words(wrapped) == _words(text)
    assert len(wrapped.split("\n")) == 2


def test_repeated_words_are_neither_dropped_nor_duplicated():
    # Regression: words.index(word) found the FIRST "no" and mangled the tail.
    text = "no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no"
    wrapped = wrap_text(text)
    assert _words(wrapped) == _words(text)


def test_two_lines_are_balanced():
    text = "This sentence is a little too long to fit on one subtitle line"
    lines = wrap_text(text).split("\n")
    assert len(lines) == 2
    assert all(len(line) <= 42 for line in lines)
    assert abs(len(lines[0]) - len(lines[1])) <= 10


def test_existing_newlines_are_rewrapped_not_duplicated():
    assert wrap_text("Hello\nthere") == "Hello there"


def test_single_word_longer_than_a_line_is_kept_whole():
    word = "Pneumonoultramicroscopicsilicovolcanoconiosis-and-more"
    assert wrap_text(word) == word


def test_japanese_without_spaces_is_wrapped_and_keeps_every_character():
    text = "今日はとても良い天気ですね。明日も晴れるといいのですが、雨が降るかもしれません。"
    wrapped = wrap_text(text)
    lines = wrapped.split("\n")
    assert len(lines) == 2
    assert "".join(lines) == text
    assert all(_text_width(line) <= 42 for line in lines)
    # Punctuation sticks to the previous character, never starts a line.
    assert not lines[1].startswith(("。", "、"))


def test_full_width_characters_count_double():
    assert _text_width("天気") == 4
    assert _text_width("ab") == 2


def test_thai_combining_marks_are_never_split_off():
    text = "สวัสดีครับวันนี้อากาศดีมากเราจะไปเที่ยวทะเลกันที่จังหวัดชลบุรีพรุ่งนี้เช้า"
    lines = wrap_text(text).split("\n")
    assert "".join(lines) == text
    import unicodedata
    for line in lines:
        assert unicodedata.category(line[0]) != "Mn"


def test_merge_short_segments_keeps_flags_of_both_halves():
    a = TranscriptSegment(0.0, 0.2, "Hi")
    b = TranscriptSegment(0.3, 2.0, "there", flags=["untranslated"])
    merged = merge_short_segments([a, b])
    assert len(merged) == 1
    assert merged[0].text == "Hi there"
    assert merged[0].flags == ["untranslated"]
