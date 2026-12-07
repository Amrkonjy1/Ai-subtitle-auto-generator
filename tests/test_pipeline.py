import os

import pytest

from auto_subtitler import pipeline
from auto_subtitler.transcriber import TranscriptSegment


def _stub_stages(monkeypatch, tmp_path, detected, segments=None):
    segments = segments or [TranscriptSegment(0, 2, "Hello world"), TranscriptSegment(2, 4, "Good bye")]
    from auto_subtitler import jobs
    monkeypatch.setattr(pipeline, "extract_and_chunk", lambda path, **kwargs: ([], 10.0))
    monkeypatch.setattr(pipeline, "transcribe_audio", lambda chunks, **kwargs: (segments, detected))
    monkeypatch.setattr(
        pipeline, "new_job",
        lambda video_path: jobs.new_job(video_path, output_root=str(tmp_path / "out"), temp_root=str(tmp_path / "tmp")),
    )


def test_same_language_video_is_not_sent_to_the_translator(monkeypatch, tmp_path):
    # Regression: Whisper said "english", the UI said "en", and the video was
    # needlessly "translated" (paraphrased) by Gemini.
    _stub_stages(monkeypatch, tmp_path, detected="en")

    def must_not_translate(*args, **kwargs):
        raise AssertionError("translator called for a same-language video")

    monkeypatch.setattr(pipeline, "translate_segments", must_not_translate)
    result = pipeline.run_transcription_pipeline("video.mp4", target_lang="en")
    assert result.source_srt_path is None
    assert "Hello world" in result.srt_content


def test_translation_keeps_original_text_and_writes_both_srts(monkeypatch, tmp_path):
    _stub_stages(monkeypatch, tmp_path, detected="en")
    called = {}

    def fake_translate(segments, source_lang, target_lang, progress_callback=None, user_terms="", mode=None, **kwargs):
        called["args"] = (source_lang, target_lang, user_terms)
        segments[0].text = "Hola mundo"
        segments[1].flags.append("untranslated")
        return segments

    monkeypatch.setattr(pipeline, "translate_segments", fake_translate)
    result = pipeline.run_transcription_pipeline("video.mp4", target_lang="es", vocabulary="Marco")

    assert called["args"] == ("en", "es", "Marco")
    assert result.untranslated == 1
    assert result.review_rows() == [
        [1, "00:00:00", "Hello world", "Hola mundo", ""],
        [2, "00:00:02", "Good bye", "Good bye", "untranslated"],
    ]
    with open(result.source_srt_path, encoding="utf-8") as f:
        original = f.read()
    assert "Hello world" in original and "Hola mundo" not in original
    assert result.source_srt_path.endswith("video.en.srt")
    assert result.srt_path.endswith("video.es.srt")
    assert os.path.dirname(result.srt_path) == result.output_dir


def test_each_run_gets_its_own_folder_and_cleans_only_its_audio(monkeypatch, tmp_path):
    _stub_stages(monkeypatch, tmp_path, detected="en")
    other_run = tmp_path / "tmp" / "someone-else"
    other_run.mkdir(parents=True)
    (other_run / "audio.wav").write_bytes(b"x")

    first = pipeline.run_transcription_pipeline("video.mp4", target_lang="en")
    second = pipeline.run_transcription_pipeline("video.mp4", target_lang="en")

    assert first.output_dir != second.output_dir
    assert os.path.exists(first.srt_path) and os.path.exists(second.srt_path)
    assert (other_run / "audio.wav").exists()
    assert sorted(os.listdir(tmp_path / "tmp")) == ["someone-else"]


def test_temp_audio_is_removed_even_when_transcription_fails(monkeypatch, tmp_path):
    _stub_stages(monkeypatch, tmp_path, detected="en")

    def boom(chunks, **kwargs):
        raise RuntimeError("Groq down")

    monkeypatch.setattr(pipeline, "transcribe_audio", boom)
    with pytest.raises(RuntimeError):
        pipeline.run_transcription_pipeline("video.mp4", target_lang="en")
    assert os.listdir(tmp_path / "tmp") == []


VALID_SRT = "1\n00:00:01,000 --> 00:00:02,000\nHello\n\n2\n00:00:02,500 --> 00:00:04,000\nWorld\n"


def test_validate_srt_accepts_valid_text():
    assert pipeline.validate_srt(VALID_SRT) == 2


@pytest.mark.parametrize("text, message", [
    ("", "No subtitles"),
    ("1\n00:00:01,000 --> 00:00:02,000\nHi\n\n2\nbroken timing\nText\n", "Broken subtitle block"),
    ("1\n00:00:05,000 --> 00:00:02,000\nBackwards\n", "ends before it starts"),
])
def test_validate_srt_rejects_broken_edits_before_burning(text, message):
    with pytest.raises(ValueError, match=message):
        pipeline.validate_srt(text)


def test_video_size_is_studied_first_and_drives_the_whole_layout(monkeypatch, tmp_path):
    from auto_subtitler.transcriber import TranscriptSegment as Seg
    long_line = "Picture golden deserts, giant pyramids, ancient secrets and many more wonders to see"
    tokens = long_line.split()
    words = [[t, i * 0.4, i * 0.4 + 0.35] for i, t in enumerate(tokens)]  # Whisper word timings
    _stub_stages(monkeypatch, tmp_path, detected="en", segments=[Seg(0, 6, long_line, words=words)])
    order = []
    monkeypatch.setattr(pipeline, "get_video_size", lambda path: (order.append("size"), (720, 1280))[1])
    original = pipeline.extract_and_chunk
    monkeypatch.setattr(pipeline, "extract_and_chunk", lambda *a, **k: (order.append("audio"), original(*a, **k))[1])

    result = pipeline.run_transcription_pipeline("video.mp4", target_lang="en")
    assert order[:2] == ["size", "audio"]
    assert result.layout.orientation == "vertical"
    assert "720x1280 (vertical)" in result.layout.describe()
    for line in result.srt_content.splitlines():
        if line and not line[0].isdigit():
            assert len(line) <= result.layout.max_chars_per_line


def test_layout_survives_the_trip_to_phase_two():
    from auto_subtitler.video_processor import SubtitleLayout, subtitle_layout
    layout = subtitle_layout(720, 1280)
    assert SubtitleLayout.from_dict(layout.to_dict()) == layout
    assert SubtitleLayout.from_dict(None) is None
