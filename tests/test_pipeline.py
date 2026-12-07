import pipeline
import srt_generator
from transcriber import TranscriptSegment


def _stub_stages(monkeypatch, tmp_path, detected, segments=None):
    segments = segments or [TranscriptSegment(0, 2, "Hello world"), TranscriptSegment(2, 4, "Good bye")]
    monkeypatch.setattr(pipeline, "extract_and_chunk", lambda path, progress_callback=None: ([], 10.0))
    monkeypatch.setattr(pipeline, "transcribe_audio", lambda chunks, **kwargs: (segments, detected))
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(srt_generator, "OUTPUT_DIR", str(tmp_path))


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

    def fake_translate(segments, source_lang, target_lang, progress_callback=None, user_terms=""):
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
