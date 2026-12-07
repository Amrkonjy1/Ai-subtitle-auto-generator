import pipeline
from transcriber import TranscriptSegment


def _stub_stages(monkeypatch, tmp_path, detected):
    monkeypatch.setattr(pipeline, "extract_and_chunk", lambda path, progress_callback=None: ([], 10.0))
    monkeypatch.setattr(
        pipeline, "transcribe_audio",
        lambda chunks, language=None, progress_callback=None: ([TranscriptSegment(0, 2, "Hello world")], detected),
    )
    monkeypatch.setattr(
        pipeline, "generate_srt",
        lambda segments, video_name: str(tmp_path / f"{video_name}.srt"),
    )
    monkeypatch.setattr(pipeline, "srt_to_text", lambda path: "srt")


def test_same_language_video_is_not_sent_to_the_translator(monkeypatch, tmp_path):
    # Regression: Whisper said "english", the UI said "en", and the video was
    # needlessly "translated" (paraphrased) by Gemini.
    _stub_stages(monkeypatch, tmp_path, detected="en")

    def must_not_translate(*args, **kwargs):
        raise AssertionError("translator called for a same-language video")

    monkeypatch.setattr(pipeline, "translate_segments", must_not_translate)
    pipeline.run_transcription_pipeline("video.mp4", target_lang="en")


def test_different_language_is_translated(monkeypatch, tmp_path):
    _stub_stages(monkeypatch, tmp_path, detected="en")
    called = {}

    def fake_translate(segments, source_lang, target_lang, progress_callback=None):
        called["langs"] = (source_lang, target_lang)
        return segments

    monkeypatch.setattr(pipeline, "translate_segments", fake_translate)
    pipeline.run_transcription_pipeline("video.mp4", target_lang="ar")
    assert called["langs"] == ("en", "ar")
