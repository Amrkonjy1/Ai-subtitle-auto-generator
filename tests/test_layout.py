"""Line width and font size follow the video's real shape."""
import json
from types import SimpleNamespace

from auto_subtitler import audio_extractor
from auto_subtitler.srt_generator import wrap_text
from auto_subtitler.video_processor import DEFAULT_LAYOUT, _build_style_string, subtitle_layout


def test_landscape_keeps_the_broadcast_standard():
    layout = subtitle_layout(1920, 1080)
    assert layout.max_chars_per_line == 42
    assert layout.font_size == 18


def test_vertical_video_gets_smaller_text_and_shorter_lines():
    # Regression: 18 units on 720x1280 rendered 80 px text and four-line cues.
    layout = subtitle_layout(720, 1280)
    font_px = layout.font_size * 1280 / 288
    assert font_px <= 0.065 * 720
    assert 25 <= layout.max_chars_per_line < 42
    assert layout.outline < 2


def test_unknown_size_uses_the_default_layout():
    assert subtitle_layout(None, None) == DEFAULT_LAYOUT


def test_style_string_carries_the_layout():
    style = _build_style_string("en", subtitle_layout(720, 1280))
    assert "FontSize=9.7" in style


def test_rotated_phone_video_is_measured_as_displayed(monkeypatch):
    stream = {"width": 1920, "height": 1080, "side_data_list": [{"rotation": -90}]}
    monkeypatch.setattr(
        audio_extractor.subprocess, "run",
        lambda *a, **k: SimpleNamespace(stdout=json.dumps({"streams": [stream]})),
    )
    assert audio_extractor.get_video_size("clip.mp4") == (1080, 1920)


def test_two_line_break_prefers_punctuation_and_avoids_dangling_articles():
    assert wrap_text("Picture golden deserts, giant pyramids, ancient secrets.", 37) == (
        "Picture golden deserts,\ngiant pyramids, ancient secrets."
    )
    lines = wrap_text("Here you'll find some of the oldest wonders of the world,", 37).split("\n")
    assert not lines[0].endswith((" the", " of"))


def test_rtl_lines_get_direction_marks_so_end_punctuation_sits_on_the_left():
    from auto_subtitler.video_processor import RLM, mark_rtl_lines
    srt = "1\n00:00:00,000 --> 00:00:02,000\nتخيل صحارى ذهبية،\nأهرامات عملاقة.\n\n2\n00:00:02,000 --> 00:00:03,000\nنعم\n"
    marked = mark_rtl_lines(srt)
    lines = marked.splitlines()
    assert lines[0] == "1" and "-->" in lines[1] and RLM not in lines[1]
    assert lines[2] == f"{RLM}تخيل صحارى ذهبية،{RLM}"
    assert mark_rtl_lines(marked) == marked  # idempotent


def test_burn_uses_marked_copy_for_arabic_and_keeps_download_clean(monkeypatch, tmp_path):
    from auto_subtitler import pipeline
    from auto_subtitler.video_processor import RLM, subtitle_layout
    seen = {}

    def fake_burn(video, srt, **kwargs):
        seen["srt"] = open(srt, encoding="utf-8").read()
        return str(tmp_path / "out.mp4")

    monkeypatch.setattr(pipeline, "burn_subtitles", fake_burn)
    monkeypatch.setattr(pipeline, "get_video_duration", lambda path: 2.0)
    srt = "1\n00:00:00,000 --> 00:00:02,000\nمرحبا.\n"
    _, final = pipeline.run_burn_pipeline("v.mp4", srt, output_dir=str(tmp_path), language="ar",
                                          layout=subtitle_layout(720, 1280))
    assert RLM in seen["srt"]
    assert RLM not in open(final, encoding="utf-8").read()
