import os
import stat

from auto_subtitler import cache as cache_mod
from auto_subtitler import config
from auto_subtitler import jobs
from auto_subtitler import video_processor
from tests.fakes import FakeGemini, echo_translation, gemini_error
from auto_subtitler.transcriber import TranscriptSegment
from auto_subtitler.translator import translate_segments


# --- cache: a re-run resumes instead of paying again --------------------------

def _segments(n):
    return [TranscriptSegment(i * 2.0, i * 2.0 + 2, f"line {i + 1}") for i in range(n)]


def test_rerun_reuses_finished_batches_and_only_calls_for_the_failed_one(tmp_path, monkeypatch):
    from auto_subtitler import translator
    monkeypatch.setattr(translator, "TRANSLATION_BATCH_SIZE", 2)
    disk = cache_mod.DiskCache(str(tmp_path), enabled=True)

    # First run: batch 1 succeeds, batch 2 is rate limited on every attempt.
    first = FakeGemini([echo_translation()] + [gemini_error(429)] * 4)
    translate_segments(_segments(4), "en", "es", client=first, sleep=lambda s: None, use_brief=False, cache=disk)

    # Second run: only batch 2 should hit the API.
    second = FakeGemini([echo_translation()])
    out = translate_segments(_segments(4), "en", "es", client=second, sleep=lambda s: None, use_brief=False, cache=disk)
    assert [s.text for s in out] == ["T:1", "T:2", "T:3", "T:4"]
    assert len(second.prompts) == 1


def test_cache_key_changes_with_any_input():
    assert cache_mod.make_key("a", "bc") != cache_mod.make_key("ab", "c")
    assert cache_mod.make_key("model-1", "x") != cache_mod.make_key("model-2", "x")


def test_corrupt_cache_entry_is_ignored(tmp_path):
    disk = cache_mod.DiskCache(str(tmp_path), enabled=True)
    disk.set("ns", "abcd", {"ok": 1})
    with open(disk._path("ns", "abcd"), "w") as f:
        f.write("{not json")
    assert disk.get("ns", "abcd") is None


# --- FFmpeg lookup -------------------------------------------------------------

def test_bundled_ffmpeg_without_exe_suffix_is_found(tmp_path, monkeypatch):
    # Regression: the lookup only knew "ffmpeg.exe", so macOS/Linux users with
    # a bundled binary silently fell back to (possibly missing) system FFmpeg.
    binary = tmp_path / "ffmpeg"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(config.shutil, "which", lambda name: None)
    assert config.find_executable("ffmpeg", bundled_dir=str(tmp_path)) == str(binary)


def test_missing_ffmpeg_is_reported_with_an_os_specific_hint(monkeypatch):
    monkeypatch.setattr(config, "find_executable", lambda name: None)
    monkeypatch.setattr(config, "GROQ_API_KEY", "x")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "y")
    monkeypatch.setattr(config.platform, "system", lambda: "Darwin")
    assert config.check_environment() == ["FFmpeg was not found. Install it with: brew install ffmpeg"]


def test_default_host_is_local_only():
    assert config.SERVER_HOST == os.getenv("AUTO_SUBTITLER_HOST", "127.0.0.1")


# --- fonts -----------------------------------------------------------------------

def test_font_matches_script_and_os(monkeypatch):
    monkeypatch.setattr(video_processor, "SUBTITLE_FONT_OVERRIDE", "")
    assert video_processor.font_for("ja", "Windows") == "Yu Gothic UI"
    assert video_processor.font_for("ar", "Linux") == "Noto Sans Arabic"
    assert video_processor.font_for("ar", "Windows") == "Segoe UI"   # has Arabic glyphs
    assert video_processor.font_for("fr", "Darwin") == "Helvetica Neue"
    assert video_processor.font_for(None, "Plan9") == "Noto Sans"


def test_font_override_wins(monkeypatch):
    monkeypatch.setattr(video_processor, "SUBTITLE_FONT_OVERRIDE", "My Font")
    assert "FontName=My Font" in video_processor._build_style_string("ja")


# --- jobs ------------------------------------------------------------------------

def test_job_folder_names_are_portable(tmp_path):
    job = jobs.new_job('C:/videos/my:video?.mp4', output_root=str(tmp_path / "o"), temp_root=str(tmp_path / "t"))
    name = os.path.basename(job.output_dir)
    assert ":" not in name and "?" not in name
    assert os.path.isdir(job.output_dir) and os.path.isdir(job.temp_dir)
    jobs.cleanup_temp(job)
    assert not os.path.exists(job.temp_dir)
