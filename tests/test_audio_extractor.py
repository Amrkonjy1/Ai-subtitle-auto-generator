import subprocess

import pytest

from auto_subtitler import audio_extractor


def test_failed_chunk_raises_instead_of_shifting_later_subtitles(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"0" * 1024)
    monkeypatch.setattr(audio_extractor, "MAX_AUDIO_CHUNK_SIZE_MB", 0)
    monkeypatch.setattr(audio_extractor, "TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(audio_extractor, "get_video_duration", lambda path: 1500.0)

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        out = cmd[-1]
        if len(calls) == 2:
            raise subprocess.CalledProcessError(1, cmd, stderr="boom")
        with open(out, "wb") as f:
            f.write(b"0" * 100)

    monkeypatch.setattr(audio_extractor.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="chunk 2/3"):
        audio_extractor.split_audio_into_chunks(str(audio), chunk_duration_sec=600)


def test_chunks_carry_their_real_start_time(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"0" * 1024)
    monkeypatch.setattr(audio_extractor, "MAX_AUDIO_CHUNK_SIZE_MB", 0)
    monkeypatch.setattr(audio_extractor, "TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(audio_extractor, "get_video_duration", lambda path: 1500.0)

    def fake_run(cmd, **kwargs):
        with open(cmd[-1], "wb") as f:
            f.write(b"0" * 100)

    monkeypatch.setattr(audio_extractor.subprocess, "run", fake_run)
    chunks = audio_extractor.split_audio_into_chunks(str(audio), chunk_duration_sec=600)
    assert [c.start for c in chunks] == [0.0, 600.0, 1200.0]
