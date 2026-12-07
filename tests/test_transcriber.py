from types import SimpleNamespace

from audio_extractor import AudioChunk
from transcriber import parse_transcription, transcribe_audio


def _response(language, segments, text=""):
    return SimpleNamespace(language=language, segments=segments, text=text)


def test_parse_transcription_normalises_whisper_language_name():
    segs, lang = parse_transcription(_response("english", [{"start": 0, "end": 1, "text": " hi "}]))
    assert lang == "en"
    assert segs[0].text == "hi"


def test_parse_transcription_accepts_object_segments_and_skips_empty():
    seg = SimpleNamespace(start=1.0, end=2.0, text="hello")
    empty = {"start": 2.0, "end": 3.0, "text": "  "}
    segs, _ = parse_transcription(_response("en", [seg, empty]), time_offset=10)
    assert [(s.start, s.end, s.text) for s in segs] == [(11.0, 12.0, "hello")]


class FakeGroq:
    def __init__(self, responses):
        self.responses = list(responses)
        self.languages = []
        self.audio = SimpleNamespace(transcriptions=self)

    def create(self, **kwargs):
        self.languages.append(kwargs.get("language"))
        return self.responses.pop(0)


def test_transcribe_audio_uses_real_chunk_offsets_and_iso_code(tmp_path):
    for name in ("a.wav", "b.wav"):
        (tmp_path / name).write_bytes(b"x")
    # The middle chunk is missing: chunk "b" really starts at 1200 s, not 600 s.
    chunks = [AudioChunk(str(tmp_path / "a.wav"), 0.0), AudioChunk(str(tmp_path / "b.wav"), 1200.0)]
    client = FakeGroq([
        _response("arabic", [{"start": 5, "end": 6, "text": "one"}]),
        _response("arabic", [{"start": 5, "end": 6, "text": "two"}]),
    ])
    segments, lang = transcribe_audio(chunks, client=client)
    assert lang == "ar"
    assert [s.start for s in segments] == [5.0, 1205.0]
    # Chunk 2 must be sent an ISO-639-1 code, never Whisper's "arabic".
    assert client.languages == [None, "ar"]


def test_transcribe_audio_normalises_user_supplied_language(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"x")
    client = FakeGroq([_response("french", [{"start": 0, "end": 1, "text": "salut"}])])
    _, lang = transcribe_audio([AudioChunk(str(tmp_path / "a.wav"), 0.0)], language="French", client=client)
    assert client.languages == ["fr"]
    assert lang == "fr"
