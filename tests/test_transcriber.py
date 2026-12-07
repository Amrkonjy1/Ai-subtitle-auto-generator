from types import SimpleNamespace

from auto_subtitler.audio_extractor import AudioChunk
from auto_subtitler.transcriber import parse_transcription, transcribe_audio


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


def test_likely_hallucination_is_dropped_and_unclear_audio_flagged():
    segments = [
        {"start": 0, "end": 2, "text": "Thanks for watching!", "no_speech_prob": 0.9, "avg_logprob": -1.4},
        {"start": 2, "end": 4, "text": "Real speech", "no_speech_prob": 0.1, "avg_logprob": -0.2},
        {"start": 4, "end": 6, "text": "mumble", "no_speech_prob": 0.2, "avg_logprob": -1.3},
        {"start": 6, "end": 8, "text": "loop loop loop", "no_speech_prob": 0.1, "avg_logprob": -0.3, "compression_ratio": 3.1},
    ]
    segs, _ = parse_transcription(_response("en", segments))
    assert [s.text for s in segs] == ["Real speech", "mumble", "loop loop loop"]
    assert [s.flags for s in segs] == [[], ["unclear audio"], ["unclear audio"]]


def test_vocabulary_prompt_is_sent_and_truncated(tmp_path):
    from auto_subtitler.transcriber import MAX_VOCABULARY_PROMPT_CHARS, vocabulary_prompt
    assert vocabulary_prompt("") is None
    assert vocabulary_prompt("Marco, Kubernetes\nGroq") == "Marco, Kubernetes, Groq"
    assert len(vocabulary_prompt(", ".join(["word"] * 500))) <= MAX_VOCABULARY_PROMPT_CHARS

    (tmp_path / "a.wav").write_bytes(b"x")
    client = FakeGroq([_response("en", [{"start": 0, "end": 1, "text": "hi"}])])
    sent = {}
    original = client.create
    client.create = lambda **kw: (sent.update(kw), original(**kw))[1]
    transcribe_audio([AudioChunk(str(tmp_path / "a.wav"), 0.0)], client=client, vocabulary="Marco")
    assert sent["prompt"] == "Marco"


def test_word_timings_are_requested_and_attached_with_punctuation(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"x")
    response = SimpleNamespace(
        language="english", text="",
        segments=[{"start": 0.0, "end": 2.0, "text": " Hello, world."}],
        words=[{"word": "Hello", "start": 0.1, "end": 0.6}, {"word": "world", "start": 0.8, "end": 1.4}],
    )
    client = FakeGroq([response])
    calls = []
    original = client.create
    client.create = lambda **kw: (calls.append(kw), original(**kw))[1]
    segs, _ = transcribe_audio([AudioChunk(str(tmp_path / "a.wav"), 30.0)], client=client)
    assert calls[0]["timestamp_granularities"] == ["word", "segment"]
    assert segs[0].words == [["Hello,", 30.1, 30.6], ["world.", 30.8, 31.4]]
