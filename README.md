# Auto Subtitler

[![tests](https://github.com/Amrkonjy1/Ai-subtitle-auto-generator/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Amrkonjy1/Ai-subtitle-auto-generator/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Platforms](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey)

Auto Subtitler turns a video into a subtitled video in another language. It
extracts the audio with FFmpeg, transcribes it with Whisper (via the Groq
API), translates the subtitles with Google Gemini, lets you review and edit
every line, and then burns the final subtitles into the video.

It runs locally as a small web app. Your video stays on your machine; only
the audio (to Groq) and the subtitle text (to Gemini) leave it, using your
own API keys.

## Features

- **57 target languages**, with automatic detection of the spoken language.
- **Long videos**: audio is split into chunks under Groq's 25 MB upload limit, and every chunk keeps its real start time so subtitles stay in sync.
- **Consistent translation**: one "brief" call builds a glossary of names and terms and a tone for the whole video, which every translation batch then follows.
- **Sentence-aware cues**: Whisper's word timestamps are used to re-cut cues at sentence and clause ends, so neither the viewer nor the translator gets half a sentence. Long sentences are split after a comma or before "and/but/which", never leaving a one-word orphan.
- **Fits any video shape**: font size and line width come from the video's real size (rotation included), so a 9:16 phone video gets two readable lines instead of four oversized ones.
- **Readable subtitles**: each line is translated against a character budget derived from how long it stays on screen and how much fits on two lines, then wrapped at the most natural break (CJK and Thai included).
- **Proofreading pass**: a second Gemini pass reviews every line against the source like a subtitle editor and fixes spelling, grammar and mistranslations. Edits are validated like translations and can never fail a run.
- **Model fallback**: if the Gemini model is overloaded (503), out of quota (429) or not available to your key (404), the request goes straight to the next model in `GEMINI_FALLBACK_MODELS`.
- **Per-line validation**: wrong line ids, empty lines, untranslated text and text in the wrong script are retried; lines that still fail are flagged for review, never silently replaced.
- **Review before render**: an editable table shows the source and translation side by side, with warnings, before anything is burned in.
- **Hallucination filter**: low-confidence Whisper segments over silence or music (the classic "Thanks for watching!") are dropped.
- **Custom vocabulary**: names and jargon you type are sent to Whisper and added to the translation glossary.
- **Resume cache**: finished API results are cached on disk, so re-running after a rate limit or crash does not pay twice.
- **Script-aware fonts**: a font that can draw the target script is chosen per language and OS.
- **Measurable quality**: a golden-set evaluator reports chrF and subtitle-standard violations, and compares runs.
- **Experimental sentence mode**: translates whole sentences and splits them back over the original timings, for languages with a different word order.

## Quick start

**Requirements:** Python 3.10+, FFmpeg, a [Groq API key](https://console.groq.com/keys) and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/Amrkonjy1/Ai-subtitle-auto-generator.git
cd Ai-subtitle-auto-generator
```

### Windows

1. Install [Python](https://www.python.org/downloads/) and tick *Add python.exe to PATH*. (`install.bat` also finds Anaconda, Miniconda and standard installs that are not on PATH; the "embeddable" ZIP build of Python cannot be used because it has no `venv`.)
2. Download an FFmpeg build from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) and copy `ffmpeg.exe` and `ffprobe.exe` into `ffmpeg_bin\`.
3. Double-click `install.bat`. It creates a virtual environment in `.venv\` and a `.env` file.
4. Open `.env` and paste your API keys.
5. Double-click `run.bat`.

### macOS

```bash
brew install ffmpeg
./install.sh          # creates .venv/ and .env
# edit .env and paste your API keys
./run.sh
```

### Linux

```bash
sudo apt install ffmpeg python3-venv   # or your distribution's equivalent
./install.sh                           # creates .venv/ and .env
# edit .env and paste your API keys
./run.sh
```

The app opens at <http://127.0.0.1:7860>. If a key or FFmpeg is missing, the
page says so at the top.

### Manual setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then add your keys
python app.py
```

## Configuration

Settings are read from `.env` in the repository root. Variables already set
in your shell take priority. See [`.env.example`](.env.example).

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | *(required)* | Used for Whisper transcription. |
| `GEMINI_API_KEY` | *(required)* | Used for translation. |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Gemini model for translation. Change it if your key reports "model not found". |
| `GEMINI_FALLBACK_MODELS` | `gemini-3.5-flash-lite` | Comma-separated models tried when `GEMINI_MODEL` is overloaded, out of quota or not found. Empty disables fallback. |
| `PROOFREAD` | `1` | Set to `0` to skip the proofreading pass (one extra Gemini call per 40 lines). |
| `GEMINI_JUDGE_MODEL` | same as `GEMINI_MODEL` | Model used by the optional quality judge (`--judge`). |
| `WHISPER_MODEL` | `whisper-large-v3` | Groq Whisper model; `whisper-large-v3-turbo` is faster and cheaper. |
| `TRANSLATION_MODE` | `lines` | `lines` translates each subtitle line; `sentences` (experimental) translates whole sentences and splits them back. Can also be toggled per run in the UI. |
| `SUBTITLE_FONT` | *(per language)* | Force one font family for every language. |
| `AUTO_SUBTITLER_HOST` | `127.0.0.1` | Bind address. Keep it local: `0.0.0.0` exposes the app, and your API keys, to your network. |
| `AUTO_SUBTITLER_PORT` | `7860` | Web UI port. |
| `AUTO_SUBTITLER_CACHE` | `1` | Set to `0` to disable the resume cache. |

## How it works

The app runs in two phases so a person can review the subtitles before the
slow, irreversible render.

```mermaid
flowchart LR
    V[Video] --> L[Study size and<br/>orientation]
    L --> A[Extract and chunk audio<br/>FFmpeg]
    A --> T[Transcribe<br/>Groq Whisper]
    T --> SEG[Re-cut cues at<br/>sentence ends]
    SEG --> B[Translation brief<br/>glossary + tone]
    B --> TR[Batch translate<br/>Gemini]
    TR --> C{Validate<br/>each line}
    C -- retry failed lines --> TR
    C --> P[Proofread<br/>Gemini editor pass]
    P --> S[Merge, wrap,<br/>write SRT]
    S --> R[Review and edit<br/>in the UI]
    R --> BURN[Burn subtitles<br/>FFmpeg + libass]
```

**Phase 1: transcribe and translate**

1. **Video study** (`audio_extractor.get_video_size`, `video_processor.subtitle_layout`): the first step reads the displayed width and height (rotation included) and fixes the font size, line width and cue size that every later step uses; the page shows it, e.g. "720x1280 (vertical): up to 2 lines of 31 characters".
2. **Audio extraction** (`audio_extractor.py`): FFmpeg extracts mono audio and splits it into chunks under Groq's upload limit. Each chunk carries its start offset.
3. **Transcription** (`transcriber.py`): each chunk goes to Groq Whisper with word and segment timestamps. Timestamps are shifted by the chunk offset, segments duplicated across chunk boundaries are merged, and likely hallucinations are dropped. Whisper's word list loses punctuation, so it is aligned back onto the punctuated text. The language is detected if you did not pick one.
4. **Re-segmentation** (`segmenter.py`): cues are rebuilt from the timed words: they end at sentence ends, stay within two lines at this video's line width and 7 seconds, are split at the best clause boundary when needed, and get a minimum duration and a short linger after the last word.
5. **Translation** (`translator.py`): a brief call reads the transcript and returns a summary, tone and glossary. Lines are then sent in batches of 30 with neighbouring context, their on-screen duration and a character budget. Responses use a structured (Pydantic) schema and are validated line by line; only failing lines are re-sent, with exponential backoff on rate limits. Requests go to the next model in the fallback chain when one is unavailable (`gemini_models.py`).
6. **Proofreading** (`proofreader.py`): an editor pass compares every line with its source and returns only corrections, each checked before it is applied.
7. **SRT generation** (`srt_generator.py`): short segments are merged, text is wrapped at the most natural break for this video's line width, and both the translated and original-language SRT files are written.

**Phase 2: review and render**

8. **Review** (`app.py`): the UI shows an editable table and the raw SRT. Edited SRT is validated before rendering.
9. **Burn** (`video_processor.py`): FFmpeg's `subtitles` filter renders the SRT into the video with a font suited to the target script, at a size computed from the video's width and height.

`pipeline.py` orchestrates both phases. Each run gets its own folder under
`output/` (`jobs.py`), and API results are cached in `.cache/` (`cache.py`).

### Design notes

- **Dependency injection for external services.** The Gemini client, the cache and the `sleep` function are parameters, so the whole pipeline is tested with fakes and no network.
- **Fail visibly.** A line that cannot be translated keeps its source text and is flagged in the review table rather than replaced with placeholder text.
- **Secure by default.** The server binds to `127.0.0.1`, and API keys are never written to the log.

## Project structure

```
.
├── app.py                  # Gradio web UI and logging setup (entry point)
├── auto_subtitler/         # Application package
│   ├── pipeline.py         #   Orchestrates the two phases
│   ├── audio_extractor.py  #   FFmpeg audio extraction and chunking
│   ├── transcriber.py      #   Groq Whisper client, word alignment, hallucination filter
│   ├── segmenter.py        #   Re-cuts cues at sentence and clause boundaries
│   ├── translator.py       #   Brief, batched translation, validation, retries
│   ├── gemini_models.py    #   Model fallback chain and plain-language API errors
│   ├── proofreader.py      #   Editor pass that fixes grammar and mistranslations
│   ├── sentence_mode.py    #   Experimental sentence-level translation
│   ├── srt_generator.py    #   Line wrapping, segment merging, SRT I/O
│   ├── video_processor.py  #   Subtitle burning and font selection
│   ├── languages.py        #   Language codes, scripts, reading-speed limits
│   ├── jobs.py             #   Per-run output folders
│   ├── cache.py            #   On-disk resume cache
│   └── config.py           #   Settings from .env and startup checks
├── quality/                # Translation quality metrics and evaluator
├── golden/                 # Golden-set clips for quality evaluation
├── tests/                  # pytest suite (no network, no API keys)
├── fonts/                  # Optional custom fonts (not tracked)
├── ffmpeg_bin/             # Optional bundled FFmpeg (not tracked)
├── install.sh / install.bat
└── run.sh / run.bat
```

Files created at runtime:

| Folder | Contents | Safe to delete? |
|---|---|---|
| `output/<video>-<date>-<id>/` | Translated SRT, original-language SRT, edited SRT and the subtitled video | Yes, once you have your files |
| `.cache/` | Cached API results used to resume a failed run | Yes |
| `logs/app.log` | Detailed log, rotated at 5 MB; contains no API keys | Yes |
| `temp/` | Extracted audio, removed after transcription | Yes |

## Quality evaluation

Translation changes are measured, not guessed. The `quality` package scores
output against a small golden set of human-corrected subtitles:

```bash
pip install -r requirements-dev.txt

# Record a baseline
python -m quality.evaluate run golden --label baseline

# After a change, compare against it
python -m quality.evaluate run golden --label my-change --compare quality_reports/baseline.json

# Compare the experimental sentence mode
python -m quality.evaluate run golden --label sentences --mode sentences --compare quality_reports/baseline.json
```

Useful flags: `--full` runs the whole pipeline from the clip's video instead
of translating the human transcript, and `--judge` adds a 1 to 5 rating from
a second model. Reports are written to `quality_reports/<label>.json` and
`.md`.

Metrics include chrF (document-level and per 30-second window, which also
catches lines that land on the wrong timestamp), reading-speed violations,
line-width and line-count violations, wrong-script lines and untranslated
lines. See [`golden/README.md`](golden/README.md) for how to build a golden
set and read the scores.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The suite uses fake Groq and Gemini clients, so it needs no API keys or
network access. It covers chunk offsets, transcript parsing, word alignment
and hallucination filtering, sentence-aware re-segmentation, layout per video
size, translation retries and validation, the model fallback chain,
proofreading, sentence mode, line wrapping for CJK and Thai, SRT validation,
the resume cache and the quality metrics. CI runs it on Ubuntu and Windows for every push and pull
request.

## Troubleshooting

- **Subtitles show empty boxes:** no installed font covers that script. Add one (for example [Noto](https://fonts.google.com/noto)) to `fonts/`; see [`fonts/README.md`](fonts/README.md).
- **"model not found" from Gemini:** set `GEMINI_MODEL` in `.env` to a model your key can use.
- **"Gemini is overloaded" or "used up its daily quota":** the app already tried every model in `GEMINI_FALLBACK_MODELS`. Add another model there, wait, or enable billing on the key.
- **`install.bat` says no usable Python was found:** the Python on PATH may be the embeddable ZIP build. Install Python from python.org, or Anaconda, and run it again.
- **Some lines could not be translated:** usually a rate limit. They are flagged in the review table; run again later and finished batches come from the cache.
- **Anything else:** check `logs/app.log`.
