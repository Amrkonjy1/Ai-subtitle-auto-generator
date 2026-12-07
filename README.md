<div align="center">
  <h1>Auto Subtitler</h1>
  <p>
    <strong>A high-performance, AI-driven video transcription and translation pipeline.</strong>
  </p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python" alt="Python Version" />
    <img src="https://img.shields.io/badge/FFmpeg-Enabled-green?style=for-the-badge&logo=ffmpeg" alt="FFmpeg" />
    <img src="https://img.shields.io/badge/Gradio-UI-orange?style=for-the-badge&logo=gradio" alt="Gradio UI" />
  </p>
</div>

---

## 📌 Overview

**Auto Subtitler** is a production-grade application designed to automate the process of adding high-quality, localized subtitles to any video. 

By leveraging the speed of **Groq's Whisper API** and the contextual intelligence of **Google's Gemini API**, this tool extracts audio, transcribes it with segment-level timestamp precision, translates the text into 56 languages, and hardcodes (burns) the subtitles directly back into the video—all through a clean, modern web interface.

## ✨ Key Features

- **Blazing Fast Transcription:** Uses Groq's API to transcribe audio in a fraction of the time it takes locally.
- **Context-Aware AI Translation:** Employs Gemini to translate subtitles in batches, preserving surrounding context to maintain idioms, names, and tone.
- **Smart Audio Chunking:** Automatically splits large video files into optimal segments to bypass strict API payload limits (e.g., 25MB), dynamically recalculating timestamp offsets on the fly.
- **Human-in-the-Loop Review:** Provides an editable SRT text interface, allowing you to review and perfect subtitles before rendering the final video.
- **Zero Local GPU Required:** Runs on any PC; the heavy lifting happens in the Groq and Gemini APIs.
- **Bundled Processing:** Integrates directly with FFmpeg via Python subprocesses to cleanly extract audio and burn `.ass` styled subtitles.

---

## 🛠️ How It Works (The Pipeline)

The architecture is built on a streamlined, two-phase execution model:

### Phase 1: AI Extraction & Generation
1. **Audio Extraction:** FFmpeg strips the audio track from the uploaded video.
2. **Chunking & Offsets:** Audio is sliced into API-friendly chunks (<25MB).
3. **Transcription:** Groq's Whisper model transcribes the chunks, returning highly accurate segment-level timestamps.
4. **Contextual Translation:** If a target language is requested, the text is fed into Gemini in sliding-window batches to ensure translations make contextual sense.
5. **SRT Compilation:** The parsed text and timestamps are compiled into standard SubRip (`.srt`) format with automated line-wrapping for screen readability.

### Phase 2: Review & Render
6. **User Review:** The generated SRT is presented in the Gradio UI for manual review or correction.
7. **Subtitle Burning:** Upon approval, FFmpeg burns the subtitles into the video frames using `libass` styling with a font chosen for the subtitle language and your OS.

---

## 🚀 Getting Started

Auto Subtitler runs **on your own computer**. Your videos are only sent to
Groq (audio, for transcription) and Google Gemini (text, for translation),
using your own API keys. The web page opens at `http://127.0.0.1:7860` and
is not reachable from other devices.

### Prerequisites
- Python 3.10 or newer ([python.org](https://www.python.org/downloads/); on Windows tick *Add python.exe to PATH*)
- FFmpeg (see step 2)
- A [Groq API key](https://console.groq.com/keys) and a [Gemini API key](https://aistudio.google.com/apikey)

### 1. Install

```bash
git clone https://github.com/Amrkonjy1/Ai-subtitle-auto-generator.git
cd Ai-subtitle-auto-generator
```

| Windows | macOS / Linux |
|---|---|
| double-click `install.bat` | `./install.sh` |

The installer creates a private Python environment in `.venv/` (so nothing
conflicts with other Python programs) and creates `.env` from `.env.example`.

### 2. FFmpeg

- **Windows:** download a build from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) and copy `ffmpeg.exe` and `ffprobe.exe` into the `ffmpeg_bin` folder.
- **macOS:** `brew install ffmpeg`
- **Linux:** `sudo apt install ffmpeg` (or your distribution's package manager)

A copy in `ffmpeg_bin/` always wins over the system one.

### 3. API keys

Open `.env` and paste your keys:

```env
GROQ_API_KEY=your_groq_key_here
GEMINI_API_KEY=your_gemini_key_here
```

Other optional settings (model names, font, port) are listed in `.env.example`.
Variables already set in your shell take priority over `.env`.

### 4. Run

| Windows | macOS / Linux |
|---|---|
| double-click `run.bat` | `./run.sh` |

The browser opens automatically. If something is missing (keys, FFmpeg),
the page says so at the top.

### Where things are saved

| Folder | What | Safe to delete? |
|---|---|---|
| `output/<video>-<date>-<id>/` | One folder per run: translated SRT, original-language SRT, your edited SRT and the subtitled video | Yes, once you have your files |
| `.cache/` | Finished API results, so re-running a video after an error does not pay twice | Yes |
| `logs/app.log` | Detailed log; **attach it to bug reports** (it never contains your API keys) | Yes |
| `temp/` | Extracted audio, deleted automatically after transcription | Yes |

### Troubleshooting

- **Subtitles show empty boxes:** your system has no font for that script. Put a font (for example [Noto](https://fonts.google.com/noto)) in the `fonts/` folder; see `fonts/README.md`.
- **"model not found" from Gemini:** set `GEMINI_MODEL` in `.env` to a model your key can use.
- **Some lines say they could not be translated:** usually a rate limit. They are listed in the review table; run again later and the finished parts come from the cache.

---

## 🎯 Translation Quality

Translation runs in three steps: a **brief** (one call reads the whole
transcript and fixes a glossary of names and terms plus the tone), **batch
translation** with each line's on-screen time and character budget, and
**validation** of every line (right line id, target script, not a copy of
the source). Lines that still fail are flagged in the review table, never
replaced by placeholder text.

**Sentence mode (experimental, off by default).** Whisper cuts lines where
the speaker pauses, often mid-sentence, and languages with a different word
order (Arabic, Japanese, Turkish, German...) cannot be cut at the same point.
Tick *Translate whole sentences* in the UI, or set `TRANSLATION_MODE=sentences`
in `.env`, to translate each sentence as one unit and split it back over the
original timings. Compare both modes on your golden set before switching:
`python -m quality.evaluate run golden --label sentences --mode sentences --compare quality_reports/baseline.json`.

To measure a change instead of guessing, build a small golden set and run:

```bash
pip install -r requirements-dev.txt
python -m quality.evaluate run golden --label baseline
# ...change something...
python -m quality.evaluate run golden --label my-change --compare quality_reports/baseline.json
```

See [`golden/README.md`](golden/README.md) for how to build the set and read the scores.

---

## 🧪 Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Tests use fake Groq and Gemini clients, so they need no API keys or network.

---

## 📂 Project Structure

- `app.py`: Gradio interface, logging setup.
- `pipeline.py`: chains extraction, transcription, translation and rendering; validates edited SRT.
- `audio_extractor.py`: FFmpeg audio extraction and chunking (each chunk keeps its real start time).
- `transcriber.py`: Groq Whisper client, hallucination filter, vocabulary prompt.
- `translator.py`: brief, batched translation, per-line validation and retries.
- `sentence_mode.py`: experimental sentence-level translation (group, translate, split back).
- `languages.py`: language codes, script detection, reading-speed limits.
- `srt_generator.py`: line wrapping (incl. CJK and Thai), segment merging, SRT writing.
- `video_processor.py`: burning subtitles with a font chosen per language.
- `jobs.py`, `cache.py`: per-run folders and the resume cache.
- `quality/`: metrics and the evaluation harness. `tests/`: pytest suite.
- `config.py`: settings from `.env`, folders and the startup checks.

---

## 🤝 Contributing
Contributions, issues, and feature requests are welcome. Feel free to check the issues page if you want to contribute.

## 📝 License
This project is open source and available under the [MIT License](LICENSE).
