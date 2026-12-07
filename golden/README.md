# Golden set

A small, fixed set of clips used to measure subtitle quality before and
after every change. Without it, "the translation feels better" is a guess.

## What to put in it

Pick **5 to 10 clips of 1 to 3 minutes** that look like what you really
subtitle: same kind of speakers, topics, audio quality, and the target
languages you actually use. Include at least one hard clip (fast speech,
music, names, jargon).

Each clip is one folder:

```
golden/
  my-clip/
    clip.json       # {"source_lang": "en", "target_lang": "ar", "video": "video.mp4"}
    source.srt      # human-corrected transcript in the SOURCE language (recommended)
    reference.srt   # human translation in the TARGET language (needed for chrF)
    video.mp4       # only needed for --full runs (not committed, see .gitignore)
```

The quickest way to make `source.srt` and `reference.srt`: run the app on
the clip, then fix the output by hand until you would publish it. Keep the
timings of the source and reference close to each other.

## Running it

```bash
pip install -r requirements-dev.txt

# 1. Record where you are today
python -m quality.evaluate run golden --label baseline

# 2. Change something (prompt, model, setting), then
python -m quality.evaluate run golden --label my-change --compare quality_reports/baseline.json
```

By default a clip with `source.srt` is **translation-only**: the human
transcript goes straight to the translator, so the score measures
translation changes without Whisper noise. Add `--full` to run the whole
pipeline from `video.mp4`. Add `--judge` to also get a 1-5 rating from a
second model (costs one extra Gemini call per clip).

Reports are written to `quality_reports/<label>.json` and `.md`.

## Reading the numbers

| Metric | Meaning | Better |
|---|---|---|
| `chrf_document` | Character n-gram F-score vs the reference, all text in order | higher |
| `chrf_timed` | Same, but compared per 30 s window; drops if lines land under the wrong timestamps | higher |
| `cps_violations` | Cues faster than the reading-speed limit (17 characters per second; 4 for Japanese, 9 for Chinese, 12 for Korean) | lower |
| `line_width_violations` | Lines wider than 42 columns (CJK characters count 2) | lower |
| `line_count_violations` | Cues with more than 2 lines | lower |
| `wrong_script_lines` | Lines not written in the target script (likely untranslated); n/a for Latin-script targets | lower |
| `untranslated_flags` | Lines the translator gave up on | lower |
| `judge_*` | Model rating, 1-5 | higher |

chrF moves by a point or two between runs of the same code because the
model is not deterministic. Treat changes under ~2 points as noise, and
run twice when a decision depends on it.
