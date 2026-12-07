"""
Measure subtitle quality on a golden set, and compare runs.

Usage (from the repository root):

    # Score every clip in golden/ and save the result as "baseline"
    python -m quality.evaluate run golden --label baseline

    # After a change, score again and compare with the baseline
    python -m quality.evaluate run golden --label glossary --compare quality_reports/baseline.json

    # Compare the two translation modes on the same clips
    python -m quality.evaluate run golden --label lines --mode lines
    python -m quality.evaluate run golden --label sentences --mode sentences --compare quality_reports/lines.json

    # Score any SRT without calling an API
    python -m quality.evaluate score output/video.srt --target ar --reference golden/clip1/reference.srt

See golden/README.md for how to build the golden set.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

from quality.metrics import Report, evaluate, load_srt

REPORT_DIR = "quality_reports"

# Lower is better for these; higher is better for chrF and judge scores.
LOWER_IS_BETTER = {
    "cps_violations", "line_width_violations", "line_count_violations",
    "wrong_script_lines", "mean_cps", "untranslated_flags",
}


def _load_clip(clip_dir: str) -> dict | None:
    meta_path = os.path.join(clip_dir, "clip.json")
    if not os.path.isfile(meta_path):
        return None
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    meta.setdefault("name", os.path.basename(os.path.normpath(clip_dir)))
    meta["dir"] = clip_dir
    return meta


def _produce_subtitles(clip: dict, out_path: str, full: bool, mode: str | None = None) -> tuple[str, int]:
    """
    Run the app on one clip and return (srt path, untranslated line count).

    Translation-only mode (default when the clip has source.srt) feeds the
    human transcript to the translator, so the score reflects translation
    changes alone and is not blurred by Whisper's mistakes. Full mode runs
    the real pipeline from the video.
    """
    from auto_subtitler.srt_generator import generate_srt
    from auto_subtitler.transcriber import TranscriptSegment
    from auto_subtitler.translator import UNTRANSLATED_FLAG, translate_segments

    source_srt = os.path.join(clip["dir"], "source.srt")
    if os.path.isfile(source_srt) and not full:
        segments = [TranscriptSegment(c.start, c.end, c.flat_text) for c in load_srt(source_srt)]
        segments = translate_segments(copy.deepcopy(segments), clip["source_lang"], clip["target_lang"], mode=mode)
        untranslated = sum(1 for s in segments if UNTRANSLATED_FLAG in s.flags)
        return generate_srt(segments, output_path=out_path), untranslated

    from auto_subtitler.pipeline import run_transcription_pipeline
    video = os.path.join(clip["dir"], clip.get("video", "video.mp4"))
    if not os.path.isfile(video):
        raise FileNotFoundError(f"{clip['name']}: no source.srt and no video at {video}")
    result = run_transcription_pipeline(
        video, clip["target_lang"], source_lang=clip.get("source_lang"), translation_mode=mode
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(result.srt_content)
    return out_path, result.untranslated


def run(golden_dir: str, label: str, full: bool, use_judge: bool, compare: str | None, mode: str | None = None) -> dict:
    clips = [c for c in (_load_clip(os.path.join(golden_dir, d)) for d in sorted(os.listdir(golden_dir))) if c]
    if not clips:
        sys.exit(f"No clips found in {golden_dir} (each clip folder needs a clip.json; see golden/README.md)")

    out_dir = os.path.join(REPORT_DIR, label)
    os.makedirs(out_dir, exist_ok=True)

    judge_client = None
    if use_judge:
        from google import genai
        from auto_subtitler.config import GEMINI_API_KEY
        judge_client = genai.Client(api_key=GEMINI_API_KEY)

    results = {"label": label, "mode": mode or "default", "created": time.strftime("%Y-%m-%d %H:%M:%S"), "clips": {}}
    for clip in clips:
        print(f"== {clip['name']} ({clip.get('source_lang', '?')} -> {clip['target_lang']})")
        started = time.monotonic()
        hyp_path, untranslated = _produce_subtitles(clip, os.path.join(out_dir, f"{clip['name']}.srt"), full, mode)
        hypothesis = load_srt(hyp_path)
        ref_path = os.path.join(clip["dir"], "reference.srt")
        reference = load_srt(ref_path) if os.path.isfile(ref_path) else None

        entry = evaluate(hypothesis, clip["target_lang"], reference).as_dict()
        entry["untranslated_flags"] = untranslated
        entry["seconds"] = round(time.monotonic() - started, 1)

        source_path = os.path.join(clip["dir"], "source.srt")
        if judge_client and os.path.isfile(source_path):
            from quality.judge import judge
            score = judge(judge_client, load_srt(source_path), hypothesis, clip.get("source_lang"), clip["target_lang"])
            entry["judge"] = score.model_dump()

        results["clips"][clip["name"]] = entry

    results["summary"] = _summarise(results["clips"])
    json_path = os.path.join(REPORT_DIR, f"{label}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    baseline = None
    if compare:
        with open(compare, encoding="utf-8") as f:
            baseline = json.load(f)
    markdown = render_markdown(results, baseline)
    with open(os.path.join(REPORT_DIR, f"{label}.md"), "w", encoding="utf-8") as f:
        f.write(markdown)
    print(markdown)
    print(f"Saved {json_path}")
    return results


def _numeric_fields(entry: dict) -> dict[str, float]:
    values = {k: v for k, v in entry.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    for k, v in (entry.get("judge") or {}).items():
        if isinstance(v, (int, float)):
            values[f"judge_{k}"] = v
    values.pop("seconds", None)
    return values


def _summarise(clips: dict) -> dict:
    """Mean of each numeric field across clips (fields missing on a clip are skipped)."""
    totals: dict[str, list[float]] = {}
    for entry in clips.values():
        for k, v in _numeric_fields(entry).items():
            totals.setdefault(k, []).append(v)
    return {k: round(sum(v) / len(v), 2) for k, v in totals.items()}


def render_markdown(results: dict, baseline: dict | None = None) -> str:
    summary = results["summary"]
    base = (baseline or {}).get("summary", {})
    lines = [f"# Quality report: {results['label']}", ""]
    if baseline:
        lines += [f"Compared with **{baseline['label']}**.", ""]
    lines += ["| Metric (mean over clips) | Value | Change | Better? |", "|---|---|---|---|"]
    for key in sorted(summary):
        value = summary[key]
        change, verdict = "", ""
        if key in base:
            delta = round(value - base[key], 2)
            change = f"{delta:+}"
            if delta:
                improved = delta < 0 if key in LOWER_IS_BETTER else delta > 0
                verdict = "yes" if improved else "**no**"
        lines.append(f"| {key} | {value} | {change} | {verdict} |")

    lines += ["", "## Per clip", ""]
    for name, entry in results["clips"].items():
        chrf = entry.get("chrf_document")
        lines.append(
            f"- **{name}**: {entry['cues']} cues, chrF {chrf if chrf is not None else 'n/a'}, "
            f"timed chrF {entry.get('chrf_timed', 'n/a')}, cps violations {entry['cps_violations']}, "
            f"wrong script {entry['wrong_script_lines']}"
        )
        for kind, samples in entry.get("examples", {}).items():
            for sample in samples[:2]:
                lines.append(f"  - {kind}: `{sample}`")
    return "\n".join(lines) + "\n"


def score(hyp: str, target: str | None, reference: str | None) -> Report:
    report = evaluate(load_srt(hyp), target, load_srt(reference) if reference else None)
    print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run the app on every golden clip and score it")
    run_p.add_argument("golden_dir")
    run_p.add_argument("--label", required=True, help="name for this run, e.g. baseline")
    run_p.add_argument("--full", action="store_true", help="transcribe from video even when source.srt exists")
    run_p.add_argument("--judge", action="store_true", help="also ask a model to rate fluency and accuracy")
    run_p.add_argument("--compare", help="earlier report JSON to compare with")
    run_p.add_argument("--mode", choices=["lines", "sentences"], help="translation mode (default: TRANSLATION_MODE)")

    score_p = sub.add_parser("score", help="score one SRT file (no API calls)")
    score_p.add_argument("srt")
    score_p.add_argument("--target", help="target language code, enables the script check")
    score_p.add_argument("--reference", help="human reference SRT, enables chrF")

    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.golden_dir, args.label, args.full, args.judge, args.compare, args.mode)
    else:
        score(args.srt, args.target, args.reference)


if __name__ == "__main__":
    main()
