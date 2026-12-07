import os

from auto_subtitler.languages import script_matches
from quality.metrics import Cue, chrf_document, chrf_timed, evaluate, load_srt

GOLDEN = os.path.join(os.path.dirname(__file__), "..", "golden", "example-en-ar")


def test_identical_subtitles_score_100():
    ref = load_srt(os.path.join(GOLDEN, "reference.srt"))
    assert chrf_document(ref, ref) == 100.0
    assert chrf_timed(ref, ref) == 100.0


def test_timed_chrf_catches_lines_shifted_in_time():
    ref = [Cue(i * 40.0, i * 40.0 + 3, f"sentence number {i} with some words") for i in range(5)]
    # Same words, but every line moved one cue later: what renumbering does.
    shifted = [Cue(ref[i + 1].start, ref[i + 1].end, ref[i].text) for i in range(4)]
    shifted.insert(0, Cue(0.0, 3.0, ""))
    assert chrf_timed(shifted, ref) < chrf_document(shifted, ref)


def test_untranslated_english_in_arabic_output_is_counted():
    cues = [Cue(0, 3, "أهلاً بكم في القناة"), Cue(3, 6, "Let's get started now")]
    report = evaluate(cues, "ar")
    assert report.wrong_script_lines == 1


def test_names_in_latin_letters_inside_arabic_are_fine():
    assert script_matches("مرحباً بكم في YouTube", "ar") is True


def test_script_check_is_skipped_for_latin_targets_and_non_letters():
    assert script_matches("Bonjour", "fr") is None
    assert script_matches("♪ 123 ♪", "ar") is None
    assert evaluate([Cue(0, 3, "Bonjour")], "fr").wrong_script_lines is None


def test_reading_speed_and_layout_violations():
    cues = [
        Cue(0, 1, "This line is far too long to read in a single second"),
        Cue(2, 8, "line one\nline two\nline three"),
        Cue(9, 15, "x" * 50),
    ]
    report = evaluate(cues, "en")
    assert report.cps_violations == 1
    assert report.line_count_violations == 1
    assert report.line_width_violations == 2  # cue 1 (one 52-char line) and cue 3
