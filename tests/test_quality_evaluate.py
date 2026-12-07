import json
import os
import shutil

from auto_subtitler import translator
from quality import evaluate as evaluate_mod
from tests.fakes import FakeGemini, brief_response, gemini_response, ids_in_prompt

GOLDEN = os.path.join(os.path.dirname(__file__), "..", "golden")


def test_run_translates_source_and_writes_a_comparable_report(tmp_path, monkeypatch):
    golden = tmp_path / "golden"
    shutil.copytree(os.path.join(GOLDEN, "example-en-ar"), golden / "example-en-ar")
    reference = (golden / "example-en-ar" / "reference.srt").read_text(encoding="utf-8")
    ref_lines = [block.split("\n", 2)[2].strip() for block in reference.strip().split("\n\n")]

    def perfect(prompt):
        return gemini_response([(i, ref_lines[i - 1]) for i in ids_in_prompt(prompt)])

    monkeypatch.setattr(translator.genai, "Client", lambda api_key: FakeGemini([brief_response(), perfect]))
    monkeypatch.chdir(tmp_path)

    first = evaluate_mod.run(str(golden), "baseline", full=False, use_judge=False, compare=None)
    clip = first["clips"]["example-en-ar"]
    assert clip["chrf_document"] == 100.0
    assert clip["untranslated_flags"] == 0

    second = evaluate_mod.run(
        str(golden), "again", full=False, use_judge=False,
        compare=str(tmp_path / "quality_reports" / "baseline.json"),
    )
    md = (tmp_path / "quality_reports" / "again.md").read_text(encoding="utf-8")
    assert "Compared with **baseline**" in md
    assert json.loads((tmp_path / "quality_reports" / "again.json").read_text(encoding="utf-8"))["label"] == "again"
    assert second["summary"]["chrf_document"] == 100.0


def test_run_can_compare_sentence_mode(tmp_path, monkeypatch):
    from tests.test_sentence_mode import group_response, items_in_prompt

    golden = tmp_path / "golden"
    shutil.copytree(os.path.join(GOLDEN, "example-en-ar"), golden / "example-en-ar")
    reference = (golden / "example-en-ar" / "reference.srt").read_text(encoding="utf-8")
    ref_lines = [block.split("\n", 2)[2].strip() for block in reference.strip().split("\n\n")]
    source = (golden / "example-en-ar" / "source.srt").read_text(encoding="utf-8")
    src_lines = [block.split("\n", 2)[2].strip() for block in source.strip().split("\n\n")]

    def perfect_groups(prompt):
        groups = []
        for item in items_in_prompt(prompt):
            parts = [ref_lines[src_lines.index(cue["text"])] for cue in item["cues"]]
            groups.append((item["id"], parts))
        return group_response(groups)

    monkeypatch.setattr(translator.genai, "Client", lambda api_key: FakeGemini([brief_response(), perfect_groups]))
    monkeypatch.chdir(tmp_path)
    result = evaluate_mod.run(str(golden), "sentences", full=False, use_judge=False, compare=None, mode="sentences")
    assert result["mode"] == "sentences"
    assert result["clips"]["example-en-ar"]["chrf_document"] == 100.0
