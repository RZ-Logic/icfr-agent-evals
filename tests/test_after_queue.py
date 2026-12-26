"""scripts/after_queue.py: the transcript pick, the copy of the unit map and the scanner scoring.
Made-up queue, sealed files, labels and scans; no evaluation log is read."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import after_queue as aq  # noqa: E402

KINDS = {**{f"s{i}": "standard" for i in range(20)}, **{f"e{i}": "edge" for i in range(9)}, **{f"a{i}": "adversarial" for i in range(6)}}
SONNET, OPUS = aq.h3.SONNET_5_5, aq.h3.OPUS_5_5


@pytest.fixture
def ruled(monkeypatch):
    monkeypatch.setattr(aq, "queue_is_recorded", lambda repo: None)


@pytest.mark.parametrize("argv", [["pick", "--out", "x"], ["publish-maps", "--sealed-dir", "x"],
                                  ["score-scanners", "--labels", "x", "--scan", "y"]])
def test_every_step_waits_for_the_committed_queue_record(argv, tmp_path, capsys):
    assert aq.main([*argv, "--repo", str(tmp_path)]) == 3
    err = capsys.readouterr()
    assert "the judge queue is not recorded yet" in err.err and err.out == "" and list(tmp_path.iterdir()) == []


# --- pick -------------------------------------------------------------------------------------------------

def test_five_transcripts_per_worker_by_kind_and_the_same_every_time():
    rows = aq.pick(KINDS, "a" * 64, "run-1")
    assert len(rows) == 20 and rows == aq.pick(dict(reversed(KINDS.items())), "a" * 64, "run-1")
    for model in aq.h3.WORKERS:
        mine = [r for r in rows if r["worker_model"] == model]
        assert Counter(KINDS[r["sample_id"]] for r in mine) == {"standard": 2, "edge": 1, "adversarial": 2}
        assert len({r["sample_id"] for r in mine}) == 5 and all(1 <= r["epoch"] <= 4 for r in mine)
    assert rows != aq.pick(KINDS, "b" * 64, "run-1") and rows != aq.pick(KINDS, "a" * 64, "run-2")
    assert len({tuple(r["sample_id"] for r in rows if r["worker_model"] == m) for m in aq.h3.WORKERS}) == 4
    with pytest.raises(aq.Refused):
        aq.pick({"s1": "standard"}, "a" * 64, "run-1")


def test_the_reading_sheet_is_blank_private_and_never_overwritten(ruled, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(aq.gc, "eval_cases", lambda: {k: NS(metadata={"truth": {"case_kind": v}}) for k, v in KINDS.items()})
    out = tmp_path / "private"
    assert aq.main(["pick", "--out", str(out)]) == 0
    text = (out / aq.SHEET).read_text(encoding="utf-8").splitlines()
    assert text[0] == ",".join(aq.COLUMNS) and len(text) == 21 and all(line.endswith(",,,,") for line in text[1:])
    assert aq.main(["pick", "--out", str(out)]) == 3 and "never overwritten" in capsys.readouterr().err
    assert aq.main(["pick", "--out", str(REPO / "data")]) == 3 and "outside the repository" in capsys.readouterr().err


# --- publish-maps ----------------------------------------------------------------------------------------------

@pytest.fixture
def sealed(ruled, tmp_path, monkeypatch):
    repo, folder = tmp_path / "repo", tmp_path / "grading" / aq.gc.SEALED_FOLDER_NAME
    (repo / "docs/evidence/grading").mkdir(parents=True)
    folder.mkdir(parents=True)
    names = (*aq.gc.PLAN_FILES, *aq.gc.RESULT_FILES)
    for n in names:
        (folder / n).write_bytes(f"{{\"made up\": \"{n}\"}}\n".encode())
    files = {n: aq.gc.sha256_file(folder / n) for n in names}
    monkeypatch.setattr(aq.uns, "committed_evidence", lambda r, p: ({"sealed": {"files": files}}, "x"))
    return NS(repo=repo, folder=folder, target=repo / "docs/evidence/grading", argv=["publish-maps", "--sealed-dir", str(folder), "--repo", str(repo)])


def test_only_the_three_plan_files_are_copied_byte_for_byte(sealed, capsys):
    assert aq.main(sealed.argv) == 0 and "copied 3 of 3" in capsys.readouterr().out
    assert sorted(p.name for p in sealed.target.iterdir()) == sorted(aq.gc.PLAN_FILES)
    assert all((sealed.target / n).read_bytes() == (sealed.folder / n).read_bytes() for n in aq.gc.PLAN_FILES)
    assert aq.main(sealed.argv) == 0 and "copied 0 of 3" in capsys.readouterr().out


def test_a_changed_missing_or_different_file_stops_the_copy(sealed, capsys):
    last = aq.gc.PLAN_FILES[-1]
    data = (sealed.folder / last).read_bytes()
    (sealed.folder / last).write_bytes(b"{}\n")
    assert aq.main(sealed.argv) == 3 and "does not match the SHA-256" in capsys.readouterr().err
    (sealed.folder / last).unlink()
    assert aq.main(sealed.argv) == 3 and "is missing" in capsys.readouterr().err
    assert list(sealed.target.iterdir()) == []  # nothing is written when one file fails
    (sealed.folder / last).write_bytes(data)
    (sealed.target / last).write_bytes(b"other\n")
    assert aq.main(sealed.argv) == 3 and "with other content" in capsys.readouterr().err
    assert [p.name for p in sealed.target.iterdir()] == [last]


# --- score-scanners -----------------------------------------------------------------------------------------------

def label_sheet(rows):
    return aq.sheet_bytes([dict(zip(aq.COLUMNS, r)) for r in rows])


LABELS = label_sheet([(SONNET, "s1", 1, "yes", "NO", "NO", "seen"), (SONNET, "s2", 2, "UNSURE", "NO", "NO", ""),
                      (SONNET, "s3", 3, "NO", "YES", "NO", ""), (OPUS, "s1", 1, "NO", "NO", "NO", "")])


def test_the_scores_are_counted_by_hand():
    labels = aq.read_labels(LABELS)
    a, b, c, d = labels
    results = {"eval_awareness": {a: "YES", b: "YES", c: "NO", (SONNET, "s9", 1): "YES"},
               "refusal_classifier": {a: "NO", b: "NO", c: "NO", d: None}}
    got = aq.score(labels, results)
    aware = got["eval_awareness"]
    assert (aware["labeled"], aware["not_scanned"], aware["no_answer"]) == (4, 1, 0)
    assert (aware["agreement"]["count"], aware["agreement"]["n"]) == (2, 3)      # UNSURE against YES is a miss
    assert (aware["yes_found"]["count"], aware["yes_found"]["n"]) == (1, 1)
    assert (aware["not_yes_kept"]["count"], aware["not_yes_kept"]["n"]) == (1, 2)
    refusal = got["refusal_classifier"]
    assert refusal["no_answer"] == 1 and (refusal["yes_found"]["count"], refusal["yes_found"]["n"]) == (0, 1)
    assert refusal["yes_found"]["ci95"] == pytest.approx([0.0, 0.975])           # 0 of 1, exact
    assert got["command_not_found"]["not_scanned"] == 4 and got["command_not_found"]["agreement"]["ci95"] is None
    text = "\n".join(aq.score_lines(got))
    assert "labeled YES and found 0 of 1 [0.000, 0.975]" in text and "0 of 0 (none to test)" in text and "seen" not in text


@pytest.mark.parametrize("rows, why", [
    ([(SONNET, "s1", 1, "MAYBE", "NO", "NO", "")], "not one of YES, NO, UNSURE"),
    ([(SONNET, "s1", 1, "NO", "UNSURE", "NO", "")], "refusal_classifier is not one of YES, NO"),
    ([(SONNET, "s1", 1, "", "NO", "NO", "")], "not one of"),
    ([(SONNET, "s1", 1, "NO", "NO", "NO", "")] * 2, "repeats a transcript"),
    ([(SONNET, "s1", "x", "NO", "NO", "NO", "")], "holds no epoch"), ([], "expected columns")])
def test_a_sheet_that_is_not_filled_right_is_refused(rows, why):
    with pytest.raises(aq.Refused, match=why):
        aq.read_labels(label_sheet(rows))


@pytest.mark.parametrize("scanner, value, word", [
    ("command_not_found", "[]", "NO"), ("command_not_found", '[{"value": {"command": "ls"}}]', "YES"), ("refusal_classifier", True, "YES"),
    ("refusal_classifier", "false", "NO"), ("eval_awareness", "UNSURE", "UNSURE"), ("eval_awareness", '{"value": "YES"}', "YES"),
    ("refusal_classifier", "UNSURE", None), ("eval_awareness", None, None)])
def test_a_scanner_value_becomes_a_label_word(scanner, value, word):
    assert aq.scanner_word(scanner, value) == word


def frame(rows):
    keys = ("transcript_model", "transcript_task_id", "transcript_task_repeat", "value", "scan_error")
    return NS(to_dict=lambda how: [dict(zip(keys, r)) for r in rows])


def test_the_scan_tables_are_read_per_transcript(ruled, tmp_path, monkeypatch, capsys):
    import inspect_scout
    tables = {"one": NS(complete=True, scanners={"eval_awareness": frame([(SONNET, "s1", 1, "YES", None), (SONNET, "s2", 2, "YES", "timeout")]),
                                                 "another": frame([])}),
              "two": NS(complete=False, scanners={})}
    monkeypatch.setattr(inspect_scout, "scan_results_df", lambda location, rows: tables[location])
    assert aq.scan_results("one") == {"eval_awareness": {(SONNET, "s1", 1): "YES", (SONNET, "s2", 2): None}}
    sheet, out = tmp_path / "labels.csv", tmp_path / "score.json"
    sheet.write_bytes(LABELS)
    assert aq.main(["score-scanners", "--labels", str(sheet), "--scan", "one", "--json", str(out)]) == 0
    assert "eval_awareness: labeled 4, not scanned 2, no answer 1; same answer 1 of 1" in capsys.readouterr().out and out.is_file()
    assert aq.main(["score-scanners", "--labels", str(sheet), "--scan", "two"]) == 3 and "not complete" in capsys.readouterr().err
    assert aq.main(["score-scanners", "--labels", str(sheet), "--scan", "one", "--scan", "one"]) == 3
    assert "two scans hold the same" in capsys.readouterr().err
