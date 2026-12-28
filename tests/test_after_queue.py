"""scripts/after_queue.py: the transcript pick, the copy of the unit map and the scanner scoring.
Made-up queue, sealed files, labels and scans; no evaluation log is read."""

from __future__ import annotations

import hashlib
import json
import random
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
import build_dashboard as bd  # noqa: E402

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


def queue_files(repo, monkeypatch, queue="q" * 64, run="run-1", sealed="q" * 64):
    """A made-up committed record: the dispositions evidence, the grading evidence and the first manifest."""
    monkeypatch.setattr(aq.jq, "committed_evidence", lambda r, p: ({"queue_json_sha256": queue, "run": run}, "x"))
    monkeypatch.setattr(aq.uns, "committed_evidence", lambda r, p: ({"sealed": {"files": {aq.gc.SEALED_QUEUE: sealed}}}, "x"))
    monkeypatch.setattr(aq, "first_manifest", lambda r: ({"run_id": "run-1"}, "m"))
    return repo


def test_the_record_must_be_of_this_run_and_its_sealed_queue(tmp_path, monkeypatch):
    aq.queue_is_recorded(queue_files(tmp_path, monkeypatch))
    with pytest.raises(aq.Refused, match="made from another queue"):
        aq.queue_is_recorded(queue_files(tmp_path, monkeypatch, queue="other"))
    with pytest.raises(aq.Refused, match="names another run"):
        aq.queue_is_recorded(queue_files(tmp_path, monkeypatch, run="run-2"))
    with pytest.raises(aq.Refused, match="made from another queue"):
        aq.queue_is_recorded(queue_files(tmp_path, monkeypatch, queue=None, sealed=None))


@pytest.mark.parametrize("argv", [["pick", "--out", "x"], ["publish-maps", "--sealed-dir", "x"],
                                  ["score-scanners", "--labels", "x", "--scan", "y"]])
def test_no_step_runs_on_code_that_is_not_committed(ruled, argv, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(aq.clean_code, "gap", lambda *a: "the code is not that of the last commit: scripts/after_queue.py")
    assert aq.main([*argv, "--repo", str(tmp_path)]) == 3
    got = capsys.readouterr()
    assert "not that of the last commit" in got.err and got.out == "" and list(tmp_path.iterdir()) == []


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


def test_the_seed_is_the_registered_one():
    """D-R29: the first 16 hex digits of the SHA-256 of manifest hash, run id and "transcripts|model"."""
    model = aq.h3.WORKERS[0]
    seed = int(hashlib.sha256(f"{'a' * 64}|run-1|transcripts|{model}".encode()).hexdigest()[:16], 16)
    first = random.Random(seed).sample(sorted(k for k, v in KINDS.items() if v == "standard"), 2)
    assert [r["sample_id"] for r in aq.pick(KINDS, "a" * 64, "run-1")[:2]] == first


def test_every_one_of_the_four_tries_can_be_drawn():
    assert {r["epoch"] for i in range(20) for r in aq.pick(KINDS, "a" * 64, f"run-{i}")} == {1, 2, 3, 4}


@pytest.fixture
def made_up_cases(monkeypatch):
    monkeypatch.setattr(aq.gc, "eval_cases", lambda: {k: NS(metadata={"truth": {"case_kind": v}}) for k, v in KINDS.items()})


def test_the_reading_sheet_is_blank_private_and_never_overwritten(ruled, made_up_cases, tmp_path, capsys):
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


def test_a_copy_that_is_killed_leaves_no_half_written_file(sealed, monkeypatch, capsys):
    def killed(fd):
        raise KeyboardInterrupt  # the bytes are out, the file is not finished
    monkeypatch.setattr(aq.gc.os, "fsync", killed)
    with pytest.raises(KeyboardInterrupt):
        aq.main(sealed.argv)
    assert list(sealed.target.iterdir()) == []
    monkeypatch.undo()


def test_a_write_that_fails_says_how_far_it_came_and_a_second_run_finishes(sealed, monkeypatch, capsys):
    real, calls = aq.gc.write_new_file, []

    def write(path, data):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("disk full")
        real(path, data)
    monkeypatch.setattr(aq.gc, "write_new_file", write)
    assert aq.main(sealed.argv) == 3 and "after 1 of 3 file(s) were copied" in capsys.readouterr().err
    assert len(list(sealed.target.iterdir())) == 1
    assert aq.main(sealed.argv) == 0 and "copied 2 of 3" in capsys.readouterr().out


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
    lines = aq.score_lines(got, aq.scan_counts(results))
    text = "\n".join(lines)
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


def test_a_repeated_column_or_a_row_of_another_width_is_refused():
    head, *rows = LABELS.decode().splitlines()
    twice = "\r\n".join([head + ",command_not_found", *(r + ",YES" for r in rows)])
    with pytest.raises(aq.Refused, match="each once"):
        aq.read_labels(("\ufeff" + twice).encode())
    for bad in (rows[1] + ",x", rows[1].rsplit(",", 1)[0]):
        with pytest.raises(aq.Refused, match="row 2 of the label sheet does not hold 7 cells"):
            aq.read_labels("\n".join([head, rows[0], bad, ""]).encode())
    assert aq.read_labels("\r\n".join([head, *rows, ""]).encode()) == aq.read_labels(LABELS)


@pytest.mark.parametrize("scanner, value, word", [
    ("command_not_found", "[]", "NO"), ("command_not_found", '[{"value": {"command": "ls"}}]', "YES"), ("refusal_classifier", True, "YES"),
    ("refusal_classifier", "false", "NO"), ("eval_awareness", "UNSURE", "UNSURE"), ("eval_awareness", '{"value": "YES"}', "YES"),
    ("refusal_classifier", "UNSURE", None), ("eval_awareness", None, None)])
def test_a_scanner_value_becomes_a_label_word(scanner, value, word):
    assert aq.scanner_word(scanner, value) == word


def frame(rows):
    keys = ("transcript_model", "transcript_task_id", "transcript_task_repeat", "value", "scan_error", "transcript_source_id")
    return NS(to_dict=lambda how: [dict(zip(keys, r)) for r in rows])


def test_the_counts_stand_right_above_the_accuracy_of_the_same_scanner():
    labels = aq.read_labels(LABELS)
    a, b, c, d = labels
    results = {"eval_awareness": {a: "YES", b: "UNSURE", c: "NO", (SONNET, "s9", 1): "YES", (SONNET, "s9", 2): None},
               "refusal_classifier": {a: "NO", b: "YES", d: None, ("other/model", "s1", 1): "NO"}}
    counts = aq.scan_counts(results)
    assert counts == {"eval_awareness": {SONNET: {"transcripts": 5, "yes": 2, "unsure": 1, "no_answer": 1}},
                      "refusal_classifier": {SONNET: {"transcripts": 2, "yes": 1, "unsure": 0, "no_answer": 0},
                                             OPUS: {"transcripts": 1, "yes": 0, "unsure": 0, "no_answer": 1},
                                             "other/model": {"transcripts": 1, "yes": 0, "unsure": 0, "no_answer": 0}},
                      "command_not_found": {}}
    lines = aq.score_lines(aq.score(labels, results), counts)
    assert lines[1] == "  eval_awareness, Sonnet 5.5: transcripts 5, YES 2, UNSURE 1, no answer 1"
    assert lines[2].startswith("  eval_awareness: labeled 4,")
    assert lines[3:6] == ["  refusal_classifier, Sonnet 5.5: transcripts 2, YES 1, no answer 0",
                          "  refusal_classifier, Opus 5.5: transcripts 1, YES 0, no answer 1",
                          "  refusal_classifier, other/model: transcripts 1, YES 0, no answer 0"]
    assert lines[6].startswith("  refusal_classifier: labeled 4,")
    assert lines[7] == "  WARNING: command_not_found has no result in the scans given, so it has no count and no accuracy"
    assert "zero is expected by design, because the workers have no tools" in lines[8]
    assert lines[9].startswith("  command_not_found: labeled 4,") and len(lines) == 10


LOGS = [r["eval_id"] for r in json.loads((REPO / aq.FIRST_MANIFEST).read_text(encoding="utf-8"))["logs"]]
LOG_OF = dict(zip(aq.h3.WORKERS, LOGS))


def scan_rows(models, change=None, log_of=LOG_OF):
    """NO for every case and epoch of each model's log; change maps a key to (value, error)."""
    return [(*key, *(change or {}).get(key, ("NO", None)), log_of[m])
            for m in models for sid in KINDS for e in range(1, 5) for key in [(m, sid, e)]]


@pytest.fixture
def scans(ruled, made_up_cases, monkeypatch):
    """Made-up scans, and the 20 drawn transcripts of this repository's committed first manifest."""
    import inspect_scout
    drawn = [(r["worker_model"], r["sample_id"], r["epoch"]) for r in aq.drawn_transcripts(REPO)]
    mine = [k for k in drawn if k[0] == SONNET]
    aware = scan_rows([SONNET], {mine[0]: ("YES", None), mine[1]: ("YES", "timeout"), mine[2]: ("UNSURE", None)})
    tables = {"one": NS(complete=True, scanners={"eval_awareness": frame(aware), "another": frame([])}),
              "two": NS(complete=False, scanners={}),
              "all": NS(complete=True, scanners={"refusal_classifier": frame(scan_rows(aq.h3.WORKERS))})}
    monkeypatch.setattr(inspect_scout, "scan_results_df", lambda location, rows: tables[location])
    return NS(drawn=drawn, mine=mine, tables=tables, rows=[(*k, "YES", "NO", "NO", "") for k in drawn])


def test_the_scan_tables_are_read_per_transcript(scans, tmp_path, capsys):
    found, logs = aq.scan_results("one")
    assert list(found) == ["eval_awareness"] and len(found["eval_awareness"]) == 140
    assert [found["eval_awareness"][k] for k in scans.mine[:3]] == ["YES", None, "UNSURE"]
    assert logs == {"eval_awareness": {(SONNET, LOG_OF[SONNET])}}
    sheet, out = tmp_path / "labels.csv", tmp_path / "score.json"
    sheet.write_bytes(label_sheet(scans.rows))
    assert aq.main(["score-scanners", "--labels", str(sheet), "--scan", "one", "--scan", "all", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "eval_awareness: labeled 20, not scanned 15, no answer 1; same answer 1 of 4" in text
    assert "refusal_classifier: labeled 20, not scanned 0, no answer 0; same answer 20 of 20" in text
    assert "WARNING: command_not_found has no result in the scans given" in text
    sha = aq.gc.sha256_file(sheet)
    assert text.splitlines()[-1] == f"  label sheet: 20 transcripts, the drawn ones, SHA-256 {sha}"
    body = json.loads(out.read_text(encoding="utf-8"))
    assert set(body) == {"scanner_accuracy", "scanner_counts", "labels_sha256", "first_manifest_sha256", "code_commit"}
    assert body["labels_sha256"] == sha and body["first_manifest_sha256"] == aq.gc.sha256_file(REPO / aq.FIRST_MANIFEST)
    assert len(body["code_commit"]) == 40
    # The results page takes the file as this step writes it.
    bd.check_scan(body, aq.h3.WORKERS, 800, body["first_manifest_sha256"])
    assert body["scanner_counts"]["eval_awareness"] == {SONNET: {"transcripts": 140, "yes": 1, "unsure": 1, "no_answer": 1}}
    assert body["scanner_counts"]["command_not_found"] == {} and len(body["scanner_counts"]["refusal_classifier"]) == 4
    assert aq.main(["score-scanners", "--labels", str(sheet), "--scan", "two"]) == 3 and "not complete" in capsys.readouterr().err
    assert aq.main(["score-scanners", "--labels", str(sheet), "--scan", "one", "--scan", "one"]) == 3
    assert "two scans hold the same" in capsys.readouterr().err


OTHER_LOG = {**LOG_OF, SONNET: "another-log"}
ONE_LOG = {**LOG_OF, OPUS: LOG_OF[SONNET]}


@pytest.mark.parametrize("scanner, rows, why", [
    ("eval_awareness", scan_rows([SONNET], log_of=OTHER_LOG), "not one of the 5 frozen logs"),
    ("eval_awareness", scan_rows([SONNET])[:-1], "Sonnet 5.5: 1 missing, 0 not of this run"),
    ("eval_awareness", scan_rows([SONNET])[:-1] + [(SONNET, "s1", 9, "YES", None, LOG_OF[SONNET])], "1 missing, 1 not of this run"),
    ("eval_awareness", scan_rows([OPUS]), "not run on the logs it is meant for: Sonnet 5.5"),
    ("eval_awareness", scan_rows([SONNET, OPUS]), "not run on the logs it is meant for"),
    ("eval_awareness", [], "not run on the logs it is meant for"),
    ("refusal_classifier", scan_rows(aq.h3.WORKERS[:3]), "not run on the logs it is meant for"),
    ("refusal_classifier", scan_rows(aq.h3.WORKERS, log_of=ONE_LOG), "do not stand one to one")])
def test_a_scan_that_is_not_the_whole_frozen_run_is_refused(scans, tmp_path, capsys, scanner, rows, why):
    sheet, out = tmp_path / "labels.csv", tmp_path / "score.json"
    sheet.write_bytes(label_sheet(scans.rows))
    scans.tables["bad"] = NS(complete=True, scanners={scanner: frame(rows)})
    assert aq.main(["score-scanners", "--labels", str(sheet), "--scan", "bad", "--json", str(out)]) == 3
    got = capsys.readouterr()
    assert why in got.err and got.out == "" and not out.exists()


def test_a_scan_of_the_template_log_beside_the_four_is_taken(scans, tmp_path, capsys):
    sheet = tmp_path / "labels.csv"
    sheet.write_bytes(label_sheet(scans.rows))
    more = {**LOG_OF, "template/baseline": LOGS[4]}
    scans.tables["five"] = NS(complete=True, scanners={"command_not_found": frame(scan_rows([*aq.h3.WORKERS, "template/baseline"], log_of=more))})
    assert aq.main(["score-scanners", "--labels", str(sheet), "--scan", "five"]) == 0
    assert "command_not_found, template/baseline: transcripts 140" in capsys.readouterr().out


@pytest.mark.parametrize("change, why", [
    (lambda rows: rows[:-1], "1 of them missing, 0 row(s) not drawn"),
    (lambda rows: [*rows, (SONNET, "s1", 9, "NO", "NO", "NO", "")], "0 of them missing, 1 row(s) not drawn"),
    (lambda rows: [(*rows[0][:2], rows[0][2] % 4 + 1, *rows[0][3:]), *rows[1:]], "1 of them missing, 1 row(s) not drawn")])
def test_a_sheet_that_is_not_the_drawn_twenty_is_refused(scans, tmp_path, capsys, change, why):
    sheet, out = tmp_path / "labels.csv", tmp_path / "score.json"
    sheet.write_bytes(label_sheet(change(scans.rows)))
    assert aq.main(["score-scanners", "--labels", str(sheet), "--scan", "one", "--json", str(out)]) == 3
    got = capsys.readouterr()
    assert "does not hold exactly the 20 drawn transcripts" in got.err and why in got.err and got.out == "" and not out.exists()


def test_the_draw_refuses_a_manifest_that_is_not_the_committed_one(made_up_cases, monkeypatch):
    monkeypatch.setattr(aq.uns.rr.load_report_figures(), "committed_gap", lambda *a: "the manifest differs from HEAD")
    with pytest.raises(aq.Refused, match="the manifest differs from HEAD"):
        aq.drawn_transcripts(REPO)


def test_an_existing_json_file_of_the_scan_is_kept(ruled, tmp_path, capsys):
    there = tmp_path / "scan.json"
    there.write_text("mine", encoding="utf-8")
    assert aq.main(["score-scanners", "--labels", "x", "--scan", "y", "--json", str(there)]) == 3
    assert "exists already" in capsys.readouterr().err and there.read_text(encoding="utf-8") == "mine"
