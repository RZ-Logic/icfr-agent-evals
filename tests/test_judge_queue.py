"""scripts/judge_queue.py: the judge-queue dispositions sheet of decision D-R23 (queue).

The review records come from tests/test_run_report.py: two mock worker logs on a claimed
evaluation split, a first record frozen and a second look scored in a scratch repository,
every verdict synthetic. The sealed folder is synthetic too: a plan built from those mock
logs, synthetic judge replies, and result files written by the committed grading job code.
The validate, record and resolution tests use a queue folder built from hand-made queue
items. No evaluation case is built, read or scored, no API key is read, no model is called,
and this repository's own sealed folder, ledger, logs and review folders are never touched.
"""

from __future__ import annotations

import dataclasses
import json
import re
import shutil
import subprocess
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import gradingfactory as gf
import pytest
from inspect_ai.log import read_eval_log
from inspect_ai.model import ModelOutput
from test_run_report import (  # noqa: F401 - fixtures used by name
    LATER, SMALL, _package_checks_pass, _small_eval_logs_allowed, answer, base_log, commit_second, git, init_repo, rf,
    small, small_logs, small_scored)

from icfr_agent_evals.casefile import truth_of

jq = gf.load_script("judge_queue")
uns, gc, gs = jq.uns, jq.gc, jq.gs
gj = uns.gj
P, F = gf.parsed, gf.failed
RESAMPLES = 50
ORDER_SEED, BOOT_SEED, DRAW_SEED = 5, 11, 7
EVIDENCE_REL = f"docs/evidence/grading/{gc.EVIDENCE_FILE}"
REVIEWER = "Synthetic Reviewer"
TODAY = date.today().isoformat()
YESTERDAY = (date.today() - timedelta(days=1)).isoformat()
TOMORROW = (date.today() + timedelta(days=1)).isoformat()
GC_, CC_, BW_, GW_, AMB_ = jq.ALL_DISPOSITIONS


def test_all_dispositions_are_the_grading_stats_strings_in_order():
    assert jq.ALL_DISPOSITIONS == ("grader-correct", "calibrator-correct", "both-wrong", "grader-wrong",
                                   "ambiguous-edge-case-add-to-Verified-subset")
    assert set(jq.DISPOSITION_MEANS) == set(jq.ALL_DISPOSITIONS)


# --- A synthetic sealed folder over the small mock run ------------------------------------------

def admitted(small_logs, mutate=None):
    """The two small worker logs as admitted logs (the admission checks themselves are
    tested in tests/test_grading_job.py) and the cases their made-up ids stand for."""
    dev = gf.dev_cases()
    cases = {cid: dev[base] for cid, base in SMALL.items()}
    logs = []
    for label in ("alpha", "beta"):
        path = Path(small_logs[label])
        log = read_eval_log(str(path))
        if mutate is not None:
            mutate(log)
        logs.append(gc.WorkerLog(path=path, file=path.name, sha256=gc.sha256_file(path), eval_id=str(log.eval.eval_id),
                                 model=str(log.eval.model), log=log, run_config={}, reasoning_mode="",
                                 revision_commit="", revision_dirty=None, header_grader_step=1, resolved=(),
                                 by_key={(str(s.id), int(s.epoch)): s for s in log.samples}))
    return sorted(logs, key=lambda w: w.model), cases


def own_model_in_every_narrative(log):
    """Every narrative quotes its worker's model id: a leak the build must refuse."""
    for s in log.samples:
        s.output = ModelOutput.from_content(model=log.eval.model, content=answer(
            truth_of(s.metadata), f"Reserves differ from liabilities; written by {log.eval.model}."))


def other_narrative(log):
    for s in log.samples:
        s.output = ModelOutput.from_content(model=log.eval.model, content=answer(
            truth_of(s.metadata), "A different narrative than the judges saw."))


def make_plan(logs, cases):
    gens = gc.build_generations(logs, cases)
    units = gc.assign_unit_ids(gens, ORDER_SEED)
    by_model = {w.model: w for w in logs}
    for unit in units.values():
        unit["messages_sha256"] = gc.messages_sha256(gc.unit_messages(unit, by_model, cases))
    rows = []
    for uid in sorted(units):
        u = units[uid]
        if u["epoch"] in (1, 2):
            rows.append({"uid": uid, "model": u["model"], "sample_id": u["sample_id"], "epoch": u["epoch"],
                         "position": len(rows) + 1})
    return {"units": units, "generations": gens, "draw": {"rows": rows}}


def make_replies(plan):
    """Mostly agreement, with one queue item of each allowed-disposition kind."""
    drawn = sorted(r["uid"] for r in plan["draw"]["rows"])
    undrawn = sorted(set(plan["units"]) - set(drawn))
    grader, calibrator = {}, {}
    for i, uid in enumerate(sorted(plan["units"])):
        grader[uid] = P(i % 4, (2 * i + 1) % 4)
    for uid in drawn:
        calibrator[uid] = dict(grader[uid])
    grader[undrawn[0]] = F()                                        # grader-wrong, ambiguous
    grader[undrawn[1]] = P(2, 2, low_g=True)                        # grader-correct, grader-wrong, ambiguous
    grader[drawn[0]] = F("refused")                                 # calibrator-correct, both-wrong, ambiguous
    g = grader[drawn[1]]["scores"]
    calibrator[drawn[1]] = P((g[gf.G] + 2) % 4, g[gf.C])            # the four of section 7
    grader[drawn[2]], calibrator[drawn[2]] = P(1, 1), P(1, 1, low_c=True)
    calibrator[drawn[3]] = F()                                      # no calibrator score, grader parsed
    return {"grader": grader, "calibrator": calibrator}


def write_sealed(env, logs, plan, replies, folder: Path) -> dict:
    runs = rf.load_frozen_record(str(env.packet)).runs
    wl = []
    for w in logs:
        info = next(i for i in runs.values() if i.get("sha256") == w.sha256)
        wl.append({"model": w.model, "file": info["file_name"], "sha256": info["sha256"], "eval_id": info["eval_id"]})
    folder.mkdir(parents=True)
    bodies = {
        gc.SEALED_UNIT_MAP: {"run": gc.RUN_LABEL, "worker_logs": wl, "generations": plan["generations"],
                             "units": plan["units"]},
        gc.SEALED_DRAW_POOL: {"run": gc.RUN_LABEL, "rule": "test", "seed": DRAW_SEED, "seed_material_shas": {},
                              "pool": []},
        gc.SEALED_DRAWN: {"run": gc.RUN_LABEL, "case_order": [], "rows": plan["draw"]["rows"], "lost": [],
                          "calibrator_order": []},
        **gj.result_bodies(plan, replies, {}, bootstrap_seed=BOOT_SEED, resamples=RESAMPLES),
    }
    files = {name: gc.write_sealed(folder, name, body) for name, body in bodies.items()}
    return {"evidence": "full-run grading", "run": gc.RUN_LABEL, "worker_run_commit": "a783322",
            "worker_logs": [{k: w[k] for k in ("file", "sha256", "eval_id")} for w in wl],
            "seeds": {"bootstrap": BOOT_SEED, "calibrator_draw": DRAW_SEED},
            "sealed": {"folder": gc.SEALED_FOLDER_NAME, "files": files}}


def commit_file(repo: Path, rel: str, data: bytes, message: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    git(repo, "add", rel)
    git(repo, "commit", "-q", "-m", message, when=LATER)


def seal(env, small_logs, mutate=None):
    logs, cases = admitted(small_logs, mutate)
    plan = make_plan(logs, cases)
    replies = make_replies(plan)
    sealed = env.root / "grading" / gc.SEALED_FOLDER_NAME
    evidence = write_sealed(env, logs, plan, replies, sealed)
    commit_file(env.repo, EVIDENCE_REL, gc.canonical_bytes(evidence), "Grading evidence")
    return SimpleNamespace(env=env, sealed=sealed, evidence=evidence, logs=small_logs, admitted=(logs, cases),
                           plan=plan, replies=replies)


def admit_from(pair):
    def admit(paths):
        logs, cases = pair
        assert sorted(Path(p).resolve() for p in paths) == sorted(w.path.resolve() for w in logs)
        return logs, cases
    return admit


def build_argv(u, *extra) -> list[str]:
    env, logs = u.env, u.logs
    out = ["build", "--sealed-dir", str(u.sealed), "--worker", f"alpha={logs['alpha']}",
           "--worker", f"beta={logs['beta']}", "--template", str(logs["template"]), "--packet-dir", str(env.packet),
           "--second-look-dir", str(env.d2), "--repo", str(env.repo)]
    if env.d3.exists():
        out += ["--blind-check-dir", str(env.d3)]
    return out + list(extra)


def run_build(u, capsys, admit=None, *extra):
    code = jq.main(build_argv(u, *extra), resamples=RESAMPLES, admit=admit or admit_from(u.admitted))
    out = capsys.readouterr()
    return SimpleNamespace(code=code, out=out.out, err=out.err)


def queue_dir_of(u) -> Path:
    run_id = rf.load_frozen_record(str(u.env.packet)).meta["run_id"]
    return u.env.packet.parent / f"{run_id}{jq.QUEUE_DIR_SUFFIX}"


@pytest.fixture
def unsealed(small, small_logs):
    commit_second(small)
    return seal(small, small_logs)


def model_strings(u) -> list[str]:
    out = []
    for w in u.admitted[0]:
        out += [w.model, w.model.split("/", 1)[1]]
    return out


def test_build_refuses_and_writes_nothing_before_the_second_freeze(small, small_logs, capsys, monkeypatch):
    u = seal(small, small_logs)          # the second look is scored, not committed

    def boom(*a, **k):
        raise AssertionError("the sealed folder was opened before both freezes checked")

    for name in ("check_sealed_files", "recompute", "committed_evidence"):
        monkeypatch.setattr(uns, name, boom)
    r = run_build(u, capsys)
    assert r.code == jq.EXIT_REFUSED and r.out == ""
    assert "both run-report freeze checks must pass" in r.err and "second look" in r.err
    assert not queue_dir_of(u).exists()


def test_build_writes_three_blind_files_in_unit_id_order_and_never_overwrites(unsealed, capsys, tmp_path):
    u = unsealed
    r = run_build(u, capsys)
    assert r.code == jq.EXIT_OK, r.err
    folder = queue_dir_of(u)
    sealed_queue = json.loads((u.sealed / gc.SEALED_QUEUE).read_text(encoding="utf-8"))["items"]
    assert len(sealed_queue) == 6
    assert r.out.splitlines() == [f"judge queue folder: {folder.resolve()}", "queue items: 6",
                                  "items whose judge messages or replies name a model word (shown, not redacted): 0"]
    assert sorted(p.name for p in folder.iterdir()) == sorted([jq.BLANK_FILE, jq.PAGE_FILE, jq.META_FILE])
    assert not folder.resolve().is_relative_to(u.env.packet.resolve())

    blank_bytes = (folder / jq.BLANK_FILE).read_bytes()
    rows, gaps = jq.parse_sheet(blank_bytes, jq.BLANK_FILE)
    assert gaps == [] and blank_bytes == jq.csv_bytes(rows)
    assert [r_["unit_id"] for r_ in rows] == [i["unit_id"] for i in sealed_queue] == sorted(r_["unit_id"] for r_ in rows)
    for row, item in zip(rows, sealed_queue):
        assert row["tags"] == "|".join(item["tags"])
        assert row["allowed_dispositions"] == "|".join(item["allowed_dispositions"])
        assert all(row[c] == "" for c in ("disposition", "disposition_note", "disposed_by", "disposed_on"))
    assert {r_["allowed_dispositions"] for r_ in rows} == {"|".join(x) for x in (
        gs.DISPOSITIONS_WITH_CALIBRATOR, gs.DISPOSITIONS_NO_CALIBRATOR, gs.DISPOSITIONS_GRADER_FAILED,
        gs.DISPOSITIONS_GRADER_FAILED_NO_CALIBRATOR)}

    page = (folder / jq.PAGE_FILE).read_text(encoding="utf-8")
    for s in model_strings(u):
        assert s not in page and s.encode() not in blank_bytes
    for key in ('"sample_id"', '"epoch"', '"model"', '"log_file"'):
        assert key not in page
    assert jq.NO_FIGURE_CHANGES in page

    meta = json.loads((folder / jq.META_FILE).read_text(encoding="utf-8"))
    assert meta["queue_items"] == 6 and meta["run"] == "mock-eval-run" and meta["built_on"] == TODAY
    assert meta["queue_json_sha256"] == u.evidence["sealed"]["files"][gc.SEALED_QUEUE]
    assert meta["grading_evidence"] == {"file": gc.EVIDENCE_FILE,
                                        "sha256": gc.sha256_file(u.env.repo / EVIDENCE_REL)}
    assert meta["files"] == {jq.BLANK_FILE: gc.sha256_bytes(blank_bytes),
                             jq.PAGE_FILE: gc.sha256_file(folder / jq.PAGE_FILE)}
    assert meta["by_tag"] == gs.queue_counts(sealed_queue)["by_tag"]
    data = page_data_of(page)
    assert data["storage_key"] == f"judge-queue:mock-eval-run:{meta['queue_json_sha256']}"
    units = u.plan["units"]
    for item in data["items"]:
        assert gc.messages_sha256(item["messages"]) == units[item["unit_id"]]["messages_sha256"]

    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    again = run_build(u, capsys)
    assert again.code == jq.EXIT_REFUSED and "never overwritten" in again.err
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before

    # Fill, record, commit and read it back through the library function.
    choices = {rows[0]["unit_id"]: (rows[0]["allowed_dispositions"].split("|")[-1], "edge"),
               rows[1]["unit_id"]: (rows[1]["allowed_dispositions"].split("|")[0], "")}
    filled = write_sheet(tmp_path, fill_rows(rows, choices))
    assert jq.main(["record", "--queue-dir", str(folder), "--filled", str(filled), "--repo", str(u.env.repo)]) == 0
    capsys.readouterr()
    git(u.env.repo, "add", jq.EVIDENCE_DEFAULT.as_posix())
    git(u.env.repo, "commit", "-q", "-m", "Judge queue dispositions", when=LATER)
    block = jq.resolution_block(sealed_queue, folder, u.env.repo / jq.EVIDENCE_DEFAULT, u.env.repo)
    assert block["resolution"] == {"disposed": 2, "queue_items": 6, "rate": 2 / 6} and block["undisposed"] == 4


def test_build_refuses_a_model_id_quoted_in_a_judge_message(small, small_logs, capsys):
    commit_second(small)
    u = seal(small, small_logs, mutate=own_model_in_every_narrative)
    r = run_build(u, capsys)
    assert r.code == jq.EXIT_REFUSED and r.out == ""
    assert "worker model id string(s) appear in the page or the sheet" in r.err
    for s in model_strings(u):
        assert s not in r.err
    assert not queue_dir_of(u).exists()


def test_build_refuses_messages_that_do_not_hash_to_the_plan(unsealed, small_logs, capsys):
    r = run_build(unsealed, capsys, admit_from(admitted(small_logs, other_narrative)))
    assert r.code == jq.EXIT_REFUSED and "do not hash to the plan's messages hash" in r.err
    assert not queue_dir_of(unsealed).exists()


def test_build_refuses_a_queue_folder_inside_the_packet(unsealed, capsys):
    r = run_build(unsealed, capsys, None, "--queue-dir", str(unsealed.env.packet / "q"))
    assert r.code == jq.EXIT_REFUSED and "must not be the packet folder or sit inside it" in r.err
    assert not (unsealed.env.packet / "q").exists()


def test_build_runs_the_four_unseal_checks_in_order_after_both_freezes(unsealed, capsys, monkeypatch):
    calls = []
    for name in ("committed_evidence", "check_evidence_logs", "check_sealed_files", "recompute"):
        def spy(*a, _real=getattr(uns, name), _name=name, **k):
            calls.append(_name)
            return _real(*a, **k)
        monkeypatch.setattr(uns, name, spy)
    r = run_build(unsealed, capsys)
    assert r.code == jq.EXIT_OK, r.err
    assert calls == ["committed_evidence", "check_evidence_logs", "check_sealed_files", "recompute"]


def _gate_evidence_untracked(u):
    git(u.env.repo, "rm", "-q", "--cached", EVIDENCE_REL)
    git(u.env.repo, "commit", "-q", "-m", "Untrack the grading evidence", when=LATER)
    return "is not committed", (), None


def _gate_evidence_changed(u):
    path = u.env.repo / EVIDENCE_REL
    path.write_bytes(path.read_bytes() + b"\n")
    return "differs from the HEAD commit", (), None


def _gate_sealed_byte(u):
    path = u.sealed / gc.SEALED_QUEUE
    path.write_bytes(path.read_bytes() + b" ")
    return "does not match the SHA-256 the grading evidence records", (), None


def _gate_evidence_logs(u):
    body = json.loads(json.dumps(u.evidence))
    body["worker_logs"][0]["sha256"] = "0" * 64
    commit_file(u.env.repo, EVIDENCE_REL, gc.canonical_bytes(body), "Other worker logs")
    return "worker log(s) the frozen manifest does not", (), None


def _gate_admitted_other_sha(u):
    logs, cases = u.admitted
    other = [dataclasses.replace(logs[0], sha256="0" * 64), *logs[1:]]
    return "the admitted worker logs are not the logs the sealed unit map names", (), admit_from((other, cases))


def _gate_queue_dir_in_sealed(u):
    return "must not be the sealed folder or sit inside it", ("--queue-dir", str(u.sealed / "q")), None


@pytest.mark.parametrize("breaks", [_gate_evidence_untracked, _gate_evidence_changed, _gate_sealed_byte,
                                    _gate_evidence_logs, _gate_admitted_other_sha, _gate_queue_dir_in_sealed])
def test_build_refuses_each_failed_unseal_check_and_writes_nothing(unsealed, capsys, breaks):
    message, extra, admit = breaks(unsealed)
    r = run_build(unsealed, capsys, admit, *extra)
    assert r.code == jq.EXIT_REFUSED and r.out == "", r.err
    assert r.err.startswith("REFUSED: ") and message in r.err, r.err
    assert not queue_dir_of(unsealed).exists() and not (unsealed.sealed / "q").exists()
    for s in model_strings(unsealed):
        assert s not in r.err


# --- A hand-made queue folder -------------------------------------------------------------------

def synthetic_items():
    units = [{"uid": "u0001", "grader": P(1, 1)}, {"uid": "u0002", "grader": F()},
             {"uid": "u0003", "grader": P(2, 2, low_g=True)}, {"uid": "u0004", "grader": F("failed")},
             {"uid": "u0005", "grader": P(2, 2)}]
    rows = [gf.row("u0001", P(1, 1), P(3, 1)), gf.row("u0004", F("failed"), P(2, 2)),
            gf.row("u0005", P(2, 2), P(2, 2))]
    return gs.queue_items(units, rows)


TRICKY = "close </script><!-- and </SCRIPT> &    end"


def make_queue(folder: Path, items, built_on: str = TODAY):
    msgs = {it["unit_id"]: [{"role": "system", "content": "the grader prompt"},
                            {"role": "user", "content": f"case text {it['unit_id']} {TRICKY}"}] for it in items}
    meta = jq.write_queue(folder, run_id="mock-run", items=items, messages=msgs, queue_sha="ab" * 32,
                          evidence_file="grading.json", evidence_sha="cd" * 32,
                          worker_logs=[{"model": "mockllm/wkr-alpha"}], built_on=built_on)
    return SimpleNamespace(folder=folder, items=items, meta=meta, messages=msgs)


def queue_repo(repo: Path, queue_sha: str = "ab" * 32) -> None:
    """A repository whose committed grading evidence names the sealed queue make_queue builds from."""
    init_repo(repo)
    commit_file(repo, EVIDENCE_REL, gc.canonical_bytes(
        {"evidence": "full-run grading", "sealed": {"files": {gc.SEALED_QUEUE: queue_sha}}}), "Grading evidence")


@pytest.fixture
def q(tmp_path):
    return make_queue(tmp_path / "mock-run-judge-queue", synthetic_items())


def fill_rows(rows, choices, by=REVIEWER, on=TODAY):
    out = [dict(r) for r in rows]
    for r in out:
        if r["unit_id"] in choices:
            d, note = choices[r["unit_id"]]
            r.update(disposition=d, disposition_note=note, disposed_by=by, disposed_on=on)
    return out


def write_sheet(tmp_path: Path, rows, name="filled.csv") -> Path:
    path = tmp_path / name
    path.write_bytes(jq.csv_bytes(rows))
    return path


FULL = {"u0001": (CC_, "the calibrator read the cutoff right"), "u0002": (GW_, ""),
        "u0003": (GC_, 'a note, with "quotes"'), "u0004": (AMB_, "")}


def validate(q, path, capsys):
    code = jq.main(["validate", "--queue-dir", str(q.folder), "--filled", str(path)])
    out = capsys.readouterr()
    return SimpleNamespace(code=code, out=out.out, err=out.err)


def test_the_hand_made_queue_offers_every_allowed_set():
    items = synthetic_items()
    assert [i["unit_id"] for i in items] == ["u0001", "u0002", "u0003", "u0004"]
    assert [tuple(i["allowed_dispositions"]) for i in items] == [
        gs.DISPOSITIONS_WITH_CALIBRATOR, gs.DISPOSITIONS_GRADER_FAILED_NO_CALIBRATOR, gs.DISPOSITIONS_NO_CALIBRATOR,
        gs.DISPOSITIONS_GRADER_FAILED]


def test_page_escapes_its_data_and_states_no_figure_changes(q):
    page = (q.folder / jq.PAGE_FILE).read_text(encoding="utf-8")
    data_text = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1)
    for bad in ("</", "<!--", " ", " "):
        assert bad not in data_text
    assert page.count("</script>") == 2
    data = json.loads(data_text)
    assert [i["messages"] for i in data["items"]] == [q.messages[u] for u in ("u0001", "u0002", "u0003", "u0004")]
    assert "No disposition changes any grade, mean, gate or breaker rate." in page
    assert "http://" not in page and "https://" not in page
    assert data["columns"] == list(jq.CSV_COLUMNS)
    assert data["storage_key"] == "judge-queue:mock-run:" + "ab" * 32


def test_the_page_data_holds_each_judges_scores_under_its_own_name():
    item = {"unit_id": "u1", "tags": [], "allowed_dispositions": [], "grader": {"scores": 3}, "calibrator": {"scores": 0}}
    row = jq.page_data("mock-run", "0" * 64, [item], {"u1": []})["items"][0]
    assert row["grader"] == {"scores": 3} and row["calibrator"] == {"scores": 0}


def test_write_queue_refuses_a_model_id_and_writes_nothing(tmp_path):
    items = synthetic_items()
    msgs = {it["unit_id"]: [{"role": "user", "content": "text by wkr-alpha"}] for it in items}
    with pytest.raises(jq.Refused, match="worker model id"):
        jq.write_queue(tmp_path / "qq", run_id="r", items=items, messages=msgs, queue_sha="a", evidence_file="e",
                       evidence_sha="b", worker_logs=[{"model": "mockllm/wkr-alpha"}], built_on=TODAY)
    assert not (tmp_path / "qq").exists()


def test_write_queue_refuses_a_model_id_in_any_letter_case(tmp_path):
    items = synthetic_items()
    msgs = {it["unit_id"]: [{"role": "user", "content": "text by WKR-Alpha"}] for it in items}
    with pytest.raises(jq.Refused, match="worker model id"):
        jq.write_queue(tmp_path / "qq", run_id="r", items=items, messages=msgs, queue_sha="a", evidence_file="e",
                       evidence_sha="b", worker_logs=[{"model": "mockllm/wkr-alpha"}], built_on=TODAY)
    assert not (tmp_path / "qq").exists()


def test_write_queue_counts_items_that_name_a_model_word_and_shows_them(tmp_path):
    items = synthetic_items()
    msgs = {it["unit_id"]: [{"role": "user", "content": "a plain narrative"}] for it in items}
    msgs["u0002"] = [{"role": "user", "content": "As Sonnet, I reconcile the wallet."}]
    msgs["u0003"] = [{"role": "user", "content": "the sonnets of the close run"}]   # not a whole word
    meta = jq.write_queue(tmp_path / "qq", run_id="r", items=items, messages=msgs, queue_sha="a", evidence_file="e",
                          evidence_sha="b", worker_logs=[{"model": "mockllm/wkr-alpha"}], built_on=TODAY)
    assert meta["model_word_items"] == 1
    assert json.loads((tmp_path / "qq" / jq.META_FILE).read_text(encoding="utf-8"))["model_word_items"] == 1
    assert "As Sonnet, I reconcile" in (tmp_path / "qq" / jq.PAGE_FILE).read_text(encoding="utf-8")


def flaky_writes(monkeypatch, fail_on: int, error: BaseException):
    """Make the fail_on-th gc.write_new_file call raise error; the others write."""
    real, calls = gc.write_new_file, []

    def write(path, data):
        calls.append(path)
        if len(calls) == fail_on:
            raise error
        real(path, data)
    monkeypatch.setattr(gc, "write_new_file", write)
    return calls


def test_write_queue_keeps_nothing_when_a_later_write_fails(tmp_path, monkeypatch):
    calls = flaky_writes(monkeypatch, 3, OSError("disk full"))
    with pytest.raises(jq.Refused, match="nothing is kept"):
        make_queue(tmp_path / "made" / "qq", synthetic_items())
    assert len(calls) == 3 and not (tmp_path / "made").exists()


@pytest.mark.parametrize("left, named", [([jq.BLANK_FILE], "holds queue-blank.csv but no queue-meta.json"),
                                         ([jq.BLANK_FILE, jq.PAGE_FILE], "holds queue-blank.csv and queue-page.html but no")])
def test_a_build_that_was_cut_off_is_named_and_may_be_deleted(q, tmp_path, capsys, left, named):
    path = write_sheet(tmp_path, fill_rows(jq.blank_rows(q.items), FULL))
    for name in {jq.BLANK_FILE, jq.PAGE_FILE, jq.META_FILE} - set(left):
        (q.folder / name).unlink()
    kept = {n: (q.folder / n).read_bytes() for n in left}
    with pytest.raises(jq.Refused) as e:
        make_queue(q.folder, synthetic_items())
    queue_repo(tmp_path / "repo")
    r = record(q, path, capsys, tmp_path / "repo")
    assert r.code == jq.EXIT_REFUSED and r.out == ""
    for text in (str(e.value), r.err):
        assert named in text and "was cut off" in text and "This folder may be deleted" in text
    assert {p.name: p.read_bytes() for p in q.folder.iterdir()} == kept
    shutil.rmtree(q.folder)
    make_queue(q.folder, synthetic_items())               # the way out works


def test_a_finished_or_recorded_folder_is_never_called_deletable(q):
    (q.folder / jq.RECORD_FILE).write_bytes(b"a record")
    for gone in ((), (jq.META_FILE,)):
        for name in gone:
            (q.folder / name).unlink()
        with pytest.raises(jq.Refused, match="never overwritten") as e:
            make_queue(q.folder, synthetic_items())
        assert "deleted" not in str(e.value)


def test_empty_queue_writes_three_files_with_no_rows(tmp_path):
    e = make_queue(tmp_path / "empty", [])
    assert (e.folder / jq.BLANK_FILE).read_bytes() == (",".join(jq.CSV_COLUMNS) + "\n").encode()
    assert e.meta["queue_items"] == 0 and (e.folder / jq.PAGE_FILE).is_file()


def test_validate_accepts_a_full_sheet(q, tmp_path, capsys):
    r = validate(q, write_sheet(tmp_path, fill_rows(jq.blank_rows(q.items), FULL)), capsys)
    assert r.code == jq.EXIT_OK, r.err
    assert r.out.splitlines() == ["queue items: 4", f"  {GC_}: 1", f"  {CC_}: 1", f"  {BW_}: 0", f"  {GW_}: 1",
                                  f"  {AMB_}: 1", "  undisposed: 0", "resolution rate: 4 of 4 (1.0000)"]


def test_validate_accepts_a_partial_sheet(q, tmp_path, capsys):
    part = {k: FULL[k] for k in ("u0002", "u0004")}
    r = validate(q, write_sheet(tmp_path, fill_rows(jq.blank_rows(q.items), part)), capsys)
    assert r.code == jq.EXIT_OK, r.err
    assert "  undisposed: 2" in r.out and "resolution rate: 2 of 4 (0.5000)" in r.out


def _refused(q, tmp_path, capsys, rows, *needles):
    r = validate(q, write_sheet(tmp_path, rows), capsys)
    assert r.code == jq.EXIT_REFUSED and r.out == ""
    for n in needles:
        assert n in r.err, r.err
    return r


def test_validate_refuses_a_value_outside_the_rows_allowed_set(q, tmp_path, capsys):
    rows = fill_rows(jq.blank_rows(q.items), {"u0002": (GC_, "")})   # grader-correct on a grader-failed item
    _refused(q, tmp_path, capsys, rows, f"unit u0002: disposition '{GC_}' is not one this item allows")


def test_validate_refuses_wrong_order_missing_and_extra_rows(q, tmp_path, capsys):
    rows = jq.blank_rows(q.items)
    _refused(q, tmp_path, capsys, [rows[1], rows[0], *rows[2:]], "not in the blank sheet's unit-id order")
    _refused(q, tmp_path, capsys, rows[:-1], "1 queue item(s) have no row: u0004")
    extra = dict(rows[0], unit_id="u0099")
    _refused(q, tmp_path, capsys, [*rows, extra], "1 row(s) name a unit id outside the queue: u0099")
    _refused(q, tmp_path, capsys, [*rows, rows[0]], "more than one row: u0001")


def test_validate_refuses_changed_tags_and_allowed_values(q, tmp_path, capsys):
    rows = jq.blank_rows(q.items)
    rows[0]["tags"] = gs.TAG_GRADER_LOW
    rows[2]["allowed_dispositions"] = "|".join(jq.ALL_DISPOSITIONS)
    _refused(q, tmp_path, capsys, rows, "unit u0001: tags differ", "unit u0003: allowed_dispositions differ")


def test_validate_refuses_dates_outside_the_window(q, tmp_path, capsys):
    blank = jq.blank_rows(q.items)
    _refused(q, tmp_path, capsys, fill_rows(blank, {"u0001": FULL["u0001"]}, on=YESTERDAY),
             f"is before the queue was built ({TODAY})")
    _refused(q, tmp_path, capsys, fill_rows(blank, {"u0001": FULL["u0001"]}, on=TOMORROW),
             f"is after today ({TODAY})")
    _refused(q, tmp_path, capsys, fill_rows(blank, {"u0001": FULL["u0001"]}, on="12/12/2026"),
             "is not a date YYYY-MM-DD")


def test_validate_refuses_by_note_and_date_without_a_disposition(q, tmp_path, capsys):
    rows = jq.blank_rows(q.items)
    rows[1].update(disposed_by=REVIEWER, disposed_on=TODAY)
    rows[2]["disposition_note"] = "left over"
    _refused(q, tmp_path, capsys, rows, "unit u0002: disposed_by, disposed_on set with no disposition",
             "unit u0003: disposition_note set with no disposition")


def test_validate_refuses_an_empty_reviewer_and_a_line_break(q, tmp_path, capsys):
    rows = fill_rows(jq.blank_rows(q.items), {"u0001": (CC_, "two\nlines"), "u0002": FULL["u0002"]})
    rows[1]["disposed_by"] = ""
    _refused(q, tmp_path, capsys, rows, "unit u0001: disposition_note holds a line break",
             "unit u0002: disposed_by is empty")


def test_validate_refuses_a_changed_blank_sheet_and_a_bom(q, tmp_path, capsys):
    good = write_sheet(tmp_path, fill_rows(jq.blank_rows(q.items), FULL))
    bom = tmp_path / "bom.csv"
    bom.write_bytes(b"\xef\xbb\xbf" + good.read_bytes())
    r = validate(q, bom, capsys)
    assert r.code == jq.EXIT_REFUSED and "byte order mark" in r.err
    blank = q.folder / jq.BLANK_FILE
    blank.write_bytes(blank.read_bytes() + b"\n")
    r = validate(q, good, capsys)
    assert r.code == jq.EXIT_REFUSED and f"{jq.BLANK_FILE} does not hash to {jq.META_FILE}" in r.err


def test_validate_refuses_a_meta_whose_item_count_is_not_the_blank_sheets(q, tmp_path, capsys):
    meta_path = q.folder / jq.META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["queue_items"] = 5
    meta_path.write_bytes(gc.canonical_bytes(meta))
    _refused(q, tmp_path, capsys, jq.blank_rows(q.items), f"{jq.BLANK_FILE} holds 4 row(s), not the 5")


def record(q, path, capsys, repo: Path, *extra):
    code = jq.main(["record", "--queue-dir", str(q.folder), "--filled", str(path), "--repo", str(repo), *extra])
    out = capsys.readouterr()
    return SimpleNamespace(code=code, out=out.out, err=out.err)


def test_two_reviewers_are_refused_at_validate_and_record(q, tmp_path, capsys):
    rows = fill_rows(jq.blank_rows(q.items), FULL)
    rows[3]["disposed_by"] = "Another Reviewer"
    path = write_sheet(tmp_path, rows)
    _refused(q, tmp_path, capsys, rows, "names 2 reviewers")
    r = record(q, path, capsys, tmp_path / "repo")
    assert r.code == jq.EXIT_REFUSED and "names 2 reviewers" in r.err
    assert not (q.folder / jq.RECORD_FILE).exists() and not (tmp_path / "repo").exists()


def test_record_writes_a_canonical_sheet_and_counts_only_evidence(q, tmp_path, capsys):
    part = {k: FULL[k] for k in ("u0001", "u0003", "u0004")}
    rows = fill_rows(jq.blank_rows(q.items), part)
    path = tmp_path / "filled.csv"
    path.write_bytes(jq.csv_bytes(rows).replace(b"\n", b"\r\n"))       # a CRLF sheet is read, then written LF
    repo = tmp_path / "repo"
    queue_repo(repo)
    r = record(q, path, capsys, repo)
    assert r.code == jq.EXIT_OK, r.err
    written = (q.folder / jq.RECORD_FILE).read_bytes()
    assert written == jq.csv_bytes(rows) and b"\r" not in written and not written.startswith(b"\xef\xbb\xbf")
    ev_path = repo / jq.EVIDENCE_DEFAULT
    ev_bytes = ev_path.read_bytes()
    assert ev_bytes == gc.canonical_bytes(json.loads(ev_bytes))
    ev = json.loads(ev_bytes)
    assert ev == {
        "evidence": "judge-queue dispositions", "run": "mock-run", "queue_items": 4, "queue_json_sha256": "ab" * 32,
        "queue_meta_sha256": gc.sha256_file(q.folder / jq.META_FILE), "dispositions_csv_sha256": gc.sha256_bytes(written),
        "counts": {GC_: 1, CC_: 1, BW_: 0, GW_: 0, AMB_: 1}, "undisposed": 1,
        "resolution": {"disposed": 3, "queue_items": 4, "rate": 0.75}, "reviewer": REVIEWER,
        "first_disposed_on": TODAY, "last_disposed_on": TODAY, "recorded_on": TODAY, "statement": jq.STATEMENT}
    for uid in ("u0001", "u0002", "u0003", "u0004"):
        assert uid.encode() not in ev_bytes
    assert b"the calibrator read" not in ev_bytes
    assert f"Dispositioned-by: {REVIEWER}, {TODAY}" in r.out.splitlines()       # the bare trailer, nothing before it
    assert "resolution rate: 3 of 4 (0.7500)" in r.out
    again = record(q, path, capsys, repo)
    assert again.code == jq.EXIT_REFUSED and "never overwritten" in again.err
    assert (q.folder / jq.RECORD_FILE).read_bytes() == written and ev_path.read_bytes() == ev_bytes


def test_record_refuses_a_sheet_with_no_disposition_at_all(q, tmp_path, capsys):
    repo = tmp_path / "repo"
    queue_repo(repo)
    blank = write_sheet(tmp_path, jq.blank_rows(q.items))
    r = record(q, blank, capsys, repo)
    assert r.code == jq.EXIT_REFUSED and r.out == ""
    assert "no disposition for any of the 4 queue item(s)" in r.err and "Nothing was written" in r.err
    assert not (q.folder / jq.RECORD_FILE).exists() and not (repo / jq.EVIDENCE_DEFAULT).exists()
    one = write_sheet(tmp_path, fill_rows(jq.blank_rows(q.items), {"u0002": FULL["u0002"]}))
    r = record(q, one, capsys, repo)                       # one ruling of four is a partial sheet, which is allowed
    assert r.code == jq.EXIT_OK and "resolution rate: 1 of 4 (0.2500)" in r.out


def test_a_record_that_was_cut_off_is_named_with_the_way_back(q, tmp_path, capsys):
    repo = tmp_path / "repo"
    queue_repo(repo)
    path = write_sheet(tmp_path, fill_rows(jq.blank_rows(q.items), FULL))
    left = q.folder / jq.RECORD_FILE
    left.write_bytes(path.read_bytes())                    # what a stop between the two writes leaves
    r = record(q, path, capsys, repo)
    assert r.code == jq.EXIT_REFUSED and r.out == ""
    for words in ("the record step was cut off between its two writes", "never overwritten", "remove dispositions.csv by hand",
                  "add a row to DEVIATIONS.md (decision D-R25)"):
        assert words in r.err
    assert left.read_bytes() == path.read_bytes() and not (repo / jq.EVIDENCE_DEFAULT).exists()
    left.unlink()
    assert record(q, path, capsys, repo).code == jq.EXIT_OK
    again = record(q, path, capsys, repo)                  # both files are there: a finished record, not a cut one
    assert again.code == jq.EXIT_REFUSED and "cut off" not in again.err


def test_record_refuses_when_the_evidence_exists_and_writes_nothing(q, tmp_path, capsys):
    path = write_sheet(tmp_path, fill_rows(jq.blank_rows(q.items), FULL))
    ev = tmp_path / "ev.json"
    ev.write_text("{}", encoding="utf-8")
    r = record(q, path, capsys, tmp_path, "--evidence", str(ev))
    assert r.code == jq.EXIT_REFUSED and "the evidence file ev.json already exists" in r.err
    assert not (q.folder / jq.RECORD_FILE).exists()


@pytest.mark.parametrize("named, why", [("ef" * 32, "it was made from another queue"), (None, "is missing")])
def test_record_refuses_a_queue_folder_that_is_not_of_the_committed_grading_evidence(q, tmp_path, capsys, named, why):
    repo = tmp_path / "repo"
    init_repo(repo) if named is None else queue_repo(repo, named)
    path = write_sheet(tmp_path, fill_rows(jq.blank_rows(q.items), FULL))
    r = record(q, path, capsys, repo)
    assert r.code == jq.EXIT_REFUSED and r.out == "" and jq.META_FILE in r.err and why in r.err
    assert not (q.folder / jq.RECORD_FILE).exists() and not (repo / jq.EVIDENCE_DEFAULT).exists()


def test_a_second_record_of_the_run_at_another_path_is_refused(q, tmp_path, capsys):
    repo = tmp_path / "repo"
    queue_repo(repo)
    assert record(q, write_sheet(tmp_path, fill_rows(jq.blank_rows(q.items), {"u0002": FULL["u0002"]})), capsys, repo).code == 0
    again = make_queue(tmp_path / "copy-judge-queue", synthetic_items())
    r = record(again, write_sheet(tmp_path, fill_rows(jq.blank_rows(q.items), FULL), "full.csv"), capsys, repo,
               "--evidence", str(repo / "docs/evidence/grading/second.json"))
    assert r.code == jq.EXIT_REFUSED and "one run has one record" in r.err
    assert not (again.folder / jq.RECORD_FILE).exists() and not (repo / "docs/evidence/grading/second.json").exists()


def test_record_refuses_an_evidence_path_under_a_file_and_a_retry_then_works(q, tmp_path, capsys):
    repo = tmp_path / "repo"
    queue_repo(repo)
    path = write_sheet(tmp_path, fill_rows(jq.blank_rows(q.items), FULL))
    blocker = repo / "blocker"
    blocker.write_text("a file, not a folder\n", encoding="utf-8")
    r = record(q, path, capsys, repo, "--evidence", str(blocker / "ev.json"))
    assert r.code == jq.EXIT_REFUSED and r.out == "" and "which is a file, not a folder" in r.err
    assert not (q.folder / jq.RECORD_FILE).exists()
    again = record(q, path, capsys, repo)
    assert again.code == jq.EXIT_OK, again.err
    assert (q.folder / jq.RECORD_FILE).is_file() and (repo / jq.EVIDENCE_DEFAULT).is_file()


def test_record_refuses_a_repo_that_is_missing_or_not_git_and_evidence_outside_it(q, tmp_path, capsys):
    path = write_sheet(tmp_path, fill_rows(jq.blank_rows(q.items), FULL))
    missing = tmp_path / "nowhere"
    r = record(q, path, capsys, missing)
    assert r.code == jq.EXIT_REFUSED and r.out == "" and "does not exist" in r.err
    assert not missing.exists()
    plain = tmp_path / "plain"
    plain.mkdir()
    r = record(q, path, capsys, plain)
    assert r.code == jq.EXIT_REFUSED and "is not a git work tree" in r.err
    assert not (plain / "docs").exists()
    repo = tmp_path / "repo"
    queue_repo(repo)
    outside = tmp_path / "outside" / "ev.json"
    r = record(q, path, capsys, repo, "--evidence", str(outside))
    assert r.code == jq.EXIT_REFUSED and "is not inside the repository" in r.err
    assert not outside.parent.exists() and not (q.folder / jq.RECORD_FILE).exists()


@pytest.mark.parametrize("error", [OSError("disk full"), KeyboardInterrupt()])
def test_record_keeps_nothing_when_the_evidence_write_fails(q, tmp_path, capsys, monkeypatch, error):
    repo = tmp_path / "repo"
    queue_repo(repo)
    path = write_sheet(tmp_path, fill_rows(jq.blank_rows(q.items), FULL))
    calls = flaky_writes(monkeypatch, 2, error)
    if isinstance(error, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            record(q, path, capsys, repo)
    else:
        r = record(q, path, capsys, repo)
        assert r.code == jq.EXIT_REFUSED and r.out == "" and "nothing is kept" in r.err
    assert len(calls) == 2
    assert not (q.folder / jq.RECORD_FILE).exists() and not (repo / jq.EVIDENCE_DEFAULT).exists()
    monkeypatch.undo()
    again = record(q, path, capsys, repo)
    assert again.code == jq.EXIT_OK, again.err


def test_record_of_an_empty_queue_gives_a_null_rate(tmp_path, capsys):
    e = make_queue(tmp_path / "empty", [])
    path = write_sheet(tmp_path, [])
    queue_repo(tmp_path / "repo")
    r = record(e, path, capsys, tmp_path / "repo")
    assert r.code == jq.EXIT_OK, r.err
    ev = json.loads((tmp_path / "repo" / jq.EVIDENCE_DEFAULT).read_text(encoding="utf-8"))
    assert ev["resolution"] == {"disposed": 0, "queue_items": 0, "rate": None}
    assert ev["queue_items"] == 0 and ev["undisposed"] == 0 and ev["reviewer"] is None
    assert "resolution rate: 0 of 0 (undefined)" in r.out


# --- resolution_block ---------------------------------------------------------------------------

@pytest.fixture
def recorded(q, tmp_path, capsys):
    repo = tmp_path / "repo"
    queue_repo(repo)
    rows = fill_rows(jq.blank_rows(q.items), {k: FULL[k] for k in ("u0001", "u0002", "u0004")})
    assert record(q, write_sheet(tmp_path, rows), capsys, repo).code == 0
    ev = repo / jq.EVIDENCE_DEFAULT
    return SimpleNamespace(q=q, repo=repo, ev=ev, rows=rows)


def commit_evidence(rec, message="Judge queue dispositions"):
    git(rec.repo, "add", jq.EVIDENCE_DEFAULT.as_posix())
    git(rec.repo, "commit", "-q", "-m", message)


def test_resolution_block_reports_counts_and_rate(recorded):
    commit_evidence(recorded)
    block = jq.resolution_block(recorded.q.items, recorded.q.folder, recorded.ev, recorded.repo)
    assert block == {"evidence_file": jq.EVIDENCE_DEFAULT.name, "evidence_sha256": gc.sha256_file(recorded.ev),
                     "queue_items": 4, "counts": {GC_: 0, CC_: 1, BW_: 0, GW_: 1, AMB_: 1}, "undisposed": 1,
                     "resolution": {"disposed": 3, "queue_items": 4, "rate": 0.75}}


def test_resolution_block_refuses_uncommitted_or_changed_evidence(recorded):
    with pytest.raises(jq.Refused, match="is not committed"):
        jq.resolution_block(recorded.q.items, recorded.q.folder, recorded.ev, recorded.repo)
    commit_evidence(recorded)
    recorded.ev.write_bytes(recorded.ev.read_bytes() + b"\n")
    with pytest.raises(jq.Refused, match="differs from the HEAD commit"):
        jq.resolution_block(recorded.q.items, recorded.q.folder, recorded.ev, recorded.repo)


def test_resolution_block_refuses_a_changed_dispositions_file(recorded):
    commit_evidence(recorded)
    path = recorded.q.folder / jq.RECORD_FILE
    path.write_bytes(path.read_bytes().replace(b"the calibrator read", b"the grader read"))
    with pytest.raises(jq.Refused, match="does not match the SHA-256"):
        jq.resolution_block(recorded.q.items, recorded.q.folder, recorded.ev, recorded.repo)


def test_resolution_block_refuses_other_unit_ids(recorded):
    commit_evidence(recorded)
    with pytest.raises(jq.Refused, match="are not the recomputed queue's, in order"):
        jq.resolution_block(recorded.q.items[1:], recorded.q.folder, recorded.ev, recorded.repo)


def test_resolution_block_refuses_a_value_the_recomputed_item_does_not_allow(recorded):
    commit_evidence(recorded)
    items = [dict(i) for i in recorded.q.items]
    items[1]["allowed_dispositions"] = [AMB_]           # u0002 holds grader-wrong
    with pytest.raises(jq.Refused, match="not allowed for their recomputed queue item"):
        jq.resolution_block(items, recorded.q.folder, recorded.ev, recorded.repo)


def test_resolution_block_refuses_evidence_counts_that_differ(recorded):
    body = json.loads(recorded.ev.read_text(encoding="utf-8"))
    body["counts"][GC_] += 1
    body["resolution"]["disposed"] += 1
    recorded.ev.write_bytes(gc.canonical_bytes(body))
    commit_evidence(recorded)
    with pytest.raises(jq.Refused) as e:
        jq.resolution_block(recorded.q.items, recorded.q.folder, recorded.ev, recorded.repo)
    assert any("counts differ" in g for g in e.value.gaps) and any("resolution differ" in g for g in e.value.gaps)


@pytest.mark.parametrize("key", ["undisposed", "queue_items"])
def test_resolution_block_refuses_one_evidence_figure_that_differs(recorded, key):
    body = json.loads(recorded.ev.read_text(encoding="utf-8"))
    body[key] += 1
    recorded.ev.write_bytes(gc.canonical_bytes(body))
    commit_evidence(recorded)
    with pytest.raises(jq.Refused) as e:
        jq.resolution_block(recorded.q.items, recorded.q.folder, recorded.ev, recorded.repo)
    assert e.value.gaps and all(f"evidence's {key} differ" in g for g in e.value.gaps), e.value.gaps


def test_resolution_block_refuses_the_same_ids_in_another_order(recorded):
    commit_evidence(recorded)
    with pytest.raises(jq.Refused, match="are not the recomputed queue's, in order"):
        jq.resolution_block(list(reversed(recorded.q.items)), recorded.q.folder, recorded.ev, recorded.repo)


def test_resolution_block_binds_the_record_to_the_sealed_queue_and_the_run(recorded):
    commit_evidence(recorded)
    args = (recorded.q.items, recorded.q.folder, recorded.ev, recorded.repo)
    block = jq.resolution_block(*args, queue_sha256="ab" * 32, run="mock-run")
    assert block["resolution"] == {"disposed": 3, "queue_items": 4, "rate": 0.75}
    with pytest.raises(jq.Refused, match="was made from another queue"):
        jq.resolution_block(*args, queue_sha256="cd" * 32, run="mock-run")
    with pytest.raises(jq.Refused, match="names another run than the frozen record"):
        jq.resolution_block(*args, queue_sha256="ab" * 32, run="other-run")


def test_resolution_block_refuses_another_evidence_kind(recorded):
    body = json.loads(recorded.ev.read_text(encoding="utf-8"))
    body["evidence"] = "full-run grading"
    recorded.ev.write_bytes(gc.canonical_bytes(body))
    commit_evidence(recorded)
    with pytest.raises(jq.Refused, match="is not a judge-queue dispositions evidence file"):
        jq.resolution_block(recorded.q.items, recorded.q.folder, recorded.ev, recorded.repo)


def test_resolution_block_is_a_run_report_refusal():
    assert issubclass(jq.Refused, uns.Refused) and issubclass(jq.Refused, uns.rr.Refused)


# --- The page script, driven in node ------------------------------------------------------------

_PRELUDE = r"""
const DATA = __DATA__;
const SCRIPT = __SCRIPT__;
const PLAN = __PLAN__;
const els = {}, store = {}, blobs = [], jumps = [], statuses = [], downloads = [], confirms = [];
global.CONFIRM = true; global.STORE_FAIL = false;
function fake(tag){
  const n = {tag: tag, style: {}, children: [], listeners: {}, files: [], value: "", textContent: "", attrs: {},
    classes: new Set(),
    get firstChild(){ return this.children[0] || null; },
    appendChild(c){ this.children.push(c); return c; },
    removeChild(c){ this.children.splice(this.children.indexOf(c), 1); return c; },
    addEventListener(t, f){ this.listeners[t] = f; },
    setAttribute(k, v){ this.attrs[k] = String(v); }, getAttribute(k){ return k in this.attrs ? this.attrs[k] : null; },
    scrollIntoView(){ jumps.push(this.attrs["data-unit"]); }, blur(){ this.blurred = true; },
    click(){ if (this.tag === "a") downloads.push(this.download); }};
  n.classList = {add(c){ n.classes.add(c); }, remove(c){ n.classes.delete(c); }, contains(c){ return n.classes.has(c); },
                 toggle(c, on){ if (on === undefined) on = !n.classes.has(c); if (on) n.classes.add(c); else n.classes.delete(c); return on; }};
  return n;
}
global.document = {
  getElementById(id){ if (id === "data") return {textContent: DATA}; if (!els[id]) els[id] = fake(id); return els[id]; },
  createElement(tag){ return fake(tag); }, createTextNode(t){ return fake("#text"); }, body: fake("body")};
global.window = {localStorage: {getItem(k){ return k in store ? store[k] : null; },
                                setItem(k, v){ if (STORE_FAIL) throw new Error("quota"); store[k] = v; },
                                removeItem(k){ delete store[k]; }},
                 confirm(m){ confirms.push(m); return CONFIRM; }};
URL.createObjectURL = function(b){ blobs.push(b); return "blob:x"; };
URL.revokeObjectURL = function(){};
global.setTimeout = function(){ return 0; };
global.FileReader = function(){ this.readAsText = function(f){ this.result = f.text; this.onload(); }; };
function walk(n, f){ f(n); (n.children || []).forEach(function(c){ walk(c, f); }); }
function find(k1, v1, k2, v2){
  let hit = null;
  walk(els.items, function(n){ if (!hit && n.attrs && n.attrs[k1] === v1 && (!k2 || n.attrs[k2] === v2)) hit = n; });
  return hit;
}
function type(id, v){ els[id].value = v; els[id].listeners.input({target: els[id]}); }
function load(text){ els.file.files = [{text: text}]; els.file.listeners.change(); statuses.push(els.status.textContent); }
function pick(uid, v){ const r = find("data-unit", uid, "data-value", v); r.checked = true; r.listeners.change(); return r; }
"""

_FLOW_ROUND_TRIP = r"""
(async function(){
  const out = {};
  eval(SCRIPT);
  out.count0 = els.count.textContent;
  type("reviewer", PLAN.reviewer); type("date", PLAN.date);
  PLAN.picks.forEach(function(p){
    const r = find("data-unit", p[0], "data-value", p[1]); r.checked = true; r.listeners.change();
    const n = find("data-note", p[0]); n.value = p[2]; n.listeners.input();
  });
  out.count1 = els.count.textContent;
  els.next.listeners.click();
  els.save.listeners.click();
  out.saved = await blobs[blobs.length - 1].text();
  for (const k in store) delete store[k];
  eval(SCRIPT);
  out.count2 = els.count.textContent;
  load(out.saved);
  out.count3 = els.count.textContent;
  out.reviewer = els.reviewer.value;
  els.save.listeners.click();
  out.resaved = await blobs[blobs.length - 1].text();
  load(PLAN.foreign);
  out.count4 = els.count.textContent;
  find("data-clear", "u0003").listeners.click();
  out.count5 = els.count.textContent;
  out.jumps = jumps; out.statuses = statuses; out.downloads = downloads; out.confirms = confirms.length;
  console.log(JSON.stringify(out));
})();
"""


def loaded(n, a=0, c=0, x=0, m=0, t=0, k=0) -> str:
    return jq.UI_TEXT["loaded"].format(n=n, a=a, c=c, x=x, m=m, t=t, k=k)


def run_page(q, tmp_path, flow, plan) -> dict:
    """Drive the page script of queue q in node through flow; returns what flow logs."""
    page = (q.folder / jq.PAGE_FILE).read_text(encoding="utf-8")
    data_text = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1)
    script = re.search(r"<script>(.*?)</script>", page, re.S).group(1)
    harness = tmp_path / "harness.js"
    harness.write_text((_PRELUDE + flow).replace("__DATA__", json.dumps(data_text))
                       .replace("__SCRIPT__", json.dumps(script)).replace("__PLAN__", json.dumps(plan)),
                       encoding="utf-8")
    res = subprocess.run(["node", str(harness)], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def page_data_of(page: str) -> dict:
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1))


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_page_saves_the_exact_sheet_and_loads_it_back(q, tmp_path, capsys):
    picks = [["u0001", GC_, 'kept, with "quotes"'], ["u0004", CC_, ""]]
    expected_rows = fill_rows(jq.blank_rows(q.items), {p[0]: (p[1], p[2]) for p in picks})
    expected = jq.csv_bytes(expected_rows).decode("utf-8")
    foreign = fill_rows(jq.blank_rows(q.items), {"u0002": (GC_, ""), "u0003": (AMB_, "")})
    foreign.append(dict(foreign[0], unit_id="u0099"))
    plan = {"reviewer": REVIEWER, "date": TODAY, "picks": picks, "foreign": jq.csv_bytes(foreign).decode("utf-8")}
    got = run_page(q, tmp_path, _FLOW_ROUND_TRIP, plan)
    assert got["count0"] == "0 of 4 disposed" and got["count1"] == "2 of 4 disposed"
    assert got["jumps"] == ["u0002"]
    assert got["saved"] == expected
    assert got["count2"] == "0 of 4 disposed" and got["count3"] == "2 of 4 disposed"
    assert got["reviewer"] == REVIEWER and got["resaved"] == expected
    assert got["statuses"][0] == loaded(n=4, a=2)
    # the foreign sheet: grader-correct on u0002 is refused, u0099 skipped, u0001 and u0004 cleared, u0003 set;
    # clearing kept answers asks first (the harness answers yes), and so does Clear on u0003
    assert got["statuses"][1] == loaded(n=3, a=1, x=2, m=1, k=1)
    assert got["count4"] == "1 of 4 disposed" and got["count5"] == "0 of 4 disposed" and got["confirms"] == 2
    name = re.compile(r"queue-filled-mock-run-abababab-2of4-\d{8}-\d{6}\.csv")
    assert len(got["downloads"]) == 2 and all(name.fullmatch(n) for n in got["downloads"]), got["downloads"]
    saved = tmp_path / "saved.csv"
    saved.write_bytes(got["saved"].encode("utf-8"))
    r = validate(q, saved, capsys)
    assert r.code == jq.EXIT_OK and "resolution rate: 2 of 4 (0.5000)" in r.out


_FLOW_GUARDS = r"""
(async function(){
  const out = {};
  eval(SCRIPT);
  type("reviewer", PLAN.reviewer); type("date", PLAN.date);
  // a pick gives up focus, so an arrow key cannot change it; a changed value is reported
  out.blurred = !!pick("u0001", PLAN.v.gc).blurred;
  pick("u0001", PLAN.v.cc); out.changed = els.status.textContent;
  // a date box that is not a date up to today: new picks get today's date and the page says so
  type("date", PLAN.tomorrow); out.future = els.status.textContent;
  type("date", "2026-12-1"); out.badBox = els.status.textContent;
  pick("u0002", PLAN.v.gw); out.badDate = els.status.textContent;
  // a loaded row with a bad date takes the box date once the box holds a good one
  load(PLAN.badDated);
  type("date", PLAN.date); out.restamped = els.status.textContent;
  els.save.listeners.click(); out.saved = await blobs[blobs.length - 1].text();
  // a load that would clear kept answers asks first; declined, nothing changes
  CONFIRM = false; load(PLAN.blank); out.declined = els.status.textContent; out.countDeclined = els.count.textContent;
  CONFIRM = true;
  // rows of another queue are refused; another reviewer in the file is reported
  load(PLAN.otherQueue); out.otherQueue = els.status.textContent; out.countOther = els.count.textContent;
  load(PLAN.otherReviewer); out.otherReviewer = els.status.textContent;
  // Clear asks only when there is something to clear, and keeps the card in place
  const asked = confirms.length;
  find("data-clear", "u0004").listeners.click(); out.askedForNothing = confirms.length - asked;
  const card0 = els.items.children[0];
  find("data-clear", "u0001").listeners.click();
  out.sameCard = els.items.children[0] === card0;
  out.u0001Checked = PLAN.allowed.u0001.some(function(v){ return find("data-unit", "u0001", "data-value", v).checked; });
  out.countCleared = els.count.textContent;
  // storage that fails is reported
  STORE_FAIL = true; pick("u0004", PLAN.v.amb); out.storageOff = els.status.textContent;
  out.confirms = confirms;
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_page_guards_against_silent_changes(q, tmp_path):
    blank = jq.blank_rows(q.items)
    sheet = lambda rows: jq.csv_bytes(rows).decode("utf-8")  # noqa: E731
    kept = {"u0001": (CC_, ""), "u0002": (GW_, ""), "u0003": (GC_, "")}
    bad_dated = fill_rows(blank, kept)
    bad_dated[2]["disposed_on"] = "12/12/2026"
    other_queue = fill_rows(blank, {**kept, "u0004": (AMB_, "")})
    other_queue[3]["tags"] = "some_other_tag"
    plan = {"reviewer": REVIEWER, "date": TODAY, "tomorrow": TOMORROW,
            "v": {"gc": GC_, "cc": CC_, "gw": GW_, "amb": AMB_},
            "allowed": {i["unit_id"]: list(i["allowed_dispositions"]) for i in q.items},
            "badDated": sheet(bad_dated), "blank": sheet(blank), "otherQueue": sheet(other_queue),
            "otherReviewer": sheet(fill_rows(blank, kept, by="Reviewer B"))}
    got = run_page(q, tmp_path, _FLOW_GUARDS, plan)
    ui = jq.UI_TEXT
    assert got["blurred"] is True
    assert got["changed"] == ui["changed"].format(id="u0001", old=GC_, v=CC_)
    assert got["future"] == got["badBox"] == ui["bad_box"]
    assert got["badDate"] == ui["bad_date"].format(d=TODAY)
    assert got["restamped"] == ui["restamped"].format(n=1, d=TODAY)
    assert got["saved"] == sheet(fill_rows(blank, kept))
    assert got["declined"] == ui["load_cancelled"] and got["countDeclined"] == "3 of 4 disposed"
    assert got["confirms"][0] == ui["confirm_load"].format(c=0, x=3)
    assert got["otherQueue"] == loaded(n=3, t=1) and got["countOther"] == "3 of 4 disposed"
    assert got["otherReviewer"] == loaded(n=4) + " " + ui["other_reviewer"].format(n=1)
    assert got["askedForNothing"] == 0 and got["sameCard"] is True and got["u0001Checked"] is False
    assert got["countCleared"] == "2 of 4 disposed"
    assert got["confirms"][1:] == [ui["confirm_clear"].format(id="u0001")]
    assert got["storageOff"].startswith(ui["storage_off"])


_FLOW_TWO_VISITS = r"""
(async function(){
  const out = {};
  eval(SCRIPT);
  out.box1 = els.date.value;
  pick("u0004", PLAN.v.amb); out.untouched = document.getElementById("status").textContent;
  type("reviewer", PLAN.reviewer); type("date", PLAN.typed);
  pick("u0001", PLAN.v.cc); pick("u0002", PLAN.v.gw);
  // the page is opened again: what the browser keeps stays, and an older page may have kept a date there
  if (PLAN.olderPage) for (const k in store) store[k] = JSON.stringify({...JSON.parse(store[k]), date: PLAN.typed});
  els.status.textContent = "";
  eval(SCRIPT);
  out.box2 = els.date.value;
  pick("u0003", PLAN.v.gc); out.second = els.status.textContent;
  els.save.listeners.click(); out.saved = await blobs[blobs.length - 1].text();
  out.kept = Object.values(store).join("");
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("older_page", [False, True])
def test_a_typed_date_holds_for_the_visit_and_not_for_the_next_one(q, tmp_path, older_page):
    plan = {"reviewer": REVIEWER, "typed": YESTERDAY, "olderPage": older_page, "v": {"gc": GC_, "cc": CC_, "gw": GW_, "amb": AMB_}}
    got = run_page(q, tmp_path, _FLOW_TWO_VISITS, plan)
    rows, gaps = jq.parse_sheet(got["saved"].encode("utf-8"), "saved")
    assert gaps == []
    assert {r["unit_id"]: r["disposed_on"] for r in rows} == {"u0001": YESTERDAY, "u0002": YESTERDAY, "u0003": TODAY,
                                                              "u0004": TODAY}
    assert got["box1"] == got["box2"] == TODAY and '"date"' not in got["kept"]
    assert got["untouched"] == got["second"] == ""          # a box nobody touched holds a good date


def test_cli_refuses_an_unknown_command_and_missing_arguments(capsys):
    assert jq.main(["frobnicate"]) == jq.EXIT_REFUSED
    assert "REFUSED: give one command" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        jq.main(["validate", "--queue-dir", "x"])
    assert e.value.code == jq.EXIT_REFUSED


def test_the_meta_file_is_written_last(tmp_path, monkeypatch):
    """A build that is killed half way holds no meta file, so it cannot look finished."""
    seen = []
    monkeypatch.setattr(jq, "write_all_new", lambda files: seen.extend(p.name for p, _ in files))
    make_queue(tmp_path / "queue", synthetic_items())
    assert seen[-1] == jq.META_FILE and len(seen) == 3
