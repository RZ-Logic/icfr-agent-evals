"""scripts/unseal_report.py: the unseal-and-report step of decision D-R23 (unseal step).

The review records come from tests/test_run_report.py: two mock worker logs on a claimed
evaluation split, a first record frozen and a second look scored in a scratch repository,
every verdict synthetic. The sealed folder is synthetic too: a small hand-built plan, its
replies, and result files written by the committed grading job code. No evaluation case is
built, read or scored, no API key is read, no model is called, and this repository's own
sealed folder, ledger and logs are never touched.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import gradingfactory as gf
import pytest
from test_run_report import (  # noqa: F401 - fixtures used by name
    LATER, RUN_ID, _package_checks_pass, _small_eval_logs_allowed, base_log, commit_second, git, init_repo, rf,
    small, small_items, small_logs, small_scored)

from icfr_agent_evals import trials

ur = gf.load_script("unseal_report")
gc, gs, gj = ur.gc, ur.gs, ur.gj
P, F = gf.parsed, gf.failed
RESAMPLES = 50
BOOT_SEED, DRAW_SEED = 11, 7
EVIDENCE_REL = f"docs/evidence/grading/{gc.EVIDENCE_FILE}"
JUDGE_ITEMS = ("judge-gate results per sub-dimension", "disagreement rate and resolution rate")


def _plan(models: dict[str, str]):
    """Two worker models, six cases, four epochs: units, generations, drawn rows and replies."""
    units, gens, rows, grader, calibrator = {}, [], [], {}, {}
    n = 0
    for mi, model in enumerate(sorted(models)):
        for si in range(6):
            kind = ("standard", "edge", "adversarial")[si % 3]
            for e in range(1, 5):
                n += 1
                uid = f"u{n:04d}"
                sid = f"s{si}"
                units[uid] = {"uid": uid, "model": model, "sample_id": sid, "epoch": e, "case_kind": kind,
                              "defect_epoch": False, "messages_sha256": "0" * 64}
                gens.append({"model": model, "sample_id": sid, "epoch": e, "case_kind": kind, "status": "gradeable",
                             "defect_epoch": False, "uid": uid})
                grader[uid] = F() if (mi, si, e) == (1, 2, 3) else P((si + e) % 4, (si * 2 + e) % 4,
                                                                      low_g=(si, e) == (3, 1))
                if e == 1 + si % 4:
                    rows.append({"uid": uid, "model": model, "sample_id": sid, "epoch": e, "position": len(rows) + 1})
                    calibrator[uid] = P((si + e + (si == 4) * 2) % 4, (si * 2 + e) % 4)
    return {"units": units, "generations": gens, "draw": {"rows": rows}}, {"grader": grader, "calibrator": calibrator}


def write_sealed(env, small_logs, folder: Path) -> dict:
    """A sealed folder for the small run and the evidence body that records it."""
    runs = rf.load_frozen_record(str(env.packet)).runs
    logs = []
    for label in ("alpha", "beta"):
        info = next(i for i in runs.values() if i.get("label") == label)
        logs.append({"model": f"mockllm/{label}", "file": info["file_name"], "sha256": info["sha256"],
                     "eval_id": info["eval_id"]})
    plan, replies = _plan({w["model"]: w["sha256"] for w in logs})
    folder.mkdir(parents=True)
    bodies = {
        gc.SEALED_UNIT_MAP: {"run": gc.RUN_LABEL, "worker_logs": logs, "generations": plan["generations"],
                             "units": plan["units"]},
        gc.SEALED_DRAW_POOL: {"run": gc.RUN_LABEL, "rule": "test", "seed": DRAW_SEED, "seed_material_shas": {},
                              "pool": []},
        gc.SEALED_DRAWN: {"run": gc.RUN_LABEL, "case_order": [], "rows": plan["draw"]["rows"], "lost": [],
                          "calibrator_order": []},
        **gj.result_bodies(plan, replies, {}, bootstrap_seed=BOOT_SEED, resamples=RESAMPLES),
    }
    files = {name: gc.write_sealed(folder, name, body) for name, body in bodies.items()}
    return {"evidence": "full-run grading", "run": gc.RUN_LABEL, "worker_run_commit": "a783322",
            "worker_logs": [{k: w[k] for k in ("file", "sha256", "eval_id")} for w in logs],
            "seeds": {"bootstrap": BOOT_SEED, "calibrator_draw": DRAW_SEED},
            "sealed": {"folder": gc.SEALED_FOLDER_NAME, "files": files}}


def look_body(step: int, model: str, overall: str) -> dict:
    """A made-up acceptance look: one kind of number per field, so a mix-up shows."""
    def dims(make):
        return {d: make(i) for i, d in enumerate(ur.gp.DIMENSIONS)}
    return {
        "grader_step": step, "grader_model": model, "grader_prompt_sha256": "a" * 64, "anchors_sha256": "b" * 64, "records": 8,
        "gates": {
            "validity": {"subdimensions": list(ur.gp.DIMENSIONS), "threshold": 0.6, "per_subdimension": dims(lambda i: {
                "icc_a1": {"estimate": 0.71 + i / 10, "ci_lower": 0.51, "ci_upper": 0.91},
                "mean_difference": {"mean": -0.25, "ci_lower": -0.5, "ci_upper": 0.0},
                "distribution": {"grader": {"0": 1, "1": 2, "2": 2, "3": 3}, "human": {"0": 2, "1": 2, "2": 2, "3": 2}}})},
            "test_retest": {"alpha": {"threshold": 0.8, "per_subdimension": dims(lambda i: {
                "alpha": 0.83, "bootstrap": {"ci_lower": 0.73, "ci_upper": 0.93}})}},
            "bias_audit": {"per_subdimension": dims(lambda i: {"failed": i == 1})}},
        "verdict": {"validity": overall, "test_retest": "PASS", "bias_audit": "PASS", "overall": overall, "next": "n/a"},
        "rows": look_rows()}


def look_rows() -> list[dict]:
    """Eight outputs, three unaltered. First sub-dimension, grader against author: 1, 2, 3 against 2, 2,
    2 on the unaltered ones, equal on the altered ones. Second sub-dimension: equal on all."""
    first, second = ur.gp.DIMENSIONS
    scores = [("natural", 1, 2), ("natural", 2, 2), ("natural", 3, 2), ("seeded_addition", 0, 0), ("seeded_addition", 1, 1),
              ("seeded_omission", 3, 3), ("seeded_omission", 3, 3), ("seeded_omission", 2, 2)]
    return [{"source": s, "author": {first: a, second: i % 4}, "grader": {"pass_1": {first: g, second: i % 4}}}
            for i, (s, g, a) in enumerate(scores)]


def intra_body() -> dict:
    return {"agreement": "intra-rater (test-retest) agreement", "threshold": 0.6, "records": 8, "per_subdimension": {
        d: {"icc_a1": {"estimate": 0.77, "ci_lower": 0.67, "ci_upper": 0.87}, "exact_agreement": 7, "n": 8,
            "mean_difference_regrade_minus_first": {"mean": 0.125, "ci_lower": -0.125, "ci_upper": 0.375}}
        for d in ur.gp.DIMENSIONS}}


LOOKS = {"acceptance-look-step-1.json": look_body(1, "mock/first", "FAIL"),
         "acceptance-look-step-2.json": look_body(2, "mock/second", "PASS"), "intra-rater-step-1.json": intra_body()}


def commit_looks(env, bodies=None, message="Calibration evidence") -> dict:
    """Commit the look files and return the grader entry the grading evidence holds."""
    bodies = LOOKS if bodies is None else bodies
    folder = env.repo / "docs/evidence/calibration"
    folder.mkdir(parents=True, exist_ok=True)
    for name, body in bodies.items():
        (folder / name).write_bytes(gc.canonical_bytes(body))
    git(env.repo, "add", "docs/evidence/calibration")
    git(env.repo, "commit", "-q", "-m", message, when=LATER)
    name = "acceptance-look-step-2.json"
    return {"step": 2, "model": "mock/second", "prompt_sha256": "a" * 64, "anchors_sha256": "b" * 64,
            "look": {"file": f"docs/evidence/calibration/{name}", "sha256": gc.sha256_file(folder / name), "verdict": "PASS"}}


def commit_evidence(env, body: dict) -> None:
    path = env.repo / EVIDENCE_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gc.canonical_bytes(body))
    git(env.repo, "add", EVIDENCE_REL)
    git(env.repo, "commit", "-q", "-m", "Grading evidence", when=LATER)


@pytest.fixture
def unsealed(small, small_logs):
    commit_second(small)
    sealed = small.root / "grading" / gc.SEALED_FOLDER_NAME
    evidence = write_sealed(small, small_logs, sealed)
    evidence["grader"], evidence["worker_header_grader_step"] = commit_looks(small), 1
    commit_evidence(small, evidence)
    return SimpleNamespace(env=small, sealed=sealed, evidence=evidence, logs=small_logs)


def argv(u, *extra) -> list[str]:
    env = u.env if hasattr(u, "env") else u
    logs = u.logs
    out = ["--sealed-dir", str(u.sealed), "--worker", f"alpha={logs['alpha']}", "--worker", f"beta={logs['beta']}",
           "--template", str(logs["template"]), "--packet-dir", str(env.packet), "--second-look-dir", str(env.d2),
           "--repo", str(env.repo)]
    if env.d3.exists():
        out += ["--blind-check-dir", str(env.d3)]
    return out + list(extra)


def run(u, capsys, *extra, queue=True):
    """The step on the made-up run. The evaluation split needs a queue record: unless the test brings
    its own folder or says queue=False, one with every other item ruled is written and committed."""
    if queue and "--judge-queue-dir" not in extra:
        if not (u.env.repo / ur.JUDGE_QUEUE_EVIDENCE_DEFAULT).exists():
            write_record(u, _disposition_rows(_sealed_queue(u), _first_allowed_on_even))
        extra = ("--judge-queue-dir", str(queue_folder(u)), *extra)
    code = ur.main(argv(u, *extra), resamples=RESAMPLES)
    out = capsys.readouterr()
    return SimpleNamespace(code=code, out=out.out, err=out.err)


def test_both_freezes_checked_then_the_judge_block_replaces_the_not_available_entries(unsealed, capsys, tmp_path):
    js = tmp_path / "report.json"
    r = run(unsealed, capsys, "--json", str(js))
    assert r.code == ur.EXIT_OK, r.err
    assert "== Judge results (unsealed" in r.out and "recomputed results equal the sealed ones" in r.out
    assert "reliability gate (ICC(A,1) lower limit on complete pairs" in r.out
    assert "grader minus calibrator " in r.out and "grader minus calibrator n/a" not in r.out
    assert "circuit breaker (full run, limit 1/4)" in r.out and "disagreement queue:" in r.out
    assert "alpha (mockllm/alpha)" in r.out and "beta (mockllm/beta)" in r.out
    na = r.out.split("== Not available", 1)[1]
    for item in JUDGE_ITEMS:
        assert f"  {item}: not available" not in na
    assert "resolution rate: not available" not in na and "  resolution rate: " in r.out
    payload = json.loads(js.read_text(encoding="utf-8"))
    assert r.out.splitlines()[-1] == f"report JSON sha256 {gc.sha256_file(js)}"
    sealed_agg = json.loads((unsealed.sealed / gc.SEALED_AGGREGATES).read_text(encoding="utf-8"))
    assert payload["judge"]["aggregates"] == sealed_agg
    assert payload["judge"]["queue_volume"] == sealed_agg["queue_counts"]["items"] > 0
    assert payload["judge"]["units"] == 48
    assert set(payload["not_available"]) & set(JUDGE_ITEMS) == set()


def test_refused_and_the_sealed_folder_untouched_before_the_second_freeze(small, small_logs, capsys, monkeypatch):
    sealed = small.root / "grading" / gc.SEALED_FOLDER_NAME
    commit_evidence(small, write_sealed(small, small_logs, sealed))   # the second look is scored, not committed

    def boom(*a, **k):
        raise AssertionError("the sealed folder was opened before both freezes checked")

    for name in ("check_sealed_files", "recompute", "committed_evidence"):
        monkeypatch.setattr(ur, name, boom)
    r = run(SimpleNamespace(env=small, sealed=sealed, logs=small_logs), capsys, queue=False)
    assert r.code == ur.EXIT_REFUSED and r.out == ""
    assert "both run-report freeze checks must pass" in r.err and "second look" in r.err


def _resign(u, name: str, body: dict) -> None:
    """Rewrite a sealed file and record its new hash in a newly committed evidence file."""
    path = u.sealed / name
    path.chmod(0o644)
    path.write_bytes(gc.canonical_bytes(body))
    u.evidence["sealed"]["files"][name] = gc.sha256_bytes(gc.canonical_bytes(body))
    commit_evidence(u.env, u.evidence)


def test_a_sealed_result_that_the_code_does_not_recompute_is_refused(unsealed, capsys):
    agg = json.loads((unsealed.sealed / gc.SEALED_AGGREGATES).read_text(encoding="utf-8"))
    agg["breaker"]["trip"] = not agg["breaker"]["trip"]
    _resign(unsealed, gc.SEALED_AGGREGATES, agg)
    r = run(unsealed, capsys)
    assert r.code == ur.EXIT_REFUSED and r.out == ""
    assert f"the recomputed {gc.SEALED_AGGREGATES} differs from the sealed one" in r.err


def test_a_queue_that_the_code_does_not_recompute_is_refused(unsealed, capsys):
    q = json.loads((unsealed.sealed / gc.SEALED_QUEUE).read_text(encoding="utf-8"))
    q["items"] = q["items"][1:]
    _resign(unsealed, gc.SEALED_QUEUE, q)
    r = run(unsealed, capsys)
    assert r.code == ur.EXIT_REFUSED and f"the recomputed {gc.SEALED_QUEUE} differs" in r.err


def test_a_sealed_file_that_does_not_match_its_recorded_hash_is_refused(unsealed, capsys):
    path = unsealed.sealed / gc.SEALED_GRADER_REPLIES
    path.chmod(0o644)
    path.write_bytes(path.read_bytes() + b" ")
    r = run(unsealed, capsys)
    assert r.code == ur.EXIT_REFUSED
    assert f"the sealed file {gc.SEALED_GRADER_REPLIES} does not match the SHA-256" in r.err


def test_a_missing_sealed_file_is_refused(unsealed, capsys):
    (unsealed.sealed / gc.SEALED_DRAWN).unlink()
    r = run(unsealed, capsys)
    assert r.code == ur.EXIT_REFUSED and f"the sealed file {gc.SEALED_DRAWN} is missing" in r.err


def test_an_uncommitted_change_to_the_evidence_is_refused(unsealed, capsys):
    path = unsealed.env.repo / EVIDENCE_REL
    path.write_bytes(path.read_bytes() + b"\n")
    r = run(unsealed, capsys)
    assert r.code == ur.EXIT_REFUSED and "differs from the HEAD commit" in r.err


def test_evidence_that_names_another_worker_log_is_refused(unsealed, capsys):
    unsealed.evidence["worker_logs"][0]["sha256"] = "0" * 64
    commit_evidence(unsealed.env, unsealed.evidence)
    r = run(unsealed, capsys)
    assert r.code == ur.EXIT_REFUSED
    assert "names 1 worker log(s) the frozen manifest does not and leaves out 1" in r.err


def test_evidence_of_another_run_commit_is_refused(unsealed, capsys):
    unsealed.evidence["worker_run_commit"] = "ffffff0"
    commit_evidence(unsealed.env, unsealed.evidence)
    r = run(unsealed, capsys)
    assert r.code == ur.EXIT_REFUSED and "worker run commit is not the frozen manifest's run commit" in r.err


def test_a_unit_without_a_grader_reply_of_record_is_refused(unsealed, capsys):
    body = json.loads((unsealed.sealed / gc.SEALED_GRADER_REPLIES).read_text(encoding="utf-8"))
    body["replies"].pop(sorted(body["replies"])[0])
    _resign(unsealed, gc.SEALED_GRADER_REPLIES, body)
    r = run(unsealed, capsys)
    assert r.code == ur.EXIT_REFUSED and "1 unit(s) have no grader reply of record" in r.err


def test_a_sealed_folder_with_another_name_is_refused(unsealed, capsys):
    other = unsealed.sealed.with_name("sealed")
    unsealed.sealed.rename(other)
    unsealed.sealed = other
    r = run(unsealed, capsys)
    assert r.code == ur.EXIT_REFUSED and "must be named _sealed" in r.err


def test_run_report_without_the_unseal_step_still_lists_the_judge_items(small, small_logs):
    commit_second(small)
    workers, template = small_items(small_logs)
    from test_run_report import report
    _, payload = report(small, workers, template)
    assert payload["withheld"] is False and "judge" not in payload
    assert set(JUDGE_ITEMS) <= set(payload["not_available"])


# --- The recorded judge queue (--judge-queue-dir) -----------------------------------------------

jq = gf.load_script("judge_queue")
REVIEWER, DISPOSED_ON = "Test Reviewer", "2026-12-01"


def _sealed_queue(u) -> list[dict]:
    return json.loads((u.sealed / gc.SEALED_QUEUE).read_text(encoding="utf-8"))["items"]


def _disposition_rows(items, choose) -> list[dict[str, str]]:
    """Rows of a dispositions sheet: choose(index, item) gives a value or ''."""
    rows = []
    for i, item in enumerate(items):
        d = choose(i, item)
        rows.append({"unit_id": item["unit_id"], "tags": jq.LIST_SEP.join(item["tags"]),
                     "allowed_dispositions": jq.LIST_SEP.join(item["allowed_dispositions"]), "disposition": d,
                     "disposition_note": "note, with a comma" if d else "", "disposed_by": REVIEWER if d else "",
                     "disposed_on": DISPOSED_ON if d else ""})
    return rows


def queue_folder(u) -> Path:
    return u.env.packet.parent / f"{gc.RUN_LABEL}{jq.QUEUE_DIR_SUFFIX}"


def _first_allowed_on_even(i, item) -> str:
    return item["allowed_dispositions"][0] if i % 2 == 0 else ""


def write_record(u, rows, *, evidence_rows=None, commit=True, **fields) -> SimpleNamespace:
    """dispositions.csv in a queue folder beside the packet, and its evidence in the repo
    (committed unless commit is False). evidence_rows gives the evidence's counts from other
    rows than the ones written, for a mismatch; fields override evidence fields. The run is
    the frozen record's run id, as judge_queue.py record writes it."""
    folder = queue_folder(u)
    folder.mkdir(exist_ok=True)
    data = jq.csv_bytes(rows)
    (folder / jq.RECORD_FILE).write_bytes(data)
    t = jq.tally([r["disposition"] for r in (rows if evidence_rows is None else evidence_rows)])
    assert rf.load_frozen_record(str(u.env.packet)).meta["run_id"] == RUN_ID
    body = {"evidence": jq.EVIDENCE_KIND, "run": RUN_ID, "queue_items": t["resolution"]["queue_items"],
            "queue_json_sha256": u.evidence["sealed"]["files"][gc.SEALED_QUEUE], "queue_meta_sha256": "0" * 64,
            "dispositions_csv_sha256": gc.sha256_bytes(data), "counts": t["counts"], "undisposed": t["undisposed"],
            "resolution": t["resolution"], "reviewer": REVIEWER, "first_disposed_on": DISPOSED_ON,
            "last_disposed_on": DISPOSED_ON, "recorded_on": DISPOSED_ON, "statement": jq.STATEMENT, **fields}
    path = u.env.repo / ur.JUDGE_QUEUE_EVIDENCE_DEFAULT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gc.canonical_bytes(body))
    if commit:
        git(u.env.repo, "add", ur.JUDGE_QUEUE_EVIDENCE_DEFAULT.as_posix())
        git(u.env.repo, "commit", "-q", "-m", "Judge queue dispositions", when=LATER)
    return SimpleNamespace(folder=folder, path=path, body=body, rows=rows, tally=t)


def test_the_default_evidence_path_is_the_judge_queue_default():
    assert ur.JUDGE_QUEUE_EVIDENCE_DEFAULT == jq.EVIDENCE_DEFAULT


def _never_opened(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the sealed folder was opened, or a figure was computed")

    for name in ("check_sealed_files", "recompute", "committed_evidence"):
        monkeypatch.setattr(ur, name, boom)
    for name in ("log_only_block", "record_block"):
        monkeypatch.setattr(ur.rr, name, boom)


def test_nothing_is_opened_before_the_queue_is_recorded(unsealed, capsys, monkeypatch):
    _never_opened(monkeypatch)
    r = run(unsealed, capsys, queue=False)
    assert r.code == ur.EXIT_REFUSED and r.out == "" and "the judge queue is not recorded yet" in r.err


def test_nothing_is_opened_while_the_code_is_not_committed(unsealed, capsys, monkeypatch):
    _never_opened(monkeypatch)
    monkeypatch.setattr(ur._load("clean_code"), "gap", lambda: "the code is not that of the last commit: scripts/x.py")
    r = run(unsealed, capsys)
    assert r.code == ur.EXIT_REFUSED and r.out == "" and "not that of the last commit: scripts/x.py" in r.err


def test_a_json_file_that_is_there_is_never_overwritten(unsealed, capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(ur.rr, "read_log", lambda *a: pytest.fail("a log was read"))
    js = tmp_path / "report.json"
    js.write_text("the first report", encoding="utf-8")
    r = run(unsealed, capsys, "--json", str(js))
    assert r.code == ur.EXIT_REFUSED and r.out == "" and "is already there and is never overwritten" in r.err
    assert js.read_text(encoding="utf-8") == "the first report"


def test_a_queue_record_committed_twice_is_said_and_not_refused(unsealed, capsys, tmp_path):
    items, js = _sealed_queue(unsealed), tmp_path / "r.json"
    write_record(unsealed, _disposition_rows(items, _first_allowed_on_even))
    once = run(unsealed, capsys)
    assert once.code == ur.EXIT_OK and "committed more than once" not in once.out
    write_record(unsealed, _disposition_rows(items, lambda i, item: item["allowed_dispositions"][0]))
    twice = run(unsealed, capsys, "--json", str(js))
    assert twice.code == ur.EXIT_OK, twice.err
    lines = twice.out.splitlines()
    at = next(i for i, x in enumerate(lines) if x.startswith("  resolution rate: "))
    assert lines[at + 1].startswith("  the dispositions evidence was committed more than once: 2 commits in HEAD's history")
    assert json.loads(js.read_text(encoding="utf-8"))["judge"]["resolution_commits"] == 2


def test_the_recorded_queue_needs_its_folder_and_prints_one_line_after_the_queue(unsealed, capsys, tmp_path):
    items = _sealed_queue(unsealed)
    rec = write_record(unsealed, _disposition_rows(items, _first_allowed_on_even))
    flag_json = tmp_path / "flag.json"
    plain = run(unsealed, capsys, "--json", str(tmp_path / "plain.json"), queue=False)
    flagged = run(unsealed, capsys, "--judge-queue-dir", str(rec.folder), "--json", str(flag_json))
    assert flagged.code == ur.EXIT_OK, flagged.err

    # Without the option the report would say that no ruling is recorded, so the step refuses.
    assert plain.code == ur.EXIT_REFUSED and plain.out == "" and not (tmp_path / "plain.json").exists()
    assert "the judge queue is recorded" in plain.err and "add --judge-queue-dir" in plain.err

    # With it one line stands after the queue line and there is no not-available entry.
    want = jq.resolution_block(items, rec.folder, rec.path, unsealed.env.repo)
    disposed, n = rec.tally["resolution"]["disposed"], len(items)
    low, high = trials.clopper_pearson(disposed, n)
    line = ur.resolution_line({**want, "resolution": {**want["resolution"], "ci95": [low, high]}})
    assert line.startswith(f"  resolution rate: {disposed} of {n} ({disposed / n:.4f}), 95% [{low:.4f}, {high:.4f}] "
                           "(Clopper-Pearson over outputs: it treats outputs as independent, and tries of one case are not, so "
                           "the interval is a little too narrow); counts per value: ")
    assert jq.rate_text(want["resolution"]) in line
    assert f"undisposed {n - disposed} (dispositions evidence {rec.path.name} sha256 {gc.sha256_file(rec.path)}" in line
    for v in jq.ALL_DISPOSITIONS:
        assert f"{v} {rec.tally['counts'][v]}" in line
    flag_lines = flagged.out.splitlines()
    at = next(i for i, x in enumerate(flag_lines) if x.startswith("  disagreement queue: "))
    assert flag_lines[at + 1] == line and flag_lines.count(line) == 1
    assert "resolution rate: not available" not in flagged.out
    assert REVIEWER not in flagged.out and "note, with a comma" not in flagged.out
    for item in items:
        assert item["unit_id"] not in line

    fp = json.loads(flag_json.read_text(encoding="utf-8"))
    assert fp["judge"]["resolution"]["resolution"].pop("ci95") == pytest.approx([low, high], abs=1e-9)
    assert fp["judge"]["resolution"] == want and fp["judge"]["resolution_commits"] == 1
    assert ur.RESOLUTION_KEY not in fp["not_available"]
    sealed_agg = json.loads((unsealed.sealed / gc.SEALED_AGGREGATES).read_text(encoding="utf-8"))
    assert fp["judge"]["aggregates"] == sealed_agg  # no disposition changes a figure


def test_an_empty_queue_has_no_rate_and_no_interval():
    res = {"resolution": ur._with_interval({"disposed": 0, "queue_items": 0, "rate": None}, "disposed", "queue_items"),
           "counts": {}, "undisposed": 0, "evidence_file": "x.json", "evidence_sha256": "0"}
    assert res["resolution"]["ci95"] is None
    assert ur.resolution_line(res).startswith("  resolution rate: 0 of 0 (undefined), 95% undefined (")


def test_another_evidence_path_is_refused_on_the_evaluation_split_before_the_sealed_folder_is_opened(
        unsealed, capsys, monkeypatch):
    items = _sealed_queue(unsealed)
    rec = write_record(unsealed, _disposition_rows(items, lambda i, item: item["allowed_dispositions"][-1]))
    other = unsealed.env.repo / "docs" / "evidence" / "grading" / "judge-queue-other.json"
    other.write_bytes(rec.path.read_bytes())
    git(unsealed.env.repo, "add", "docs/evidence/grading/judge-queue-other.json")
    git(unsealed.env.repo, "commit", "-q", "-m", "Other evidence", when=LATER)
    with monkeypatch.context() as mp:
        _never_opened(mp)
        r = run(unsealed, capsys, "--judge-queue-dir", str(rec.folder), "--judge-queue-evidence", str(other))
    assert r.code == ur.EXIT_REFUSED and r.out == ""
    assert ("on the evaluation split --judge-queue-evidence may only name docs/evidence/grading/judge-queue-2026-11-21.json, "
            "the registered file") in r.err
    # the registered path itself may be given, in any spelling
    spelled = rec.path.parent / ".." / "grading" / rec.path.name
    r = run(unsealed, capsys, "--judge-queue-dir", str(rec.folder), "--judge-queue-evidence", str(spelled))
    assert r.code == ur.EXIT_OK, r.err
    assert f"  resolution rate: {len(items)} of {len(items)} (1.0000), 95% [" in r.out


def test_another_split_takes_any_evidence_path(unsealed, capsys, tmp_path, monkeypatch):
    calls = []

    def build_report(workers, template, *, judge, **kw):  # as on another split, before_figures is not called
        judge(None, workers)
        return "text", {"withheld": False}
    monkeypatch.setattr(ur.rr, "build_report", build_report)
    monkeypatch.setattr(ur, "judge_block", lambda *a, **kw: calls.append(kw["judge_queue_evidence"]))
    other = str(tmp_path / "other.json")
    r = run(unsealed, capsys, "--judge-queue-dir", str(tmp_path), "--judge-queue-evidence", other)
    assert r.code == ur.EXIT_OK and calls == [other]


def test_an_evidence_path_without_a_queue_folder_is_refused(unsealed, capsys, tmp_path):
    r = run(unsealed, capsys, "--judge-queue-evidence", str(tmp_path / "judge-queue.json"), queue=False)
    assert r.code == ur.EXIT_REFUSED and r.out == ""
    assert "--judge-queue-evidence needs --judge-queue-dir" in r.err


def _uncommitted(u, items):
    write_record(u, _disposition_rows(items, _first_allowed_on_even), commit=False)
    return "is not committed"


def _changed_after_commit(u, items):
    rec = write_record(u, _disposition_rows(items, _first_allowed_on_even))
    rec.path.write_bytes(rec.path.read_bytes() + b"\n")
    return "differs from the HEAD commit"


def _csv_changed(u, items):
    rec = write_record(u, _disposition_rows(items, _first_allowed_on_even))
    rows = _disposition_rows(items, lambda i, item: item["allowed_dispositions"][0])
    (rec.folder / jq.RECORD_FILE).write_bytes(jq.csv_bytes(rows))
    return f"{jq.RECORD_FILE} does not match the SHA-256"


def _csv_missing(u, items):
    rec = write_record(u, _disposition_rows(items, _first_allowed_on_even))
    (rec.folder / jq.RECORD_FILE).unlink()
    return f"{jq.RECORD_FILE} is missing"


def _ids_differ(u, items):
    write_record(u, _disposition_rows(items, _first_allowed_on_even)[1:])
    return "are not the recomputed queue's, in order"


def _value_not_allowed(u, items):
    bad = next(i for i, item in enumerate(items) if gs.DISPOSITIONS_WITH_CALIBRATOR[0]
               not in item["allowed_dispositions"])
    write_record(u, _disposition_rows(items, lambda i, item: gs.DISPOSITIONS_WITH_CALIBRATOR[0] if i == bad else ""))
    return "not allowed for their recomputed queue item"


def _counts_differ(u, items):
    rows = _disposition_rows(items, _first_allowed_on_even)
    write_record(u, rows, evidence_rows=_disposition_rows(items, lambda i, item: ""))
    return "differ from what dispositions.csv gives"


def _another_queue_build(u, items):
    write_record(u, _disposition_rows(items, _first_allowed_on_even), queue_json_sha256="0" * 64)
    return "it was made from another queue"


def _another_run(u, items):
    write_record(u, _disposition_rows(items, _first_allowed_on_even), run="OTHER-RUN")
    return "it names another run than the frozen record"


def _another_kind(u, items):
    rec = write_record(u, _disposition_rows(items, _first_allowed_on_even), commit=False)
    body = dict(rec.body, evidence="full-run grading")
    rec.path.write_bytes(gc.canonical_bytes(body))
    git(u.env.repo, "add", ur.JUDGE_QUEUE_EVIDENCE_DEFAULT.as_posix())
    git(u.env.repo, "commit", "-q", "-m", "Wrong evidence", when=LATER)
    return f"is not a {jq.EVIDENCE_KIND} evidence file"


@pytest.mark.parametrize("breaks", [_uncommitted, _changed_after_commit, _csv_changed, _csv_missing, _ids_differ,
                                    _value_not_allowed, _counts_differ, _another_queue_build, _another_run,
                                    _another_kind])
def test_a_bad_dispositions_record_refuses_the_whole_step(unsealed, capsys, breaks):
    items = _sealed_queue(unsealed)
    assert items, "the synthetic run must queue items"
    message = breaks(unsealed, items)
    r = run(unsealed, capsys, "--judge-queue-dir", str(queue_folder(unsealed)))
    assert r.code == ur.EXIT_REFUSED and r.out == ""
    assert r.err.startswith("REFUSED: ") and message in r.err
    for item in items:
        assert item["unit_id"] not in r.err
    assert "Judge results" not in r.err and "mockllm/" not in r.err


def test_a_missing_dispositions_evidence_is_refused(unsealed, capsys, tmp_path):
    r = run(unsealed, capsys, "--judge-queue-dir", str(tmp_path / "no-queue"))
    assert r.code == ur.EXIT_REFUSED and r.out == ""
    assert "the dispositions evidence file" in r.err and "is missing" in r.err


def test_a_commit_on_another_branch_is_no_second_record(tmp_path):
    repo = tmp_path / "repo"
    init_repo(repo)
    evidence = repo / "e.json"
    for content, branch in ((b"1", None), (b"2", "side")):
        if branch:
            git(repo, "checkout", "-q", "-b", branch)
        evidence.write_bytes(content)
        git(repo, "add", "e.json")
        git(repo, "commit", "-q", "-m", "evidence")
    git(repo, "checkout", "-q", "-")
    assert ur.evidence_commits(repo, evidence) == 1
