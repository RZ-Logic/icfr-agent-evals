"""scripts/cpa_compare.py and the --cpa-dir option of scripts/unseal_report.py (decision D-R27).

Grades, outputs, replies and the 15 cases are made up. No sealed file, evaluation log or
accountant folder of this project is read.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_unseal_report as tu
from test_run_report import (  # noqa: F401 - fixtures used by name
    BANNED, DASHES, LATER, _package_checks_pass, _small_eval_logs_allowed, base_log, git, init_repo, small, small_logs,
    small_scored)
from test_unseal_report import unsealed  # noqa: F401

ur = tu.ur
cc, ci = ur._load("cpa_compare"), ur._load("calibration_import")
gap = ur.rr.load_report_figures().committed_gap
G, V = ur.gp.DIMENSIONS
KINDS = ("standard", "edge", "adversarial")
CASES = {k: {"selected": [f"{k}-{i}" for i in range(5)], "reserves": [f"{k}-r{i}" for i in range(5)]} for k in KINDS}
SLOTS = [c for k in KINDS for c in CASES[k]["selected"]]
MODELS = ("m/one", "m/two", "m/three", "m/four")


def text_of(case):
    return f"output of {case}"


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


@pytest.fixture
def env(tmp_path):
    repo, folder = tmp_path / "repo", tmp_path / "cpa"
    init_repo(repo)
    folder.mkdir()
    sel = repo / cc.SELECTION
    sel.parent.mkdir(parents=True)
    sel.write_text(json.dumps({"strata": {k: 5 for k in KINDS}, "cases": CASES}), encoding="utf-8")
    git(repo, "add", "docs")
    git(repo, "commit", "-q", "-m", "selection")
    e = SimpleNamespace(repo=repo, folder=folder, selection_sha=sha(sel.read_bytes()), units={}, grader={}, calibrator={})
    for i, case in enumerate(SLOTS):
        uid = f"u{i:02d}"
        e.units[uid] = {"model": MODELS[i % 4], "sample_id": case, "epoch": 1 + i % 4}
        e.grader[uid] = {"status": "parsed", "scores": {G: i % 4, V: 3}}
        if i < 4:
            e.calibrator[uid] = {"status": "parsed", "scores": {G: 3 - i % 4, V: 2}}
    for x in "AB":
        write_accountant(e, x)
    return e


def drawn(x, cases=SLOTS):
    """What the made-up draw gives accountant x, in slot order."""
    return [{"code": f"{x}{i:02d}", "slot": i + 1, "sample_id": case, "worker_model": MODELS[i % 4],
             "epoch": 1 + i % 4, "output_sha256": sha(text_of(case))} for i, case in enumerate(cases)]


def write_accountant(e, x, grade=lambda i: (i % 4, 3), **plan_change):
    records = [{**r, "position": i + 1} for i, r in enumerate(drawn(x))]
    plan = {"grader": x, "sheet_id": sha(x), "page_sha256": sha(f"page {x}"), "selection_sha256": e.selection_sha,
            "records": records, **plan_change}
    (e.folder / f"plan-{x}.json").write_text(json.dumps(plan), encoding="utf-8")
    (e.folder / f"grading-page-{x}.html").write_text(f"page {x}", encoding="utf-8")
    out = io.StringIO(newline="")
    w = csv.writer(out)
    w.writerow(["record_code", G, V, "note", "graded_at", "sheet_id"])
    for i, r in enumerate(records):
        w.writerow([r["code"], *grade(i), "a private note", "2026-12-28T10:00:00Z", sha(x)])
    (e.folder / f"grades-{x}.csv").write_bytes(out.getvalue().encode("utf-8"))


def block(e, connections=None, expected=lambda x, selection: drawn(x), excluded=()):
    return cc.comparison_block(e.folder, e.repo, connections or {"A": "none", "B": "a friend of the author"}, ci=ci,
                               committed_gap=gap, units=e.units, grader_replies=e.grader,
                               calibrator_replies=e.calibrator, expected=expected, excluded=excluded)


def refused(e, why, **kw):
    with pytest.raises(cc.CompareError, match=why):
        block(e, **kw)


def test_equal_grades_give_full_agreement_and_each_accountant_stands_alone(env):
    write_accountant(env, "B", grade=lambda i: (max(i % 4 - 1, 0), 3))
    b = block(env)
    a, second = b["accountants"]["A"]["against_grader"][G], b["accountants"]["B"]["against_grader"][G]
    assert (a["n"], a["exact"], a["difference"], a["icc_a1"]) == (15, 15, 0.0, 1.0)
    assert second["exact"] == 4 and second["within_one"] == 15 and second["difference"] == pytest.approx(-11 / 15)
    assert b["accountants"]["A"]["against_calibrator"][G]["n"] == 4
    assert b["accountants"]["A"]["against_grader"][V]["icc_a1"] is None  # every score equal: undefined, not 1
    assert set(b["between_accountants"]) == {"A and B"}
    text = "\n".join(cc.comparison_lines(b))
    assert "connection to the author: a friend of the author" in text and "never a threshold" in text
    assert f"{V}, against the grader: n 15; means 3.000 (A) and 3.000 (grader); equal 15" in text and "undefined" in text


def test_the_accountant_figures_equal_the_ones_worked_out_by_hand(env):
    # accountant 2,1,0 against grader 3,3,1 five times over: difference -4/3 on average, and the
    # two scales are offset, so the consistency ICC would be far higher than the agreement one
    first, second = (2, 1, 0), (3, 3, 1)
    write_accountant(env, "A", grade=lambda i: (first[i % 3], 3))
    write_accountant(env, "B", grade=lambda i: (second[i % 3], 3))
    for i, uid in enumerate(env.grader):
        env.grader[uid]["scores"][G] = second[i % 3]
    s = block(env)["accountants"]["A"]["against_grader"][G]
    assert (s["n"], s["exact"], s["within_one"]) == (15, 0, 10)
    assert s["mean_first"] == pytest.approx(1.0) and s["mean_second"] == pytest.approx(7 / 3)
    assert s["difference"] == pytest.approx(-4 / 3)
    # differences -1, -2, -1: SD = sqrt(15 * (2/9) / 14), t(0.975, 14) = 2.144787
    half = 2.144787 * (15 * (2 / 9) / 14) ** 0.5 / 15 ** 0.5
    assert s["difference_ci95"] == pytest.approx([-4 / 3 - half, -4 / 3 + half], abs=1e-5)
    # ANOVA by hand: rows 5 x means (2.5, 2, 0.5), so MSR = 2 * 5 * (39/18) / 14; MSC = 7.5 * 16/9;
    # MSE = 15 * (1/9) / 14
    msr, msc, mse = 10 * (39 / 18) / 14, 7.5 * 16 / 9, (15 / 9) / 14
    assert s["icc_a1"] == pytest.approx((msr - mse) / (msr + mse + 2 * (msc - mse) / 15))
    assert abs(s["icc_a1"] - (msr - mse) / (msr + mse)) > 0.3  # not the consistency form
    low, high = s["icc_ci95"]
    assert low < s["icc_a1"] < high
    between = block(env)["between_accountants"]["A and B"][G]
    assert between == s  # accountant B gave the grader's scores: A minus B, not B minus A


def test_an_icc_without_an_interval_is_printed_as_undefined(monkeypatch):
    monkeypatch.setattr(cc.jt, "icc_a1", lambda pairs: {"estimate": 0.5, "ci_lower": None, "ci_upper": None})
    s = cc.pair_stats([(1, 2), (2, 2), (3, 1)])
    assert s["icc_a1"] is None and s["icc_ci95"] == [None, None]


def test_an_accountant_with_a_page_and_no_grades_is_named(env):
    (env.folder / "grades-B.csv").unlink()
    b = block(env, {"A": "none"})
    assert b["not_returned"] == ["B"]
    text = "\n".join(cc.comparison_lines(b))
    assert "  accountant B: a page was built; no grades file" in text.splitlines()
    assert "repl" not in text.lower()


def test_a_score_the_gate_or_the_breaker_excluded_is_marked_with_the_reasons(env):
    b = block(env, excluded={V: ["breaker tripped"], G: ["below the threshold", "breaker tripped"]})
    assert b["excluded"] == [G, V] and b["excluded_reasons"][V] == ["breaker tripped"]
    lines = cc.comparison_lines(b)
    assert (f"  {V}: the reliability gate or the circuit breaker excluded it (breaker tripped), so no claim uses it (decision "
            "D-R23)") in lines
    assert any(x.startswith(f"  {G}: ") and "(below the threshold, breaker tripped)" in x for x in lines)
    one = block(env, excluded={V: ["breaker tripped"]})
    assert one["excluded"] == [V] and not any(x.startswith(f"  {G}: ") for x in cc.comparison_lines(one))
    assert "reliability gate" not in "\n".join(cc.comparison_lines(block(env)))


def test_a_breaker_trip_marks_both_scores_in_the_unseal_step(monkeypatch):
    seen = {}
    monkeypatch.setattr(cc, "comparison_block", lambda *a, **kw: seen.update(kw) or {})
    gate = {"excluded": [{"subdimension": G, "reason": "below the threshold"}]}  # the gate alone excludes one
    got = {"plan": {"units": {}}, "replies": {"grader": {}, "calibrator": {}},
           "aggregates": {"gate": gate, "claims": ur.gs.claims(gate, {"trip": True})}}
    ur.accountant_block("x", {}, got, [], Path("."))
    assert seen["excluded"] == {G: ["below the threshold", ur.gs.EXCLUSION_BREAKER], V: [ur.gs.EXCLUSION_BREAKER]}
    got["aggregates"]["claims"] = ur.gs.claims({"excluded": []}, {"trip": False})
    ur.accountant_block("x", {}, got, [], Path("."))
    assert seen["excluded"] == {}


def test_the_public_block_names_no_model_and_no_note(env):
    b = block(env)
    shown = json.dumps(b) + "\n".join(cc.comparison_lines(b))
    assert not any(m in shown for m in MODELS) and "a private note" not in shown and "epoch" not in shown


def test_an_output_without_a_parsed_grade_is_left_out_and_counted(env):
    env.grader["u03"] = {"status": "unparsed", "scores": None}
    b = block(env)
    assert b["accountants"]["A"]["against_grader"][G]["n"] == 14 and b["outputs_without_a_grader_score"] == 1
    assert b["cases"][3]["grader"] is None


def test_one_accountant_is_enough(env):
    (env.folder / "grades-B.csv").unlink()
    b = block(env, {"A": "none"})
    assert list(b["accountants"]) == ["A"] and b["between_accountants"] == {}


def test_missing_statements_and_files_are_refused(env):
    refused(env, "no connection statement for accountant\\(s\\) B", connections={"A": "none"})
    refused(env, "who has no grades file", connections={"A": "none", "B": "none", "C": "none"})
    (env.folder / "plan-B.json").unlink()
    refused(env, "plan of accountant B cannot be read")
    for x in "AB":
        (env.folder / f"grades-{x}.csv").unlink()
    refused(env, "holds no grades file")


@pytest.mark.parametrize("change, why", [
    ({"grader": "B"}, "another grader or another selection"),
    ({"selection_sha256": "0" * 64}, "another grader or another selection"),
    ({"page_sha256": "0" * 64}, "page of accountant A is not the one"),
    ({"sheet_id": "0" * 64}, "saved from another page"),
    ({"records": []}, "does not hold 15 whole records"),
])
def test_a_plan_that_does_not_fit_is_refused(env, change, why):
    write_accountant(env, "A", **change)
    refused(env, why)


def _edit_plan(e, x, edit):
    path = e.folder / f"plan-{x}.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    edit(plan["records"])
    path.write_text(json.dumps(plan), encoding="utf-8")


def _swap_codes(r):
    r[0]["code"], r[1]["code"] = r[1]["code"], r[0]["code"]


@pytest.mark.parametrize("edit", [
    lambda r: r[0].update(epoch=2), lambda r: r[0].update(worker_model=MODELS[1]),
    lambda r: r[0].update(sample_id="standard-r0"), lambda r: r[0].update(sample_id=r[1]["sample_id"]),
    lambda r: r[0].update(output_sha256="0" * 64), lambda r: r[0].update(slot=2), _swap_codes])
def test_a_plan_that_is_not_the_drawn_one_is_refused(env, edit):
    _edit_plan(env, "B", edit)
    refused(env, "plan of accountant B is not the one the draw and the worker logs give")


def test_the_accountants_must_have_seen_the_same_outputs(env):
    other = [*SLOTS[1:], "standard-r0"]
    write_accountant(env, "B")
    _edit_plan(env, "B", lambda r: [a.update(b) for a, b in zip(r, drawn("B", other))])
    refused(env, "do not show the same 15 outputs", expected=lambda x, s: drawn(x, other if x == "B" else SLOTS))


def test_a_missing_page_file_is_refused(env):
    (env.folder / "grading-page-B.html").unlink()
    refused(env, "the page of accountant B is not in the folder")


def test_a_reserve_the_draw_put_in_a_slot_is_accepted(env):
    cases = ["standard-r0", *SLOTS[1:]]
    for x in "AB":
        _edit_plan(env, x, lambda r: r[0].update(sample_id="standard-r0", output_sha256=sha(text_of("standard-r0"))))
    env.units["u00"]["sample_id"] = "standard-r0"
    assert block(env, expected=lambda x, s: drawn(x, cases))["cases"][0] == {"case": "standard-r0", "stratum": "standard", "grader": {G: 0, V: 3},
                                      "accountants": {"A": {G: 0, V: 3}, "B": {G: 0, V: 3}}}


def test_grades_that_miss_a_record_or_a_value_are_refused(env):
    path = env.folder / "grades-A.csv"
    data = path.read_bytes()
    path.write_bytes(b"\n".join(data.split(b"\n")[:-2]) + b"\n")
    refused(env, "do not cover exactly the 15 records")
    path.write_bytes(data.replace(b"A00,0,3", b"A00,4,3"))
    refused(env, "is not 0, 1, 2 or 3")


def test_the_graded_output_must_be_a_unit_of_the_grading_plan(env):
    env.units.pop("u05")
    refused(env, "slot 6: the graded output is not a unit")


def test_an_uncommitted_selection_is_refused(env):
    (env.repo / cc.SELECTION).write_text("{}", encoding="utf-8")
    refused(env, "differs from the HEAD commit")


# --- Through the unseal step -------------------------------------------------------------------

def test_the_unseal_step_prints_the_block_and_drops_the_not_available_entry(two_reports, capsys, tmp_path, monkeypatch):
    t = two_reports
    made_up = {"note": cc.NOTE, "n": 15, "accountants": {"A": {"connection": "none"}}}
    calls = []
    monkeypatch.setattr(cc, "comparison_block", lambda *a, **k: calls.append((a, k)) or made_up)
    monkeypatch.setattr(cc, "comparison_lines", lambda b: ["== External CPA/CA baseline, made up"])
    js = t.second
    r = tu.run(t.u, capsys, *t.cpa, "--first-report", str(t.first), "--json", str(js))
    assert r.code == 0, r.err
    assert "== External CPA/CA baseline, made up" in r.out
    payload = json.loads(js.read_text(encoding="utf-8"))
    assert ur.rr.CPA_ITEM not in payload["not_available"] and payload["judge"]["accountants"] == made_up
    (folder, _, connections), kw = calls[0]
    assert connections == {"A": "none"} and folder == tmp_path and len(kw["units"]) == 48
    claims = payload["judge"]["aggregates"]["claims"]
    assert kw["excluded"] == {d: claims[d]["reasons"] for d in (G, V) if claims[d]["reasons"]}


def _made_up_accountants(monkeypatch):
    made_up = {"note": cc.NOTE, "n": 15, "accountants": {"A": {"connection": "none"}}}
    monkeypatch.setattr(cc, "comparison_block", lambda *a, **k: made_up)
    monkeypatch.setattr(cc, "comparison_lines", lambda b: ["== External CPA/CA baseline, made up", "  accountant A"])


def _record_hash(u, path):
    """Write the SHA-256 of the first report into the run record and commit it."""
    record = u.env.repo / ur.RUN_RECORD
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(f"First report: `{sha(path.read_bytes())}`\n", encoding="utf-8")
    git(u.env.repo, "add", ur.RUN_RECORD)
    git(u.env.repo, "commit", "-q", "-m", "First report", when=LATER)


def _differences(a, b, path=()):
    if isinstance(a, dict) and isinstance(b, dict):
        return {d for k in {*a, *b} for d in (_differences(a[k], b[k], (*path, k)) if k in a and k in b else {(*path, k)})}
    return set() if json.dumps(a) == json.dumps(b) else {path}


@pytest.fixture
def two_reports(unsealed, capsys, tmp_path, monkeypatch):  # noqa: F811
    """The report before the accountants' grades, its hash committed, and the options of the one after."""
    first = tmp_path / "first.json"
    r = tu.run(unsealed, capsys, "--json", str(first))
    assert r.code == 0 and "earlier report" not in r.out and "first one" not in r.out, r.err
    _record_hash(unsealed, first)
    _made_up_accountants(monkeypatch)
    cpa = ("--cpa-dir", str(tmp_path), "--cpa-connection", "A=none")
    return SimpleNamespace(u=unsealed, first=first, cpa=cpa, second=tmp_path / "second.json")


def test_the_second_report_equals_the_first_outside_the_accountant_part(two_reports, capsys):
    t = two_reports
    r = tu.run(t.u, capsys, *t.cpa, "--first-report", str(t.first), "--json", str(t.second))
    assert r.code == 0, r.err
    lines = r.out.splitlines()
    assert lines[-2] == ("the report equals the first one outside the accountant part; one other field is left out of the "
                         "comparison, the settlement commit, because HEAD has moved on since the first report; first report JSON "
                         "sha256 " + sha(t.first.read_bytes()))
    assert lines[-1] == f"report JSON sha256 {sha(t.second.read_bytes())}"
    one, two = (json.loads(p.read_text(encoding="utf-8")) for p in (t.first, t.second))
    assert _differences(one, two) == {("freezes", "settlement_commit"), ("judge", "accountants"), ("judge", "text"),
                                      ("not_available", ur.rr.CPA_ITEM)}
    assert two["judge"]["text"] == [*one["judge"]["text"], "== External CPA/CA baseline, made up", "  accountant A"]


def test_a_hash_written_in_capitals_is_the_same_hash(two_reports, capsys):
    t = two_reports
    record = t.u.env.repo / ur.RUN_RECORD
    record.write_text(f"First report: {sha(t.first.read_bytes()).upper()}\n", encoding="utf-8")
    git(t.u.env.repo, "add", ur.RUN_RECORD)
    git(t.u.env.repo, "commit", "-q", "-m", "The hash as Windows prints it", when=LATER)
    r = tu.run(t.u, capsys, *t.cpa, "--first-report", str(t.first))
    assert r.code == 0, r.err


def test_a_second_report_without_the_first_is_refused_before_the_sealed_folder_is_opened(two_reports, capsys, monkeypatch):
    with monkeypatch.context() as mp:
        tu._never_opened(mp)
        r = tu.run(two_reports.u, capsys, *two_reports.cpa, "--json", str(two_reports.second))
    assert r.code == 3 and r.out == "" and not two_reports.second.exists()
    assert ("on the evaluation split --cpa-dir needs --first-report: the report with the accountants' grades must equal the one "
            "printed before they were in") in r.err


def test_on_another_split_a_report_without_the_first_says_so(unsealed, capsys, tmp_path, monkeypatch):
    # as on another split, before_figures is not called
    monkeypatch.setattr(ur.rr, "build_report", lambda *a, **kw: ("text", {"withheld": False}))
    r = tu.run(unsealed, capsys, "--cpa-dir", str(tmp_path), "--cpa-connection", "A=none")
    assert r.code == 0 and r.out.splitlines()[-1] == "no earlier report was given to compare this one with (--first-report)"


def _changed(t, edit):
    """The first report with one change, its hash committed like an honest one."""
    body = json.loads(t.first.read_text(encoding="utf-8"))
    edit(body)
    t.first.write_text(json.dumps(body), encoding="utf-8")
    _record_hash(t.u, t.first)


def test_another_figure_in_the_first_report_is_refused_by_the_name_of_its_part(two_reports, capsys):
    t = two_reports

    def edit(body):
        body["run"]["review_hours"] = 98765.5
        body["judge"]["text"][0] = "a line only the first report holds"
        body["split_of_first"] = "gone"
    _changed(t, edit)
    r = tu.run(t.u, capsys, *t.cpa, "--first-report", str(t.first), "--json", str(t.second))
    assert r.code == 3 and r.out == "" and not t.second.exists()
    assert "differs from the first one outside the accountant part, in: judge, run, split_of_first" in r.err
    assert "98765.5" not in r.err and "a line only" not in r.err


def test_a_first_report_that_is_not_the_recorded_one_is_refused(two_reports, capsys, monkeypatch):
    t = two_reports
    option = (*t.cpa, "--first-report", str(t.first))
    r = tu.run(t.u, capsys, "--first-report", str(t.first))
    assert r.code == 3 and "--first-report needs --cpa-dir" in r.err and r.out == ""
    kept = t.first.read_bytes()
    t.first.write_bytes(kept + b" ")  # the same figures, another hash
    r = tu.run(t.u, capsys, *option)
    assert r.code == 3 and f"does not stand in {ur.RUN_RECORD} as committed at HEAD" in r.err and r.out == ""
    record = t.u.env.repo / ur.RUN_RECORD
    record.write_text(f"First report: `{sha(t.first.read_bytes())}`\n", encoding="utf-8")  # written, not committed
    r = tu.run(t.u, capsys, *option)
    assert r.code == 3 and "does not stand in" in r.err
    t.first.write_bytes(kept)
    _changed(t, lambda body: body["judge"].update(accountants={}))
    r = tu.run(t.u, capsys, *option)
    assert r.code == 3 and "already holds accountants' grades" in r.err and r.out == ""


def test_the_unseal_step_makes_the_draw_again_from_the_worker_logs(tmp_path, monkeypatch):
    """The plan cpa_baseline.py build writes is the one the unseal step expects, and a changed
    output, an unusable output and another selection are each seen."""
    cb = ur._load("cpa_baseline")
    kinds = {f"{k}-{i:02d}": k for k in KINDS for i in range(12)}
    monkeypatch.setattr(cb, "eval_kinds", lambda: kinds)
    repo = tmp_path / "repo"
    first = repo / cb.FIRST_MANIFEST
    first.parent.mkdir(parents=True)
    first.write_bytes(b"{}")
    public, assignment = cb.selection_bodies(kinds, b"{}")
    texts = {(m, c, ep): f"{m} {c} {ep}" for m in cb.MODELS for c in kinds for ep in cb.EPOCHS}

    def expected(changed=(), unusable=()):
        logs = [SimpleNamespace(model=m, log=SimpleNamespace(samples=[
            SimpleNamespace(id=c, epoch=ep, text=t + "x" * ((mm, c, ep) in changed), good=(mm, c, ep) not in unusable)
            for (mm, c, ep), t in texts.items() if mm == m])) for m in cb.MODELS]
        monkeypatch.setattr(ur.gc, "completion", lambda s: s.text)
        monkeypatch.setattr(ur.gc, "classify_generation", lambda s: ur.gc.GEN_GRADEABLE if s.good else "no")
        seen = {}
        monkeypatch.setattr(cc, "comparison_block", lambda *a, **kw: seen.update(kw) or {})
        got = {"plan": {"units": {}}, "replies": {"grader": {}, "calibrator": {}},
               "aggregates": {"claims": {d: {"kept": True, "reasons": []} for d in (G, V)}}}
        ur.accountant_block("x", {}, got, logs, repo)
        return seen["expected"]
    rows = expected()("A", public)
    picked = cb.pick_outputs(json.loads(public)["cases"], json.loads(assignment)["slots"], lambda *k: texts[k])
    assert [(r["sample_id"], r["worker_model"], r["epoch"]) for r in rows] == \
        [(p["sample_id"], p["worker_model"], p["epoch"]) for p in picked]
    assert [r["output_sha256"] for r in rows] == [sha(p["worker_output"]) for p in picked]
    assert [r["code"] for r in rows] != [r["code"] for r in expected()("B", public)]
    key = (rows[0]["worker_model"], rows[0]["sample_id"], rows[0]["epoch"])
    assert expected(changed=[key])("A", public)[0]["output_sha256"] != rows[0]["output_sha256"]
    assert expected(unusable=[key])("A", public)[0]["epoch"] != rows[0]["epoch"]
    with pytest.raises(cc.CompareError, match="not what the draw gives"):
        expected()("A", public + b" ")


def test_without_the_option_the_item_stays_not_available_and_bad_options_are_refused(unsealed, capsys, tmp_path):
    r = tu.run(unsealed, capsys)
    assert r.code == 0 and f"  {ur.rr.CPA_ITEM}: not available" in r.out
    for extra, why in ((("--cpa-connection", "A=none"), "needs --cpa-dir"),
                       (("--cpa-dir", str(tmp_path), "--cpa-connection", "A=x", "--cpa-connection", "A=y"),
                        "two --cpa-connection values"),
                       (("--cpa-dir", str(tmp_path)), "--cpa-dir needs --first-report")):
        r = tu.run(unsealed, capsys, *extra)
        assert r.code == 3 and why in r.err and r.out == ""


def test_an_accountant_folder_that_cannot_be_read_refuses_the_step(two_reports, capsys, monkeypatch):
    t = two_reports

    def broken(*a, **k):
        raise cc.CompareError("the selection file: is not there")
    monkeypatch.setattr(cc, "comparison_block", broken)
    r = tu.run(t.u, capsys, *t.cpa, "--first-report", str(t.first))
    assert r.code == 3 and "accountant baseline: the selection file" in r.err and r.out == ""


def test_public_text_rules():
    path = Path(cc.__file__)
    for p in (path, Path(__file__)):
        assert not re.search(DASHES, p.read_text(encoding="utf-8")) and b"\r" not in p.read_bytes()
    assert not BANNED.search(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(("part", "first", "second"), [
    ("freezes", {"first": "a", "settlement_commit": "x"}, {"first": "b", "settlement_commit": "y"}),
    ("not_available", {"other": "why"}, {})])
def test_a_change_beside_the_accountants_entry_is_noticed(part, first, second):
    report = {"judge": {"text": []}, "freezes": {"first": "a"}, "not_available": {"other": "why"}}
    with pytest.raises(tu.ur.Refused, match=f"in: {part}$"):
        tu.ur.check_same_as_first({**report, part: second}, {**report, part: first})
