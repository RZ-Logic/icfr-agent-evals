"""The report lines of scripts/registered_lines.py, on small cases worked by hand and on the made-up
runs of test_run_report.py and test_unseal_report.py. No evaluation log, verdict or grade is read."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from icfr_agent_evals import settlement, trials
from test_report_figures import full_report  # noqa: F401 - fixture used by name
from test_run_report import (  # noqa: F401 - fixtures used by name
    REAL_CATEGORY_CHECK, SONNET5, _package_checks_pass, _small_eval_logs_allowed, base_log, dev_cases, full_drawn, full_logs,
    items, make_log, plan_for, report, rr, small, small_items, small_logs, small_scored, commit_second, draw_second,
    freeze_first, score_second,
)
from test_unseal_report import LATER, LOOKS, commit_evidence, commit_looks, git, run, unsealed, ur  # noqa: F401

lines = rr.load_registered_lines()
RS, AA, RB = trials.REVIEW_SETTLED, trials.AUDIT_ADJUSTED, trials.ROUTE_BLIND
DIMS = ur.gp.DIMENSIONS


def epoch(sid, n, ok=True, codes=(), removed=(), wrong=False, p12=0):
    anchors = {a: 3.0 for a in trials.rel.TRIAL_ANCHORS}
    return trials.EpochResult(sample_id=sid, epoch=n, success=ok, reasons=() if ok else ("x",), anchors=anchors,
                              failure_modes=tuple(codes), removed_codes=tuple(removed), narrative_wrong=wrong,
                              code_found_omissions=p12, p12_omissions=p12)


def trial(kind, cases):
    """cases: sample id -> the four epochs."""
    samples = {sid: trials.SampleResult(sample_id=sid, passed=all(e.success for e in eps), reason="", epochs=tuple(eps))
               for sid, eps in cases.items()}
    return trials.TrialReport(kind=kind, k=4, samples=samples)


def four(sid, bad=(), **kw):
    return [epoch(sid, n, ok=n not in bad, **(kw if n in bad else {})) for n in (1, 2, 3, 4)]


# --- Categories and single epochs ---------------------------------------------------------------------

def test_a_category_counts_only_its_own_cases_under_each_figure():
    category = {"a1": "AC-1", "a2": "AC-1", "b1": "AC-4"}
    reports = {
        RS: trial(RS, {"a1": four("a1"), "a2": four("a2", bad=(2, 3), codes=("FM-001",)), "b1": four("b1", bad=(1,), wrong=True),
                       "syn": four("syn", bad=(4,), codes=("FM-005",))}),
        AA: trial(AA, {"a1": four("a1"), "a2": [*four("a2")[:1], epoch("a2", 2, removed=("FM-001",)), epoch("a2", 3, ok=False,
                       codes=("FM-001",)), epoch("a2", 4)], "b1": four("b1"), "syn": four("syn")}),
        RB: trial(RB, {"a1": four("a1"), "a2": four("a2"), "b1": four("b1"), "syn": four("syn")}),
    }
    block = lines.category_block(reports, category)
    assert list(block) == ["AC-1", "AC-4"]
    assert block["AC-1"]["n"] == 2 and block["AC-1"]["passed"] == {RS: 1, AA: 1, RB: 2}
    assert block["AC-1"]["codes"] == {"FM-001": 2} and block["AC-1"]["codes_removed_by_audit"] == {"FM-001": 1}
    assert block["AC-4"]["passed"] == {RS: 0, AA: 1, RB: 1} and block["AC-4"]["narratives_ruled_wrong"] == 1
    text = "\n".join(lines.category_lines(block))
    assert "an existence proof at n = 4 per category, never a rate" in text and "%" not in text
    assert "AC-1, 2 case(s) (not the 4 registered): review-settled 1, audit-adjusted 1, route-blind 2" in text
    assert "under the rule before D-R9, not confirmed by the gate," in text


def test_the_rule_before_d_r9_has_its_own_count_in_a_category():
    # four AC-1 cases pass every try; one passing try of a1 holds a P12 omission, which failed a try before D-R9
    cases = {f"a{i}": four(f"a{i}") for i in range(1, 5)}
    cases["a1"] = [*four("a1")[:3], epoch("a1", 4, p12=1)]
    other = {f"b{i}": four(f"b{i}") for i in range(1, 5)}  # the two rules agree here
    block = lines.category_block({kind: trial(kind, {**cases, **other}) for kind in (RS, AA, RB)},
                                 {sid: "AC-1" if sid[0] == "a" else "AC-2" for sid in (*cases, *other)})
    assert block["AC-1"]["passed"] == {RS: 4, AA: 4, RB: 4} and block["AC-1"]["before_d_r9"] == {RS: 3, AA: 3, RB: 3}
    assert block["AC-2"]["passed"] == block["AC-2"]["before_d_r9"] == {RS: 4, AA: 4, RB: 4}
    text = lines.category_lines(block)
    old = "under the rule before D-R9, not confirmed by the gate, review-settled {0}, audit-adjusted {0}, route-blind {0};"
    assert "AC-1, 4 case(s): review-settled 4, audit-adjusted 4, route-blind 4; citation-pass^4 3; " + old.format(3) in text[1]
    assert "AC-2, 4 case(s): review-settled 4, audit-adjusted 4, route-blind 4; citation-pass^4 4; " + old.format(4) in text[2]


def test_a_category_needs_the_same_cases_in_each_figure_and_a_run_without_any_says_so():
    whole = trial(RS, {"a1": four("a1")})
    with pytest.raises(lines.LineError):
        lines.category_block({RS: whole, AA: trial(AA, {}), RB: whole}, {"a1": "AC-1"})
    assert lines.category_lines({}) == ["  by adversarial category: this run holds no adversarial case"]


def test_only_an_adversarial_category_is_one():
    def sample(sid, category):
        return NS(id=sid, metadata={"truth": {"category": category}})
    got = lines.categories([sample("a", "AC-6"), sample("b", "band_boundary"), sample("c", None), NS(id="d", metadata=None)])
    assert got == {"a": "AC-6"}


def test_single_epochs_are_counted_apart_from_whole_cases():
    rows = lines.epoch_pass_rows({"all": trial(RS, {"x": four("x", bad=(1,)), "y": four("y")})})
    assert rows == {"all": {"passed": 7, "epochs": 8, "rate": 0.875}}  # 1 of 2 cases passes, 7 of 8 epochs do
    assert lines.epoch_pass_text(rows["all"]) == "single epochs that pass 7/8 (0.875)"


# --- Refused and missing outputs -------------------------------------------------------------------------

def test_each_format_break_is_counted_once_by_its_first_cause():
    samples = [NS(name="fine", error=None, fb=False, ref=False, text="{}"),
               NS(name="refused and errored", error="e", fb=True, ref=True, text=""),
               NS(name="errored", error="e", fb=True, ref=False, text=""),
               NS(name="empty", error=None, fb=True, ref=False, text=" \n"),
               NS(name="not json", error=None, fb=True, ref=False, text="hello"),
               NS(name="refused, scored as an answer", error=None, fb=False, ref=True, text="{}")]
    rows = lines.missing_rows(samples, format_break_of=lambda s: s.fb, refused_of=lambda s: s.ref, text_of=lambda s: s.text,
                              subsets_for=lambda s: ("all",), order=("all", "edge"))
    assert rows == {"all": {"format_breaks": 4, "refused": 1, "errored": 1, "empty": 1, "other": 1,
                            "not_scored_as_format_break": 1}}
    text = lines.missing_lines(rows, str)
    assert "format breaks 4, of them refused 1, ended in a sample error 1, empty 1, other output that does not parse 1; refused " \
           "or empty but not scored as a format break 1" in text[1]
    # one reply carries a refusal signal and still parses, so the heading must not say that each is a format break
    assert "each scored as a format break" not in text[0] and "the first cause that applies" in text[0]
    assert text[2].strip().startswith("1 output(s) carry a refusal signal or no text and are not scored as a format break")
    assert "scripts/disclosure_counts.py gives the figures both ways" in text[2]
    rows["all"]["not_scored_as_format_break"] = 0
    assert len(lines.missing_lines(rows, str)) == 2


# --- Parameter warnings --------------------------------------------------------------------------------------

def logger(level, message, name="inspect_ai.model"):
    return NS(event="logger", message=NS(level=level, message=message, name=name))


def test_parameter_warnings_give_the_words_and_the_module_and_never_the_message():
    dropped = "'temperature' is not supported when extended thinking is on (ignoring)"
    log = NS(samples=[NS(events=[logger("warning", dropped), logger("info", dropped), NS(event="model"),
                                 logger("warning", "retrying after a timeout on case-77", "httpx")]),
                      NS(events=[logger("warning", dropped),
                                 logger("warning", r"disabled cache at D:\made-up\private\folder", "inspect_ai.cache")])])
    block = lines.parameter_warnings(log)
    assert block == {"parameter": {"cache (module inspect_ai.cache)": 1, "temperature, thinking (module inspect_ai.model)": 2},
                     "other": {"httpx": 1}}
    text = "\n".join(lines.parameter_warning_lines(block))
    assert "2 x temperature, thinking (module inspect_ai.model)" in text
    assert "section 5): 3, by the parameter words in the message" in text and "httpx 1" in text
    assert "case-77" not in text and "made-up" not in text and "ignoring" not in text
    none = lines.parameter_warning_lines(lines.parameter_warnings(NS(samples=[NS(events=[])])))
    assert len(none) == 1 and "none found" in none[0]


# --- Route keys ------------------------------------------------------------------------------------------------

def test_a_public_route_key_holds_only_what_the_settlement_table_fixes():
    exact, sweep, pattern = (settlement.row(x) for x in ("S20", "S01", "S14"))
    assert lines.public_key(exact.key) == exact.key == "code_review: non_latin_characters"
    assert lines.public_key(f"{sweep.key}'Harbor Custody'") == sweep.key.rstrip()
    assert lines.public_key("code_review: reconciling item type differs from Harbor") == "code_review: settlement row S14"
    assert pattern.match == "pattern"
    assert lines.public_key(settlement.OFF_CONTRACT_ROUTE_KEY) == settlement.OFF_CONTRACT_ROUTE_KEY
    assert lines.public_key("code_review: Harbor Custody") == "any: settlement row S77"
    assert lines.public_counts({f"{sweep.key}'a'": 2, f"{sweep.key}'b'": 1, exact.key: 4}) == {exact.key: 4, sweep.key.rstrip(): 3}


# --- The adversarial categories of an evaluation log ---------------------------------------------------------------

def taxonomy(change=None):
    """Six categories of four cases, four tries each; change maps (case, try) to another category."""
    cases = {f"{c}-{i}": c for c in lines.CATEGORIES for i in range(lines.CATEGORY_CASES)}
    return [NS(id=sid, epoch=n, metadata={"truth": {"case_kind": "adversarial", "category": (change or {}).get((sid, n), c)}})
            for sid, c in cases.items() for n in (1, 2, 3, 4)]


def test_every_adversarial_case_has_one_category_and_every_category_four_cases():
    assert REAL_CATEGORY_CHECK(taxonomy()) is None
    split = REAL_CATEGORY_CHECK(taxonomy({("AC-2-1", 4): "AC-3"}))  # the last try alone names another category
    assert split.startswith("1 adversarial case(s) do not hold one category") and "AC-2-1" in split
    assert "1 adversarial case(s)" in REAL_CATEGORY_CHECK(taxonomy({("AC-2-1", 2): "ambiguous_narrative"}))
    moved = REAL_CATEGORY_CHECK(taxonomy({("AC-2-1", n): "AC-3" for n in (1, 2, 3, 4)}))
    assert "holds 4 cases" in moved and "AC-2 3, AC-3 5" in moved
    assert "AC-6 0" in REAL_CATEGORY_CHECK([s for s in taxonomy() if not s.id.startswith("AC-6")])


def test_an_evaluation_log_with_another_taxonomy_is_refused(small_logs, base_log, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(lines, "category_gap", REAL_CATEGORY_CHECK)  # the 200-case check stays set aside for the 3 cases
    workers, template = small_items(small_logs)
    with pytest.raises(rr.Refused, match="worker log alpha.eval: each adversarial category holds 4 cases"):
        rr.check_inputs(workers[:1], None)
    with pytest.raises(rr.Refused, match="template log template.eval: each adversarial category"):
        rr.check_log(template.log, "template", "template.eval")
    dev = make_log(base_log, tmp_path / "dev.eval", SONNET5, dev_cases(), plan_for("east"), split="dev")
    assert rr.check_inputs(items({"gamma": dev})[0], None)[0] == "dev"


# --- Findings by source ----------------------------------------------------------------------------------------

def member(run_id, sid, cls, key, reasons=(), kind="finding"):
    return {"run_id": run_id, "member_kind": kind, "sample_id": sid, "route_class": cls, "route_key": key,
            "reasons": json.dumps(list(reasons))}


def test_findings_are_counted_by_class_and_by_the_tables_source():
    narrative_key = next(r.key for r in settlement.TABLE if r.settleable and r.source == "narrative" and r.match == "exact")
    keys = {"narrative": narrative_key, "structured": "code_review: reconciling item type differs from timing"}
    assert all(lines.source_of(k, ()) == s for s, k in keys.items())
    members = [member("r1", "x", "code_review", keys["narrative"]), member("r1", "x", "code_review", keys["structured"]),
               member("r1", "y", "code_review", keys["structured"]), member("r2", "x", "code_review", keys["structured"]),
               member("r1", "x", "code_review", keys["structured"], kind="unsettleable")]
    rows = lines.source_rows(members, "r1", lambda sid: ("all", "edge") if sid == "x" else ("all",), ("all", "edge"))
    assert rows == {"all": {"code_review": {"narrative": 1, "structured": 2}}, "edge": {"code_review": {"narrative": 1, "structured": 1}}}
    assert "code_review: narrative 1, structured 2" in lines.source_line(rows["all"])
    assert lines.source_line(None).endswith(": no finding")


# --- Error types ----------------------------------------------------------------------------------------------------

def narrative(uid, verdict="none_wrong", types="", sentence=""):
    return {"row_kind": "narrative", "unit_id": uid, "verdict": verdict, "reason": types, "sentence": sentence}


def test_error_type_changes_are_counted_only_where_both_looks_ruled_wrong():
    first = [narrative("1", "wrong", "amount", "2"), narrative("2", "wrong", "amount", "2"), narrative("3", "wrong", "amount;item", "2;4"),
             narrative("4", "wrong", "amount", "1"), narrative("5"), narrative("6", "wrong", "item", "1")]
    second = [narrative("s1", "wrong", "item", "2"),          # another type, another anchor
              narrative("s2", "wrong", "direction", "2"),     # another type, the same anchor (correctness)
              narrative("s3", "wrong", "item;amount", "4;2"),  # the same types and sentences in another order
              narrative("s4", "wrong", "amount", "3"),        # the sentence alone
              narrative("s5", "wrong", "amount", "1"), narrative("s6")]
    sl_map = [{"row_kind": "narrative", "run_id": "r1", "first_unit_id": n, "sl_unit_id": f"s{n}"} for n in "123456"]
    sl_map.append({"row_kind": "narrative", "run_id": "r2", "first_unit_id": "5", "sl_unit_id": "s5"})
    sl_map.append({"row_kind": "finding", "run_id": "r1", "first_unit_id": "f", "sl_unit_id": "sf"})
    got = lines.error_type_changes(first, second, sl_map)
    assert got == {"r1": {"wrong_both_times": 4, "types_changed": 2, "anchors_changed": 1, "sentence_only_changed": 1},
                   "r2": {"wrong_both_times": 0, "types_changed": 0, "anchors_changed": 0, "sentence_only_changed": 0}}
    text = lines.error_type_line(got["r1"])
    assert "of 4 drawn narrative(s)" in text and "changed on 2 (on 1 a different anchor" in text and "does not test the error type" in text
    with pytest.raises(lines.LineError):
        lines.error_type_changes(first, second[:-1], sl_map)


# --- In the run report --------------------------------------------------------------------------------------------------

def test_the_run_report_prints_every_line_for_each_worker_and_the_template(full_report):  # noqa: F811
    text, payload = full_report
    workers = text.split("== Template baseline", 1)[0].split("== Worker ")[1:]
    assert len(workers) == 4
    for part in workers:
        for words in ("by adversarial category (an existence proof", "refused and missing outputs", "single epochs that pass",
                      "dropped or unsupported parameter warnings", "routing rate", "findings by route class and source",
                      "second look, error types: ", "not leniency", "ruled citation omission 0 (not confirmed by the gate)"):
            assert words in part, words
        old = [x for x in part.splitlines() if "under the rule before D-R9" in x and "/" in x]
        assert old and all(("not confirmed by the gate" in x) == ("route-blind" not in x and "route" not in x.split(":")[0])
                           for x in old if "review-settled" in x or "audit-adjusted" in x)
    for w in payload["workers"].values():
        cats = w["record"]["adversarial_categories"]
        assert sum(r["n"] for r in cats.values()) == 24
        settled = w["record"]["figures"][RS]
        assert sum(r["passed"][RS] for r in cats.values()) == settled["adversarial"]["passed"]
        by_source = w["record"]["findings_by_source"].get("all", {})  # one made-up worker has no finding
        table = w["record"]["record_tables"]["all"]["findings_by_route_class"]
        assert {c: sum(n.values()) for c, n in by_source.items()} == {c: n for c, n in table.items() if n}
        for s, r in w["log"]["missing_outputs"].items():
            assert r["format_breaks"] == w["log"]["epochs"][s]["format_break_epochs"]
            assert r["format_breaks"] == sum(r[k] for k in lines.MISSING_KINDS) and r["not_scored_as_format_break"] == 0
    after = text.split("\n== Run\n", 1)[1]
    assert "an upper limit on working time, so it cannot be compared with the estimate of 94 to 126 hours" in after
    limits = payload["review_limits"]
    assert limits["missed_errors"] == {"expected": 47, "pooled": 45, "low": 17, "high": 97, "units_not_read_again": 1663}
    assert limits["weighted_kappa"] == {"runs_below": 2, "runs": 4, "threshold": 0.6} and len(limits["text"]) == 2
    run_lines = after.split("\n== H1", 1)[0].splitlines()
    at = next(i for i, x in enumerate(run_lines) if x.startswith("second look: "))
    assert run_lines[at + 1:at + 3] == limits["text"] and all(text.count(x) == 1 for x in limits["text"])
    assert "78 to 259 hours" in after and "no composed dimension score" in after
    h1, h3_text = after.split("== H1", 1)[1].split("== H2", 1)[0], after.split("== H3", 1)[1].split("== H4", 1)[0]
    for part in (h1, h3_text):
        assert "the reading under the rule before D-R9 is not confirmed by the gate" in part
        assert "read with the two known limits of the review" in part.splitlines()[1]
    amended = text.split("== Amended figures", 1)[1].split("== Not available", 1)[0]
    assert all(f"({i}) " in amended for i in (1, 2, 3)) and "not corrected evenly" in amended
    assert amended.count("by adversarial category (an existence proof") == 4  # four workers; this template has no review record


def test_the_template_row_prints_the_same_lines_when_the_record_holds_it(small_logs, tmp_path):  # noqa: F811
    env = freeze_first(tmp_path / "run", {k: small_logs[k] for k in ("alpha", "beta", "template")})
    draw_second(env)
    score_second(env)
    commit_second(env)
    text, _ = report(env, *small_items(small_logs))
    template = text.split("== Template baseline", 1)[1].split("\n== Run", 1)[0]
    for words in ("only partly blind", "review queue, all", "by adversarial category", "refused and missing outputs", "FM-008",
                  "findings by route class and source"):
        assert words in template, words


def test_the_figure_lines_mark_the_old_rule_only_where_the_review_record_is_read():
    row = {"passed": 1, "n": 2, "ci95": [0.1, 0.9], "single_epochs": {"passed": 5, "epochs": 8, "rate": 0.625}}
    rows = {"all": {**row, "before_d_r9": row}}
    settled = rr._figure_lines(RS, rows, "second look confirmed", routing={"all": {"routing_rate": 0.25}})[1]
    assert "under the rule before D-R9, not confirmed by the gate, 1/2" in settled and settled.endswith("; routing rate 0.250")
    blind = rr._figure_lines(RB, rows)[1]
    assert "not confirmed" not in blind and "routing rate" not in blind and "under the rule before D-R9 1/2" in blind


def test_the_withheld_report_prints_none_of_the_new_lines(small, small_logs):  # noqa: F811
    text, payload = report(small, *small_items(small_logs))  # no second-look commit
    assert payload["withheld"] is True
    for words in ("adversarial category", "refused and missing", "error types", "single epochs", "parameter warnings",
                  "known limit"):
        assert words not in text
    assert "review_limits" not in payload


# --- Looks and judge lines ---------------------------------------------------------------------------------------------------

def test_the_judge_block_prints_the_looks_the_intervals_and_the_step_check(unsealed, capsys, tmp_path):  # noqa: F811
    out = tmp_path / "r.json"
    r = run(unsealed, capsys, "--json", str(out))
    assert r.code == 0, r.err
    t = r.out
    assert "step 1, mock/first, 8 records: FAIL (validity FAIL, test-retest PASS, bias audit PASS)" in t
    assert "step 2, mock/second, 8 records: PASS" in t
    assert "ICC(A,1) with the author 0.7100 [0.5100, 0.9100], lower limit needed 0.6; test-retest alpha 0.8300 [0.7300, 0.9300], " \
           "needed 0.8; grader minus author -0.2500 [-0.5000, 0.0000]; bias audit passed; scores grader 0: 1, 1: 2, 2: 2, 3: 3; " \
           "human 0: 2, 1: 2, 2: 2, 3: 2" in t
    # Unaltered 1, 2, 3 against 2, 2, 2: the rows and the residuals vary alike (mean squares 0.5), so ICC(A,1) is 0.
    part = t.split("step 2, mock/second", 1)[1]
    assert f"unaltered outputs (source natural), ICC(A,1) with the author: {DIMS[0]} 0.0000 [" in part
    assert "same score on 1 of 3" in part and "same score on 5 of 5" in part and "same score on 3 of 3" in part
    assert f"altered outputs (every other source), ICC(A,1) with the author: {DIMS[0]} 1.0000 [" in part
    assert t.count("(source natural)") == 1  # under the look of the grader of record alone
    assert "found only in docs/evidence/calibration/acceptance-look-step-1.json and " \
           "docs/evidence/calibration/acceptance-look-step-2.json: ICC(C,1) with its interval, the q of alpha, the raw " \
           "agreement of the passes and the figures per seed type" in t
    assert "0.8100 [0.5100, 0.9100]" in t and "bias audit failed" in t  # the second sub-dimension
    assert "same score on 7 of 8; second minus first 0.1250 [-0.1250, 0.3750]" in t and "never inter-rater" in t
    assert "record grader step 1, set when the workers ran; the grader of record is step 2, mock/second" in t
    judge = json.loads(out.read_text(encoding="utf-8"))["judge"]
    for d in DIMS:
        stat = judge["aggregates"]["gate"]["complete"]["exclusion"]["gate"]["per_subdimension"][d]
        assert judge["dimensions"][d]["icc_a1"]["ci_upper"] == stat["icc_a1"]["ci_upper"] is not None
        for who, counts in judge["dimensions"][d]["distribution"].items():
            assert sum(counts.values()) == judge["aggregates"]["gate"]["pairs_complete"], who
    assert t.split("== Judge results", 1)[1].count("upper limit ") == 2 and "scores on complete pairs grader 0:" in t
    for subset in ("all", "synthetic", "edge", "adversarial"):
        assert f"      {subset}, {DIMS[0]}" in t
    assert "sensitivity without defect epochs" in t and "reasoning modes " in t and "acceptance-look judge" not in t


def test_an_excluded_sub_dimension_is_marked_at_every_figure():
    claims = {DIMS[0]: {"kept": True, "reasons": []}, DIMS[1]: {"kept": False, "reasons": ["below 0.60"]}}
    assert lines.claim_mark(claims, DIMS[0]) == ""
    assert lines.claim_mark(claims, DIMS[1]) == " EXCLUDED FROM EVERY CLAIM (below 0.60)"


def test_the_printed_means_and_differences_of_an_excluded_sub_dimension_carry_the_mark(unsealed, capsys, tmp_path):  # noqa: F811
    out = tmp_path / "r.json"
    text = run(unsealed, capsys, "--json", str(out)).out
    claims = json.loads(out.read_text(encoding="utf-8"))["judge"]["aggregates"]["claims"]
    part = text.split("LLM means per worker", 1)[1].split("acceptance looks", 1)[0].splitlines()
    for d in DIMS:
        shown = [x for x in part if f", {d}" in x]
        assert shown
        assert all(("EXCLUDED FROM EVERY CLAIM" in x) == (not claims[d]["kept"]) for x in shown)
    assert not all(claims[d]["kept"] for d in DIMS)  # the made-up grades fail, so the mark is really tested


def evidence_of(u, **change):
    body = json.loads(json.dumps(u.evidence))
    body["grader"].update(change)
    return body


@pytest.mark.parametrize("change, why", [
    ({"step": 1}, "differ in: step"), ({"model": "mock/other"}, "differ in: model"), ({"prompt_sha256": "c" * 64}, "differ in: prompt"),
    ({"anchors_sha256": None}, "differ in: anchors"),
    ({"look": {"file": "docs/evidence/calibration/acceptance-look-step-2.json", "sha256": "0" * 64, "verdict": "PASS"}}, "by its SHA-256"),
    ({"look": None}, "by its SHA-256"),
])
def test_a_grader_that_its_look_does_not_match_is_refused(unsealed, capsys, change, why):  # noqa: F811
    commit_evidence(unsealed.env, evidence_of(unsealed, **change))
    r = run(unsealed, capsys)
    assert r.code == ur.EXIT_REFUSED and why in r.err and r.out == ""


def test_a_look_whose_rows_cannot_be_read_is_refused(unsealed, capsys):  # noqa: F811
    second = {k: v for k, v in LOOKS["acceptance-look-step-2.json"].items() if k != "rows"}
    looks = {**LOOKS, "acceptance-look-step-2.json": second}
    commit_evidence(unsealed.env, evidence_of(unsealed, **commit_looks(unsealed.env, looks, "A look without rows")))
    r = run(unsealed, capsys)
    assert r.code == ur.EXIT_REFUSED and r.out == "" and "the rows of " in r.err and "cannot be read (KeyError)" in r.err


def test_a_missing_look_of_an_earlier_grader_step_is_refused(unsealed, capsys):  # noqa: F811
    git(unsealed.env.repo, "rm", "-q", "docs/evidence/calibration/acceptance-look-step-1.json")
    git(unsealed.env.repo, "commit", "-q", "-m", "The failed look is gone", when=LATER)
    r = run(unsealed, capsys)
    assert r.code == ur.EXIT_REFUSED and r.out == ""
    assert "no acceptance look of grader step(s) 1 is committed under docs/evidence/calibration" in r.err


def test_a_failed_or_unreadable_look_is_refused(unsealed, capsys):  # noqa: F811
    failed = {**LOOKS, "acceptance-look-step-2.json": {**LOOKS["acceptance-look-step-2.json"],
                                                       "verdict": {"validity": "FAIL", "test_retest": "PASS", "bias_audit": "PASS", "overall": "FAIL"}}}
    commit_evidence(unsealed.env, evidence_of(unsealed, **commit_looks(unsealed.env, failed, "A failed look")))
    r = run(unsealed, capsys)
    assert r.code == ur.EXIT_REFUSED and "did not pass" in r.err
    path = unsealed.env.repo / "docs/evidence/calibration/acceptance-look-step-1.json"
    path.write_text("{}", encoding="utf-8")
    r = run(unsealed, capsys)
    assert r.code == ur.EXIT_REFUSED and "acceptance-look-step-1.json differs from the HEAD commit" in r.err


# --- The real public files --------------------------------------------------------------------------------------------------------

def test_the_committed_looks_agree_with_the_committed_grading_evidence():
    repo = Path(rr.__file__).resolve().parents[1]
    evidence = json.loads((repo / "docs/evidence/grading/grading-2026-11-21.json").read_text(encoding="utf-8"))
    block = lines.look_block(repo, evidence, rr.load_report_figures().committed_gap)
    assert [(x["step"], x["verdict"]["overall"]) for x in block["looks"]] == [(1, "FAIL"), (2, "PASS")]
    assert block["grader_step"]["step"] == 2 and block["grader_step"]["worker_header_step"] == 1 and len(block["intra_rater"]) == 1
    # Worked out apart from this code, from the committed rows of the grader of record's look.
    first, second = block["looks"]
    assert "by_source" not in first
    grounding = {k: v["faithfulness.narrative_grounding"] for k, v in second["by_source"].items()}
    assert (grounding["altered"]["exact"], grounding["altered"]["n"]) == (29, 32)
    assert (grounding["unaltered"]["exact"], grounding["unaltered"]["n"]) == (4, 8)
    for group, want in (("altered", (0.910, 0.822, 0.955)), ("unaltered", (0.495, -0.329, 0.877))):
        icc = grounding[group]["icc_a1"]
        assert tuple(round(icc[k], 3) for k in ("estimate", "ci_lower", "ci_upper")) == want, group


def test_the_two_known_limits_give_the_published_numbers_and_names():
    missed, weighted = ur.rr.load_registered_lines().REVIEW_LIMITS_TEXT
    assert "The four runs' own estimates add up to about 47 more among them; one rate for all runs, 6 of 220, gives about 45, " \
           "with a wide range of about 17 to 97." in missed
    # the pooled rate and its exact interval, over the 1,663 units not read again
    low, high = trials.clopper_pearson(6, 220)
    fixed = lines.MISSED_ERRORS
    assert (fixed["low"], fixed["pooled"], fixed["high"]) == tuple(round(1663 * p) for p in (low, 6 / 220, high))
    assert "of 2 of the 4 runs, Opus 5.5 and Sonnet 5, are below the 0.60" in weighted
    log = (Path(__file__).resolve().parents[1] / "DEVIATIONS.md").read_text(encoding="utf-8")
    row = "".join(x for x in log.splitlines() if x.startswith("| 2026-12-26 | Errors the review probably missed")
                  or "One common rate for all four runs gives 45" in x)
    numbers = lambda text: set(re.findall(r"\d+(?:,\d{3})*", text))
    assert numbers(missed.split(" (DEVIATIONS")[0]) <= numbers(row)
