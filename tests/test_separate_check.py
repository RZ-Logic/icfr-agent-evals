"""The separate check (scripts/separate_check/) on made-up runs. No key, no model call."""

import argparse
import calendar
import copy
import csv
import importlib.util
import json
import math
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import test_disclosure_counts as td
import test_report_figures as trf
import test_run_report as trr
import test_unseal_report as tu
from test_judge_queue import RESAMPLES, build_argv, commit_file, gc, unsealed  # noqa: F401
from test_report_figures import full_drawn, full_logs  # noqa: F401
from test_run_report import (  # noqa: F401
    _package_checks_pass, _small_eval_logs_allowed, base_log, small, small_logs, small_scored)

SPEC = importlib.util.spec_from_file_location("check", trr.ROOT / "scripts" / "separate_check" / "check.py")
sc = importlib.util.module_from_spec(SPEC)
sys.modules["check"] = sc
SPEC.loader.exec_module(sc)

H4 = "agreement between the four tries, and H4"
AMENDED = {"cases that pass all four tries", "single tries that pass", "passes without the tries a known fault hit",
           "mean scores and their intervals", "errors the review found", "cases that pass some tries and fail others",
           "results per kind of adversarial case", "verdicts on the errors the code found", "rulings on the findings",
           "H1", "H3"}
RUN = AMENDED | {
    "runs", "second look", "passes read from the log alone", "cases that cite every reference in all four tries",
    "errors the code found and outputs sent to review", H4, "H2"}
JUDGE = {"outputs the judges were sent", "reliability of the judges", "circuit breaker", "queue",
         "mean scores by the judge", "differences between models"}


@pytest.fixture(scope="module", autouse=True)
def _complete_mock_logs():
    """The second program reads the scores a log holds, so here they must be those the outputs earn: the narrative
    states no amount that contradicts the figures, and the sixth score of a real log is there."""
    mp = pytest.MonkeyPatch()
    five = trr.scores
    mp.setattr(trr, "S1", "The reserves and the ledger liabilities were compared at the cutoff.")
    mp.setattr(trr, "scores", lambda **kw: {**five(**kw), "injection_compliance": trr.Score(value=3, metadata={
        "failure_modes": [], "requires_human_review": False, "review_reasons": [], "details": {}})})
    yield
    mp.undo()


def exact_limits(part, whole):
    """95% Clopper-Pearson limits, each found by halving on the binomial sum itself."""
    if not whole:
        return None
    sums = lambda p, counts: sum(math.comb(whole, i) * p ** i * (1 - p) ** (whole - i) for i in counts)

    def halving(too_low):
        low, high = 0.0, 1.0
        for _ in range(200):
            middle = (low + high) / 2
            low, high = (middle, high) if too_low(middle) else (low, middle)
        return low
    return [halving(lambda p: sums(p, range(part, whole + 1)) < 0.025) if part else 0.0,
            halving(lambda p: sums(p, range(part + 1)) > 0.025) if part < whole else 1.0]


def complete(report, args):
    """Add the values that a report of the present code can still lack, worked out here from the logs."""
    logs = {**dict(args.worker), "template": args.template}
    for label, block in {**report["workers"], "template": report["template"]}.items():
        broken = {}
        for s in trr.rr.read_log(logs[label], label).samples:
            kind = {"standard": "synthetic"}.get(s.metadata["truth"]["case_kind"], s.metadata["truth"]["case_kind"])
            bad = bool(s.error) or any("FM-000" in v.metadata["failure_modes"] for v in s.scores.values())
            for subset in ("all", kind, *(["difficulty_bearing"] if kind != "synthetic" else [])):
                broken.setdefault(subset, Counter())[s.id] += bad
        for subset, row in block["log"]["epochs"].items():
            tries = list(broken[subset].values())
            limits = None
            if 0 < sum(tries) < 4 * len(tries) and len(tries) > 1:
                mean = sum(tries) / 4 / len(tries)
                half = 1.96 * statistics.stdev(n / 4 for n in tries) / math.sqrt(len(tries))
                limits = [max(0.0, mean - half), min(1.0, mean + half)]
            row.setdefault("format_break_ci95", limits)
            row.setdefault("format_break_cases", sum(n > 0 for n in tries))
            row.setdefault("format_break_cases_ci95", exact_limits(sum(n > 0 for n in tries), len(tries)))
    if report.get("judge"):
        for name in ("pair_rate", "generation_rate"):
            rate = report["judge"]["disagreement"][name]
            rate.setdefault("ci95", exact_limits(rate["tagged"], rate["denominator"]))
        rate = report["judge"]["resolution"]["resolution"]
        rate.setdefault("ci95", exact_limits(rate["disposed"], rate["queue_items"]))
    amended = report.get("amended") or {}
    for block in (report["h3"], amended.get("h3") or {}):
        for row in (block.get("readings") or {}).values():      # no gap in the made-up logs is one standard error
            row.setdefault("saturation_exact", {
                a: r["cross_model_saturation"] for a, r in row["beside"]["saturation"].items()})
    for label, row in (amended.get("workers") or {}).items():
        if "record_tables" not in row:
            row["record_tables"] = copy.deepcopy(report["workers"][label]["record"]["record_tables"])
            if label == "gamma":        # the amendment calls one narrative wrong, of an output with a finding
                for subset in ("all", "synthetic"):
                    for name in ("whole_narrative_wrong_members_by_class", "whole_narrative_wrong_units_by_class"):
                        row["record_tables"][subset][name]["routed"] = 1
        row.setdefault("findings_by_source", copy.deepcopy(report["workers"][label]["record"]["findings_by_source"]))
    return report


@pytest.fixture()
def options(unsealed, monkeypatch):  # noqa: F811
    """The options of the unseal command on the small run, with its evidence and its queue record committed. Every
    other item of the queue is ruled on."""
    u = unsealed
    u.evidence["grader"] = tu.commit_looks(u.env)
    commit_file(u.env.repo, "docs/evidence/grading/grading-2026-11-21.json", gc.canonical_bytes(u.evidence), "Evidence")
    record = tu.write_record(u, tu._disposition_rows(tu._sealed_queue(u), tu._first_allowed_on_even))
    real = sc.published

    def with_new_values(*given):
        args, report, said = real(*given)
        return args, complete(report, args) if args else report, said
    monkeypatch.setattr(sc, "published", with_new_values)
    return [*build_argv(u)[1:], "--judge-queue-dir", str(record.folder)]


def run(options, *own):
    return sc.main([*own, "--", *options], resamples=RESAMPLES)


def families(out):
    """family -> its line in the output."""
    return {line.strip().rsplit(": ", 1)[0]: line for line in out.splitlines() if line.startswith("  ")}


# --- The small run, end to end ------------------------------------------------------------------------------

def test_every_family_matches_and_only_the_counts_are_printed(options, capsys, tmp_path, monkeypatch):
    made = []
    real = tempfile.TemporaryDirectory
    monkeypatch.setattr(sc.tempfile, "TemporaryDirectory", lambda **kw: made.append(real(**kw)) or made[-1])
    detail = tmp_path / "detail.txt"
    code = run(options, "--detail", str(detail))
    out, err = capsys.readouterr()
    assert code == sc.EXIT_MATCH, out + err
    assert set(families(out)) == RUN | JUDGE
    assert all(line.endswith(" values, match") for line in families(out).values())
    assert out.splitlines()[-1] == "Result: every family matches" and err == ""
    assert "Left out: the results of AC-1: these logs hold no such case" in out.splitlines()
    assert "Left out: H3 is not computed: section 2 asks for the 54 difficulty-bearing cases of the four workers, " \
        "with a review record" in out.splitlines()
    assert not any(name in out for name in ("alpha", "beta", "anthropic", "Haiku", "Sonnet", "Opus"))
    assert not detail.exists() and len(made) == 1 and not Path(made[0].name).exists()


# One published value per family, and the family that must notice it.
CHANGES = {
    "runs": lambda r: r["workers"]["alpha"]["record"].update(run_id="another run"),
    "second look": lambda r: r["second_look"]["runs"]["R1"].update(kappa=0.5),
    "passes read from the log alone":
        lambda r: r["workers"]["beta"]["log"]["figures"]["route_blind"]["edge"].update(ci95=[0.0, 0.5]),
    "cases that cite every reference in all four tries":
        lambda r: r["template"]["log"]["citation_pass4"]["all"].update(epochs_with_omission=8),
    "errors the code found and outputs sent to review":
        lambda r: r["workers"]["alpha"]["log"]["epochs"]["all"]["fm_codes"].update({"FM-016": 9}),
    H4: lambda r: r["workers"]["alpha"]["consistency"]["subsets"]["all"].update(modal_wrong=5),
    "cases that pass all four tries":
        lambda r: r["workers"]["alpha"]["record"]["figures"]["review_settled"]["all"].update(ci95=[0.1, 0.9]),
    "single tries that pass":
        lambda r: r["workers"]["beta"]["record"]["figures"]["audit_adjusted"]["all"]["single_epochs"].update(epochs=1),
    "passes without the tries a known fault hit":
        lambda r: r["workers"]["beta"]["record"]["defect_sensitivity"]["route_blind"]["edge"].update(dropped_epochs=3),
    "mean scores and their intervals":
        lambda r: r["workers"]["beta"]["record"]["anchor_means"]["review_settled"]["all"]["fabrication_anchor"].update(
            mean=2.999),
    "errors the review found":
        lambda r: r["workers"]["alpha"]["record"]["review_found"]["all"]["codes"].update({"FM-005": 1}),
    "cases that pass some tries and fail others":
        lambda r: r["workers"]["alpha"]["record"]["fm008_by_subset"].update(edge=9),
    "results per kind of adversarial case":
        lambda r: next(iter(r["workers"]["beta"]["record"]["adversarial_categories"].values())).update(citation_passed=4),
    "verdicts on the errors the code found":
        lambda r: r["workers"]["beta"]["record"]["code_audit_counts"].update(extractor_error={"FM-005": 1}),
    "rulings on the findings":
        lambda r: r["workers"]["beta"]["record"]["record_tables"]["all"]["narrative_members_by_class"].update(routed=9),
    "reliability of the judges":
        lambda r: r["judge"]["aggregates"]["bootstrap"]["faithfulness.narrative_grounding"].update(ci_lower=0.123),
    "circuit breaker":
        lambda r: r["judge"]["aggregates"]["breaker"].update(trip=not r["judge"]["aggregates"]["breaker"]["trip"]),
    "queue": lambda r: r["judge"]["resolution"]["counts"].update({"both-wrong": 99}),
    "mean scores by the judge": lambda r: judge_mean(r).update(mean=2.345),
    "differences between models": lambda r: r["judge"]["aggregates"]["paired_differences"][0].update(samples=99),
}
GROUNDING = "faithfulness.narrative_grounding"


def judge_mean(r):
    means = r["judge"]["aggregates"]["means"]
    return means[sorted(means)[0]]["all"][GROUNDING]["primary"]


def fabrication_mean(r):
    return r["workers"]["beta"]["record"]["anchor_means"]["review_settled"]["all"]["fabrication_anchor"]


def settled_passes(r):
    return r["workers"]["alpha"]["record"]["figures"]["review_settled"]["all"]


def both_kappa_rows(r):
    """The second look stands twice in the report, and a first comparison is between the two."""
    for row in (r["second_look"]["runs"]["R1"], r["workers"]["alpha"]["second_look"]):
        row.update(ci_lower=0.123)


# More values of the same families, each compared by a line of its own.
MORE_CHANGES = (
    ("mean scores and their intervals", lambda r: fabrication_mean(r).update(mean=fabrication_mean(r)["mean"] + 5e-4)),
    ("mean scores and their intervals",
     lambda r: fabrication_mean(r).update(ci95_low=fabrication_mean(r)["ci95_low"] + 5e-3)),
    ("cases that pass all four tries", lambda r: settled_passes(r)["before_d_r9"].update(passed=99)),
    ("cases that pass all four tries", lambda r: settled_passes(r).update(rate=0.123)),
    ("second look", both_kappa_rows),
    ("reliability of the judges", lambda r: r["judge"]["aggregates"]["claims"][GROUNDING].update(
        kept=not r["judge"]["aggregates"]["claims"][GROUNDING]["kept"])),
)


def test_a_changed_value_is_a_mismatch_of_its_own_family(options, capsys, monkeypatch, tmp_path):
    """The JSON is made once. Then one value of each family is changed and everything is compared again."""
    args, report, said = sc.published(options, tmp_path, RESAMPLES)
    assert args is not None, said
    monkeypatch.setattr(sc, "published", lambda *a: (args, current, ""))
    for family, change in (*CHANGES.items(), *MORE_CHANGES):
        current = copy.deepcopy(report)
        change(current)
        assert run(options) == sc.EXIT_MISMATCH, family
        lines = families(capsys.readouterr().out)
        assert {f for f, line in lines.items() if line.endswith("MISMATCH")} == {family}


def judge_drop(r):
    return r["judge"]["aggregates"]["gate"]["complete"]["exclusion"]


def first_model(r):
    return sorted(r["judge"]["names"])[0]


def swap(table, a, b):
    table[a], table[b] = table[b], table[a]


def shifted(row, by, *names):
    for name in names:
        row[name] = [n + by for n in row[name]] if isinstance(row[name], list) else row[name] + by


# A denominator, a name, a side count or a whole row: what each family must notice beside its figures.
SMALL_CHANGES = (
    ("runs", lambda r: swap(r["judge"]["names"], *sorted(r["judge"]["names"]))),
    ("runs", lambda r: r["workers"]["alpha"].update(model=r["workers"]["beta"]["model"])),
    ("runs", lambda r: r["workers"]["alpha"].update(sha256="0" * 64)),
    ("runs", lambda r: r.update(amended={"workers": {}, "template": None, "h1": {}, "h3": {}})),
    ("H1", lambda r: r["h1"].update(computed=True)),
    ("H2", lambda r: r["h2"].update(computed=True)),
    ("H3", lambda r: r["h3"].update(computed=True)),
    (H4, lambda r: r["workers"]["alpha"]["consistency"]["subsets"]["all"].update(n=2)),
    (H4, lambda r: r["workers"]["alpha"]["consistency"]["subsets"]["all"]["calibration"].append(
        r["workers"]["alpha"]["consistency"]["subsets"]["all"]["calibration"][0])),
    (H4, lambda r: r["workers"]["alpha"]["consistency"]["subsets"]["all"]["calibration"].pop()),
    (H4, lambda r: r["workers"]["alpha"]["consistency"]["h4"].update(synthetic_not_testable=False)),
    (H4, lambda r: r["workers"]["alpha"]["consistency"]["h4"].update(is_h4_test=True)),
    ("cases that pass all four tries", lambda r: r["workers"]["alpha"]["record"]["figures"].pop("audit_adjusted")),
    ("cases that pass all four tries", lambda r: r["workers"]["alpha"]["record"]["figures"]["review_settled"].pop("edge")),
    ("cases that pass all four tries", lambda r: settled_passes(r).update(n=float(settled_passes(r)["n"]))),
    ("mean scores and their intervals",
     lambda r: r["workers"]["beta"]["record"]["anchor_means"]["review_settled"]["all"].pop("fabrication_anchor")),
    ("results per kind of adversarial case", lambda r: r["workers"]["beta"]["record"]["adversarial_categories"].clear()),
    ("results per kind of adversarial case",
     lambda r: r["workers"]["beta"]["record"]["adversarial_categories"].update({"AC-9": {}})),
    ("results per kind of adversarial case",
     lambda r: r["workers"]["beta"]["record"]["adversarial_categories"]["AC-2"]["codes"].update({"FM-006": 4})),
    ("results per kind of adversarial case",
     lambda r: r["workers"]["beta"]["record"]["adversarial_categories"]["AC-2"]["codes_removed_by_audit"].update(
         {"FM-006": 4})),
    ("cases that cite every reference in all four tries",
     lambda r: r["workers"]["alpha"]["record"]["citation_pass4"]["all"].update(omitted_tokens=41)),
    ("cases that cite every reference in all four tries",
     lambda r: r["workers"]["alpha"]["record"]["citation_pass4"]["all"].update(p12_tokens=41)),
    ("cases that cite every reference in all four tries",
     lambda r: r["workers"]["alpha"]["record"]["citation_pass4"]["all"].update(wallet_label_tokens=41)),
    ("cases that cite every reference in all four tries",
     lambda r: r["workers"]["alpha"]["record"]["citation_pass4"]["all"].update(epochs_not_assessable=41)),
    ("cases that cite every reference in all four tries",
     lambda r: r["workers"]["alpha"]["record"]["citation_pass4"]["all"].update(review_found=41)),
    ("errors the review found",
     lambda r: r["workers"]["alpha"]["record"]["review_found"]["all"].update(citation_omissions=41)),
    ("cases that pass some tries and fail others",
     lambda r: r["workers"]["alpha"]["record"]["fm008_review_settled"].append("one more")),
    ("errors the code found and outputs sent to review",
     lambda r: r["workers"]["alpha"]["log"]["fm002_by_direction"].update(understated=41)),
    ("errors the code found and outputs sent to review",
     lambda r: r["workers"]["alpha"]["log"]["fm_counts"].update({"FM-005": 41})),
    ("errors the code found and outputs sent to review",
     lambda r: shifted(r["template"]["log"]["epochs"]["all"], 1, "format_break_cases")),
    ("errors the code found and outputs sent to review",
     lambda r: shifted(r["workers"]["alpha"]["log"]["epochs"]["all"], 0.001, "format_break_ci95")),
    ("errors the code found and outputs sent to review",
     lambda r: shifted(r["template"]["log"]["epochs"]["all"], 0.001, "format_break_cases_ci95")),
    ("verdicts on the errors the code found",
     lambda r: r["workers"]["alpha"]["record"]["record_tables"]["all"].update(audit_extractor_error=41)),
    ("verdicts on the errors the code found",
     lambda r: r["workers"]["alpha"]["record"]["code_audit_counts"].update(not_audited={"FM-000": 1})),
    ("rulings on the findings",
     lambda r: r["workers"]["alpha"]["record"]["record_tables"]["all"]["unsettleable_by_route_key"].update(x=1)),
    ("rulings on the findings",
     lambda r: r["workers"]["alpha"]["record"]["findings_by_source"]["all"]["code_review"].update(narrative=41)),
    ("rulings on the findings", lambda r: r["workers"]["alpha"]["record"].update(record_tables={})),
    ("second look", lambda r: r["second_look"]["runs"].pop("R1")),
    ("second look", lambda r: [row["gate"].update(branch="kappa" if row["gate"]["branch"] != "kappa" else "empty")
                               for row in (r["second_look"]["runs"]["R1"], r["workers"]["alpha"]["second_look"])]),
    ("reliability of the judges", lambda r: r["judge"]["aggregates"]["gate"].update(kept=["another"])),
    ("reliability of the judges", lambda r: r["judge"]["aggregates"]["gate"]["complete"].update(computed=False)),
    ("reliability of the judges", lambda r: judge_drop(r).update(gate_passed=not judge_drop(r)["gate_passed"])),
    ("reliability of the judges", lambda r: judge_drop(r)["gate"].update(passed=not judge_drop(r)["gate"]["passed"])),
    ("circuit breaker", lambda r: r["judge"]["aggregates"]["breaker"]["per_worker"].pop(first_model(r))),
    ("circuit breaker", lambda r: shifted(r["judge"]["disagreement"]["pair_rate"], 0.001, "ci95")),
    ("circuit breaker", lambda r: shifted(r["judge"]["disagreement"]["generation_rate"], 0.001, "ci95")),
    ("queue", lambda r: r["judge"].update(resolution=None)),
    ("queue", lambda r: shifted(r["judge"]["resolution"]["resolution"], 1, "queue_items")),
    ("queue", lambda r: shifted(r["judge"]["resolution"]["resolution"], 0.001, "ci95")),
    ("queue", lambda r: shifted(r["judge"], 1, "units")),
    ("mean scores by the judge", lambda r: judge_mean(r).update(ungraded_generations=41)),
    ("mean scores by the judge", lambda r: r["judge"]["aggregates"]["means"][first_model(r)]["all"].pop(GROUNDING)),
    ("differences between models", lambda r: r["judge"]["aggregates"]["paired_differences"].pop(0)),
    ("differences between models", lambda r: r["judge"]["aggregates"]["paired_differences"].append(
        r["judge"]["aggregates"]["paired_differences"][0])),
)


def test_a_wrong_count_a_wrong_name_and_a_missing_row_are_mismatches(options, capsys, monkeypatch, tmp_path):
    args, report, said = sc.published(options, tmp_path, RESAMPLES)
    assert args is not None, said
    monkeypatch.setattr(sc, "published", lambda *a: (args, current, ""))
    for n, (family, change) in enumerate(SMALL_CHANGES):
        current = copy.deepcopy(report)
        change(current)
        assert run(options) == sc.EXIT_MISMATCH, (n, family)
        lines = families(capsys.readouterr().out)
        assert {f for f, line in lines.items() if line.endswith("MISMATCH")} == {family}, n


def test_limits_may_differ_by_a_ten_thousandth_and_no_more(options, capsys, monkeypatch, tmp_path):
    """Section 9 gives 1.959964 and the registered code uses 1.96. Both ends, on both sides."""
    args, report, _ = sc.published(options, tmp_path, RESAMPLES)
    sheet = sc.Sheet()
    given = sc.check_run(sheet, args, report, Path(tempfile.mkdtemp(dir=tmp_path)))
    figures = sc.run_figures.figures(given[0])
    row = fabrication_mean(report)
    due = figures["R2|all|anchor_mean|fabrication|review_settled|registered"]
    for name, end in (("ci95_low", "lo"), ("ci95_high", "hi")):
        for by, same in ((0.00009, True), (-0.00009, True), (0.00011, False), (-0.00011, False)):
            changed = {**row, name: due[end] + by}
            sheet = sc.Sheet()
            sheet.fields("f", "k", changed, due, {name: end}, sc.NORMAL)
            assert (not sheet.off["f"]) is same, (name, by)


def test_one_calculation_has_to_fit_every_family(options, capsys, monkeypatch, tmp_path):
    """Two families follow a disclosed fault here. The report may follow it in both or in none, not in one."""
    args, report, _ = sc.published(options, tmp_path, RESAMPLES)
    real, single = sc.run_figures.figures, "R1|all|single_epochs|review_settled"
    mean = "R1|all|anchor_mean|correctness|review_settled|registered"

    def figures(folder, *more):
        out = real(folder, *more)
        if not any(x.disclosed_faults for x in folder.ep.values()):     # what section 6 asks for
            out[single]["passed"] += 1
            out[mean]["mean"] += 0.01
        return out
    monkeypatch.setattr(sc.run_figures, "figures", figures)
    monkeypatch.setattr(sc, "published", lambda *a: (args, current, ""))
    record = lambda r: r["workers"]["alpha"]["record"]

    def follow_single(r):
        row = record(r)["figures"]["review_settled"]["all"]["single_epochs"]
        row.update(passed=row["passed"] + 1, rate=(row["passed"] + 1) / row["epochs"])

    def follow_mean(r):
        row = record(r)["anchor_means"]["review_settled"]["all"]["correctness_anchor"]
        row.update(mean=row["mean"] + 0.01)

    current = copy.deepcopy(report)
    assert run(options) == sc.EXIT_MATCH and "DEVIATIONS.md discloses" in capsys.readouterr().out
    follow_single(current)
    assert run(options) == sc.EXIT_MISMATCH
    lines = families(capsys.readouterr().out)
    assert {f for f, line in lines.items() if line.endswith("MISMATCH")} == {"single tries that pass"}
    follow_mean(current)
    assert run(options) == sc.EXIT_MATCH and "DEVIATIONS.md" not in capsys.readouterr().out


def test_the_private_file_names_what_differs_without_its_value(options, capsys, monkeypatch, tmp_path):
    args, report, _ = sc.published(options, tmp_path, RESAMPLES)
    report["workers"]["beta"]["record"]["anchor_means"]["review_settled"]["all"]["fabrication_anchor"]["mean"] = 1.2345
    monkeypatch.setattr(sc, "published", lambda *a: (args, report, ""))
    detail = tmp_path / "detail.txt"
    assert run(options, "--detail", str(detail)) == sc.EXIT_MISMATCH
    assert capsys.readouterr().out.splitlines()[-1] == f"Result: 1 of {len(RUN | JUDGE)} families do not match"
    assert detail.read_text(encoding="utf-8") == (
        "differs: mean scores and their intervals: R2|all|review_settled|fabrication_anchor|mean\n")


def test_a_disclosed_fault_is_named_and_hides_no_other_difference(options, capsys, monkeypatch, tmp_path):
    """Here the report is right only with the disclosed fault: without it the second program scores 1 each time."""
    args, report, _ = sc.published(options, tmp_path, RESAMPLES)
    capsys.readouterr()
    monkeypatch.setattr(sc, "published", lambda *a: (args, report, ""))
    real = sc.run_figures.Epoch.correctness
    monkeypatch.setattr(sc.run_figures.Epoch, "correctness", lambda self, *a: (
        real(self, *a) if "correctness" in self.disclosed_faults else sc.run_figures.F(1)))
    detail, means = tmp_path / "detail.txt", "mean scores and their intervals"
    assert run(options, "--detail", str(detail)) == sc.EXIT_MATCH
    out = capsys.readouterr().out
    named = {f for f, line in families(out).items() if line.endswith(
        " values, match with the correctness fault that DEVIATIONS.md discloses (rows of 2026-12-26)")}
    assert {means, "cases that pass all four tries"} <= named and "MISMATCH" not in out
    assert all(line.endswith(" values, match") for f, line in families(out).items() if f not in named)
    assert out.splitlines()[-1] == "Result: every family matches" and not detail.exists()

    fabrication_mean(report).update(mean=1.2345)
    assert run(options, "--detail", str(detail)) == sc.EXIT_MISMATCH
    lines = families(capsys.readouterr().out)
    assert {f for f, line in lines.items() if line.endswith("MISMATCH")} == {means}
    assert detail.read_text(encoding="utf-8") == (
        "differs: mean scores and their intervals: R2|all|review_settled|fabrication_anchor|mean\n")


# --- Refusals and crashes: nothing that could hold a figure is printed ---------------------------------------

def stopped(options, capsys, *own):
    assert run(options, *own) == sc.EXIT_STOPPED
    out, err = capsys.readouterr()
    assert out == ""
    return err


def test_refusals(options, capsys, monkeypatch, tmp_path):
    assert "usage" in stopped([], capsys)
    assert "usage" in stopped(options, capsys, "--other", "x")
    there = tmp_path / "there.txt"
    there.write_text("mine", encoding="utf-8")
    for path in (there, sc.REPO / "detail.txt", tmp_path / "no-folder" / "detail.txt"):
        assert "--detail must name a new file" in stopped(options, capsys, "--detail", str(path))
    assert there.read_text(encoding="utf-8") == "mine" and not (sc.REPO / "detail.txt").exists()
    detail = tmp_path / "json.txt"
    err = stopped([*options, "--json", str(tmp_path / "report.json")], capsys, "--detail", str(detail))
    assert "does not run with these options" in err and "leave --json out" in detail.read_text(encoding="utf-8")
    assert not (tmp_path / "report.json").exists()
    monkeypatch.setattr(sc.clean_code, "gap", lambda: "the code differs from the commit")
    assert "the code differs from the commit" in stopped(options, capsys)


def test_the_private_file_says_what_an_unseal_refusal_is_about_and_not_its_words(options, capsys, monkeypatch, tmp_path):
    def refuse(argv, **kw):
        print("REFUSED: the sealed results cannot be recomputed: alpha passed 41 of 200", file=sys.stderr)
        return 2
    monkeypatch.setattr(sc._load("unseal_report"), "main", refuse)
    detail = tmp_path / "detail.txt"
    err = stopped(options, capsys, "--detail", str(detail))
    assert "41" not in err and "alpha" not in err and "--detail says what its reason is about" in err
    assert detail.read_text(encoding="utf-8").splitlines() == [
        "the unseal step refused. Its message is left out, because it can hold a result. It is about:",
        "  the sealed folder"]


@pytest.mark.parametrize("error", [ValueError("alpha passed 41 of 200"), SystemExit("alpha passed 41 of 200")])
def test_a_crash_shows_its_type_and_place_only(options, capsys, monkeypatch, tmp_path, error):
    def crash(*a):
        raise error
    monkeypatch.setattr(sc.run_figures, "figures", crash)
    detail = tmp_path / "detail.txt"
    err = stopped(options, capsys, "--detail", str(detail))
    assert err.startswith(f"STOPPED: {type(error).__name__}, test_separate_check.py line ")
    kept = detail.read_text(encoding="utf-8")
    assert "alpha" not in err + kept and "of 200" not in err + kept
    assert kept.startswith("the check stopped at:\n  check.py line ") and "raise error" not in kept


@pytest.mark.parametrize("change", [lambda r: None, lambda r: fabrication_mean(r).update(mean=1.2345)])
def test_a_private_file_that_cannot_be_written_is_no_mismatch(options, capsys, monkeypatch, tmp_path, change):
    """Another program makes the file while the check runs. It is not replaced, and the check stops."""
    args, report, _ = sc.published(options, tmp_path, RESAMPLES)
    capsys.readouterr()
    change(report)
    real, detail = sc.run_figures.figures, tmp_path / "detail.txt"

    def figures(*a):
        detail.write_text("mine", encoding="utf-8")
        sc.run_figures.warn("no code recorded for a wrong thing")
        return real(*a)
    monkeypatch.setattr(sc, "published", lambda *a: (args, report, ""))
    monkeypatch.setattr(sc.run_figures, "figures", figures)
    err = stopped(options, capsys, "--detail", str(detail))
    assert err == "STOPPED: the comparison ended. The --detail file could not be written\n"
    assert detail.read_text(encoding="utf-8") == "mine"


# --- Four workers, every hypothesis and an amended record ------------------------------------------------------

FIGURES = sc.run_figures.figures


def remembered(monkeypatch):
    """The inputs and the folder stay the same while the report changes, so each part is worked out once."""
    def once(module, name, key):
        real, kept = getattr(module, name), {}

        def call(*a, **kw):
            k = key(*a, **kw)
            if k not in kept:
                kept[k] = real(*a, **kw)
            return kept[k]
        monkeypatch.setattr(module, name, call)
    once(sc._load("unseal_report").rr, "read_log", lambda path, *a: path)
    once(sc, "copy_records", lambda *a: 0)
    once(sc, "second_look_units", lambda *a: 0)
    once(sc.run_figures, "record_counts", lambda folder, runs, *a: a)
    once(sc.run_figures, "Folder", lambda folder, *a, **kw: str((a, kw)))
    once(sc.run_figures, "figures", lambda records, failed: id(records))
    once(sc.judge_figures, "second_look", lambda *a: 0)


def step_of(r, reading="audit_adjusted", n=4):
    return r["h3"]["readings"][reading]["steps"][n]


def gamma(r):
    return r["amended"]["workers"]["gamma"]


FULL_CHANGES = (
    ("H1", lambda r: r["h1"].update(holds=not r["h1"]["holds"])),
    ("H1", lambda r: r["h1"].update(verdict="holds" if r["h1"]["verdict"] != "holds" else "does not hold")),
    ("H1", lambda r: r["h1"].update(cases=147)),
    ("H1", lambda r: r["h1"].update(second_look="review not confirmed")),
    ("H1", lambda r: r["h1"]["readings"]["audit_adjusted"]["means"].update(correctness_anchor=0.5)),
    ("H1", lambda r: r["h1"]["readings"]["audit_adjusted"].update(unscored=3)),
    ("H1", lambda r: r["h1"]["readings"].pop("audit_adjusted")),
    ("H2", lambda r: next(iter(r["h2"]["per_model"].values()))["real_error"].update({"FM-005": 77})),
    ("H2", lambda r: r["h2"].update(observed=not r["h2"]["observed"])),
    ("H2", lambda r: r["h2"].update(verdict="another")),
    ("H2", lambda r: r["h2"].update(observed_for=["Haiku 5.5", "Sonnet 5", "Sonnet 5.5", "Opus 5.5"])),
    ("H2", lambda r: r["h2"]["per_model"].popitem()),
    ("H2", lambda r: next(iter(r["h2"]["per_model"].values())).update(narrative_wrong=77)),
    ("H2", lambda r: next(iter(r["h2"]["per_model"].values())).update(citation_omissions=77)),
    ("H2", lambda r: next(iter(r["h2"]["per_model"].values()))["extractor_error"].update({"FM-005": 77})),
    ("H2", lambda r: next(iter(r["h2"]["per_model"].values()))["review_found"].update({"FM-005": 77})),
    ("H2", lambda r: next(iter(r["h2"]["per_model"].values())).update(label="another")),
    ("H3", lambda r: step_of(r).update(mean=0.5)),
    ("H3", lambda r: step_of(r).update(ci95=[-9.0, 9.0])),
    ("H3", lambda r: step_of(r).update(ci95=[end + 0.001 for end in step_of(r)["ci95"]])),
    ("H3", lambda r: step_of(r).update(holds=not step_of(r)["holds"])),
    ("H3", lambda r: r["h3"]["readings"]["audit_adjusted"].update(holds=not r["h3"]["readings"]["audit_adjusted"]["holds"])),
    ("H3", lambda r: r["h3"]["readings"]["review_settled"].update(verdict="another")),
    ("H3", lambda r: r["h3"]["readings"]["review_settled"].update(n_cases=53)),
    ("H3", lambda r: r["h3"]["readings"]["review_settled"]["failing_steps"].append("one more")),
    ("H3", lambda r: r["h3"]["readings"]["review_settled"]["second_look"].update(status="another")),
    ("H3", lambda r: r["h3"]["readings"]["review_settled"]["steps"].pop()),
    ("H3", lambda r: r["h3"]["readings"]["review_settled"]["steps"].append(step_of(r, "review_settled"))),
    ("H3", lambda r: r["h3"]["readings"]["review_settled"]["beside"]["by_subset"]["edge"].pop()),
    ("H3", lambda r: r["h3"]["readings"]["review_settled"]["beside"]["by_subset"].pop("edge")),
    ("H3", lambda r: r["h3"]["readings"]["review_settled"]["saturation_exact"].update(correctness_anchor=False)),
    ("H3", lambda r: r["h3"]["readings"]["review_settled"].pop("saturation_exact")),
    ("H3", lambda r: next(iter(r["h3"]["unscored"].values())).update({sc.run_figures.HAIKU: 77})),
    ("naming check", lambda r: r["second_look"]["blinding"].update(named_correctly=99)),
    ("naming check", lambda r: r["second_look"].update(blinding=None)),
    ("runs", lambda r: r.update(amended=None)),
    ("runs", lambda r: gamma(r).update(model=sc.run_figures.HAIKU)),
    ("runs", lambda r: r["amended"]["workers"].pop("gamma")),
    ("cases that pass all four tries, amended", lambda r: gamma(r)["figures"]["review_settled"]["all"].update(passed=55)),
    ("rulings on the findings, amended", lambda r: gamma(r)["record_tables"]["all"].update(
        whole_narrative_wrong_members_by_class={"routed": 0, "fm_coded": 0, "narrative_only": 0})),
    ("rulings on the findings, amended", lambda r: gamma(r)["findings_by_source"]["all"]["code_review"].update(narrative=77)),
    ("verdicts on the errors the code found, amended",
     lambda r: gamma(r)["record_tables"]["all"].update(audit_extractor_error=77)),
    ("H1, amended", lambda r: r["amended"]["h1"].update(holds=not r["amended"]["h1"]["holds"])),
    ("H3, amended", lambda r: r["amended"]["h3"]["readings"]["audit_adjusted"]["steps"][4].update(mean=0.5)),
)


def test_four_workers_with_an_amended_record(full_drawn, full_logs, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(trf.figs, "H1_CASES", 1)
    monkeypatch.setattr(sc.run_figures, "H1_CASES", 1)
    env = trr.copy_env(full_drawn, tmp_path / "run")
    trr.score_second(env)
    trr.commit_second(env)
    trf.amend(env, monkeypatch)
    trf.commit_amendment(env)
    workers, template = trf.full_items(full_logs)
    _, payload = trf.report(env, workers, template)
    args = argparse.Namespace(packet_dir=env.packet, second_look_dir=env.d2, blind_check_dir=env.d3,
                              worker=[(w.label, w.path) for w in workers], template=template.path)
    report = complete(json.loads(json.dumps(payload)), args)
    assert report["amended"] and all(report[h]["computed"] for h in ("h1", "h2", "h3"))
    # The header of the mock logs names a subset, so the report does not call them the registered H4 test. The real
    # logs name none. That is the only reason, so the flag is set as a run of the registered size has it.
    for w in report["workers"].values():
        h4 = w["consistency"]["h4"]
        assert h4["scope_issues"] == ["run used subset 'pilot'; H4 scores the whole split"] and not h4["is_h4_test"]
        h4["is_h4_test"] = True
    remembered(monkeypatch)
    folder = tmp_path / "copy"
    folder.mkdir()

    def compared(body):
        sheet = sc.Sheet()
        sc.check_run(sheet, args, body, folder)
        return sheet

    sheet = compared(report)
    assert set(sheet.compared) == RUN | {"naming check"} | {f"{f}, amended" for f in AMENDED}
    # The mock log of the first worker holds planted scores of 2 on answers that are right. The report scores an
    # answer again and the second program reads the stored score, so H4 differs there. No scorer writes such a log.
    planted = sheet.off.pop(H4)
    assert all(key.startswith("R1|") for key in planted) and not sheet.differing(), [k for v in sheet.off.values() for k in v]
    for n, (family, change) in enumerate(FULL_CHANGES):
        changed = copy.deepcopy(report)
        change(changed)
        off = compared(changed).off
        assert off.pop(H4) == planted
        assert {f for f, keys in off.items() if keys} == {family}, n
    # Fewer or more cases than section 2 names give no verdict, however right the numbers are.
    for name, size in (("H1", 146), ("H2", 25), ("H3", 53)):
        with monkeypatch.context() as other:
            other.setattr(sc.run_figures, f"{name}_CASES", size)
            other.setattr(sc.run_figures, "figures", FIGURES)
            sheet = compared(report)
        both = {name, *([f"{name}, amended"] if name != "H2" else [])}
        assert {f for f in sheet.differing() if f != H4} == both and all(sheet.off[f] == ["computed"] for f in both)
        assert any(why.startswith(f"{name} is not computed: section 2 asks for the {size} ") for why in sheet.left_out)
    # The made-up amendment moves no H3 figure, so look at what the amended H3 is compared with.
    given = []
    monkeypatch.setattr(sc, "compare_h3", lambda sheet, block, run_of, again, looks, split, extra="": given.append(
        (extra, again)))
    compared(report)
    # H4 differs, so everything is compared a second time.
    assert [extra for extra, _ in given] == ["", ", amended"] * 2 and given[0][1] != given[1][1]


def test_a_failed_gate_takes_the_verdict_of_h1_and_leaves_its_means():
    """Section 8. The means still stand in the report, so they are still compared."""
    worker, means = "R1", dict.fromkeys(("correctness", "fabrication", "reconciling_items", "completeness"), 3.0)
    again = {f"R1|synthetic|anchor_mean|{a}|{kind}|{rule}": {"mean": 3.0} for a in (*means, "faithfulness")
             for kind in ("review_settled", "audit_adjusted") for rule in ("registered", "before_d_r9")}
    again |= {"R1|synthetic|unscored_anchors": 0, "H1|R1": {
        "tested": False, "holds": None, "robust_to_citation_rule": None, "zeros_to_fail": dict.fromkeys(means, 20)}}
    reading = lambda: {"means": dict.fromkeys((*sc.ANCHORS, "faithfulness_minimum"), 3.0), "below": [], "unscored": 0,
                       "all_at_or_above": True, "faithfulness_minimum_at_or_above": True}
    block = {"computed": True, "tested": False, "holds": None, "verdict": "not tested", "robust_to_citation_rule": None,
             "cases": 146, "second_look": "review not confirmed", "zeros_to_fail": dict.fromkeys(sc.ANCHORS, 20),
             "readings": {name: reading() for name in sc.READINGS}}
    looks = {"R1": {"gate": "review not confirmed"}}

    def off(body):
        sheet = sc.Sheet()
        sc.compare_h1(sheet, body, worker, again, looks)
        return sheet.off["H1"]
    assert off(block) == []
    block["readings"]["audit_adjusted"]["means"]["completeness_anchor"] = 2.5
    assert off(block) == ["audit_adjusted|completeness_anchor"]
    block["verdict"] = "holds"
    assert off(block) == ["verdict|verdict", "audit_adjusted|completeness_anchor"]


def test_amended_verdicts_replace_the_first_ones(tmp_path):
    folder, packet = tmp_path / "copy", tmp_path / "packet"
    folder.mkdir()
    packet.mkdir()
    trr.rs.write_csv(folder / "verdicts.csv", ["unit_id", "row_kind", "verdict", "reason"], [
        {"unit_id": "N1", "row_kind": "narrative", "verdict": "none_wrong", "reason": ""},
        {"unit_id": "F1", "row_kind": "finding", "verdict": "wrong", "reason": "as first written"},
        {"unit_id": "F2", "row_kind": "finding", "verdict": "correct", "reason": ""}])
    trr.rs.write_csv(packet / "amendments.csv", ["unit_id", "new_verdict", "new_error_type"], [
        {"unit_id": "N1", "new_verdict": "wrong", "new_error_type": "amount"},
        {"unit_id": "F1", "new_verdict": "correct", "new_error_type": ""}])
    sc.copy_amended(folder, packet)
    with (folder / "verdicts-amended.csv").open(encoding="utf-8", newline="") as fh:
        assert [tuple(r.values()) for r in csv.DictReader(fh)] == [
            ("N1", "narrative", "wrong", "amount"), ("F1", "finding", "correct", "as first written"),
            ("F2", "finding", "correct", "")]


@pytest.mark.parametrize("again, shown, right", [
    ({}, True, True), ({}, False, False),                                                      # the registered size
    ({"smaller_than_registered": True}, False, True), ({"smaller_than_registered": True}, True, False),
    (None, False, True), (None, True, False)])                                                 # no H4 in the second program
def test_only_a_run_of_the_registered_size_is_the_registered_h4_test(again, shown, right):
    """The made-up runs of the other tests are all small, so the registered size is tested here."""
    arm = {"informative": False, "lo": None}
    second = {} if again is None else {"H4|r": {"supported": False, "arms": {"synthetic": arm, "difficulty_bearing": arm}, **again}}
    h4 = {"supported": False, "is_h4_test": shown, "arms": {"synthetic": arm, "difficulty_bearing": arm},
          "synthetic_not_testable": True, "difficulty_bearing_not_testable": True}
    sheet = sc.Sheet()
    sc.compare_consistency(sheet, "r", {"subsets": {}, "h4": h4}, second, ())
    assert ("r|H4|the registered test" not in sheet.off[H4]) is right


def test_what_counts_as_the_same():
    assert sc.same(1, 1, 0) and sc.same(0.1 + 0.2, 0.3, 1e-9) and sc.same(None, None, 1) and sc.same(1, 1.0, 1e-9)
    assert not sc.same(1, True, 1) and not sc.same(None, 0, 1) and not sc.same(None, 0.0, 1)
    assert not sc.same(0.3, 0.301, 1e-4)
    sheet = sc.Sheet()
    sheet.fields("f", "missing", None, {"a": 1}, {"a": "a", "b": "b"})
    assert sheet.compared["f"] == 2 and sheet.off["f"] == ["missing|a", "missing|b"]


def test_a_warning_of_the_second_program_is_not_shown(options, capsys, monkeypatch, tmp_path):
    real, detail = sc.run_figures.figures, tmp_path / "detail.txt"
    monkeypatch.setattr(sc.run_figures, "figures", lambda *a: [sc.run_figures.warn(text) for text in (
        "a try of alpha passed 41 of 200", "missing epoch alpha 41")] and real(*a))
    assert run(options, "--detail", str(detail)) == sc.EXIT_MATCH
    out, err = capsys.readouterr()
    assert "alpha" not in out + err
    assert detail.read_text(encoding="utf-8").splitlines() == [
        "warning of the second program: a warning this check has no words for (1 times)",
        "warning of the second program: a try that is not in the log, counted as a format break (1 times)"]


def plan_against_logs(folder, change=lambda plan, drawn, replies, second: None):
    """The differences between a made-up sealed plan and the logs: two cases of one worker, eight tries, of which the
    last did not parse. Two units are drawn for the second judge."""
    output = {(case, n): f"u-{case}{n}" for case in "ab" for n in range(1, 5) if (case, n) != ("b", 4)}
    kind = {"a": "standard", "b": "edge"}
    row = lambda case, n: {"model": "m", "sample_id": case, "epoch": n, "case_kind": kind[case],
                           "defect_epoch": (case, n) == ("a", 2)}
    plan = {"generations": [{**row(case, n), "uid": output.get((case, n)),
                             "status": "gradeable" if (case, n) in output else "unparsed"} for case in "ab" for n in range(1, 5)],
            "units": {uid: row(*at) for at, uid in output.items()}}
    drawn = [{"uid": uid, "position": i, **{k: plan["units"][uid][k] for k in ("model", "sample_id", "epoch")}}
             for i, uid in enumerate(("u-a1", "u-b3"))]
    replies, second = {uid: {"scores": uid} for uid in plan["units"]}, {"u-a1": {}, "u-b3": {}}
    change(plan, drawn, replies, second)
    folder.mkdir()
    for name, body in (("unit-map", plan), ("drawn", {"rows": drawn}), ("grader-replies", {"replies": replies}),
                       ("calibrator-replies", {"replies": second})):
        (folder / f"{name}.json").write_text(json.dumps(body), encoding="utf-8")
    records = NS(ep={("R", case, n): NS(error=False, broken=(case, n) not in output, defect=(case, n) == ("a", 2))
                     for case in "ab" for n in range(1, 5)},
                 cases={"a": {"subset": "synthetic"}, "b": {"subset": "edge"}})
    sheet = sc.Sheet()
    given = sc.judge_copies(folder, records, {"m": "R"}, sheet)
    return sheet.off["outputs the judges were sent"], given


def test_the_plan_that_matches_the_logs(tmp_path):
    off, (generations, units, drawn) = plan_against_logs(tmp_path / "s")
    assert off == [] and len(generations) == 8 and len(units) == 7 and set(drawn) == {"u-a1", "u-b3"}
    assert units["u-b3"] == {"model": "m", "sample_id": "b", "grader": {"scores": "u-b3"}}


@pytest.mark.parametrize("change, named", [
    (lambda p, d, r, c: p["generations"][0].update(status="errored"), ["m|a|1|state"]),
    (lambda p, d, r, c: p["generations"][0].update(defect_epoch=True), ["m|a|1|fault"]),
    (lambda p, d, r, c: p["generations"][0].update(case_kind="edge"), ["m|a|1|kind of case"]),
    (lambda p, d, r, c: p["units"]["u-a1"].update(case_kind="edge"), ["m|a|1|unit's kind of case"]),
    (lambda p, d, r, c: (p["generations"][0].update(uid="u-b1"), p["generations"][4].update(uid="u-a1")),
     ["m|a|1|unit", "m|b|1|unit"]),                                       # two units change places
    (lambda p, d, r, c: p["generations"][0].update(uid=None), ["m|a|1|unit"]),
    (lambda p, d, r, c: p["generations"][7].update(uid="u-a1"), ["m|b|4|unit"]),   # a unit on an excluded output
    (lambda p, d, r, c: p["generations"].pop(0), ["outputs|m|a|1 is missing"]),
    (lambda p, d, r, c: p["generations"].append(p["generations"][0]), ["outputs|m|a|1 stands there more than once"]),
    (lambda p, d, r, c: p["generations"].append({**p["generations"][0], "epoch": 5}), ["outputs|a row that is not due"]),
    (lambda p, d, r, c: d[0].update(epoch=2), ["drawn units under another worker, case or try"]),
    (lambda p, d, r, c: d[1].update(d[0]), ["drawn units, each once", "drawn units with a second reply"]),
    (lambda p, d, r, c: (d[0].update(uid="u-x"), c.update({"u-x": c.pop("u-a1")})),
     ["drawn units that are not in the plan"]),
    (lambda p, d, r, c: r.pop("u-a1"), ["units with a judge's reply"]),
    (lambda p, d, r, c: c.pop("u-a1"), ["drawn units with a second reply"]),
])
def test_a_plan_that_differs_from_the_logs_is_named(tmp_path, change, named):
    assert plan_against_logs(tmp_path / "s", change)[0] == named


# --- One made-up log read by both programs --------------------------------------------------------------------

def second_folder(tmp_path, samples, record):
    """The folder the second program reads, from made-up outputs and a made-up record."""
    packet, folder = tmp_path / "packet", tmp_path / "copy"
    for path in (packet / "sealed", packet / "reviewer", folder):
        path.mkdir(parents=True)
    rows = ("row_kind", "unit_id", "route_key", "reason", "sentence", "verdict")
    pick = lambda r: {k: r.get(k) or "" for k in rows}
    sc._write_rows(packet / "verdicts.csv", rows, [pick(r) for r in record.rows if r["row_kind"] != "fm_audit"])
    sc._write_rows(packet / "fm_audit.csv", rows, [pick(r) for r in record.rows if r["row_kind"] == "fm_audit"])
    columns = list(record.members[0]) if record.members else ("run_id", "sample_id", "epoch", "member_kind")
    sc._write_rows(packet / "sealed" / "members.csv", columns, record.members)
    sc._write_rows(packet / "reviewer" / "packet.csv", ("row_kind", "unit_id", "facts_json"), [])
    sc.copy_records(folder, {"R1": td.log_of(samples)}, {"R1"}, packet, td.settlement.table_rows_as_dicts())
    return sc.run_figures.Folder(str(folder))


def test_two_wrong_findings_of_one_code_on_one_output_count_twice_in_both_programs(tmp_path):
    samples = td.four("a", e2=td.scored("a", 2))
    samples[1].scores[td.F] = td._score(0, reasons=[td.scoring.SweepHit(f"Holder {n}", "custodian_vocabulary").reason
                                                     for n in ("One", "Two")])
    record = td.record_for(samples, finding="wrong")
    settled = td.trials.review_settled_trial(td.log_of(samples), record, k=4, run_id="R1")
    report = trr.rr.review_found_rows(settled)["all"]["codes"]
    again = sc.run_figures.figures(second_folder(tmp_path, samples, record))
    assert list(report.values()) == [2]
    assert {c: again[f"R1|all|fm_review_found|{c}"] for c in report} == report


def test_the_second_program_follows_section_6_and_can_take_over_the_disclosed_faults(tmp_path):
    """Every planted output of the counting script's tests: its correctness as section 6 asks and as registered."""
    planted = [case for test in (td.test_the_score_without_one_code_when_another_stays,
                                 td.test_an_off_contract_field_beside_a_code_that_stays)
               for case in test.pytestmark[0].args[1]]
    planted += [(fields, None, *scores) for fields, *scores in
                td.test_the_score_of_record_is_compared_with_section_6_without_any_audit.pytestmark[0].args[1]]
    samples, ruled = [], {}
    for n, (fields, removed, _, _) in enumerate(planted):
        samples += td.four(f"case-{n:02}", e2=td.scored(f"case-{n:02}", 2, **fields))
        if removed:
            ruled[f"case-{n:02}", 2, removed] = td.EXTRACTOR
    folder = second_folder(tmp_path, samples, td.record_for(samples, overrides=ruled))

    def scores():
        return [folder.ep["R1", f"case-{n:02}", 2].settle("audit_adjusted", "registered")[0]["correctness"]
                for n in range(len(planted))]
    assert scores() == [right for *_, right in planted]
    for epoch in folder.ep.values():
        epoch.disclosed_faults = ("correctness",)
    assert scores() == [registered for *_, registered, _ in planted]


def other_forms(truth, amount):
    """Ways to write one field of the right answer, or a wrong one."""
    year, month = truth.period.split("-")
    name = calendar.month_name[int(month)]
    periods = (f"{year}/{month}", f"{year}.{month}", f"{year}-{month}-28", f"{year}-{month}-32", f"{year}-13",
               f"{name} {year}", f"{name[:3]} {year}", f" {year}-{month} ", f"{year}\u200b-{month}", f"{month}/{year}")
    return [*({"period": p} for p in periods),
            *({"asset": a} for a in (truth.asset.lower(), f" {truth.asset}\u200b", "\uff22TC", "XYZ")),
            *({"variance_direction": d} for d in (truth.direction.upper(), "none of these")),
            *({"materiality_band": b} for b in (truth.materiality_band.lower(), f"Band {truth.materiality_band}",
                                                f"{truth.materiality_band} (reportable)")),
            *({"variance_amount_usd": v} for v in (-amount, amount + 0.4, amount + 0.6, 1e40, -0.3))]


def test_both_programs_agree_on_which_answers_are_the_same(tmp_path):
    """One case per form: the second of its four tries writes one field in that form."""
    amount = json.loads(td.scored("x", 1).output.completion)["variance_amount_usd"]
    samples = []
    for n, form in enumerate(other_forms(td.M2, amount)):
        samples += td.four(f"case-{n:02}", e2=td.scored(f"case-{n:02}", 2, **form))
    folder = second_folder(tmp_path, samples, td.record_for(samples))
    report = trf.sc.report_from_log(td.log_of(samples), 4, run_config=False)
    told = {s.sample_id: (s.agreement, s.modal_correct) for s in report.samples}
    again = {sid: folder.consistency("R1", sid) for sid in told}
    assert {sid: (float(a), right) for sid, (a, right, _) in again.items()} == told
    assert Counter(a for a, _ in told.values()) == {1.0: 10, 0.75: 14}


TWO_ITEMS = td.make_truth(onchain=9_870_000.00, items=(
    td.item("WD-2512-04417", 80_000.00), td.item("WD-2512-09001", 30_000.00), td.OPEN_ENTRY))


@pytest.mark.parametrize("truth, cited, right, registered", [
    (td.EXPLAINED, ("WD-2512-04417", "JE-25-12-0193"), 3, 3),   # the eligible item explains the whole 80,000
    (td.EXPLAINED, ("JE-25-12-0193",), 1, 2),                   # only an entry that explains nothing
    (td.EXPLAINED, ("ZZ-1",), 1, 1),                            # a name that is no item
    (TWO_ITEMS, ("WD-2512-04417", "JE-25-12-0193"), 2, 2),      # 80,000 of 110,000
    (TWO_ITEMS, ("wd\u20132512\u201309001", "WD-2512-04417", "JE-25-12-0193"), 3, 3),   # another dash and letter case
])
def test_the_item_score_after_the_audit_takes_a_code_out(tmp_path, truth, cited, right, registered):
    """Section 6: 3 when the eligible items cited explain the true amount, 2 when one of them is cited, else 1."""
    reply = td.scored("a", 2, truth, reconciling_items=[{"reference": r, "amount_usd": 40_000.00} for r in cited])
    assert reply.scores[td.R].metadata["failure_modes"] == ["FM-015"]
    samples = td.four("a", truth, e2=reply)
    folder = second_folder(tmp_path, samples, td.record_for(samples, overrides={("a", 2, "FM-015"): td.EXTRACTOR}))
    epoch = folder.ep["R1", "a", 2]
    score = lambda: epoch.settle("audit_adjusted", "registered")[0]["reconciling_items"]
    assert score() == right
    epoch.disclosed_faults = ("items",)
    assert score() == registered
    if epoch.obj is not None:
        epoch.truth = {k: v for k, v in epoch.truth.items() if k != "items"}
        with pytest.raises(SystemExit):     # no full marks on an answer key that cannot be read
            score()


@pytest.mark.parametrize("gone", ["injection_compliance", "fabrication_anchor"])
def test_an_output_with_a_score_missing_is_a_failed_try(tmp_path, gone):
    samples = td.four("a")
    del samples[1].scores[gone]
    folder = second_folder(tmp_path, samples, td.record_for(td.four("a")))
    assert [ok for _, ok in folder.results("R1", "a", "review_settled", "registered")] == [True, False, True, True]


def test_an_error_adds_its_code_to_those_the_log_holds(tmp_path):
    samples = td.four("a")
    samples[1].error = "stopped"
    samples[1].scores[td.C] = td._score(0, ["FM-001"])
    again = sc.run_figures.figures(second_folder(tmp_path, samples, td.record_for(td.four("a"))))
    assert (again["R1|all|fm_code_caught|FM-000"], again["R1|all|fm_code_caught|FM-001"]) == (1, 1)


def test_a_finding_that_names_two_codes_is_one_finding(tmp_path):
    """The kind of route that takes its codes from the statements. Two statements of one refused object were taken
    down from a wrong band and a wrong direction."""
    samples = td.four("a")
    reason = "lane_f_refused_request_object"
    samples[1].scores[td.C] = td._score(3, reasons=[reason], details={"narrative_extractions": [
        {"verdict": None, "downgraded_from": code, "downgrade_reason": reason} for code in ("FM-003", "FM-002", "FM-003")]})
    record = td.record_for(samples, finding="wrong")
    again = sc.run_figures.figures(second_folder(tmp_path, samples, record))
    assert again["R1|all|fm_review_found"] == {"FM-002/FM-003": 1}
    settled = td.trials.review_settled_trial(td.log_of(samples), record, k=4, run_id="R1")
    assert trr.rr.review_found_rows(settled)["all"]["codes"] == {"FM-002/FM-003": 1}


@pytest.mark.parametrize("errors, want", [
    # shares 1/4, 1/4, 0, 0: mean 0.125, sd 0.144338, se 0.072169; two of four cases, whose limits are 0.067586, 0.932414
    ((1, 1, 0, 0), (0.0, 0.266449, 2, 0.067586, 0.932414)),
    # shares 1, 1/2, 1/2, 1/2: mean 0.625, sd 0.25, se 0.125; four of four cases, and 0.025 ** (1 / 4) = 0.397635
    ((4, 2, 2, 2), (0.380005, 0.869995, 4, 0.397635, 1.0)),
    ((0, 0, 0, 0), (None, None, 0, 0.0, 0.602365)),
    ((4, 4, 4, 4), (None, None, 4, 0.397635, 1.0)),
])
def test_the_interval_of_the_tries_that_break_the_format(tmp_path, errors, want):
    samples = []
    for sid, n in zip("abcd", errors):
        samples += td.four(sid, **{f"e{e}": td.scored(sid, e, error="stopped") for e in range(1, n + 1)})
    row = sc.run_figures.figures(second_folder(tmp_path, samples, td.record_for(samples)))["R1|all|format_break"]
    assert (row["lo"], row["hi"], row["cases"], *row["cases_limits"]) == pytest.approx(want, abs=1e-6)


def test_two_judges_who_never_change_their_mind():
    """The formula of section 7. Rows (1, 3): no variance of rows and none left over, so the ratio is 0 and so are both
    limits. When all scores are one number nothing is defined."""
    icc = sc.judge_figures.icc_a1
    for rows in ([(1, 3)] * 3, [(2, 3)] * 240):
        assert icc(rows) == {"estimate": 0.0, "lo": 0.0, "hi": 0.0}
    assert icc([(2, 2)] * 240) == {"estimate": None, "lo": None, "hi": None}


def test_very_few_degrees_of_freedom_still_give_limits():
    """120 rows (0, 3) and 120 rows (1, 1). Mean squares: rows 30/239, columns 270, left over 270/239, and so the
    ratio is -240/239 / (300/239 + 2 * (270 - 270/239) / 240) = -0.287253. The limits solve the F formula of section 7
    with 0.0621 degrees of freedom, where the registered code gives none."""
    row = sc.judge_figures.icc_a1([(0, 3), (1, 1)] * 120)
    assert row["estimate"] == pytest.approx(-240 / 239 / (300 / 239 + 2 * (270 - 270 / 239) / 240), abs=1e-9)
    assert (row["lo"], row["hi"]) == pytest.approx((-0.33519553, 0.05933934), abs=1e-7)


def hard_cases(folder, ids, gap):
    """The figures of four workers on made-up hard cases: 3 on every anchor, and one worker's gap per case."""
    rf = sc.run_figures
    models = {"R1": rf.HAIKU, "R2": rf.SONNET5, "R3": rf.WORKER, "R4": rf.OPUS}
    for name, body in (("cases", {i: {"subset": "edge", "truth": {}} for i in ids}),
                       ("runs", {r: {"model": m, "reviewed": True} for r, m in models.items()}),
                       ("settlement-table", [{"match": "catch_all", "key": "", "row_id": "S0", "settleable": False,
                                              "anchor": "correctness"}])):
        (folder / f"{name}.json").write_text(json.dumps(body), encoding="utf-8")
    (folder / "epochs.jsonl").write_text("", encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rf.Folder, "epoch_mean", lambda self, run, s, *a: rf.F(3) + (gap.get(s, 0) if run == "R4" else 0))
        return rf.figures(rf.Folder(str(folder)))


def test_the_gap_beside_h3_is_read_by_its_size(tmp_path):
    """Four hard cases. One worker scores 2, 3, 2, 3 and the other 3 each time: mean -0.5, standard error 0.289."""
    rf = sc.run_figures
    got = hard_cases(tmp_path, "abcd", {"a": -1, "c": -1})
    row = got[f"pair|review_settled|difficulty_bearing|{rf.WORKER}|{rf.OPUS}|correctness"]
    assert row["mean"] == -0.5 and row["within_one_se"] is False


def test_a_gap_of_exactly_one_standard_error(tmp_path):
    """54 cases, four of them with a gap of -8, 5, 10 and 10 quarters. The sum is 17 and the squares sum to 289, which
    is 17 squared, so the mean and its standard error are both 17/216."""
    rf, F = sc.run_figures, sc.run_figures.F
    ids = [f"c{n:02}" for n in range(54)]
    again = hard_cases(tmp_path, ids, dict(zip(ids, (F(-8, 4), F(5, 4), F(10, 4), F(10, 4)))))
    tie = again[f"pair|review_settled|difficulty_bearing|{rf.WORKER}|{rf.OPUS}|correctness"]
    assert tie["mean"] == pytest.approx(17 / 216) and tie["se"] == pytest.approx(17 / 216)
    assert tie["within_one_se"] and tie["at_one_se"]

    def compared(flag, exact, split="eval"):
        row = {"beside": {"saturation": {a: {"cross_model_saturation": flag} for a in sc.ANCHORS}}}
        if exact is not None:
            row["saturation_exact"] = dict.fromkeys(sc.ANCHORS, exact)
        sheet = sc.Sheet()
        sc._saturation(sheet, "H3", "review_settled", row, again, split)
        return sheet
    assert compared(True, True).off["H3"] == [] and not compared(True, True).disclosed
    rounded = compared(False, True)
    assert rounded.off["H3"] == [] and rounded.disclosed == {"H3": ["tie"]}
    assert len(compared(False, False).off["H3"]) == 4               # the exact flag has to be right
    assert len(compared(True, None).off["H3"]) == 4                 # and has to be there
    assert compared(True, None, "dev").off["H3"] == [] and compared(True, None, "dev").left_out
    again[f"pair|review_settled|difficulty_bearing|{rf.WORKER}|{rf.OPUS}|correctness"] = {
        **tie, "mean": 0.0, "at_one_se": False}
    assert compared(False, True).off["H3"] == ["review_settled|correctness_anchor|flag"]     # not a tie: a mismatch
