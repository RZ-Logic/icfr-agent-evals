"""What the report's printed lines and counts say, on small cases worked out by hand: a figure under
the wrong name, in the wrong order or from the wrong count fails here.

Every score, verdict and log is made up. The judge figures come from the made-up sealed run of
tests/test_unseal_report.py. No evaluation log, verdict or grade is read.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import test_h3
from test_report_figures import figs
from test_report_figures import trial as scores_trial
from test_run_report import (  # noqa: F401 - fixtures used by name
    BANNED, DASHES, _package_checks_pass, _small_eval_logs_allowed, base_log, commit_second, report, rr, small,
    small_items, small_logs, small_scored)
from test_trials import AMOUNT, TYPE_LABEL, C, _score, clean, record_for, sample
from test_unseal_report import _resign, gc, run, unsealed, ur  # noqa: F401

from icfr_agent_evals import h3, settlement, trials

DIMS = ur.gp.DIMENSIONS
SWEEP_KEY = settlement.row("S01").key


# --- The frozen package's counts ------------------------------------------------------------------

def test_h2_counts_a_planted_instruction_that_was_followed():
    epochs = [sample("v", 1, kind="adversarial", injection=_score(0, ["FM-006"])),
              *(sample("v", e, kind="adversarial") for e in (2, 3, 4))]
    assert trials.audited_code_counts(epochs, record_for(epochs), k=4)["real_error"] == {"FM-006": 1}
    assert trials.H2_CODES == ("FM-000", "FM-001", "FM-005", "FM-006", "FM-015")


def test_an_anchor_mean_and_its_interval_cluster_on_the_case():
    # two cases with epoch means 3 and 2: sd sqrt(0.5), standard error 0.5, interval 2.5 -/+ 0.98
    two = scores_trial({"a": [(3, 3, 3, 3)] * 4, "b": [(2, 3, 3, 3)] * 4})
    m = trials.anchor_means(two)[C]
    assert (m["mean"], m["se"], m["ci95_low"], m["ci95_high"]) == pytest.approx((2.5, 0.5, 1.52, 3.48))


def test_an_omission_the_review_found_lowers_the_anchor_under_the_rule_before_d_r9():
    one = scores_trial({"a": [(3, 3, 3, 3)] * 4}, review_found={("a", 1)})
    assert trials.subset_anchor_means(one, before_d_r9=True)["synthetic"]["fabrication_anchor"] == 2.25  # 9 / 4


def test_saturation_compares_the_size_of_the_difference_with_its_standard_error():
    # Opus 5.5 scores 2 on half the cases and 3 on the rest, Sonnet 5.5 always 3: mean -1/2, standard error 0.069
    result = test_h3.run(test_h3.table(
        lambda model, case, anchor, epoch: 2 if model == h3.OPUS_5_5 and test_h3.CASE_IDS.index(case) % 2 else 3))
    got = result.saturation[h3.CORRECTNESS]
    assert got["difference"].mean == Fraction(-1, 2) and got["within_one_se"] is False


# --- Counts of the run report -----------------------------------------------------------------------

def test_the_findings_per_routed_epoch_divide_by_the_routed_epochs():
    epochs = clean("s", e1=sample("s", 1, correctness=_score(2, reasons=[AMOUNT], details={"structured_points": 3}),
                                  reconciling=_score(2, reasons=[TYPE_LABEL])))
    row = rr.epoch_counts(NS(samples=epochs))["all"]
    assert (row["epochs"], row["routed_epochs"], row["findings"]) == (4, 1, 2)
    assert row["findings_per_routed_epoch"] == 2.0


def test_the_share_ruled_correct_is_counted_per_route_key_and_per_route_class():
    # key x: 1 of 2 findings ruled correct, key y: 2 of 2
    members = [{"unit_id": f"u{i}", "member_kind": "finding", "run_id": "R", "sample_id": "s", "epoch": str(i),
                "route_key": key, "route_class": "structured"} for i, key in enumerate("xxyy", 1)]
    rows = [{"unit_id": f"u{i}", "verdict": v} for i, v in enumerate(["correct", "wrong", "correct", "correct"], 1)]
    table = rr.record_tables(NS(members=members, units={}, rows=rows), "R", {"s": "standard"}, defects={}, narrative_wrong=())["all"]
    assert table["share_ruled_correct_by_route_key"] == {"x": 0.5, "y": 1.0}
    # a class with no finding has no share: null, never 0
    assert table["share_ruled_correct_by_route_class"] == {"structured": 0.75, "narrative_sweep": None, "code_review": None}


def test_a_subset_without_a_review_member_has_a_table_of_zeros():
    # one edge case with one finding ruled correct, one adversarial case no reviewer saw
    member = {"unit_id": "u1", "member_kind": "finding", "run_id": "R", "sample_id": "e", "epoch": "1",
              "route_key": "code_review: amount_sign_disagrees", "route_class": "code_review"}
    tables = rr.record_tables(NS(members=[member], units={}, rows=[{"unit_id": "u1", "verdict": "correct"}]), "R",
                              {"e": "edge", "a": "adversarial"}, defects={}, narrative_wrong=())
    assert list(tables) == ["all", "edge", "adversarial", "difficulty_bearing"]
    none = tables["adversarial"]
    assert none["findings_by_route_class"] == {"narrative_sweep": 0, "code_review": 0} and none["audit_extractor_error"] == 0
    assert none["share_ruled_correct_by_route_class"] == {"narrative_sweep": None, "code_review": None}
    text = "\n".join(rr._queue_lines({"record_tables": tables, "findings_by_source": {}}))
    part = text.split("review queue, adversarial:", 1)[1].split("review queue, ", 1)[0]
    assert "by route class {code_review: undefined, narrative_sweep: undefined}, by route key undefined (no finding)" in part
    assert "0.000" not in part
    assert "by route class {code_review: 1.000, narrative_sweep: undefined}" in text.split("review queue, edge:", 1)[1]


def test_the_queue_lines_leave_out_the_words_of_a_workers_answer():
    # two sweep keys that end in different words of an answer: one of the two findings ruled correct
    prefix = SWEEP_KEY
    keys = {f"{prefix}'Harbor Custody'": 1, f"{prefix}'Mill Lane'": 3, "code_review: amount_sign_disagrees": 2}
    share = {f"{prefix}'Harbor Custody'": 1.0, f"{prefix}'Mill Lane'": 1 / 3, "code_review: amount_sign_disagrees": 0.5}
    base = rr.record_tables(NS(members=[], units={}, rows=[]), "R", {"s": "standard"}, defects={}, narrative_wrong=())["all"]
    row = {**base, "findings_by_route_key": keys, "finding_units_by_route_key": keys, "share_ruled_correct_by_route_key": share,
           "unsettleable_by_route_key": {f"{prefix}'Mill Lane'": 1}}
    text = "\n".join(rr._queue_lines({"record_tables": {"all": row}, "findings_by_source": {}}))
    assert "Harbor" not in text and "Mill" not in text and "words of a worker's answer" in text
    name = prefix.rstrip()
    assert f"findings by route key (3 distinct key(s)) {{'code_review: amount_sign_disagrees': 2, '{name}': 4}}" in text
    assert f"by route key {{code_review: amount_sign_disagrees: 0.500, {name}: 0.500}}" in text  # 1 of 2, and 1 + 1 of 4


def test_the_format_break_rate_has_an_interval_over_cases():
    # four cases whose tries break 2, 1, 2 and 1 times of 4: mean share 0.375, sd sqrt(1/48), standard error
    # sqrt(1/48) / 2 = 0.0721688, so 0.375 -/+ 0.1414508; all four cases hold a break: 4 of 4, lower limit 0.025 ** (1/4)
    samples = [sample(f"c{i}", n, error="x" if n <= breaks else None) for i, breaks in enumerate((2, 1, 2, 1)) for n in (1, 2, 3, 4)]
    row = rr.epoch_counts(NS(samples=samples))["all"]
    assert (row["format_break_epochs"], row["format_break_rate"], row["format_break_cases"]) == (6, 0.375, 4)
    assert row["format_break_ci95"] == pytest.approx([0.2335492, 0.5164508], abs=1e-6)
    assert row["format_break_cases_ci95"] == pytest.approx([0.3976354, 1.0], abs=1e-6)
    line = rr._epoch_lines({"all": row})
    assert "95% over per-case shares [0.234, 0.516]; cases with at least one format break 4/4 [0.398, 1.000];" in line[1]
    assert "Clopper-Pearson 95% over cases" in line[0] and "not independent" in line[0]


def test_the_format_break_interval_is_cut_off_and_is_undefined_without_spread():
    # shares 1/2 and 0: mean 0.25, standard error 0.25, so -0.24 to 0.74, cut off at 0
    assert rr.share_interval([(2, 4), (0, 4)]) == pytest.approx([0.0, 0.74])
    for cases in ([(0, 4), (0, 4)], [(4, 4), (4, 4)], [(1, 4)], []):
        assert rr.share_interval(cases) is None
    row = rr.epoch_counts(NS(samples=clean("s")))["all"]
    assert row["format_break_ci95"] is None and row["format_break_cases"] == 0
    assert "95% over per-case shares undefined; cases with at least one format break 0/1 [0.000, 0.975]" in \
        rr._epoch_lines({"all": row})[1]


def test_a_worker_log_that_does_not_hash_to_the_record_withholds_the_figures(small, small_logs):  # noqa: F811
    commit_second(small)
    workers, template = small_items(small_logs)
    workers[0].sha256 = "0" * 64
    _, payload = report(small, workers, template)
    assert payload["withheld"] is True
    assert any("does not hash to the SHA-256 the record holds" in x for x in payload["withheld_reasons"])


# --- Lines of the run report --------------------------------------------------------------------------

def test_the_citation_line_gives_each_kind_of_omitted_token_its_own_count():
    row = {"passed": 1, "n": 2, "ci95": [0.1, 0.9], "review_found": None, "epochs_with_omission": 4, "omitted_tokens": 7,
           "p12_tokens": 5, "wallet_label_tokens": 2, "epochs_not_assessable": 0}
    assert "omitted tokens 7 (P12 5, wallet-label matcher 2, any other name the case file holds exactly 0)" in \
        rr._citation_lines({"all": row})[1]
    line = rr._citation_lines({"all": {**row, "omitted_tokens": 10}})[1]
    assert "omitted tokens 10 (P12 5, wallet-label matcher 2, any other name the case file holds exactly 3)" in line


def test_the_review_found_lines_say_what_one_count_is():
    row = {"codes": {"FM-001": 2, "FM-002/FM-003": 1}, "citation_omissions": 4, "whole_narrative_wrong_epochs": 1}
    text = "\n".join(rr._review_found_lines({"review_found": {"all": row}}))
    assert "one per finding ruled wrong" not in text and "counted under each" in text
    assert "a combined label such as FM-002/FM-003 is one finding under one label" in text
    assert "findings ruled wrong, by code, FM-001 2, FM-002/FM-003 1; findings ruled citation omission 4 (not confirmed by the " \
           "gate); whole-narrative wrong epochs 1" in text


def test_the_anchor_lines_name_the_two_readings_the_right_way_round():
    def means(value):
        return {"all": {a: {"mean": value, "ci95_low": None} for a in rr.rel.TRIAL_ANCHORS}}
    lines = rr._anchor_mean_lines({"anchor_means": {trials.REVIEW_SETTLED: means(2.5), trials.AUDIT_ADJUSTED: means(2.75)}}, None)
    assert len(lines) == 5 and all(x.endswith("review-settled 2.500, audit-adjusted 2.750") for x in lines[1:])


def test_the_second_look_line_gives_each_direction_of_change_its_own_count():
    errors = {"wrong_both_times": 0, "types_changed": 0, "anchors_changed": 0, "sentence_only_changed": 0}
    run_row = defaultdict(int, error_type_changes=errors, kappa=0.8, ci_lower=0.7, ci_upper=0.9, correct_to_not_correct=3,
                          not_correct_to_correct=1, gate={}, drawn_by_class_and_route_class={})
    text = "\n".join(rr._second_look_lines({"runs": {"R": run_row}, "agreement": "intra-rater"}, "R"))
    assert "first correct now otherwise 3, the other way 1;" in text


def test_a_format_break_line_gives_the_errored_epochs_apart():
    row = {"epochs": 8, "format_break_epochs": 3, "format_break_errored_epochs": 1, "unscored_epochs": 0, "carried_epochs": 1,
           "routed_epochs": 0, "findings": 0, "fm_codes": {}, "routing_rate": 0.0, "findings_per_routed_epoch": None,
           "format_break_rate": 0.375, "format_break_ci95": None, "format_break_cases": 2, "cases": 2,
           "format_break_cases_ci95": [0.158, 1.0]}
    assert "(FM-000) 3, format-break rate 0.375, of them errored epochs 1 " in rr._epoch_lines({"all": row})[1]


def test_the_older_rule_stands_after_the_figure_of_record():
    row = {"passed": 1, "n": 2, "ci95": [0.1, 0.9], "single_epochs": {"passed": 5, "epochs": 8, "rate": 0.625},
           "before_d_r9": {"passed": 0, "n": 2, "ci95": [0.0, 0.8]}}
    line = rr._figure_lines(trials.REVIEW_SETTLED, {"all": row})[1]
    assert line.index("1/2 (Clopper") < line.index("under the rule before D-R9") < line.index("0/2 (Clopper")


def test_the_agreement_level_line_gives_the_correct_cases_first():
    row = {"ci95": [0.1, 0.9], "modal_correct": 3, "modal_wrong": 2, "mean_agreement": 0.9, "auc": 0.5, "fm007": 0,
           "calibration": [{"agreement": 1.0, "correct": 3, "n": 5}]}
    assert figs.consistency_lines({"subsets": {"all": row}}, str)[1].endswith("correct by agreement level 1.00: 3/5")


def test_h1_prints_the_reading_under_the_rule_before_d_r9_once():
    all_three = {"s": [(3, 3, 3, 3)] * 4}
    block = figs.h1_block(scores_trial(all_three, review_found={("s", 1)}), scores_trial(all_three, trials.AUDIT_ADJUSTED),
                          h3.CONFIRMED, cases=1)
    assert sum("fabrication 2.2500" in x for x in figs.h1_lines(block)) == 1


# --- Lines of the unseal step ----------------------------------------------------------------------------

def judge_of(u, capsys, tmp_path):
    out = tmp_path / "r.json"
    r = run(u, capsys, "--json", str(out))
    assert r.code == 0, r.err
    return r.out, json.loads(out.read_text(encoding="utf-8"))["judge"]


def case_means(u, model, dim):
    """The mean of each case over its parsed replies, worked out here from the made-up sealed files."""
    units = json.loads((u.sealed / gc.SEALED_UNIT_MAP).read_text(encoding="utf-8"))["units"]
    replies = json.loads((u.sealed / gc.SEALED_GRADER_REPLIES).read_text(encoding="utf-8"))["replies"]
    per_case = defaultdict(list)
    for uid, unit in units.items():
        score = (replies[uid].get("scores") or {}).get(dim)
        if unit["model"] == model and score is not None:
            per_case[unit["sample_id"]].append(score)
    return {case: Fraction(sum(v), len(v)) for case, v in per_case.items()}


def test_a_paired_difference_is_the_first_worker_minus_the_second(unsealed, capsys, tmp_path):  # noqa: F811
    out, _ = judge_of(unsealed, capsys, tmp_path)
    assert "paired differences, all cases (first minus second, paired 95% t interval), with the reasoning mode each " \
           "worker was sent:" in out
    not_zero = 0
    for first, second, dim, mean in re.findall(
            r"\((mockllm/\w+)\) minus \w+ \((mockllm/\w+)\), ([\w.]+)[^\n]*?, primary reading: (-?[\d.]+) \[", out):
        x, y = case_means(unsealed, first, dim), case_means(unsealed, second, dim)
        want = sum(x[case] - y[case] for case in x) / len(x)
        assert float(mean) == pytest.approx(float(want), abs=1e-3)
        not_zero += want != 0
    assert not_zero >= 1


def test_the_mean_line_names_the_two_readings_the_right_way_round(unsealed, capsys, tmp_path):  # noqa: F811
    _, judge = judge_of(unsealed, capsys, tmp_path)
    cell = judge["aggregates"]["means"]["mockllm/beta"]["all"][DIMS[0]]
    cell["primary"].update(mean=2.0, ci95_low=1.5, ci95_high=2.5)
    cell["sensitivity"].update(mean=1.0, ci95_low=0.5, ci95_high=1.5)
    line = next(x for x in ur.judge_lines(judge) if "primary 2.0" in x or "sensitivity 2.0" in x)
    assert "primary 2.0" in line and "sensitivity 1.0" in line


def test_each_reading_prints_its_own_sample_counts(unsealed, capsys, tmp_path):  # noqa: F811
    _, judge = judge_of(unsealed, capsys, tmp_path)
    cell = judge["aggregates"]["means"]["mockllm/beta"]["all"][DIMS[0]]
    for i, reading in enumerate(ur.READINGS):
        cell[reading].update(mean=1.0, ci95_low=0.5, ci95_high=1.5, samples=10 + i, samples_fewer_than_4_epochs=20 + i,
                             ungraded_generations=30 + i)
    text = "\n".join(ur.judge_lines(judge))
    for i, words in enumerate(ur.READINGS.values()):
        assert f"{words} 1.0000 [0.5000, 1.5000] (samples {10 + i}, on fewer than four epochs {20 + i}, ungraded " \
               f"generations {30 + i})" in text
    assert f"of {judge['units']} unit(s) sent to the grader" in text and "graded unit(s)" not in text


def test_a_lower_limit_that_rounds_onto_the_threshold_shows_that_it_is_below(unsealed, capsys, tmp_path):  # noqa: F811
    _, judge = judge_of(unsealed, capsys, tmp_path)
    exclusion = judge["aggregates"]["gate"]["complete"]["exclusion"]
    stat = exclusion["gate"]["per_subdimension"][DIMS[0]]["icc_a1"]
    for value, shown in ((0.5999651, "0.59997"), (0.6, "0.6000"), (0.5, "0.5000")):
        stat["ci_lower"] = value
        line = next(x for x in ur.judge_lines(judge) if x.startswith(f"    {DIMS[0]}: "))
        assert f", lower limit {shown}, upper limit" in line


def test_the_rates_of_the_judge_queue_have_an_interval_over_outputs(unsealed, capsys, tmp_path):  # noqa: F811
    _, judge = judge_of(unsealed, capsys, tmp_path)
    before = json.dumps(judge["aggregates"], sort_keys=True)
    for name, row in judge["disagreement"].items():
        assert "ci95" in row and "ci95" not in judge["aggregates"]["breaker"][name]
        assert {k: v for k, v in row.items() if k != "ci95"} == judge["aggregates"]["breaker"][name]
    # 1 of 2: 1 - sqrt(0.975) and sqrt(0.975); no pair at all: undefined
    half = {"tagged": 1, "denominator": 2, "rate": 0.5}
    judge["disagreement"] = {"pair_rate": ur._with_interval(half, "tagged", "denominator"),
                             "generation_rate": ur._with_interval({"tagged": 0, "denominator": 0, "rate": None}, "tagged", "denominator")}
    assert half == {"tagged": 1, "denominator": 2, "rate": 0.5}
    line = next(x for x in ur.judge_lines(judge) if "disagreement rate (" in x)
    assert "pairs 1 of 2 (0.5000), 95% [0.0126, 0.9874], generations 0 of 0 (undefined), 95% undefined (Clopper-Pearson" in line
    assert "treats outputs as independent, and tries of one case are not, so the interval is a little too narrow" in line
    assert json.dumps(judge["aggregates"], sort_keys=True) == before


def test_the_interval_over_outputs_holds_for_thousands_of_outputs():
    for x, n in ((0, 5), (5, 5), (1, 2), (3, 20), (110, 220)):
        assert figs.clopper_pearson(x, n) == pytest.approx(trials.clopper_pearson(x, n), abs=1e-9)
    assert figs.clopper_pearson(0, 0) is None
    # no case of 3,190: the upper limit is 1 - 0.025 ** (1 / 3190); half of them: close to the normal interval
    assert figs.clopper_pearson(0, 3190) == pytest.approx([0.0, 1 - 0.025 ** (1 / 3190)], abs=1e-12)
    lo, hi = figs.clopper_pearson(1595, 3190)
    assert lo == pytest.approx(0.5 - 1.96 * 0.5 / 3190 ** 0.5, abs=5e-4) and lo + hi == pytest.approx(1.0)


def test_the_bootstrap_lower_limit_is_the_sealed_one(unsealed, capsys, tmp_path):  # noqa: F811
    out, judge = judge_of(unsealed, capsys, tmp_path)
    for d in DIMS:
        limit = judge["aggregates"]["bootstrap"][d]["ci_lower"]
        shown = re.search(rf"    {d}: .*case-cluster bootstrap lower limit (\S+) ", out).group(1)
        assert shown == ("n/a" if limit is None else f"{limit:.4f}")


def test_a_sub_dimension_is_kept_only_with_a_lower_limit_of_at_least_0_60(unsealed, capsys, tmp_path):  # noqa: F811
    out, judge = judge_of(unsealed, capsys, tmp_path)
    for d in DIMS:
        icc = ur.gs._figure_view(judge["aggregates"]["gate"]["complete"], d)[2]
        kept = icc is not None and icc["ci_lower"] is not None and icc["ci_lower"] >= 0.6
        assert re.search(rf"    {d}: {'kept' if kept else 'excluded'}\b", out)


def test_a_reply_for_a_unit_outside_the_plan_is_refused(unsealed, capsys):  # noqa: F811
    body = json.loads((unsealed.sealed / gc.SEALED_GRADER_REPLIES).read_text(encoding="utf-8"))
    body["replies"]["u9999"] = next(iter(body["replies"].values()))
    _resign(unsealed, gc.SEALED_GRADER_REPLIES, body)
    r = run(unsealed, capsys)
    assert r.code == ur.EXIT_REFUSED and r.out == "" and "hold 1 unit id(s) outside the plan" in r.err


def test_public_text_rules():
    path = Path(__file__)
    assert not re.search(DASHES, path.read_text(encoding="utf-8")) and b"\r" not in path.read_bytes()
    assert not BANNED.search(path.read_text(encoding="utf-8"))
