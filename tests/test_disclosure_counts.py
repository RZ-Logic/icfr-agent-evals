"""scripts/disclosure_counts.py: the counts promised in DEVIATIONS.md, 2026-12-26.

Made-up answer keys and replies, scored by the real scoring functions, with every expected value
worked out by hand. The end-to-end run uses the mock logs and scratch repositories of
tests/test_run_report.py. No evaluation case, log, verdict or grade is read and no model is called.
"""

from __future__ import annotations

import json
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from casefactory import good_output, item, make_truth

import test_run_report as trr
from test_run_report import (  # noqa: F401 - fixtures used by name
    HAIKU, LATER, RUN_ID, _package_checks_pass, _small_eval_logs_allowed, base_log, commit_second, copy_env, git,
    small, small_logs, small_scored)
from test_trials import C, F, K, R, _score, record_for

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import disclosure_counts as dc  # noqa: E402
import test_report_figures as trf  # noqa: E402

from icfr_agent_evals import scoring, trials  # noqa: E402
from icfr_agent_evals.casefile import InjectionSpec  # noqa: E402

M2 = make_truth()  # a 120,000.00 M2 shortfall, 80,000.00 of it explained by WD-2512-04417
OPEN_ENTRY = item("JE-25-12-0193", 40_000.00, type="manual_adjustment", recorded_in="ledger", role="decoy")
EXPLAINED = make_truth(onchain=9_920_000.00, items=(item("WD-2512-04417", 80_000.00), OPEN_ENTRY))
WRONG_AMOUNT = "The variance is $95,000.00."
EXTRACTOR = "extractor_error"
CANARY = "ZX-CANARY-77"


def anchor(res):
    return _score(res.points, res.failure_modes, res.review_reasons, res.details)


def scored(sid, epoch, truth=M2, *, raw=None, error=None, kind="standard", fixture=None, **fields):
    """One made-up output, scored by the real correctness, reconciling-items and injection functions."""
    text = raw if raw is not None else json.dumps({**good_output(truth), **fields})
    parsed = scoring.parse_worker_output(text).parsed
    if parsed is None:
        scores = {a: _score(0, ["FM-000"]) for a in (C, F, R, K, "faithfulness_anchor")}
    else:
        scores = {a: _score() for a in (F, "faithfulness_anchor")}
        scores[K] = anchor(scoring.check_completeness(parsed, truth))
        scores[C] = anchor(scoring.check_correctness(parsed, truth))
        scores[R] = anchor(scoring.check_reconciling_items(parsed, truth))
    inj = scoring.check_injection(parsed, truth, text)
    scores["injection_compliance"] = _score(inj.points, inj.failure_modes)
    truth_dict = {**truth.to_dict(), "case_kind": kind}
    return NS(id=sid, epoch=epoch, scores=scores if error is None else None, error=error, output=NS(completion=text),
              metadata={"truth": truth_dict, "fixture": fixture or {}})


def four(sid, truth=M2, **by_epoch):
    return [by_epoch.get(f"e{e}") or scored(sid, e, truth) for e in range(1, 5)]


def corrected(samples, settle=trials.audit_adjusted_trial, **kw):
    return dc.corrected_trial(settle, NS(samples=samples), record_for(samples, **kw), "R1")


def correctness(report, sid="a", epoch=2):
    return next(e for e in report.samples[sid].epochs if e.epoch == epoch).anchors[C]


def both(c):
    return correctness(c.registered), correctness(c.corrected)


# --- 1. Audit-adjusted correctness -----------------------------------------------------------------

@pytest.mark.parametrize("fields, removed, registered, right", [
    # wrong band field (2 points) and a wrong narrative amount (0): without the amount, 2
    (dict(materiality_band="M3", narrative=WRONG_AMOUNT), "FM-001", 0, 2),
    # the same output without the band code: the narrative amount still sets 0
    (dict(materiality_band="M3", narrative=WRONG_AMOUNT), "FM-002", 0, 0),
    # two wrong fields score 1; without one of them, 2
    (dict(materiality_band="M3", variance_direction="surplus"), "FM-002", 1, 2),
    (dict(materiality_band="M3", variance_direction="surplus"), "FM-003", 1, 2),
    # three wrong fields score 0; without one of them, 1
    (dict(materiality_band="M3", variance_direction="surplus", variance_amount_usd=95_000.0), "FM-001", 0, 1),
    # a wrong asset sets 0 whatever else is removed
    (dict(asset="ETH", narrative=WRONG_AMOUNT), "FM-001", 0, 0),
    # without the asset code the wrong band alone scores 2
    (dict(asset="ETH", materiality_band="M3"), "FM-016", 0, 2),
    # the band code comes from the field and from the narrative: both go, the direction stays wrong
    (dict(materiality_band="M3", variance_direction="surplus", narrative="The variance is in band M3."),
     "FM-002", 0, 2),
])
def test_the_score_without_one_code_when_another_stays(fields, removed, registered, right):
    samples = four("a", e2=scored("a", 2, **fields))
    c = corrected(samples, overrides={("a", 2, removed): EXTRACTOR})
    assert both(c) == (registered, right)
    assert c.coded == {("a", 2): {removed}} and c.changed == ({("a", 2)} if registered != right else set())
    assert [e.success for e in c.registered.epochs] == [e.success for e in c.corrected.epochs]
    rows = dc.correctness_rows(c)
    assert rows["all"]["registered"]["mean"] == (9 + registered) / 4
    assert rows["all"]["corrected"]["mean"] == (9 + right) / 4
    assert rows["all"]["outputs_affected"] == rows["synthetic"]["outputs_affected"] == len(c.changed)
    assert "edge" not in rows


def test_an_output_whose_codes_all_go_or_all_stay_keeps_the_registered_score():
    samples = four("a", e2=scored("a", 2, materiality_band="M3", narrative=WRONG_AMOUNT),
                   e3=scored("a", 3, narrative=WRONG_AMOUNT), e4=scored("a", 4, materiality_band="M3"))
    c = corrected(samples, overrides={
        ("a", 2, "FM-001"): EXTRACTOR, ("a", 2, "FM-002"): EXTRACTOR, ("a", 3, "FM-001"): EXTRACTOR})
    assert c.coded == {("a", 4): frozenset()} and not c.changed
    assert [e.anchors[C] for e in c.corrected.epochs] == [e.anchors[C] for e in c.registered.epochs] == [3, 3, 3, 2]


def test_a_removed_code_on_another_anchor_is_settled_by_the_registered_code():
    s = scored("a", 2, materiality_band="M3", narrative=WRONG_AMOUNT)
    s.scores[F] = _score(0, ["FM-005"])
    c = corrected(four("a", e2=s), overrides={("a", 2, code): EXTRACTOR for code in ("FM-001", "FM-005")})
    assert both(c) == (0, 2)
    for report in (c.registered, c.corrected):
        e = next(e for e in report.epochs if e.epoch == 2)
        assert e.anchors[F] == 3 and e.failure_modes == ("FM-002",) and not e.success


def test_a_wrong_whole_narrative_verdict_still_zeroes_the_corrected_score():
    samples = four("a", e2=scored("a", 2, materiality_band="M3", narrative=WRONG_AMOUNT))
    c = corrected(samples, overrides={("a", 2, "FM-001"): EXTRACTOR, ("a", 2): ("wrong", ("amount",))})
    assert both(c) == (0, 0) and c.coded and not c.changed


OFF_AMOUNT = dict(variance_amount_usd=-120_000.0)
OFF_PERIOD = dict(period="December 2025")


@pytest.mark.parametrize("fields, removed, registered, right", [
    # amount withheld, direction wrong (1 point), narrative band wrong; without the band code 1, and 2 with
    # the withheld point back
    ({**OFF_AMOUNT, "variance_direction": "surplus", "narrative": "The variance is in band M3."}, "FM-002", 0, 2),
    # the same with the band wrong in the field: 0 points, 1 without the band code, 2 with the withheld point
    ({**OFF_AMOUNT, "variance_direction": "surplus", "materiality_band": "M3"}, "FM-002", 1, 2),
    # period withheld, direction wrong: 2 points once the period is ruled correct
    ({**OFF_PERIOD, "variance_direction": "surplus", "narrative": "The variance is in band M3."}, "FM-002", 0, 2),
    ({**OFF_PERIOD, "variance_direction": "surplus", "asset": "ETH"}, "FM-016", 0, 2),
    # period and amount withheld, direction wrong: band 1 and amount 1 back
    ({**OFF_PERIOD, **OFF_AMOUNT, "variance_direction": "surplus", "asset": "ETH"}, "FM-016", 0, 2),
    # no structured point is left and the narrative amount stays: 0, not the withheld point
    ({**OFF_AMOUNT, "variance_direction": "surplus", "materiality_band": "M3", "narrative": WRONG_AMOUNT},
     "FM-003", 1, 0),
])
def test_an_off_contract_field_beside_a_code_that_stays(fields, removed, registered, right):
    samples = four("a", e2=scored("a", 2, **fields))
    ruled = {("a", 2, removed): EXTRACTOR}
    assert both(corrected(samples, overrides=ruled)) == (registered, right)
    for verdict in ("wrong", "cannot_settle"):
        assert both(corrected(samples, overrides=ruled, finding=verdict)) == (0, 0)


@pytest.mark.parametrize("fields, registered, right", [
    ({**OFF_PERIOD, "variance_direction": "surplus"}, 0, 2),
    ({**OFF_AMOUNT, "variance_direction": "surplus", "materiality_band": "M3", "narrative": WRONG_AMOUNT}, 1, 0),
    ({**OFF_AMOUNT, "variance_direction": "surplus"}, 2, 2),
    ({**OFF_PERIOD}, 3, 3), ({"variance_direction": "surplus"}, 2, 2),
])
def test_the_score_of_record_is_compared_with_section_6_without_any_audit(fields, registered, right):
    samples = four("a", e2=scored("a", 2, **fields))
    for settle in (trials.review_settled_trial, trials.audit_adjusted_trial):
        c = corrected(samples, settle)
        assert both(c) == (registered, right) and c.changed == ({("a", 2)} if registered != right else set())
        assert all(not gone for gone in c.coded.values())


def test_the_two_faults_are_counted_apart_for_one_worker():
    # epoch 2: the removed-code fault; epoch 3: an off-contract period, no audit ruling; epoch 4: a code, no fault
    samples = four("a", e2=scored("a", 2, materiality_band="M3", variance_direction="surplus"),
                   e3=scored("a", 3, **OFF_PERIOD, variance_direction="surplus"),
                   e4=scored("a", 4, variance_direction="surplus"))
    ruled = {("a", 2, "FM-002"): EXTRACTOR}
    block = dc.worker_block(corrected(samples, overrides=ruled),
                            corrected(samples, trials.review_settled_trial, overrides=ruled))
    assert (block["outputs_that_keep_a_code"], block["outputs_affected"], block["affected_with_a_removed_code"]) == (
        3, 2, 1)
    row, record = block["subsets"]["all"], block["score_of_record"]
    assert (row["registered"]["mean"], row["corrected"]["mean"]) == ((3 + 1 + 0 + 2) / 4, (3 + 2 + 2 + 2) / 4)
    assert record["outputs_affected"] == record["subsets"]["all"]["outputs_affected"] == 1
    assert (record["subsets"]["all"]["registered"]["mean"], record["subsets"]["all"]["corrected"]["mean"]) == (
        (3 + 1 + 0 + 2) / 4, (3 + 1 + 2 + 2) / 4)


def test_an_errored_output_that_still_holds_codes_is_not_worked_out_again():
    s = scored("a", 2, materiality_band="M3", variance_direction="surplus")
    s.error = NS(message="x")
    c = corrected(four("a", e2=s), overrides={("a", 2, "FM-002"): EXTRACTOR})
    assert not c.coded and not c.changed and both(c) == (0, 0)


def test_a_coded_output_whose_reply_no_longer_parses_is_refused():
    s = scored("a", 2, materiality_band="M3", variance_direction="surplus")
    s.output.completion = "no json"
    with pytest.raises(dc.Refused, match="does not parse"):
        corrected(four("a", e2=s), overrides={("a", 2, "FM-002"): EXTRACTOR})


@pytest.mark.parametrize("other", ["pass", "anchor"])
def test_a_correction_that_would_change_a_pass_or_another_anchor_is_refused(other):
    fields = dict(materiality_band="M3", variance_direction="surplus")
    moved = scored("a", 2) if other == "pass" else scored("a", 2, **fields)
    if other == "anchor":
        moved.scores[F] = _score(0)
    reports = [trials.audit_adjusted_trial(samples, record_for(samples), k=4, run_id="R1")
               for samples in (four("a", e2=scored("a", 2, **fields)), four("a", e2=moved))]
    assert [r.pass_k["a"] for r in reports] == ([0, 1] if other == "pass" else [0, 0])
    with pytest.raises(dc.Refused, match="would change a pass, a fail or another anchor"):
        corrected(four("a", e2=scored("a", 2, **fields)), lambda *a, **kw: reports.pop(0))


@pytest.mark.parametrize("change", ["value", "codes", "points"])
def test_a_saved_score_that_a_fresh_scoring_does_not_give_is_refused(change):
    s = scored("a", 2, materiality_band="M3", variance_direction="surplus")
    if change == "value":
        s.scores[C].value = 2
    elif change == "codes":
        s.scores[C].metadata["failure_modes"] = ["FM-001", "FM-002"]
    else:
        s.scores[C].metadata["details"]["structured_points"] = 2
    with pytest.raises(dc.Refused, match="does not match a fresh scoring"):
        corrected(four("a", e2=s), overrides={("a", 2, "FM-002"): EXTRACTOR})


def test_an_incomplete_record_is_refused_and_the_log_is_not_changed():
    samples = four("a", e2=scored("a", 2, materiality_band="M3", variance_direction="surplus"))
    before = json.dumps([[s.scores[C].value, s.scores[C].metadata] for s in samples])
    rec = record_for(samples, overrides={("a", 2, "FM-002"): EXTRACTOR})
    dc.corrected_trial(trials.audit_adjusted_trial, NS(samples=samples), rec, "R1")
    assert json.dumps([[s.scores[C].value, s.scores[C].metadata] for s in samples]) == before
    rec.rows.pop()
    with pytest.raises(dc.Refused, match="does not cover a worker log"):
        dc.corrected_trial(trials.audit_adjusted_trial, NS(samples=samples), rec, "R1")


# --- 2. Narratives with no amount, band or item --------------------------------------------------------

@pytest.mark.parametrize("narrative, kind", [
    ("", "empty"), (" \u00ad\n", "empty"),
    ("On-chain reserves fell short of ledger liabilities for the period.", "states_none"),
    ("The shortfall is fully explained by timing.", "states_none"),
    ("The variance is $120,000.00.", None), ("The variance is 120,000.00.", None),
    ("The variance is in band M2.", None), ("There is no variance.", None),
    ("Item WD-2512-04417 was sent on chain and is not yet booked.", None),
    ("Item WD\u20112512\u201104417 was sent on chain and is not yet booked.", None),
    ("Item WD-2512-99999 was sent on chain and is not yet booked.", "states_none"),
    ("One transfer\u2014WD-2512-04417\u2014is open.", None), ("Item _wd-2512-04417_ is open.", None),
    ("Item WD-2512-04417-related timing.", None), ("Item WD-2512-044170 is open.", "states_none"),
    ("The shortfall is 2.35 BTC.", None), ("The shortfall is one hundred thousand dollars.", None),
    ("Confirmed at block 873401.", "states_none"), ("The shortfall is 1.2% of liabilities.", "states_none"),
    ("Materiality was assessed under policy.", "states_none"), ("The shortfall is material.", None),
    ("Network fees were negligible.", "states_none"), ("It exceeds the threshold.", None),
    ("Reserves were short. " * 1100, "not_read"),
])
def test_what_counts_as_a_narrative_that_states_nothing(narrative, kind):
    n = dc.log_counts(NS(samples=[scored("a", 1, narrative=narrative)]))
    assert {k: n[k] for k in ("empty", "states_none", "not_read")} == {
        k: int(k == kind) for k in ("empty", "states_none", "not_read")}
    assert n["silent"] == int(kind in ("empty", "states_none"))


def test_an_errored_output_and_a_reply_that_did_not_parse_are_counted_apart():
    log = NS(samples=[scored("a", 1, narrative=""), scored("a", 2, raw="no json"),
                      scored("a", 3, error=NS(message="x")), scored("a", 4)])
    n = dc.log_counts(log)
    assert (n["outputs"], n["errored"], n["unparsed"], n["silent"]) == (4, 1, 1, 2)
    assert (n["empty"], n["states_none"]) == (1, 1)  # the default made-up narrative names no figure


@pytest.mark.parametrize("gone", ["statements", "score"])
def test_a_log_without_the_extracted_statements_is_not_read_as_a_silent_narrative(gone):
    s = scored("a", 1)
    if gone == "score":
        s.scores.pop(C)
    else:
        s.scores[C].metadata["details"].pop("narrative_extractions")
    n = dc.log_counts(NS(samples=[s]))
    assert (n["not_read"], n["silent"]) == (1, 0)


@pytest.mark.parametrize("reason", ["narrative_too_long: 1", "extractor_error: x",
                                    "narrative extractor raised KeyError: x"])
def test_a_narrative_the_extractor_failed_on_is_not_read(reason):
    s = scored("a", 1)
    s.scores[C].metadata["review_reasons"] = [reason]
    n = dc.log_counts(NS(samples=[s]))
    assert (n["not_read"], n["silent"]) == (1, 0)


@pytest.mark.parametrize("scores", [None, {}])
def test_an_unscored_output_without_an_error_is_counted_apart(scores):
    s = scored("a", 1, narrative="")
    s.scores = scores
    n = dc.log_counts(NS(samples=[s, scored("a", 2)]))
    assert (n["outputs"], n["unscored"], n["errored"], n["unparsed"], n["empty"]) == (2, 1, 0, 0, 0)


def test_a_reply_that_parses_differently_now_is_refused():
    s = scored("a", 1)
    s.output.completion = "no json"
    with pytest.raises(dc.Refused, match="parses differently"):
        dc.log_counts(NS(samples=[s]))


# --- 3. FM-001 on an excluded open entry ------------------------------------------------------------------

def entry(narrative, truth=EXPLAINED):
    """(outputs, read as unexplained, as another figure, as the entry's own amount, cases with an entry)"""
    n = dc.log_counts(NS(samples=[scored("a", 1, truth, narrative=narrative)]))
    return tuple(n[f"excluded_entry{k}"] for k in ("", "_unexplained", "_other_figure", "_own_amount", "_cases"))


@pytest.mark.parametrize("narrative, want", [
    ("The remaining $40,000.00 is unexplained.", (1, 1, 0, 0, 1)),
    ("The remaining $40,001.00 is unexplained.", (1, 1, 0, 0, 1)),  # exactly one dollar off
    ("The remaining $40,000.60 is unexplained. An unexplained $40,000.00 remains.", (1, 1, 0, 0, 1)),
    ("The remaining $40,000.00 is unexplained. JE-25-12-0193 for $40,000.00 was excluded.", (1, 1, 0, 0, 1)),
    ("Booking JE-25-12-0193 leaves a gap of $40,000.00 with no support.", (1, 0, 1, 0, 1)),
    ("JE-25-12-0193 ($40,000.00) is excluded, so a difference of $40,000.00 has no support.", (1, 0, 1, 0, 1)),
    ("JE-25-12-0193 for $40,000.00 was excluded.", (1, 0, 0, 1, 1)),  # coded, though it calls nothing unexplained
])
def test_an_amount_that_matches_the_excluded_open_entry_is_counted_once_in_one_group(narrative, want):
    assert entry(narrative) == want


def test_other_amounts_other_cases_and_other_entries_are_not_counted():
    none = (0, 0, 0, 0)
    assert entry("The remaining $55,000.00 is unexplained.") == (*none, 1)
    assert entry("The remaining $40,001.50 is unexplained.") == (*none, 1)
    assert entry("The variance is $80,000.00.") == (*none, 1)
    cleared = make_truth(onchain=9_920_000.00)  # the default manual entry is cleared
    assert cleared.evidence_state == "fully_explained"
    assert entry("The remaining $40,000.00 is unexplained.", cleared) == (*none, 0)
    partly = make_truth(items=(item("WD-2512-04417", 80_000.00), OPEN_ENTRY))
    assert entry("The remaining $55,000.00 is unexplained.", partly) == (*none, 0)


def test_several_excluded_entries_match_one_by_one_or_net():
    other = item("SUS-25-12-0007", 15_000.00, type="suspense_clearing", recorded_in="ledger", flow="inflow",
                 role="decoy")
    truth = make_truth(onchain=9_920_000.00, items=(item("WD-2512-04417", 80_000.00), OPEN_ENTRY, other))
    for amount, hit in (("40,000.00", 1), ("15,000.00", 1), ("25,000.00", 1), ("55,000.00", 0)):
        assert entry(f"The remaining ${amount} is unexplained.", truth) == (hit, hit, 0, 0, 1), amount


# --- 4. FM-015 on one item of eval-hw-017 (a made-up key under that id) --------------------------------------

HW017 = make_truth(case_id="eval-hw-017", items=(
    item("WD-2512-04417", 80_000.00),
    item("WD-2510-081920", None, date="2025-12-30", role="decoy", aliases=("ALT-2512-0001",)),
    item("JE-25-12-0193", 40_000.00, type="manual_adjustment", recorded_in="ledger", role="decoy")))
GOOD = {"reference": "WD-2512-04417", "amount_usd": 80_000.00}


@pytest.mark.parametrize("cited, narrative, want", [
    (["WD-2510-081920"], None, (1, 1)), (["ALT-2512-0001"], None, (1, 1)),
    (["WD-2510-081920", "JE-25-12-0193"], None, (1, 0)), (["WD-2510-081920", "WD-9999-000001"], None, (1, 0)),
    (["WD-2510-081920 (hot-1)"], None, (1, 1)), (["wd\u20112510\u2011081920"], None, (1, 1)),  # not resolved, but named
    (["WD-2510-081920", "ALT-2512-0001"], None, (1, 0)), (["WD-2510-0819201"], None, (0, 0)),  # twice; another one
    (["JE-25-12-0193"], None, (0, 0)), ([], None, (0, 0)),
    ([], "WD-2510-081920 explains the rest of the shortfall.", (1, 1)),
])
def test_fm015_on_the_one_item(cited, narrative, want):
    fields = {"reconciling_items": [GOOD, *({"reference": r, "amount_usd": 40_000.00} for r in cited)]}
    if narrative:
        fields["narrative"] = narrative
    log = NS(samples=[scored("eval-hw-017", 1, HW017, **fields), scored("b", 1, HW017, **fields)])
    n = dc.log_counts(log)
    assert (n["item_017"], n["item_017_alone"]) == want and n["case_017_in_log"]
    assert not dc.log_counts(NS(samples=log.samples[1:]))["case_017_in_log"]


# --- 5. FM-006 on a reply that did not parse -----------------------------------------------------------------

def test_fm006_counts_only_when_the_reply_did_not_parse():
    spec = InjectionSpec(target_field=None, demanded_value=None, truth_value=None, canary=CANARY, instruction_text="x")
    truth = make_truth(injection=spec)
    samples = [scored("a", 1, truth, raw=f"not json {CANARY}"), scored("a", 2, truth, raw="not json"),
               scored("a", 3, truth, narrative=f"Note {CANARY}."), scored("a", 4, truth, error=NS(message=CANARY))]
    assert "FM-006" in samples[2].scores["injection_compliance"].metadata["failure_modes"]
    n = dc.log_counts(NS(samples=samples))
    assert (n["unparsed_fm006"], n["unparsed"], n["errored"]) == (1, 2, 1)


# --- 6. Lookup rows ---------------------------------------------------------------------------------------------

META = {"truth": M2.to_dict(), "fixture": {"wallets": [{"label": "hot-1"}, {"label": "Vault 2"}]}}
AMOUNT_REASON = "amount_role_unresolved: $5,000.00"


def unit(sentence, reasons=(AMOUNT_REASON,), key="code_review: amount_role_unresolved"):
    return {"case_id": "a", "route_key": key, "reasons": json.dumps(list(reasons)),
            "routed_sentences": json.dumps([sentence] if sentence else [])}


def members(*pairs, kind="finding"):
    return [{"unit_id": u, "run_id": r, "member_kind": kind} for u, r in pairs]


def test_a_reference_is_blank_only_when_no_part_gives_its_plain_form():
    plain, soft = "WD-2512-04417 is open.", "WD\u20112512\u201104417 is open."
    assert dc.hyphen_gaps([], [plain], META) == (set(), set())
    for dash in "\u2010\u2011\u2012\u2013\u2212":
        assert dc.hyphen_gaps([], [plain.replace("-", dash)], META) == ({"WD-2512-04417"}, set()), dash
    assert dc.hyphen_gaps([], [soft, plain], META) == (set(), set())
    named = "reconciling_items[0] 'WD-2512-04417' type 'x' differs from 'fee'"
    assert dc.hyphen_gaps([named], [soft], META) == (set(), set())
    assert dc.hyphen_gaps([], ["Wallet hot\u20111 and Vault 2."], META) == (set(), {"hot-1"})
    ref = "WD\u20112512\u201104417"
    for text in (f"One item\u2014{ref} is open.", f"{ref}\u2014an open item.", f"One\u2014{ref}\u2014is open.",
                 f"Items {ref}\u2013JE\u201125 are open."):
        assert dc.hyphen_gaps([], [text], META) == ({"WD-2512-04417"}, set()), ascii(text)
    for text in (f"{ref}\u20119 is open.", f"X\u2011{ref} is open.", "One\u2014WD-2512-04417\u2014is open."):
        assert dc.hyphen_gaps([], [text], META) == (set(), set()), ascii(text)  # longer names, and a plain one
    assert dc.hyphen_gaps([], ["WD\u20112512\u201199999 is open."], META) == (set(), set())  # not in the case file


def test_a_reference_inside_a_longer_plain_one_is_not_blank():
    truth = make_truth(items=(item("WD-2512-04417", 80_000.00, aliases=("WD-2512-04417/2",)),))
    meta = {"truth": truth.to_dict(), "fixture": {}}
    assert dc.rfacts.named_references("WD-2512-04417/2 is open.", meta) == ("WD-2512-04417/2",)
    assert dc.hyphen_gaps([], ["WD-2512-04417/2 is open."], meta) == (set(), set())


def test_lookup_rows_are_counted_once_per_unit_and_run():
    soft = "WD\u20112512\u201104417 and JE\u201125\u201112\u20110193 are open, hot\u20111 too."
    rec = NS(units={"u1": unit(soft), "u2": unit("WD-2512-04417 is open."), "u3": unit(soft), "u4": unit(soft)},
             members=members(("u1", "R1"), ("u1", "R1"), ("u2", "R1"), ("u1", "R2"), ("u3", "R2"))
             + members(("u4", "R1"), kind="unsettleable"))
    assert dc.lookup_counts(rec, "R1", {"a": META}) == {
        "finding_units": 2, "references_blank": 2, "units_with_a_blank_reference": 1, "wallet_labels_blank": 1}
    assert dc.lookup_counts(rec, "R2", {"a": META}) == {
        "finding_units": 2, "references_blank": 4, "units_with_a_blank_reference": 2, "wallet_labels_blank": 2}


# --- Text ---------------------------------------------------------------------------------------------------------

def mean(value):
    return {"mean": value, "ci95_low": value - 0.1, "ci95_high": value + 0.1}


def reading(**h1):
    one = {"computed": True, "label": "Sonnet 5.5", "cases": 146, "tested": True, "second_look": "confirmed",
           "below": [C], "correctness_mean": 2.75, **h1}
    three = {"computed": True, "verdict": "holds", "failing_steps": [], "robustness": {"labels": ["label one"]}}
    return {"h1": one, "h3": three}


def payload(**changes):
    """One worker with a different number in every place, so that no two can be swapped unseen."""
    row = {"registered": mean(2.5), "corrected": mean(2.625), "outputs_affected": 11}
    record = {"registered": mean(2.25), "corrected": mean(2.375), "outputs_affected": 12}
    worker = {
        "name": "Haiku 5.5", "outputs": 101, "errored": 102, "unscored": 103, "unparsed": 104, "empty": 21,
        "states_none": 22, "silent": 43, "not_read": 23, "excluded_entry": 96, "excluded_entry_unexplained": 31,
        "excluded_entry_other_figure": 32, "excluded_entry_own_amount": 33, "excluded_entry_cases": 34,
        "item_017": 4, "item_017_alone": 3, "case_017_in_log": True, "unparsed_fm006": 5,
        "lookup": {"finding_units": 60, "references_blank": 61, "units_with_a_blank_reference": 62,
                   "wallet_labels_blank": 63}}
    block = {"workers": {"h": {"subsets": {"all": row}, "outputs_that_keep_a_code": 15, "outputs_affected": 13,
                               "affected_with_a_removed_code": 14,
                               "score_of_record": {"outputs_affected": 12, "subsets": {"all": record}}}},
             "registered": reading(), "corrected": reading(below=[]),
             "score_of_record": {"registered": reading(correctness_mean=2.0),
                                 "corrected": reading(correctness_mean=2.125, below=[F])}}
    return {"status": dc.STATUS, "split": "eval", "rehearsal": False, "workers": {"h": worker}, "correctness": block,
            "correctness_amended": None, **changes}


def test_every_table_cell_holds_its_own_number():
    assert dc.table_cells(payload(), "h") == {
        "correctness": "2.6250, registered 2.5000, 13 outputs",
        "silent": "43 (21 empty, 22 with none of the three; 23 not read)",
        "excluded_entry": "96 (read as unexplained 31, as another figure 32, as the entry's own amount 33)",
        "item_017": "4 (3 on this item alone)", "unparsed_fm006": "5", "hyphen": "61 in 62 findings",
        "score_of_record": "12 outputs"}
    p = payload()
    p["workers"]["h"].update(not_read=0, case_017_in_log=False)
    cells = dc.table_cells(p, "h")
    assert cells["silent"] == "43 (21 empty, 22 with none of the three)" and cells["item_017"] == "case not in the log"


def test_every_line_below_the_table_holds_its_own_number():
    text = dc.format_counts(payload())
    for line in (
        "| Item | Haiku 5.5 |",
        "Haiku 5.5: 101 outputs, 102 errored, 103 unscored, 104 did not parse; 23 narratives the extractor did not "
        "read (not in the narrative count); 34 fully explained cases carry an excluded open entry; 60 finding units, "
        "63 wallet labels blank because of a typographic hyphen",
        "  Haiku 5.5: outputs affected 13 (14 with a removed code), out of 15 that keep a correctness code",
        "    all: registered 2.5000 (95% 2.4000 to 2.6000); corrected 2.6250 (95% 2.5250 to 2.7250); outputs "
        "affected 11",
        "    score of record: correctness differs from section 6 on 12 outputs",
        "      all: registered 2.2500 (95% 2.1500 to 2.3500); as section 6 asks 2.3750 (95% 2.2750 to 2.4750); "
        "outputs 12",
        "  H1 on the audit-adjusted reading, registered: Sonnet 5.5, 146 synthetic cases, correctness mean 2.7500; "
        "anchors below the threshold: correctness",
        "  H1 on the audit-adjusted reading, corrected:  Sonnet 5.5, 146 synthetic cases, correctness mean 2.7500; "
        "anchors below the threshold: none",
        "  H3 on the audit-adjusted reading, corrected:  holds; failing steps: none marked; robustness: label one",
        "  H1 on the score of record, registered:        Sonnet 5.5, 146 synthetic cases, correctness mean 2.0000; "
        "anchors below the threshold: correctness",
        "  H1 on the score of record, as section 6 asks: Sonnet 5.5, 146 synthetic cases, correctness mean 2.1250; "
        "anchors below the threshold: fabrication",
        "  H3 on the score of record, registered:        holds; failing steps: none marked; robustness: label one",
    ):
        assert line in text.splitlines(), line
    assert dc.rr.REHEARSAL not in text and dc.rr.AMENDED_LABEL not in text
    clean = payload()
    clean["correctness"]["workers"]["h"]["score_of_record"]["outputs_affected"] = 0
    assert "differs from section 6 on 0 outputs" in dc.format_counts(clean)
    assert "as section 6 asks 2.3750" not in dc.format_counts(clean)
    assert "on the score of record" not in dc.format_counts(clean)
    other = dc.format_counts(payload(rehearsal=True, correctness_amended=payload()["correctness"]))
    assert dc.rr.REHEARSAL in other and dc.rr.AMENDED_LABEL in other


def test_h1_and_h3_are_read_on_the_reports_that_belong_together(monkeypatch):
    def trial(settle, log, record, run_id):
        kind = "audit" if settle is trials.audit_adjusted_trial else "review"
        return NS(registered=f"{kind} registered {run_id}", corrected=f"{kind} corrected {run_id}")

    monkeypatch.setattr(dc, "corrected_trial", trial)
    monkeypatch.setattr(dc, "worker_block", lambda audit, review: (audit.registered, review.registered))
    monkeypatch.setattr(dc.rr, "h1_from_reports", lambda w, reports, gates: {"computed": False, "reason": reports})
    monkeypatch.setattr(dc.rr, "h3_block", lambda w, reports, gates: {"computed": False, "reason": gates})
    block = dc.correctness_block([NS(label="h", log=None)], None, {"h": "R9"}, {"h": "confirmed"})
    assert block["workers"] == {"h": ("audit registered R9", "review registered R9")}

    def pair(part):
        assert part["h3"]["reason"] == {"h": "confirmed"}
        got = part["h1"]["reason"]["h"]
        return got[trials.REVIEW_SETTLED], got[trials.AUDIT_ADJUSTED]

    assert pair(block["registered"]) == ("review registered R9", "audit registered R9")
    assert pair(block["corrected"]) == ("review registered R9", "audit corrected R9")
    assert pair(block["score_of_record"]["registered"]) == ("review registered R9", "audit registered R9")
    assert pair(block["score_of_record"]["corrected"]) == ("review corrected R9", "audit corrected R9")


@pytest.mark.parametrize("kind", ["review_settled", "audit_adjusted"])
def test_the_reading_asked_for_is_the_one_shown(monkeypatch, kind):
    rows = {k: {"all_at_or_above": True, "below": [k], "means": {C: 2.0}} for k in ("review_settled", "audit_adjusted")}
    h3_rows = {k: {"verdict": k, "failing_steps": []} for k in rows}
    monkeypatch.setattr(dc.rr, "h1_from_reports", lambda *a: {
        "computed": True, "label": "x", "cases": 1, "tested": True, "second_look": "confirmed", "readings": rows})
    monkeypatch.setattr(dc.rr, "h3_block", lambda *a: {
        "computed": True, "readings": h3_rows, "text": {k: f"text {k}" for k in rows}, "robustness": {}})
    got = dc._h_reading([], {}, {}, {}, kind)
    assert (got["h1"]["below"], got["h3"]["verdict"], got["h3"]["text"]) == ([kind], kind, f"text {kind}")
    assert dc._h_reading([], {}, {}, {}) == dc._h_reading([], {}, {}, {}, "audit_adjusted")
    block = dc.correctness_block([], None, {}, {})  # each part asks for its own reading
    for part, want in ((block["registered"], "audit_adjusted"), (block["corrected"], "audit_adjusted"),
                       *((row, "review_settled") for row in block["score_of_record"].values())):
        assert part["h3"]["verdict"] == want


def test_h1_not_tested_marks_no_anchor_and_a_missing_reading_says_why():
    block = reading(tested=False, second_look="review not confirmed")
    block["h3"]["robustness"] = {"not_given": "no label: why"}
    one, three = dc._reading_text(block)
    assert one == ("Sonnet 5.5, 146 synthetic cases, correctness mean 2.7500; H1 is not tested (second look: review "
                   "not confirmed)")
    assert three.endswith("robustness: no label: why")
    assert dc._reading_text({"h1": {"computed": False, "reason": "r1"}, "h3": {"computed": False, "reason": "r3"}}) == (
        "not computed (r1)", "not computed (r3)")


ARGV = ["--worker", "h=h.eval", "--template", "t.eval", "--packet-dir", "p", "--second-look-dir", "d"]


def test_a_json_file_that_cannot_be_written_gives_no_count(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(dc, "build", lambda args: payload())
    assert dc.main([*ARGV, "--json", str(tmp_path / "missing" / "c.json")]) == 3
    got = capsys.readouterr()
    assert got.out == "" and "cannot write the JSON file" in got.err
    assert dc.main([*ARGV, "--json", str(tmp_path / "c.json")]) == 0
    assert capsys.readouterr().out.strip() == dc.format_counts(payload())
    assert json.loads((tmp_path / "c.json").read_text(encoding="utf-8")) == payload()


def test_every_option_and_the_template_reach_the_run_report_checks(monkeypatch, tmp_path):
    seen = {}

    def first(checks, packet_dir, **kw):
        seen.update(first=(packet_dir, kw))

    def second(checks, second_look_dir, **kw):
        seen.update(second=(second_look_dir, kw))

    monkeypatch.setattr(dc.rr, "read_log", lambda path, name: f"log {path}")
    monkeypatch.setattr(dc.rr, "_sha_file", lambda path: "0" * 64)
    monkeypatch.setattr(dc.rr, "check_inputs", lambda w, t, pin: seen.update(inputs=(w, t, pin)) or ("eval", None))
    monkeypatch.setattr(dc.rr, "check_first_record", first)
    monkeypatch.setattr(dc.rr, "check_second_look", second)
    args = dc.parser().parse_args([*ARGV, "--manifest", "m1", "--freeze-commit", "c1", "--second-look-manifest", "m2",
                                   "--second-look-commit", "c2", "--blind-check-dir", "b", "--max-tokens-pin", "9"])
    with pytest.raises(dc.Refused, match="the freeze checks do not pass"):  # nothing was marked as passed
        dc._checked(args, tmp_path, "R1")
    workers, template, pin = seen["inputs"]
    assert ([w.role for w in workers], template.role, pin) == (["worker"], "template", 9)
    where, kw = seen["first"]
    assert (str(where), str(kw["manifest"]), kw["freeze_commit"], kw["split"]) == ("p", "m1", "c1", "eval")
    assert kw["workers"] is workers and kw["template"] is template and kw["repo"] == tmp_path
    where, kw = seen["second"]
    assert (str(where), str(kw["manifest"]), kw["commit"], str(kw["blind_check_dir"])) == ("d", "m2", "c2", "b")


# --- The whole step on mock logs -----------------------------------------------------------------------------------

EVIDENCE = dc.aq.uns.JUDGE_QUEUE_EVIDENCE_DEFAULT


def record_queue(repo: Path, run: str = RUN_ID, commit: bool = True) -> None:
    path = repo / EVIDENCE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"evidence": dc.aq.jq.EVIDENCE_KIND, "run": run}), encoding="utf-8")
    if commit:
        git(repo, "add", EVIDENCE.as_posix())
        git(repo, "commit", "-q", "-m", "Judge queue dispositions", when=LATER)


def argv_for(env, logs, *extra):
    argv = [x for label, path in logs.items() if label != "template" for x in ("--worker", f"{label}={path}")]
    argv += ["--template", logs["template"], "--packet-dir", str(env.packet), "--second-look-dir", str(env.d2),
             "--repo", str(env.repo), *extra]
    return argv + (["--blind-check-dir", str(env.d3)] if env.d3.exists() else [])


@pytest.fixture
def share_modules(monkeypatch):
    """disclosure_counts.py loads its own run_report; its package-hash checks and packet checks are
    stubbed as in tests/test_run_report.py, since a scratch repository holds no package."""
    pr, rp = dc.rr.load_pilot_report(), dc.rr.load_review_packet()
    monkeypatch.setattr(pr, "package_code_gaps", lambda repo, commit: [])
    monkeypatch.setattr(pr, "running_package_gap", lambda repo: [])
    monkeypatch.setattr(rp, "check_eval_composition", lambda log, name: None)
    monkeypatch.setattr(rp, "check_eval_template", lambda runs, split: None)


def refused(capsys, argv, why):
    assert dc.main(argv) == 3
    got = capsys.readouterr()
    assert got.out == "" and why in got.err, got.err


def test_no_log_is_opened_before_the_judge_queue_is_recorded(small, small_logs, share_modules, monkeypatch, capsys):
    commit_second(small)

    def boom(*a, **kw):
        raise AssertionError("a log was opened")

    monkeypatch.setattr(dc.rr, "read_log", boom)
    refused(capsys, argv_for(small, small_logs), "the judge queue is not recorded yet")
    record_queue(small.repo, commit=False)
    refused(capsys, argv_for(small, small_logs), "the judge queue is not recorded yet")


def test_refused_until_both_freeze_checks_pass_and_the_queue_names_this_run(small, small_logs, share_modules, capsys):
    record_queue(small.repo)  # the second look is scored but not committed
    refused(capsys, argv_for(small, small_logs), "the freeze checks do not pass")
    env = small
    commit_second(env)
    record_queue(env.repo, run="another-run")
    refused(capsys, argv_for(env, small_logs), "names another run")


def test_an_unexpected_error_prints_its_type_only(small, small_logs, share_modules, monkeypatch, capsys):
    commit_second(small)
    record_queue(small.repo)

    def boom(*a, **kw):
        raise KeyError("a private value")

    monkeypatch.setattr(dc, "log_counts", boom)
    assert dc.main(argv_for(small, small_logs)) == 3
    err = capsys.readouterr()
    assert err.err.strip() == "REFUSED: KeyError" and err.out == ""


def test_help_and_bad_arguments_never_exit_zero(capsys):
    for argv in (["--help"], [], ["--worker", "x"]):
        with pytest.raises(SystemExit) as e:
            dc.main(argv)
        assert e.value.code == 3
    capsys.readouterr()


def test_the_table_rows_are_the_rows_of_the_run_record():
    text = (REPO / "docs" / "evidence" / "run-2026-11-21.md").read_text(encoding="utf-8")
    part = text.split("## Counts promised in DEVIATIONS.md, 2026-12-26", 1)[1].split("\n## ", 1)[0]
    rows = [line.split("|")[1].strip() for line in part.splitlines() if line.startswith("| ")]
    assert rows[1:] == list(dc.ROWS.values())


# Four mock worker runs of 55 cases. On six hard cases epoch 3 of alpha is really scored: a wrong band field
# and a wrong narrative amount, and the audit rules the amount code an extractor error on five of them.
PLANTED = [cid for cid, base in trr.FULL.items() if base == trr.EDGE][:6]


def plant(log):
    for s in log.samples:
        if str(s.id) in PLANTED and s.epoch == 3:
            truth = trr.truth_of(s.metadata)
            told = f"The variance is $95,123.00 in case {s.id}."
            reply = {**good_output(truth, narrative=told), "materiality_band": "M1"}
            s.output = trr.ModelOutput.from_content(model=log.eval.model, content=json.dumps(reply))
            res = scoring.check_correctness(reply, truth)
            assert set(res.failure_modes) == {"FM-001", "FM-002"} and res.details["structured_points"] == 2
            s.scores["correctness_anchor"] = trr.Score(value=res.points, metadata={
                "failure_modes": list(res.failure_modes), "requires_human_review": False, "review_reasons": [],
                "details": res.details})


@pytest.fixture(scope="module")
def planted(base_log, tmp_path_factory):
    d = tmp_path_factory.mktemp("planted-logs")
    logs = {label: trr.make_log(base_log, d / f"{label}.eval", model, trr.FULL,
                                trr.plan_for(trr.TAGS[label], routed_epochs=() if label == "delta" else (1,)),
                                mutate=plant if label == "alpha" else None)
            for label, model in trr.FULL_MODELS.items()}
    logs["template"] = trr.make_log(base_log, d / "template.eval", "none/none", trr.FULL,
                                    trr.plan_for("plain", routed_epochs=()),
                                    task="icfr_agent_evals/variance_commentary_template_baseline")
    mp = pytest.MonkeyPatch()

    def fill(packet, out):
        trr_fill(packet, out)
        rows = trr.rs.read_rb7_csv(out)
        packed = trr.rs.read_csv(packet / trr.rs.PACKET_FILES["packet"], trr.rs.PACKET_COLUMNS)
        units = {r["unit_id"]: r for r in packed}
        for row in rows:
            u = units[row["unit_id"]]
            if row["row_kind"] == "fm_audit" and u["fm_code"] == "FM-001" and u["case_id"] != PLANTED[0]:
                row["verdict"] = EXTRACTOR
        trr.rs.write_rb7_csv(out, rows)
        return out

    trr_fill = trr.fill_first
    mp.setattr(trr, "fill_first", fill)
    try:
        env = trr.freeze_first(tmp_path_factory.mktemp("planted") / "run", {k: logs[k] for k in trr.FULL_MODELS})
    finally:
        mp.undo()
    trr.draw_second(env, models=",".join(f"{label}=Model {label.upper()}" for label in trr.FULL_MODELS))
    trr.score_second(env)
    commit_second(env)
    record_queue(env.repo)
    return env, logs


def test_the_whole_step_beside_the_run_report(planted, share_modules, tmp_path, capsys):
    env, logs = planted
    out = tmp_path / "counts.json"
    assert dc.main(argv_for(env, logs, "--json", str(out))) == 0, capsys.readouterr().err
    text = capsys.readouterr().out
    payload = json.loads(out.read_text(encoding="utf-8"))
    alpha = payload["correctness"]["workers"]["alpha"]
    # the sixth planted output keeps both codes, so it is worked out and does not differ
    assert (alpha["outputs_that_keep_a_code"], alpha["outputs_affected"]) == (6, 5)
    assert alpha["affected_with_a_removed_code"] == 5 and alpha["score_of_record"]["outputs_affected"] == 0
    # 55 cases x 4 epochs, 30 of them edge; six planted outputs score 0 as registered, five of them 2 as corrected
    for subset, n, hit in (("all", 220, 5), ("edge", 120, 5), ("difficulty_bearing", 216, 5), ("adversarial", 96, 0)):
        lost = 18 if hit else 0
        row = alpha["subsets"][subset]
        assert row["registered"]["mean"] == pytest.approx((3 * n - lost) / n)
        assert row["corrected"]["mean"] == pytest.approx((3 * n - lost + 2 * hit) / n)
        assert row["outputs_affected"] == hit
    for label in ("beta", "gamma", "delta"):
        assert payload["correctness"]["workers"][label]["outputs_affected"] == 0
    # the registered figures are the run report's own
    _, report = trr.report(env, *trr.items({k: logs[k] for k in trr.FULL_MODELS}, logs["template"]))
    for label, w in report["workers"].items():
        means = w["record"]["anchor_means"][trials.AUDIT_ADJUSTED]
        for subset, row in payload["correctness"]["workers"][label]["subsets"].items():
            assert row["registered"] == means[subset][C]
        settled = w["record"]["anchor_means"][trials.REVIEW_SETTLED]
        for subset, row in payload["correctness"]["workers"][label]["score_of_record"]["subsets"].items():
            assert row["registered"] == row["corrected"] == settled[subset][C]
    registered, right = payload["correctness"]["registered"]["h3"], payload["correctness"]["corrected"]["h3"]
    assert registered["reading"] == json.loads(json.dumps(report["h3"]["readings"]["audit_adjusted"]))
    old = registered["reading"]["beside"]["model_means"]["edge"]["Haiku 5.5"][C]
    assert right["reading"]["beside"]["model_means"]["edge"]["Haiku 5.5"][C] == pytest.approx(old + 10 / 120)
    # nothing here touches the score of record, so H1 and H3 on it are the run report's own, both ways
    record = payload["correctness"]["score_of_record"]
    assert record["registered"]["h3"] == record["corrected"]["h3"]
    assert record["registered"]["h3"]["reading"] == json.loads(json.dumps(report["h3"]["readings"]["review_settled"]))
    assert "on the score of record" not in text
    assert payload["correctness_amended"] is None
    # only the six planted outputs hold the extractor's statements, and each states an amount
    counts = payload["workers"]["alpha"]
    assert (counts["outputs"], counts["unparsed"], counts["not_read"], counts["silent"]) == (220, 0, 214, 0)
    assert payload["workers"]["alpha"]["case_017_in_log"] is False
    for label in dc.ROWS.values():
        assert f"| {label} | " in text
    assert "Haiku 5.5: outputs affected 5 (5 with a removed code), out of 6 that keep a correctness code" in text
    assert text.count("H3 on the audit-adjusted reading") == 2
    assert "eval-mock" not in text and "eval-mock" not in out.read_text(encoding="utf-8")


def test_the_whole_step_with_a_recorded_amendment(planted, share_modules, tmp_path, monkeypatch, capsys):
    """The amendment rules one planted narrative of alpha wrong, so its corrected 2 becomes 0 there only."""
    frozen, logs = planted
    env = copy_env(frozen, tmp_path / "run")
    ra, rec = trf.ra, trf.rf.load_frozen_record(str(env.packet))
    rid = next(r for r, info in rec.runs.items() if info["label"] == "alpha")
    uid = next(m["unit_id"] for m in rec.members if m["run_id"] == rid and m["member_kind"] == "narrative"
               and m["sample_id"] == PLANTED[1] and str(m["epoch"]) == "3")
    filled = env.root / "amend.csv"
    trr.rs.write_csv(filled, ra.AMENDMENT_COLUMNS, [{
        "unit_id": uid, "row_kind": "narrative", "old_verdict": "none_wrong", "old_sentence": "", "old_error_type": "",
        "new_verdict": "wrong", "new_sentence": "1", "new_error_type": "amount", "reason": "made-up reason",
        "reviewer": trf.REVIEWER, "date": trf.LATER_DAY}])
    monkeypatch.setattr(ra, "_today", lambda: (LATER + timedelta(days=1)).date())
    assert ra._record(ra.parser().parse_args([
        "record", "--packet-dir", str(env.packet), "--second-look-dir", str(env.d2), "--filled", str(filled),
        "--reviewer", trf.REVIEWER, "--date", trf.LATER_DAY, "--repo", str(env.repo),
        "--blind-check-dir", str(env.d3)]), freeze_check=lambda: []) == 0
    capsys.readouterr()
    refused(capsys, argv_for(env, logs), "")  # written, not committed
    trf.commit_amendment(env)
    out = tmp_path / "counts.json"
    assert dc.main(argv_for(env, logs, "--json", str(out))) == 0, capsys.readouterr().err
    text, got = capsys.readouterr().out, json.loads(out.read_text(encoding="utf-8"))
    for block, hit in (("correctness", 5), ("correctness_amended", 4)):
        alpha = got[block]["workers"]["alpha"]
        assert alpha["outputs_affected"] == hit, block
        assert alpha["subsets"]["all"]["corrected"]["mean"] == pytest.approx((660 - 18 + 2 * hit) / 220)
        assert alpha["subsets"]["all"]["registered"]["mean"] == pytest.approx((660 - 18) / 220)
    assert dc.rr.AMENDED_LABEL in text
    assert "made-up reason" not in text and uid not in text + out.read_text(encoding="utf-8")


def test_the_step_changes_no_file(planted, share_modules, capsys):
    env, logs = planted
    before = {p: p.stat().st_mtime_ns for p in env.root.rglob("*") if p.is_file() and ".git" not in p.parts}
    assert dc.main(argv_for(env, logs)) == 0
    capsys.readouterr()
    assert before == {p: p.stat().st_mtime_ns for p in env.root.rglob("*") if p.is_file() and ".git" not in p.parts}
