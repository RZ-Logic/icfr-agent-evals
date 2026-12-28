"""scripts/disclosure_counts.py: the counts promised in DEVIATIONS.md, 2026-12-26 and 2026-12-27.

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
from casefactory import good_output, item, make_truth, other_wallet, scope_wallet, tx_hash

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

from icfr_agent_evals import h3, regression, scoring, settlement, trials  # noqa: E402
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
    row, record = block["subsets"]["all"], block["review_settled"]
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
    ("The shortfall is 2.35 BTC.", None), ("The shortfall is 2.35 btc.", None), ("Pending 2 Btc.", None),
    ("Pending BTC 2.35.", None), ("Pending btc 1,200 at the cutoff.", None), ("Pending (2.35BTC).", None),
    ("Net -2.35 BTC at the cutoff.", None), ("Pending 2 USDC.", "states_none"),  # not an asset of the case
    ("Confirmed at block 873401 BTC.", "states_none"), ("Seen at block height 873401 BTC.", "states_none"),
    ("Auto-close at 424242 BTC mainnet.", "states_none"), ("The 2.35 BTC mainnet transfer is open.", None),
    ("The Hot-1 BTC wallet is in scope.", "states_none"), ("The December 2025 BTC review is done.", "states_none"),
    ("Status of BTC 31 December 2025.", "states_none"), ("Status of BTC 2025-12.", "states_none"),
    ("Reserves cover BTC 98.8% of the total.", "states_none"),
    ("The shortfall is one hundred thousand dollars.", None),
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


def test_a_log_without_the_extracted_statements_is_not_read_as_a_silent_narrative():
    s = scored("a", 1)
    s.scores[C].metadata["details"].pop("narrative_extractions")
    n = dc.log_counts(NS(samples=[s]))
    assert (n["not_read"], n["silent"]) == (1, 0)


@pytest.mark.parametrize("anchor_name", [C, F, R, K])
def test_an_output_with_one_unscored_anchor_is_unscored_as_in_the_run_report(anchor_name):
    s = scored("a", 1, narrative="")
    s.scores.pop(anchor_name)
    log = NS(samples=[s, scored("a", 2)])
    n = dc.log_counts(log)
    assert (n["unscored"], n["silent"], n["not_read"]) == (1, 1, 0)  # the whole second output states nothing
    assert dc.rr.epoch_counts(NS(samples=[s, *four("a")[1:]]))["all"]["unscored_epochs"] == 1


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


# --- 7 to 9. Limits that rest on the rulings ----------------------------------------------------------------------

def log_of(samples, model="mock"):
    ids = sorted({s.id for s in samples})
    return NS(samples=samples, eval=NS(
        model=model, task_args={"epochs": 4, "split": "dev"}, metadata={}, dataset=NS(samples=len(ids), sample_ids=ids),
        config=NS(epochs=4, limit=None, sample_id=None)))


def rule_sentences(rec, sid, sentences, types, epoch=2):
    """Put sentence numbers and error types on one narrative that record_for ruled wrong."""
    uid = next(m["unit_id"] for m in rec.members
               if (m["member_kind"], m["sample_id"], m["epoch"]) == ("narrative", sid, str(epoch)))
    row = next(r for r in rec.rows if r["unit_id"] == uid)
    assert row["verdict"] == "wrong"
    row.update(sentence=sentences, reason=types)
    return uid


OFF_KEY = settlement.OFF_CONTRACT_ROUTE_KEY


def test_an_off_contract_value_ruled_correct_is_read_in_the_contract_form():
    every = {f"e{e}": scored("a", e, **OFF_AMOUNT) for e in range(1, 5)}
    samples = (four("a", **every)  # four equal answers, right in content: FM-007 as registered, not as corrected
               + four("b", e2=scored("b", 2, **OFF_PERIOD), e3=scored("b", 3, materiality_band="band m2"))
               + four("c")
               + four("d", e2=scored("d", 2, **OFF_AMOUNT, variance_direction="surplus"))  # another code: stays
               + four("e", e2=scored("e", 2, **OFF_AMOUNT))  # ruled wrong: stays
               + four("f", e2=scored("f", 2, raw="no json")))
    log = log_of(samples)
    before = [s.output.completion for s in samples]
    got = dc.consistency_counts(log, record_for(samples, overrides={("e", 2, OFF_KEY): "wrong"}), "R1")
    assert (got["outputs"], got["outputs_rewritten"], got["cases_changed"]) == (6, 6, 2)
    old, new = got["registered"]["subsets"]["all"], got["corrected"]["subsets"]["all"]
    # agreement as registered: a 4/4, b 2/4, c 4/4, d, e and f 3/4 each; as corrected b is 4/4 too
    assert (old["modal_wrong"], old["fm007"], old["mean_agreement"]) == (1, 1, pytest.approx(4.75 / 6))
    assert (new["modal_wrong"], new["fm007"], new["mean_agreement"]) == (0, 0, pytest.approx(5.25 / 6))
    assert (old["modal_correct"], new["modal_correct"]) == (5, 6)
    assert [s.output.completion for s in samples] == before
    texts = [got[k]["h4"]["text"] for k in ("registered", "corrected")]
    assert "not the H4 test, a rehearsal" in texts[0] and texts[0].split("):")[0] == texts[1].split("):")[0]


def test_the_corrected_h4_line_is_no_registered_h4_test(monkeypatch):
    def block(log, *a):
        return {"subsets": {}, "h4": {"text": "H4, model x (the pre-registered H4 test): why", "is_h4_test": True}}

    monkeypatch.setattr(dc.rr.load_report_figures(), "consistency_block", block)
    samples = four("a", e2=scored("a", 2, **OFF_AMOUNT))
    got = dc.consistency_counts(log_of(samples), record_for(samples), "R1")
    assert got["registered"]["h4"] == {"text": "H4, model x (the pre-registered H4 test): why", "is_h4_test": True}
    assert got["corrected"]["h4"] == {"is_h4_test": False, "text": (
        "H4, model x (a sensitivity check that uses review verdicts, not the registered H4 test): why")}


def test_an_off_contract_value_beside_an_omitted_item_is_rewritten_but_is_not_the_only_fault():
    # no item is cited: a lower score with no code. The four answers agree once the amount is read as meant
    omitted = {f"e{e}": scored("a", e, reconciling_items=[], **(OFF_AMOUNT if e < 3 else {})) for e in range(1, 5)}
    samples = four("a", **omitted)
    got = dc.consistency_counts(log_of(samples), record_for(samples), "R1")
    assert (got["outputs"], got["outputs_rewritten"], got["cases_changed"]) == (0, 2, 1)
    assert (got["registered"]["subsets"]["all"]["fm007"], got["corrected"]["subsets"]["all"]["fm007"]) == (0, 1)


def test_no_off_contract_value_gives_no_second_figure():
    samples = four("a", e2=scored("a", 2, materiality_band="M3"))
    assert dc.consistency_counts(log_of(samples), record_for(samples), "R1") == {
        "outputs": 0, "outputs_rewritten": 0, "cases_changed": 0, "registered": None, "corrected": None}


def named(sid, epoch, name, truth=M2):
    """One output that names something its citations leave out, with the real fabrication score."""
    s = scored(sid, epoch, truth, narrative=f"Reserves sit in {name} at the cutoff.")
    s.scores[F] = anchor(scoring.check_fabrication(json.loads(s.output.completion), truth))
    return s


SHORT = f"{scope_wallet('BTC')[:8]}...{scope_wallet('BTC')[-6:]}"
SHORT_OTHER = f"{other_wallet('BTC')[:8]}...{other_wallet('BTC')[-6:]}"


def swept(sid, ruling, name, epoch=2):
    key = regression.route_key(scoring.SweepHit(name, "truncated_identifier" if "..." in name else "identifier").reason)
    return {(sid, epoch, key): ruling}


def test_a_shortened_address_ruled_a_citation_omission_is_counted_and_fails_when_only_the_exact_name_holds():
    samples = (four("a", e2=named("a", 2, SHORT))
               + four("b", e2=named("b", 2, SHORT_OTHER), e3=named("b", 3, SHORT_OTHER))  # ruled correct: no finding
               + four("c", e2=named("c", 2, scope_wallet("BTC")))  # the whole address: held exactly
               + four("d"))
    def flags():
        return [h["in_case_file"] for s in samples for h in s.scores[F].metadata["details"].get("sweep_hits", ())
                if h["kind"] != "reference"]  # the head and the tail of a shortened address are swept as well

    assert flags() == [True] * 4
    rec = record_for(samples, overrides={**swept("a", "citation_omission", SHORT),
                                         **swept("c", "citation_omission", scope_wallet("BTC"))})
    log = log_of(samples)
    settled = dc.more.readings_of(log, rec, "R1")
    assert settled[trials.REVIEW_SETTLED].pass_k == {"a": 1, "b": 1, "c": 1, "d": 1}
    got, strict = dc.short_address_counts(log, rec, "R1", settled)
    assert {k: got[k] for k in ("findings", "outputs", "cases_to_fail", "citation_outputs", "citation_cases")} == {
        "findings": 1, "outputs": 1, "cases_to_fail": 1, "citation_outputs": 3, "citation_cases": 2}
    assert got["findings_by_kind"] == {"wallet address": 1, "transaction hash": 0, "reference": 0, "other name": 0}
    assert got["citation_outputs_by_kind"] == {
        "wallet address": 3, "transaction hash": 0, "reference": 0, "other name": 0}
    assert strict[trials.REVIEW_SETTLED].pass_k == {"a": 0, "b": 1, "c": 1, "d": 1}
    old, new = (got["figures"][k] for k in ("registered", "corrected"))
    for kind in (trials.REVIEW_SETTLED, trials.AUDIT_ADJUSTED):
        assert [x["content_pass"][kind]["all"]["passed"] for x in (old, new)] == [4, 3]
        # a and c hold a citation_omission ruling, which the rule before D-R9 fails both ways
        assert [x["content_pass"][kind]["all"]["before_d_r9"]["passed"] for x in (old, new)] == [2, 2]
        # one of 16 fabrication scores falls from 3 to 0, and faithfulness with it
        for name in (F, "faithfulness_minimum"):
            assert [x["means"][kind][name]["all"]["mean"] for x in (old, new)] == [3.0, 45 / 16]
    assert old["content_pass"][trials.ROUTE_BLIND] == new["content_pass"][trials.ROUTE_BLIND]
    assert (old["fm008"]["all"], new["fm008"]["all"]) == (0, 1)
    # c still leaves the whole address uncited; a and b do not count once a shortened form is no exact name
    assert [got["citation_pass"][k]["all"]["passed"] for k in ("registered", "corrected")] == [1, 3]
    assert flags() == [True] * 4


def test_no_shortened_address_gives_no_second_figure():
    samples = four("a", e2=named("a", 2, scope_wallet("BTC")))
    rec = record_for(samples, overrides=swept("a", "citation_omission", scope_wallet("BTC")))
    log = log_of(samples)
    settled = dc.more.readings_of(log, rec, "R1")
    got, strict = dc.short_address_counts(log, rec, "R1", settled)
    none = {"wallet address": 0, "transaction hash": 0, "reference": 0, "other name": 0}
    assert got == {"findings": 0, "outputs": 0, "cases_to_fail": 0, "citation_outputs": 0, "citation_cases": 0,
                   "findings_by_kind": none, "citation_outputs_by_kind": none, "figures": None, "citation_pass": None}
    assert {k: r.pass_k for k, r in strict.items()} == {k: r.pass_k for k, r in settled.items()}


def shortened(name):
    return f"{name[:7]}...{name[-6:]}"


@pytest.mark.parametrize("name, kind", [
    (scope_wallet("BTC"), "wallet address"), (tx_hash("BTC"), "transaction hash"), ("JE-25-12-0193", "reference"),
    ("Operations Vault 2B", "other name")])
def test_a_shortened_identifier_is_counted_under_the_kind_of_the_name_it_fits(name, kind):
    truth = make_truth(extra_entities=("Operations Vault 2B",))
    token = "JE...0193" if kind == "reference" else "Op...2B" if kind == "other name" else shortened(name)
    assert dc.short_kind(token, truth) == kind
    if kind == "other name":
        return  # the narrative sweep does not find such a form
    samples = four("a", truth, e2=named("a", 2, token, truth), e3=named("a", 3, token, truth))
    log, rec = log_of(samples), record_for(samples, overrides=swept("a", "citation_omission", token))
    got, _ = dc.short_address_counts(log, rec, "R1", dc.more.readings_of(log, rec, "R1"))
    assert (got["findings"], got["citation_outputs"]) == (1, 2)
    assert {k: (got["findings_by_kind"][k], got["citation_outputs_by_kind"][k]) for k in dc.SHORT_KINDS} == {
        k: (1, 2) if k == kind else (0, 0) for k in dc.SHORT_KINDS}


@pytest.mark.parametrize("asset", ["ETH", "SOL", "XRP", "ADA"])
def test_an_address_and_a_hash_are_told_apart_on_every_chain(asset):
    truth = make_truth(asset)
    assert dc.short_kind(shortened(scope_wallet(asset)), truth) == "wallet address"
    assert dc.short_kind(shortened(tx_hash(asset)), truth) == "transaction hash"
    with pytest.raises(dc.Refused, match="no longer fits exactly one name"):
        dc.short_kind("zz9...zz9", truth)


def test_a_correction_that_moves_only_the_audit_adjusted_pass_is_shown():
    # epoch 3 keeps an FM-001 that the audit removes, so only the audit-adjusted reading passes the case
    samples = four("a", e2=named("a", 2, SHORT), e3=scored("a", 3, narrative=WRONG_AMOUNT))
    rec = record_for(samples, overrides={**swept("a", "citation_omission", SHORT), ("a", 3, "FM-001"): EXTRACTOR})
    log = log_of(samples)
    got, _ = dc.short_address_counts(log, rec, "R1", dc.more.readings_of(log, rec, "R1"))
    passes = [{kind: rows["all"]["passed"] for kind, rows in got["figures"][k]["content_pass"].items()}
              for k in ("registered", "corrected")]
    assert passes == [{"review_settled": 0, "audit_adjusted": 1, "route_blind": 0},
                      {"review_settled": 0, "audit_adjusted": 0, "route_blind": 0}]


def test_a_figure_said_not_to_move_that_moves_is_refused():
    old, new = (dc.more.readings_of(log_of(x), record_for(x), "R1") for x in (
        four("a"), four("a", e2=scored("a", 2, narrative=WRONG_AMOUNT))))
    for still, what in ((trials.ROUTE_BLIND, "a pass figure"), (dc.more.BEFORE_D_R9, "a pass figure"), (C, "a mean")):
        with pytest.raises(dc.Refused, match=f"{what} that the correction cannot move has moved"):
            dc.more.both_ways(old, new, still=(still,), means=(C,))
    assert dc.more.both_ways(old, new, still=(F,), means=(C, F))["cannot_move"] == [F]


NEAR = make_truth(onchain=9_880_040.00)  # a 119,960.00 shortfall, so "$120.0k" is right to its last digit
WITHIN, BEYOND = "The variance is $120.0k.", "The variance is $125,000.00."


@pytest.mark.parametrize("narrative, want", [
    (WITHIN, ["within"]), (BEYOND, ["beyond"]), ("The variance is $119,960.00.", ["exact"]),
    ("The variance is about $118,000.00.", ["within"]),  # a hedged figure, within 5 percent
    ("The variance is about $100,000.00.", ["beyond"]),
    ("Confirmed at block 873401.", [None]),  # a bare run of digits is no amount
    ("About 118000.", ["within"]),  # a bare number the extractor tested and found 1,960 off, within 5 percent
])
def test_how_one_amount_is_read(narrative, want):
    told = scoring.check_correctness(good_output(NEAR, narrative=narrative), NEAR).details["narrative_extractions"]
    assert [dc.amount_reading(e) for e in told if e["kind"] == "amount"] == want


def test_an_amount_is_placed_in_the_sentence_the_reviewer_saw():
    # the full-width dollar sign, the ellipsis and the soft hyphen all change length before the extractor reads them
    text = ("Reserves\u00a0were short\u2026 and\u00adso on.  The variance is \uff04120.0k. "
            "The rest \u2014 $5 \u2014 is a fee.")
    told = scoring.check_correctness(good_output(NEAR, narrative=text), NEAR).details["narrative_extractions"]
    assert [dc.sentence_number(text, e) for e in told if e["kind"] == "amount"] == [2, 3]
    with pytest.raises(dc.Refused, match="does not sit where the extractor read it"):
        dc.sentence_number(text + " More.", {"text": "$5", "start": 3, "end": 5})


def test_a_narrative_whose_only_errors_are_amounts_within_their_precision_is_touched():
    told = {
        "a": (WITHIN, "1", "amount"),  # touched
        "b": (f"{WITHIN} Reserves exceeded liabilities.", "1;2", "amount;direction"),  # one sentence of two
        "c": ("Reserves were short of what is owed.", "1", "amount"),  # no amount to test
        "d": (BEYOND, "1", "amount"),
        "e": ("The variance is $119,960.00.", "1", "amount"),  # exact: tested, nothing more than 1 dollar off
        "f": ("The variance is $120.0k, not $125,000.00.", "1", "amount"),  # not every amount agrees
        "g": (WITHIN, "1;1", "amount;period"),  # the sentence is wrong for another reason too
        "h": (f"{WITHIN} All is well.", "2", "amount"),  # the amount stands in another sentence
        "i": (f"{WITHIN} The rest is timing.", "1;2", "amount;amount"),  # touched, and one it cannot decide
        # an exact amount beside one 40 dollars off, right to its last digit: touched
        "j": ("The ledger liabilities are $10,000,000.00 and the variance is $120.0k.", "1", "amount"),
        "k": ("About 118000.", "1", "amount"),  # touched
        "l": ("Confirmed at block 873401.", "1", "amount"),  # no amount to test
    }
    samples = [s for sid, (text, _, _) in told.items()
               for s in four(sid, NEAR, e2=scored(sid, 2, NEAR, narrative=text, kind="edge"))]  # always read
    rec = record_for(samples, overrides={(sid, 2): ("wrong", ("amount",)) for sid in told})
    for sid, (_, sentences, types) in told.items():
        rule_sentences(rec, sid, sentences, types)
    log = log_of(samples)
    got, idents = dc.precision_counts(log, rec, "R1")
    assert got == {"narratives_wrong": 12, "amount_sentences": 13, "sentences": 5, "narratives": 3, "outputs": 3,
                   "undecided_sentences": 4}
    assert idents == {("a", 2), ("j", 2), ("k", 2)}
    before = json.dumps([rec.members, rec.rows])
    read = dc.read_as_none_wrong(rec, "R1", idents)
    settled = [trials.review_settled_trial(log, r, k=4, run_id="R1") for r in (rec, read)]
    for sid in "ajk":
        assert [r.pass_k[sid] for r in settled] == [0, 1] and [correctness(r, sid) for r in settled] == [0, 3]
    assert {k: v for k, v in settled[0].pass_k.items() if k not in "ajk"} == {
        k: v for k, v in settled[1].pass_k.items() if k not in "ajk"}
    assert json.dumps([rec.members, rec.rows]) == before


def test_a_narrative_two_outputs_share_is_one_narrative_and_each_output_is_decided_apart():
    samples = four("a", NEAR, e2=scored("a", 2, NEAR, narrative=WITHIN), e3=scored("a", 3, NEAR, narrative=WITHIN))
    rec = record_for(samples, overrides={("a", 2): ("wrong", ("amount",)), ("a", 3): ("wrong", ("amount",))})
    uid = rule_sentences(rec, "a", "1", "amount")
    third = next(m for m in rec.members if (m["member_kind"], m["epoch"]) == ("narrative", "3"))
    rec.rows = [r for r in rec.rows if r["unit_id"] != third["unit_id"]]
    third["unit_id"] = uid
    got, idents = dc.precision_counts(log_of(samples), rec, "R1")
    assert (got["narratives_wrong"], got["sentences"], got["narratives"], got["outputs"]) == (1, 1, 1, 2)
    read = dc.read_as_none_wrong(rec, "R1", {("a", 3)})
    settled = trials.review_settled_trial(log_of(samples), read, k=4, run_id="R1")
    assert [e.success for e in settled.epochs] == [True, False, True, True] and idents == {("a", 2), ("a", 3)}


def test_a_ruling_whose_sentences_and_types_do_not_pair_is_refused():
    samples = four("a", NEAR, e2=scored("a", 2, NEAR, narrative=WITHIN))
    rec = record_for(samples, overrides={("a", 2): ("wrong", ("amount",))})
    rule_sentences(rec, "a", "1", "amount;band")
    with pytest.raises(dc.Refused, match="sentence numbers and error types do not pair"):
        dc.precision_counts(log_of(samples), rec, "R1")
    rule_sentences(rec, "a", "9", "amount")
    with pytest.raises(dc.Refused, match="names a sentence its narrative does not hold"):
        dc.precision_counts(log_of(samples), rec, "R1")


def test_h1_and_h3_of_each_limit_read_its_own_reports(monkeypatch):
    samples = (four("a", NEAR, e2=scored("a", 2, NEAR, narrative=WITHIN))
               + four("b", NEAR, e2=named("b", 2, SHORT, NEAR)) + four("c", NEAR))
    rec = record_for(samples, overrides={("a", 2): ("wrong", ("amount",)), **swept("b", "citation_omission", SHORT)})
    monkeypatch.setattr(dc.rr, "h1_from_reports", lambda w, reports, gates: {
        "computed": False, "reason": {k: r.pass_k for k, r in reports["h"].items()}})
    monkeypatch.setattr(dc.rr, "h3_block", lambda w, reports, gates: {"computed": False, "reason": gates})
    block = dc.rulings_block([NS(label="h", log=log_of(samples))], rec, {"h": "R1"}, {"h": "confirmed"})
    both_kinds = lambda **passes: dict.fromkeys((trials.REVIEW_SETTLED, trials.AUDIT_ADJUSTED), passes)  # noqa: E731
    assert block["amended"] is False
    assert block["registered"]["h1"]["reason"] == both_kinds(a=0, b=1, c=1)
    assert block["short_address"]["h1"]["reason"] == both_kinds(a=0, b=0, c=1)
    assert block["precision"]["h1"]["reason"] == both_kinds(a=1, b=1, c=1)
    assert block["precision"]["h3"]["reason"] == {"h": "confirmed"}
    row = block["workers"]["h"]["precision"]
    figures = [row["figures"][k] for k in ("registered", "corrected")]
    for kind, passes in (("review_settled", [2, 3]), ("audit_adjusted", [2, 3]), ("route_blind", [3, 3])):
        assert [x["content_pass"][kind]["all"]["passed"] for x in figures] == passes
    # the citation_omission ruling on b fails under the rule before D-R9, both ways
    assert [x["content_pass"]["review_settled"]["all"]["before_d_r9"]["passed"] for x in figures] == [1, 2]
    assert [x["fm008"]["all"] for x in figures] == [1, 0]
    # correctness of case a is 9/4 as registered and 3 as corrected; no other anchor moves
    for kind in ("review_settled", "audit_adjusted"):
        assert [x["means"][kind][C]["all"]["mean"] for x in figures] == [pytest.approx(8.25 / 3), 3.0]
        assert [x["means"][kind][F]["all"]["mean"] for x in figures] == [3.0, 3.0]
    clean = dc.rulings_block([NS(label="h", log=log_of(four("a")))], record_for(four("a")), {"h": "R1"}, {})
    assert clean["short_address"] is None and clean["precision"] is None
    assert clean["workers"]["h"]["precision"]["figures"] is None and clean["registered"] is None


# --- Text ---------------------------------------------------------------------------------------------------------

def mean(value):
    return {"mean": value, "ci95_low": value - 0.1, "ci95_high": value + 0.1}


def reading(**h1):
    one = {"computed": True, "label": "Sonnet 5.5", "cases": 146, "tested": True, "second_look": "confirmed",
           "below": [C], "correctness_mean": 2.75, **h1}
    three = {"computed": True, "verdict": "holds", "failing_steps": [], "robustness": {"labels": ["label one"]},
             "saturation_exact": None}
    return {"h1": one, "h3": three}


def rate(passed):
    return {"passed": passed, "n": 200, "ci95": [passed / 200 - 0.01, passed / 200 + 0.01]}


def agreement(auc, fm007):
    """One made-up block in the form of report_figures.consistency_block."""
    return {"subsets": {"all": {
                "modal_correct": 150, "modal_wrong": 50, "accuracy": 0.75, "mean_agreement": 0.9, "auc": auc,
                "ci95": [0.5, 0.875], "undefined_because": None, "fm007": fm007,
                "calibration": [{"agreement": 1.0, "n": 160, "correct": 140}]}},
            "h4": {"text": f"H4 text {auc}", "arms": {"synthetic": {"reason": "why"}}, "synthetic_not_testable": False,
                   "note": None}}


def figures(first, still=(), means=()):
    """One made-up result of disclosure_more.both_ways, every number its own."""
    def version(n):
        return {"content_pass": {kind: {"all": {**rate(n + 2 * i), "before_d_r9": rate(n + 2 * i + 1)}}
                                 for i, kind in enumerate(dc.more.READINGS)},
                "fm008": {"all": n + 6},
                "means": {kind: {name: {"all": mean(1 + (n + 10 * i + j) / 1000)} for j, name in enumerate(means)}
                          for i, kind in enumerate(dc.more.READINGS[:2])}}
    return {"registered": version(first), "corrected": version(first + 30), "cannot_move": list(still)}


def more_counts(**changes):
    none = {"outputs": 0, "names": 0}
    return {"names_missed": {"people": none, "other_names": none, "no_mention": none, "unread": 0,
                             "citation_pass": None},
            "band_label": {"right_read_as_wrong": 0, "wrong_without_direction": 0, "figures": None, "fm002": None},
            "partial_reliance": {"outputs": 0, "figures": None},
            "refusal_scored": {"outputs": 0, "format_breaks": None, "figures": None, "citation_pass": None},
            "ac1_band": {"outputs": 0, "fm006": None}, "removed_partial": {"outputs": 0, "figures": None}, **changes}


def more_block(amended=False, **changes):
    return {"amended": amended, "workers": {"h": more_counts(**changes)}, "registered": None, "band_label": None}


def rulings(amended=False):
    pair = lambda a, b: {"registered": {"all": rate(a)}, "corrected": {"all": rate(b)}}  # noqa: E731
    kinds = lambda n: {kind: n + i for i, kind in enumerate(dc.SHORT_KINDS)}  # noqa: E731
    worker = {
        "off_contract": {"outputs": 201, "outputs_rewritten": 202, "cases_changed": 203,
                         "registered": agreement(0.625, 204), "corrected": agreement(0.75, 205)},
        "short_address": {"findings": 211, "outputs": 212, "cases_to_fail": 213, "citation_outputs": 214,
                          "citation_cases": 215, "findings_by_kind": kinds(231), "citation_outputs_by_kind": kinds(241),
                          "figures": figures(100, (trials.ROUTE_BLIND, dc.more.BEFORE_D_R9), (F,)),
                          "citation_pass": pair(110, 112)},
        "precision": {"narratives_wrong": 221, "amount_sentences": 222, "sentences": 223, "narratives": 224,
                      "outputs": 225, "undecided_sentences": 226, "figures": figures(10, (F,), (C, F))}}
    return {"amended": amended, "workers": {"h": worker}, "registered": reading(correctness_mean=1.0),
            "short_address": reading(correctness_mean=1.125), "precision": reading(correctness_mean=1.25)}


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
    block = {"amended": False, "workers": {"h": {
        "subsets": {"all": row}, "outputs_that_keep_a_code": 15, "outputs_affected": 13,
        "affected_with_a_removed_code": 14, "review_settled": {"outputs_affected": 12, "subsets": {"all": record}}}},
             "registered": reading(), "corrected": reading(below=[]),
             "review_settled": {"registered": reading(correctness_mean=2.0),
                                "corrected": reading(correctness_mean=2.125, below=[F])}}
    return {"status": dc.STATUS, "split": "eval", "rehearsal": False, "workers": {"h": worker}, "correctness": block,
            "correctness_amended": None, "rulings": rulings(), "rulings_amended": None, "more": more_block(),
            "more_amended": None, "blinding": None, **changes}


def test_every_table_cell_holds_its_own_number():
    assert dc.table_cells(payload(), "h") == {
        "correctness": "2.6250, registered 2.5000, 13 outputs",
        "silent": "43 (21 empty, 22 with none of the three; 23 not read)",
        "excluded_entry": "96 (read as unexplained 31, as another figure 32, as the entry's own amount 33)",
        "item_017": "4 (3 on this item alone)", "unparsed_fm006": "5", "hyphen": "61 in 62 findings",
        "score_of_record": "12 outputs",
        "off_contract": "201 outputs; 203 cases whose modal answer, agreement or FM-007 changes",
        "short_address": "211 findings, 213 cases from pass to fail; citation-pass^4: 214 outputs of 215 cases",
        "precision": "223 sentences, 224 narratives; 226 sentences the rule cannot decide",
        **dict.fromkeys(dc.more.ROWS, "0")}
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
        "  H1 beside the audit-adjusted reading, corrected: Sonnet 5.5, 146 synthetic cases, correctness mean 2.7500; "
        "anchors below the threshold: none",
        "  H3 beside the audit-adjusted reading, corrected: holds; failing steps: none marked; robustness: label one",
        "  H1 on the score of record, registered: Sonnet 5.5, 146 synthetic cases, correctness mean 2.0000; "
        "anchors below the threshold: correctness",
        "  H1 beside the score of record, as section 6 asks: Sonnet 5.5, 146 synthetic cases, correctness mean 2.1250; "
        "anchors below the threshold: fabrication",
        "  H3 on the score of record, registered: holds; failing steps: none marked; robustness: label one",
    ):
        assert line in text.splitlines(), line
    assert dc.rr.REHEARSAL not in text and dc.rr.AMENDED_LABEL not in text
    for line in (
        "  Haiku 5.5: off-contract values: 201 outputs whose only fault in the Sample Consistency reading is an "
        "off-contract value ruled correct (202 outputs read in the contract form); 203 cases whose modal answer, "
        "agreement or FM-007 changes",
        "      all: modal answer correct 150 of 200 (0.7500)",
        "    registered, from the log alone, so the same on every record:", "    corrected with the review verdicts:",
        "    Sample Consistency (from the log alone; calibration is reported, not scored):",
        "    Sample Consistency (a sensitivity check: off-contract values ruled correct are read in the contract "
        "form):",
        "      H4 text 0.625", "      H4 text 0.75", "        synthetic arm: why",
        "  Haiku 5.5: shortened identifiers: 211 citation_omission findings on 212 outputs pass only because a "
        "shortened identifier fits one name in the case file (wallet address 231, transaction hash 232, reference 233, "
        "other name 234); without that rule 213 cases move from pass to fail; citation-pass^4 counts such a name as an "
        "omission on 214 outputs of 215 cases (wallet address 241, transaction hash 242, reference 243, other name "
        "244)",
        "    content-pass^4, review-settled, all: registered 100/200 (95% 0.4900 to 0.5100); corrected 130/200 (95% "
        "0.6400 to 0.6600)",
        "    content-pass^4 under the rule before D-R9, review-settled, all: registered 101/200 (95% 0.4950 to "
        "0.5150); corrected 131/200 (95% 0.6450 to 0.6650) (cannot move)",
        "    content-pass^4, audit-adjusted, all: registered 102/200 (95% 0.5000 to 0.5200); corrected 132/200 (95% "
        "0.6500 to 0.6700)",
        "    content-pass^4, route-blind, all: registered 104/200 (95% 0.5100 to 0.5300); corrected 134/200 (95% "
        "0.6600 to 0.6800) (cannot move)",
        "    FM-008 cases, review-settled, all: registered 106; corrected 136",
        "    fabrication mean, audit-adjusted, all: registered 1.1100 (95% 1.0100 to 1.2100); corrected 1.1400 (95% "
        "1.0400 to 1.2400)",
        "    citation-pass^4, all: registered 110/200 (95% 0.5400 to 0.5600); corrected 112/200 (95% 0.5500 to 0.5700)",
        "  Haiku 5.5: stated precision: 223 of 222 amount-type wrong sentences are touched, 226 hold no amount code "
        "could test; 224 of 221 narratives ruled wrong are touched, on 225 outputs",
        "    content-pass^4 under the rule before D-R9, review-settled, all: registered 11/200 (95% 0.0450 to 0.0650); "
        "corrected 41/200 (95% 0.1950 to 0.2150)",
        "    correctness mean, review-settled, all: registered 1.0100 (95% 0.9100 to 1.1100); corrected 1.0400 (95% "
        "0.9400 to 1.1400)",
        "    fabrication mean, review-settled, all: registered 1.0110 (95% 0.9110 to 1.1110); corrected 1.0410 (95% "
        "0.9410 to 1.1410) (cannot move)",
        "  H1 on the score of record, shortened identifiers, registered: Sonnet 5.5, 146 synthetic cases, correctness "
        "mean 1.0000; anchors below the threshold: correctness",
        "  H1 beside the score of record, shortened identifiers, corrected: Sonnet 5.5, 146 synthetic cases, "
        "correctness mean 1.1250; anchors below the threshold: correctness",
        "  H1 beside the score of record, stated precision, corrected: Sonnet 5.5, 146 synthetic cases, correctness "
        "mean 1.2500; anchors below the threshold: correctness",
        "  H3 on the score of record, stated precision, registered: holds; failing steps: none marked; robustness: "
        "label one",
    ):
        assert line in text.splitlines(), line
    assert text.count("FM-007 204 case(s)") == text.count("FM-007 205 case(s)") == 1
    none = payload()
    none["rulings"]["workers"]["h"]["off_contract"].update(registered=None, corrected=None)
    none["rulings"]["workers"]["h"]["short_address"].update(figures=None, citation_pass=None)
    none["rulings"]["workers"]["h"]["precision"].update(figures=None)
    none["rulings"].update(short_address=None, precision=None)
    shown = dc.format_counts(none).split("Limits that rest on the rulings", 1)[1].split("Further limits", 1)[0]
    assert "corrected" not in shown and "H1" not in shown and "Haiku 5.5: stated precision: 223 of 222" in shown
    clean = payload()
    clean["correctness"]["workers"]["h"]["review_settled"]["outputs_affected"] = 0
    assert "differs from section 6 on 0 outputs" in dc.format_counts(clean)
    assert "as section 6 asks 2.3750" not in dc.format_counts(clean)
    assert "on the score of record, registered:" not in dc.format_counts(clean)
    other = dc.format_counts(payload(rehearsal=True))
    assert dc.rr.REHEARSAL in other and dc.rr.AMENDED_LABEL not in other


def test_no_amended_line_carries_the_words_of_the_score_of_record():
    frozen = dc.format_counts(payload())
    text = dc.format_counts(payload(correctness_amended={**payload()["correctness"], "amended": True},
                                    rulings_amended=rulings(True), more_amended=more_block(True)))
    assert text.count("Haiku 5.5: stated precision:") == 2
    parts = [p.split("\n\n", 1)[0] for p in text.split(f"({dc.rr.AMENDED_LABEL}):")[1:]]  # below each amended title
    assert len(parts) == 3
    for part in parts:
        assert not any(word in part for word in ("score of record", "official", "evaluated on")), part
    assert "  H1 on the amended audit-adjusted reading, registered: " in parts[0]
    assert "    amended review-settled reading: correctness differs from section 6 on 12 outputs" in parts[0]
    assert "  H3 beside the amended review-settled reading, as section 6 asks: " in parts[0]
    assert "  H1 on the amended review-settled reading, stated precision, registered: " in parts[1]
    assert "    content-pass^4, amended review-settled, all: registered 100/200" in parts[1]
    assert "    content-pass^4, route-blind, all: registered 104/200" in parts[1]
    assert "amended review-settled" not in frozen and "beside the score of record, stated precision" in frozen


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
    assert pair(block["corrected"]) == ("review corrected R9", "audit corrected R9")
    assert pair(block["review_settled"]["registered"]) == ("review registered R9", "audit registered R9")
    assert pair(block["review_settled"]["corrected"]) == ("review corrected R9", "audit corrected R9")


@pytest.mark.parametrize("kind", ["review_settled", "audit_adjusted"])
def test_the_reading_asked_for_is_the_one_shown(monkeypatch, kind):
    rows = {k: {"all_at_or_above": True, "below": [k], "means": {C: 2.0}} for k in ("review_settled", "audit_adjusted")}
    h3_rows = {k: {"verdict": k, "failing_steps": [], "beside": {"saturation": {}}, "saturation_exact": {}} for k in rows}
    monkeypatch.setattr(dc.rr, "h1_from_reports", lambda *a: {
        "computed": True, "label": "x", "cases": 1, "tested": True, "second_look": "confirmed", "readings": rows})
    monkeypatch.setattr(dc.rr, "h3_block", lambda *a: {
        "computed": True, "readings": h3_rows, "text": {k: f"text {k}" for k in rows}, "robustness": {}})
    got = dc._h_reading([], {}, {}, {}, kind)
    assert (got["h1"]["below"], got["h3"]["verdict"], got["h3"]["text"]) == ([kind], kind, f"text {kind}")
    assert dc._h_reading([], {}, {}, {}) == dc._h_reading([], {}, {}, {}, "audit_adjusted")
    block = dc.correctness_block([], None, {}, {})  # each part asks for its own reading
    for part, want in ((block["registered"], "audit_adjusted"), (block["corrected"], "audit_adjusted"),
                       *((row, "review_settled") for row in block["review_settled"].values())):
        assert part["h3"]["verdict"] == want


H3_TEXT = ("H3 on review-settled anchor scores, the reading H3 is evaluated on (decision D-A): holds (second look: "
           "confirmed; every worker's second look confirmed its review-settled figures)")


@pytest.mark.parametrize("corrected, amended, said", [
    (False, False, "the reading H3 is evaluated on (decision D-A)"),
    (True, False, "corrected, beside the reading H3 is evaluated on"),
    (False, True, "on amended verdicts, beside the reading H3 is evaluated on"),
    (True, True, "corrected, on amended verdicts, beside the reading H3 is evaluated on")])
def test_only_the_registered_reading_of_the_frozen_record_is_the_evaluated_one(monkeypatch, corrected, amended, said):
    row = {"verdict": "holds", "failing_steps": [], "label": H3_TEXT, "beside": {"saturation": {}}, "saturation_exact": {}}
    monkeypatch.setattr(dc.rr, "h1_from_reports", lambda *a: {"computed": False, "reason": "x"})
    monkeypatch.setattr(dc.rr, "h3_block", lambda *a: {
        "computed": True, "readings": {"review_settled": row}, "text": {"review_settled": H3_TEXT}, "robustness": {}})
    got = dc._h_reading([], {}, {}, {}, "review_settled", corrected=corrected, amended=amended)["h3"]
    for text in (got["text"], got["reading"]["label"]):
        assert text.startswith(f"H3 on review-settled anchor scores, {said}: holds")
        assert ("(decision D-A)" in text) == (not corrected and not amended)
        assert ("confirmed its frozen review-settled figures" in text) == (corrected or amended)


def saturated(sums):
    """Sonnet 5.5 and Opus 5.5 on 54 hard cases: the four-try sums of correctness differ by `sums`."""
    def report(model):
        eps = []
        for n, z in enumerate(sums):
            total = 12 + (min(z, 0) if model == h3.OPUS_5_5 else -max(z, 0))  # 12 is four full scores
            tries = [min(3, max(0, total - 3 * i)) for i in range(4)]
            for e, points in enumerate(tries, start=1):
                eps.append(trials.EpochResult(
                    f"c{n:02}", e, False, ("x",), {C: float(points), F: 3.0, R: 3.0, K: 3.0}, (),
                    case_kind="edge" if n < 30 else "adversarial"))
        return trials._report("review_settled", 4, eps)
    return report


@pytest.mark.parametrize("sums, differs", [
    ([-8, 5, 10, 10], {C: True}),  # 17 squared is 289, and 64 + 25 + 100 + 100 is 289: exactly one standard error
    ([-8, 5, 10, 12], {}),  # 361 against 333: outside, as registered
    ([-8, 4, 10, 10], {}),  # 256 against 280: inside, as registered
])
def test_the_exact_saturation_flag_is_given_where_it_differs(monkeypatch, sums, differs):
    report = saturated(sums + [0] * 50)
    workers = [NS(label=m, model=m, name=m, log=None, reasoning_mode="x") for m in h3.WORKERS]
    reports = {m: report(m) for m in h3.WORKERS}
    gates = dict.fromkeys(h3.WORKERS, "confirmed")
    monkeypatch.setattr(dc.rr, "h1_from_reports", lambda *a: {"computed": False, "reason": "x"})
    audit = {m: trials.TrialReport("audit_adjusted", 4, r.samples) for m, r in reports.items()}
    block = dc._h_reading(workers, reports, audit, gates, "review_settled")
    assert block["h3"]["computed"], block["h3"]
    assert block["h3"]["saturation_exact"] == differs
    line = ("correctness, Opus 5.5 minus Sonnet 5.5: within one standard error by the exact rule, registered as not "
            "within one standard error")
    assert (line in dc._reading_text(block)[1]) == bool(differs)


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
    (tmp_path / "file").write_text("x", encoding="utf-8")
    assert dc.main([*ARGV, "--json", str(tmp_path / "file" / "c.json")]) == 3
    got = capsys.readouterr()
    assert got.out == "" and "cannot write the JSON file" in got.err
    assert dc.main([*ARGV, "--json", str(tmp_path / "c.json")]) == 0
    assert capsys.readouterr().out.strip() == dc.format_counts(payload())
    assert json.loads((tmp_path / "c.json").read_text(encoding="utf-8")) == payload()


def test_a_json_file_that_exists_is_refused_before_any_check_and_is_left_alone(monkeypatch, tmp_path, capsys):
    def boom(*a, **kw):
        raise AssertionError("the logs were read")

    monkeypatch.setattr(dc.aq, "queue_is_recorded", boom)
    monkeypatch.setattr(dc.rr, "read_log", boom)
    out = tmp_path / "c.json"
    out.write_text("the first counts", encoding="utf-8")
    refused(capsys, [*ARGV, "--json", str(out)], "REFUSED: the JSON file c.json exists already")
    assert out.read_text(encoding="utf-8") == "the first counts"

    def late(args):  # the file appears while the counts are taken
        (tmp_path / "late.json").write_text("another run", encoding="utf-8")
        return payload()

    monkeypatch.setattr(dc, "build", late)
    refused(capsys, [*ARGV, "--json", str(tmp_path / "late.json")], "cannot write the JSON file: FileExistsError")
    assert (tmp_path / "late.json").read_text(encoding="utf-8") == "another run"


def test_code_that_differs_from_the_last_commit_gives_no_count(monkeypatch, capsys):
    def boom(*a, **kw):
        raise AssertionError("the logs were read")

    monkeypatch.setattr(sys.modules["clean_code"], "gap", lambda *a, **kw: "the code is not that of the last commit: x")
    monkeypatch.setattr(dc.aq, "queue_is_recorded", boom)
    monkeypatch.setattr(dc.rr, "read_log", boom)
    refused(capsys, ARGV, "REFUSED: the code is not that of the last commit: x")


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


def record_queue(repo: Path, run: str = RUN_ID, commit: bool = True, queue: str = "a" * 64) -> None:
    """A made-up queue record and the grading evidence that names the sealed queue it was given on."""
    path, grading = repo / EVIDENCE, repo / dc.aq.uns.EVIDENCE_DEFAULT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"evidence": dc.aq.jq.EVIDENCE_KIND, "run": run, "queue_json_sha256": queue}), encoding="utf-8")
    grading.write_text(json.dumps({"evidence": "full-run grading", "sealed": {"files": {"queue.json": "a" * 64}}}), encoding="utf-8")
    if commit:
        git(repo, "add", EVIDENCE.as_posix(), dc.aq.uns.EVIDENCE_DEFAULT.as_posix())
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
    monkeypatch.setattr(dc.aq, "FIRST_MANIFEST", f"docs/evidence/reviews/{RUN_ID}-manifest.json")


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
    record_queue(env.repo, queue="b" * 64)
    refused(capsys, argv_for(env, small_logs), "it was made from another queue")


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
    part = text.split("## Counts promised in DEVIATIONS.md, 2026-12-26 and 2026-12-27", 1)[1].split("\n## ", 1)[0]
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
    assert alpha["affected_with_a_removed_code"] == 5 and alpha["review_settled"]["outputs_affected"] == 0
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
        for subset, row in payload["correctness"]["workers"][label]["review_settled"]["subsets"].items():
            assert row["registered"] == row["corrected"] == settled[subset][C]
    registered, right = payload["correctness"]["registered"]["h3"], payload["correctness"]["corrected"]["h3"]
    assert registered["reading"] == json.loads(json.dumps(report["h3"]["readings"]["audit_adjusted"]))
    old = registered["reading"]["beside"]["model_means"]["edge"]["Haiku 5.5"][C]
    assert right["reading"]["beside"]["model_means"]["edge"]["Haiku 5.5"][C] == pytest.approx(old + 10 / 120)
    # nothing here touches the score of record, so H1 and H3 on it are the run report's own, both ways
    record = payload["correctness"]["review_settled"]
    for key in ("verdict", "failing_steps", "robustness", "saturation_exact"):
        assert record["registered"]["h3"][key] == record["corrected"]["h3"][key]
    assert record["registered"]["h3"]["reading"]["steps"] == record["corrected"]["h3"]["reading"]["steps"]
    assert record["registered"]["h3"]["reading"] == json.loads(json.dumps(report["h3"]["readings"]["review_settled"]))
    assert "on the score of record" not in text
    assert payload["correctness_amended"] is payload["rulings_amended"] is payload["more_amended"] is None
    # no planted output holds an off-contract value, a shortened address or a narrative ruled wrong
    for label, w in payload["rulings"]["workers"].items():
        assert {k: v for part in w.values() for k, v in part.items()
                if v and not k.endswith("_by_kind")} == {}, label
    assert payload["rulings"]["short_address"] is None and payload["rulings"]["precision"] is None
    # the made-up names of the blinding check ("Model ALPHA") name no roster model
    assert set(payload["more"]["workers"]) == set(trr.FULL_MODELS) and payload["more"]["band_label"] is None
    assert (payload["blinding"]["drawn"], payload["blinding"]["answer_not_checked"]) == (40, 40)
    assert payload["blinding"]["answer_is_another_model"] == 0
    assert text.count("Blinding check, all workers together: of 40 drawn narratives ") == 1
    # only the six planted outputs hold the extractor's statements, and each states an amount
    counts = payload["workers"]["alpha"]
    assert (counts["outputs"], counts["unparsed"], counts["not_read"], counts["silent"]) == (220, 0, 214, 0)
    assert payload["workers"]["alpha"]["case_017_in_log"] is False
    for label in dc.ROWS.values():
        assert f"| {label} | " in text
    assert "Haiku 5.5: outputs affected 5 (5 with a removed code), out of 6 that keep a correctness code" in text
    assert text.count("H3 on the audit-adjusted reading") == text.count("H3 beside the audit-adjusted reading") == 1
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
    # the amendment rules one amount wrong that is far off, so the rule tests it and leaves it wrong
    row = got["rulings_amended"]["workers"]["alpha"]["precision"]
    assert (row["narratives_wrong"], row["amount_sentences"]) == (1, 1)
    assert (row["sentences"], row["undecided_sentences"]) == (0, 0)
    assert got["rulings"]["workers"]["alpha"]["precision"]["narratives_wrong"] == 0
    assert dc.rr.AMENDED_LABEL in text
    assert "made-up reason" not in text and uid not in text + out.read_text(encoding="utf-8")


def test_the_step_changes_no_file(planted, share_modules, capsys):
    env, logs = planted
    before = {p: p.stat().st_mtime_ns for p in env.root.rglob("*") if p.is_file() and ".git" not in p.parts}
    assert dc.main(argv_for(env, logs)) == 0
    capsys.readouterr()
    assert before == {p: p.stat().st_mtime_ns for p in env.root.rglob("*") if p.is_file() and ".git" not in p.parts}


def test_a_wrong_amount_with_no_target_is_beyond_its_precision():
    parsed = good_output(NEAR, narrative="The figure is $777,777.00.")
    told = scoring.check_correctness(parsed, NEAR).details["narrative_extractions"]
    assert [(entry["verdict"], "expected" in entry) for entry in told] == [("FM-001", False)]
    assert [dc.amount_reading(entry) for entry in told] == ["beyond"]


def test_both_figures_are_given_when_a_finding_moves_no_case():
    # the case fails anyway, for a wrong band
    samples = four("a", e2=named("a", 2, SHORT), e3=scored("a", 3, materiality_band="M3"))
    rec, log = record_for(samples, overrides=swept("a", "citation_omission", SHORT)), log_of(samples)
    got, _ = dc.short_address_counts(log, rec, "R1", dc.more.readings_of(log, rec, "R1"))
    assert (got["findings"], got["cases_to_fail"]) == (1, 0) and got["figures"] is not None


@pytest.mark.parametrize("tail", ["", " and falls in band M2"])
def test_an_amount_in_words_stays_undecided_beside_a_band(tail):
    samples = four("a", NEAR, e2=scored(
        "a", 2, NEAR, narrative=f"The variance is one hundred thousand dollars{tail}.", kind="edge"))
    rec = record_for(samples, overrides={("a", 2): ("wrong", ("amount",))})
    rule_sentences(rec, "a", "1", "amount")
    got, _ = dc.precision_counts(log_of(samples), rec, "R1")
    assert (got["amount_sentences"], got["undecided_sentences"], got["sentences"]) == (1, 1, 0)
