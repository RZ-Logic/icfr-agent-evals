"""scripts/report_figures.py and its place in scripts/run_report.py: H1, H2, H4, Sample
Consistency, the labeling line and the amended figures (pre-registration sections 2 and 8).

Every score, verdict and log is made up. The end-to-end run reuses the mock four-worker run of
tests/test_run_report.py in a scratch repository. No evaluation log or record is read.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_run_report import (  # noqa: F401 - fixtures used by name
    BANNED, DASHES, HAIKU, LATER, LATER_DAY, OPUS, REVIEWER, RUN_ID, SONNET5, SONNET55, _package_checks_pass,
    _small_eval_logs_allowed, base_log, commit_second, copy_env, full_drawn, full_items, full_logs, git, report, rf, rr,
    rs, score_second, second_rel, small, small_items, small_logs, small_scored)

from icfr_agent_evals import consistency as sc
from icfr_agent_evals import h3, trials

ROOT = Path(__file__).resolve().parents[1]
figs = rr.load_report_figures()
ra = rr.load_review_amend()
C, F, R, M = h3.ANCHORS


# --- H1 on made-up scores ---------------------------------------------------------------------

def trial(scores, kind=trials.REVIEW_SETTLED, omissions=(), review_found=()):
    """A report from {case: [(correctness, fabrication, reconciling, completeness) per epoch]}."""
    samples = {}
    for sid, epochs in scores.items():
        rows = tuple(SimpleNamespace(sample_id=sid, epoch=i, case_kind="standard", anchors=dict(zip(h3.ANCHORS, row)),
                                     p12_omissions=int((sid, i) in omissions),
                                     review_found_omissions=int((sid, i) in review_found))
                     for i, row in enumerate(epochs, start=1))
        samples[sid] = SimpleNamespace(epochs=rows)
    return trials.TrialReport(kind=kind, k=4, samples=samples)


FULL_MARKS = [(3, 3, 3, 3)] * 4


def h1(scores, gate=h3.CONFIRMED, audit=None, omissions=(), review_found=()):
    settled = trial(scores, omissions=omissions, review_found=review_found)
    return figs.h1_block(settled, trial(audit or scores, trials.AUDIT_ADJUSTED), gate, cases=len(scores))


def test_h1_holds_at_exactly_the_threshold_and_fails_just_below():
    # 10 cases, 40 epochs: 4 points lost gives 116/40 = 2.9 exactly, 5 points lost 115/40
    def lose(points):
        cases = {f"s{i}": [list(r) for r in FULL_MARKS] for i in range(10)}
        for i in range(points):
            cases[f"s{i}"][0][0] = 2
        return cases
    at = h1(lose(4))
    assert at["verdict"] == "holds" and at["holds"] is True
    assert at["readings"][h3.REVIEW_SETTLED]["means"][C] == 2.9
    below = h1(lose(5))
    assert below["verdict"] == "does not hold" and below["readings"][h3.REVIEW_SETTLED]["below"] == [C]
    assert "not evidence of task mastery" in "\n".join(figs.h1_lines(at))
    assert "not evidence of task mastery" not in "\n".join(figs.h1_lines(below))


@pytest.mark.parametrize("place", range(4))
def test_h1_needs_every_anchor(place):
    row = [3, 3, 3, 3]
    row[place] = 1
    block = h1({"a": [tuple(row)] * 4})
    assert block["holds"] is False and block["readings"][h3.REVIEW_SETTLED]["below"] == [h3.ANCHORS[place]]


def test_h1_citation_rule_reading_and_the_audit_reading_never_move_the_verdict():
    block = h1({"a": FULL_MARKS}, audit={"a": [(0, 0, 0, 0)] * 4}, omissions={("a", 1)})
    assert block["verdict"] == "holds" and block["robust_to_citation_rule"] is False
    assert block["readings"][h3.BEFORE_D_R9]["means"][F] == 2.25
    assert block["readings"][h3.AUDIT_ADJUSTED]["means"][C] == 0 and block["readings"][h3.REVIEW_SETTLED]["means"][C] == 3
    found = h1({"a": FULL_MARKS}, review_found={("a", 2)})  # an omission only the review found counts the same
    assert found["readings"][h3.BEFORE_D_R9]["means"][F] == 2.25 and found["robust_to_citation_rule"] is False
    text = "\n".join(figs.h1_lines(block))
    assert "H1 is not robust to the citation rule" in text and "a sensitivity check, not the verdict" in text
    assert "the reading H1 is evaluated on" in text and "H3" not in text


def test_h1_prints_the_faithfulness_minimum_beside_when_it_would_differ():
    scores = {f"s{i}": [(3, 3, 3, 3)] * 4 for i in range(5)}
    scores["s0"] = [(3, 2, 3, 3), (3, 3, 2, 3), (3, 2, 3, 3), (3, 3, 2, 3)]  # each anchor 2.9, the minimum 2.8
    block = h1(scores)
    assert block["holds"] is True
    assert block["readings"][h3.REVIEW_SETTLED]["means"][h3.FAITHFULNESS] == 2.8
    assert "the verdict reads the anchors one by one" in "\n".join(figs.h1_lines(block))
    wrong = h1({"a": [(1, 3, 3, 3)] * 4})  # correctness fails, the minimum is 3: the line would be false
    assert wrong["holds"] is False and "faithfulness minimum is below" not in "\n".join(figs.h1_lines(wrong))


def test_h1_reads_an_unscored_anchor_as_zero_and_counts_it():
    block = h1({"a": [(None, 3, 3, 3), *FULL_MARKS[1:]]})
    r = block["readings"][h3.REVIEW_SETTLED]
    assert r["means"][C] == 2.25 and r["unscored"] == 1 and block["holds"] is False


def test_h1_is_not_tested_when_the_second_look_did_not_confirm():
    block = h1({"a": FULL_MARKS}, gate=h3.NOT_CONFIRMED)
    assert block["verdict"] == "not tested" and block["holds"] is None and block["robust_to_citation_rule"] is None
    text = "\n".join(figs.h1_lines(block))
    assert "H1 is not tested" in text and "mastery" not in text
    empty = h1({"a": FULL_MARKS}, gate=h3.SECOND_LOOK_EMPTY)
    text = "\n".join(figs.h1_lines(empty))
    assert empty["verdict"] == "holds" and "second look: second look empty" in text
    assert "no second-look units for" in text and "never confirmed" in text


def test_h1_on_amended_verdicts_is_never_called_the_reading_of_record():
    block = h1({"a": FULL_MARKS})
    text = "\n".join(figs.h1_lines(block, amended=True))
    assert text.startswith("amended, never of record: H1, ") and "second look of the frozen verdicts: confirmed" in text
    assert "on amended verdicts, beside the reading H1 is evaluated on" in text and "decision D-A" not in text
    assert "amended" not in "\n".join(figs.h1_lines(block))


def test_h1_is_not_computed_without_the_worker_the_cases_or_a_gate():
    good = trial({"a": FULL_MARKS})
    for args, kw, why in (((None, None, None), {}, "no log of the primary worker"),
                          ((good, good, h3.CONFIRMED), {}, "reads the 146 synthetic cases"),
                          ((good, good, None), {"cases": 1}, "no second-look result")):
        block = figs.h1_block(*args, **kw)
        assert block["computed"] is False and why in block["reason"]
        assert figs.h1_lines(block) == [f"H1 not computed: {block['reason']}"]


# --- H2 on made-up counts ---------------------------------------------------------------------

def h2_rows(**change):
    rows = {m: {"cases": 24, "review_found": {}, "narrative_wrong": 0, "citation_omissions": 0, "audited": {"real_error": {}, "extractor_error": {}}}
            for m in h3.WORKERS}
    for m, r in change.items():
        rows[{"haiku": HAIKU, "opus": OPUS}[m]].update(r)
    return rows


def test_h2_counts_only_codes_ruled_real_error():
    beside = h2_rows(haiku={"audited": {"real_error": {}, "extractor_error": {"FM-001": 2}, "not_audited": {"FM-000": 1}},
                            "review_found": {"FM-002": 3}, "narrative_wrong": 2, "citation_omissions": 1})
    block = figs.h2_block(beside)
    assert block["observed"] is False and block["verdict"] == "not observed at n = 24"
    text = "\n".join(figs.h2_lines(block))
    assert "not evidence of robustness" in text
    assert ("ruled extractor_error FM-001 2, no audit row FM-000 1, review-found codes FM-002 3, whole "
            "narratives ruled wrong 2, citation omissions found in review 1") in text
    seen = figs.h2_block(h2_rows(opus={"audited": {"real_error": {"FM-005": 1}, "extractor_error": {}}}))
    assert seen["observed"] is True and seen["observed_for"] == [h3.MODEL_LABELS[OPUS]]
    assert "an existence proof" in figs.h2_lines(seen)[0]


def test_h2_needs_four_workers_and_24_cases():
    rows = h2_rows()
    rows.pop(HAIKU)
    assert figs.h2_block(rows)["computed"] is False
    assert "this run holds" in figs.h2_block(h2_rows(haiku={"cases": 23}))["reason"]


def mixed_trial(kind, synthetic, hard, **flags):
    """One synthetic, one edge and one adversarial case, four epochs each."""
    samples = {}
    for sid, case_kind, row in (("syn", "standard", synthetic), ("edge", "edge", hard), ("adv", "adversarial", hard)):
        samples[sid] = SimpleNamespace(case_kind=case_kind, epochs=tuple(SimpleNamespace(
            sample_id=sid, epoch=i, case_kind=case_kind, anchors=dict(zip(h3.ANCHORS, row)), p12_omissions=0,
            review_found=("FM-002",) if sid != "syn" and i == 1 else (), review_found_omissions=0,
            narrative_wrong=sid != "syn" and i <= 2) for i in range(1, 5)))
    return trials.TrialReport(kind=kind, k=4, samples=samples)


def test_the_run_report_gives_h1_the_synthetic_cases_of_both_readings(monkeypatch):
    monkeypatch.setattr(figs, "H1_CASES", 1)
    reports = {"w": {trials.REVIEW_SETTLED: mixed_trial(trials.REVIEW_SETTLED, (3, 3, 3, 3), (0, 0, 0, 0)),
                     trials.AUDIT_ADJUSTED: mixed_trial(trials.AUDIT_ADJUSTED, (1, 3, 3, 3), (0, 0, 0, 0))}}
    block = rr.h1_from_reports([SimpleNamespace(label="w", model=SONNET55)], reports, {"w": h3.CONFIRMED})
    assert block["holds"] is True and block["readings"][h3.REVIEW_SETTLED]["means"][C] == 3
    assert block["readings"][h3.AUDIT_ADJUSTED]["means"][C] == 1


def test_the_run_report_gives_h2_the_code_audit_of_each_worker(monkeypatch):
    monkeypatch.setattr(figs, "H2_CASES", 1)
    workers = [SimpleNamespace(label=f"w{i}", model=m, log=f"log {i}") for i, m in enumerate(h3.WORKERS)]
    checks = SimpleNamespace(record="the frozen record", run_ids={w.label: f"run {w.label}" for w in workers})
    calls = []

    def audited(log, record, *, run_id):
        calls.append((log, record, run_id))
        return {"real_error": {"FM-001": 2}} if log == "log 1" else {"extractor_error": {"FM-005": 1}}
    monkeypatch.setattr(rr.trials, "audited_code_counts", audited)
    reports = {w.label: {trials.REVIEW_SETTLED: mixed_trial(trials.REVIEW_SETTLED, (3, 3, 3, 3), (0, 0, 0, 0))}
               for w in workers}
    block = rr.h2_from_record(workers, reports, checks)
    assert calls == [(f"log {i}", "the frozen record", f"run w{i}") for i in range(4)]
    assert block["observed_for"] == [h3.MODEL_LABELS[h3.WORKERS[1]]]
    for row in block["per_model"].values():  # the adversarial case alone, not the edge one
        assert row["review_found"] == {"FM-002": 1} and row["narrative_wrong"] == 2


# --- H4 lines ---------------------------------------------------------------------------------

def h4_block(monkeypatch, syn_wrong, right_agreement=1.0, syn_right=None):
    def arm(correct, wrong, subset, kind, right_agreement=right_agreement):
        rows = []
        for i in range(correct + wrong):
            ok = i < correct
            rows.append(SimpleNamespace(sample_id=f"{subset}{i}", subset=subset, case_kind=kind, modal_correct=ok,
                                        agreement=right_agreement if ok else 0.5, modal_count=4 if ok else 2, unanimous=ok))
        return rows
    syn, hard = arm(6, syn_wrong, sc.SYNTHETIC, "standard", syn_right or right_agreement), arm(6, 6, sc.DIFFICULTY_BEARING, "edge")
    rep = sc.ConsistencyReport(k=4, samples=tuple(syn + hard), overall=sc.summarize("overall", syn + hard, 4),
                               by_subset={sc.SYNTHETIC: sc.summarize(sc.SYNTHETIC, syn, 4),
                                          sc.DIFFICULTY_BEARING: sc.summarize(sc.DIFFICULTY_BEARING, hard, 4)},
                               fm007=(), model=HAIKU, split="eval", run_scope_issues=())
    monkeypatch.setattr(figs.sc, "report_from_log", lambda log, k, run_config: rep)
    return figs.consistency_block(None, 4, rr.subsets_of, rr.SUBSETS)


def test_h4_names_what_decided_each_arm_and_gives_the_note_only_when_it_is_due(monkeypatch):
    block = h4_block(monkeypatch, 0, right_agreement=0.5)  # no arm separates right from wrong
    assert block["h4"]["supported"] is False and block["h4"]["note"] is None
    text = "\n".join(figs.h4_lines({"x": block}))
    assert "  synthetic arm: " in text and "  difficulty_bearing arm: " in text and figs.UNTESTABLE_NOTE not in text
    assert text.count("discrimination could not be tested there") == 1  # the synthetic arm holds no wrong answer
    tested = h4_block(monkeypatch, 6)  # both arms separate them, so the synthetic one is informative
    assert tested["h4"]["supported"] is False and tested["h4"]["synthetic_not_testable"] is False
    assert "could not be tested" not in "\n".join(figs.h4_lines({"x": tested}))
    assert tested["subsets"]["synthetic"]["fm007"] == 0
    flat = h4_block(monkeypatch, 6, syn_right=0.5)  # tested on the synthetic arm, and agreement tells nothing there
    assert flat["h4"]["supported"] is True and flat["h4"]["synthetic_not_testable"] is False
    assert flat["h4"]["note"] is None and figs.UNTESTABLE_NOTE not in "\n".join(figs.h4_lines({"x": flat}))


def test_a_case_wrong_the_same_way_every_time_is_counted(monkeypatch):
    samples = [SimpleNamespace(sample_id=f"s{i}", subset=sc.SYNTHETIC, case_kind="standard", modal_correct=i > 1,
                               agreement=1.0, modal_count=4, unanimous=True, fm007=i < 2) for i in range(5)]
    assert figs._summary_row(sc.summarize("synthetic", samples, 4))["fm007"] == 2


def test_fm002_is_counted_per_subset_and_direction():
    rows = [SimpleNamespace(sample_id="a", fm002_direction="under"), SimpleNamespace(sample_id="b", fm002_direction="over"),
            SimpleNamespace(sample_id="b", fm002_direction="over"), SimpleNamespace(sample_id="b", fm002_direction=None)]
    got = figs.fm002_by_subset(rows, {"a": "standard", "b": "edge"}, rr.subsets_of, rr.SUBSETS)
    assert got["synthetic"] == {"under": 1} and got["edge"] == {"over": 2} and got["all"] == {"over": 2, "under": 1}
    assert got["difficulty_bearing"] == {"over": 2} and "adversarial" not in got


def test_h4_support_on_an_untestable_synthetic_arm_carries_the_note(monkeypatch):
    block = h4_block(monkeypatch, 0)
    assert block["h4"]["supported"] is True and block["h4"]["synthetic_not_testable"] is True
    assert figs.UNTESTABLE_NOTE in "\n".join(figs.h4_lines({"x": block}))
    assert set(block["subsets"]) == {"all", "synthetic", "edge", "difficulty_bearing"}
    assert block["subsets"]["synthetic"]["ci95"] is None
    lines = "\n".join(figs.consistency_lines(block, str))
    assert "synthetic: modal answer correct 6, wrong 0" in lines and "undefined" in lines
    assert "synthetic0" not in json.dumps(block)  # no case is named


# --- Labeling ---------------------------------------------------------------------------------

def labeling_repo(repo: Path, sha=None):
    cases = repo / figs.LABELED_CASES
    cases.parent.mkdir(parents=True)
    cases.write_bytes(b'{"made": "up"}\n')
    body = json.loads((ROOT / figs.LABELING_SUMMARY).read_text(encoding="utf-8"))
    body["inputs"]["answer_key"]["sha256"] = sha or hashlib.sha256(cases.read_bytes()).hexdigest()
    gate = body["pass_vs_pass"]["kappa"]["gate"]
    gate["kappa"], gate["ci"]["ci_lower"], gate["ci"]["ci_upper"] = 0.912, 0.841, 0.973  # made up, each different
    path = repo / figs.LABELING_SUMMARY
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(body), encoding="utf-8")


def test_labeling_block_needs_a_committed_summary_of_the_committed_cases(small):
    repo = small.repo
    assert figs.labeling_block(repo) == (None, f"{figs.LABELING_SUMMARY} is missing")
    labeling_repo(repo)
    assert figs.labeling_block(repo)[1].endswith("is not committed")
    git(repo, "add", "data", "docs")
    git(repo, "commit", "-q", "-m", "labels", when=LATER)
    block, why = figs.labeling_block(repo)
    assert why is None and block["name"] == "Self-verified" and block["adjudicated_cases"] == 26
    assert block["kappa"] == 0.912 and block["ci95"] == [0.841, 0.973]
    assert "0.912, case-bootstrap 95% [0.841, 0.973]" in figs.labeling_line(block)
    assert "name Self-verified" in figs.labeling_line(block)
    (repo / figs.LABELED_CASES).write_bytes(b"{}\n")
    assert "differs from the HEAD commit" in figs.labeling_block(repo)[1]
    git(repo, "commit", "-q", "-a", "-m", "other cases", when=LATER)
    assert "names another version" in figs.labeling_block(repo)[1]


def test_this_repository_labeling_record_is_readable():
    body = json.loads((ROOT / figs.LABELING_SUMMARY).read_text(encoding="utf-8"))
    assert body["inputs"]["answer_key"]["sha256"] == hashlib.sha256((ROOT / figs.LABELED_CASES).read_bytes()).hexdigest()


# --- End to end: four workers and an amendment ------------------------------------------------

def amend(env, monkeypatch, model_label="gamma", case="eval-mock-001"):
    """Record one amendment with scripts/review_amend.py: a synthetic-case narrative of one
    worker goes from none_wrong to wrong. Written, not committed."""
    rec = rf.load_frozen_record(str(env.packet))
    rid = next(r for r, info in rec.runs.items() if info["label"] == model_label)
    uid = next(m["unit_id"] for m in rec.members
               if m["run_id"] == rid and m["member_kind"] == "narrative" and m["sample_id"] == case)
    row = {"unit_id": uid, "row_kind": "narrative", "old_verdict": "none_wrong", "old_sentence": "",
           "old_error_type": "", "new_verdict": "wrong", "new_sentence": "1", "new_error_type": "amount",
           "reason": "made-up reason", "reviewer": REVIEWER, "date": LATER_DAY}
    filled = env.root / "amend.csv"
    rs.write_csv(filled, ra.AMENDMENT_COLUMNS, [row])
    argv = ["record", "--packet-dir", str(env.packet), "--second-look-dir", str(env.d2), "--filled", str(filled),
            "--reviewer", REVIEWER, "--date", LATER_DAY, "--repo", str(env.repo)]
    if env.d3.exists():
        argv += ["--blind-check-dir", str(env.d3)]
    monkeypatch.setattr(ra, "_today", lambda: (LATER + timedelta(days=1)).date())
    assert ra._record(ra.parser().parse_args(argv), freeze_check=lambda: []) == 0


SIGNED = f"Record amendment 1\n\nReviewed-by: {REVIEWER}, {LATER_DAY}"


def commit_amendment(env, message=SIGNED):
    git(env.repo, "add", ra.amendment_manifest_rel(RUN_ID))
    git(env.repo, "commit", "-q", "-m", message, when=LATER + timedelta(hours=1))


@pytest.fixture(scope="module")
def full_report(full_drawn, full_logs, tmp_path_factory):
    """The frozen and amended four-worker report, H1 read on the mock run's one synthetic case."""
    mp = pytest.MonkeyPatch()
    mp.setattr(rr.load_pilot_report(), "package_code_gaps", lambda repo, commit: [])
    mp.setattr(rr.load_pilot_report(), "running_package_gap", lambda repo: [])
    mp.setattr(figs, "H1_CASES", 1)
    env = copy_env(full_drawn, tmp_path_factory.mktemp("figures") / "run")
    score_second(env)
    commit_second(env)
    amend(env, mp)
    commit_amendment(env)
    try:
        return report(env, *full_items(full_logs))
    finally:
        mp.undo()  # before any other test of this file runs


def test_the_report_gives_every_hypothesis_and_the_consistency_block(full_report):
    text, payload = full_report
    assert payload["withheld"] is False, payload["withheld_reasons"]
    assert payload["h1"]["verdict"] == "holds" and payload["h1"]["model"] == SONNET55
    h2 = payload["h2"]
    assert h2["computed"] is True and h2["verdict"] == "not observed at n = 24"
    assert payload["h3"]["readings"]["review_settled"]["verdict"] == "holds"
    for w in payload["workers"].values():
        block = w["consistency"]
        assert set(block["subsets"]) == set(rr.SUBSETS) and block["subsets"]["edge"]["n"] == 30
        assert sum(c["n"] for c in block["subsets"]["all"]["calibration"]) == 55
        assert block["h4"]["arms"]["synthetic"]["informative"] is False
        assert w["record"]["fm008_by_subset"]["synthetic"] == 0
        assert set(w["log"]["fm002_by_subset"]) == set(rr.SUBSETS)
    for heading in ("== H1 (section 2)", "== H2 (section 2)", "== H3 (section 2)", "== H4 (section 2)",
                    "Sample Consistency (from the log alone", "== Amended figures: amended, never the score of record"):
        assert text.count(heading) >= 1, heading
    assert text.index("== H1") < text.index("== H2") < text.index("== H3") < text.index("== H4")
    template = text.split("== Template baseline", 1)[1].split("\n== ", 1)[0]
    assert "Sample Consistency and FM-007 are not reported for the template baseline" in template
    assert "ROC AUC" not in template and "consistency" not in payload["template"]
    json.dumps(payload, default=str)


def test_amended_figures_stand_beside_the_frozen_ones(full_report):
    text, payload = full_report
    a = payload["amended"]
    gamma = payload["workers"]["gamma"]["record"]
    assert gamma["figures"]["review_settled"]["synthetic"]["passed"] == 1                       # frozen, of record
    assert a["workers"]["gamma"]["figures"]["review_settled"]["synthetic"]["passed"] == 0       # amended, beside
    assert (a["workers"]["gamma"]["cases_now_failing"], a["workers"]["gamma"]["cases_now_passing"]) == (1, 0)
    assert a["workers"]["alpha"]["figures"]["review_settled"]["all"]["passed"] == \
        payload["workers"]["alpha"]["record"]["figures"]["review_settled"]["all"]["passed"]
    assert payload["h1"]["holds"] is True and a["h1"]["holds"] is False
    assert a["h1"]["readings"][h3.REVIEW_SETTLED]["means"][C] == 2.25  # an amount error
    assert a["h3"]["computed"] is True and a["rows"] == 1 and a["transitions"]["narrative"] == {"none_wrong to wrong": 1}
    labels = {r["second_look"] for r in a["workers"]["gamma"]["figures"]["review_settled"].values()}
    assert labels == {f"{rr.AMENDED_LABEL}; the frozen verdicts: second look confirmed"}
    g = a["workers"]["gamma"]
    assert set(g["figures"]) == {"review_settled", "audit_adjusted", "route_blind"}  # section 6: the three together
    assert g["figures"]["route_blind"]["synthetic"]["passed"] == \
        payload["workers"]["gamma"]["log"]["figures"]["route_blind"]["synthetic"]["passed"]
    assert g["review_found"]["synthetic"]["whole_narrative_wrong_epochs"] == 1
    assert payload["workers"]["gamma"]["record"]["review_found"]["synthetic"]["whole_narrative_wrong_epochs"] == 0
    assert g["defect_sensitivity"]["review_settled"]["synthetic"]["passed"] == 0
    assert set(g["fm008_by_subset"]) == set(rr.SUBSETS)
    tail = text.split("== Amended figures", 1)[1]
    assert "cases that now pass 0, now fail 1" in tail and "-- Amended H1" in tail and "-- Amended H3" in tail
    assert "decision D-A)" not in tail.split("\n== ", 1)[0]  # the frozen figures alone are of record
    assert "is evaluated on (decision D-A)" in text.split("== Amended figures", 1)[0]
    assert "amended, never of record: H1, " in tail and "amended, never of record: H3" in tail
    assert "evaluated on (decision D-A)" not in json.dumps(a, default=str)
    assert "made-up reason" not in text and "made-up reason" not in json.dumps(payload, default=str)


# --- Amendment checks on the small run ---------------------------------------------------------

def refused(env, small_logs, why):
    with pytest.raises(rr.Refused, match=why):
        report(env, *small_items(small_logs))


def test_no_amendment_leaves_no_amended_block(small, small_logs):
    commit_second(small)
    text, payload = report(small, *small_items(small_logs))
    assert payload["amended"] is None and "Amended" not in text
    assert payload["h1"]["computed"] is False and payload["h2"]["computed"] is False  # not the full run


def test_an_incomplete_or_changed_amendment_is_refused(small, small_logs, monkeypatch):
    commit_second(small)
    amend(small, monkeypatch, "beta")
    manifest, private = small.repo / ra.amendment_manifest_rel(RUN_ID), small.packet / ra.AMENDMENTS_FILE
    refused(small, small_logs, "is not committed")
    commit_amendment(small)
    assert report(small, *small_items(small_logs))[1]["amended"]["rows"] == 1
    data = private.read_bytes()
    private.unlink()
    refused(small, small_logs, "is not in the packet folder")
    private.write_bytes(data.replace(b"made-up reason", b"another reason"))
    refused(small, small_logs, "private_files does not match")
    private.write_bytes(data)
    held = manifest.read_bytes()
    manifest.unlink()
    refused(small, small_logs, "is missing")
    private.unlink()
    refused(small, small_logs, "missing from the folder")
    git(small.repo, "rm", "-q", "--cached", ra.amendment_manifest_rel(RUN_ID))
    git(small.repo, "commit", "-q", "-m", "drop the amendment", when=LATER + timedelta(hours=2))
    refused(small, small_logs, "was committed and is missing from the folder")  # deleting it does not hide it
    git(small.repo, "reset", "-q", "--soft", "HEAD~1")
    git(small.repo, "reset", "-q")
    private.write_bytes(data)
    manifest.write_bytes(held.replace(b'"rows": 1', b'"rows": 2'))
    refused(small, small_logs, "differs from the HEAD commit")
    git(small.repo, "commit", "-q", "-a", "-m", "edit the manifest", when=LATER + timedelta(hours=2))
    refused(small, small_logs, "2 commits touch the amendment manifest.*rows does not match")


def recommit(env, change, message=SIGNED, extra=None):
    """Write the amendment manifest with a change and commit it once."""
    path = env.repo / ra.amendment_manifest_rel(RUN_ID)
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **change}), encoding="utf-8")
    if extra:
        (env.repo / extra).write_text("x", encoding="utf-8")
        git(env.repo, "add", extra)
    commit_amendment(env, message)


@pytest.mark.parametrize("change, message, extra, why", [
    ({"reviewer": "Somebody Else"}, SIGNED, None, "manifest's reviewer does not match"),
    ({"date": "2999-01-01"}, SIGNED, None, "date is missing, unreadable or after today"),
    ({"date": "soon"}, SIGNED, None, "date is missing, unreadable or after today"),
    ({"second_look_disagreements": 7}, SIGNED, None, "second_look_disagreements does not match the second look"),
    ({"disagreements_amended": 5}, SIGNED, None, "disagreements_amended does not match the second look"),
    ({"disagreements_first_verdict_kept": 5}, SIGNED, None, "first_verdict_kept does not match the second look"),
    ({"rows_outside_disagreements": 5}, SIGNED, None, "rows_outside_disagreements does not match the second look"),
    ({"disagreements_unresolved": 99}, SIGNED, None, "unresolved count does not fit"),
    ({"disagreements_unresolved": None}, SIGNED, None, "unresolved count does not fit"),
    ({"kind": "other"}, SIGNED, None, "manifest's kind does not match"),
    ({"run_id": "other"}, SIGNED, None, "manifest's run_id does not match"),
    ({"first_manifest_sha256": "0" * 64}, SIGNED, None, "first_manifest_sha256 does not match"),
    ({"second_look_manifest_sha256": "0" * 64}, SIGNED, None, "second_look_manifest_sha256 does not match"),
    ({"transitions": {}}, SIGNED, None, "manifest's transitions does not match"),
    ({}, "Record amendment 1", None, "no Reviewed-by line"),
    ({}, SIGNED, "other.txt", "not in a commit of its own"),
])
def test_each_amendment_check_refuses_on_its_own(small, small_logs, monkeypatch, change, message, extra, why):
    commit_second(small)
    amend(small, monkeypatch, "beta")
    recommit(small, change, message, extra)
    refused(small, small_logs, why)


def test_a_second_amendment_is_refused_and_never_ignored(small, small_logs, monkeypatch):
    commit_second(small)
    amend(small, monkeypatch, "beta")
    commit_amendment(small)
    rel = ra.amendment_manifest_rel(RUN_ID).replace("amendment-1", "amendment-2")
    (small.repo / rel).write_text("{}", encoding="utf-8")
    refused(small, small_logs, "more than one amendment is recorded")
    git(small.repo, "add", rel)
    git(small.repo, "commit", "-q", "-m", "amendment 2", when=LATER + timedelta(hours=2))
    (small.repo / rel).unlink()
    refused(small, small_logs, "more than one amendment is recorded")


def test_an_amendment_committed_before_the_second_look_freeze_is_refused(small, small_logs, monkeypatch):
    amend(small, monkeypatch, "beta")
    commit_amendment(small)
    commit_second(small)
    refused(small, small_logs, "does not come after the second-look freeze")


def test_an_amendment_committed_with_the_second_look_is_refused(small, small_logs, monkeypatch):
    amend(small, monkeypatch, "beta")
    checks = SimpleNamespace(first_manifest={"run_id": RUN_ID}, second_info={"commit": "", "sha256": ""},
                             first_sha256="", second_manifest={}, record=None)
    commit_amendment(small)
    with pytest.raises(figs.FigureError, match="does not come after the second-look freeze"):
        figs.load_amendment(checks, small.packet, small.d2, small.repo, ra)


def test_amendment_rows_are_checked_again_against_the_frozen_record(small, small_logs, monkeypatch):
    commit_second(small)
    amend(small, monkeypatch, "beta")
    manifest, private = small.repo / ra.amendment_manifest_rel(RUN_ID), small.packet / ra.AMENDMENTS_FILE
    private.write_bytes(private.read_bytes().replace(b",amount,", b",no_such_type,"))
    man = json.loads(manifest.read_text(encoding="utf-8"))
    man["private_files"][ra.AMENDMENTS_FILE] = rs.sha256_file(private)
    manifest.write_text(json.dumps(man), encoding="utf-8")
    commit_amendment(small)
    refused(small, small_logs, "fail against the frozen record")


def test_the_withheld_report_reads_no_amendment_and_no_consistency(small, small_logs, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("read on the withheld path")
    for name in ("load_amendment", "consistency_block", "h1_block", "h2_block", "labeling_block"):
        monkeypatch.setattr(figs, name, boom)
    text, payload = report(small, *small_items(small_logs))  # the second look is scored, not committed
    assert payload["withheld"] is True and "ROC AUC" not in text and "== H4" not in text


def test_public_text_rules():
    for path in (ROOT / "scripts" / "report_figures.py", Path(__file__)):
        assert not re.search(DASHES, path.read_text(encoding="utf-8")) and b"\r" not in path.read_bytes()
    assert not BANNED.search((ROOT / "scripts" / "report_figures.py").read_text(encoding="utf-8"))
