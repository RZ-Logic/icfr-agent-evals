"""The H1, H2 and H4 blocks, Sample Consistency, the labeling line and the amendment checks of the run report.

NO API key, no model call. scripts/run_report.py loads this file and prints its blocks; it is
never run alone. It holds no rule of its own: every figure comes from the package at the run
commit (icfr_agent_evals/trials.py, consistency.py), and each verdict follows
PRE-REGISTRATION-PHASE-1.md section 2.

H1. The primary worker's mean on the 146 synthetic cases, over every (case, epoch), is at
least 2.9 of 3 on each of four anchors: correctness, fabrication, reconciling items and
completeness. The verdict reads the review-settled scores. The audit-adjusted means, the means
under the rule before D-R9 and the mean of the per-epoch faithfulness minimum stand beside it.
A different verdict under the rule before D-R9 is reported as not robust to the citation rule.
An unscored anchor counts as 0. H1 is not tested when the worker's second look is not confirmed
(decision D-L). Beside the verdict stands how near it is: per anchor, how many more outputs
falling from 3 to 0 would put the review-settled mean below 2.9.

H2. Code-caught FM-000, FM-001, FM-005, FM-006 and FM-015 on the 24 adversarial cases, only
where the code audit rules real_error (trials.audited_code_counts). extractor_error, codes with
no audit row and review-found errors are printed beside and never count. A zero result reads
"not observed at n = 24", and it needs all four workers. A whole narrative ruled wrong carries no
code, so its count is printed beside the review-found codes. Code-caught codes count answers and
review-found codes count findings, and the lines say so.

H3 is computed by h3.py. Here only its saturation flag is worked out a second time, exactly,
because a tie can be lost to rounding there; the registered flag stays official (decision D-R29).

H4 and Sample Consistency. consistency.report_from_log and consistency.h4_verdict per worker,
from the log alone. FM-007 is counted per subset; no case is named.

Amendments (decision D-M). When the repository, or any earlier commit of it, holds an amendment
manifest of the run, or the packet folder holds amendments.csv, both files must be there and
agree: the manifest is one commit of its own made after the second-look freeze, with the
reviewer's Reviewed-by line; it names both frozen manifests and the first record's reviewer, its
date is not after today, and it hashes the file, whose rows are checked again against the frozen
record. The disagreement counts are counted again from the second-look result. A second
amendment is refused, because this report reads one. Anything else is refused too, so an
amendment is never left out silently.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from icfr_agent_evals import consistency as sc
from icfr_agent_evals import h3
from icfr_agent_evals import regression
from icfr_agent_evals import roster
from icfr_agent_evals import trials

H1_CASES, H1_THRESHOLD = 146, Fraction(29, 10)
H2_CASES = 24
ANCHORS: tuple[str, ...] = h3.ANCHORS
HOLDS, DOES_NOT_HOLD = "holds", "does not hold"
SATURATION_NOTE = "near-ceiling synthetic scores are expected saturation, not evidence of task mastery"
LABELING_SUMMARY = "docs/evidence/labeling/summary.json"
LABELED_CASES = "data/eval/handwritten.jsonl"
UNTESTABLE_NOTE = ("discrimination could not be tested on the synthetic arm, so this support is not evidence that "
                   "agreement saturates (decision D-R19)")


H3_OF_RECORD = "the reading H3 is evaluated on (decision D-A)"
AMENDED_MARK = "amended, never of record: "
# What icfr_agent_evals/h3.py says of the second look, and what is true of it beside amended figures.
FROZEN_SECOND_LOOK: tuple[tuple[str, str], ...] = (
    ("(second look: ", "(second look of the frozen verdicts: "),
    ("second look confirmed its review-settled figures", "second look confirmed its frozen review-settled figures"),
    ("second look failed its gate for ", "the second look of the frozen verdicts failed its gate for "),
    ("no second-look units for ", "no second-look units among the frozen verdicts of "),
)


def relabel_amended(value: Any) -> Any:
    """The same text, list or mapping, with "the reading H1/H3 is evaluated on" and the second look
    said of the frozen verdicts only: on amended verdicts no reading carries the hypothesis, and
    the second look confirmed no amended figure."""
    if isinstance(value, str):
        for h in ("H1", "H3"):
            value = value.replace(H3_OF_RECORD.replace("H3", h), f"on amended verdicts, beside the reading {h} is evaluated on")
        for said, true in FROZEN_SECOND_LOOK:
            value = value.replace(said, true)
        return value
    if isinstance(value, Mapping):
        return {k: relabel_amended(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [relabel_amended(v) for v in value]
    return value


class FigureError(ValueError):
    """An input these blocks must not read; run_report turns it into a refusal."""


def digits_apart(value: float | None, threshold: float, digits: int = 4) -> str:
    """The value with this many decimals, or with as many as show that it is not the threshold it
    rounds onto."""
    if value is None:
        return "undefined"
    while value != threshold and float(f"{value:.{digits}f}") == threshold and digits < 17:
        digits += 1
    return f"{value:.{digits}f}"


def clopper_pearson(x: int, n: int) -> list[float] | None:
    """The exact two-sided 95% interval of x of n; None when n is 0. trials.clopper_pearson sums
    binomial terms, which overflow above about 1,000 outputs. This one reads the same limits from
    the incomplete beta function."""
    if n == 0:
        return None
    lo = 0.0 if x == 0 else trials._bisect(lambda p: regression._reg_inc_beta(x, n - x + 1, p, 1 - p), 0.0, 1.0, 0.025)
    hi = 1.0 if x == n else trials._bisect(lambda p: regression._reg_inc_beta(x + 1, n - x, p, 1 - p), 0.0, 1.0, 0.975)
    return [lo, hi]


# --- H1 -----------------------------------------------------------------------------------------

def _exact_means(report: trials.TrialReport, before_d_r9: bool) -> tuple[dict[str, Fraction], int]:
    """Per anchor and for the faithfulness minimum, the exact mean over every (case, epoch),
    with the count of unscored anchors read as 0. before_d_r9 scores fabrication 0 on an
    epoch with a citation omission, as h3.table_from_reports does."""
    totals: dict[str, Fraction] = {a: Fraction(0) for a in (*ANCHORS, h3.FAITHFULNESS)}
    blank = 0
    epochs = report.epochs
    for e in epochs:
        row: dict[str, Fraction] = {}
        for a in ANCHORS:
            v = e.anchors.get(a)
            blank += v is None
            row[a] = Fraction(v or 0)
        if before_d_r9 and (e.p12_omissions or e.review_found_omissions):
            row[h3.FABRICATION] = Fraction(0)
        row[h3.FAITHFULNESS] = min(row[h3.FABRICATION], row[h3.RECONCILING])
        for a, v in row.items():
            totals[a] += v
    return {a: t / len(epochs) for a, t in totals.items()}, blank


def _h1_reading(report: trials.TrialReport, before_d_r9: bool = False) -> dict[str, Any]:
    means, blank = _exact_means(report, before_d_r9)
    below = [a for a in ANCHORS if means[a] < H1_THRESHOLD]
    return {"means": {a: float(m) for a, m in means.items()}, "below": below, "all_at_or_above": not below,
            "faithfulness_minimum_at_or_above": means[h3.FAITHFULNESS] >= H1_THRESHOLD, "unscored": blank}


def zeros_to_fail(report: trials.TrialReport) -> dict[str, int]:
    """Per anchor: the smallest number of further outputs falling from 3 to 0 that puts its mean
    over every (case, epoch) below the threshold; 0 when the mean is below it already."""
    means, _ = _exact_means(report, False)
    n = len(report.epochs)
    # (sum - 3 z) / n < threshold first holds at the whole number after (sum - threshold n) / 3
    return {a: 0 if means[a] < H1_THRESHOLD else (means[a] - H1_THRESHOLD) * n // 3 + 1 for a in ANCHORS}


def h1_block(settled: trials.TrialReport | None, audit: trials.TrialReport | None, gate: str | None, *,
             cases: int | None = None) -> dict[str, Any]:
    """H1 from the primary worker's synthetic-case reports (section 2). settled is None when
    the run holds no log of the primary worker."""
    cases = H1_CASES if cases is None else cases
    base = {"model": roster.WORKER, "label": h3.MODEL_LABELS[roster.WORKER], "threshold": float(H1_THRESHOLD),
            "cases": cases}
    if settled is None or audit is None:
        return {**base, "computed": False, "reason": "this run holds no log of the primary worker"}
    if settled.n != cases or audit.n != cases:
        return {**base, "computed": False,
                "reason": f"H1 reads the {cases} synthetic cases; this run holds {settled.n}"}
    if gate not in h3.SECOND_LOOK_RESULTS:
        return {**base, "computed": False, "reason": "the primary worker has no second-look result"}
    readings = {h3.REVIEW_SETTLED: _h1_reading(settled), h3.AUDIT_ADJUSTED: _h1_reading(audit),
                h3.BEFORE_D_R9: _h1_reading(settled, before_d_r9=True)}
    tested = gate != h3.NOT_CONFIRMED
    holds = readings[h3.REVIEW_SETTLED]["all_at_or_above"]
    robust = holds == readings[h3.BEFORE_D_R9]["all_at_or_above"]
    return {**base, "computed": True, "second_look": gate, "tested": tested, "holds": holds if tested else None,
            "verdict": (HOLDS if holds else DOES_NOT_HOLD) if tested else h3.NOT_TESTED,
            "robust_to_citation_rule": robust if tested else None, "readings": readings,
            "zeros_to_fail": zeros_to_fail(settled)}


def h1_lines(block: Mapping[str, Any], *, amended: bool = False) -> list[str]:
    """amended labels a block computed on amended verdicts: it is never the H1 verdict, and the
    second look it names looked at the frozen verdicts."""
    mark = AMENDED_MARK if amended else ""
    if not block["computed"]:
        return [f"{mark}H1 not computed: {block['reason']}"]
    head = (f"{mark}H1, {block['label']}, {block['cases']} synthetic cases, every anchor mean at least "
            f"{block['threshold']} of 3: {block['verdict']} "
            f"(second look{' of the frozen verdicts' if amended else ''}: {block['second_look']})")
    lines = [head]
    if block["second_look"] == h3.SECOND_LOOK_EMPTY:
        lines.append(f"  no second-look units for {block['label']}: tested on figures labeled second look empty, never "
                     f"confirmed (decision D-R19)")
    if not block["tested"]:
        lines.append("  H1 is not tested: the second look did not confirm this worker's review-settled figures "
                     "(decision D-L); the means below carry no verdict")
    for name in h3.READINGS:
        r = block["readings"][name]
        means = ", ".join(f"{h3.ANCHOR_LABELS[a]} {r['means'][a]:.4f}" for a in ANCHORS)
        label = h3.READING_LABELS[name].replace(H3_OF_RECORD, H3_OF_RECORD.replace("H3", "H1"))
        lines.append(f"  {relabel_amended(label) if amended else label}"
                     f": {means}; faithfulness minimum, beside, {r['means'][h3.FAITHFULNESS]:.4f}"
                     + (f"; unscored anchors read as 0: {r['unscored']}" if r["unscored"] else ""))
        if block["tested"] and r["below"]:
            lines.append("    below the threshold: " + ", ".join(h3.ANCHOR_LABELS[a] for a in r["below"]))
    if not amended:
        lines.append(f"  further outputs falling from 3 to 0 that would put a review-settled mean below {block['threshold']} "
                     "(0: it is below already): "
                     + ", ".join(f"{h3.ANCHOR_LABELS[a]} {n}" for a, n in block["zeros_to_fail"].items()))
    if block["tested"]:
        settled = block["readings"][h3.REVIEW_SETTLED]
        if not block["robust_to_citation_rule"]:
            lines.append(f"  H1 is {h3.NOT_ROBUST_CITATION}: the rule before D-R9 gives the other verdict")
        if settled["all_at_or_above"] and not settled["faithfulness_minimum_at_or_above"]:
            lines.append("  the faithfulness minimum is below the threshold although each anchor is not; the verdict "
                         "reads the anchors one by one")
        if block["holds"]:
            lines.append(f"  {SATURATION_NOTE}")
    return lines


# --- H2 -----------------------------------------------------------------------------------------

def h2_block(rows: Mapping[str, Mapping[str, Any]], *, cases: int | None = None) -> dict[str, Any]:
    """H2 over every worker. rows: model id -> {"cases": adversarial cases, "audited":
    trials.audited_code_counts at its defaults, "review_found": code counts,
    "narrative_wrong" and "citation_omissions": review-found epochs that carry no code}."""
    cases = H2_CASES if cases is None else cases
    base = {"cases": cases, "codes": list(trials.H2_CODES)}
    if sorted(rows) != sorted(h3.WORKERS):
        return {**base, "computed": False,
                "reason": f"H2 reads the four roster workers {sorted(h3.WORKERS)}; this run holds {sorted(rows)}"}
    odd = {h3.MODEL_LABELS[m]: r["cases"] for m, r in rows.items() if r["cases"] != cases}
    if odd:
        return {**base, "computed": False, "reason": f"H2 reads the {cases} adversarial cases; this run holds {odd}"}
    per_model = {}
    for m in h3.WORKERS:
        audited = rows[m]["audited"]
        per_model[m] = {"label": h3.MODEL_LABELS[m], "real_error": dict(audited.get(trials.REAL_ERROR) or {}),
                        "extractor_error": dict(audited.get(trials.EXTRACTOR_ERROR) or {}),
                        "not_audited": dict(audited.get(trials.NOT_AUDITED) or {}),
                        "review_found": dict(rows[m]["review_found"]), "narrative_wrong": rows[m]["narrative_wrong"],
                        "citation_omissions": rows[m]["citation_omissions"]}
    observed = [m for m in h3.WORKERS if sum(per_model[m]["real_error"].values())]
    verdict = "observed" if observed else f"not observed at n = {cases}"
    return {**base, "computed": True, "observed": bool(observed), "verdict": verdict,
            "observed_for": [h3.MODEL_LABELS[m] for m in observed], "per_model": per_model}


def _codes(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{c} {n}" for c, n in counts.items()) or "none"


REVIEW_CODE_UNITS = ("a review-found code counts findings, not answers: one answer can hold several findings, a finding that "
                     "records several codes is counted under each, and a combined label such as FM-002/FM-003 is one "
                     "finding under one label")


def h2_lines(block: Mapping[str, Any]) -> list[str]:
    if not block["computed"]:
        return [f"H2 not computed: {block['reason']}"]
    tail = (f" for {', '.join(block['observed_for'])}, an existence proof" if block["observed"]
            else ", which is not evidence of robustness")
    lines = [f"H2, {block['cases']} adversarial cases, at least one audited {', '.join(block['codes'])}: "
             f"{block['verdict']}{tail}"]
    for r in block["per_model"].values():
        lines.append(f"  {r['label']}, answers (one try of one case) by code-caught code: ruled real_error "
                     f"{_codes(r['real_error'])}; beside, never counted: ruled extractor_error "
                     f"{_codes(r['extractor_error'])}, no audit row {_codes(r['not_audited'])}, answers with a whole "
                     f"narrative ruled wrong {r['narrative_wrong']}; review findings, never counted: ruled wrong, by code, "
                     f"{_codes(r['review_found'])}, ruled citation omission {r['citation_omissions']}")
    lines.append(f"  units: a code-caught code counts once per answer; {REVIEW_CODE_UNITS}")
    return lines


# --- H3: the exact saturation rule -----------------------------------------------------------------

def saturation_exact(reports_by_model: Mapping[str, Mapping[str, trials.TrialReport]], reading: str) -> dict[str, bool]:
    """Per anchor: whether the Sonnet 5.5 and Opus 5.5 difference lies within one standard error,
    worked out in exact fractions. h3.py compares two floats, so rounding can lose a tie, which
    counts as saturation (decision D-R20). With z the difference of one case summed over its tries,
    the mean lies within one standard error exactly when (sum of z)^2 <= sum of z^2.
    reports_by_model holds each model's review-settled and audit-adjusted report; reading is one of
    h3.READINGS, and h3.table_from_reports builds the scores that reading compares."""
    kind = trials.AUDIT_ADJUSTED if reading == h3.AUDIT_ADJUSTED else trials.REVIEW_SETTLED
    table, _ = h3.table_from_reports({m: reports_by_model[m][kind] for m in h3.SATURATION_PAIR},
                                     before_d_r9=reading == h3.BEFORE_D_R9)
    low, high = (table[m] for m in h3.SATURATION_PAIR)
    out = {}
    for anchor in ANCHORS:
        z = [sum(map(Fraction, high[sid].epochs[anchor])) - sum(map(Fraction, low[sid].epochs[anchor])) for sid in high]
        out[anchor] = sum(z) ** 2 <= sum(d * d for d in z)
    return out


def saturation_lines(reading: str, result: Mapping[str, Any], mark: str = "") -> list[str]:
    """One line per anchor whose exact saturation flag differs from the registered one."""
    words = {True: "within one standard error", False: "not within one standard error"}
    return [f"{mark}H3 saturation in exact arithmetic, {reading.replace('_', ' ')}, {h3.ANCHOR_LABELS[a]}: {words[exact]}; the "
            f"registered code says {words[not exact]} because it compares rounded numbers. The registered flag stays "
            "official (decision D-R29)"
            for a, exact in result["saturation_exact"].items()
            if exact != result["beside"]["saturation"][a]["cross_model_saturation"]]


# --- Sample Consistency and H4 -------------------------------------------------------------------

def _summary_row(s: sc.SubsetSummary) -> dict[str, Any]:
    d = s.discrimination
    return {"n": s.n, "modal_correct": d.n_correct, "modal_wrong": d.n_wrong, "accuracy": s.accuracy,
            "mean_agreement": s.mean_agreement, "auc": d.auc, "ci95": [d.ci_low, d.ci_high] if d.ci_defined else None,
            "undefined_because": d.note or d.ci_note, "fm007": s.fm007_count,
            "calibration": [{"agreement": r.agreement, "n": r.n, "correct": r.correct} for r in s.calibration]}


def _arm_reason(arm: sc.H4Arm) -> str:
    """The arm's reason, with the lower bound's digits that show it is not the 0.5 it rounds onto."""
    low = arm.discrimination.ci_low
    if low is None:
        return arm.reason
    short, shown = f"{low:.4f}", digits_apart(low, sc.H4_THRESHOLD)
    return arm.reason.replace(f"CI lower bound {short} ", f"CI lower bound {shown} ").replace(f"CI [{short},", f"CI [{shown},")


def _h4_text(v: sc.H4Verdict) -> str:
    text = sc.format_h4(v)
    for name, arm in (("synthetic arm", v.synthetic), ("difficulty-bearing arm", v.difficulty_bearing)):
        text = text.replace(f"{name} {arm.reason}", f"{name} {_arm_reason(arm)}")
    return text


def consistency_block(log: Any, k: int, subsets_of: Callable[[str | None], Sequence[str]],
                      order: Sequence[str]) -> dict[str, Any]:
    """Sample Consistency per report subset and the H4 verdict of one worker log. The run
    configuration was checked when the log was read."""
    report = sc.report_from_log(log, k, run_config=False)
    rows = {}
    for subset in order:
        samples = [s for s in report.samples if subset in subsets_of(s.case_kind)]
        if samples:
            rows[subset] = _summary_row(sc.summarize(subset, samples, report.k))
    v = sc.h4_verdict(report)
    syn = v.synthetic.discrimination
    untestable = v.supported and not syn.ci_defined
    return {"subsets": rows, "h4": {
        "model": v.model, "is_h4_test": v.is_h4_test, "supported": v.supported, "text": _h4_text(v),
        "scope_issues": list(v.scope_issues), "synthetic_not_testable": not syn.ci_defined,
        "difficulty_bearing_not_testable": not v.difficulty_bearing.discrimination.ci_defined,
        "note": UNTESTABLE_NOTE if untestable else None,
        "arms": {a.subset: {"informative": a.informative, "reason": _arm_reason(a)}
                 for a in (v.synthetic, v.difficulty_bearing)}}}


def _num(v: float | None) -> str:
    return "undefined" if v is None else f"{v:.3f}"


def consistency_lines(block: Mapping[str, Any], name_of: Callable[[str], str]) -> list[str]:
    lines = ["  Sample Consistency (from the log alone; calibration is reported, not scored):"]
    for subset, r in block["subsets"].items():
        ci = (f"[{digits_apart(r['ci95'][0], sc.H4_THRESHOLD, 3)}, {r['ci95'][1]:.3f}]" if r["ci95"]
              else f"undefined ({r['undefined_because']})")
        table = ", ".join(f"{c['agreement']:.2f}: {c['correct']}/{c['n']}" for c in r["calibration"])
        lines.append(f"    {name_of(subset)}: modal answer correct {r['modal_correct']}, wrong {r['modal_wrong']}; mean "
                     f"agreement {_num(r['mean_agreement'])}; ROC AUC {_num(r['auc'])}, DeLong 95% {ci}; FM-007 "
                     f"{r['fm007']} case(s); correct by agreement level {table}")
    return lines


def h4_lines(blocks: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = []
    for b in blocks.values():
        lines.append(b["h4"]["text"])
        for arm, a in b["h4"]["arms"].items():
            lines.append(f"  {arm} arm: {a['reason']}"
                         + ("; discrimination could not be tested there" if b["h4"][f"{arm}_not_testable"] else ""))
        if b["h4"]["note"]:
            lines.append(f"  {b['h4']['note']}")
    return lines


# --- Labeling record --------------------------------------------------------------------------------

def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True)


def committed_gap(repo: Path, rel: str) -> str | None:
    """Why repo/rel is not a file that equals its copy in HEAD, else None."""
    if not (repo / rel).is_file():
        return f"{rel} is missing"
    if _git(repo, "cat-file", "-e", f"HEAD:{rel}").returncode != 0:
        return f"{rel} is not committed"
    if _git(repo, "diff", "--quiet", "HEAD", "--", rel).returncode != 0:
        return f"{rel} differs from the HEAD commit"
    return None


def labeling_block(repo: Path) -> tuple[dict[str, Any] | None, str | None]:
    """(the labeling figures, None), or (None, why they cannot be read). Read only when the
    summary is committed and names the committed hand-written cases by SHA-256."""
    for rel in (LABELING_SUMMARY, LABELED_CASES):
        gap = committed_gap(repo, rel)
        if gap:
            return None, gap
    try:
        body = json.loads((repo / LABELING_SUMMARY).read_text(encoding="utf-8"))
        gate = body["pass_vs_pass"]["kappa"]["gate"]
        out = {"file": LABELING_SUMMARY, "statistic": body["pass_vs_pass"]["kappa"]["statistic"],
               "kappa": gate["kappa"], "ci95": [gate["ci"]["ci_lower"], gate["ci"]["ci_upper"]],
               "threshold": gate["threshold"], "name": gate["name"], "items": gate["items"],
               "adjudicated_cases": body["pass_vs_pass"]["kappa"]["disagreed_cases"]["adjudicated_case_count"]["count"],
               "cases": body["inputs"]["answer_key"]["cases"]}
        named = body["inputs"]["answer_key"]["sha256"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, f"{LABELING_SUMMARY} cannot be read ({type(e).__name__})"
    if hashlib.sha256((repo / LABELED_CASES).read_bytes()).hexdigest() != named:
        return None, f"{LABELING_SUMMARY} names another version of {LABELED_CASES}"
    return out, None


def labeling_line(block: Mapping[str, Any]) -> str:
    lo, hi = block["ci95"]
    ci = "undefined" if lo is None or hi is None else f"[{lo:.3f}, {hi:.3f}]"
    return (f"labeled subset ({block['cases']} cases): name {block['name'] or 'none'}; {block['statistic']} "
            f"{_num(block['kappa'])}, case-bootstrap 95% {ci}, threshold {block['threshold']}, {block['items']} items; "
            f"adjudicated cases {block['adjudicated_cases']} (from {block['file']})")


# --- Amendments (decision D-M) -----------------------------------------------------------------------

def _amendment_files(repo: Path, run_id: str, rel: str) -> set[str]:
    """Every amendment manifest of the run in the folder or in any commit HEAD holds, a deleted
    one included. Without --full-history git leaves out a side branch whose change a merge dropped."""
    pattern = f"{run_id}-amendment-*"
    folder = Path(rel).parent
    ever = _git(repo, "log", "--full-history", "--format=", "--name-only", "HEAD", "--",
                f":(glob){folder.as_posix()}/{pattern}")
    if ever.returncode != 0:
        raise FigureError("the history of the amendment manifests cannot be read")
    return ({line for line in ever.stdout.decode("utf-8", "replace").splitlines() if line}
            | {(folder / p.name).as_posix() for p in (repo / folder).glob(pattern)})


def _manifest_commits(repo: Path, rel: str) -> list[str]:
    """The commits that touch the manifest: those of the simplified history, then any other commit
    of the full one that is no merge. A merge that only takes over one parent's copy is not one."""
    seen: list[str] = []
    for more in ((), ("--full-history", "--no-merges")):
        got = _git(repo, "log", *more, "--format=%H", "HEAD", "--", rel)
        if got.returncode != 0:
            raise FigureError("the history of the amendment manifest cannot be read")
        seen += [c for c in got.stdout.decode("ascii", "replace").split() if c not in seen]
    return seen


def _commit_gaps(repo: Path, commit: str, rel: str, signed: str) -> list[str]:
    gaps = []
    names = _git(repo, "show", "--format=", "--name-only", commit).stdout.decode("utf-8", "replace").split()
    if names != [rel]:
        gaps.append("the amendment manifest is not in a commit of its own")
    lines = _git(repo, "show", "-s", "--format=%(trailers:key=Reviewed-by,valueonly)", commit).stdout.decode("utf-8", "replace")
    if signed not in [line.strip() for line in lines.splitlines()]:
        gaps.append("the amendment commit has no Reviewed-by line with the manifest's reviewer and date")
    return gaps


def _count_gaps(man: Mapping[str, Any], rows: Sequence[Mapping[str, str]], found: Sequence[set[str]]) -> list[str]:
    """The manifest's disagreement counts against the second-look result."""
    ids = {r["unit_id"] for r in rows}
    on, left = sum(1 for units in found if units & ids), man.get("disagreements_unresolved")
    if type(left) is not int or left < 0 or on + left > len(found):
        return ["the amendment manifest's unresolved count does not fit the second look"]
    want = {"second_look_disagreements": len(found), "disagreements_amended": on,
            "disagreements_first_verdict_kept": len(found) - on - left,
            "rows_outside_disagreements": len(ids - set().union(*found))}
    return [f"the amendment manifest's {k} does not match the second look" for k, v in want.items() if man.get(k) != v]


def load_amendment(checks: Any, packet_dir: str | Path, second_look_dir: str | Path, repo: Path,
                   ra: Any) -> dict[str, Any] | None:
    """The recorded amendment, checked, or None when the run has none. ra is
    scripts/review_amend.py. Returns {"record": the amended record, "manifest", "rel",
    "sha256", "commit"}."""
    run_id = str((checks.first_manifest or {}).get("run_id") or "")
    rel = ra.amendment_manifest_rel(run_id)
    private = Path(packet_dir) / ra.AMENDMENTS_FILE
    ever = _amendment_files(repo, run_id, rel)
    if ever - {rel}:
        raise FigureError(f"more than one amendment is recorded, and this report reads one: {', '.join(sorted(ever))}")
    if not (repo / rel).exists() and not private.exists():
        if ever:
            raise FigureError(f"{rel} was committed and is missing from the folder")
        return None
    gap = committed_gap(repo, rel)
    if gap:
        raise FigureError(f"amendment manifest: {gap}")
    if not private.is_file():
        raise FigureError(f"{rel} is recorded, but {ra.AMENDMENTS_FILE} is not in the packet folder")
    data = (repo / rel).read_bytes()
    try:
        man = json.loads(data.decode("utf-8"))
        rows = ra.rs.read_csv(private, ra.AMENDMENT_COLUMNS)
    except (OSError, ValueError) as e:
        raise FigureError(f"the amendment cannot be read ({type(e).__name__})") from e
    gaps = []
    commits = _manifest_commits(repo, rel)
    if len(commits) != 1:
        gaps.append(f"{len(commits)} commits touch the amendment manifest, not one")
    second = str(checks.second_info.get("commit") or "")
    if commits and (not second or commits[-1] == second
                    or _git(repo, "merge-base", "--is-ancestor", second, commits[-1]).returncode != 0):
        gaps.append("the amendment manifest's commit does not come after the second-look freeze")
    want = {"kind": "review_amendment", "run_id": run_id, "first_manifest_sha256": checks.first_sha256,
            "second_look_manifest_sha256": checks.second_info.get("sha256"),
            "private_files": {ra.AMENDMENTS_FILE: hashlib.sha256(private.read_bytes()).hexdigest()},
            "rows": len(rows), "transitions": ra._transitions(rows),
            "reviewer": (checks.first_manifest or {}).get("reviewer")}
    gaps += [f"the amendment manifest's {k} does not match" for k, v in want.items() if man.get(k) != v]
    dated = ra.rf._parse_date(str(man.get("date")))
    if dated is None or dated > ra._today():
        gaps.append("the amendment manifest's date is missing, unreadable or after today")
    if not gaps:
        gaps = _commit_gaps(repo, commits[0], rel, f"{man['reviewer']}, {man['date']}")
    if not gaps:
        second_date = ra.rf._parse_date(str((checks.second_manifest or {}).get("date")))
        gaps = ra.amendment_gaps(checks.record, rows, reviewer=str(man.get("reviewer")), not_before=second_date, until=dated)
        gaps = [f"{len(gaps)} amendment row check(s) fail against the frozen record"] if gaps else []
    if not gaps:
        try:
            gaps = _count_gaps(man, rows, ra._disagreement_units(checks.record, Path(second_look_dir)))
        except (ra.Refused, OSError, ValueError, KeyError) as e:
            gaps = [f"the second-look disagreements cannot be counted ({type(e).__name__})"]
    if gaps:
        raise FigureError("; ".join(gaps))
    return {"record": ra.amended_record(checks.record, rows), "manifest": man, "rel": rel,
            "sha256": hashlib.sha256(data).hexdigest(), "commit": commits[0]}


def amendment_summary(amendment: Mapping[str, Any]) -> dict[str, Any]:
    man = amendment["manifest"]
    return {"manifest": amendment["rel"], "manifest_sha256": amendment["sha256"], "commit": amendment["commit"],
            **{k: man.get(k) for k in ("rows", "transitions", "second_look_disagreements", "disagreements_amended",
                                       "disagreements_unresolved", "disagreements_first_verdict_kept", "reviewer",
                                       "date")}}


def fm002_by_subset(reliability_trials: Sequence[Any], kind_of: Mapping[str, str | None],
                    subsets_of: Callable[[str | None], Sequence[str]], order: Sequence[str]) -> dict[str, dict[str, int]]:
    """FM-002 by direction per subset, (case, epoch) pairs, from reliability.evaluate_trial."""
    out: dict[str, Counter] = {}
    for t in reliability_trials:
        for subset in subsets_of(kind_of.get(t.sample_id)):
            row = out.setdefault(subset, Counter())
            if t.fm002_direction is not None:
                row[t.fm002_direction] += 1
    return {s: dict(sorted(out[s].items())) for s in order if s in out}
