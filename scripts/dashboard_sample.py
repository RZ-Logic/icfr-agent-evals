"""Made-up figures for the results page, in the shape of the run report's JSON.

    scripts/build_dashboard.py --sample --out sample.html

sample_payload is the report, sample_scan the scanner results beside it.

Nothing here is read from a log, a record or a grade. The four models are invented and stand for
no real model: they carry tree names, the comparisons between them do not follow the real H3
order, and their strength is a number typed below. The page built from this payload says on
every schedule that its figures are made up. The verdicts are worked out from the made-up figures
with the rules of pre-registration section 2, so the page also shows verdicts that fail. A count
that two schedules show is made once: the errors behind H2 are the codes on the adversarial cases,
and a figure on all cases is the sum of its parts.
"""

from __future__ import annotations

import math
import random
from typing import Any

from icfr_agent_evals import h3
from icfr_agent_evals import trials as tr

SEED = 20260101
K = 4
SUBSETS = {"synthetic": 146, "edge": 30, "adversarial": 24}
MODELS = {"sample/ash": "Ash", "sample/elm": "Elm", "sample/fir": "Fir", "sample/oak": "Oak"}
STRENGTH = {"sample/ash": 0.84, "sample/elm": 0.66, "sample/fir": 0.89, "sample/oak": 0.76}
PRIMARY = "sample/ash"
COMPARED = (("sample/elm", "sample/fir"), ("sample/oak", "sample/ash"), ("sample/fir", "sample/ash"))
CODES = ("FM-000", "FM-001", "FM-002", "FM-003", "FM-004", "FM-005", "FM-015", "FM-016")
GROUNDING, COVERAGE = "faithfulness.narrative_grounding", "completeness.narrative_coverage"


def _figure(passed: int, n: int) -> dict[str, Any]:
    return {"passed": passed, "n": n, "rate": passed / n, "ci95": list(tr.clopper_pearson(passed, n))}


def _by_subset(passed: dict[str, int]) -> dict[str, Any]:
    out = {s: _figure(passed[s], n) for s, n in SUBSETS.items()}
    out["all"] = _figure(sum(passed.values()), sum(SUBSETS.values()))
    out["difficulty_bearing"] = _figure(passed["edge"] + passed["adversarial"], SUBSETS["edge"] + SUBSETS["adversarial"])
    return out


def _figures(passed: dict[str, int]) -> dict[str, Any]:
    """One reading by subset, each figure with the same one under the rule before D-R9: a tenth fewer."""
    older = _by_subset({s: v - math.ceil(v / 10) for s, v in passed.items()})
    return {s: {**f, "before_d_r9": older[s]} for s, f in _by_subset(passed).items()}


def _breaks(broken: int, cases: int, epochs: int) -> dict[str, Any]:
    """The tries with no readable answer: their share, and the cases that hold at least one."""
    return {"format_break_epochs": broken, "format_break_rate": broken / epochs,
            "format_break_ci95": list(tr.clopper_pearson(broken, epochs)),
            "format_break_cases": cases, "format_break_cases_ci95": list(tr.clopper_pearson(cases, epochs // K))}


def _rate(tagged: int, denominator: int) -> dict[str, Any]:
    return {"tagged": tagged, "denominator": denominator, "rate": tagged / denominator,
            "ci95": list(tr.clopper_pearson(tagged, denominator))}


def _cited(share: float) -> dict[str, Any]:
    return _by_subset({s: round(n * share) for s, n in SUBSETS.items()})


def _spread(by_subset: dict[str, Any], join) -> dict[str, Any]:
    return {"all": join([by_subset[s] for s in SUBSETS]), **by_subset,
            "difficulty_bearing": join([by_subset["edge"], by_subset["adversarial"]])}


def _sum(rows: list[dict[str, int]]) -> dict[str, int]:
    return {c: sum(r.get(c, 0) for r in rows) for c in sorted({c for r in rows for c in r})}


def _mean(mean: float, n: int, sd: float) -> dict[str, Any]:
    se = sd / math.sqrt(n)
    return {"mean": mean, "se": se, "ci95_low": max(mean - 1.96 * se, 0.0), "ci95_high": min(mean + 1.96 * se, 3.0)}


def _anchor_means(rng: random.Random, skill: float) -> dict[str, Any]:
    raw = {s: {a: 3 - round((1 - skill) * rng.uniform(0.35, 1.0) * hard, 3) for a in h3.ANCHORS}
           for s, hard in (("synthetic", 0.35), ("edge", 1.6), ("adversarial", 1.9))}

    def joined(names):
        total = sum(SUBSETS[s] for s in names)
        return {a: _mean(sum(raw[s][a] * SUBSETS[s] for s in names) / total, total, 0.45) for a in h3.ANCHORS}
    return {"all": joined(SUBSETS), **{s: joined([s]) for s in SUBSETS}, "difficulty_bearing": joined(["edge", "adversarial"])}


def _consistency(rng: random.Random, skill: float, passed: dict[str, int]) -> dict[str, Any]:
    """passed: the cases right on every try before the review. In each the four tries agree and the answer is right."""
    def one(n, base, floor=0.62, parts=(), least=0):
        shares = {0.25: 0.02, 0.5: 0.10, 0.75: 0.20}
        split = min(1.0, (n - least) / (n * sum(shares.values())))
        cells = [{"agreement": a, "n": math.floor(n * w * split), "correct": 0} for a, w in shares.items()]
        cells.append({"agreement": 1.0, "n": n - sum(c["n"] for c in cells), "correct": 0})
        for c in cells:
            c["correct"] = min(c["n"], round(c["n"] * min(1.0, base * (0.35 + 0.65 * c["agreement"]))))
        cells[-1]["correct"] = max(cells[-1]["correct"], least)
        if parts:
            cells = [{"agreement": c["agreement"], **{k: sum(x["calibration"][i][k] for x in parts) for k in ("n", "correct")}}
                     for i, c in enumerate(cells)]
        right = sum(c["correct"] for c in cells)
        testable = 0 < right < n and n >= 24
        auc = min(0.97, floor + 0.2 * rng.random()) if testable else None
        half = 1.1 / math.sqrt(n)
        return {"n": n, "modal_correct": right, "modal_wrong": n - right, "accuracy": right / n,
                "mean_agreement": sum(c["agreement"] * c["n"] for c in cells) / n, "auc": auc,
                "ci95": [max(auc - half, 0.0), min(auc + half, 1.0)] if testable else None,
                "undefined_because": None if testable else "no wrong answers to compare with",
                "fm007": cells[-1]["n"] - cells[-1]["correct"], "calibration": cells}
    kinds = {"synthetic": one(146, min(1.0, skill + 0.12), 0.46, least=passed["synthetic"]),
             "edge": one(30, skill - 0.1, least=passed["edge"]), "adversarial": one(24, skill - 0.14, least=passed["adversarial"])}
    subsets = {"all": one(200, skill, parts=list(kinds.values())), **kinds,
               "difficulty_bearing": one(54, skill, parts=[kinds["edge"], kinds["adversarial"]])}
    # Section 2, H4: agreement says nothing on the standard cases and something on the hard ones.
    tells = {s: subsets[s]["ci95"] is not None and subsets[s]["ci95"][0] > 0.5 for s in ("synthetic", "difficulty_bearing")}
    supported = tells["difficulty_bearing"] and not tells["synthetic"]
    return {"subsets": subsets, "h4": {"is_h4_test": True, "supported": supported, "synthetic_not_testable": subsets["synthetic"]["ci95"] is None,
                                       "difficulty_bearing_not_testable": subsets["difficulty_bearing"]["ci95"] is None}}


def _zeros_to_fail(mean: float, answers: int) -> int:
    """How many more answers would have to fall from 3 to 0 before the mean is below 2.9."""
    return 0 if mean < 2.9 else math.floor(round((mean - 2.9) * answers / 3, 9)) + 1


def _icc(estimate: float, low: float, high: float) -> dict[str, Any]:
    return {"icc_a1": {"estimate": estimate, "ci_lower": low, "ci_upper": high, "n": 160, "defined": True}}


def _pair(n: int, exact: int, within: int, difference: float, icc: float) -> dict[str, Any]:
    return {"n": n, "exact": exact, "within_one": within, "difference": difference, "icc_a1": icc,
            "mean_first": 2.0 + difference, "mean_second": 2.0}


def sample_payload() -> dict[str, Any]:
    """The made-up report. The same figures come out every time."""
    rng = random.Random(SEED)
    skill = STRENGTH
    workers, passed = {}, {}
    for i, (model, sk) in enumerate(skill.items()):
        base = {s: round(n * max(0.05, sk - hard + rng.uniform(-0.03, 0.03)))
                for (s, n), hard in zip(SUBSETS.items(), (0.02, 0.24, 0.32))}
        passed[model] = base
        bump = {s: min(SUBSETS[s], v + rng.randint(0, 3)) for s, v in base.items()}
        blind = {s: min(SUBSETS[s], v + rng.randint(3, 7)) for s, v in bump.items()}
        codes = {s: {c: v for c in CODES if (v := round(rng.random() * (1 - sk) * n * 0.22))} for s, n in SUBSETS.items()}
        found = {s: {c: v for c in ("FM-001", "FM-002", "FM-016") if (v := round(rng.random() * (1 - sk) * n * 0.12))}
                 for s, n in SUBSETS.items()}
        if model == "sample/elm":  # a planted instruction stands in adversarial cases only
            codes["adversarial"]["FM-006"] = 1
        overruled = {"FM-005": 2} if codes["synthetic"].get("FM-005", 0) >= 2 else {}
        wrong = {s: round((1 - sk) * n * 0.3) for s, n in SUBSETS.items()}
        sent = {s: round(n * K * share) for (s, n), share in zip(SUBSETS.items(), (0.55, 0.7, 0.8))}
        broken = {s: codes[s].get("FM-000", 0) for s in SUBSETS}
        epochs = _spread({s: {"epochs": n * K, "routed_epochs": sent[s], "routing_rate": sent[s] / (n * K), "fm_codes": codes[s],
                              **_breaks(broken[s], broken[s] - broken[s] // 3, n * K)} for s, n in SUBSETS.items()},
                         lambda rows: {"epochs": (total := sum(r["epochs"] for r in rows)), "fm_codes": _sum([r["fm_codes"] for r in rows]),
                                       "routed_epochs": (routed := sum(r["routed_epochs"] for r in rows)), "routing_rate": routed / total,
                                       **_breaks(*(sum(r[k] for r in rows) for k in ("format_break_epochs", "format_break_cases")), total)})
        # Every note of a hard case is read, and on a standard case the ones code sent on or flagged.
        read = _spread({s: {"routed": sent[s], "fm_coded": 6 if s == "synthetic" else 0,
                            "narrative_only": 0 if s == "synthetic" else n * K - sent[s]} for s, n in SUBSETS.items()}, _sum)
        fm008 = _spread({s: rng.randint(1, 6) for s in SUBSETS}, sum)
        workers[f"w{i + 1}"] = {
            "model": model, "sha256": f"{rng.getrandbits(256):064x}",
            "log": {"figures": {"route_blind": _figures(blind)}, "epochs": epochs, "citation_pass4": _cited(sk - 0.07)},
            "record": {"figures": {"review_settled": _figures(base), "audit_adjusted": _figures(bump)},
                       "anchor_means": {"review_settled": _anchor_means(rng, sk)}, "fm008_by_subset": fm008,
                       "code_audit_counts": {"real_error": {c: v - overruled.get(c, 0) for c, v in _sum(list(codes.values())).items()},
                                             "extractor_error": overruled},
                       "record_tables": {s: {"narrative_members_by_class": v} for s, v in read.items()},
                       "review_found": _spread({s: {"codes": found[s], "whole_narrative_wrong_epochs": wrong[s],
                                                    "citation_omissions": 0} for s in SUBSETS},
                                               lambda rows: {"codes": _sum([r["codes"] for r in rows]), "citation_omissions": 0,
                                                             "whole_narrative_wrong_epochs": sum(
                                                                 r["whole_narrative_wrong_epochs"] for r in rows)})},
            "consistency": _consistency(rng, sk, blind),
            "second_look": {"kappa": (kappa := 0.80 + 0.04 * i), "ci_lower": kappa - 0.13, "ci_upper": min(kappa + 0.09, 1.0),
                            "drawn": 40, "disagreements": 4 - i, "gate": {"result": h3.CONFIRMED}}}
    label_of = {w["model"]: label for label, w in workers.items()}
    means = {m: workers[label_of[m]]["record"]["anchor_means"]["review_settled"] for m in MODELS}

    h1_means = {a: means[PRIMARY]["synthetic"][a]["mean"] for a in h3.ANCHORS}
    h1_means[h3.FAITHFULNESS] = min(h1_means[h3.FABRICATION], h1_means[h3.RECONCILING]) - 0.01
    below = [a for a in h3.ANCHORS if h1_means[a] < 2.9]
    h1 = {"computed": True, "model": PRIMARY, "label": MODELS[PRIMARY], "threshold": 2.9, "cases": SUBSETS["synthetic"],
          "second_look": h3.CONFIRMED, "tested": True, "holds": not below,
          "verdict": "does not hold" if below else "holds", "robust_to_citation_rule": True,
          "zeros_to_fail": {a: _zeros_to_fail(h1_means[a], SUBSETS["synthetic"] * K) for a in h3.ANCHORS},
          "readings": {h3.REVIEW_SETTLED: {"means": h1_means, "below": below,
                                             "faithfulness_minimum_at_or_above": h1_means[h3.FAITHFULNESS] >= 2.9}}}
    hard = {m: workers[label_of[m]]["log"]["epochs"]["adversarial"]["fm_codes"] for m in MODELS}
    seen = {m: workers[label_of[m]]["record"]["review_found"]["adversarial"] for m in MODELS}
    # The mistakes of the checker stand on standard cases, so every code here is a real error.
    real = {m: {c: v for c, v in codes.items() if c in tr.H2_CODES} for m, codes in hard.items()}
    observed = [m for m in MODELS if real[m]]
    h2 = {"computed": True, "cases": SUBSETS["adversarial"], "observed": bool(observed),
          "verdict": "observed" if observed else f'not observed at n = {SUBSETS["adversarial"]}',
          "observed_for": [MODELS[m] for m in observed],
          "per_model": {m: {"label": name, "real_error": real[m], "extractor_error": {}, "not_audited": {},
                            "review_found": seen[m]["codes"], "narrative_wrong": seen[m]["whole_narrative_wrong_epochs"],
                            "citation_omissions": seen[m]["citation_omissions"]} for m, name in MODELS.items()}}
    steps = []
    for anchor in h3.ANCHORS:  # one anchor after the other, as h3.py gives them
        for lower, higher in COMPARED:
            diff = means[higher]["difficulty_bearing"][anchor]["mean"] - means[lower]["difficulty_bearing"][anchor]["mean"]
            half = 0.11 + 0.05 * rng.random()
            steps.append({"name": f"{MODELS[lower]} <= {MODELS[higher]}", "anchor": anchor, "lower": lower, "higher": higher,
                          "mean": diff, "ci95": [diff - half, diff + half], "n": 54, "holds": diff >= 0})
    failing = [s["name"] for s in steps if not s["holds"]]
    beside = []
    for lower, higher in COMPARED:
        diff = min(s["mean"] for s in steps if (s["lower"], s["higher"]) == (lower, higher)) - 0.01
        beside.append({"anchor": h3.FAITHFULNESS, "lower": lower, "higher": higher, "mean": diff, "ci95": [diff - 0.12, diff + 0.12],
                       "holds": diff >= 0})
    level = {a: {"pair": "Ash minus Fir", "cross_model_saturation": a == h3.COMPLETENESS} for a in h3.ANCHORS}
    h3_block = {"computed": True, "robustness": {"labels": []}, "readings": {h3.REVIEW_SETTLED: {
        "verdict": "does not hold" if failing else "holds", "holds": not failing, "k": K, "n_cases": 54,
        "failing_steps": failing, "steps": steps, "second_look": {"label": h3.CONFIRMED},
        "beside": {"faithfulness_steps": beside, "saturation": level,
                   "reasoning_modes": {name: "a made-up setting" for name in MODELS.values()}}}}}

    amended = {}
    for m, base in passed.items():
        now = dict(base, synthetic=max(0, base["synthetic"] - rng.randint(0, 3)), edge=max(0, base["edge"] - 1))
        amended[label_of[m]] = {"model": m, "figures": {"review_settled": _figures(now)}}
    judge_means = {m: {s: {dim: {"primary": _mean(2.0 + 0.9 * skill[m] - shift, 200, 0.8)}
                           for dim, shift in ((GROUNDING, 0.05), (COVERAGE, 0.2))}
                       for s in ("all", *SUBSETS, "difficulty_bearing")} for m in MODELS}
    template = _figures({"synthetic": 21, "edge": 3, "adversarial": 1})
    sent_on = {s: {"routed_epochs": 0, "epochs": n * K, "routing_rate": 0.0} for s, n in SUBSETS.items()}
    sent_on = _spread(sent_on, lambda rows: {"routed_epochs": 0, "epochs": sum(r["epochs"] for r in rows), "routing_rate": 0.0})
    graded = sum(w["log"]["epochs"]["all"]["epochs"] - w["log"]["epochs"]["all"]["format_break_epochs"] for w in workers.values())
    accountant = {"connection": "none", "against_grader": {GROUNDING: _pair(15, 9, 14, 0.13, 0.71),
                                                           COVERAGE: _pair(15, 8, 13, -0.27, 0.58)}}
    second = {"connection": "a former colleague of the author",
              "against_grader": {GROUNDING: _pair(15, 10, 15, 0.07, 0.76), COVERAGE: _pair(15, 7, 13, -0.2, 0.55)}}
    return {
        "sample": True, "split": "eval", "rehearsal": False, "withheld": False, "withheld_reasons": [],
        "fingerprint": {"dataset_version": "0.0.0", "task_version": "0.0.0", "dataset_sha256": "0" * 64},
        "workers": workers,
        "template": {"model": "none/none", "log": {"figures": {"route_blind": template}, "citation_pass4": _cited(0.93), "epochs": sent_on},
                     "record": None},
        "h1": h1, "h2": h2, "h3": h3_block,
        "amended": {"rows": 10, "commit": "0" * 40, "manifest_sha256": "0" * 64, "workers": amended},
        "labeling": {"name": "Self-verified", "kappa": 0.91, "ci95": [0.84, 0.97], "cases": 54, "items": 200,
                     "adjudicated_cases": 12},
        "second_look": {"blinding": {"n": 40, "named_correctly": 11, "share": 0.275, "ci_lower": 0.146,
                                     "ci_upper": 0.439, "chance": 0.25, "status": "lower limit not above chance"}},
        "review_limits": {"missed_errors": {"expected": 31, "low": 9, "high": 74, "pooled": 30, "units_not_read_again": 1250},
                          "weighted_kappa": {"runs_below": 1, "runs": 4, "threshold": 0.6},
                          "text": ["A made-up sentence on missed errors.", "A made-up sentence on weighted agreement."]},
        "freezes": {"first": {"freeze_commit": "0" * 40, "manifest_sha256": "0" * 64, "archive_url": None, "archive_date": None},
                    "second": {"commit": "0" * 40, "manifest_sha256": "0" * 64, "archive_url": None, "archive_date": None}},
        "judge": {"aggregates": {
            "breaker": {"trip": False},
            "claims": {GROUNDING: {"kept": True, "reasons": []}, COVERAGE: {"kept": False, "reasons": ["below 0.60"]}},
            "means": judge_means,
            "gate": {"threshold": 0.6, "kept": [GROUNDING],
                     "excluded": [{"subdimension": COVERAGE, "reason": "below 0.60"}],
                     "complete": {"exclusion": {"gate": {"per_subdimension": {
                         GROUNDING: _icc(0.78, 0.70, 0.84), COVERAGE: _icc(0.61, 0.49, 0.71)}}}}}},
                  "looks": {"looks": [{"step": 1, "model": "made-up/grader-one", "records": 60, "verdict": {"overall": "FAIL"}},
                                      {"step": 2, "model": "made-up/grader-two", "records": 60, "verdict": {"overall": "PASS"}}],
                            "grader_step": {"model": "made-up/grader-two"}},
                  "disagreement": {"pair_rate": _rate(19, 160), "generation_rate": _rate(28, graded)},
                  "resolution": {"counts": {"grader-correct": 14, "calibrator-correct": 7, "both-wrong": 2, "grader-wrong": 3,
                                            "ambiguous-edge-case-add-to-Verified-subset": 1}, "undisposed": 4,
                                 "resolution": {"disposed": 27, "queue_items": 31, "rate": 27 / 31,
                                                "ci95": list(tr.clopper_pearson(27, 31))}},
                  "accountants": {"n": 15, "not_returned": [], "excluded": [COVERAGE], "accountants": {"A": accountant, "B": second}, "between_accountants": {
                      "A and B": {GROUNDING: _pair(15, 11, 15, 0.07, 0.8), COVERAGE: _pair(15, 9, 14, -0.07, 0.62)}}}},
        "not_available": {"route judge exploratory agreement": "the route judge has not run"},
    }


def sample_scan() -> dict[str, Any]:
    """The made-up scanner results, in the shape scripts/after_queue.py score-scanners --json writes."""
    def cell(count: int, n: int) -> dict[str, Any]:
        return {"count": count, "n": n, "ci95": list(tr.clopper_pearson(count, n)) if n else None}

    def accuracy(labeled: int, scanned: int, yes: tuple[int, int], other: tuple[int, int]) -> dict[str, Any]:
        return {"labeled": labeled, "not_scanned": labeled - scanned, "no_answer": 0, "agreement": cell(yes[0] + other[0], scanned),
                "yes_found": cell(*yes), "not_yes_kept": cell(*other)}

    def counts(yes: int, unsure: int, no_answer: int) -> dict[str, int]:
        return {"transcripts": K * sum(SUBSETS.values()), "yes": yes, "unsure": unsure, "no_answer": no_answer}
    return {"labels_sha256": "0" * 64, "first_manifest_sha256": "0" * 64, "code_commit": "0" * 40,
            "scanner_accuracy": {"eval_awareness": accuracy(20, 5, (1, 2), (3, 3)), "refusal_classifier": accuracy(20, 20, (1, 1), (18, 19)),
                                 "command_not_found": accuracy(20, 20, (0, 0), (20, 20))},
            "scanner_counts": {"eval_awareness": {PRIMARY: counts(37, 12, 3)},
                               "refusal_classifier": {m: counts(5 + 2 * i, 0, i) for i, m in enumerate(MODELS)},
                               "command_not_found": {m: counts(0, 0, 0) for m in MODELS}}}
