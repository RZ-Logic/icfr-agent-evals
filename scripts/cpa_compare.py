"""The external CPA/CA baseline beside the graders (decision D-R27). NO API key, no model call.

scripts/unseal_report.py loads this file for --cpa-dir and calls comparison_block after every
unseal check has passed; it is never run alone. It reads, per accountant X, plan-X.json and
grades-X.csv from the private folder scripts/cpa_baseline.py build wrote, and refuses unless:
  - the committed selection file is the one the plan was built from, and the page file is there
    and hashes to the plan;
  - the plan is the one the draw gives that accountant from the public seed and the worker logs
    given: the same 15 codes, each with the same case, model, epoch and output SHA-256;
  - the grades file was saved from that accountant's page (its sheet id) and grades every
    record 0 to 3 on both sub-dimensions;
  - each graded output is a unit of the sealed grading plan;
  - a statement of any connection to the author is given for each accountant.

Each accountant is reported alone beside the grader of record: mean, exact agreement, agreement
within one point, the mean difference with its paired 95% t interval and ICC(A,1) with its 95%
interval, which is left undefined when its interval is. The calibrator graded a sample, so it is compared only on the outputs it also graded.
With two accountants, one is compared with the other. An accountant whose page was built and
whose grades file is not in the folder is listed with "no grades file"; why it is missing is not
known here. A sub-dimension that the reliability gate or the circuit breaker excluded is marked
with the reasons: no claim uses it (decision D-R23). At n = 15 every figure is a reference point:
none is gated, and no threshold is set or moved. The case table does not print the evaluated
model, but the draw is public, so a reader can work out which model stands behind a case.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from icfr_agent_evals import grader_prompt as gp
from icfr_agent_evals import judge_trust as jt

N = 15
NOTE = "a reference point at n = 15, never a threshold (pre-registration section 8, decision D-R27)"
SELECTION = "docs/evidence/cpa-baseline-2026-11-21.json"
PLAN_KEYS = ("code", "slot", "sample_id", "worker_model", "epoch", "output_sha256")


class CompareError(ValueError):
    """The comparison cannot be made; the unseal step turns it into a refusal."""


def _json(path: Path, what: str) -> dict:
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise CompareError(f"the {what} cannot be read ({type(e).__name__})") from e
    if not isinstance(body, dict):
        raise CompareError(f"the {what} is not a JSON object")
    return body


def graders_in(folder: Path) -> list[str]:
    """The accountants whose grades file is in the folder, by letter."""
    found = sorted(m.group(1) for p in folder.glob("grades-*.csv") if (m := re.fullmatch(r"grades-([A-Z])\.csv", p.name)))
    if not found:
        raise CompareError("the accountant folder holds no grades file")
    return found


def not_returned(folder: Path, letters: Sequence[str]) -> list[str]:
    """The accountants with a plan and no grades file."""
    plans = {m.group(1) for p in folder.glob("plan-*.json") if (m := re.fullmatch(r"plan-([A-Z])\.json", p.name))}
    return sorted(plans - set(letters))


def stratum_of(selection: Mapping[str, Any]) -> dict[str, str]:
    return {c: kind for kind, v in selection["cases"].items() for c in (*v["selected"], *v["reserves"])}


def load_accountant(folder: Path, letter: str, selection: Mapping[str, Any], selection_sha256: str,
                    expected: Sequence[Mapping[str, Any]], ci: Any) -> dict[int, dict[str, Any]]:
    """slot -> the plan record with the accountant's grades. expected is what the draw gives
    this accountant (cpa_baseline.expected_records). ci is scripts/calibration_import.py,
    whose readers check the grades file's columns, values and sheet id."""
    who = f"accountant {letter}"
    plan = _json(folder / f"plan-{letter}.json", f"plan of {who}")
    if plan.get("grader") != letter or plan.get("selection_sha256") != selection_sha256:
        raise CompareError(f"the plan of {who} is for another grader or another selection")
    page = folder / f"grading-page-{letter}.html"
    if not page.is_file():
        raise CompareError(f"the page of {who} is not in the folder")
    if hashlib.sha256(page.read_bytes()).hexdigest() != plan.get("page_sha256"):
        raise CompareError(f"the page of {who} is not the one the plan records")
    records = plan.get("records")
    if not isinstance(records, list) or len(records) != N or not all(
            isinstance(r, dict) and all(k in r for k in PLAN_KEYS) for r in records):
        raise CompareError(f"the plan of {who} does not hold {N} whole records")
    strata = stratum_of(selection)
    drawn = [{k: r[k] for k in PLAN_KEYS} for r in expected]
    if sorted(({k: r[k] for k in PLAN_KEYS} for r in records), key=lambda r: str(r["code"])) \
            != sorted(drawn, key=lambda r: str(r["code"])):
        raise CompareError(f"the plan of {who} is not the one the draw and the worker logs give")
    path = folder / f"grades-{letter}.csv"
    try:
        same_sheet = ci.grades_sheet_id(path) == plan.get("sheet_id")
        grades = ci.load_grades(path)
    except Exception as e:  # noqa: BLE001 - the two readers raise their own refusal classes
        raise CompareError(f"the grades of {who}: {e}") from e
    if not same_sheet:
        raise CompareError(f"the grades of {who} were saved from another page")
    if set(grades) != {r["code"] for r in records}:
        raise CompareError(f"the grades of {who} do not cover exactly the {N} records")
    return {r["slot"]: {**{k: r[k] for k in PLAN_KEYS if k != "code"}, "stratum": strata[r["sample_id"]],
                        "grades": dict(grades[r["code"]]["grades"])} for r in records}


def _scores(reply: Mapping[str, Any] | None) -> dict[str, int] | None:
    return dict(reply["scores"]) if reply is not None and reply.get("status") == "parsed" else None


def pair_stats(pairs: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """First against second on one sub-dimension; difference is first minus second."""
    n = len(pairs)
    if not n:
        return {"n": 0}
    diff = jt.paired_mean_difference(pairs)
    icc = jt.icc_a1(pairs) if n >= 2 else {}
    if icc.get("ci_lower") is None or icc.get("ci_upper") is None:  # an estimate no interval supports is not printed
        icc = {"estimate": None, "ci_lower": None, "ci_upper": None}
    return {"n": n, "mean_first": sum(a for a, _ in pairs) / n, "mean_second": sum(b for _, b in pairs) / n,
            "exact": sum(a == b for a, b in pairs), "within_one": sum(abs(a - b) <= 1 for a, b in pairs),
            "difference": diff["mean"], "difference_ci95": [diff["ci_lower"], diff["ci_upper"]],
            "icc_a1": icc["estimate"], "icc_ci95": [icc["ci_lower"], icc["ci_upper"]]}


def _against(first: Mapping[int, Mapping[str, int] | None], second: Mapping[int, Mapping[str, int] | None]
             ) -> dict[str, Any]:
    slots = [s for s in sorted(first) if first[s] is not None and second.get(s) is not None]
    return {d: pair_stats([(first[s][d], second[s][d]) for s in slots]) for d in gp.DIMENSIONS}


def comparison_block(folder: Path, repo: Path, connections: Mapping[str, str], *, ci: Any,
                     committed_gap: Callable[[Path, str], str | None], units: Mapping[str, Mapping[str, Any]],
                     grader_replies: Mapping[str, Mapping[str, Any]], calibrator_replies: Mapping[str, Mapping[str, Any]],
                     expected: Callable[[str, bytes], Sequence[Mapping[str, Any]]],
                     excluded: Mapping[str, Sequence[str]] | None = None, selection_rel: str = SELECTION) -> dict[str, Any]:
    """The block the unseal step prints. expected(letter, the selection file's bytes) gives the
    records the draw and the worker logs give that accountant. excluded gives the reasons for each
    sub-dimension that no claim may use: the reliability gate, the circuit breaker or both."""
    out = {d: list((excluded or {})[d]) for d in gp.DIMENSIONS if d in (excluded or {})}
    gap = committed_gap(repo, selection_rel)
    if gap:
        raise CompareError(f"the selection file: {gap}")
    data = (repo / selection_rel).read_bytes()
    selection = _json(repo / selection_rel, "selection file")
    letters = graders_in(folder)
    blank = [x for x in letters if not str(connections.get(x) or "").strip()]
    if blank:
        raise CompareError(f"no connection statement for accountant(s) {', '.join(blank)}; give --cpa-connection, "
                           f"\"none\" included")
    extra = sorted(set(connections) - set(letters))
    if extra:
        raise CompareError(f"a connection statement for {', '.join(extra)}, who has no grades file")
    graded = {x: load_accountant(folder, x, selection, hashlib.sha256(data).hexdigest(), expected(x, data), ci)
              for x in letters}
    shown = {x: {s: {k: v for k, v in r.items() if k != "grades"} for s, r in rows.items()} for x, rows in graded.items()}
    outputs = shown[letters[0]]
    if any(rows != outputs for rows in shown.values()):
        raise CompareError("the accountants' plans do not show the same 15 outputs")
    uid_of = {(u["model"], u["sample_id"], u["epoch"]): uid for uid, u in units.items()}
    grader: dict[int, dict[str, int] | None] = {}
    calibrator: dict[int, dict[str, int] | None] = {}
    for slot, r in outputs.items():
        key = (r["worker_model"], r["sample_id"], r["epoch"])
        if key not in uid_of:
            raise CompareError(f"slot {slot}: the graded output is not a unit of the grading plan")
        grader[slot] = _scores(grader_replies.get(uid_of[key]))
        calibrator[slot] = _scores(calibrator_replies.get(uid_of[key]))
    grades = {x: {s: r["grades"] for s, r in rows.items()} for x, rows in graded.items()}
    return {
        "note": NOTE, "n": N, "selection": selection_rel, "selection_sha256": hashlib.sha256(data).hexdigest(),
        "grades_sha256": {x: hashlib.sha256((folder / f"grades-{x}.csv").read_bytes()).hexdigest() for x in letters},
        "not_returned": not_returned(folder, letters), "excluded": list(out), "excluded_reasons": out,
        "accountants": {x: {"connection": str(connections[x]).strip(), "against_grader": _against(grades[x], grader),
                            "against_calibrator": _against(grades[x], calibrator)} for x in letters},
        "between_accountants": {f"{a} and {b}": _against(grades[a], grades[b])
                                for i, a in enumerate(letters) for b in letters[i + 1:]},
        "outputs_without_a_grader_score": sum(v is None for v in grader.values()),
        "cases": [{"case": outputs[s]["sample_id"], "stratum": outputs[s]["stratum"],
                   "accountants": {x: grades[x][s] for x in letters}, "grader": grader[s]} for s in sorted(outputs)],
    }


def _n(v: float | None, digits: int = 3) -> str:
    return "undefined" if v is None else f"{v:.{digits}f}"


def _stat_text(s: Mapping[str, Any], first: str, second: str) -> str:
    if not s["n"]:
        return "no output graded by both"
    return (f"n {s['n']}; means {_n(s['mean_first'])} ({first}) and {_n(s['mean_second'])} ({second}); equal "
            f"{s['exact']}, within one point {s['within_one']}; {first} minus {second} {_n(s['difference'])} (paired 95% "
            f"t [{_n(s['difference_ci95'][0])}, {_n(s['difference_ci95'][1])}]); ICC(A,1) {_n(s['icc_a1'])} (95% "
            f"[{_n(s['icc_ci95'][0])}, {_n(s['icc_ci95'][1])}])")


def comparison_lines(block: Mapping[str, Any]) -> list[str]:
    lines = [f"== External CPA/CA baseline, {len(block['accountants'])} accountant(s): {block['note']}"]
    for x in block["not_returned"]:
        lines.append(f"  accountant {x}: a page was built; no grades file")
    for d in block["excluded"]:
        lines.append(f"  {d}: the reliability gate or the circuit breaker excluded it ({', '.join(block['excluded_reasons'][d])}), "
                     "so no claim uses it (decision D-R23)")
    for x, a in block["accountants"].items():
        lines.append(f"  accountant {x}; connection to the author: {a['connection']}")
        for d in gp.DIMENSIONS:
            lines.append(f"    {d}, against the grader: {_stat_text(a['against_grader'][d], x, 'grader')}")
            lines.append(f"    {d}, against the calibrator: {_stat_text(a['against_calibrator'][d], x, 'calibrator')}")
    for pair, stats in block["between_accountants"].items():
        a, b = pair.split(" and ")
        for d in gp.DIMENSIONS:
            lines.append(f"  accountants {pair}, {d}: {_stat_text(stats[d], a, b)}")
    if block["outputs_without_a_grader_score"]:
        lines.append(f"  outputs with no parsed grader score, left out: {block['outputs_without_a_grader_score']}")
    lines.append(f"  grades per case ({' / '.join(gp.DIMENSIONS)}):")
    for c in block["cases"]:
        cells = [f"{x} {'/'.join(str(g[d]) for d in gp.DIMENSIONS)}" for x, g in c["accountants"].items()]
        got = "none" if c["grader"] is None else "/".join(str(c["grader"][d]) for d in gp.DIMENSIONS)
        lines.append(f"    {c['case']} ({c['stratum']}): {', '.join(cells)}, grader {got}")
    return lines
