"""Report lines the registered text asks for, read by run_report.py and unseal_report.py. No model call.

This module holds the lines that no earlier script printed. Each block function returns plain
data, and each *_lines function turns that data into report text. Nothing here prints, and no
error message carries a value read from a private or sealed file.

From the logs and the frozen review record (scripts/run_report.py):
  category_block       results by adversarial category, AC-1 to AC-6 (section 8, subgroups)
  epoch_pass_rows      the share of single epochs that pass, beside content-pass^4 (section 8)
  missing_rows         refused and missing outputs, apart from other format breaks (section 8)
  parameter_warnings   dropped or unsupported parameter warnings in the run log (section 5), without
                       the message
  public_counts        counts by route key without a worker's words
  source_rows          findings by route class and by the settlement table's source column (section 8)
  error_type_changes   whole-narrative error types that changed in the second look
  review_limits        the two known limits of the review of the evaluation run (DEVIATIONS.md, 2026-12-26)
Beside the sealed grades (scripts/unseal_report.py):
  look_block           every grader's acceptance look, the failed one included (a missing one is
                       refused), and the author's intra-rater check (section 8), with the
                       grader-step cross-check (D-R23) and
                       the grader of record's agreement on altered and unaltered outputs apart
  dimension_rows       the full interval and score distributions of each judge sub-dimension (section 7)
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from icfr_agent_evals import judge_trust as jt
from icfr_agent_evals import review_schema as rs
from icfr_agent_evals import settlement
from icfr_agent_evals import trials

CATEGORIES: tuple[str, ...] = tuple(f"AC-{i}" for i in range(1, 7))
CATEGORY_CASES = 4
FIGURES: tuple[str, ...] = (trials.REVIEW_SETTLED, trials.AUDIT_ADJUSTED, trials.ROUTE_BLIND)
FIGURE_WORDS = {trials.REVIEW_SETTLED: "review-settled", trials.AUDIT_ADJUSTED: "audit-adjusted",
                trials.ROUTE_BLIND: "route-blind"}

NOT_GATED = "not confirmed by the gate"
STABILITY_NOTE = ("the gate measures the author's stability, not leniency: a reviewer who rules every route correct "
                  "both times passes (section 8)")
TEMPLATE_BLIND_NOTE = ("the template's rows were only partly blind in the review: it writes every narrative from the same "
                       "fixed sentences, so a reviewer can tell them from the four worker runs (DEVIATIONS.md, 2026-12-01)")
NO_COMPOSED_SCORE = ("no composed dimension score is computed: section 6 promises one but fixes no weights, so the two LLM "
                     "sub-dimensions are reported on their own beside the anchors (decision D-R23)")
HOURS_ESTIMATE = ("the estimate was 78 to 259 hours before the pilot (section 5) and 94 to 126 hours after it (decision "
                  "D-G, 2026-11-12)")
HOURS_LIMIT = ("clock time between the start and the end of each sitting, an upper limit on working time, so it cannot be "
               "compared with the estimate of 94 to 126 hours (DEVIATIONS.md, 2026-12-26)")
# expected adds up the four runs' own estimates; pooled, low and high use one rate for all, 6 of 220.
MISSED_ERRORS = {"expected": 47, "pooled": 45, "low": 17, "high": 97, "units_not_read_again": 1663}
WEIGHTED_KAPPA = {"runs_below": 2, "runs": 4, "threshold": 0.6}
REVIEW_LIMITS_TEXT: tuple[str, ...] = (
    "known limit of the evaluation run's review, missed errors: the second look re-read 220 of the 1,883 units first ruled "
    "correct and found 6 missed errors, all in two of the four runs; the other 1,663 were not read again. The four runs' own "
    "estimates add up to about 47 more among them; one rate for all runs, 6 of 220, gives about 45, with a wide range of "
    "about 17 to 97. The review-settled figures, frozen and amended, probably lean in the models' favour (DEVIATIONS.md, "
    "2026-12-26 and 2026-12-27)",
    "known limit of the evaluation run's review, second-look kappa: each registered kappa describes a sample that holds far "
    "more not-correct units than its run; weighted back to each run's own mix, the 95% lower limits of 2 of the 4 runs, "
    "Opus 5.5 and Sonnet 5, are below the 0.60 the gate asks of the registered kappa; the four gate results stand "
    "(DEVIATIONS.md, 2026-12-26)",
)
REVIEW_LIMITS_POINTER = ("  read with the two known limits of the review, missed errors and the weighted second-look kappa: "
                         "they are printed after the second-look line of the Run block")
AMENDMENT_LIMITS: tuple[str, ...] = (
    "only narratives in the second-look sample were re-checked, so the amended figures are not corrected evenly: "
    "narratives and findings outside it that raise the same points keep their first verdict",
    "during the second look the author put rule questions to the AI coding assistant that builds the tooling, and some "
    "amendments are on points raised there; the author states that every verdict, note and reason is the author's own",
    "the record holds no amendment for changes that leave a unit's class the same",
)
ERROR_TYPE_NOTE = ("the gate tests correct against not correct only, so it does not test the error type; the type decides "
                   "which anchor a wrong narrative sets to 0, and H1 and H3 read those anchors")
SOURCES: tuple[str, ...] = tuple(settlement.SOURCES)


class LineError(Exception):
    """A line cannot be given; the caller refuses the report."""


def review_limits() -> dict[str, Any]:
    """The two known limits of the evaluation run's review, as fixed numbers and sentences."""
    return {"missed_errors": dict(MISSED_ERRORS), "weighted_kappa": dict(WEIGHTED_KAPPA), "text": list(REVIEW_LIMITS_TEXT)}


# --- Adversarial categories -------------------------------------------------------------------------

def category_of(sample: Any) -> str | None:
    meta = getattr(sample, "metadata", None) or {}
    truth = meta.get("truth") if isinstance(meta, Mapping) else None
    value = truth.get("category") if isinstance(truth, Mapping) else None
    return str(value) if value in CATEGORIES else None


def categories(samples: Iterable[Any]) -> dict[str, str]:
    found = {str(s.id): category_of(s) for s in samples}
    return {sid: c for sid, c in found.items() if c is not None}


def category_gap(adversarial: Iterable[Any]) -> str | None:
    """Why the adversarial samples of a log do not hold the registered taxonomy, else None: each
    case has one of the six categories, the same on every try, and each category has four cases
    (section 4)."""
    seen: dict[str, set[str | None]] = {}
    for s in adversarial:
        seen.setdefault(str(s.id), set()).add(category_of(s))
    odd = sorted(sid for sid, found in seen.items() if len(found) != 1 or None in found)
    if odd:
        return (f"{len(odd)} adversarial case(s) do not hold one category, AC-1 to AC-6, the same on every try (first: "
                f"{', '.join(odd[:3])})")
    counts = Counter(c for found in seen.values() for c in found)
    if any(counts[c] != CATEGORY_CASES for c in CATEGORIES):
        return (f"each adversarial category holds {CATEGORY_CASES} cases (pre-registration section 4); this log holds "
                + ", ".join(f"{c} {counts[c]}" for c in CATEGORIES))
    return None


def _only(report: trials.TrialReport, ids: set[str]) -> trials.TrialReport:
    return trials.TrialReport(kind=report.kind, k=report.k,
                              samples={sid: r for sid, r in report.samples.items() if sid in ids})


def category_block(reports: Mapping[str, trials.TrialReport], category: Mapping[str, str]) -> dict[str, Any]:
    """Per category of one run: the cases, the cases that pass all four epochs under each figure
    (and under the rule before D-R9), citation-pass^4, and the epochs that carry each code-caught
    code, with those the code audit removed. reports holds the three figures of the run."""
    out: dict[str, Any] = {}
    for name in CATEGORIES:
        ids = {sid for sid, c in category.items() if c == name}
        if not ids:
            continue
        subs = {kind: _only(reports[kind], ids) for kind in FIGURES}
        if any(set(s.samples) != ids for s in subs.values()):
            raise LineError(f"the three figures do not hold the same {name} cases")
        settled, audit = subs[trials.REVIEW_SETTLED], subs[trials.AUDIT_ADJUSTED]
        out[name] = {
            "n": len(ids),
            "passed": {kind: s.passed for kind, s in subs.items()},
            "before_d_r9": {kind: trials.before_d_r9_figures({kind: s})[kind]["passed"] for kind, s in subs.items()},
            "citation_passed": trials.citation_omission_figures(subs[trials.ROUTE_BLIND], None)["passed"],
            "codes": dict(sorted(Counter(c for e in settled.epochs for c in e.failure_modes).items())),
            "codes_removed_by_audit": dict(sorted(Counter(c for e in audit.epochs for c in e.removed_codes).items())),
            "narratives_ruled_wrong": sum(e.narrative_wrong for e in settled.epochs),
        }
    return out


def _counts(d: Mapping[str, int]) -> str:
    return ", ".join(f"{k} {n}" for k, n in d.items()) or "none"


def category_lines(block: Mapping[str, Any]) -> list[str]:
    if not block:
        return ["  by adversarial category: this run holds no adversarial case"]
    lines = [f"  by adversarial category (an existence proof at n = {CATEGORY_CASES} per category, never a rate; cases that "
             f"pass all four epochs):"]
    for name, r in block.items():
        passed = ", ".join(f"{FIGURE_WORDS[k]} {r['passed'][k]}" for k in FIGURES)
        old = ", ".join(f"{FIGURE_WORDS[k]} {r['before_d_r9'][k]}" for k in FIGURES)
        odd = "" if r["n"] == CATEGORY_CASES else f" (not the {CATEGORY_CASES} registered)"
        lines.append(f"    {name}, {r['n']} case(s){odd}: {passed}; citation-pass^4 {r['citation_passed']}; under the rule "
                     f"before D-R9, {NOT_GATED}, {old}; epochs by code-caught code {_counts(r['codes'])}, of them removed "
                     f"by the code audit {_counts(r['codes_removed_by_audit'])}; whole narratives ruled wrong "
                     f"{r['narratives_ruled_wrong']} epoch(s)")
    return lines


# --- Single epochs --------------------------------------------------------------------------------------

def epoch_pass_rows(subs: Mapping[str, trials.TrialReport]) -> dict[str, dict[str, Any]]:
    """Per subset: the single epochs that pass under a figure. The registered phrase
    "content-pass^4 beside per-epoch means" also fits the anchor means, which are printed too."""
    out = {}
    for subset, report in subs.items():
        epochs = list(report.epochs)
        passed = sum(e.success for e in epochs)
        out[subset] = {"passed": passed, "epochs": len(epochs), "rate": passed / len(epochs) if epochs else None}
    return out


def epoch_pass_text(row: Mapping[str, Any]) -> str:
    rate = "none" if row["rate"] is None else f"{row['rate']:.3f}"
    return f"single epochs that pass {row['passed']}/{row['epochs']} ({rate})"


# --- Refused and missing outputs --------------------------------------------------------------------------

MISSING_KINDS: tuple[str, ...] = ("refused", "errored", "empty", "other")


def output_kind(sample: Any, format_break: bool, refused: bool, text: str) -> str | None:
    """Why one epoch is a format break, first match: a recorded refusal, a sample error, an empty
    output, any other output that does not parse. None on an epoch that is not a format break."""
    if not format_break:
        return None
    if refused:
        return "refused"
    if getattr(sample, "error", None) is not None:
        return "errored"
    return "other" if text.strip() else "empty"


def missing_rows(samples: Iterable[Any], *, format_break_of: Callable[[Any], bool], refused_of: Callable[[Any], bool],
                 text_of: Callable[[Any], str], subsets_for: Callable[[Any], Sequence[str]],
                 order: Sequence[str]) -> dict[str, dict[str, int]]:
    """Per subset: the format breaks split by output_kind, and the refused or empty outputs that
    are not scored as a format break. The registered rule scores each as one, so that last count
    is 0 unless a reply carries a refusal signal and still parses."""
    out: dict[str, Counter] = {}
    for s in samples:
        broken, refused, text = format_break_of(s), refused_of(s), text_of(s)
        kind = output_kind(s, broken, refused, text)
        for subset in subsets_for(s):
            row = out.setdefault(subset, Counter())
            row["format_breaks"] += broken
            if kind is not None:
                row[kind] += 1
            elif refused or not text.strip():
                row["not_scored_as_format_break"] += 1
    keys = ("format_breaks", *MISSING_KINDS, "not_scored_as_format_break")
    return {s: {k: int(out[s][k]) for k in keys} for s in order if s in out}


def missing_lines(rows: Mapping[str, Mapping[str, int]], name_of: Callable[[str], str]) -> list[str]:
    lines = ["  refused and missing outputs (a format break is a failed trial and is never dropped; the split names the first "
             "cause that applies, in the order refused, sample error, empty, other):"]
    for subset, r in rows.items():
        lines.append(f"    {name_of(subset)}: format breaks {r['format_breaks']}, of them refused {r['refused']}, ended in a "
                     f"sample error {r['errored']}, empty {r['empty']}, other output that does not parse {r['other']}; "
                     f"refused or empty but not scored as a format break {r['not_scored_as_format_break']}")
        if r["not_scored_as_format_break"]:
            lines.append(f"      {r['not_scored_as_format_break']} output(s) carry a refusal signal or no text and are not "
                         "scored as a format break: they count in every figure as they were scored; "
                         "scripts/disclosure_counts.py gives the figures both ways")
    return lines


# --- Parameter warnings --------------------------------------------------------------------------------------

_PARAMETER = re.compile(r"\b(param(eter)?s?|temperature|top_p|top_k|seed|penalty|logit_bias|stop_seqs|num_choices|"
                        r"reasoning|thinking|effort|max_tokens|cache)\b", re.IGNORECASE)
_DROPPED = re.compile(r"\b(unsupported|not support(ed)?|does not support|do not support|ignor(ed|ing)|dropp(ed|ing)|"
                      r"not compatible|incompatible|disabled|removed)\b", re.IGNORECASE)
_WARNING_LEVELS = ("warning", "error", "critical")


def parameter_warnings(log: Any) -> dict[str, Any]:
    """The warnings the run log holds, as logger events: those that name a parameter and say it was
    dropped or not supported, by the parameter words found and the module that wrote them, and a
    count of the others by module. The message itself is left out: it can hold a local path."""
    named: Counter = Counter()
    others: Counter = Counter()
    for s in getattr(log, "samples", None) or ():
        for e in getattr(s, "events", None) or ():
            if getattr(e, "event", None) != "logger":
                continue
            m = e.message
            if str(m.level).lower() not in _WARNING_LEVELS:
                continue
            text, module = " ".join(str(m.message).split()), str(m.name or "unnamed")
            words = sorted({found.group(0).lower() for found in _PARAMETER.finditer(text)})
            if words and _DROPPED.search(text):
                named[f"{', '.join(words)} (module {module})"] += 1
            else:
                others[module] += 1
    return {"parameter": dict(sorted(named.items())), "other": dict(sorted(others.items()))}


def parameter_warning_lines(block: Mapping[str, Any]) -> list[str]:
    head = "  dropped or unsupported parameter warnings in the run log (a reproducibility exception, section 5): "
    tail = (f"; other warnings in the log, by module: {_counts(block['other'])}. A warning shown only on the console is not "
            "in the log")
    if not block["parameter"]:
        return [head + "none found" + tail]
    return [head + f"{sum(block['parameter'].values())}, by the parameter words in the message" + tail] + [
        f"    {n} x {words}" for words, n in block["parameter"].items()]


# --- Route keys without a worker's words -------------------------------------------------------------------------

PUBLIC_KEY_NOTE = ("a route key can end in words of a worker's answer, which stay private, so the counts by route key join the "
                   "keys that take the same row of the settlement table (icfr_agent_evals/settlement.py)")


def public_key(route_key: str) -> str:
    """The part of a route key that the settlement table fixes; for a row that is a pattern, the row id."""
    if route_key == settlement.OFF_CONTRACT_ROUTE_KEY:
        return route_key
    row = settlement.rows_for(route_key)[0]
    if row.match in ("exact", "prefix"):
        return row.key.rstrip()
    return f"{row.route_class}: settlement row {row.row_id}"


def public_counts(by_key: Mapping[str, int]) -> dict[str, int]:
    """Counts by route key, added up by public_key."""
    out: Counter = Counter()
    for key, n in by_key.items():
        out[public_key(key)] += n
    return dict(sorted(out.items()))


# --- Findings by source ----------------------------------------------------------------------------------------

def _reasons(member: Mapping[str, Any]) -> list[str]:
    try:
        value = json.loads(member.get("reasons") or "[]")
    except (TypeError, ValueError):
        return []
    return [str(v) for v in value] if isinstance(value, list) else []


def source_of(route_key: str, reasons: Sequence[str]) -> str:
    """The settlement table's source for one finding; several, joined, when its rows differ."""
    found = {r.source for r in settlement.rows_for(route_key, reasons)}
    return " and ".join(s for s in SOURCES if s in found) or "none"


def source_rows(members: Iterable[Mapping[str, Any]], run_id: str, subsets_for: Callable[[str], Sequence[str]],
                order: Sequence[str]) -> dict[str, dict[str, dict[str, int]]]:
    """Per subset, route class and source: the findings of one run in the frozen record."""
    out: dict[str, dict[str, Counter]] = {}
    for m in members:
        if m.get("run_id") != run_id or m.get("member_kind") != "finding":
            continue
        source = source_of(str(m.get("route_key", "")), _reasons(m))
        for subset in subsets_for(str(m.get("sample_id"))):
            out.setdefault(subset, {}).setdefault(str(m.get("route_class", "")), Counter())[source] += 1
    return {s: {c: dict(sorted(n.items())) for c, n in sorted(out[s].items())} for s in order if s in out}


def source_line(rows: Mapping[str, Mapping[str, int]] | None) -> str:
    text = "; ".join(f"{cls}: {_counts(n)}" for cls, n in (rows or {}).items()) or "no finding"
    return f"    findings by route class and source (the settlement table's source column): {text}"


# --- Error types in the second look ------------------------------------------------------------------------------

def _types(row: Mapping[str, Any]) -> frozenset[str]:
    return frozenset(t.strip() for t in str(row.get("reason") or "").split(rs.RECORD_LIST_SEP) if t.strip())


def _sentences(row: Mapping[str, Any]) -> frozenset[str]:
    return frozenset(t.strip() for t in str(row.get("sentence") or "").split(rs.RECORD_LIST_SEP) if t.strip())


def _anchors(types: Iterable[str]) -> frozenset[str]:
    return frozenset(a for a in (trials.ERROR_TYPE_ANCHOR.get(t) for t in types) if a)


def error_type_changes(first_rows: Iterable[Mapping[str, Any]], second_rows: Iterable[Mapping[str, Any]],
                       second_map: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """Per worker run id: the drawn narratives ruled whole-narrative wrong both times, and of them
    those whose error types changed, whose zeroed anchors changed with them, and whose sentence
    alone changed. Counts only. The first verdict stays of record whatever these say."""
    first = {r["unit_id"]: r for r in first_rows if r.get("row_kind") == "narrative"}
    second = {r["unit_id"]: r for r in second_rows if r.get("row_kind") == "narrative"}
    out: dict[str, Counter] = {}
    for m in second_map:
        if m.get("row_kind") != "narrative":
            continue
        a, b = first.get(m["first_unit_id"]), second.get(m["sl_unit_id"])
        if a is None or b is None:
            raise LineError("a drawn narrative of the second look has no row in the first or the second record")
        row = out.setdefault(str(m["run_id"]), Counter())
        if a["verdict"] != trials.WRONG or b["verdict"] != trials.WRONG:
            continue
        row["wrong_both_times"] += 1
        types = _types(a) != _types(b)
        row["types_changed"] += types
        row["anchors_changed"] += _anchors(_types(a)) != _anchors(_types(b))
        row["sentence_only_changed"] += not types and _sentences(a) != _sentences(b)
    keys = ("wrong_both_times", "types_changed", "anchors_changed", "sentence_only_changed")
    return {rid: {k: int(c[k]) for k in keys} for rid, c in sorted(out.items())}


def error_type_line(row: Mapping[str, int] | None) -> str:
    if row is None:
        return "  second look, error types: no narrative of this run was drawn"
    return (f"  second look, error types: of {row['wrong_both_times']} drawn narrative(s) ruled whole-narrative wrong both "
            f"times, the set of error types changed on {row['types_changed']} (on {row['anchors_changed']} a different anchor would "
            f"go to 0) and only the sentence number on {row['sentence_only_changed']}; {ERROR_TYPE_NOTE}")


# --- Acceptance looks and the grader step ----------------------------------------------------------------------------

CALIBRATION_DIR = "docs/evidence/calibration"
_LOOK_NAME = re.compile(r"acceptance-look-step-(\d+)\.json")
_INTRA_NAME = re.compile(r"intra-rater-step-(\d+)\.json")
UNALTERED_SOURCE = "natural"
SOURCE_GROUPS = {"unaltered": f"unaltered outputs (source {UNALTERED_SOURCE})", "altered": "altered outputs (every other source)"}


def _head_names(repo: Path) -> list[str]:
    got = subprocess.run(["git", "-C", str(repo), "ls-tree", "--name-only", "HEAD", f"{CALIBRATION_DIR}/"],
                         capture_output=True)
    return [Path(line).name for line in got.stdout.decode("utf-8", "replace").splitlines()] if got.returncode == 0 else []


def _estimate(stat: Mapping[str, Any]) -> dict[str, Any]:
    return {k: stat.get(k) for k in ("estimate", "ci_lower", "ci_upper")}


def _difference(stat: Mapping[str, Any]) -> dict[str, Any]:
    return {k: stat.get(k) for k in ("mean", "ci_lower", "ci_upper")}


def _look(body: Mapping[str, Any]) -> dict[str, Any]:
    gates = body["gates"]
    valid, bias = gates["validity"], gates["bias_audit"]
    alpha = gates["test_retest"]["alpha"]
    dims = {}
    for d in valid["subdimensions"]:
        v, a, b = valid["per_subdimension"][d], alpha["per_subdimension"][d], bias["per_subdimension"][d]
        boot = a.get("bootstrap") or {}
        dims[d] = {"icc_a1": _estimate(v["icc_a1"]), "grader_minus_author": _difference(v["mean_difference"]),
                   "distribution": {k: dict(n) for k, n in v["distribution"].items()},
                   "alpha": {"estimate": a["alpha"], "ci_lower": boot.get("ci_lower"), "ci_upper": boot.get("ci_upper")},
                   "bias_audit_failed": bool(b["failed"])}
    return {"step": body["grader_step"], "model": body["grader_model"], "records": body["records"],
            "verdict": {k: body["verdict"][k] for k in ("validity", "test_retest", "bias_audit", "overall")},
            "threshold": {"icc_a1_lower_limit": valid["threshold"], "alpha": alpha["threshold"]}, "dimensions": dims}


def _intra(body: Mapping[str, Any]) -> dict[str, Any]:
    return {"label": body["agreement"], "threshold": body["threshold"], "records": body["records"],
            "dimensions": {d: {"icc_a1": _estimate(r["icc_a1"]),
                               "second_minus_first": _difference(r["mean_difference_regrade_minus_first"]),
                               "exact_agreement": r["exact_agreement"], "n": r["n"]}
                           for d, r in body["per_subdimension"].items()}}


def agreement_by_source(body: Mapping[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    """Per group of SOURCE_GROUPS and sub-dimension: the grader's acceptance scores (pass 1) against
    the author's, from the look's own rows: n, exact matches and ICC(A,1) with its 95% interval."""
    groups = {"unaltered": [r for r in body["rows"] if r["source"] == UNALTERED_SOURCE],
              "altered": [r for r in body["rows"] if r["source"] != UNALTERED_SOURCE]}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for name, rows in groups.items():
        out[name] = {}
        for d in body["gates"]["validity"]["subdimensions"]:
            pairs = [(r["grader"]["pass_1"][d], r["author"][d]) for r in rows]
            out[name][d] = {"n": len(pairs), "exact": sum(a == b for a, b in pairs),
                            "icc_a1": _estimate(jt.icc_a1(pairs) if len(pairs) >= 2 else {})}
    return out


def look_block(repo: Path, evidence: Mapping[str, Any], committed_gap: Callable[[Path, str], str | None]) -> dict[str, Any]:
    """Every acceptance look and intra-rater check HEAD holds, and the cross-check of the grader of
    record: the grading evidence must name a committed look by SHA-256 whose step, model, prompt and
    anchors are its own and which passed. Every earlier grader step must have its look at HEAD too,
    because look_lines says that the failed look is included. Raises LineError otherwise."""
    looks, intra, sha = [], [], {}
    for name in sorted(_head_names(repo)):
        look, check = _LOOK_NAME.fullmatch(name), _INTRA_NAME.fullmatch(name)
        if not look and not check:
            continue
        rel = f"{CALIBRATION_DIR}/{name}"
        gap = committed_gap(repo, rel)
        if gap:
            raise LineError(gap)
        data = (repo / rel).read_bytes()
        try:
            body = json.loads(data.decode("utf-8"))
            (looks if look else intra).append({"file": rel, **(_look(body) if look else _intra(body))})
        except (ValueError, KeyError, TypeError) as e:
            raise LineError(f"{rel} cannot be read ({type(e).__name__})") from None
        sha[rel] = (hashlib.sha256(data).hexdigest(), body)
    grader = evidence.get("grader")
    grader = grader if isinstance(grader, Mapping) else {}
    named = grader.get("look") if isinstance(grader.get("look"), Mapping) else {}
    digest, body = sha.get(str(named.get("file")), (None, {}))
    if digest is None or digest != named.get("sha256"):
        raise LineError("the grading evidence does not name a committed acceptance look by its SHA-256")
    pairs = {"step": ("step", "grader_step"), "model": ("model", "grader_model"),
             "prompt": ("prompt_sha256", "grader_prompt_sha256"), "anchors": ("anchors_sha256", "anchors_sha256")}
    odd = [what for what, (ours, theirs) in pairs.items() if grader.get(ours) is None or grader[ours] != body.get(theirs)]
    if odd:
        raise LineError(f"the grader of record and its acceptance look differ in: {', '.join(odd)}")
    if body["verdict"]["overall"] != "PASS" or named.get("verdict") != "PASS":
        raise LineError("the acceptance look of the grader of record did not pass")
    gone = sorted(set(range(1, int(grader["step"]))) - {look["step"] for look in looks})
    if gone:
        raise LineError(f"no acceptance look of grader step(s) {', '.join(map(str, gone))} is committed under "
                        f"{CALIBRATION_DIR}; the report shows every look, the failed one included")
    try:
        next(x for x in looks if x["file"] == named["file"])["by_source"] = agreement_by_source(body)
    except (ValueError, KeyError, TypeError) as e:
        raise LineError(f"the rows of {named['file']} cannot be read ({type(e).__name__})") from None
    return {"looks": looks, "intra_rater": intra,
            "grader_step": {"step": grader["step"], "model": grader["model"], "look": named["file"], "look_sha256": digest,
                            "worker_header_step": evidence.get("worker_header_grader_step")}}


def _num(x: Any) -> str:
    return "undefined" if x is None else f"{x:.4f}"


def _ci(stat: Mapping[str, Any], key: str = "estimate") -> str:
    return f"{_num(stat[key])} [{_num(stat['ci_lower'])}, {_num(stat['ci_upper'])}]"


def distribution_text(distribution: Mapping[str, Mapping[str, int]]) -> str:
    return "; ".join(f"{who} " + ", ".join(f"{score}: {n}" for score, n in sorted(counts.items()))
                     for who, counts in distribution.items())


def look_lines(block: Mapping[str, Any]) -> list[str]:
    g = block["grader_step"]
    lines = [f"  grader step: the worker log headers record grader step {g['worker_header_step']}, set when the workers ran; "
             f"the grader of record is step {g['step']}, {g['model']}. The grading evidence agrees with that step's acceptance "
             f"look on step, model, prompt and anchors ({g['look']} sha256 {g['look_sha256']})",
             "  acceptance looks on the calibration subset, every grader that had one, the failed look included (stratified "
             "sample; 95% intervals):"]
    for look in block["looks"]:
        v = look["verdict"]
        lines.append(f"    step {look['step']}, {look['model']}, {look['records']} records: {v['overall']} (validity "
                     f"{v['validity']}, test-retest {v['test_retest']}, bias audit {v['bias_audit']})")
        for d, r in look["dimensions"].items():
            lines.append(f"      {d}: ICC(A,1) with the author {_ci(r['icc_a1'])}, lower limit needed "
                         f"{look['threshold']['icc_a1_lower_limit']}; test-retest alpha {_ci(r['alpha'])}, needed "
                         f"{look['threshold']['alpha']}; grader minus author {_ci(r['grader_minus_author'], 'mean')}; bias audit "
                         f"{'failed' if r['bias_audit_failed'] else 'passed'}; scores {distribution_text(r['distribution'])}")
        for group, per_dim in (look.get("by_source") or {}).items():
            lines.append(f"      {SOURCE_GROUPS[group]}, ICC(A,1) with the author: " + "; ".join(
                f"{d} {_ci(r['icc_a1'])}, same score on {r['exact']} of {r['n']}" for d, r in per_dim.items()))
    lines.append(f"    found only in {' and '.join(look['file'] for look in block['looks'])}: ICC(C,1) with its interval, the q of "
                 "alpha, the raw agreement of the passes and the figures per seed type")
    for check in block["intra_rater"]:
        lines.append(f"    the author's {check['label']}, {check['records']} records (never inter-rater):")
        for d, r in check["dimensions"].items():
            lines.append(f"      {d}: ICC(A,1) {_ci(r['icc_a1'])}, lower limit needed {check['threshold']}; same score on "
                         f"{r['exact_agreement']} of {r['n']}; second minus first {_ci(r['second_minus_first'], 'mean')}")
    return lines


# --- Judge sub-dimensions ----------------------------------------------------------------------------------------------

def dimension_rows(figure: Mapping[str, Any], dims: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Per sub-dimension of the reliability gate on complete pairs: ICC(A,1) with both limits of
    its 95% interval, and the scores each judge gave."""
    per = (((figure.get("exclusion") or {}).get("gate") or {}).get("per_subdimension") or {}) if figure.get("computed") else {}
    out = {}
    for d in dims:
        row = per.get(d) or {}
        out[d] = {"icc_a1": _estimate(row.get("icc_a1") or {}),
                  "distribution": {k: dict(n) for k, n in (row.get("distribution") or {}).items()}}
    return out


def claim_mark(claims: Mapping[str, Any], dim: str) -> str:
    """The words that go beside every figure of a sub-dimension the gate or the breaker excluded."""
    if claims[dim]["kept"]:
        return ""
    return f" EXCLUDED FROM EVERY CLAIM ({', '.join(claims[dim]['reasons'])})"
