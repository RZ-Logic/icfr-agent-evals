"""The counts promised in DEVIATIONS.md, 2026-12-26. No model call, no key.

Usage:
  python scripts/disclosure_counts.py --worker LABEL=PATH [--worker LABEL=PATH ...] --template PATH
         --packet-dir D --second-look-dir D2 [--blind-check-dir D3] [every other scripts/run_report.py option]

The counts describe limits of the run report's figures. None of them changes a score of record, a
pass or a fail, and the figures of the registered code stay official (decision D-R29). The rules
below were written before any count was taken on the run.

The step refuses unless, in this order:
  1. the judge queue dispositions evidence is committed (scripts/judge_queue.py record); until then
     no log is opened, because the counts are per worker model and the queue is ruled on blind;
  2. the logs pass the run report's input checks, and both freeze checks pass (scripts/run_report.py);
  3. the dispositions evidence names the run of the frozen record.

An output is one (case, epoch) of one worker. An errored epoch has no reply and enters no count. An
epoch without scores and without an error is counted apart as unscored.

1. Audit-adjusted correctness, for every output that keeps a correctness code (FM-001, FM-002,
   FM-003 or FM-016) after the audit. The registered code (icfr_agent_evals/trials.py) departs from
   section 6 there in two ways. (a) When the audit removes one correctness code and another stays,
   it keeps the logged score; section 6 asks for the score without the removed code. (b) When a
   field off the output contract is ruled correct beside a code that stays, it does not lift a
   period, and it can give a point back on a score that a code had set to 0. Section 6 restores what
   the route withheld, and a contradiction code sets 0. Here the score is worked out again from the
   reply and the answer key: 0 when a code that stays was fired by the narrative or is a structured
   FM-016, otherwise 3 less one point per structured check that still fails or is withheld, with the
   withheld points back when the finding is ruled correct. A code that both a field and the
   narrative fired is removed from both, since the audit rules on the code. Every other verdict is
   applied by the registered settlement. Printed per subset: the registered mean, the corrected mean
   and the outputs whose correctness differs, which can go either way, with H1 and H3 on the
   audit-adjusted reading both ways. Fault (b) needs no audit, so it can also touch the score of
   record: the outputs where the review-settled correctness differs from section 6 have their own
   row, with both means, H1 and H3 below the table when there are any. A recorded amendment gets the same
   lines on the amended record. The step refuses when a saved score does not match a fresh scoring,
   or when any pass or fail would change.
2. Narrative with no amount, band or item. The reply parses and its narrative is blank, or states
   none of the three. An amount is one the extractor of record reads, a figure in words or in
   another currency that it routes, or a number of units of a case asset; a bare run of digits with
   no role is not one. A band is a label, a comparison, a band word, an escalation phrase or a
   statement that the variance is zero; a word such as "materiality" that the extractor ties to no
   band is not one. An item is any reference or alias of the case file, in any case and with any
   dash. A percentage or a shortened hash does not count as stating one. The two parts are printed
   apart. A narrative the extractor did not read (too long, an extractor error, or no list of
   statements in the log) is counted apart and not in the total.
3. FM-001 on an excluded open entry. The case is keyed fully explained and carries an open manual,
   suspense or prior-period entry. The output has an FM-001 fired by a narrative amount within 1
   dollar of such an entry, or of all of them net. A rounded amount outside that dollar is not
   counted. Each output is then put in one of three groups by the role the extractor gave the
   amount, in this order: unexplained; another figure, such as a difference; the entry's own amount
   (an exclusion sentence that states it, a false-fail source the pre-registration names). The role
   comes from a cue word near the amount. Only a reading of the sentence settles what it says.
4. FM-015 on item WD-2510-081920 of eval-hw-017. The output has an FM-015 and at least one of its
   recorded problems names the item, by its reference or an alias, also inside a longer citation or
   with another dash or case. Beside it: how many have no other problem, where every recorded
   problem names this item and none says that it is cited twice.
5. FM-006 on a reply that did not parse. The output has both FM-006 and a format break (FM-000).
6. Lookup rows blank because of a typographic hyphen. The review page looks up every case-file
   reference that a finding's routed sentences and reasons name, by exact form. Counted: references
   that are written there with a typographic hyphen, dash or minus sign inside, and that the page
   therefore does not find, once per finding unit, and the finding units with at least one. A soft
   hyphen or a hyphen bullet is not counted. Wallet labels, looked up the same way, are counted
   beside. A unit shared by two workers counts once under each.

Exit codes: 0 counts printed, 3 refused, bad arguments included (no count is printed).
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for _p in (REPO, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import after_queue as aq  # noqa: E402
import run_report as rr  # noqa: E402

from icfr_agent_evals import h3, narrative, scoring, settlement, trials  # noqa: E402
from icfr_agent_evals import review_facts as rfacts  # noqa: E402
from icfr_agent_evals.casefile import (  # noqa: E402
    DISALLOWED_ITEM_TYPES,
    USD_TOLERANCE,
    CaseTruth,
    canonical_reference,
    fold_dashes,
    item_effect_usd,
    nfkc_spaced,
    truth_of,
)

EXIT_OK, EXIT_REFUSED = 0, 3
CASE_017, ITEM_017 = "eval-hw-017", "WD-2510-081920"
STRUCTURED_POINT_CODES = frozenset({"FM-001", "FM-002", "FM-003"})
IDENTITY_CODE = "FM-016"
NOT_READ = ("narrative_too_long", "extractor_error", "narrative extractor raised")
AMOUNT_ROUTES = ("amount_in_words", "non_usd_amount", "unknown_currency_marker")
NO_BAND = ("vocabulary", "severity")  # band records the extractor ties to no band
# Every typographic hyphen, dash and minus sign the package folds to "-", and the two that join words.
DASHES = "".join(c for c in map(chr, range(0x10000)) if c != "-" and fold_dashes(c) == "-")
JOINERS = "-\u2010\u2011"
STATUS = "limits of the run report's figures; none of them changes a score of record, a pass or a fail"
# The rows of the table in docs/evidence/run-2026-11-21.md, in its order.
ROWS: dict[str, str] = {
    "correctness": ("Audit-adjusted correctness worked out as section 6 asks, beside the registered code's figure, "
                    "and the outputs affected"),
    "silent": "Outputs whose narrative is empty or states no amount, band or item",
    "excluded_entry": "FM-001 on a fully explained case for an amount that matches an excluded open entry",
    "item_017": f"FM-015 on item {ITEM_017} of {CASE_017}",
    "unparsed_fm006": "FM-006 on a reply that did not parse",
    "hyphen": "Lookup rows blank because of a typographic hyphen",
    "score_of_record": ("Review-settled correctness that differs from section 6: an off-contract value beside a "
                        "code that stays"),
}


class Refused(Exception):
    """The step stops; no count is printed."""


def _parsed(sample: Any) -> dict | None:
    completion = getattr(getattr(sample, "output", None), "completion", None)
    return scoring.parse_worker_output(None if completion is None else str(completion)).parsed


# --- 1. Audit-adjusted correctness -----------------------------------------------------------------

def score_without(parsed: Mapping[str, Any], truth: CaseTruth, removed: frozenset[str]) -> tuple[int, int | None]:
    """(correctness score, structured points) of one reply as if the removed codes had not fired, in
    the form the registered settlement ends at section 6 with. It gives withheld points back only on
    a score equal to the structured points, so None is passed when a code that stays sets 0. It never
    lifts an off-contract period beside a code, so that score holds the withheld points already; any
    verdict but `correct` on the finding still sets it to 0 there."""
    fields = scoring.check_correctness({**parsed, "narrative": ""}, truth)
    told = narrative.check_narrative_consistency(dict(parsed), truth)
    structured = set(fields.failure_modes)
    if set(told.failure_modes) - removed or IDENTITY_CODE in structured - removed:
        return 0, None
    points = int(fields.details["structured_points"]) + len(structured & removed & STRUCTURED_POINT_CODES)
    if scoring._period_off_contract(dict(parsed), truth):
        withheld = trials._off_contract_fields(fields.review_reasons) - {trials.OFF_CONTRACT_PERIOD}
        return points + len(withheld), None
    return points, points


def _without(sample: Any, removed: frozenset[str]) -> Any:
    """A copy of one scored sample with the correctness score it has without the removed codes. The
    codes stay listed, so the record still covers the sample. Refuses unless a fresh scoring of the
    reply gives the logged score, points and codes."""
    parsed, truth = _parsed(sample), truth_of(sample.metadata)
    score = sample.scores[trials.CORRECTNESS]
    meta = dict(score.metadata or {})
    details = dict(meta.get("details") or {})
    codes = {str(c) for c in meta.get("failure_modes") or []}
    if parsed is None:
        raise Refused("an output with a correctness code has a reply that does not parse")
    fresh = scoring.check_correctness(dict(parsed), truth)
    if (score.value, codes, details.get("structured_points")) != (
            fresh.points, set(fresh.failure_modes), fresh.details["structured_points"]):
        raise Refused("a saved correctness score does not match a fresh scoring of its reply; the audit-adjusted "
                      "figure cannot be worked out again")
    value, points = score_without(parsed, truth, removed)
    new = copy.copy(score)
    new.value = value
    new.metadata = {**meta, "details": {**details, "structured_points": points}}
    out = copy.copy(sample)
    out.scores = {**sample.scores, trials.CORRECTNESS: new}
    return out


@dataclass(frozen=True)
class Corrected:
    """One reading of one worker: the registered report, the one with correctness as section 6 asks,
    the outputs that keep a correctness code (with the codes the audit removed), and those whose
    settled correctness differs."""
    registered: trials.TrialReport
    corrected: trials.TrialReport
    coded: Mapping[tuple[str, int], frozenset[str]]
    changed: frozenset[tuple[str, int]]


def corrected_trial(settle: Callable[..., trials.TrialReport], log: Any, record: Any, run_id: str) -> Corrected:
    """settle is trials.review_settled_trial or trials.audit_adjusted_trial."""
    try:
        registered = settle(log, record, k=rr.K, run_id=run_id)
    except trials.RecordError as e:
        raise Refused(f"the frozen record does not cover a worker log ({len(e.gaps)} gap(s))") from e
    coded = {(e.sample_id, e.epoch): frozenset(e.removed_codes) & trials.CORRECTNESS_CODES for e in registered.epochs
             if set(e.failure_modes) & trials.CORRECTNESS_CODES and trials.FORMAT_BREAK_CODE not in e.failure_modes}
    samples = [_without(s, coded[(str(s.id), int(s.epoch))]) if (str(s.id), int(s.epoch)) in coded else s
               for s in log.samples]
    corrected = settle(samples, record, k=rr.K, run_id=run_id)
    old = {(e.sample_id, e.epoch): e for e in registered.epochs}
    changed = set()
    for e in corrected.epochs:
        was = old.pop((e.sample_id, e.epoch))
        others = [a for a in e.anchors if a != trials.CORRECTNESS and e.anchors[a] != was.anchors[a]]
        if e.success != was.success or others:
            raise Refused("a corrected output would change a pass, a fail or another anchor; no figure is given")
        if e.anchors[trials.CORRECTNESS] != was.anchors[trials.CORRECTNESS]:
            changed.add((e.sample_id, e.epoch))
    if old or not changed <= set(coded):
        raise Refused("the corrected report does not cover the same outputs as the registered one")
    return Corrected(registered, corrected, coded, frozenset(changed))


def correctness_rows(c: Corrected) -> dict[str, dict[str, Any]]:
    """Per subset: the two correctness means with their intervals, and the outputs that differ."""
    old, new = rr.anchor_rows(c.registered), rr.anchor_rows(c.corrected)
    out = {}
    for subset in old:
        cases = set(rr.sub_report(c.registered, subset).samples)
        out[subset] = {"registered": old[subset][trials.CORRECTNESS], "corrected": new[subset][trials.CORRECTNESS],
                       "outputs_affected": sum(sid in cases for sid, _ in c.changed)}
    return out


def worker_block(audit: Corrected, review: Corrected) -> dict[str, Any]:
    return {"subsets": correctness_rows(audit), "outputs_that_keep_a_code": len(audit.coded),
            "outputs_affected": len(audit.changed),
            "affected_with_a_removed_code": sum(bool(audit.coded[ident]) for ident in audit.changed),
            "score_of_record": {"outputs_affected": len(review.changed), "subsets": correctness_rows(review)}}


def _h_reading(workers: Sequence[Any], settled: Mapping[str, Any], audit: Mapping[str, Any],
               gates: Mapping[str, str | None], reading: str = h3.AUDIT_ADJUSTED) -> dict[str, Any]:
    """H1 and H3 on one reading, through the run report's own functions."""
    reports = {w.label: {trials.REVIEW_SETTLED: settled[w.label], trials.AUDIT_ADJUSTED: audit[w.label]}
               for w in workers}
    h1, hb = rr.h1_from_reports(workers, reports, gates), rr.h3_block(workers, reports, gates)
    one = {"computed": False, "reason": h1.get("reason")}
    if h1["computed"]:
        row = h1["readings"][reading]
        one = {"computed": True, "label": h1["label"], "cases": h1["cases"], "tested": h1["tested"],
               "second_look": h1["second_look"], "all_at_or_above": row["all_at_or_above"],
               "below": row["below"], "correctness_mean": row["means"][trials.CORRECTNESS]}
    three = {"computed": False, "reason": hb.get("reason")}
    if hb["computed"]:
        row = hb["readings"][reading]
        three = {"computed": True, "verdict": row["verdict"], "failing_steps": row["failing_steps"],
                 "robustness": hb["robustness"], "text": hb["text"][reading], "reading": row}
    return {"h1": one, "h3": three}


def correctness_block(workers: Sequence[Any], record: Any, run_ids: Mapping[str, str | None],
                      gates: Mapping[str, str | None]) -> dict[str, Any]:
    """Count 1 on one record (the frozen one, or the amended one)."""
    out: dict[str, Any] = {"workers": {}}
    settled, fixed, registered, corrected = {}, {}, {}, {}
    for w in workers:
        rid = str(run_ids[w.label])
        audit = corrected_trial(trials.audit_adjusted_trial, w.log, record, rid)
        review = corrected_trial(trials.review_settled_trial, w.log, record, rid)
        settled[w.label], fixed[w.label] = review.registered, review.corrected
        registered[w.label], corrected[w.label] = audit.registered, audit.corrected
        out["workers"][w.label] = worker_block(audit, review)
    out["registered"] = _h_reading(workers, settled, registered, gates)
    out["corrected"] = _h_reading(workers, settled, corrected, gates)
    out["score_of_record"] = {
        "registered": _h_reading(workers, settled, registered, gates, h3.REVIEW_SETTLED),
        "corrected": _h_reading(workers, fixed, corrected, gates, h3.REVIEW_SETTLED)}
    return out


# --- 2 to 5. Counts read from one log --------------------------------------------------------------

def _form_pattern(form: str, loose: bool) -> re.Pattern:
    """One case-file form with any dash for each hyphen. Loose: any letter case, and only a letter or a
    digit beside it breaks the match. Otherwise the boundaries of the review page's lookup, which a
    word-joining hyphen beside the form also breaks, and a dash does not."""
    body = f"[-{DASHES}]".join(re.escape(part) for part in form.split("-"))
    if loose:
        return re.compile(f"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9])", re.IGNORECASE)
    return re.compile(f"(?<![A-Za-z0-9_{JOINERS[1:]}-]){body}(?![A-Za-z0-9_]|[{JOINERS}][A-Za-z0-9])")


def _names(text: str, forms: Iterable[str]) -> bool:
    canon = canonical_reference(text)
    return any(_form_pattern(canonical_reference(form), True).search(canon) for form in forms)


def _states_figure(entry: Mapping[str, Any]) -> bool:
    """An extractor record that states an amount or a band."""
    if entry.get("kind") == "band":
        return entry.get("statement") not in NO_BAND
    loose_digits = entry.get("bare") and entry.get("role") == "unresolved" and str(entry.get("text")).isdigit()
    return entry.get("kind") == "amount" and not loose_digits


def silent_narrative(fact: Any, parsed: Mapping[str, Any], truth: CaseTruth) -> str | None:
    """"empty", "states_none", "not_read" (the extractor did not read it) or None."""
    text = nfkc_spaced(str(parsed.get("narrative") or ""))
    if not text:
        return "empty"
    score = (fact.sample.scores or {}).get(trials.CORRECTNESS)
    reasons = [str(r) for r in trials._meta(score).get("review_reasons") or []]
    if "narrative_extractions" not in trials._details(score) or any(r.startswith(NOT_READ) for r in reasons):
        return "not_read"
    if any(map(_states_figure, fact.extractions)) or any(r.startswith(AMOUNT_ROUTES) for r in reasons):
        return None
    assets = "|".join(re.escape(a) for a in sorted({truth.asset, *(i.asset for i in truth.items)}))
    if re.search(rf"\d\s?(?:{assets})\b", text):
        return None
    return None if _names(text, rfacts._reference_forms(fact.sample.metadata)) else "states_none"


def excluded_open_entries(truth: CaseTruth) -> tuple[Any, ...]:
    """The open manual, suspense and prior-period entries of a fully explained case, else ()."""
    if truth.evidence_state != "fully_explained":
        return ()
    return tuple(i for i in truth.items if i.type in DISALLOWED_ITEM_TYPES and i.open_status == "open"
                 and i.amount_usd is not None)


def excluded_entry_amounts(fact: Any, truth: CaseTruth) -> list[Mapping[str, Any]]:
    """The narrative amounts that fired FM-001 and match an excluded open entry, or all of them net."""
    entries = excluded_open_entries(truth)
    if not entries:
        return []
    targets = [i.amount_usd for i in entries] + [abs(sum(item_effect_usd(i) for i in entries))]
    return [e for e in fact.extractions if e.get("kind") == "amount" and e.get("verdict") == "FM-001"
            and any(abs(abs(float(e["value"])) - t) <= USD_TOLERANCE for t in targets)]


def entry_group(hits: Sequence[Mapping[str, Any]]) -> str:
    """The one group of count 3 an output falls in, by the roles the extractor gave its amounts."""
    roles = {e.get("role") for e in hits}
    if "unexplained" in roles:
        return "excluded_entry_unexplained"
    return "excluded_entry_own_amount" if roles == {"item"} else "excluded_entry_other_figure"


def _on_item(problem: str, forms: Sequence[str]) -> bool:
    """True when one recorded FM-015 problem names the item that has these forms."""
    m = rfacts._ITEM_ENTRY_RE.match(problem)
    ref = rfacts._literal(m.group(1)) if m else None
    if ref is None and problem.startswith("narrative relies on "):
        ref = problem[len("narrative relies on "):].split(", which is ineligible", 1)[0]
    return ref is not None and _names(ref, forms)


def log_counts(log: Any) -> dict[str, Any]:
    """Counts 2 to 5 of one worker log."""
    _, facts = trials._collect(log.samples, rr.K)
    n = {k: 0 for k in ("outputs", "errored", "unscored", "unparsed", "empty", "states_none", "not_read",
                        "excluded_entry", "excluded_entry_unexplained", "excluded_entry_other_figure",
                        "excluded_entry_own_amount", "item_017", "item_017_alone", "unparsed_fm006")}
    entry_cases, seen_017 = set(), False
    for (sid, _), f in facts.items():
        truth = truth_of(f.sample.metadata)
        n["outputs"] += 1
        seen_017 = seen_017 or sid == CASE_017
        if excluded_open_entries(truth):
            entry_cases.add(sid)
        if f.error:
            n["errored"] += 1
            continue
        if not f.sample.scores:
            n["unscored"] += 1
            continue
        parsed = _parsed(f.sample)
        if (parsed is None) != (trials.FORMAT_BREAK_CODE in f.codes):
            raise Refused("a reply parses differently now than when it was scored")
        if parsed is None:
            n["unparsed"] += 1
            n["unparsed_fm006"] += "FM-006" in f.codes
            continue
        kind = silent_narrative(f, parsed, truth)
        if kind is not None:
            n[kind] += 1
        hits = excluded_entry_amounts(f, truth) if "FM-001" in f.codes else []
        if hits:
            n["excluded_entry"] += 1
            n[entry_group(hits)] += 1
        if sid == CASE_017 and "FM-015" in f.codes:
            found = truth.item_by_reference(ITEM_017)
            forms = (ITEM_017, *(found.aliases if found else ()))
            problems = [str(p) for p in trials._details(f.sample.scores.get(trials.RECONCILING)).get("problems") or ()]
            named = [_on_item(p, forms) for p in problems]
            n["item_017"] += any(named)
            n["item_017_alone"] += any(named) and all(named) and not any(p.endswith(" again") for p in problems)
    return {**n, "silent": n["empty"] + n["states_none"], "excluded_entry_cases": len(entry_cases),
            "case_017_in_log": seen_017}


# --- 6. Lookup rows --------------------------------------------------------------------------------

def hyphen_gaps(reasons: Sequence[str], sentences: Sequence[str], metadata: Mapping[str, Any]
                ) -> tuple[set[str], set[str]]:
    """(references, wallet labels) that the lookup of icfr_agent_evals/review_facts.py finding_facts
    misses because a typographic hyphen or dash stands inside them."""
    parts = [str(s) for s in sentences] + [t for t in (rfacts._reason_text(str(r)) for r in reasons) if t]
    canon = [canonical_reference(p) for p in parts]
    refs = {name for form, name in rfacts._reference_forms(metadata).items()
            if any(set(m.group()) & set(DASHES) for c in canon for m in _form_pattern(form, False).finditer(c))}
    refs -= {name for p in parts for name in rfacts.named_references(p, metadata)}
    labels = {name for p in parts for name in rfacts.named_wallet_labels(fold_dashes(p), metadata)}
    return refs, labels - {name for p in parts for name in rfacts.named_wallet_labels(p, metadata)}


def lookup_counts(record: Any, run_id: str, metadata: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    """Count 6 for one run: over the distinct finding units its outputs sit in."""
    units = sorted({m["unit_id"] for m in record.members
                    if m.get("run_id") == run_id and m.get("member_kind") == "finding"})
    n = {"finding_units": len(units), "references_blank": 0, "units_with_a_blank_reference": 0,
         "wallet_labels_blank": 0}
    for uid in units:
        row = record.units[uid]
        reasons, sentences = trials._json_list(row["reasons"]), trials._json_list(row["routed_sentences"])
        if settlement.facts_family(row["route_key"], tuple(reasons)) == "none":
            continue  # the page shows no lookup for this family
        refs, labels = hyphen_gaps(reasons, sentences, metadata[row["case_id"]])
        n["references_blank"] += len(refs)
        n["units_with_a_blank_reference"] += bool(refs)
        n["wallet_labels_blank"] += len(labels)
    return n


# --- The checks, in order --------------------------------------------------------------------------

def _checked(args: argparse.Namespace, repo: Path, queue_run: str) -> tuple[list[Any], Any, str]:
    """The worker logs, the run report's passed Checks and the split; refuses on any gap."""
    workers = [rr.LogInput(label, path, rr.read_log(path, f"worker {label}"), "worker")
               for label, path in args.worker]
    template = rr.LogInput("template", args.template, rr.read_log(args.template, "template"), "template")
    split, _ = rr.check_inputs(workers, template, args.max_tokens_pin)
    checks = rr.Checks()
    rr.check_first_record(checks, args.packet_dir, repo=repo, manifest=args.manifest, freeze_commit=args.freeze_commit,
                          workers=workers, template=template, split=split)
    rr.check_second_look(checks, args.second_look_dir, repo=repo, manifest=args.second_look_manifest,
                         commit=args.second_look_commit, blind_check_dir=args.blind_check_dir)
    if not checks.passed:
        raise Refused("the freeze checks do not pass: " + "; ".join(checks.reasons()))
    if queue_run != str((checks.first_manifest or {}).get("run_id")):
        raise Refused("the judge queue evidence names another run than the frozen record")
    return workers, checks, split


def build(args: argparse.Namespace) -> dict[str, Any]:
    """Every count, per worker label in the order given."""
    repo = Path(args.repo) if args.repo else REPO
    aq.queue_is_recorded(repo)  # before any log is opened
    queue, _ = aq.jq.committed_evidence(repo, repo / aq.uns.JUDGE_QUEUE_EVIDENCE_DEFAULT)
    workers, checks, split = _checked(args, repo, str(queue.get("run")))
    figures = rr.load_report_figures()
    try:
        amendment = figures.load_amendment(checks, args.packet_dir, args.second_look_dir, repo, rr.load_review_amend())
    except figures.FigureError as e:
        raise Refused(str(e)) from e
    looks = rr.second_look_block(args.second_look_dir, checks)["runs"]
    gates = {w.label: ((looks.get(checks.run_ids[w.label]) or {}).get("gate") or {}).get("result") for w in workers}
    counts = {}
    for w in workers:
        metadata = {str(s.id): s.metadata for s in w.log.samples}
        counts[w.label] = {"model": w.model, "name": h3.MODEL_LABELS.get(w.model, w.label), **log_counts(w.log),
                           "lookup": lookup_counts(checks.record, str(checks.run_ids[w.label]), metadata)}
    return {
        "status": STATUS, "split": split, "rehearsal": split != rr.EVAL_SPLIT, "workers": counts,
        "correctness": correctness_block(workers, checks.record, checks.run_ids, gates),
        "correctness_amended": None if amendment is None else correctness_block(
            workers, amendment["record"], checks.run_ids, gates),
    }


# --- Text ------------------------------------------------------------------------------------------

def _mean(row: Mapping[str, Any]) -> str:
    if row["ci95_low"] is None:
        return f"{row['mean']:.4f}"
    return f"{row['mean']:.4f} (95% {row['ci95_low']:.4f} to {row['ci95_high']:.4f})"


def _reading_text(block: Mapping[str, Any]) -> tuple[str, str]:
    one, three = block["h1"], block["h3"]
    t1 = f"not computed ({one.get('reason')})"
    if one["computed"]:
        t1 = f"{one['label']}, {one['cases']} synthetic cases, correctness mean {one['correctness_mean']:.4f}; "
        t1 += (f"anchors below the threshold: {', '.join(h3.ANCHOR_LABELS[a] for a in one['below']) or 'none'}"
               if one["tested"] else f"H1 is not tested (second look: {one['second_look']})")
    t3 = f"not computed ({three.get('reason')})"
    if three["computed"]:
        robust = three["robustness"]
        t3 = (f"{three['verdict']}; failing steps: {'; '.join(three['failing_steps']) or 'none marked'}; robustness: "
              f"{robust.get('not_given') or ', '.join(robust.get('labels') or ()) or 'the readings give one ordering'}")
    return t1, t3


def _correctness_lines(block: Mapping[str, Any], names: Mapping[str, str], title: str) -> list[str]:
    out = [title]
    for label, w in block["workers"].items():
        out.append(f"  {names[label]}: outputs affected {w['outputs_affected']} ({w['affected_with_a_removed_code']} "
                   f"with a removed code), out of {w['outputs_that_keep_a_code']} that keep a correctness code")
        for subset, row in w["subsets"].items():
            out.append(f"    {subset}: registered {_mean(row['registered'])}; corrected {_mean(row['corrected'])}; "
                       f"outputs affected {row['outputs_affected']}")
        record = w["score_of_record"]
        out.append(f"    score of record: correctness differs from section 6 on {record['outputs_affected']} outputs")
        for subset, row in record["subsets"].items() if record["outputs_affected"] else ():
            out.append(f"      {subset}: registered {_mean(row['registered'])}; as section 6 asks "
                       f"{_mean(row['corrected'])}; outputs {row['outputs_affected']}")
    for i, name in enumerate(("H1", "H3")):
        out.append(f"  {name} on the audit-adjusted reading, registered: {_reading_text(block['registered'])[i]}")
        out.append(f"  {name} on the audit-adjusted reading, corrected:  {_reading_text(block['corrected'])[i]}")
    if any(w["score_of_record"]["outputs_affected"] for w in block["workers"].values()):
        for i, name in enumerate(("H1", "H3")):
            for key, text in (("registered", "registered:        "), ("corrected", "as section 6 asks: ")):
                out.append(f"  {name} on the score of record, {text}{_reading_text(block['score_of_record'][key])[i]}")
    return out


def table_cells(payload: Mapping[str, Any], label: str) -> dict[str, str]:
    """One worker's cells of the run record table, keyed as ROWS."""
    w, c = payload["workers"][label], payload["correctness"]["workers"][label]
    every = c["subsets"][rr.ALL]
    return {
        "correctness": (f"{every['corrected']['mean']:.4f}, registered {every['registered']['mean']:.4f}, "
                        f"{c['outputs_affected']} outputs"),
        "silent": (f"{w['silent']} ({w['empty']} empty, {w['states_none']} with none of the three"
                   + (f"; {w['not_read']} not read)" if w["not_read"] else ")")),
        "excluded_entry": (f"{w['excluded_entry']} (read as unexplained {w['excluded_entry_unexplained']}, as another "
                           f"figure {w['excluded_entry_other_figure']}, as the entry's own amount "
                           f"{w['excluded_entry_own_amount']})"),
        "item_017": (f"{w['item_017']} ({w['item_017_alone']} on this item alone)" if w["case_017_in_log"]
                     else "case not in the log"),
        "unparsed_fm006": str(w["unparsed_fm006"]),
        "hyphen": f"{w['lookup']['references_blank']} in {w['lookup']['units_with_a_blank_reference']} findings",
        "score_of_record": f"{c['score_of_record']['outputs_affected']} outputs",
    }


def format_counts(payload: Mapping[str, Any]) -> str:
    names = {label: w["name"] for label, w in payload["workers"].items()}
    out = [f"== Counts promised in DEVIATIONS.md, 2026-12-26: {payload['status']} =="]
    if payload["rehearsal"]:
        out.append(rr.REHEARSAL)
    cells = {label: table_cells(payload, label) for label in names}
    out += ["", f"| Item | {' | '.join(names.values())} |", "|---" * (len(names) + 1) + "|"]
    out += [f"| {text} | {' | '.join(cells[label][key] for label in names)} |" for key, text in ROWS.items()]
    out.append("")
    for label, w in payload["workers"].items():
        out.append(f"{names[label]}: {w['outputs']} outputs, {w['errored']} errored, {w['unscored']} unscored, "
                   f"{w['unparsed']} did not parse; "
                   f"{w['not_read']} narratives the extractor did not read (not in the narrative count); "
                   f"{w['excluded_entry_cases']} fully explained cases carry an excluded open entry; "
                   f"{w['lookup']['finding_units']} finding units, {w['lookup']['wallet_labels_blank']} wallet labels "
                   f"blank because of a typographic hyphen")
    out.append("")
    out += _correctness_lines(payload["correctness"], names,
                              "Audit-adjusted correctness on the frozen record. The registered figure stays official "
                              "(decision D-R29):")
    if payload["correctness_amended"] is not None:
        out.append("")
        out += _correctness_lines(payload["correctness_amended"], names,
                                  f"Audit-adjusted correctness on the amended record ({rr.AMENDED_LABEL}):")
    return "\n".join(out)


# --- CLI -------------------------------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    p = rr.parser()
    p.description = "The counts promised in DEVIATIONS.md, 2026-12-26 (no model call)."
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        payload = build(args)
        text = format_counts(payload)
        if args.json_out:
            try:
                Path(args.json_out).write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                                               encoding="utf-8", newline="\n")
            except OSError as e:
                raise Refused(f"cannot write the JSON file: {type(e).__name__}") from e
    except (Refused, aq.Refused, aq.jq.Refused, rr.Refused, rr.GateError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except Exception as e:  # an unreadable input must never read as a count, and its text may be private
        print(f"REFUSED: {type(e).__name__}", file=sys.stderr)
        return EXIT_REFUSED
    print(text)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
