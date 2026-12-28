"""The counts promised in DEVIATIONS.md, 2026-12-26 and 2026-12-27. No model call, no key.

Usage:
  python scripts/disclosure_counts.py --worker LABEL=PATH [--worker LABEL=PATH ...] --template PATH
         --packet-dir D --second-look-dir D2 [--blind-check-dir D3] [every other scripts/run_report.py option]

The counts describe limits of the run report's figures. None of them changes a score of record: the
figures of the registered code stay official (decision D-R29), and a corrected figure is only printed
beside them, with the verdicts it would change. The rules below were written before any count was
taken on the run.

The script runs after the unseal (scripts/unseal_report.py), decision D-R30. It prints corrected
means and hypothesis readings, so it must not run before the separate check of the report code. If
the unseal stops on a fault in a script, whoever repairs it must not have seen a result, and this
script would have shown one. The script cannot check that the unseal has run.

Counts 1 to 9 are below. Counts 10 to 15 and the blinding line are in scripts/disclosure_more.py, with
their rules. This script runs them and prints them last.

The step refuses unless, in this order:
  1. the code is that of the last commit (scripts/clean_code.py), and the --json file, when one is
     asked for, does not exist yet;
  2. the judge queue dispositions evidence is committed (scripts/judge_queue.py record); until then
     no log is opened, because the counts are per worker model and the queue is ruled on blind;
  3. the logs pass the run report's input checks, and both freeze checks pass (scripts/run_report.py);
  4. the dispositions evidence names the run of the frozen record.

An output is one (case, epoch) of one worker. An errored epoch has no reply and enters no count. An
epoch without an error on which a trial anchor has no score is counted apart as unscored, as the run
report counts it, and enters none of the counts 2 to 5.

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
   audit-adjusted reading both ways. The robustness label of a corrected H3 line compares the
   corrected audit-adjusted ordering with the corrected review-settled one. Fault (b) needs no audit,
   so it can also touch the score of record: the outputs where the review-settled correctness differs
   from section 6 have their own row, with both means, H1 and H3 below the table when there are any. A
   recorded amendment gets the same lines on the amended record. The step refuses when a saved score
   does not match a fresh scoring, or when any pass or fail would change.
2. Narrative with no amount, band or item. The reply parses and its narrative is blank, or states
   none of the three. An amount is one the extractor of record reads, a figure in words or in another
   currency that it routes, or a number of units of a case asset; a bare run of digits with no role
   is not one. A number of units is a number in digits with the ticker of the case or of one of its
   items directly before or after it, one space allowed, in any letter case. Not such a number are:
   the last part of a longer name (Hot-1 ETH), a percentage, a date or a year, a number after the
   word "block" or "height" ("block 873401 BTC"), and a whole number before the ticker and the word
   "mainnet" or "testnet" ("424242 BTC mainnet"). The last is read as a block number, so whole units
   written that way are missed. A wallet label that ends in a number after a space ("Hot 1 BTC")
   cannot be told apart and is read as units. A band is a label, a comparison, a band word, an
   escalation phrase or a statement that the variance is zero; a word such as "materiality" that the
   extractor ties to no band is not one. An item is any reference or alias of the case file, in any
   case and with any dash. A percentage or a shortened hash does not count as stating one. The two
   parts are printed apart. A narrative the extractor did not read (too long, an extractor error, or
   no list of statements in the log) is counted apart and not in the total.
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

Counts 7 to 9 rest on the rulings in the record. A recorded amendment gets the same lines on the
amended record. A count of 0 prints 0 and no second figure. Only a registered figure on the frozen
record is called the score of record or the reading a hypothesis is evaluated on. A corrected figure
stands beside it, and an amended figure is labeled amended. Each H3 reading also says where the exact
one-standard-error rule, worked out in whole numbers, gives another saturation flag than the
registered code (scripts/report_figures.py saturation_exact).

7. Off-contract values in Sample Consistency. icfr_agent_evals/consistency.py scores each reply
   again from the log alone, so a signed amount, a month name or a band label that the review ruled
   correct is a wrong answer there, and also another answer than the same value in the contract
   form. Here the registered code runs on a copy of the log. In every output that parses, holds no
   FM code and has its off-contract finding ruled `correct`, the signed amount is written without
   its sign, and the month and the band as the answer key writes them; the withheld points come back
   with that. Every other output stays as it is. Counted: the outputs that are correct only on the
   copy, whose one fault was that form; the outputs rewritten, which also hold those with an omitted
   item; and the cases whose modal answer, its correctness, the agreement or FM-007 differs, a modal
   answer that only changes its form included. When any of these is not 0, FM-007, modal accuracy,
   mean agreement, the AUC with its interval and the H4 verdict per arm are printed both ways. The
   registered block is read from the log alone, so an amendment does not change it. The corrected
   block uses review verdicts, so it is a sensitivity check and not the registered H4 test.
8. Shortened identifiers. Section 6 lets a `citation_omission` ruling pass when the case file holds
   the name exactly. The registered code also counts a shortened identifier ("0x18...9da6") as held
   when it fits exactly one name of the case file, of any kind. Counted: the finding units ruled
   `citation_omission` that pass only by that rule, with their outputs; the cases that would move
   from pass to fail in the score of record without it; and the outputs and cases where
   citation-pass^4 counts such a name as an omission. The findings and the last outputs are also given
   apart by the kind of the one name that fits: wallet address, transaction hash, reference, or
   another name. One finding or output can hold more than one kind. When the first count is not 0,
   these are printed both ways: content-pass^4 on the three readings, each with the figure under the
   rule before D-R9, the FM-008 cases, the fabrication and faithfulness means of the review-settled
   and the audit-adjusted reading, and H1 and H3. The route-blind rows cannot move, since no ruling
   enters them, and neither can a row under the rule before D-R9, which fails every
   `citation_omission` ruling. When citation-pass^4 counts such a name, it is printed both ways too.
9. Amounts within their stated precision. Section 6 lets an amount pass when it agrees with the
   answer key within the precision it states ("62.9k", "about $120,000"). The rule: a sentence ruled
   wrong is touched when its one error type is amount, code read at least one amount in it more than
   1 dollar off, and each such amount agrees within its stated precision by the extractor's own test
   (its record says `hedged_amount`, for a bare number too). Off means off the target of the role the
   extractor gave the amount. An amount that is off its target and equals another figure of the case
   never met that test, so it leaves the sentence untouched. A narrative is touched when each of its
   wrong sentences is. Counted per distinct narrative: the touched sentences and narratives, and
   apart from them the sentences ruled wrong on an amount in which code read no amount it could test,
   an amount in words for example. The rule cannot decide those. When touched narratives are not 0,
   these are printed both ways, once as registered and once with those narratives read as none_wrong:
   content-pass^4 on the three readings, each with the figure under the rule before D-R9, the FM-008
   cases, the correctness, fabrication and faithfulness means of the review-settled and the
   audit-adjusted reading, and H1 and H3. Every finding keeps its ruling. The route-blind rows and
   the fabrication and faithfulness means cannot move: no narrative ruling enters the first, and an
   amount error sets only correctness to 0.

Exit codes: 0 counts printed, 3 refused, bad arguments included (no count is printed).
"""

from __future__ import annotations

import argparse
import bisect
import copy
import itertools
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for _p in (REPO, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import after_queue as aq  # noqa: E402
import clean_code  # noqa: E402
import disclosure_more as more  # noqa: E402
import run_report as rr  # noqa: E402
from disclosure_more import Refused, mean_text, pair_lines, parsed_reply, rate_text  # noqa: E402

from icfr_agent_evals import consistency, h3, narrative, scoring, settlement, trials  # noqa: E402
from icfr_agent_evals import review_facts as rfacts  # noqa: E402
from icfr_agent_evals import review_schema as rs  # noqa: E402
from icfr_agent_evals.casefile import (  # noqa: E402
    ADDRESS_FORMATS,
    DISALLOWED_ITEM_TYPES,
    REFERENCE_FORMAT,
    TX_HASH_FORMATS,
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
WITHIN = "hedged_amount"  # the extractor's reason for an amount that is off and within its stated precision
H4_REGISTERED = "the pre-registered H4 test"  # what icfr_agent_evals/consistency.py calls the log-alone verdict
H4_CORRECTED = "a sensitivity check that uses review verdicts, not the registered H4 test"
SHORT_KINDS = ("wallet address", "transaction hash", "reference", "other name")
STATUS = "limits of the run report's figures; the registered figures stay official"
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
    "off_contract": "Sample Consistency: outputs whose only fault is an off-contract value ruled correct",
    "short_address": "Citation omissions that pass only because a shortened identifier fits one name in the case file",
    "precision": "Amounts ruled wrong that agree within their stated precision",
    **more.ROWS,
}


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
    parsed, truth = parsed_reply(sample), truth_of(sample.metadata)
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
            "review_settled": {"outputs_affected": len(review.changed), "subsets": correctness_rows(review)}}


def _said_right(value: Any, corrected: bool, amended: bool) -> Any:
    """H3 text or mapping with the package's words for the reading H3 is evaluated on and for the second
    look kept for the registered figures of the frozen record only."""
    figures = rr.load_report_figures()
    if corrected:
        on = "corrected, on amended verdicts" if amended else "corrected"
        value = _swapped(value, figures.H3_OF_RECORD, f"{on}, beside the reading H3 is evaluated on")
    return figures.relabel_amended(value) if corrected or amended else value


def _swapped(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, Mapping):
        return {k: _swapped(v, old, new) for k, v in value.items()}
    return [_swapped(v, old, new) for v in value] if isinstance(value, (list, tuple)) else value


def _saturation(row: Mapping[str, Any]) -> dict[str, bool]:
    """The exact one-standard-error flag (report_figures.saturation_exact, which the H3 block of the run
    report holds) of each anchor where it differs from the registered one."""
    registered = row["beside"]["saturation"]
    return {a: exact for a, exact in row["saturation_exact"].items() if exact != registered[a]["cross_model_saturation"]}


def _h_reading(workers: Sequence[Any], settled: Mapping[str, Any], audit: Mapping[str, Any],
               gates: Mapping[str, str | None], reading: str = h3.AUDIT_ADJUSTED, *, corrected: bool = False,
               amended: bool = False) -> dict[str, Any]:
    """H1 and H3 on one reading, through the run report's own functions. corrected and amended say what
    the reports are, so that only the registered figures of the frozen record carry its words."""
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
                 "saturation_exact": _saturation(row),
                 **_said_right({"robustness": hb["robustness"], "text": hb["text"][reading], "reading": row},
                               corrected, amended)}
    return {"h1": one, "h3": three}


def correctness_block(workers: Sequence[Any], record: Any, run_ids: Mapping[str, str | None],
                      gates: Mapping[str, str | None], amended: bool = False) -> dict[str, Any]:
    """Count 1 on one record (the frozen one, or the amended one)."""
    out: dict[str, Any] = {"amended": amended, "workers": {}}
    settled, fixed, registered, corrected = {}, {}, {}, {}
    for w in workers:
        rid = str(run_ids[w.label])
        audit = corrected_trial(trials.audit_adjusted_trial, w.log, record, rid)
        review = corrected_trial(trials.review_settled_trial, w.log, record, rid)
        settled[w.label], fixed[w.label] = review.registered, review.corrected
        registered[w.label], corrected[w.label] = audit.registered, audit.corrected
        out["workers"][w.label] = worker_block(audit, review)
    for part, reading in ((out, h3.AUDIT_ADJUSTED), (out.setdefault("review_settled", {}), h3.REVIEW_SETTLED)):
        part["registered"] = _h_reading(workers, settled, registered, gates, reading, amended=amended)
        part["corrected"] = _h_reading(workers, fixed, corrected, gates, reading, corrected=True, amended=amended)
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


_BLOCK_BEFORE_RE = re.compile(r"\b(?:block|height)(?: (?:height|number|no\.?|of|at))*(?: ?[#:])? ?$", re.IGNORECASE)
_MONTH_AFTER_RE = re.compile(r" (?:jan|feb|mar|apr|may|june?|july?|aug|sept?|oct|nov|dec)(?:[a-z]*)\b", re.IGNORECASE)


def states_units(text: str, assets: Iterable[str]) -> bool:
    """A number of units of one of these assets, by the rule of count 2."""
    ticker = f"(?:{'|'.join(re.escape(a) for a in sorted(assets))})"
    number = r"\d[\d,]*(?:\.\d+)?"
    before = re.compile(rf"(?<![\w.,/-])[-+]?({number}) ?{ticker}(?![^\W_])", re.IGNORECASE)
    after = re.compile(rf"(?<![^\W_]){ticker} ?[-+]?({number})(?! ?%|[.,:/-]?\d|\w)", re.IGNORECASE)
    for pattern in (before, after):
        for m in pattern.finditer(text):
            rest = text[m.end():]
            whole = m.group(1).isdigit()
            if (whole and re.fullmatch(r"(?:19|20)\d\d", m.group(1))) or _BLOCK_BEFORE_RE.search(text[:m.start()]):
                continue  # a year, or a block number
            if (_MONTH_AFTER_RE.match(rest) if pattern is after
                    else whole and re.match(r" (?:main|test)net\b", rest, re.IGNORECASE)):
                continue  # a date, or a block number
            return True
    return False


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
    if states_units(fold_dashes(text), {truth.asset, *(i.asset for i in truth.items)}):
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
        if trials.carried_reason(f):  # a trial anchor without a score, as the run report counts it
            n["unscored"] += 1
            continue
        parsed = parsed_reply(f.sample)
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


# --- 7. Off-contract values in Sample Consistency --------------------------------------------------

def _in_contract_form(f: Any, view: Any) -> Any | None:
    """What icfr_agent_evals/consistency.py reads of one output, with each off-contract field ruled
    correct in the contract form, or None when the output stays as it is."""
    finding = view.findings.get((f.sample_id, f.epoch, settlement.OFF_CONTRACT_ROUTE_KEY))
    if finding is None or finding.verdict != trials.CORRECT or f.error or f.codes:
        return None
    parsed, truth = parsed_reply(f.sample), truth_of(f.sample.metadata)
    if parsed is None:
        return None
    fields = trials._off_contract_fields(finding.reasons)
    reply = dict(parsed)
    if trials.OFF_CONTRACT_AMOUNT in fields:
        reply["variance_amount_usd"] = abs(parsed["variance_amount_usd"])
    if trials.OFF_CONTRACT_BAND in fields:
        reply["materiality_band"] = truth.materiality_band
    if trials.OFF_CONTRACT_PERIOD in fields:
        reply["period"] = truth.period
    return SimpleNamespace(id=f.sample.id, epoch=f.sample.epoch, metadata=f.sample.metadata, error=None,
                           output=SimpleNamespace(completion=json.dumps(reply)))


def consistency_counts(log: Any, record: Any, run_id: str) -> dict[str, Any]:
    """Count 7 of one worker log, with the run report's own block both ways when it is not 0."""
    _, facts = trials._collect(log.samples, rr.K)
    view = trials._record_view(record, run_id)
    rewritten = {ident: s for ident, f in facts.items() if (s := _in_contract_form(f, view)) is not None}
    log2 = copy.copy(log)
    log2.samples = [rewritten.get((str(s.id), int(s.epoch)), s) for s in log.samples]
    old, new = (consistency.report_from_log(x, rr.K, run_config=False) for x in (log, log2))
    outputs = sum(b.correct and not a.correct for s, t in zip(old.samples, new.samples, strict=True)
                  for a, b in zip(s.epochs, t.epochs, strict=True))
    changed = sum((s.modal_answer, s.modal_correct, s.agreement, consistency.fires_fm007(s))
                  != (t.modal_answer, t.modal_correct, t.agreement, consistency.fires_fm007(t))
                  for s, t in zip(old.samples, new.samples, strict=True))
    block = rr.load_report_figures().consistency_block
    both = [block(x, rr.K, rr.subsets_of, rr.SUBSETS) if rewritten else None for x in (log, log2)]
    if rewritten:
        both[1] = {**both[1], "h4": {**both[1]["h4"], "is_h4_test": False,
                                     "text": both[1]["h4"]["text"].replace(H4_REGISTERED, H4_CORRECTED)}}
    return {"outputs": outputs, "outputs_rewritten": len(rewritten), "cases_changed": changed,
            "registered": both[0], "corrected": both[1]}


# --- 8. Shortened identifiers ----------------------------------------------------------------------

def _shortened(sample: Any) -> set[str]:
    """The shortened identifiers of one output that the registered code counts as held by the case file."""
    hits = trials._details((sample.scores or {}).get(trials.FABRICATION)).get("sweep_hits") or ()
    return {h.get("token") for h in hits if isinstance(h, Mapping) and h.get("kind") == "truncated_identifier"
            and h.get("in_case_file") is True}


def short_kind(token: str, truth: CaseTruth) -> str:
    """Which of SHORT_KINDS the one case-file name is that a shortened identifier fits."""
    fits = [c for c in scoring.fixture_index(truth).identifiers if scoring.truncation_grounded(token, (c,))]
    if len(fits) != 1:
        raise Refused("a shortened identifier no longer fits exactly one name of its case file")
    if fits[0].startswith("evm:") or any(re.fullmatch(p, fits[0]) for p in ADDRESS_FORMATS.values()):
        return "wallet address"
    if any(re.fullmatch(p, fits[0]) for p in TX_HASH_FORMATS.values()):
        return "transaction hash"
    items = {canonical_reference(r) for i in truth.items for r in (i.reference, *i.aliases)}
    return "reference" if re.fullmatch(REFERENCE_FORMAT, fits[0]) or fits[0] in items else "other name"


def _exact_names(sample: Any) -> Any:
    """The sample, or a copy of it in which no shortened identifier counts as held by the case file."""
    score, short = (sample.scores or {}).get(trials.FABRICATION), _shortened(sample)
    details = trials._details(score)
    if not short:
        return sample
    hits = [h for h in details["sweep_hits"] if isinstance(h, Mapping)]
    new = copy.copy(score)
    new.metadata = {**trials._meta(score), "details": {
        **details, "sweep_hits": [{**h, "in_case_file": False} if h.get("token") in short else h for h in hits],
        "case_file_names_uncited": [x for x in details.get("case_file_names_uncited") or () if x not in short]}}
    out = copy.copy(sample)
    out.scores = {**sample.scores, trials.FABRICATION: new}
    return out


def short_address_counts(log: Any, record: Any, run_id: str, registered: Mapping[str, trials.TrialReport]
                         ) -> tuple[dict[str, Any], dict[str, trials.TrialReport]]:
    """Count 8 of one worker log, and its three readings when only an exact name is held."""
    exact = [_exact_names(s) for s in log.samples]
    (_, facts), (_, strict) = trials._collect(log.samples, rr.K), trials._collect(exact, rr.K)
    units: dict[str, set[str]] = {}
    outputs = set()

    def kinds(ident: tuple[str, int], tokens: Iterable[Any]) -> set[str]:
        sample = facts[ident].sample
        return {short_kind(t, truth_of(sample.metadata)) for t in _shortened(sample) & set(tokens)}

    for (sid, epoch, _), found in trials._record_view(record, run_id).findings.items():
        ident = (sid, epoch)
        if (found.verdict == trials.CITATION_OMISSION and trials._omission_confirmed(facts[ident], found.reasons)
                and not trials._omission_confirmed(strict[ident], found.reasons)):
            units.setdefault(found.unit_id, set()).update(
                kinds(ident, [trials._sweep_token(r) for r in found.reasons]))
            outputs.add(ident)
    named = {ident: kinds(ident, f.omitted["case_file"]) for ident, f in facts.items()
             if f.code_found_tokens != strict[ident].code_found_tokens}
    corrected = more.readings_of(exact, record, run_id)
    settled, fixed = registered[trials.REVIEW_SETTLED], corrected[trials.REVIEW_SETTLED]
    moved = [sid for sid, passed in settled.pass_k.items() if passed != fixed.pass_k[sid]]
    if any(fixed.pass_k[sid] for sid in moved):
        raise Refused("a case would move from fail to pass without the shortened identifiers; no figure is given")
    return {
        "findings": len(units), "outputs": len(outputs), "cases_to_fail": len(moved),
        "citation_outputs": len(named), "citation_cases": len({sid for sid, _ in named}),
        "findings_by_kind": {k: sum(k in held for held in units.values()) for k in SHORT_KINDS},
        "citation_outputs_by_kind": {k: sum(k in held for held in named.values()) for k in SHORT_KINDS},
        "figures": more.both_ways(
            registered, corrected, still=(trials.ROUTE_BLIND, more.BEFORE_D_R9), fm008=True,
            means=(trials.FABRICATION, h3.FAITHFULNESS)) if units else None,
        "citation_pass": {key: rr.citation_rows(r[trials.ROUTE_BLIND], None) for key, r in (
            ("registered", registered), ("corrected", corrected))} if named else None,
    }, corrected


# --- 9. Amounts within their stated precision ------------------------------------------------------

def amount_reading(entry: Mapping[str, Any]) -> str | None:
    """"exact" (within 1 dollar of its target), "within" (off, and within its stated precision),
    "beyond" (off, and not within it), or None for an amount the extractor could not test."""
    if entry.get("kind") == "amount" and entry.get("reason") == WITHIN:  # tested, a bare number too
        return "within"
    if not _states_figure(entry):
        return None
    target = entry.get("expected")
    if target is not None:
        targets = target if isinstance(target, (list, tuple)) else [target]
        return "exact" if any(narrative._near(float(entry["value"]), float(t)) for t in targets) else "beyond"
    if entry.get("verdict") == "FM-001":
        return "beyond"
    return "exact" if entry.get("verdict") == "ok" or entry.get("fits") else None


def _ink(text: str) -> str:
    """The text as the extractor reads it, without its spaces. Splitting a narrative into sentences
    drops spaces only, so the sentences' ink joined is the narrative's."""
    return fold_dashes(nfkc_spaced(text)).replace(" ", "")


def sentence_number(told: str, entry: Mapping[str, Any]) -> int:
    """The number the review page gives the sentence in which one extracted statement starts."""
    read = fold_dashes(nfkc_spaced(told))
    ends = list(itertools.accumulate(len(_ink(s)) for s in rs.narrative_sentences(told)))
    start = int(entry["start"])
    if read[start:int(entry["end"])] != entry["text"] or not ends or ends[-1] != len(_ink(told)):
        raise Refused("an amount does not sit where the extractor read it, so its sentence is not known")
    return bisect.bisect_right(ends, len(read[:start].replace(" ", ""))) + 1


def _wrong_sentences(row: Mapping[str, Any]) -> dict[int, set[str]]:
    """Sentence number to error types of one narrative ruled wrong."""
    numbers, types = (str(row.get(k) or "").split(rs.RECORD_LIST_SEP) for k in ("sentence", "reason"))
    if len(numbers) != len(types) or not all(n.strip().isdigit() for n in numbers):
        raise Refused("the sentence numbers and error types do not pair on a narrative ruled wrong")
    out: dict[int, set[str]] = {}
    for n, kind in zip(numbers, types):
        out.setdefault(int(n), set()).add(kind)
    return out


def precision_counts(log: Any, record: Any, run_id: str) -> tuple[dict[str, int], set[tuple[str, int]]]:
    """Count 9 of one worker log, and the outputs whose narrative is touched."""
    _, facts = trials._collect(log.samples, rr.K)
    rows = {r["unit_id"]: r for r in record.rows}
    wrong, asked, tested, touched, narratives, outputs = (set() for _ in range(6))
    for m in record.members:
        uid = m["unit_id"]
        if m["run_id"] != run_id or m["member_kind"] != "narrative" or rows[uid]["verdict"] != trials.WRONG:
            continue
        wrong.add(uid)
        ident = (str(m["sample_id"]), int(m["epoch"]))
        f, faults = facts[ident], _wrong_sentences(rows[uid])
        read: dict[int, list[str]] = {}
        if any("amount" in kinds for kinds in faults.values()) and (parsed := parsed_reply(f.sample)) is not None:
            told = str(parsed.get("narrative") or "")
            if max(faults) > len(rs.narrative_sentences(told)):
                raise Refused("a ruling names a sentence its narrative does not hold")
            for entry in f.extractions:
                if (how := amount_reading(entry)) is not None:
                    read.setdefault(n := sentence_number(told, entry), []).append(how)
                    if entry.get("kind") == "amount":  # a band beside an amount in words tests no amount
                        tested.add((uid, n))
        mine = set()
        for n, kinds in faults.items():
            if "amount" not in kinds:
                continue
            asked.add((uid, n))
            if kinds == {"amount"} and set(read.get(n, ())) - {"exact"} == {"within"}:
                mine.add(n)
        touched |= {(uid, n) for n in mine}
        if mine == set(faults):
            narratives.add(uid)
            outputs.add(ident)
    return {"narratives_wrong": len(wrong), "amount_sentences": len(asked), "sentences": len(touched),
            "narratives": len(narratives), "outputs": len(outputs), "undecided_sentences": len(asked - tested)}, outputs


def read_as_none_wrong(record: Any, run_id: str, outputs: Iterable[tuple[str, int]]) -> Any:
    """A copy of the record in which the narratives of these outputs of one run read none_wrong. Each
    gets a row of its own, since a narrative that other outputs share keeps its ruling there."""
    outputs, rows = set(outputs), {r["unit_id"]: r for r in record.rows}
    members, added = [], []
    for m in record.members:
        ident = (str(m["sample_id"]), int(m["epoch"]))
        if m["run_id"] == run_id and m["member_kind"] == "narrative" and ident in outputs:
            uid = f"{m['unit_id']} read as none_wrong {len(added) + 1}"
            added.append({**rows[m["unit_id"]], "unit_id": uid, "verdict": "none_wrong", "sentence": "", "reason": ""})
            m = {**m, "unit_id": uid}
        members.append(m)
    out = copy.copy(record)
    for name, value in (("members", tuple(members)), ("rows", (*record.rows, *added))):
        object.__setattr__(out, name, value)  # the record of review_freeze.py is a frozen dataclass
    return out


def rulings_block(workers: Sequence[Any], record: Any, run_ids: Mapping[str, str | None],
                  gates: Mapping[str, str | None], amended: bool = False) -> dict[str, Any]:
    """Counts 7 to 9 on one record (the frozen one, or the amended one)."""
    out: dict[str, Any] = {"amended": amended, "workers": {}}
    reports: dict[str, dict[str, Any]] = {"registered": {}, "short_address": {}, "precision": {}}
    for w in workers:
        rid = str(run_ids[w.label])
        registered = more.readings_of(w.log, record, rid)
        short, strict = short_address_counts(w.log, record, rid, registered)
        near, outputs = precision_counts(w.log, record, rid)
        lenient = more.readings_of(w.log, read_as_none_wrong(record, rid, outputs), rid)
        for name, readings in (("registered", registered), ("short_address", strict), ("precision", lenient)):
            reports[name][w.label] = readings
        out["workers"][w.label] = {
            "off_contract": consistency_counts(w.log, record, rid), "short_address": short,
            "precision": {**near, "figures": more.both_ways(
                registered, lenient, still=(trials.ROUTE_BLIND, trials.FABRICATION, h3.FAITHFULNESS), fm008=True,
                means=(trials.CORRECTNESS, trials.FABRICATION, h3.FAITHFULNESS)) if outputs else None}}
    found = {"short_address": any(w["short_address"]["findings"] for w in out["workers"].values()),
             "precision": any(w["precision"]["narratives"] for w in out["workers"].values())}
    return {**out, **_settled_readings(workers, reports, found, gates, amended)}


def _settled_readings(workers: Sequence[Any], reports: Mapping[str, Mapping[str, Any]], found: Mapping[str, bool],
                      gates: Mapping[str, str | None], amended: bool) -> dict[str, Any]:
    """H1 and H3 on the review-settled reading, as registered and for each limit that was found."""
    out = {}
    for name, readings in reports.items():
        settled, audit = ({label: r[kind] for label, r in readings.items()}
                          for kind in (trials.REVIEW_SETTLED, trials.AUDIT_ADJUSTED))
        out[name] = _h_reading(workers, settled, audit, gates, h3.REVIEW_SETTLED, corrected=name != "registered",
                               amended=amended) if found.get(name, any(found.values())) else None
    return out


def more_block(workers: Sequence[Any], record: Any, run_ids: Mapping[str, str | None],
               gates: Mapping[str, str | None], amended: bool = False) -> dict[str, Any]:
    """Counts 10 to 15 (scripts/disclosure_more.py) on one record."""
    out: dict[str, Any] = {"amended": amended, "workers": {}}
    reports: dict[str, dict[str, Any]] = {"registered": {}, "band_label": {}}
    for w in workers:
        out["workers"][w.label], registered, fixed = more.worker_counts(w.log, record, str(run_ids[w.label]))
        reports["registered"][w.label], reports["band_label"][w.label] = registered, fixed
    found = {"band_label": any(w["band_label"]["right_read_as_wrong"] for w in out["workers"].values())}
    return {**out, **_settled_readings(workers, reports, found, gates, amended)}


# --- The checks, in order --------------------------------------------------------------------------

def _ready(args: argparse.Namespace) -> None:
    """The refusals that need no input file."""
    gap = clean_code.gap()
    if gap:
        raise Refused(gap)
    if args.json_out and Path(args.json_out).exists():
        raise Refused(f"the JSON file {Path(args.json_out).name} exists already; the counts are written once. Give a "
                      f"new name")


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
    records = {"": (checks.record, False), "_amended": (None if amendment is None else amendment["record"], True)}
    blocks = {name + end: None if record is None else block(workers, record, checks.run_ids, gates, amended)
              for name, block in (("correctness", correctness_block), ("rulings", rulings_block), ("more", more_block))
              for end, (record, amended) in records.items()}
    blinding = more.blinding_counts(workers, checks.record, checks.run_ids,
                                    args.blind_check_dir) if args.blind_check_dir else None
    return {"status": STATUS, "split": split, "rehearsal": split != rr.EVAL_SPLIT, "workers": counts, **blocks,
            "blinding": blinding}


# --- Text ------------------------------------------------------------------------------------------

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
        for a, exact in (three.get("saturation_exact") or {}).items():
            said = ("within one standard error", "not within one standard error")
            t3 += (f"; {h3.ANCHOR_LABELS[a]}, Opus 5.5 minus Sonnet 5.5: {said[not exact]} by the exact rule, "
                   f"registered as {said[exact]}")
    return t1, t3


def _correctness_lines(block: Mapping[str, Any], names: Mapping[str, str], title: str) -> list[str]:
    out = [title]
    for label, w in block["workers"].items():
        out.append(f"  {names[label]}: outputs affected {w['outputs_affected']} ({w['affected_with_a_removed_code']} "
                   f"with a removed code), out of {w['outputs_that_keep_a_code']} that keep a correctness code")
        for subset, row in w["subsets"].items():
            out.append(f"    {subset}: registered {mean_text(row['registered'])}; corrected "
                       f"{mean_text(row['corrected'])}; outputs affected {row['outputs_affected']}")
        record = w["review_settled"]
        out.append(f"    {_reading_name(block)}: correctness differs from section 6 on {record['outputs_affected']} "
                   f"outputs")
        for subset, row in record["subsets"].items() if record["outputs_affected"] else ():
            out.append(f"      {subset}: registered {mean_text(row['registered'])}; as section 6 asks "
                       f"{mean_text(row['corrected'])}; outputs {row['outputs_affected']}")
    of = "amended " if block["amended"] else ""
    out += _hypothesis_lines(f"the {of}audit-adjusted reading", block["registered"], block["corrected"])
    if any(w["review_settled"]["outputs_affected"] for w in block["workers"].values()):
        out += _hypothesis_lines(f"the {_reading_name(block)}", block["review_settled"]["registered"],
                                 block["review_settled"]["corrected"], "as section 6 asks")
    return out


def _reading_name(block: Mapping[str, Any]) -> str:
    """The review-settled figures in words: only those of the frozen record are the score of record."""
    return "amended review-settled reading" if block["amended"] else "score of record"


def _hypothesis_lines(where: str, registered: Mapping[str, Any], corrected: Mapping[str, Any],
                      words: str = "corrected") -> list[str]:
    """H1 and H3 as the registered code gives them on one reading, and corrected beside it."""
    return [f"  {name} {text}: {_reading_text(reading)[i]}" for i, name in enumerate(("H1", "H3"))
            for text, reading in ((f"on {where}, registered", registered), (f"beside {where}, {words}", corrected))]


def _consistency_text(block: Mapping[str, Any], corrected: bool) -> list[str]:
    figures = rr.load_report_figures()
    out = [f"  {line}" for line in figures.consistency_lines(block, rr._sub)]
    if corrected:  # the first line says "from the log alone"
        out[0] = ("    Sample Consistency (a sensitivity check: off-contract values ruled correct are read in the "
                  "contract form):")
    for subset, row in block["subsets"].items():
        n = row["modal_correct"] + row["modal_wrong"]
        out.append(f"      {rr._sub(subset)}: modal answer correct {row['modal_correct']} of {n} "
                   f"({row['accuracy']:.4f})")
    return out + [f"      {line}" for line in figures.h4_lines({"": block})]


def _rulings_lines(block: Mapping[str, Any], names: Mapping[str, str], title: str) -> list[str]:
    out = [title]
    for label, w in block["workers"].items():
        off, short, near = w["off_contract"], w["short_address"], w["precision"]
        out.append(f"  {names[label]}: off-contract values: {off['outputs']} outputs whose only fault in the Sample "
                   f"Consistency reading is an off-contract value ruled correct ({off['outputs_rewritten']} outputs "
                   f"read in the contract form); {off['cases_changed']} cases whose modal answer, agreement or FM-007 "
                   f"changes")
        for name, words in (("registered", "registered, from the log alone, so the same on every record"),
                            ("corrected", "corrected with the review verdicts")) if off["registered"] else ():
            out += [f"    {words}:", *_consistency_text(off[name], name == "corrected")]
        out.append(f"  {names[label]}: shortened identifiers: {short['findings']} citation_omission findings on "
                   f"{short['outputs']} outputs pass only because a shortened identifier fits one name in the case "
                   f"file ({_kinds(short['findings_by_kind'])}); without that rule {short['cases_to_fail']} cases move "
                   f"from pass to fail; citation-pass^4 counts such a name as an omission on "
                   f"{short['citation_outputs']} outputs of {short['citation_cases']} cases "
                   f"({_kinds(short['citation_outputs_by_kind'])})")
        out += more.figure_lines(short["figures"], block["amended"])
        out += pair_lines("citation-pass^4", short["citation_pass"], rate_text)
        out.append(f"  {names[label]}: stated precision: {near['sentences']} of {near['amount_sentences']} amount-type "
                   f"wrong sentences are touched, {near['undecided_sentences']} hold no amount code could test; "
                   f"{near['narratives']} of {near['narratives_wrong']} narratives ruled wrong are touched, on "
                   f"{near['outputs']} outputs")
        out += more.figure_lines(near["figures"], block["amended"])
    return out + _limit_lines(block, {"short_address": "shortened identifiers", "precision": "stated precision"})


def _kinds(held: Mapping[str, int]) -> str:
    return ", ".join(f"{kind} {n}" for kind, n in held.items())


def _limit_lines(block: Mapping[str, Any], limits: Mapping[str, str]) -> list[str]:
    """H1 and H3 on the review-settled reading for each limit that was found."""
    return [line for key, words in limits.items() if block[key] for line in _hypothesis_lines(
        f"the {_reading_name(block)}, {words}", block["registered"], block[key])]


def _more_lines(block: Mapping[str, Any], names: Mapping[str, str], title: str) -> list[str]:
    return [title, *more.lines(block["workers"], names, block["amended"]),
            *_limit_lines(block, {"band_label": "band labels"})]


def table_cells(payload: Mapping[str, Any], label: str) -> dict[str, str]:
    """One worker's cells of the run record table, keyed as ROWS."""
    w, c = payload["workers"][label], payload["correctness"]["workers"][label]
    every, r = c["subsets"][rr.ALL], payload["rulings"]["workers"][label]
    off, short, near = r["off_contract"], r["short_address"], r["precision"]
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
        "score_of_record": f"{c['review_settled']['outputs_affected']} outputs",
        "off_contract": (f"{off['outputs']} outputs; {off['cases_changed']} cases whose modal answer, agreement or "
                         f"FM-007 changes"),
        "short_address": (f"{short['findings']} findings, {short['cases_to_fail']} cases from pass to fail; "
                          f"citation-pass^4: {short['citation_outputs']} outputs of {short['citation_cases']} cases"),
        "precision": (f"{near['sentences']} sentences, {near['narratives']} narratives; "
                      f"{near['undecided_sentences']} sentences the rule cannot decide"),
        **more.cells(payload["more"]["workers"][label]),
    }


def format_counts(payload: Mapping[str, Any]) -> str:
    names = {label: w["name"] for label, w in payload["workers"].items()}
    out = [f"== Counts promised in DEVIATIONS.md, 2026-12-26 and 2026-12-27: {payload['status']} =="]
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
    out.append("")
    out += _rulings_lines(payload["rulings"], names,
                          "Limits that rest on the rulings, on the frozen record. The registered figures stay official "
                          "(decision D-R29):")
    if payload["rulings_amended"] is not None:
        out.append("")
        out += _rulings_lines(payload["rulings_amended"], names,
                              f"Limits that rest on the rulings, on the amended record ({rr.AMENDED_LABEL}):")
    out.append("")
    out += _more_lines(payload["more"], names,
                       "Further limits, on the frozen record. The registered figures stay official (decision D-R29):")
    if payload["more_amended"] is not None:
        out.append("")
        out += _more_lines(payload["more_amended"], names,
                           f"Further limits, on the amended record ({rr.AMENDED_LABEL}):")
    if payload["blinding"] is not None:
        out += ["", more.blinding_line(payload["blinding"])]
    return "\n".join(out)


# --- CLI -------------------------------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    p = rr.parser()
    p.description = "The counts promised in DEVIATIONS.md, 2026-12-26 and 2026-12-27 (no model call)."
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        _ready(args)
        payload = build(args)
        text = format_counts(payload)
        if args.json_out:
            body = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
            try:
                aq.gc.write_new_file(Path(args.json_out), body.encode("utf-8"))  # whole or not at all, never over a file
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
