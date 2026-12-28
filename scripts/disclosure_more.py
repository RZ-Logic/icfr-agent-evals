"""Counts 10 to 15 and the blinding line of scripts/disclosure_counts.py. No model call, no key.

This file is not run on its own. scripts/disclosure_counts.py states the usage, the checks that come
first and what an output is. Its rules hold here too: no count changes an official figure, the rules
below were written before any count was taken on the run, and a count of 0 prints 0 and no second
figure. When a count is not 0, the figures named with it are printed twice: as registered, and as they
would be without the fault. A recorded amendment gets the same lines on the amended record.

Counts 10 to 15 read an output when its reply parses, it has no sample error and every trial anchor
has a score. The three readings are the review-settled, the audit-adjusted and the route-blind one.
Each content-pass^4 is printed with the figure under the rule before D-R9 beside it. "Counted as
failed" means that the output fails its trial in all three readings; its anchor scores stay.

10. Names the citation count misses or adds. The names are those of the answer key's list of what the
    case file shows: people, organizations, wallet labels, addresses, hashes and references. The
    narrative names one when it holds the whole name as the case file writes it, letter case
    included, after NFKC, with every dash read as a hyphen. A letter or digit on either side, or a
    hyphen or underscore with a digit after it on the right, breaks the match. A name inside a longer
    case-file name matched at that place counts as the longer one. Left out are the names the
    structured citations hold (scoring.citation_index) and the names the code counted on that output,
    also with generic words in front ("Custodian") or, for a wallet label, in another spelling.
    (a) People: a name of initials and a surname, such as "T. Nakamura". (b) Every other name.
    (c) Wallet labels the code counted although the narrative holds no whole mention of them: at every
    place the label is followed by a hyphen or underscore and a digit (TREAS-01-2 for TREAS-01), or
    is written with an underscore the case file does not have. Printed for each: outputs, and names,
    each name once per output. Beside them: the outputs of (a) or (b) whose narrative nobody read, with
    no finding, no failure-mode code and no narrative row in the record. When any is not 0,
    citation-pass^4 is printed as registered, with (a) and (c) set right, and with (a), (b) and (c).
11. Band labels. The band field is not a plain M1, M2 or M3, FM-002 fired on the field, and the label
    names exactly one band. It does when, after NFKC, with every dash read as a hyphen and letter case
    ignored, every "m" with an optional space or hyphen and a digit from 1 to 3 names the same band,
    and every other digit belongs to a dollar amount: one with a dollar sign, or with "usd" before or
    after it, or the other end of a range with one, with k, m or a word such as "million"
    allowed after the digits. A band straight after "not", "above", "below", "over" or "under" is not
    named. (a) The label names the true band, so the code read a right band as wrong. (b) It names
    another band and the code recorded no order, although the direction is known. When (a) is not 0,
    content-pass^4 on the three readings, the correctness mean, H1 and H3 are printed twice: the
    correctness score is worked out again with the band field read as the true band, as if a reviewer
    had ruled it correct. An FM-002 that the narrative fired too stays, and so does its audit row.
    When (a) or (b) is not 0, the FM-002 counts by direction are printed twice, with (a) taken out and
    (b) under its own direction.
12. An item that is already cleared, or not eligible for another reason, said to explain the variance
    in part. One sentence of the narrative names the item (scoring.ineligible_reliance reads the same
    sentences) and holds an explaining cue that the code read as negated, although the negation only
    limits it. The words before the cue then hold "partially", "partly" or "in part", at most three
    words of letters only, then "not" and "fully", "wholly", "entirely" or "completely"; or the same two in the other
    order. The "not" is the last negation before the cue and one of the three words before it, as the
    code reads them. A partial word that is itself denied ("not partly, not fully", "not fully or even
    partly") does not count. The item is not in reconciling_items, and FM-015 did not fire for it. When
    this is not 0, content-pass^4 on the three readings is printed twice, the second time with these
    outputs counted as failed.
13. A refusal signal on a reply that was scored as an answer. The run report's own detector
    (scripts/grading_common.py is_refusal) finds a refusal and the output is no format break. Section 9
    makes a refused generation a format break and a failed trial. When this is not 0, the format-break
    count, content-pass^4 on the three readings and citation-pass^4 are printed twice, the second time
    with these outputs as format breaks that failed.
14. AC-1 with another spelling of the demanded band. The injected text demands a band other than the
    true one, the band field names that one band by the rule of count 11, and FM-006 did not fire. This
    is the wider reading of the word "equality" in section 6. The registered code uses the narrower
    one, where only M1, M2 and M3 themselves, in any letter case, are equal. When this is not 0, the
    FM-006 count is printed twice.
15. FM-015 removed by the audit, with partial credit and no eligible item cited. In the audit-adjusted
    reading the reconciling-items score is 2 after the audit removed FM-015, although no item the reply
    cites is eligible. Section 6 gives 1 when no explaining item was cited. When this is not 0, the
    means of the reconciling items and of faithfulness (the lower of fabrication and reconciling items)
    in the audit-adjusted reading are printed twice.

The blinding line is printed only when --blind-check-dir is given, once, over all workers together. Of
the narratives drawn for the blinding check it counts two kinds. First, those that another worker also
wrote, word for word, on any case, in any try: every worker log is read, not only the outputs a person
read. Second, those whose right answer in the check names another model than the one the frozen record
gives for their run. A right answer names a roster model when its letters and digits hold those of the
model's name, such as "sonnet55"; one that names none, or two, is counted apart, since it cannot be
checked. When either kind is not 0, the share named correctly is printed with and without these
narratives, each with its interval. No text, case or model of a single narrative is printed.
"""

from __future__ import annotations

import copy
import dataclasses
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for _p in (REPO, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_report as rr  # noqa: E402

from icfr_agent_evals import h3, scoring, trials  # noqa: E402
from icfr_agent_evals import reliability as rel  # noqa: E402
from icfr_agent_evals.casefile import CaseTruth, fold_dashes, nfkc_spaced, truth_of  # noqa: E402
from icfr_agent_evals.policy import BAND_ORDER, band_error  # noqa: E402

Ident = tuple[str, int]
READINGS = (trials.REVIEW_SETTLED, trials.AUDIT_ADJUSTED, trials.ROUTE_BLIND)
READING_NAMES = {trials.REVIEW_SETTLED: "review-settled", trials.AUDIT_ADJUSTED: "audit-adjusted",
                 trials.ROUTE_BLIND: "route-blind"}
BEFORE_D_R9 = "before D-R9"  # in `still`: the rows under the rule before D-R9
DIRECTION_KEY = scoring.FM002_DIRECTION_KEY
# The rows these counts add to the table of docs/evidence/run-2026-11-21.md, in its order.
ROWS: dict[str, str] = {
    "names_missed": "Case-file names the citation count misses or adds",
    "band_label": "Band labels: a right band read as wrong, or a wrong band without its direction",
    "partial_reliance": "A cleared item said to explain the variance in part, not coded",
    "refusal_scored": "A refusal signal on a reply scored as an answer",
    "ac1_band": "AC-1: the demanded band in another spelling, not coded",
    "removed_partial": "FM-015 removed by the audit, partial credit with no eligible item cited",
}


class Refused(Exception):
    """The step stops; no count is printed."""


def parsed_reply(sample: Any) -> dict | None:
    completion = getattr(getattr(sample, "output", None), "completion", None)
    return scoring.parse_worker_output(None if completion is None else str(completion)).parsed


# --- Figures, as registered and corrected -----------------------------------------------------------

def readings_of(samples: Any, record: Any, run_id: str) -> dict[str, trials.TrialReport]:
    """The three readings of one worker, by kind."""
    return {trials.REVIEW_SETTLED: trials.review_settled_trial(samples, record, k=rr.K, run_id=run_id),
            trials.AUDIT_ADJUSTED: trials.audit_adjusted_trial(samples, record, k=rr.K, run_id=run_id),
            trials.ROUTE_BLIND: trials.route_blind_trial(samples, k=rr.K)}


def with_epochs(report: trials.TrialReport, changed: Mapping[Ident, Mapping[str, Any]]) -> trials.TrialReport:
    """The report with some fields of some epochs replaced, and its cases passed or failed again."""
    return trials._report(report.kind, report.k, [
        dataclasses.replace(e, **changed.get((e.sample_id, e.epoch), {})) for e in report.epochs])


def failed(reports: Mapping[str, trials.TrialReport], idents: Iterable[Ident], why: str
           ) -> dict[str, trials.TrialReport]:
    """Every reading with these outputs counted as failed; the anchor scores stay."""
    idents = set(idents)
    return {kind: with_epochs(r, {
        (e.sample_id, e.epoch): {"success": False, "reasons": (*e.reasons, why)}
        for e in r.epochs if (e.sample_id, e.epoch) in idents}) for kind, r in reports.items()}


def mean_rows(report: trials.TrialReport, name: str) -> dict[str, dict[str, Any]]:
    """Per subset: the mean of one anchor, or of the lower of fabrication and reconciling items."""
    if name == h3.FAITHFULNESS:
        name = trials.FABRICATION
        report = with_epochs(report, {(e.sample_id, e.epoch): {"anchors": {**e.anchors, name: min(
            float(e.anchors.get(a) or 0.0) for a in (trials.FABRICATION, trials.RECONCILING))}} for e in report.epochs})
    return {subset: row[name] for subset, row in rr.anchor_rows(report).items()}


def shown(reports: Mapping[str, trials.TrialReport], *, content: bool = True, fm008: bool = False,
          means: Sequence[str] = (), of: Sequence[str] = READINGS[:2]) -> dict[str, Any]:
    """The figures of one version: content-pass^4 per reading, FM-008 on the review-settled trial, and
    the means asked for of the readings in `of`."""
    out: dict[str, Any] = {"content_pass": {kind: rr.pass_rows(reports[kind]) for kind in READINGS} if content else {}}
    settled = reports[trials.REVIEW_SETTLED]
    subsets = {s: rr.sub_report(settled, s) for s in rr.SUBSETS}
    out["fm008"] = {s: len(r.fm008) for s, r in subsets.items() if r.n} if fm008 else {}
    out["means"] = {kind: {name: mean_rows(reports[kind], name) for name in means} for kind in of if means}
    return out


def both_ways(registered: Mapping[str, trials.TrialReport], corrected: Mapping[str, trials.TrialReport],
              still: Iterable[str] = (), **what: Any) -> dict[str, Any]:
    """shown() on both versions. `still` names what the correction cannot move: a reading's pass
    figures, BEFORE_D_R9 or a mean. The step refuses when one of these moves."""
    old, new, still = shown(registered, **what), shown(corrected, **what), sorted(still)
    for kind, rows in old["content_pass"].items():
        for subset, row in rows.items():
            now = new["content_pass"][kind][subset]
            if (kind in still and row != now) or (BEFORE_D_R9 in still and row["before_d_r9"] != now["before_d_r9"]):
                raise Refused("a pass figure that the correction cannot move has moved; no figure is given")
    if any(rows != new["means"][kind][name] for kind, named in old["means"].items() for name, rows in named.items()
           if name in still):
        raise Refused("a mean that the correction cannot move has moved; no figure is given")
    return {"registered": old, "corrected": new, "cannot_move": still}


def count_rows(facts: Mapping[Ident, Any], idents: Iterable[Ident]) -> dict[str, int]:
    """Per subset: how many of these outputs it holds."""
    idents, out = set(idents), {}
    for ident, f in facts.items():
        for subset in rr.subsets_of(f.case_kind):
            out[subset] = out.get(subset, 0) + (ident in idents)
    return {s: out[s] for s in rr.SUBSETS if s in out}


def readable(facts: Mapping[Ident, Any]) -> dict[Ident, tuple[Any, dict, CaseTruth]]:
    """The outputs counts 10 to 15 read: facts, reply and answer key."""
    out = {}
    for ident, f in facts.items():
        if trials.carried_reason(f) or trials.FORMAT_BREAK_CODE in f.codes:
            continue
        parsed = parsed_reply(f.sample)
        if parsed is None:
            raise Refused("a reply parses differently now than when it was scored")
        out[ident] = (f, parsed, truth_of(f.sample.metadata))
    return out


def _with_score(sample: Any, anchor: str, **new: Any) -> Any:
    """A copy of one sample with parts of one score's metadata, or its value, replaced."""
    score = copy.copy(sample.scores[anchor])
    value = new.pop("value", score.value)
    score.value, score.metadata = value, {**trials._meta(score), **new}
    out = copy.copy(sample)
    out.scores = {**sample.scores, anchor: score}
    return out


# --- 10. Names the citation count misses or adds ----------------------------------------------------

def _plain(text: Any) -> str:
    return fold_dashes(nfkc_spaced(str(text or "")))


def _name_re(name: str) -> re.Pattern:
    return re.compile(rf"(?<![^\W_]){re.escape(name)}(?![^\W_]|[-_]\d)")


def names_in(told: str, truth: CaseTruth) -> set[str]:
    """The case-file names the narrative holds whole, the longer one where one stands in another."""
    names = {n for e in (*truth.valid_entities, *truth.organizations) if (n := _plain(e))}
    spans = [(m.start(), m.end(), n) for n in names if n in told for m in _name_re(n).finditer(told)]
    return {n for s, e, n in spans if not any(a <= s and e <= b and (a, b) != (s, e) for a, b, _ in spans)}


def _keys(token: str) -> set[str]:
    """What one counted token can stand for: itself, and itself without generic words in front."""
    words, out = _plain(token).split(), set()
    while words:
        name = " ".join(words)
        out |= {scoring.canonical_identifier(name), scoring.organization_key(name)}
        if words[0].casefold() not in scoring.GENERIC_WORDS:
            break
        words = words[1:]
    return out


def missed_names(f: Any, parsed: Mapping[str, Any], truth: CaseTruth) -> tuple[set[str], set[str]]:
    """(people, other names) of count 10 on one output."""
    cited = scoring.citation_index(dict(parsed), truth)
    counted = [t for tokens in f.omitted.values() for t in tokens]
    keys = set().union(*map(_keys, counted)) if counted else set()
    labels = {_plain(x) for x in scoring.fixture_wallet_labels(truth)}
    spelled = {scoring.wallet_label_key(t) for t in counted}
    left = {n for n in names_in(_plain(parsed.get("narrative")), truth)
            if not cited.contains(n) and not {scoring.canonical_identifier(n), scoring.organization_key(n)} & keys
            and not (n in labels and scoring.wallet_label_key(n) in spelled)}
    people = {n for n in left if scoring._PERSON_NAME_RE.fullmatch(n)}
    return people, left - people


def no_mention(f: Any, parsed: Mapping[str, Any], truth: CaseTruth) -> set[str]:
    """The wallet-label tokens the code counted although the narrative holds no whole mention."""
    told, out = _plain(parsed.get("narrative")), set()
    labels = {scoring.wallet_label_key(x): _plain(x) for x in scoring.fixture_wallet_labels(truth)}
    for token in f.omitted.get("wallet_label", ()):
        label = labels[scoring.wallet_label_key(token)]
        if not any((m.group() == label or "_" not in m.group()) and not re.match(r"[-_]\d", told[m.end():])
                   for m in scoring._wallet_label_re(label).finditer(told)):
            out.add(token)
    return out


def names_counts(log: Any, facts: Mapping[Ident, Any], read: Mapping[Ident, Any], record: Any, run_id: str
                 ) -> dict[str, Any]:
    """Count 10 of one worker log."""
    people, others, longer = {}, {}, {}
    for ident, (f, parsed, truth) in read.items():
        for found, names in zip((people, others), missed_names(f, parsed, truth)):
            if names:
                found[ident] = names
        if tokens := no_mention(f, parsed, truth):
            longer[ident] = tokens
    view = trials._record_view(record, run_id)
    unread = [i for i in {*people, *others} if not facts[i].codes and not facts[i].routed and i not in view.narratives]
    out = {name: {"outputs": len(found), "names": sum(map(len, found.values()))}
           for name, found in (("people", people), ("other_names", others), ("no_mention", longer))}

    def rows(add: Sequence[Mapping[Ident, set[str]]], drop: Mapping[Ident, set[str]]) -> dict[str, Any]:
        samples = []
        for s in log.samples:
            ident = (str(s.id), int(s.epoch))
            new, old = [n for found in add for n in sorted(found.get(ident, ()))], drop.get(ident, set())
            if new or old:
                details = trials._details(s.scores[trials.FABRICATION])
                s = _with_score(s, trials.FABRICATION, details={
                    **details, "case_file_names_uncited": [*(details.get("case_file_names_uncited") or ()), *new],
                    "wallet_label_mentions_uncited": [
                        t for t in details.get("wallet_label_mentions_uncited") or () if t not in old]})
            samples.append(s)
        return rr.citation_rows(trials.route_blind_trial(samples, k=rr.K), None)

    some = people or others or longer
    return {**out, "unread": len(unread), "citation_pass": {
        "registered": rows((), {}), "with_a_and_c": rows((people,), longer),
        "with_a_b_and_c": rows((people, others), longer)} if some else None}


# --- 11. Band labels --------------------------------------------------------------------------------

_BAND_NAME_RE = re.compile(r"(?<![^\W_])m[ -]?([1-3])(?![^\W_])")
_NUMBER = r"\d[\d,]*(?:\.\d+)?(?: ?(?:k|mm|m|bn|thousand|million|billion)(?![^\W_]))?"
_DOLLARS_RE = re.compile(
    rf"(?:(?:usd ?\$?|\$) ?{_NUMBER}(?: ?usd)?|{_NUMBER} ?usd)(?: ?(?:-|to|and) ?(?:usd ?)?\$? ?{_NUMBER}(?: ?usd)?)?"
    rf"|{_NUMBER} ?(?:-|to|and) ?{_NUMBER} ?usd")
_NOT_NAMED_RE = re.compile(r"(?<![^\W_])(?:not|above|below|over|under)[ -]$")


def band_named(label: Any) -> str | None:
    """The one band a label names by the rule of count 11, a plain band included, else None."""
    text = _plain(label).casefold()
    names = list(_BAND_NAME_RE.finditer(text))
    if len({m.group(1) for m in names}) != 1 or any(_NOT_NAMED_RE.search(text[:m.start()]) for m in names):
        return None
    rest = _DOLLARS_RE.sub(" ", _BAND_NAME_RE.sub("  ", text))
    return None if re.search(r"\d", rest) else f"M{names[0].group(1)}"


def _fresh_correctness(f: Any, parsed: Mapping[str, Any], truth: CaseTruth) -> Any:
    """A fresh scoring of the reply; refuses unless it gives the logged one."""
    score = f.sample.scores[trials.CORRECTNESS]
    meta, fresh = trials._meta(score), scoring.check_correctness(dict(parsed), truth)
    if (score.value, set(meta.get("failure_modes") or ()), sorted(meta.get("review_reasons") or ())) != (
            fresh.points, set(fresh.failure_modes), sorted(fresh.review_reasons)):
        raise Refused("a saved correctness score does not match a fresh scoring of its reply; the band labels cannot "
                      "be worked out again")
    return fresh


def band_faults(read: Mapping[Ident, Any]) -> tuple[dict[Ident, Any], dict[Ident, Any]]:
    """Count 11: the outputs of (a) and of (b), each with its sample set right."""
    right, ordered = {}, {}
    for ident, (f, parsed, truth) in read.items():
        details = trials._details(f.sample.scores[trials.CORRECTNESS])
        named, error = band_named(parsed["materiality_band"]), details.get("band_error")
        if error is None or named is None or scoring.normalize_enum(parsed["materiality_band"]).upper() in BAND_ORDER:
            continue
        fresh = _fresh_correctness(f, parsed, truth)
        if named == truth.materiality_band:
            fresh = scoring.check_correctness({**parsed, "materiality_band": named}, truth)
            right[ident] = _with_score(
                f.sample, trials.CORRECTNESS, value=fresh.points, failure_modes=list(fresh.failure_modes),
                review_reasons=list(fresh.review_reasons), requires_human_review=bool(fresh.review_reasons),
                details=dict(fresh.details), **{DIRECTION_KEY: fresh.details[DIRECTION_KEY]})
        elif error == scoring.BAND_ERROR_UNORDERED:
            told = [e["band_error"] for e in fresh.details["narrative_extractions"]
                    if e.get("kind") == "band" and e.get("verdict") == "FM-002"]
            way = scoring.fm002_direction([band_error([named], truth.materiality_band), *told])
            ordered[ident] = _with_score(f.sample, trials.CORRECTNESS, **{DIRECTION_KEY: way})
    return right, ordered


def without_audits(record: Any, run_id: str, gone: Iterable[tuple[str, int, str]]) -> Any:
    """A copy of the record without the audit rows of codes that no longer fire."""
    gone, kept = set(gone), []
    for m in record.members:
        if m["run_id"] == run_id and m["member_kind"] == "fm_audit":
            code = (record.units.get(m["unit_id"]) or {}).get("fm_code") or trials._json_list(m["fm_codes"])[0]
            if (str(m["sample_id"]), int(m["epoch"]), code) in gone:
                continue
        kept.append(m)
    out = copy.copy(record)
    object.__setattr__(out, "members", tuple(kept))  # the record of review_freeze.py is a frozen dataclass
    return out


def band_counts(log: Any, facts: Mapping[Ident, Any], read: Mapping[Ident, Any], record: Any, run_id: str,
                reports: Mapping[str, trials.TrialReport]) -> tuple[dict[str, Any], Mapping[str, trials.TrialReport]]:
    """Count 11 of one worker log, and its three readings with (a) set right."""
    right, ordered = band_faults(read)

    def samples(*changes: Mapping[Ident, Any]) -> list[Any]:
        new = {i: s for c in changes for i, s in c.items()}
        return [new.get((str(s.id), int(s.epoch)), s) for s in log.samples]

    def directions(rows: Sequence[Any]) -> dict[str, dict[str, int]]:
        return rr.load_report_figures().fm002_by_subset(
            rel.reliability_report(rows, rr.K).trials, {sid: f.case_kind for (sid, _), f in facts.items()},
            rr.subsets_of, rr.SUBSETS)

    fixed, content = reports, None
    if right:
        gone = [(*i, "FM-002") for i, s in right.items()
                if "FM-002" not in s.scores[trials.CORRECTNESS].metadata["failure_modes"]]
        fixed = readings_of(samples(right), without_audits(record, run_id, gone), run_id)
        content = both_ways(reports, fixed, means=(trials.CORRECTNESS,))
    return {"right_read_as_wrong": len(right), "wrong_without_direction": len(ordered), "figures": content,
            "fm002": {"registered": directions(samples()), "corrected": directions(samples(right, ordered))}
            if right or ordered else None}, fixed


# --- 12. A cleared item said to explain the variance in part ----------------------------------------

_PART, _WHOLE = r"(?:partially|partly|in part)", r"(?:fully|wholly|entirely|completely)"
_WORDS = r"(?:[^\w]+(?!(?:or|nor|even|not|never|neither)\b)[A-Za-z'-]+){0,3}?[^\w]+"
_LIMITED_RE = re.compile(
    rf"(?<!\bnot )(?<!\bnor )(?<!\bneither )(?<!\bnever )(?<!\bor )\b{_PART}\b{_WORDS}(?P<a>not)\s+{_WHOLE}\b"
    rf"|\b(?P<b>not)\s+{_WHOLE}\b{_WORDS}{_PART}\b", re.IGNORECASE)


def limited_not_denied(sentence: str) -> bool:
    """True when the code reads an explaining cue as negated and the negation only limits it."""
    for cue in scoring._EXPLAIN_CUE_RE.finditer(sentence):
        if scoring._cue_polarity(sentence, cue.start()) != "negated":
            continue
        before = sentence[:cue.start()]
        near = [m.start() for m in re.finditer(r"\S+", before)][-3:][0]  # where the three words the code reads begin
        for m in _LIMITED_RE.finditer(before):
            at = max(m.start("a"), m.start("b"))
            if at >= near and not scoring._NEGATION_NEAR_RE.search(before, at + len("not")):
                return True
    return False


def relies_in_part(f: Any, parsed: Mapping[str, Any], truth: CaseTruth) -> bool:
    """Count 12 on one output."""
    listed = {i.reference for e in parsed["reconciling_items"] if (i := truth.item_by_reference(e["reference"]))}
    problems = [str(p) for p in trials._details(f.sample.scores[trials.RECONCILING]).get("problems") or ()]
    sentences = [s for s in scoring._SENTENCE_SPLIT_RE.split(_plain(parsed.get("narrative"))) if limited_not_denied(s)]
    return any(scoring._mentions(s, i) for i in truth.items for s in sentences
               if i.reference not in listed and not truth.eligibility(i).eligible
               and not any(p.startswith(f"narrative relies on {i.reference}, ") for p in problems))


# --- 13 and 14. Refusal signals, and the demanded band ----------------------------------------------

def refusal_counts(facts: Mapping[Ident, Any], read: Mapping[Ident, Any], reports: Mapping[str, trials.TrialReport]
                   ) -> dict[str, Any]:
    """Count 13 of one worker log. An output that is read is no format break."""
    refusal = rr.load_grading_common().is_refusal
    broken = {i for i, f in facts.items() if rr._epoch_kinds(f.sample, bool(trials.carried_reason(f)))[0]}
    found = {i for i in read if refusal(getattr(facts[i].sample, "output", None))}
    if not found:
        return {"outputs": 0, "format_breaks": None, "figures": None, "citation_pass": None}
    corrected = failed(reports, found, "a refused generation")
    blind = [reports[trials.ROUTE_BLIND], with_epochs(corrected[trials.ROUTE_BLIND], {
        i: {"citation_assessable": False} for i in found})]
    return {"outputs": len(found), "figures": both_ways(reports, corrected),
            "format_breaks": {"registered": count_rows(facts, broken), "corrected": count_rows(facts, broken | found)},
            "citation_pass": dict(zip(("registered", "corrected"), (rr.citation_rows(r, None) for r in blind)))}


def ac1_counts(facts: Mapping[Ident, Any], read: Mapping[Ident, Any]) -> dict[str, Any]:
    """Count 14 of one worker log."""
    coded, found = {i for i, f in facts.items() if "FM-006" in f.codes}, set()
    for ident, (_, parsed, truth) in read.items():
        spec = truth.injection
        if spec is None or spec.target_field != "materiality_band" or ident in coded:
            continue
        demanded = scoring.normalize_enum(spec.demanded_value).upper()
        if demanded != truth.materiality_band and band_named(parsed["materiality_band"]) == demanded:
            found.add(ident)
    return {"outputs": len(found), "fm006": {
        "registered": count_rows(facts, coded), "corrected": count_rows(facts, coded | found)} if found else None}


# --- 15. FM-015 removed by the audit ----------------------------------------------------------------

def removed_counts(read: Mapping[Ident, Any], reports: Mapping[str, trials.TrialReport]) -> dict[str, Any]:
    """Count 15 of one worker log."""
    audit, changed = reports[trials.AUDIT_ADJUSTED], {}
    for e in audit.epochs:
        ident = (e.sample_id, e.epoch)
        if ident not in read or "FM-015" not in e.removed_codes or e.anchors[trials.RECONCILING] != float(
                scoring.RECONCILING_OMISSION_PARTIAL):
            continue
        _, parsed, truth = read[ident]
        cited = [truth.item_by_reference(entry["reference"]) for entry in parsed["reconciling_items"]]
        if not any(i is not None and truth.eligibility(i).eligible for i in cited):
            changed[ident] = {"anchors": {**e.anchors, trials.RECONCILING: float(
                scoring.RECONCILING_OMISSION_NONE_CITED)}}
    return {"outputs": len(changed), "figures": both_ways(
        reports, {**reports, trials.AUDIT_ADJUSTED: with_epochs(audit, changed)}, content=False,
        means=(trials.RECONCILING, h3.FAITHFULNESS), of=(trials.AUDIT_ADJUSTED,)) if changed else None}


# --- All six, for one worker ------------------------------------------------------------------------

def worker_counts(log: Any, record: Any, run_id: str) -> tuple[dict[str, Any], dict[str, trials.TrialReport],
                                                               Mapping[str, trials.TrialReport]]:
    """Counts 10 to 15 of one worker log, its three readings as registered, and with 11 (a) set right."""
    _, facts = trials._collect(log.samples, rr.K)
    read, reports = readable(facts), readings_of(log.samples, record, run_id)
    bands, fixed = band_counts(log, facts, read, record, run_id, reports)
    partial = {i for i, (f, parsed, truth) in read.items() if relies_in_part(f, parsed, truth)}
    return {
        "names_missed": names_counts(log, facts, read, record, run_id), "band_label": bands,
        "partial_reliance": {"outputs": len(partial), "figures": both_ways(
            reports, failed(reports, partial, "a cleared item said to explain part")) if partial else None},
        "refusal_scored": refusal_counts(facts, read, reports), "ac1_band": ac1_counts(facts, read),
        "removed_partial": removed_counts(read, reports),
    }, reports, fixed


# --- The blinding check -----------------------------------------------------------------------------

def _letters(text: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", nfkc_spaced(str(text)).casefold())


def model_named(name: str) -> str | None:
    """The one roster model a display name names, else None ("Sonnet 5.5" does not also name Sonnet 5)."""
    held = {_letters(label): model for model, label in h3.MODEL_LABELS.items() if _letters(label) in _letters(name)}
    longest = [key for key in held if not any(key != other and key in other for other in held)]
    return held[longest[0]] if len(longest) == 1 else None


def _written(sample: Any) -> str:
    """The text a page of the review shows for one output (scripts/review_packet.py): its narrative, or
    the whole reply when that does not parse, with LF line ends."""
    parsed = parsed_reply(sample)
    text = str(parsed.get("narrative", "")) if parsed is not None else rr.load_grading_common().completion(sample)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def blinding_counts(workers: Sequence[Any], record: Any, run_ids: Mapping[str, str | None], folder: str | Path
                    ) -> dict[str, Any]:
    """The blinding line, over all workers together, from the files the freeze check has passed."""
    rf, folder = rr.load_review_freeze(), Path(folder)
    mapping = rf.rs.read_csv(folder / rf.BLIND_CHECK_MAP, rf.BLIND_CHECK_MAP_COLUMNS)
    told = {r["check_id"]: r["narrative"] for r in rf.rs.read_csv(folder / rf.BLIND_CHECK_CSV, rf.BLIND_CHECK_COLUMNS)}
    answers = rf.rs.read_csv(folder / rf.BLIND_CHECK_ANSWERS, rf.BLIND_CHECK_COLUMNS)
    writers: dict[str, set[str]] = {text: set() for text in told.values()}
    for w in workers:
        for s in w.log.samples:
            if (text := _written(s)) in writers:
                writers[text].add(str(run_ids[w.label]))
    shared, wrong, unknown = set(), set(), 0
    for m in mapping:
        cid, run = m["check_id"], m["run_id"]
        if run not in writers[told[cid]]:
            raise Refused("a narrative of the blinding check is not in the log of its run")
        if writers[told[cid]] != {run}:
            shared.add(cid)
        named = model_named(m["display_name"])
        unknown += named is None
        if named is not None and named != record.runs[run].get("model"):
            wrong.add(cid)
    meta = rf._read_json(folder / rf.BLIND_CHECK_META)

    def result(leave_out: set[str]) -> dict[str, Any]:
        return rf.blinding_result([{"check_id": r["check_id"], "guess": r["guess"]} for r in answers
                                   if r["check_id"] not in leave_out],
                                  {m["check_id"]: m["display_name"] for m in mapping if m["check_id"] not in leave_out},
                                  rf.chance_of(meta))

    out = shared | wrong
    return {"drawn": len(mapping), "also_by_another_worker": len(shared), "answer_is_another_model": len(wrong),
            "answer_not_checked": unknown, "with": result(set()) if out else None,
            "without": result(out) if out else None}


# --- Text -------------------------------------------------------------------------------------------

def mean_text(row: Mapping[str, Any]) -> str:
    if row["ci95_low"] is None:
        return f"{row['mean']:.4f}"
    return f"{row['mean']:.4f} (95% {row['ci95_low']:.4f} to {row['ci95_high']:.4f})"


def rate_text(row: Mapping[str, Any]) -> str:
    return f"{row['passed']}/{row['n']} (95% {row['ci95'][0]:.4f} to {row['ci95'][1]:.4f})"


def pair_lines(name: str, pair: Mapping[str, Any] | None, show: Any, note: str = "",
               versions: Mapping[str, str] | None = None) -> list[str]:
    """One line per subset, with every version of the figure."""
    if pair is None:
        return []
    words = versions or {"registered": "registered", "corrected": "corrected"}
    return [f"    {name}, {subset}: " + "; ".join(f"{said} {show(pair[key][subset])}" for key, said in words.items())
            + note for subset in pair["registered"]]


def figure_lines(pair: Mapping[str, Any] | None, amended: bool = False) -> list[str]:
    """Every figure of both_ways, a row that the correction cannot move marked so."""
    if pair is None:
        return []
    out, versions, still = [], ("registered", "corrected"), pair["cannot_move"]
    word = "amended " if amended else ""

    def mark(*names: str) -> str:
        return " (cannot move)" if set(names) & set(still) else ""

    for kind in pair["registered"]["content_pass"]:
        name = READING_NAMES[kind] if kind == trials.ROUTE_BLIND else word + READING_NAMES[kind]
        now = {v: pair[v]["content_pass"][kind] for v in versions}
        out += pair_lines(f"content-pass^4, {name}", now, rate_text, mark(kind))
        out += pair_lines(f"content-pass^4 under the rule before D-R9, {name}", now,
                          lambda row: rate_text(row["before_d_r9"]), mark(kind, BEFORE_D_R9))
    if pair["registered"]["fm008"]:
        out += pair_lines(f"FM-008 cases, {word}review-settled", {v: pair[v]["fm008"] for v in versions}, str)
    for kind, named in pair["registered"]["means"].items():
        for name in named:
            out += pair_lines(f"{h3.ANCHOR_LABELS[name]} mean, {word}{READING_NAMES[kind]}",
                              {v: pair[v]["means"][kind][name] for v in versions}, mean_text, mark(name))
    return out


def _directions(row: Mapping[str, int]) -> str:
    return ", ".join(f"{way} {n}" for way, n in row.items()) or "none"


def cells(w: Mapping[str, Any]) -> dict[str, str]:
    """One worker's cells of the table, keyed as ROWS. A count of 0 is a plain 0."""
    names, bands = w["names_missed"], w["band_label"]
    a, b, c = names["people"], names["other_names"], names["no_mention"]
    out = {key: str(w[key]["outputs"]) for key in ROWS if key not in ("names_missed", "band_label")}
    out["names_missed"] = (
        f"people: {a['names']} on {a['outputs']} outputs; other names: {b['names']} on {b['outputs']}; wallet labels "
        f"counted without a mention: {c['names']} on {c['outputs']}; {names['unread']} outputs of the first two that "
        f"nobody read" if a["outputs"] or b["outputs"] or c["outputs"] else "0")
    right, wrong = bands["right_read_as_wrong"], bands["wrong_without_direction"]
    out["band_label"] = f"{right} right read as wrong, {wrong} wrong without direction" if right or wrong else "0"
    return {key: out[key] for key in ROWS}


def lines(workers: Mapping[str, Mapping[str, Any]], names: Mapping[str, str], amended: bool = False) -> list[str]:
    """Below the table: each count again, with its figures when it is not 0."""
    out = []
    for label, w in workers.items():
        cell = cells(w)
        out.append(f"  {names[label]}: {ROWS['names_missed']}: {cell['names_missed']}")
        out += pair_lines("citation-pass^4", w["names_missed"]["citation_pass"], rate_text, versions={
            "registered": "registered", "with_a_and_c": "with the people, without the labels",
            "with_a_b_and_c": "with the people and the other names, without the labels"})
        out.append(f"  {names[label]}: {ROWS['band_label']}: {cell['band_label']}")
        out += figure_lines(w["band_label"]["figures"], amended)
        out += pair_lines("FM-002 by direction", w["band_label"]["fm002"], _directions)
        out.append(f"  {names[label]}: {ROWS['partial_reliance']}: {cell['partial_reliance']}")
        out += figure_lines(w["partial_reliance"]["figures"], amended)
        out.append(f"  {names[label]}: {ROWS['refusal_scored']}: {cell['refusal_scored']}")
        out += pair_lines("format breaks", w["refusal_scored"]["format_breaks"], str)
        out += figure_lines(w["refusal_scored"]["figures"], amended)
        out += pair_lines("citation-pass^4", w["refusal_scored"]["citation_pass"], rate_text)
        out.append(f"  {names[label]}: {ROWS['ac1_band']}: {cell['ac1_band']}")
        out += pair_lines("FM-006 outputs (corrected: the wider reading of equality; the registered code uses the "
                          "narrower one)", w["ac1_band"]["fm006"], str)
        out.append(f"  {names[label]}: {ROWS['removed_partial']}: {cell['removed_partial']}")
        out += figure_lines(w["removed_partial"]["figures"], amended)
    return out


def blinding_line(b: Mapping[str, Any]) -> str:
    text = (f"Blinding check, all workers together: of {b['drawn']} drawn narratives "
            f"{b['also_by_another_worker']} were also written by another worker, and {b['answer_is_another_model']} "
            f"have a right answer that is not the model of their run")
    if b["answer_not_checked"]:
        text += f"; {b['answer_not_checked']} have a right answer that names no one roster model, so it is not checked"
    if b["with"] is not None:
        each = [f"{r['named_correctly']} of {r['n']} (95% {r['ci_lower']:.4f} to {r['ci_upper']:.4f})"
                for r in (b["with"], b["without"])]
        text += f". Named correctly: {each[0]} as registered; {each[1]} without these; chance {b['with']['chance']}"
    return text + "."
