"""The run report of an evaluation run, from its logs and frozen records. NO API key, no model call.

Usage:
  python scripts/run_report.py --worker LABEL=PATH [--worker LABEL=PATH ...] --template PATH
         [--packet-dir D [--manifest M] [--freeze-commit SHA]]
         [--second-look-dir D2 [--second-look-manifest M2] [--second-look-commit SHA] [--blind-check-dir D3]]
         [--first-archive URL] [--first-archive-date YYYY-MM-DD]
         [--second-archive URL] [--second-archive-date YYYY-MM-DD]
         [--repo .] [--max-tokens-pin N] [--json out.json]

Pre-registration section 8 (Metrics and reporting commitments, Review record and freeze,
Second look on review verdicts, The run report) and section 2 (H3), built as tooling item
(1) of the section 13 row on tooling built after the tag (decision D-R19, 2026-11-14).
The lines by category, single tries, missing outputs, warnings, source and error type come from
scripts/registered_lines.py (decision D-R29).

Logs. A worker log and the template baseline log are read on the evaluation split only
when the header task_args hold allow_evaluation_split exactly True and the header metadata
names the evaluation split (scripts/review_packet.py log_split). A set of dev-split logs is
read as a rehearsal and every heading says so. Logs on different splits are refused. Every
log must be a successful whole run (regression.refuse_partial_run) whose every sample holds
epochs 1 to 4 (k = 4 asserted), and the logs must carry one Task version and dataset
content. Every worker log passes roster.check_run_config at epochs 4 (contract C2), with no
expected sample count: that count check counts only epochs without a sample error, and an
errored epoch is a failed trial here, never a refusal (section 6). The template baseline
log is out of that check, as in scripts/pilot_report.py. Two worker logs of one model are
refused.

Order of checks (section 8: "No review-settled or audit-adjusted figure of a
pre-registered evaluation run or tagged release run is computed or read until its second
look is done and frozen by a second manifest commit"):
  1. the first record against its manifest and freeze commit, the path
     scripts/pilot_report.py load_review_record takes (review_freeze check_record_files,
     pilot_report freeze_commit_gaps, running_package_gap and package_code_gaps), plus:
     the record names every worker log by eval id, each log hashes to the SHA-256 the
     record holds for it, the record names no run whose log is not given, and an
     evaluation-split run is recorded as one;
  2. the second-look freeze (review_freeze check_second_look_freeze).
If a check fails, or no second look is given, the review-settled and audit-adjusted
figures are withheld, the report says why, and it never computes them. On the evaluation
split it then prints and writes the reasons only: no figure, no count and nothing else read
from a log, in the text and the JSON alike, because the author rules on the judge queue
without seeing any result (decision D-R29); a gap names a worker log by its place in the
--worker list. A dev rehearsal prints the figures that read the log alone: the route-blind
upper bound, the code-only extractor health figure with the routed-epoch rate and findings
per routed epoch, citation-pass^4 with its counts, the format-break and errored-epoch counts,
the code-caught FM counts and each model's routing rate. With both checks passing it prints,
per worker and subset, every item of the section 8 run report list this repository can
compute, each review-settled and audit-adjusted figure labeled with the worker's
second-look gate result (confirmed, review not confirmed, or second look empty, never
confirmed), the template baseline as a reference row (its review-settled and
audit-adjusted figures too when the record names its run; when it does not and its log
routes, the row says it is not review-settled), each log's header revision commit beside
the manifest's run commit, and H3 (icfr_agent_evals/h3.py) on the review-settled,
audit-adjusted and before-D-R9 readings with the second-look gate per worker. It also prints
Sample Consistency with FM-007, citation-pass^4 beside H3, the H1, H2 and H4 verdicts, the
labeling kappa with the name the labeled subset earns, and, when an amendment is recorded, the
amended figures beside the frozen ones (scripts/report_figures.py; a recorded amendment that
fails a check is refused). A dev rehearsal prints Sample Consistency and an H4 line marked as a
rehearsal. On the evaluation split a missing archive URL or date prints an INCOMPLETE heading,
and so does a frozen record that does not name the template run (decision D-R20: the template
baseline goes in the review packet); the exit code is unchanged. An item the repository cannot
compute yet, or a section 8 primary outcome this report does not print, is listed as not
available, with the reason. Beside the second look, H1 and H3 the report names the two known
limits of the review (DEVIATIONS.md, 2026-12-26), and beside H1 how many more outputs scored 0
would put each anchor's mean below the threshold.

Before any figure of the evaluation split. With both checks passing, main() asks two more
things before a figure is computed (refuse_before_figures): the scripts and the package are
those of the last commit of the repository this script sits in (scripts/clean_code.py), and
the author's rulings on the judge queue are committed for this run (decision D-R29: the
author rules without seeing any result). A withheld report needs neither: it prints no figure
and no count.

The JSON file. --json never writes over a file: one that is already there is refused before a
log is read. The last line printed is then the SHA-256 of the JSON written.

Decision D-R20 (2026-11-15). An errored epoch is a format break (FM-000): it counts in the
FM counts by code and subset and in the format-break rate, with the count of errored epochs
printed beside FM-000 (a sample error rather than a parse failure), and it scores 0 on
every anchor in every mean (icfr_agent_evals/reliability.py adds the code, trials.py the
zeros). A whole-narrative wrong on it counts as review-found, as on a parse-failure FM-000
epoch. An unscored epoch with no sample error stays a failed trial and is counted on its
own. Beside each run's review-settled and audit-adjusted figures the report prints the
section 8 sensitivity row that drops the epochs whose unsettleable route the settlement
table files as an extractor or an answer-key defect, per subset, in all three readings
(review-settled, audit-adjusted and route-blind), with the samples scored on fewer than 4
epochs and the samples that left the row; it is never the score of record. A carried
epoch (errored or unscored) is never dropped: it stays a failed trial in the row.

Each worker row states the reasoning mode sent, read from the recorded model-call request
of every evaluated-model ModelEvent (section 5), never from the run config; a worker log
whose events record more than one mode is refused. An evaluation-split log that does not
hold the 200 cases of section 4 (146 synthetic, 30 edge, 24 adversarial) is refused, and so is
one whose adversarial cases do not hold one category each, the same on every try, with four
cases in each of the six categories.

A frozen record that passes both checks but does not cover a worker log
(trials.RecordError) is refused, every gap counted.

Exit codes:
  0  report printed (the withheld path included)
  3  refused: a recorded amendment that is incomplete or fails a check, a missing or
     unreadable log, an evaluation-split log without the unlock, an evaluation-split log
     that does not hold the 200 cases of section 4 or four cases of each adversarial
     category, a worker log whose model events record
     more than one reasoning mode, logs on different splits, a log that is not a whole
     successful run at k = 4, a worker log off the section 5 run configuration, logs whose
     Task version or dataset content differ, two worker logs of one model, a template log
     that is not the template baseline (or a worker log that is), a record that passes
     both checks but does not cover a worker log, on the evaluation split with both checks
     passing a judge queue that is not recorded or code that is not committed, a --json file
     that is already there or cannot be written, a help request, or any argument error
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from icfr_agent_evals import h3
from icfr_agent_evals import reliability as rel
from icfr_agent_evals import review_schema as rs
from icfr_agent_evals import roster
from icfr_agent_evals import settlement
from icfr_agent_evals import trials
from icfr_agent_evals.reliability import GateError

EXIT_OK, EXIT_REFUSED = 0, 3
SCRIPTS_DIR = Path(__file__).resolve().parent
PILOT_REPORT_SCRIPT = SCRIPTS_DIR / "pilot_report.py"
REPORT_FIGURES_SCRIPT = SCRIPTS_DIR / "report_figures.py"
GRADING_COMMON_SCRIPT = SCRIPTS_DIR / "grading_common.py"
REGISTERED_LINES_SCRIPT = SCRIPTS_DIR / "registered_lines.py"
REVIEW_AMEND_SCRIPT = SCRIPTS_DIR / "review_amend.py"
JUDGE_QUEUE_SCRIPT = SCRIPTS_DIR / "judge_queue.py"
CLEAN_CODE_SCRIPT = SCRIPTS_DIR / "clean_code.py"
K = rel.PREREGISTERED_K
EVAL_SPLIT, DEV_SPLIT = "eval", "dev"
ALL = "all"
SYNTHETIC, EDGE, ADVERSARIAL, POOLED = "synthetic", "edge", "adversarial", "difficulty_bearing"
SUBSETS: tuple[str, ...] = (ALL, SYNTHETIC, EDGE, ADVERSARIAL, POOLED)
SUBSET_NOTES = {POOLED: "the 54-case labeled subset, edge plus adversarial"}
ROUTE_CLASSES: tuple[str, ...] = ("narrative_sweep", "code_review")
FIGURE_NAMES: dict[str, str] = {
    trials.REVIEW_SETTLED: "review-settled", trials.AUDIT_ADJUSTED: "audit-adjusted",
    trials.ROUTE_BLIND: "route-blind", trials.CODE_ONLY: "code-only",
}
FIGURE_ROLES: dict[str, str] = {
    trials.REVIEW_SETTLED: "the score of record (decision D-A)",
    trials.AUDIT_ADJUSTED: "a sensitivity figure, never the score of record",
    trials.ROUTE_BLIND: "an upper bound on the review-settled figure, not a capability result",
    trials.CODE_ONLY: "extractor health, not a capability result and never a score",
}
RECORD_KINDS: tuple[str, ...] = (trials.REVIEW_SETTLED, trials.AUDIT_ADJUSTED)
LOG_KINDS: tuple[str, ...] = (trials.ROUTE_BLIND, trials.CODE_ONLY)
# The three readings section 6 names, in the order the sensitivity row prints them.
SENSITIVITY_KINDS: tuple[str, ...] = (*RECORD_KINDS, trials.ROUTE_BLIND)
WITHHELD = ("withheld: no review-settled or audit-adjusted figure is computed or read until the first record "
            "and the second look are both frozen and checked (pre-registration section 8)")
WITHHELD_EVAL = ("withheld: on the evaluation split this report prints and writes no figure and no count until the first "
                 "record and the second look are both frozen and checked (pre-registration section 8), because the author "
                 "rules on the judge queue without seeing any result (decision D-R29)")
REHEARSAL = "REHEARSAL on the dev split, not an evaluation run"
LABELING_ITEM = "the labeling kappa, the adjudicated-case count and the name the 54-case labeled subset earns"
CPA_ITEM = "the external CPA/CA baseline (15 cases)"
AMENDED_LABEL = "amended, never the score of record; the frozen figures above stay of record (decision D-M)"
# Section 8 items this report cannot give, each with its reason.
NOT_AVAILABLE: dict[str, str] = {
    "judge-gate results per sub-dimension": (
        "no Phase 1 scorer calls the grader yet, so the logs hold no grader score; the judge-trust statistics "
        "(icfr_agent_evals/judge_trust.py) read calibration and acceptance-look data this report is not given"),
    "route judge exploratory agreement": (
        "the route judge has not run: it runs only after both freezes, through its own package job, and no such "
        "job exists in this repository yet"),
    LABELING_ITEM: (
        "they follow from the committed labeling record, which this report could not read"),
    CPA_ITEM: (
        "the accountants' grades are not in the run logs or the review record; scripts/unseal_report.py --cpa-dir "
        "reports them beside the graders' (decision D-R27)"),
    "Inspect Scout scan results (evaluation awareness, refusals, missing commands) with the scanners' validation accuracy": (
        "no scan result is in the run logs or the review record this report reads; scripts/after_queue.py "
        "score-scanners reports the scans"),
    "disagreement rate and resolution rate": (
        "the disagreement queue is not in the run logs or the review record this report reads"),
}
# The not-available entries the unseal step fills (decision D-R23, unseal step).
JUDGE_FILLS: tuple[str, ...] = ("judge-gate results per sub-dimension", "disagreement rate and resolution rate")
# Unsettleable rows filed as an extractor or an answer-key defect: the epochs the section 8
# sensitivity row drops (decision D-R20; trials.defect_epochs and trials.defect_dropped).
DEFECT_ON_CORRECT: tuple[str, ...] = trials.defect_on_correct()


class Refused(Exception):
    """An input the report must not read; exit 3."""


# --- Sibling scripts, loaded by path ------------------------------------------------------------

def _load_sibling(name: str, path: Path) -> Any:
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


@lru_cache(maxsize=1)
def load_pilot_report() -> Any:
    """scripts/pilot_report.py under a private name: the first-record check path
    (freeze_commit_gaps, running_package_gap, package_code_gaps, load_review_freeze) and
    check_same_content. Its behaviour is not changed; it stays dev-pilot only."""
    return _load_sibling("pilot_report_for_run_report", PILOT_REPORT_SCRIPT)


def load_report_figures() -> Any:
    """scripts/report_figures.py: H1, H2, H4, Sample Consistency, labeling and amendments."""
    return _load_sibling("report_figures_for_run_report", REPORT_FIGURES_SCRIPT)


def load_registered_lines() -> Any:
    """scripts/registered_lines.py: the other report lines the registered text asks for."""
    return _load_sibling("registered_lines_for_run_report", REGISTERED_LINES_SCRIPT)


def load_grading_common() -> Any:
    """scripts/grading_common.py: how a recorded refusal is read (refusal_signal) and an
    output's text. No grading file is opened."""
    return _load_sibling("grading_common", GRADING_COMMON_SCRIPT)


def load_review_amend() -> Any:
    """scripts/review_amend.py: the amendment columns, row checks and amended record."""
    return _load_sibling("review_amend_for_run_report", REVIEW_AMEND_SCRIPT)


def load_judge_queue() -> Any:
    """scripts/judge_queue.py: the check that the queue rulings are committed. Loaded only when
    asked for, because it imports the grading job, which imports this script."""
    return _load_sibling("judge_queue", JUDGE_QUEUE_SCRIPT)


def load_clean_code() -> Any:
    """scripts/clean_code.py: whether the running code is the code of the last commit."""
    return _load_sibling("clean_code", CLEAN_CODE_SCRIPT)


def load_review_freeze() -> Any:
    """scripts/review_freeze.py, as scripts/pilot_report.py loads it (one module for both)."""
    return load_pilot_report().load_review_freeze()


def load_review_packet() -> Any:
    """scripts/review_packet.py, as scripts/review_freeze.py loads it (log_split, carried_reasons)."""
    return load_review_freeze().load_review_packet()


# --- Logs ---------------------------------------------------------------------------------------

def _sha_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


NO_REQUEST = "no model-call request recorded"
NO_REASONING_FIELD = "no reasoning_effort or thinking field sent"


def _cj(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def request_mode(request: Any) -> str:
    """The reasoning mode one model-call request records as sent: the effort field
    (output_config.effort, as the Anthropic provider sends reasoning_effort, or a
    reasoning_effort or reasoning field) and every thinking field, as canonical JSON."""
    if not isinstance(request, Mapping):
        return NO_REQUEST
    parts: list[str] = []
    out_config = request.get("output_config")
    if isinstance(out_config, Mapping) and "effort" in out_config:
        parts.append(f"output_config.effort={_cj(out_config['effort'])}")
    for key in sorted(request):
        if key in ("reasoning_effort", "reasoning") or "thinking" in str(key):
            parts.append(f"{key}={_cj(request[key])}")
    return ", ".join(parts) if parts else NO_REASONING_FIELD


def reasoning_modes_sent(log: Any) -> list[str]:
    """The distinct reasoning modes the evaluated model's ModelEvents record as sent (role
    None, the events roster.check_run_config reads), each read from the event's recorded
    model-call request, never from the run config (section 5: "Every reported row states
    the reasoning_effort and thinking fields actually sent, read from the logged
    model-call request, not from the run config")."""
    modes: set[str] = set()
    for sample in getattr(log, "samples", None) or ():
        for event in getattr(sample, "events", None) or ():
            if getattr(event, "event", None) != "model" or getattr(event, "role", None) is not None:
                continue
            modes.add(request_mode(getattr(getattr(event, "call", None), "request", None)))
    return sorted(modes)


def reasoning_mode(log: Any, name: str = "worker") -> str:
    """The one reasoning mode a worker log's evaluated-model events record as sent
    (reasoning_modes_sent). Refused when the events disagree: one run sends one mode."""
    modes = reasoning_modes_sent(log)
    if not modes:
        return "no model call of the evaluated model recorded"
    if len(modes) > 1:
        raise Refused(f"worker log {name}: its model events record {len(modes)} different reasoning modes as sent "
                      f"({'; '.join(modes[:4])}); one run sends one mode (pre-registration section 5)")
    return modes[0]


def check_log(log: Any, role: str, name: str, max_tokens_pin: int | None = None) -> tuple[str, dict | None]:
    """Refuse a log the report must not read; return (its split, the run-config summary
    or None for the template)."""
    rp = load_review_packet()
    if getattr(log, "status", None) != "success":
        raise Refused(f"{role} log {name} status is {getattr(log, 'status', None)!r}, not 'success'")
    if getattr(log, "samples", None) is None:
        raise Refused(f"{role} log {name} has no samples; read it with header_only=False")
    try:
        split = rp.log_split(log, name)
        if split == EVAL_SPLIT:  # section 4: 200 cases, 146 synthetic, 30 edge, 24 adversarial
            rp.check_eval_composition(log, name)
    except rp.Refused as e:
        raise Refused(f"{role} log: {e}") from e
    from icfr_agent_evals.regression import refuse_partial_run

    try:
        refuse_partial_run(log)
    except GateError as e:
        raise Refused(f"{role} log {name}: {e}") from e
    ran = int(getattr(log.eval.config, "epochs", None) or 1)
    declared = (log.eval.task_args or {}).get("epochs")
    if ran != K or (declared is not None and int(declared) != ran):
        raise Refused(f"{role} log {name} ran epochs {ran} (task argument {declared}); the report asserts k = {K}")
    epochs_of: dict[str, list[int]] = defaultdict(list)
    for s in log.samples:
        epochs_of[str(s.id)].append(int(s.epoch))
    for sid, eps in sorted(epochs_of.items()):
        if sorted(eps) != list(range(1, K + 1)):
            raise Refused(f"{role} log {name} sample {sid} holds epochs {sorted(eps)}, not 1 to {K}")
    if split == EVAL_SPLIT:
        gap = load_registered_lines().category_gap(s for s in log.samples if _kind_of_sample(s) == ADVERSARIAL)
        if gap:
            raise Refused(f"{role} log {name}: {gap}")
    is_template = rel.is_template_baseline_log(log)
    if (role == "template") != is_template:
        raise Refused(f"{role} log {name} runs task {log.eval.task!r}")
    if role == "template":
        return split, None
    try:
        summary = roster.check_run_config(log, expected_samples=None, expected_epochs=K, allow_batch=True,
                                          max_tokens_pin=max_tokens_pin)
    except roster.RunConfigError as e:
        raise Refused(f"{role} log {name}: {e}") from e
    return split, summary


def read_log(path: str, role: str) -> Any:
    if not Path(path).is_file():
        raise Refused(f"{role} log not found: {Path(path).name}")
    from inspect_ai.log import read_eval_log

    try:
        return read_eval_log(str(path))
    except Exception as e:  # an unreadable log must never read as a report
        raise Refused(f"{role} log {Path(path).name} unreadable: {type(e).__name__}") from e


class LogInput:
    """One log the report reads: its label, file, hash, the EvalLog and its checks."""

    def __init__(self, label: str, path: str, log: Any, role: str, sha256: str | None = None):
        self.label, self.path, self.log, self.role = label, str(path), log, role
        self.sha256 = sha256 if sha256 is not None else _sha_file(path)
        self.split = ""
        self.run_config: dict | None = None
        self.reasoning_mode: str | None = None

    @property
    def name(self) -> str:
        return Path(self.path).name

    @property
    def model(self) -> str:
        return str(self.log.eval.model)

    @property
    def eval_id(self) -> str:
        return str(self.log.eval.eval_id)


def check_inputs(workers: Sequence[LogInput], template: LogInput | None,
                 max_tokens_pin: int | None = None) -> tuple[str, dict]:
    """Every log checked (check_log), one split for all, one Task version and dataset
    content (pilot_report check_same_content), one log per worker model. Returns (the
    split, the content fingerprint)."""
    if not workers:
        raise Refused("no --worker given")
    labels = [w.label for w in workers]
    if len(set(labels)) != len(labels):
        raise Refused(f"duplicate worker label(s): {sorted(l for l, n in Counter(labels).items() if n > 1)}")
    for item in (*workers, *([template] if template is not None else [])):
        item.split, item.run_config = check_log(item.log, item.role, item.name, max_tokens_pin)
        if item.role == "worker":
            item.reasoning_mode = reasoning_mode(item.log, item.name)
    splits = {item.split for item in (*workers, *([template] if template is not None else []))}
    if len(splits) > 1:
        raise Refused(f"the logs sit on different splits {sorted(splits)}; one report reads one split, never a mix")
    models = Counter(w.model for w in workers)
    twice = sorted(m for m, n in models.items() if n > 1)
    if twice:
        raise Refused(f"two worker logs of one model: {twice}")
    ids = Counter(item.eval_id for item in (*workers, *([template] if template is not None else [])))
    if any(n > 1 for n in ids.values()):
        raise Refused("two logs share an eval id")
    pr = load_pilot_report()
    content = {w.label: w.log for w in workers}
    if template is not None:
        content["template"] = template.log
    try:
        fingerprint = pr.check_same_content(content)
    except pr.Refused as e:
        raise Refused(str(e)) from e
    return splits.pop(), fingerprint


# --- The two freeze checks ------------------------------------------------------------------------

class Checks:
    """What the two freeze checks found. `passed` only when both checks ran clean."""

    def __init__(self) -> None:
        self.record: Any = None
        self.first_manifest: dict | None = None
        self.first_path: Path | None = None
        self.first_sha256: str | None = None
        self.first_commit: str = ""
        self.first_gaps: list[str] = []
        self.second_manifest: dict | None = None
        self.second_info: dict = {}
        self.second_gaps: list[str] = []
        self.run_ids: dict[str, str | None] = {}
        self.settlement_commit: str = ""

    @property
    def passed(self) -> bool:
        return (self.record is not None and self.first_manifest is not None and self.second_manifest is not None
                and not self.first_gaps and not self.second_gaps)

    def reasons(self) -> list[str]:
        out = [f"first record: {g}" for g in self.first_gaps]
        out += [f"second look: {g}" for g in self.second_gaps]
        return out


def check_first_record(checks: Checks, packet_dir: str | None, *, repo: Path, manifest: str | None,
                       freeze_commit: str | None, workers: Sequence[LogInput], template: LogInput | None,
                       split: str) -> None:
    """The first record and its freeze, the scripts/pilot_report.py load_review_record path
    with this report's repository: check_record_files, freeze_commit_gaps,
    running_package_gap and package_code_gaps; then the logs it names. On the evaluation split a
    --worker label that the record holds for another run, as its id or its label, is a gap; a label
    the record does not know is allowed."""
    if packet_dir is None:
        checks.first_gaps.append("no first review record given (--packet-dir)")
        return
    pr = load_pilot_report()
    rf = load_review_freeze()
    if not Path(packet_dir).is_dir():
        checks.first_gaps.append("the folder given with --packet-dir is not there")
        return
    try:
        record = rf.load_frozen_record(str(packet_dir))
    except rf.Refused as e:
        checks.first_gaps.extend(f"the frozen record cannot be read: {g}" for g in e.gaps)
        record = None
    try:
        man, mbytes, mpath, gaps = rf.check_record_files(str(packet_dir), repo=str(repo), manifest=manifest)
    except rf.Refused as e:
        checks.first_gaps.extend(e.gaps)
        return
    checks.first_manifest, checks.first_path = man, Path(mpath)
    checks.first_sha256 = hashlib.sha256(mbytes).hexdigest()
    more, commit = pr.freeze_commit_gaps(Path(repo), Path(mpath), mbytes, man, freeze_commit)
    checks.first_commit = commit
    gaps = [*gaps, *more, *pr.running_package_gap(Path(repo)),
            *pr.package_code_gaps(Path(repo), str(man.get("run_commit", "")))]
    head = pr._git(Path(repo), "rev-parse", "HEAD")
    checks.settlement_commit = head.stdout.decode("utf-8", errors="replace").strip() if head.returncode == 0 else ""
    if record is not None:
        runs = dict(record.runs or {})
        by_eval = defaultdict(list)
        for rid, info in runs.items():
            by_eval[str((info or {}).get("eval_id"))].append(rid)
        given = set()
        # On the evaluation split a withheld report names no run label, so a gap names a worker
        # log by its place in the --worker list.
        shown = {w.label: (w.label if split != EVAL_SPLIT else str(i)) for i, w in enumerate(workers, start=1)}
        for item in (*workers, *([template] if template is not None else [])):
            who = f"worker log {shown[item.label]}" if item.role == "worker" else "the template log"
            hits = by_eval.get(item.eval_id, [])
            if len(hits) > 1:
                gaps.append(f"the record names {len(hits)} runs with the eval id of {who}")
                continue
            if not hits:
                checks.run_ids[item.label] = None
                if item.role == "worker":
                    gaps.append(f"the record names no run with the eval id of {who}")
                continue
            rid = hits[0]
            given.add(rid)
            checks.run_ids[item.label] = rid
            info = runs[rid] or {}
            others = {name for r, i in runs.items() if r != rid for name in (r, str((i or {}).get("label") or ""))}
            if split == EVAL_SPLIT and item.role == "worker" and item.label in others:
                gaps.append(f"{who} is given under a label that the record holds for another run than {rid}")
            if str(info.get("sha256")) != item.sha256:
                gaps.append(f"{who} does not hash to the SHA-256 the record holds for run {rid}")
            recorded_split = EVAL_SPLIT if info.get("split") == EVAL_SPLIT else DEV_SPLIT
            if recorded_split != split:
                gaps.append(f"the record holds run {rid} on the {recorded_split} split, the logs are on {split}")
            if split == EVAL_SPLIT and info.get("allow_evaluation_split") is not True:
                gaps.append(f"the record does not hold run {rid} as unlocked for the evaluation split")
        for rid in sorted(set(runs) - given):
            gaps.append(f"the record names run {rid}, whose log was not given")
    checks.record = record
    checks.first_gaps.extend(gaps)


def check_second_look(checks: Checks, second_look_dir: str | None, *, repo: Path, manifest: str | None,
                      commit: str | None, blind_check_dir: str | None) -> None:
    """The second-look freeze (review_freeze check_second_look_freeze)."""
    if second_look_dir is None:
        checks.second_gaps.append("no second look given (--second-look-dir)")
        return
    if checks.first_path is None or not checks.first_commit:
        checks.second_gaps.append("the second look cannot be checked without a first manifest frozen in a commit")
        return
    rf = load_review_freeze()
    workers = len(rf.worker_run_ids(checks.record)) if checks.record is not None else None
    man, info, gaps = rf.check_second_look_freeze(
        repo=str(repo), first_manifest_path=checks.first_path, first_freeze_commit=checks.first_commit,
        second_look_dir=second_look_dir, blind_check_dir=blind_check_dir, manifest=manifest, commit=commit,
        worker_runs=workers)
    checks.second_manifest, checks.second_info = man, info
    checks.second_gaps.extend(gaps)


def refuse_before_figures(repo: Path, packet_dir: str, evidence: str | Path | None = None) -> None:
    """What main() asks on the evaluation split once both freeze checks have passed, before any
    figure is computed or any sealed file is touched: the code that runs is committed, and the
    author's rulings on the judge queue are committed, name the run of the frozen record and were
    given on the sealed queue that the committed grading evidence names.
    evidence is the dispositions evidence file (default: the one scripts/judge_queue.py names)."""
    gap = load_clean_code().gap()
    if gap:
        raise Refused(gap)
    jq = load_judge_queue()
    try:
        body, _ = jq.committed_evidence(repo, Path(evidence) if evidence is not None else repo / jq.EVIDENCE_DEFAULT)
    except jq.Refused as e:
        raise Refused(f"the judge queue is not recorded yet: {e}. The author rules on it without seeing any result, so no "
                      "result is printed before that record is committed (decision D-R29)") from None
    run = str(load_review_freeze().load_frozen_record(packet_dir).meta.get("run_id"))
    gaps = jq.other_queue_gaps(repo, body, run=run)
    if gaps:
        raise Refused("the dispositions evidence does not fit this run: " + "; ".join(gaps))


# --- Subsets ------------------------------------------------------------------------------------

def subsets_of(case_kind: str | None) -> tuple[str, ...]:
    """The report subsets a case belongs to: all, then synthetic, or its kind and the
    pooled difficulty-bearing subset."""
    if case_kind == "standard":
        return (ALL, SYNTHETIC)
    if case_kind in (EDGE, ADVERSARIAL):
        return (ALL, case_kind, POOLED)
    return (ALL,)


def _sample_kind(r: Any) -> str | None:
    return next((e.case_kind for e in r.epochs if e.case_kind), None)


def sub_report(report: trials.TrialReport, subset: str) -> trials.TrialReport:
    samples = {sid: r for sid, r in report.samples.items() if subset in subsets_of(_sample_kind(r))}
    return trials.TrialReport(kind=report.kind, k=report.k, samples=samples)


def _rate_row(passed: int, n: int) -> dict[str, Any]:
    lo, hi = trials.clopper_pearson(passed, n)
    return {"passed": passed, "n": n, "rate": passed / n if n else None, "ci95": [lo, hi]}


def _present(rows: Mapping[str, Any]) -> list[str]:
    return [s for s in SUBSETS if s in rows]


def pass_rows(report: trials.TrialReport, label: str | None = None) -> dict[str, dict[str, Any]]:
    """Per subset: content-pass^4 with its Clopper-Pearson interval, and the same figure
    under the rule before D-R9. A review-settled or audit-adjusted row also carries its
    second-look label (section 8: confirmed, review not confirmed or second look empty)."""
    out: dict[str, dict[str, Any]] = {}
    for subset in SUBSETS:
        sub = sub_report(report, subset)
        if not sub.n:
            continue
        old = trials.before_d_r9_figures({report.kind: sub})[report.kind]
        out[subset] = {**_rate_row(sub.passed, sub.n), "before_d_r9": _rate_row(old["passed"], old["n"]),
                       "single_epochs": load_registered_lines().epoch_pass_rows({subset: sub})[subset]}
        if label is not None:
            out[subset]["second_look"] = label
    return out


def defect_rows(report: trials.TrialReport, drop: Mapping[tuple[str, int], Any],
                label: str | None = None) -> dict[str, dict[str, Any]]:
    """Per subset: the section 8 sensitivity row that drops this run's extractor-defect and
    answer-key-defect epochs (decision D-R20; trials.defect_dropped), with its
    Clopper-Pearson interval on the new denominator, the same row under the rule before
    D-R9, the samples scored on fewer than 4 epochs and the samples that left the row. A
    sensitivity row, never the score of record."""
    out: dict[str, dict[str, Any]] = {}
    for subset in SUBSETS:
        sub = sub_report(report, subset)
        if not sub.n:
            continue
        row = trials.defect_dropped(sub, drop)
        out[subset] = {k: row[k] for k in ("passed", "n", "rate", "ci95", "before_d_r9", "dropped_epochs",
                                           "samples_fewer_than_k", "samples_left_row")}
        if label is not None:
            out[subset]["second_look"] = label
    return out


def second_look_label(gate_result: str | None, *, template: bool = False) -> str:
    """The label every review-settled and audit-adjusted figure of a run carries (section 8:
    figures are "published labeled review not confirmed" when the gate fails, and a run with
    no second-look units is "labeled second look empty, never confirmed")."""
    if template:
        return "reference row, never a worker; not second-looked"
    if gate_result == "confirmed":
        return "second look confirmed"
    if gate_result == "review not confirmed":
        return "labeled review not confirmed"
    if gate_result == "second look empty":
        return "labeled second look empty, never confirmed"
    return "no second-look result for this run, never confirmed"


def anchor_rows(report: trials.TrialReport) -> dict[str, dict[str, Any]]:
    """Per subset: trials.anchor_means (mean, SE of per-sample epoch means, normal 95% interval)."""
    out = {}
    for subset in SUBSETS:
        sub = sub_report(report, subset)
        if sub.n:
            out[subset] = trials.anchor_means(sub)
    return out


def citation_rows(route_blind: trials.TrialReport, settled: trials.TrialReport | None) -> dict[str, dict]:
    """Per subset: citation-pass^4 with its interval, the epoch and token counts, and the
    review-found count when the review-settled report is given (it never enters the figure)."""
    out = {}
    for subset in SUBSETS:
        sub = sub_report(route_blind, subset)
        if not sub.n:
            continue
        rs_sub = sub_report(settled, subset) if settled is not None else None
        c = trials.citation_omission_figures(sub, rs_sub)
        out[subset] = {k: c[k] for k in ("passed", "n", "rate", "ci95", "epochs_with_omission", "omitted_tokens",
                                         "p12_tokens", "wallet_label_tokens", "epochs_not_assessable",
                                         "review_found")}
    return out


# --- Log-only figures ------------------------------------------------------------------------------

def _kind_of_sample(sample: Any) -> str | None:
    meta = getattr(sample, "metadata", None) or {}
    truth = meta.get("truth") if isinstance(meta, Mapping) else None
    return str(truth.get("case_kind")) if isinstance(truth, Mapping) and truth.get("case_kind") else None


def _parse_failure(sample: Any) -> bool:
    """A format break the scorers recorded: an FM-000 parse failure on an epoch without a
    sample error."""
    return getattr(sample, "error", None) is None and any(
        (getattr(v, "metadata", None) or {}).get("format_break") for v in (getattr(sample, "scores", None) or {}).values())


def _epoch_kinds(sample: Any, carried: bool) -> tuple[bool, bool, bool]:
    """(format break, errored, unscored) for one epoch. Decision D-R20: an errored epoch is a
    format break (FM-000), counted in the format-break figures beside the parse failures. An
    unscored epoch (a carried epoch with no sample error) is not a format break."""
    errored = getattr(sample, "error", None) is not None
    return errored or _parse_failure(sample), errored, carried and not errored


def share_interval(cases: Iterable[tuple[int, int]]) -> list[float] | None:
    """The normal 95% interval of the mean per-case share, cut off at 0 and 1, from one
    (tries counted, tries) pair per case. The tries of one case are not independent, so the
    standard error is taken over the cases, as trials.anchor_means does. None when every case
    has the same share (no try counted, or every one): the standard error is then 0 and says
    nothing."""
    shares = [x / n for x, n in cases]
    if len(set(shares)) < 2:
        return None
    mean, half = statistics.fmean(shares), 1.96 * statistics.stdev(shares) / math.sqrt(len(shares))
    return [max(0.0, mean - half), min(1.0, mean + half)]


def epoch_counts(log: Any) -> dict[str, dict[str, Any]]:
    """Per subset, from the log alone: epochs, format-break epochs (FM-000: a parse failure
    or, decision D-R20, an errored epoch) with the format-break rate, its interval over the
    per-case shares (share_interval) and the cases with at least one format break with their
    Clopper-Pearson interval over cases, and how many of the format-break epochs are errored
    epochs (a sample error rather than a parse failure), errored epochs,
    unscored epochs (a trial anchor missing or not numeric, no sample error), carried epochs
    (review_packet carried_reasons: a sample error or an unscored trial anchor, a failed
    trial with no finding unit), routed epochs (any section 10(c) route, settleable or not),
    settleable findings, the routing rate (routed epochs over epochs, also the
    extractor-health routed-epoch rate), findings per routed epoch and the code-caught FM
    counts by code, (epoch, code) once each, FM-000 on an errored epoch included."""
    rp = load_review_packet()
    _, facts = trials._collect(log.samples, K)  # the routes grouped exactly as the packet groups them
    out: dict[str, dict[str, Any]] = {}
    breaks: dict[str, dict[str, list[int]]] = {}  # subset -> case -> [format breaks, tries]
    by_ident = {(str(s.id), int(s.epoch)): s for s in log.samples}
    for ident, f in facts.items():
        s = by_ident[ident]
        carried = bool(rp.carried_reasons(s))
        fb, errored, unscored = _epoch_kinds(s, carried)
        for subset in subsets_of(f.case_kind):
            row = out.setdefault(subset, {"epochs": 0, "format_break_epochs": 0, "format_break_errored_epochs": 0,
                                          "errored_epochs": 0, "unscored_epochs": 0, "carried_epochs": 0,
                                          "routed_epochs": 0, "findings": 0, "fm_codes": Counter()})
            row["epochs"] += 1
            row["format_break_epochs"] += fb
            case = breaks.setdefault(subset, {}).setdefault(ident[0], [0, 0])
            case[0] += fb
            case[1] += 1
            row["format_break_errored_epochs"] += fb and errored
            row["errored_epochs"] += errored
            row["unscored_epochs"] += unscored
            row["carried_epochs"] += carried
            row["routed_epochs"] += f.routed
            row["findings"] += len(f.findings)
            row["fm_codes"].update(dict.fromkeys(f.codes, 1))
    for subset, row in out.items():
        cases = list(breaks[subset].values())
        row["format_break_rate"] = row["format_break_epochs"] / row["epochs"] if row["epochs"] else None
        row["format_break_ci95"] = share_interval(cases)
        row["format_break_cases"] = sum(x > 0 for x, _ in cases)
        row["format_break_cases_ci95"] = list(trials.clopper_pearson(row["format_break_cases"], len(cases)))
        row["cases"] = len(cases)
        row["routing_rate"] = row["routed_epochs"] / row["epochs"] if row["epochs"] else None
        row["findings_per_routed_epoch"] = row["findings"] / row["routed_epochs"] if row["routed_epochs"] else None
        row["fm_codes"] = dict(sorted(row["fm_codes"].items()))
    return {s: out[s] for s in SUBSETS if s in out}


def missing_outputs(log: Any) -> dict[str, dict[str, int]]:
    """Per subset: refused and missing outputs beside the format breaks they are scored as."""
    rp, gc = load_review_packet(), load_grading_common()
    return load_registered_lines().missing_rows(
        log.samples or (), format_break_of=lambda s: _epoch_kinds(s, bool(rp.carried_reasons(s)))[0],
        refused_of=lambda s: gc.is_refusal(getattr(s, "output", None)), text_of=gc.completion,
        subsets_for=lambda s: subsets_of(_kind_of_sample(s)), order=SUBSETS)


def log_only_block(item: LogInput) -> tuple[dict[str, Any], dict[str, trials.TrialReport]]:
    """Every figure that reads the log alone (no review record)."""
    res = trials.figures(item.log)
    reports = res["reports"]
    r = rel.report_from_log(item.log, run_config=False)  # the run config is checked in check_log
    payload = {
        "missing_outputs": missing_outputs(item.log), "parameter_warnings": load_registered_lines().parameter_warnings(item.log),
        "figures": {kind: pass_rows(reports[kind]) for kind in LOG_KINDS},
        "citation_pass4": citation_rows(reports[trials.ROUTE_BLIND], None),
        "epochs": epoch_counts(item.log),
        # reliability.fm_counts: FM-000 on an errored epoch included (decision D-R20, evaluate_trial)
        "fm_counts": r.fm_counts, "fm002_by_direction": r.fm002_by_direction,
        "fm002_by_subset": load_report_figures().fm002_by_subset(
            r.trials, {str(s.id): _kind_of_sample(s) for s in item.log.samples}, subsets_of, SUBSETS),
    }
    return payload, reports


# --- Record figures ------------------------------------------------------------------------------

def _member_list(m: Mapping[str, Any], col: str) -> list:
    try:
        value = json.loads(m.get(col) or "[]")
    except (TypeError, ValueError):
        return []
    return value if isinstance(value, list) else []


def _member_epoch(m: Mapping[str, Any]) -> int | None:
    try:
        return int(m.get("epoch"))
    except (TypeError, ValueError):
        return None


def record_tables(record: Any, run_id: str, kinds: Mapping[str, str | None], *,
                  defects: Mapping[tuple[str, int], Sequence[str]],
                  narrative_wrong: Iterable[tuple[str, int]]) -> dict[str, Any]:
    """Per subset, from the frozen record's members of one run: finding counts and finding
    units by route key and route class, the share of findings ruled `correct` (the
    extractor's false-alarm rate) by route key and route class, the verdict distribution by
    route class, unsettleable-route counts by route key and the defect epochs among them,
    narrative members and units by class, whole-narrative `wrong` counts (members and units)
    by class, and the audit verdicts by code. kinds holds every case of the run, so a subset
    in which no review member sits has a table too, with zeros. The share of a route class
    with no finding is None.

    Two counts read the same source as the lines beside them (decision D-R20): the defect
    epochs by route key are `defects` (trials.defect_epochs, the epochs the sensitivity row
    drops), and a narrative member counts as `wrong` only on an epoch in `narrative_wrong`
    (the review-settled epochs whose applied whole-narrative record is `wrong`, the
    review-found count), so an errored FM-000 epoch counts in both and an unscored carried
    epoch, whose narrative record settles nothing, in neither."""
    verdict = {row.get("unit_id", ""): row.get("verdict", "") for row in record.rows or ()}
    members = [m for m in record.members or () if m.get("run_id") == run_id]
    wrong_epochs = set(narrative_wrong)
    out: dict[str, dict[str, Any]] = {}

    def row_for(subset: str) -> dict[str, Any]:
        return out.setdefault(subset, {
            "findings_by_route_key": Counter(), "finding_units_by_route_key": defaultdict(set),
            "findings_by_route_class": Counter(), "finding_units_by_route_class": defaultdict(set),
            "correct_by_route_key": Counter(), "correct_by_route_class": Counter(),
            "verdicts_by_route_class": defaultdict(Counter),
            "unsettleable_by_route_key": Counter(), "defect_epochs_by_route_key": Counter(),
            "narrative_members_by_class": Counter(), "narrative_units_by_class": defaultdict(set),
            "wrong_members_by_class": Counter(), "wrong_units_by_class": defaultdict(set),
            "audit_by_code": defaultdict(Counter),
        })

    for case_kind in kinds.values():
        for subset in subsets_of(case_kind):
            row_for(subset)
    for m in members:
        kind = m.get("member_kind")
        for subset in subsets_of(kinds.get(str(m.get("sample_id")))):
            row = row_for(subset)
            uid, key, cls = m.get("unit_id", ""), m.get("route_key", ""), m.get("route_class", "")
            v = verdict.get(uid, "")
            if kind == "finding":
                row["findings_by_route_key"][key] += 1
                row["finding_units_by_route_key"][key].add(uid)
                row["findings_by_route_class"][cls] += 1
                row["finding_units_by_route_class"][cls].add(uid)
                row["correct_by_route_key"][key] += v == trials.CORRECT
                row["correct_by_route_class"][cls] += v == trials.CORRECT
                row["verdicts_by_route_class"][cls][v or "none"] += 1
            elif kind == "unsettleable":
                row["unsettleable_by_route_key"][key] += 1
            elif kind == "narrative":
                row["narrative_members_by_class"][cls] += 1
                row["narrative_units_by_class"][cls].add(uid)
                if v == trials.WRONG and (str(m.get("sample_id")), _member_epoch(m)) in wrong_epochs:
                    row["wrong_members_by_class"][cls] += 1
                    row["wrong_units_by_class"][cls].add(uid)
            elif kind == "fm_audit":
                codes = [str(c) for c in _member_list(m, "fm_codes")]
                code = (record.units.get(uid) or {}).get("fm_code") or (codes[0] if codes else "")
                row["audit_by_code"][code][v or "none"] += 1
    for (sid, _ep), keys in defects.items():
        for subset in subsets_of(kinds.get(sid)):
            for key in keys:
                row_for(subset)["defect_epochs_by_route_key"][key] += 1

    def finish(row: dict[str, Any]) -> dict[str, Any]:
        share_key = {k: row["correct_by_route_key"][k] / n for k, n in row["findings_by_route_key"].items() if n}
        by_class = row["findings_by_route_class"]
        share_cls = {c: row["correct_by_route_class"][c] / by_class[c] if by_class.get(c) else None
                     for c in (*ROUTE_CLASSES, *by_class)}
        return {
            "findings_by_route_key": dict(sorted(row["findings_by_route_key"].items())),
            "finding_units_by_route_key": {k: len(v) for k, v in sorted(row["finding_units_by_route_key"].items())},
            "findings_by_route_class": {c: row["findings_by_route_class"].get(c, 0) for c in ROUTE_CLASSES},
            "finding_units_by_route_class": {c: len(row["finding_units_by_route_class"].get(c, ()))
                                             for c in ROUTE_CLASSES},
            "share_ruled_correct_by_route_key": dict(sorted(share_key.items())),
            "share_ruled_correct_by_route_class": dict(sorted(share_cls.items())),
            "verdicts_by_route_class": {c: dict(sorted(row["verdicts_by_route_class"].get(c, Counter()).items()))
                                        for c in ROUTE_CLASSES},
            "unsettleable_by_route_key": dict(sorted(row["unsettleable_by_route_key"].items())),
            "defect_epochs_by_route_key": dict(sorted(row["defect_epochs_by_route_key"].items())),
            "narrative_members_by_class": {c: row["narrative_members_by_class"].get(c, 0)
                                           for c in rs.NARRATIVE_CLASSES},
            "narrative_units_by_class": {c: len(row["narrative_units_by_class"].get(c, ()))
                                         for c in rs.NARRATIVE_CLASSES},
            "whole_narrative_wrong_members_by_class": {c: row["wrong_members_by_class"].get(c, 0)
                                                       for c in rs.NARRATIVE_CLASSES},
            "whole_narrative_wrong_units_by_class": {c: len(row["wrong_units_by_class"].get(c, ()))
                                                     for c in rs.NARRATIVE_CLASSES},
            "audit_by_code": {c: dict(sorted(v.items())) for c, v in sorted(row["audit_by_code"].items())},
            "audit_extractor_error": sum(v.get(trials.EXTRACTOR_ERROR, 0) for v in row["audit_by_code"].values()),
        }

    return {s: finish(out[s]) for s in SUBSETS if s in out}


def review_found_rows(settled: trials.TrialReport) -> dict[str, dict[str, Any]]:
    """Per subset: review-found codes, citation omissions and whole-narrative wrong epochs
    on the review-settled trial, counted apart from the code-caught counts. A whole-narrative
    wrong epoch is one whose applied record is `wrong` (EpochResult.narrative_wrong): an
    errored FM-000 epoch counts like a parse-failure FM-000 epoch (decision D-R20)."""
    out = {}
    for subset in SUBSETS:
        sub = sub_report(settled, subset)
        if not sub.n:
            continue
        eps = sub.epochs
        out[subset] = {"codes": dict(sorted(Counter(c for e in eps for c in e.review_found).items())),
                       "citation_omissions": sum(e.review_found_omissions for e in eps),
                       "whole_narrative_wrong_epochs": len(narrative_wrong_epochs(sub))}
    return out


def narrative_wrong_epochs(settled: trials.TrialReport) -> set[tuple[str, int]]:
    """The (sample, epoch) pairs whose applied whole-narrative record is `wrong` on the
    review-settled trial: the one source of the review-found whole-narrative count and of
    the whole-narrative wrong counts in the review-queue tables."""
    return {(e.sample_id, e.epoch) for e in settled.epochs if e.narrative_wrong}


def record_block(item: LogInput, record: Any, run_id: str,
                 log_reports: Mapping[str, trials.TrialReport],
                 label: str | None = None) -> tuple[dict[str, Any], dict[str, trials.TrialReport]]:
    """Every review-settled and audit-adjusted figure of one run (a worker run, or the
    template baseline as a reference row), each carrying `label` (second_look_label).
    Called only after both freeze checks have passed. A record that does not cover the run
    is refused."""
    who = f"worker log {item.label}" if item.role == "worker" else "the template log"
    try:
        settled = trials.review_settled_trial(item.log, record, run_id=run_id)
        audit = trials.audit_adjusted_trial(item.log, record, run_id=run_id)
    except trials.RecordError as e:
        shown = "; ".join(e.gaps[:10])
        more = f"; and {len(e.gaps) - 10} more" if len(e.gaps) > 10 else ""
        raise Refused(f"the frozen record does not cover {who} (run {run_id}, "
                      f"{len(e.gaps)} gap(s)): {shown}{more}") from e
    kinds = {sid: _sample_kind(r) for sid, r in settled.samples.items()}
    codes = sorted({c for e in settled.epochs for c in e.failure_modes} |
                   {c for e in log_reports[trials.CODE_ONLY].epochs for c in e.failure_modes})
    audited = trials.audited_code_counts(item.log, record, run_id=run_id, codes=tuple(codes), case_kinds=None)
    defects = trials.defect_epochs(item.log, k=K)
    lines = load_registered_lines()
    payload = {
        "run_id": run_id,
        "second_look_label": label,
        "figures": {trials.REVIEW_SETTLED: pass_rows(settled, label), trials.AUDIT_ADJUSTED: pass_rows(audit, label)},
        # Section 6: every table that reports one of the three figures reports all three, so the
        # sensitivity row gives the route-blind reading too (from the log alone, no second-look label).
        "defect_sensitivity": {"label": trials.DEFECT_DROPPED_LABEL, "defect_epochs": len(defects),
                               trials.REVIEW_SETTLED: defect_rows(settled, defects, label),
                               trials.AUDIT_ADJUSTED: defect_rows(audit, defects, label),
                               trials.ROUTE_BLIND: defect_rows(log_reports[trials.ROUTE_BLIND], defects)},
        "fm008_review_settled": list(settled.fm008),
        "fm008_by_subset": {s: len(sub_report(settled, s).fm008) for s in SUBSETS if sub_report(settled, s).n},
        "anchor_means": {trials.REVIEW_SETTLED: anchor_rows(settled), trials.AUDIT_ADJUSTED: anchor_rows(audit)},
        "citation_pass4": citation_rows(log_reports[trials.ROUTE_BLIND], settled),
        "review_found": review_found_rows(settled),
        "record_tables": record_tables(record, run_id, kinds, defects=defects,
                                       narrative_wrong=narrative_wrong_epochs(settled)),
        "code_audit_counts": audited,
        "findings_by_source": lines.source_rows(record.members or (), run_id,
                                                lambda sid: subsets_of(kinds.get(sid)), SUBSETS),
        "adversarial_categories": lines.category_block(
            {trials.REVIEW_SETTLED: settled, trials.AUDIT_ADJUSTED: audit,
             trials.ROUTE_BLIND: log_reports[trials.ROUTE_BLIND]}, lines.categories(item.log.samples)),
    }
    return payload, {trials.REVIEW_SETTLED: settled, trials.AUDIT_ADJUSTED: audit}


# --- Second look and run-level facts ----------------------------------------------------------------

def _read_json_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None


def second_look_block(second_look_dir: str, checks: Checks) -> dict[str, Any]:
    """Per worker run id: the second-look result (N, the target n, the drawn counts per
    first-verdict class and route class, kappa with its bootstrap interval, the flips, the
    gate and the narrative-only `wrong` count labeled not second-looked), from the folder
    the second-look check has just hashed; the run's bootstrap seed and the blinding check."""
    rf = load_review_freeze()
    d2 = Path(second_look_dir)
    result = _read_json_file(d2 / rf.SECOND_LOOK_RESULT_FILE) or {}
    meta = _read_json_file(d2 / rf.SECOND_LOOK_META_FILE) or {}
    man = checks.second_manifest or {}
    changes = load_registered_lines().error_type_changes(
        checks.record.rows or (), rs.read_rb7_csv(d2 / rf.SECOND_LOOK_VERDICTS_FILE),
        rs.read_csv(d2 / rf.SECOND_LOOK_MAP_FILE, rs.SECOND_LOOK_MAP_COLUMNS))
    runs = {}
    for rid, r in sorted((result.get("runs") or {}).items()):
        draw = (meta.get("runs") or {}).get(rid) or {}
        runs[rid] = {
            "N": r.get("N"), "target_n": draw.get("n"), "drawn": r.get("n"),
            "drawn_by_class_and_route_class": draw.get("strata"),
            "class_totals": {rf.FIRST_NOT_CORRECT: draw.get("not_correct_total"),
                             rf.FIRST_CORRECT: draw.get("correct_total")},
            "first_class_counts": r.get("first_class_counts"), "second_class_counts": r.get("second_class_counts"),
            "kappa": r.get("kappa"), "ci_lower": r.get("ci_lower"), "ci_upper": r.get("ci_upper"),
            "resamples": r.get("resamples"), "degenerate_resamples": r.get("degenerate_resamples"),
            "correct_to_not_correct": r.get("correct_to_not_correct"),
            "not_correct_to_correct": r.get("not_correct_to_correct"), "disagreements": r.get("disagreements"),
            "citation_omission_flips": {k: r.get(k) for k in (
                "citation_omission_to_wrong", "wrong_to_citation_omission", "citation_omission_to_correct",
                "correct_to_citation_omission")},
            "gate": r.get("gate"),
            "narrative_only_wrong_not_second_looked": r.get("narrative_only_wrong_not_second_looked"),
            "error_type_changes": changes.get(rid),
        }
    return {"agreement": man.get("agreement"), "bootstrap_seed": man.get("bootstrap_seed"),
            "bootstrap_seed_check": "derived from the first manifest, the run id and bootstrap; decision D-R19",
            "draw_seed": man.get("draw_seed"), "runs": runs, "blinding": man.get("blinding"),
            "reviewer": man.get("reviewer"), "date": man.get("date")}


def _path_in(repo: Path, path: Any) -> str | None:
    """A manifest's path from the root of the repository, or its file name when it lies outside:
    the report is published, and a local path is not."""
    if not path:
        return None
    try:
        return Path(path).resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return Path(path).name


def freeze_block(checks: Checks, args: argparse.Namespace | None, repo: Path) -> dict[str, Any]:
    """The freeze commits with their archive URLs (given as arguments) and every file hash."""
    a = args or argparse.Namespace()
    first = checks.first_manifest or {}
    second = checks.second_manifest or {}
    return {
        "first": {"manifest": _path_in(repo, checks.first_path),
                  "manifest_sha256": checks.first_sha256, "freeze_commit": checks.first_commit or None,
                  "archive_url": getattr(a, "first_archive", None), "archive_date": getattr(a, "first_archive_date", None),
                  "run_commit": first.get("run_commit"), "logs": first.get("logs"),
                  "private_files": first.get("private_files"), "vocab_sha256": first.get("vocab_sha256"),
                  "settlement_table_sha256": first.get("settlement_table_sha256")},
        "second": {"manifest": _path_in(repo, checks.second_info.get("path")),
                   "manifest_sha256": checks.second_info.get("sha256"),
                   "commit": checks.second_info.get("commit"),
                   "archive_url": getattr(a, "second_archive", None),
                   "archive_date": getattr(a, "second_archive_date", None),
                   "private_files": second.get("private_files")},
        "settlement_commit": checks.settlement_commit or None,
    }


def archive_names_commit(url: str, commit: Any) -> bool:
    """Whether an archive address is a Wayback Machine copy of the page of this commit. The page itself
    is not opened."""
    found = re.fullmatch(r"https://web\.archive\.org/web/\d+/https://github\.com/[^/]+/[^/]+/commit/([0-9a-f]{7,40})/?", url)
    return found is not None and _same_commit(found[1], str(commit or ""))


def missing_archive_items(freezes: Mapping[str, Any]) -> list[str]:
    """What the run report lacks of section 8's "the archive URL and date go in the run
    report", for both freeze commits. An address of another page is no archive of the commit."""
    out = []
    for name, key in (("first", "freeze_commit"), ("second", "commit")):
        f = freezes.get(name) or {}
        if not f.get("archive_url"):
            out.append(f"the {name} freeze commit's archive URL")
        elif not archive_names_commit(str(f["archive_url"]), f.get(key)):
            out.append(f"the {name} freeze commit's archive URL (the address given is not an archived page of that commit)")
        if not f.get("archive_date"):
            out.append(f"the {name} freeze commit's archive date")
    return out


def _same_commit(a: str, b: str) -> bool:
    a, b = a.strip().lower(), b.strip().lower()
    return bool(a) and bool(b) and (a.startswith(b) or b.startswith(a))


def revision_commit_rows(items: Sequence[LogInput], run_commit: str) -> list[dict[str, Any]]:
    """Each log's header revision commit beside the manifest's run commit (the commit that
    scored the logs, section 8), flagged when they differ (a short hash matches its prefix)."""
    rows = []
    for item in items:
        revision = getattr(getattr(item.log, "eval", None), "revision", None)
        commit = str(getattr(revision, "commit", "") or "")
        rows.append({"file_name": item.name, "revision_commit": commit, "run_commit": run_commit,
                     "differs": not _same_commit(commit, run_commit)})
    return rows


TEMPLATE_NOT_IN_RECORD = (
    "the frozen record does not name the template baseline run (no run in it holds the template log's eval id); on "
    "the evaluation split the template baseline goes in the review packet, so its reference row is review-settled "
    "beside every model (decision D-R20; pre-registration section 8)")


def template_not_in_record(checks: Checks, template: LogInput | None, split: str) -> str | None:
    """Decision D-R20: on the evaluation split the frozen record must name the template
    run. The INCOMPLETE text when a read record does not, else None. The exit code is
    unchanged."""
    if split != EVAL_SPLIT or template is None or checks.record is None:
        return None
    return TEMPLATE_NOT_IN_RECORD if checks.run_ids.get(template.label) is None else None


def carried_by_run(packet_dir: str | None) -> dict[str, int] | None:
    """Per masked run id, the carried failed-trial count sealed/summary.json records."""
    if packet_dir is None:
        return None
    data = _read_json_file(Path(packet_dir) / rs.PACKET_FILES["summary"])
    if not isinstance(data, dict):
        return None
    return {rid: int(v.get(trials.CARRIED_KEY, 0)) for rid, v in data.items()
            if rid != "totals" and isinstance(v, dict) and trials.CARRIED_KEY in v}


# --- H3 -------------------------------------------------------------------------------------------

def h3_block(workers: Sequence[LogInput], reports: Mapping[str, Mapping[str, trials.TrialReport]],
             gates: Mapping[str, str | None]) -> dict[str, Any]:
    """H3 through icfr_agent_evals/h3.py on the review-settled, audit-adjusted and
    before-D-R9 readings, with each worker's second-look gate result and its reasoning
    mode read from its log, and per reading the saturation flags worked out exactly
    (report_figures.saturation_exact). A run H3 cannot be computed on (not the four roster
    workers, not 54 difficulty-bearing cases) prints the reason, never a figure."""
    models = sorted(w.model for w in workers)
    if models != sorted(h3.WORKERS):
        return {"computed": False, "reason": f"H3 reads the four roster workers {sorted(h3.WORKERS)}; this run holds "
                                             f"{models}"}
    settled = {w.model: reports[w.label][trials.REVIEW_SETTLED] for w in workers}
    audit = {w.model: reports[w.label][trials.AUDIT_ADJUSTED] for w in workers}
    second = {w.model: gates[w.label] for w in workers if gates.get(w.label)}
    modes = {w.model: w.reasoning_mode if w.reasoning_mode is not None else reasoning_mode(w.log, w.name)
             for w in workers}
    try:
        out = h3.h3_from_reports(settled, audit, second, k=K, reasoning_modes=modes)
    except h3.Refused as e:
        return {"computed": False, "reason": str(e)}
    both = {m: {trials.REVIEW_SETTLED: settled[m], trials.AUDIT_ADJUSTED: audit[m]} for m in models}
    exact = load_report_figures().saturation_exact
    return {
        "computed": True,
        "readings": {name: {**h3.result_dict(out[name]), "saturation_exact": exact(both, name)}
                     for name in h3.READINGS if name in out},
        "text": {name: h3.format_h3(out[name]) for name in h3.READINGS if name in out},
        "robustness": out["robustness"], "unscored": out["unscored"],
    }


# --- H1, H2 and the amended figures ------------------------------------------------------------------

def h1_from_reports(workers: Sequence[LogInput], reports: Mapping[str, Mapping[str, trials.TrialReport]],
                    gates: Mapping[str, str | None]) -> dict[str, Any]:
    """H1 on the primary worker's synthetic cases (scripts/report_figures.py h1_block)."""
    label = next((w.label for w in workers if w.model == roster.WORKER), None)
    pair = [sub_report(reports[label][kind], SYNTHETIC) for kind in RECORD_KINDS] if label else [None, None]
    return load_report_figures().h1_block(*pair, gates.get(label) if label else None)


def h2_from_record(workers: Sequence[LogInput], reports: Mapping[str, Mapping[str, trials.TrialReport]],
                   checks: Checks) -> dict[str, Any]:
    """H2 on every worker's adversarial cases (scripts/report_figures.py h2_block)."""
    rows = {}
    for w in workers:
        settled = sub_report(reports[w.label][trials.REVIEW_SETTLED], ADVERSARIAL)
        found = review_found_rows(settled).get(ADVERSARIAL) or {}
        rows[w.model] = {"cases": settled.n, "review_found": found.get("codes", {}),
                         "narrative_wrong": found.get("whole_narrative_wrong_epochs", 0),
                         "citation_omissions": found.get("citation_omissions", 0),
                         "audited": trials.audited_code_counts(w.log, checks.record, run_id=checks.run_ids[w.label])}
    return load_report_figures().h2_block(rows)


def amended_block(amendment: Mapping[str, Any], workers: Sequence[LogInput], checks: Checks,
                  gates: Mapping[str, str | None],
                  frozen: Mapping[str, Mapping[str, trials.TrialReport]],
                  template: LogInput | None = None) -> dict[str, Any]:
    """Every figure an amendment can change, on the amended record beside the frozen ones
    (decision D-M): the review-settled and audit-adjusted figures with the unchanged route-blind
    one (section 6 reports the three together), the sensitivity row, the review-found counts,
    the review-queue tables with the findings by source, FM-008, H1 and H3, and the template
    baseline's row when the record names its run. The routing rates and citation-pass^4 stand
    beside them (section 8); they read the log, which no amendment changes, and only the
    review-found count beside citation-pass^4 can move. The H2 verdict reads the code audit and
    H4 the log, which no amendment changes. The second look looked at the frozen verdicts, and
    each label says so."""
    rf = load_report_figures()
    out: dict[str, Any] = {"label": AMENDED_LABEL, **rf.amendment_summary(amendment), "workers": {}, "template": None}
    reports: dict[str, dict[str, trials.TrialReport]] = {}
    keep = ("figures", "defect_sensitivity", "second_look_label", "anchor_means", "review_found", "fm008_by_subset",
            "adversarial_categories", "citation_pass4", "record_tables", "findings_by_source")

    def on_amended(item: LogInput, seen: str) -> tuple[dict[str, Any], dict[str, trials.TrialReport]]:
        log_block, log_reports = log_only_block(item)
        block, found = record_block(item, amendment["record"], checks.run_ids[item.label], log_reports,
                                    label=f"{AMENDED_LABEL}; the frozen verdicts: {seen}")
        row = {"model": item.model, **{k: block[k] for k in keep},
               "routing_rates": {s: r["routing_rate"] for s, r in log_block["epochs"].items()}}
        row["figures"] = {**row["figures"], trials.ROUTE_BLIND: pass_rows(log_reports[trials.ROUTE_BLIND])}
        return row, found

    for w in workers:
        row, reports[w.label] = on_amended(w, second_look_label(gates[w.label]))
        old = frozen[w.label][trials.REVIEW_SETTLED].pass_k
        new = reports[w.label][trials.REVIEW_SETTLED].pass_k
        out["workers"][w.label] = {
            **row, "cases_now_passing": sum(new[c] > old[c] for c in old), "cases_now_failing": sum(new[c] < old[c] for c in old)}
    if template is not None and checks.run_ids.get(template.label) is not None:
        out["template"], _ = on_amended(template, second_look_label(None, template=True))
    out["h1"] = h1_from_reports(workers, reports, gates)
    out["h3"] = rf.relabel_amended(h3_block(workers, reports, gates))
    return out


# --- Text -----------------------------------------------------------------------------------------

def _ci(row: Mapping[str, Any]) -> str:
    lo, hi = row["ci95"]
    return f"{row['passed']}/{row['n']} (Clopper-Pearson 95% [{lo:.3f}, {hi:.3f}])"


def _sub(subset: str) -> str:
    note = SUBSET_NOTES.get(subset)
    return f"{subset} ({note})" if note else subset


def _old_rule(kind: str) -> str:
    """Section 8: the second-look gate confirms the figures under D-R9 only, so a figure that reads
    the review record under the rule before it says so."""
    gated = f", {load_registered_lines().NOT_GATED}," if kind in RECORD_KINDS else ""
    return f"under the rule before D-R9{gated}"


def _figure_lines(kind: str, rows: Mapping[str, Any], label: str | None = None, role: str | None = None,
                  routing: Mapping[str, Any] | None = None) -> list[str]:
    """routing: the run's epoch counts per subset, whose routing rate goes beside each figure."""
    tag = f"; {label}" if label else ""
    lines = [f"  {FIGURE_NAMES[kind]} content-pass^4, {role or FIGURE_ROLES[kind]}{tag}:"]
    for subset in _present(rows):
        r = rows[subset]
        rate = ((routing or {}).get(subset) or {}).get("routing_rate")
        lines.append(f"    {_sub(subset)}: {_ci(r)}; {load_registered_lines().epoch_pass_text(r['single_epochs'])}; "
                     f"{_old_rule(kind)} {_ci(r['before_d_r9'])}"
                     + ("" if routing is None else f"; routing rate {'none' if rate is None else f'{rate:.3f}'}"))
    return lines


def _citation_lines(rows: Mapping[str, Any], amended: bool = False) -> list[str]:
    note = "; unchanged by an amendment, which can move the review-found count only" if amended else ""
    lines = [f"  citation-pass^4 (decision D-R9: from the log alone, never a content failure{note}):"]
    for subset in _present(rows):
        r = rows[subset]
        found = ("withheld" if r["review_found"] is None
                 else f"{r['review_found']} ({load_registered_lines().NOT_GATED})")
        exact = r["omitted_tokens"] - r["p12_tokens"] - r["wallet_label_tokens"]
        lines.append(f"    {_sub(subset)}: {_ci(r)}; epochs with an omission {r['epochs_with_omission']}, "
                     f"omitted tokens {r['omitted_tokens']} (P12 {r['p12_tokens']}, wallet-label matcher "
                     f"{r['wallet_label_tokens']}, any other name the case file holds exactly {exact}), not assessable "
                     f"{r['epochs_not_assessable']}; review-found {found}")
    return lines


def _h3_citation_line(rows: Iterable[tuple[str, Mapping[str, Any]]], mark: str = "") -> str:
    """Section 8 asks for citation-pass^4 beside H3: one figure per worker on the subset H3 reads.
    rows: (model id, the worker's citation_pass4 rows)."""
    shown = "; ".join(f"{h3.MODEL_LABELS.get(model, model)} "
                      + (_ci(by_subset[POOLED]) if POOLED in by_subset else "no such case in the log")
                      for model, by_subset in rows)
    return (f"{mark}citation-pass^4 beside H3, on the difficulty-bearing cases (decision D-R9: from the log alone, "
            f"never part of the verdict): {shown}")


FORMAT_BREAK_NOTE = "a sample error rather than a parse failure, decision D-R20"


def _fm_code_text(codes: Mapping[str, int], errored: int) -> str:
    """FM counts by code, with the errored epochs beside FM-000 (decision D-R20)."""
    parts = []
    for c, n in codes.items():
        parts.append(f"{c} {n} (of them errored epochs {errored})" if c == trials.FORMAT_BREAK_CODE and errored
                     else f"{c} {n}")
    return ", ".join(parts) or "none"


def _interval(ci: Sequence[float] | None) -> str:
    return "undefined" if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def _epoch_lines(rows: Mapping[str, Any]) -> list[str]:
    lines = ["  epochs (from the log alone; the tries of one case are not independent, so the 95% interval of the "
             "format-break rate comes from the per-case shares, normal, and stands beside the cases with at least one "
             "format break, Clopper-Pearson 95% over cases):"]
    for subset in _present(rows):
        r = rows[subset]
        rate = "none" if r["routing_rate"] is None else f"{r['routing_rate']:.3f}"
        per = "none" if r["findings_per_routed_epoch"] is None else f"{r['findings_per_routed_epoch']:.3f}"
        fb_rate = "none" if r["format_break_rate"] is None else f"{r['format_break_rate']:.3f}"
        codes = _fm_code_text(r["fm_codes"], r["format_break_errored_epochs"])
        lines.append(f"    {_sub(subset)}: {r['epochs']} epochs; format breaks (FM-000) {r['format_break_epochs']}, "
                     f"format-break rate {fb_rate}, of them errored epochs {r['format_break_errored_epochs']} "
                     f"({FORMAT_BREAK_NOTE}), 95% over per-case shares {_interval(r['format_break_ci95'])}; cases with "
                     f"at least one format break {r['format_break_cases']}/{r['cases']} "
                     f"{_interval(r['format_break_cases_ci95'])}; unscored epochs {r['unscored_epochs']}; carried failed "
                     f"trials {r['carried_epochs']}; routing rate {rate} ({r['routed_epochs']} routed epochs); findings per "
                     f"routed epoch {per}; code-caught FM counts {codes}")
    return lines


def _mean_text(m: Mapping[str, Any]) -> str:
    if m.get("mean") is None:
        return "none"
    if m.get("ci95_low") is None:
        return f"{m['mean']:.3f}"
    return f"{m['mean']:.3f} [{m['ci95_low']:.3f}, {m['ci95_high']:.3f}]"


def _anchor_mean_lines(block: Mapping[str, Any], label: str | None) -> list[str]:
    tag = f"; {label}" if label else ""
    lines = ["  anchor means, review-settled beside audit-adjusted (mean [normal 95% CI on the SE of per-sample "
             f"epoch means]){tag}:"]
    settled, audit = (block["anchor_means"][k] for k in RECORD_KINDS)
    for subset in _present(settled):
        for anchor in rel.TRIAL_ANCHORS:
            lines.append(f"    {_sub(subset)} {anchor}: review-settled {_mean_text(settled[subset][anchor])}, "
                         f"audit-adjusted {_mean_text(audit[subset][anchor])}")
    return lines


def _defect_lines(block: Mapping[str, Any]) -> list[str]:
    """The section 8 sensitivity row (decision D-R20), labeled so, review-settled with the
    audit-adjusted and route-blind readings beside it (section 6: every table that reports
    one of the three reports all three). The second-look label is the label of the
    review-settled and audit-adjusted readings; the route-blind one reads the log alone."""
    d = block["defect_sensitivity"]
    label = block.get("second_look_label")
    tag = f"; review-settled and audit-adjusted {label}" if label else ""
    lines = [f"  {d['label']}; {d['defect_epochs']} defect epoch(s) dropped from this run{tag}:"]
    for kind in SENSITIVITY_KINDS:
        rows = d.get(kind) or {}
        for subset in _present(rows):
            r = rows[subset]
            lines.append(f"    {FIGURE_NAMES[kind]}, {_sub(subset)}: {_ci(r)}; {_old_rule(kind)} "
                         f"{_ci(r['before_d_r9'])}; samples scored on fewer than {K} epochs "
                         f"{r['samples_fewer_than_k']}; samples that left the row {r['samples_left_row']}")
    return lines


def _review_found_lines(block: Mapping[str, Any]) -> list[str]:
    lines = [f"  review-found counts, apart from code-caught ({load_report_figures().REVIEW_CODE_UNITS}):"]
    for subset in _present(block["review_found"]):
        r = block["review_found"][subset]
        codes = ", ".join(f"{c} {n}" for c, n in r["codes"].items()) or "none"
        lines.append(f"    {_sub(subset)}: findings ruled wrong, by code, {codes}; findings ruled citation omission "
                     f"{r['citation_omissions']} ({load_registered_lines().NOT_GATED}); whole-narrative wrong epochs "
                     f"{r['whole_narrative_wrong_epochs']}")
    return lines


def _record_lines(block: Mapping[str, Any], epochs: Mapping[str, Any]) -> list[str]:
    """Every line of one run that reads the frozen record; epochs: the run's epoch counts per subset."""
    lines: list[str] = []
    label = block.get("second_look_label")
    more = load_registered_lines()
    for kind in RECORD_KINDS:
        lines.extend(_figure_lines(kind, block["figures"][kind], label, routing=epochs))
    lines.extend(more.category_lines(block["adversarial_categories"]))
    lines.extend(_defect_lines(block))
    lines.append(f"  FM-008 on the review-settled trial: {len(block['fm008_review_settled'])}; per subset "
                 f"{block['fm008_by_subset']}")
    lines.extend(_anchor_mean_lines(block, label))
    lines.extend(_review_found_lines(block))
    lines.extend(_queue_lines(block))
    return lines


def _queue_lines(block: Mapping[str, Any], mark: str = "") -> list[str]:
    """The review-queue tables. A route key can hold words of a worker's answer, so the lines
    count by the public part of the key (registered_lines.public_counts)."""
    lines: list[str] = []
    more = load_registered_lines()
    tables = block["record_tables"]
    if tables:
        lines.append(f"  {mark}review queue: {more.PUBLIC_KEY_NOTE}")
    for subset in _present(tables):
        t = tables[subset]
        found, share = t["findings_by_route_key"], t["share_ruled_correct_by_route_key"]
        by_key = more.public_counts(found)
        correct = more.public_counts({k: round(share[k] * n) for k, n in found.items() if n})
        lines.append(f"  {mark}review queue, {_sub(subset)}:")
        lines.append(f"    findings by route class {t['findings_by_route_class']}; finding units by route class "
                     f"{t['finding_units_by_route_class']}")
        lines.append(more.source_line(block["findings_by_source"].get(subset)))
        lines.append(f"    findings by route key ({len(found)} distinct key(s)) {by_key}; finding units by route key "
                     f"{more.public_counts(t['finding_units_by_route_key'])}")
        lines.append(f"    verdict distribution by route class {t['verdicts_by_route_class']}")
        lines.append(f"    extractor health: share of findings ruled correct (false-alarm rate) by route class "
                     f"{_shares(t['share_ruled_correct_by_route_class'])}, by route key "
                     f"{_shares({k: correct[k] / n for k, n in by_key.items() if n})}; code-audit extractor_error "
                     f"{t['audit_extractor_error']}")
        lines.append(f"    unsettleable routes by route key {more.public_counts(t['unsettleable_by_route_key'])}; of them "
                     f"extractor or answer-key defect epochs {more.public_counts(t['defect_epochs_by_route_key'])}")
        lines.append(f"    narrative units by class {t['narrative_units_by_class']}; whole-narrative wrong units "
                     f"{t['whole_narrative_wrong_units_by_class']} (members "
                     f"{t['whole_narrative_wrong_members_by_class']})")
        lines.append(f"    code-audit verdicts by code {t['audit_by_code']}")
    return lines


def _shares(d: Mapping[str, float | None]) -> str:
    """A share of nothing is undefined, never 0."""
    return ("{" + ", ".join(f"{k}: {'undefined' if v is None else f'{v:.3f}'}" for k, v in d.items()) + "}" if d
            else "undefined (no finding)")


def _second_look_lines(sl: Mapping[str, Any], rid: str | None) -> list[str]:
    r = (sl.get("runs") or {}).get(rid or "")
    if r is None:
        return ["  second look: no result for this run in the second-look record"]
    gate = r.get("gate") or {}
    ci = ("none (kappa undefined)" if r.get("ci_lower") is None
          else f"[{r['ci_lower']:.3f}, {r['ci_upper']:.3f}]")
    kappa = "undefined" if r.get("kappa") is None else f"{r['kappa']:.3f}"
    return [f"  second look ({sl.get('agreement')} agreement, never inter-rater): N {r['N']}, target n "
            f"{r['target_n']}, drawn {r['drawn']}; drawn by first-verdict class and route class "
            f"{r['drawn_by_class_and_route_class']}; kappa {kappa}, bootstrap 95% CI {ci}; first correct now "
            f"otherwise {r['correct_to_not_correct']}, the other way {r['not_correct_to_correct']}; "
            f"citation-omission flips {r['citation_omission_flips']}",
            f"  second-look gate: {gate.get('result')} (branch {gate.get('branch')}, passed {gate.get('passed')}); "
            f"narrative-only units first ruled whole-narrative wrong {r['narrative_only_wrong_not_second_looked']}, "
            f"not second-looked; {load_registered_lines().STABILITY_NOTE}",
            load_registered_lines().error_type_line(r["error_type_changes"])]


OLD_RULE_NOTE = "  the reading under the rule before D-R9 is {} (section 8)"


def _h3_lines(hb: Mapping[str, Any], mark: str = "") -> list[str]:
    if not hb["computed"]:
        return [f"{mark}H3 not computed: {hb['reason']}"]
    lines = []
    for name in h3.READINGS:
        if name in hb["text"]:
            lines.append(mark + hb["text"][name])
            lines.extend(load_report_figures().saturation_lines(name, hb["readings"][name], mark))
    if h3.BEFORE_D_R9 in hb["text"]:
        lines.append(OLD_RULE_NOTE.format(load_registered_lines().NOT_GATED))
    labels = hb["robustness"].get("labels")
    if "not_given" in hb["robustness"]:
        lines.append(f"H3 robustness: {hb['robustness']['not_given']}")
    else:
        lines.append("H3 robustness: " + (", ".join(labels) if labels else "the three readings give one ordering"))
    lines.append(f"H3 anchor cells read as 0 because unscored (an unscored epoch with no sample error; an "
                 f"errored epoch is a format break, FM-000, scored 0 by decision D-R20), per reading and "
                 f"model: {hb['unscored']}")
    return lines


def _amended_row_lines(row: Mapping[str, Any]) -> list[str]:
    label = row["second_look_label"]
    lines = [f"  {label}"]
    lines.extend(_figure_lines(trials.REVIEW_SETTLED, row["figures"][trials.REVIEW_SETTLED], "amended",
                               "beside the score of record"))
    lines.extend(_figure_lines(trials.AUDIT_ADJUSTED, row["figures"][trials.AUDIT_ADJUSTED], "amended"))
    lines.extend(_figure_lines(trials.ROUTE_BLIND, row["figures"][trials.ROUTE_BLIND],
                               "read from the log alone, so no amendment changes it"))
    lines.extend(load_registered_lines().category_lines(row["adversarial_categories"]))
    lines.extend(_defect_lines({**row, "second_look_label": "amended"}))
    lines.append(f"  FM-008 on the amended review-settled trial, per subset {row['fm008_by_subset']}")
    lines.extend(_anchor_mean_lines(row, "amended"))
    lines.extend(_review_found_lines(row))
    lines.append("  routing rate per subset (from the log alone, unchanged by an amendment): "
                 + ", ".join(f"{s} {r:.3f}" for s, r in row["routing_rates"].items() if r is not None))
    lines.extend(_citation_lines(row["citation_pass4"], amended=True))
    lines.extend(_queue_lines(row, "amended "))
    return lines


def _amended_lines(block: Mapping[str, Any]) -> list[str]:
    rf = load_report_figures()
    lines = [f"== Amended figures: {block['label']}",
             f"amendment manifest {block['manifest']} sha256 {block['manifest_sha256']}, commit {block['commit']}; "
             f"{block['rows']} row(s) {block['transitions']}; of {block['second_look_disagreements']} second-look "
             f"disagreements, amended {block['disagreements_amended']}, unresolved {block['disagreements_unresolved']}, "
             f"first verdict kept {block['disagreements_first_verdict_kept']}; reviewer {block['reviewer']}, "
             f"{block['date']}",
             "The H2 verdict reads the code audit and H4 the log alone; no amendment changes either. The review-found "
             "counts beside H2 can change: the amended ones are below",
             "Limits of the amended figures (DEVIATIONS.md, 2026-12-25):"]
    lines += [f"  ({i}) {text}" for i, text in enumerate(load_registered_lines().AMENDMENT_LIMITS, start=1)]
    for label, w in block["workers"].items():
        lines.append(f"-- Amended, worker {label}: {w['model']}; cases that now pass {w['cases_now_passing']}, now fail "
                     f"{w['cases_now_failing']}")
        lines.extend(_amended_row_lines(w))
    if block["template"] is not None:
        lines.append("-- Amended, template baseline (reference row, no model)")
        lines.extend(_amended_row_lines(block["template"]))
    lines.append("-- Amended H1")
    lines.extend(rf.h1_lines(block["h1"], amended=True))
    if block["h1"]["computed"]:
        lines.append(OLD_RULE_NOTE.format(load_registered_lines().NOT_GATED))
    lines.append("-- Amended H3")
    lines.extend(_h3_lines(block["h3"], rf.AMENDED_MARK))
    lines.append(_h3_citation_line(((w["model"], w["citation_pass4"]) for w in block["workers"].values()),
                                   "unchanged by an amendment: "))
    return lines


def format_report(payload: Mapping[str, Any]) -> str:
    lines: list[str] = []
    if payload["withheld"] and payload["split"] == EVAL_SPLIT:
        return "\n".join([f"RUN REPORT: split {payload['split']}", "Every figure and every count: " + WITHHELD_EVAL,
                          *(f"  why: {r}" for r in payload["withheld_reasons"]), "RUN REPORT: DONE"])
    more = load_registered_lines()
    head = "RUN REPORT" if payload["split"] == EVAL_SPLIT else f"RUN REPORT ({REHEARSAL})"
    lines.append(f"{head}: split {payload['split']}, {payload['worker_logs']} worker log(s), k = {K}; "
                 f"dataset_sha256 {payload['fingerprint'].get('dataset_sha256')}")
    if payload.get("incomplete"):
        lines.append("INCOMPLETE: the run report lacks " + "; ".join(payload["incomplete"]) + " (pre-registration "
                     "section 8: the archive URL and date go in the run report)")
    if payload.get("incomplete_template"):
        lines.append(f"INCOMPLETE: {payload['incomplete_template']}")
    if payload["withheld"]:
        lines.append("Review-settled and audit-adjusted figures: " + WITHHELD)
        lines.extend(f"  why: {r}" for r in payload["withheld_reasons"])
    else:
        fz = payload["freezes"]
        lines.append(f"First record frozen in {fz['first']['freeze_commit']}, second look frozen in "
                     f"{fz['second']['commit']}; both checked against the settlement commit "
                     f"{fz['settlement_commit']} (HEAD)")
    for label, w in payload["workers"].items():
        lines.append(f"== Worker {label}: {w['model']} | eval_id {w['eval_id']} | {w['file_name']} sha256 "
                     f"{w['sha256']} | reasoning mode sent (from the model-call requests) {w['reasoning_mode']}")
        lines.extend(_figure_lines(trials.ROUTE_BLIND, w["log"]["figures"][trials.ROUTE_BLIND]))
        lines.append("  extractor health (not a capability result):")
        lines.extend("  " + x for x in _figure_lines(trials.CODE_ONLY, w["log"]["figures"][trials.CODE_ONLY]))
        lines.extend(_citation_lines(w["record"]["citation_pass4"] if w.get("record") else w["log"]["citation_pass4"]))
        lines.extend(_epoch_lines(w["log"]["epochs"]))
        lines.extend(more.missing_lines(w["log"]["missing_outputs"], _sub))
        lines.extend(more.parameter_warning_lines(w["log"]["parameter_warnings"]))
        lines.append(f"  FM-002 by direction (code-caught): {w['log']['fm002_by_direction']}; per subset "
                     f"{w['log']['fm002_by_subset']}")
        lines.extend(load_report_figures().consistency_lines(w["consistency"], _sub))
        if w.get("record") is None:
            lines.append("  review-settled and audit-adjusted content-pass^4, anchor means, review queue tables, "
                         "review-found counts and code-audit counts: withheld")
            continue
        lines.extend(_record_lines(w["record"], w["log"]["epochs"]))
        carried = w.get("carried_in_packet")
        lines.append(f"  carried failed trials: {w['log']['epochs'][ALL]['carried_epochs']} in the log, "
                     f"{'not recorded' if carried is None else carried} in the packet")
        lines.extend(_second_look_lines(payload["second_look"], w["record"]["run_id"]))
    t = payload.get("template")
    if t is not None:
        lines.append(f"== Template baseline (reference row, no model): eval_id {t['eval_id']} | {t['file_name']} "
                     f"sha256 {t['sha256']}")
        if t.get("record") is not None:
            lines.append(f"  note: {more.TEMPLATE_BLIND_NOTE}")
            lines.extend(_record_lines(t["record"], t["log"]["epochs"]))
        elif t.get("not_review_settled") is not None:
            n = t["not_review_settled"]
            lines.append(f"  review-settled and audit-adjusted: this row is not review-settled; the frozen record "
                         f"does not name the template run, and its log routes {n['routed_epochs']} epoch(s) with "
                         f"{n['findings']} finding(s) over {n['epochs']} epochs")
        lines.extend(_figure_lines(trials.ROUTE_BLIND, t["log"]["figures"][trials.ROUTE_BLIND]))
        lines.extend(_figure_lines(trials.CODE_ONLY, t["log"]["figures"][trials.CODE_ONLY]))
        lines.extend(_citation_lines((t.get("record") or t["log"])["citation_pass4"]))
        lines.extend(_epoch_lines(t["log"]["epochs"]))
        lines.extend(more.missing_lines(t["log"]["missing_outputs"], _sub))
        lines.append(f"  FM-002 by direction (code-caught): {t['log']['fm002_by_direction']}; per subset "
                     f"{t['log']['fm002_by_subset']}")
        lines.append("  anchor means as the route-blind trial settles them" +
                     (":" if t.get("record") is not None else " (no review-settled reading of this row here):"))
        for subset in _present(t["anchor_means_route_blind"]):
            for anchor, m in t["anchor_means_route_blind"][subset].items():
                lines.append(f"    {_sub(subset)} {anchor}: {_mean_text(m)}")
        lines.append("  Sample Consistency and FM-007 are not reported for the template baseline (section 8)")
    if not payload["withheld"]:
        run = payload["run"]
        lines.append("== Run")
        lines.append(f"review hours {run['review_hours']} over {run['sittings']} sitting(s) (the run's one record; "
                     f"worker runs share it), {more.HOURS_LIMIT}; {more.HOURS_ESTIMATE}")
        lines.append(more.NO_COMPOSED_SCORE)
        sl = payload["second_look"]
        lines.append(f"second look: bootstrap seed {sl['bootstrap_seed']} ({sl['bootstrap_seed_check']}); draw seed "
                     f"{sl['draw_seed']}; reviewer {sl['reviewer']}, {sl['date']}")
        lines.extend(payload["review_limits"]["text"])
        b = sl.get("blinding")
        if b is None:
            lines.append("blinding check: not run (only a full run of four worker runs has one)")
        else:
            lines.append(f"blinding check: named correctly {b['named_correctly']} of {b['n']} drawn, share "
                         f"{b['share']:.3f}, Clopper-Pearson 95% [{b['ci_lower']:.3f}, {b['ci_upper']:.3f}] "
                         f"against chance {b['chance']}: {b['status']}")
        fz = payload["freezes"]
        for name in ("first", "second"):
            f = fz[name]
            commit = f.get("freeze_commit") if name == "first" else f.get("commit")
            lines.append(f"{name} freeze: commit {commit}, archive {f['archive_url'] or 'not given'} "
                         f"({f['archive_date'] or 'no date given'}); manifest {f['manifest']} sha256 "
                         f"{f['manifest_sha256']}")
            for rel_path, digest in sorted((f.get("private_files") or {}).items()):
                lines.append(f"  {rel_path} {digest}")
        for log in fz["first"].get("logs") or ():
            lines.append(f"  log {log.get('file_name')} sha256 {log.get('sha256')} eval_id {log.get('eval_id')}")
        for r in payload.get("revision_commits") or ():
            flag = "DIFFERS from the run commit" if r["differs"] else "same commit"
            lines.append(f"  log {r['file_name']} header revision commit {r['revision_commit'] or 'none recorded'} "
                         f"beside the manifest's run commit {r['run_commit'] or 'none recorded'}: {flag}")
        rf = load_report_figures()
        if payload.get("labeling"):
            lines.append(rf.labeling_line(payload["labeling"]))
        lines.append("== H1 (section 2)")
        lines.append(more.REVIEW_LIMITS_POINTER)
        lines.extend(rf.h1_lines(payload["h1"]))
        if payload["h1"]["computed"]:
            lines.append(OLD_RULE_NOTE.format(more.NOT_GATED))
        lines.append("== H2 (section 2)")
        lines.extend(rf.h2_lines(payload["h2"]))
        lines.append("== H3 (section 2)")
        lines.append(more.REVIEW_LIMITS_POINTER)
        lines.extend(_h3_lines(payload["h3"]))
        lines.append(_h3_citation_line((w["model"], w["log"]["citation_pass4"]) for w in payload["workers"].values()))
    if payload["workers"]:
        lines.append("== H4 (section 2), one verdict per worker, from the logs alone")
        lines.extend(load_report_figures().h4_lines({k: w["consistency"] for k, w in payload["workers"].items()}))
    if payload.get("amended"):
        lines.extend(_amended_lines(payload["amended"]))
    if payload.get("judge"):
        lines.extend(payload["judge"]["text"])
    lines.append("== Not available in this report")
    for item, why in payload["not_available"].items():
        lines.append(f"  {item}: not available; {why}")
    lines.append("RUN REPORT: DONE")
    return "\n".join(lines)


# --- Build ------------------------------------------------------------------------------------------

def build_report(workers: Sequence[LogInput], template: LogInput | None, *, packet_dir: str | None = None,
                 manifest: str | None = None, freeze_commit: str | None = None,
                 second_look_dir: str | None = None, second_look_manifest: str | None = None,
                 second_look_commit: str | None = None, blind_check_dir: str | None = None,
                 repo: str | Path | None = None, max_tokens_pin: int | None = None,
                 args: argparse.Namespace | None = None,
                 judge: Callable[[Checks, Sequence[LogInput]], Mapping[str, Any]] | None = None,
                 before_figures: Callable[[], None] | None = None) -> tuple[str, dict[str, Any]]:
    """The report text and its JSON payload. Every input check runs first; then the two
    freeze checks; the record figures only when both pass. On the evaluation split a report
    whose checks do not both pass holds the reasons only. before_figures is called once, on
    the evaluation split only, right after both checks have passed and before any figure is
    computed; it raises to stop the report (refuse_before_figures). scripts/judge_queue.py
    build gives none: it runs before the queue is ruled on and prints no figure. judge, given
    only by scripts/unseal_report.py and scripts/judge_queue.py, is called only when both
    checks pass, and its block replaces the not-available entries it fills (decision D-R23,
    unseal step)."""
    repo_path = Path(repo) if repo is not None else load_pilot_report().REPO_ROOT
    split, fingerprint = check_inputs(workers, template, max_tokens_pin)
    checks = Checks()
    check_first_record(checks, packet_dir, repo=repo_path, manifest=manifest, freeze_commit=freeze_commit,
                       workers=workers, template=template, split=split)
    check_second_look(checks, second_look_dir, repo=repo_path, manifest=second_look_manifest,
                      commit=second_look_commit, blind_check_dir=blind_check_dir)
    withheld = not checks.passed
    if withheld and split == EVAL_SPLIT:
        # The reasons only: nothing read from a log goes into the text or the JSON (decision D-R29).
        payload = {"split": split, "rehearsal": False, "withheld": True, "withheld_reasons": checks.reasons(),
                   "workers": {}, "template": None, "freezes": None}
        return format_report(payload), payload
    if before_figures is not None and split == EVAL_SPLIT:
        before_figures()
    payload: dict[str, Any] = {
        "split": split, "rehearsal": split != EVAL_SPLIT, "fingerprint": fingerprint, "withheld": withheld,
        "withheld_reasons": checks.reasons() if withheld else [], "worker_logs": len(workers), "workers": {},
        "template": None, "not_available": dict(NOT_AVAILABLE),
    }
    missing = template_not_in_record(checks, template, split)
    if missing:
        payload["incomplete_template"] = missing
    reports: dict[str, dict[str, trials.TrialReport]] = {}
    amendment = None
    if not withheld:
        figures = load_report_figures()
        try:  # before any record figure: a recorded amendment is read whole or the report is refused
            amendment = figures.load_amendment(checks, str(packet_dir), str(second_look_dir), repo_path,
                                               load_review_amend())
        except figures.FigureError as e:
            raise Refused(str(e)) from e
    carried = carried_by_run(packet_dir) if not withheld else None
    second_look = second_look_block(second_look_dir, checks) if not withheld else None
    gates: dict[str, str | None] = {}
    for w in workers:
        log_payload, log_reports = log_only_block(w)
        mode = w.reasoning_mode if w.reasoning_mode is not None else reasoning_mode(w.log, w.name)
        entry: dict[str, Any] = {"model": w.model, "eval_id": w.eval_id, "file_name": w.name, "sha256": w.sha256,
                                 "reasoning_mode": mode, "reasoning_modes_sent": [mode], "run_config": w.run_config,
                                 "log": log_payload, "record": None,
                                 "consistency": load_report_figures().consistency_block(w.log, K, subsets_of, SUBSETS)}
        if not withheld:
            rid = checks.run_ids[w.label]
            entry["second_look"] = (second_look["runs"] or {}).get(rid)
            gates[w.label] = ((entry["second_look"] or {}).get("gate") or {}).get("result")
            rec_payload, rec_reports = record_block(w, checks.record, rid, log_reports,
                                                    label=second_look_label(gates[w.label]))
            entry["record"] = rec_payload
            entry["carried_in_packet"] = (carried or {}).get(rid)
            reports[w.label] = rec_reports
        payload["workers"][w.label] = entry
    if template is not None:
        log_payload, log_reports = log_only_block(template)
        payload["template"] = {"model": template.model, "eval_id": template.eval_id, "file_name": template.name,
                               "sha256": template.sha256, "log": log_payload, "record": None,
                               "anchor_means_route_blind": anchor_rows(log_reports[trials.ROUTE_BLIND])}
        if not withheld:
            # Section 6 and section 8: the template baseline is a reference row beside every
            # model, and every table that reports one of the three figures reports all three.
            rid = checks.run_ids.get(template.label)
            if rid is not None:
                rec_payload, _ = record_block(template, checks.record, rid, log_reports,
                                              label=second_look_label(None, template=True))
                payload["template"]["record"] = rec_payload
            elif log_payload["epochs"].get(ALL, {}).get("routed_epochs"):
                every = log_payload["epochs"][ALL]
                payload["template"]["not_review_settled"] = {
                    "reason": "the frozen record does not name the template run, and its log routes",
                    "routed_epochs": every["routed_epochs"], "findings": every["findings"], "epochs": every["epochs"]}
    if not withheld:
        first = checks.first_manifest or {}
        payload["run"] = {"review_hours": first.get("review_hours"), "sittings": len(first.get("sittings") or ()),
                          "counts": first.get("counts"),
                          "verdict_distribution_by_route_class": first.get("verdict_distribution_by_route_class")}
        payload["second_look"] = second_look
        payload["review_limits"] = load_registered_lines().review_limits()
        payload["freezes"] = freeze_block(checks, args, repo_path)
        payload["h1"] = h1_from_reports(workers, reports, gates)
        payload["h2"] = h2_from_record(workers, reports, checks)
        payload["h3"] = h3_block(workers, reports, gates)
        payload["amended"] = None if amendment is None else amended_block(amendment, workers, checks, gates, reports,
                                                                          template)
        payload["labeling"], why = load_report_figures().labeling_block(repo_path)
        if payload["labeling"] is not None:
            payload["not_available"].pop(LABELING_ITEM)
        else:
            payload["not_available"][LABELING_ITEM] = why
        payload["revision_commits"] = revision_commit_rows([*workers, *([template] if template else [])],
                                                           str(first.get("run_commit") or ""))
        if split == EVAL_SPLIT:
            payload["incomplete"] = missing_archive_items(payload["freezes"])
        if judge is not None:
            block = dict(judge(checks, workers))
            for item in (*JUDGE_FILLS, *block.pop("fills", ())):
                payload["not_available"].pop(item, None)
            payload["not_available"].update(block.pop("still_not_available", {}))
            payload["judge"] = block
    else:
        payload["freezes"] = freeze_block(checks, args, repo_path) if checks.first_manifest is not None else None
    return format_report(payload), payload


# --- CLI ------------------------------------------------------------------------------------------

class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # argparse's own exit 2 is not a contract code
        self.print_usage(sys.stderr)
        print(f"REFUSED: {message}", file=sys.stderr)
        sys.exit(EXIT_REFUSED)


class _HelpAction(argparse.Action):
    """-h/--help prints usage and exits 3: argparse's own exit 0 would read as a report."""

    def __init__(self, option_strings: Sequence[str], dest: str = argparse.SUPPRESS, **kwargs: Any) -> None:
        super().__init__(option_strings, dest=dest, default=argparse.SUPPRESS, nargs=0, **kwargs)

    def __call__(self, parser: argparse.ArgumentParser, *args: Any, **kwargs: Any) -> None:
        parser.print_help()
        print("REFUSED: help requested; no report ran", file=sys.stderr)
        sys.exit(EXIT_REFUSED)


def _label_path(text: str) -> tuple[str, str]:
    label, sep, path = text.partition("=")
    if not sep or not label or not path:
        raise argparse.ArgumentTypeError(f"expected LABEL=PATH, got {text!r}")
    return label, path


def parser() -> argparse.ArgumentParser:
    p = _Parser(description="The run report of an evaluation run from its logs and frozen records (no model call).",
                add_help=False)
    p.add_argument("-h", "--help", action=_HelpAction, help="show this help and exit 3 (no report ran)")
    p.add_argument("--worker", action="append", type=_label_path, required=True, metavar="LABEL=PATH",
                   help="a worker log; repeat once per worker run")
    p.add_argument("--template", required=True, help="the template baseline log (the reference row)")
    p.add_argument("--packet-dir", default=None, help="the first review record: the frozen packet directory")
    p.add_argument("--manifest", default=None,
                   help="the first manifest (default docs/evidence/reviews/<run-id>-manifest.json in --repo)")
    p.add_argument("--freeze-commit", default=None, help="the first freeze commit, checked when given")
    p.add_argument("--second-look-dir", default=None, help="the second-look folder")
    p.add_argument("--second-look-manifest", default=None,
                   help="the second-look manifest (default docs/evidence/reviews/<run-id>-second-look-manifest.json)")
    p.add_argument("--second-look-commit", default=None, help="the second-look freeze commit, checked when given")
    p.add_argument("--blind-check-dir", default=None, help="the blinding-check folder (a full run has one)")
    p.add_argument("--first-archive", default=None, help="the archive URL of the first freeze commit's page")
    p.add_argument("--first-archive-date", default=None, help="the date of that archive")
    p.add_argument("--second-archive", default=None, help="the archive URL of the second-look commit's page")
    p.add_argument("--second-archive-date", default=None, help="the date of that archive")
    p.add_argument("--repo", default=None, help="the repository holding the manifests (default: this repository)")
    p.add_argument("--max-tokens-pin", type=int, default=None, help="the max_tokens pin, when one is set")
    p.add_argument("--json", dest="json_out", default=None,
                   help="write the report as JSON to this path, which must not be there yet")
    return p


def _json_safe(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, default=str)


def check_json_path(path: str | None) -> None:
    """Refused when --json names a file that is already there: a report is never overwritten."""
    if path and os.path.lexists(path):
        raise Refused(f"{path} is already there and is never overwritten; give --json another path")


def write_json(path: str, payload: Mapping[str, Any]) -> str:
    """Write the payload to a new file, whole or not at all, and return the last line to print, which holds its SHA-256."""
    data = _json_safe(payload).encode("utf-8")
    try:
        load_grading_common().write_new_file(Path(path), data)
    except OSError as e:
        raise Refused(f"cannot write {path}: {type(e).__name__}") from e
    return f"report JSON sha256 {hashlib.sha256(data).hexdigest()}"


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        check_json_path(args.json_out)
        repo = Path(args.repo) if args.repo else load_pilot_report().REPO_ROOT
        workers = [LogInput(label, path, read_log(path, f"worker {label}"), "worker") for label, path in args.worker]
        template = LogInput("template", args.template, read_log(args.template, "template"), "template")
        text, payload = build_report(
            workers, template, packet_dir=args.packet_dir, manifest=args.manifest, freeze_commit=args.freeze_commit,
            second_look_dir=args.second_look_dir, second_look_manifest=args.second_look_manifest,
            second_look_commit=args.second_look_commit, blind_check_dir=args.blind_check_dir, repo=args.repo,
            max_tokens_pin=args.max_tokens_pin, args=args,
            before_figures=lambda: refuse_before_figures(repo, args.packet_dir))
        if args.json_out:
            text += "\n" + write_json(args.json_out, payload)
    except (Refused, GateError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except Exception as e:  # an unreadable input must never read as a report
        print(f"REFUSED: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_REFUSED
    try:
        print(text)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(enc, "backslashreplace").decode(enc))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
