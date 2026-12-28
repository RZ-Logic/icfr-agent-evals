"""The unseal-and-report step of the grading job (decision D-R23, unseal step). NO API key, no model call.

Usage:
  python scripts/unseal_report.py --sealed-dir GRADING_ROOT/_sealed [--grading-evidence PATH]
         --worker LABEL=PATH [--worker LABEL=PATH ...] --template PATH
         --packet-dir D --second-look-dir D2 [--blind-check-dir D3] [every other scripts/run_report.py option]
         --judge-queue-dir runs/reviews/<run-id>-judge-queue [--judge-queue-evidence PATH]
         [--cpa-dir DIR --cpa-connection A=TEXT [--cpa-connection B=TEXT] [--first-report PATH]]

The sealed results of the grading job are opened here and nowhere else. The step refuses
unless, in this order:
  1. both run-report freeze checks pass (scripts/run_report.py, the first record and the
     second-look freeze), run through run_report.build_report with every argument it takes;
     until then the sealed folder is not touched. On the evaluation split three more things are
     asked right after them, before any figure is computed (run_report.refuse_before_figures):
     the running code is committed, the author's rulings on the judge queue are committed for
     this run (decision D-R29), and --judge-queue-dir is given, so the report never says that
     no ruling is recorded when one is. There --judge-queue-evidence may name the registered
     file only, and --cpa-dir needs --first-report;
  2. the grading evidence file is committed: tracked at HEAD in --repo with no change
     against HEAD (default docs/evidence/grading/grading-2026-11-21.json in --repo);
  3. the evidence names exactly the frozen manifest's worker logs, each by file name,
     SHA-256 and eval id (the template baseline run is left out, as the grading job graded
     worker runs only), and its worker run commit is the manifest's run commit;
  4. the sealed folder is named _sealed and sits outside the repository, and every sealed
     file the evidence lists (the three plan files and the four result files, no more and
     no fewer) matches its recorded SHA-256;
  5. the unit map names the same worker logs as the evidence, the draw pool holds the
     evidence's draw seed, every unit has a grader reply of record and every drawn row a
     reply of record from both judges;
  6. the four result files equal, byte for byte, what the committed grading job code
     (scripts/grading_job.py result_bodies) recomputes from the sealed plan files and the
     sealed replies with the evidence's bootstrap seed: the gate, the bootstrap, the
     breaker, the claims, the means, the paired differences and the queue.
Then it prints the run report with the judge block in place of the not-available entries
it fills: the reliability gate per sub-dimension (ICC(A,1) on complete pairs with its lower
limit, kept or excluded), the worst-case figure and break-even counts, the bootstrap limit,
the circuit breaker, the claims (a sub-dimension excluded from them is marked wherever a figure of
it is printed), the disagreement rate (the breaker's combined disagreement
and low-confidence rates, pre-registration section 7) with a Clopper-Pearson interval over
outputs, the queue volume by tag, and the LLM means, each reading with its own sample counts,
and paired differences per worker. No queue disposition changes any figure here.

The block also prints every acceptance look HEAD holds, the failed one included, and the
author's intra-rater check (docs/evidence/calibration/). Under the look of the grader of record it
prints the agreement on altered and unaltered outputs apart. The step refuses unless the grading
evidence names the committed look of the grader of record by SHA-256 and agrees with it on
step, model, prompt and anchors, and that look passed (scripts/registered_lines.py).

With --judge-queue-dir, which the evaluation split needs, the step also reports the recorded
queue dispositions (written by scripts/judge_queue.py record) as counts per value and the
resolution rate with its interval, and says so when more than one commit touches their evidence
file. It refuses unless
the dispositions evidence file is committed (default
docs/evidence/grading/judge-queue-2026-11-21.json in --repo), dispositions.csv in that folder
hashes to it, the evidence names this run and the sealed queue.json, and its unit ids and
values fit the recomputed queue; that refusal is a refusal of the whole step.

With --cpa-dir, the step also prints the external CPA/CA baseline (decision D-R27): each
accountant's grades on the 15 drawn cases beside the graders', with the connection to the
author given in --cpa-connection. Its checks are listed in scripts/cpa_compare.py; one that
fails refuses the whole step. The 15 cases set no threshold.

The step runs once before the accountants' grades are in and once after. --first-report names
the JSON of the first report. Its SHA-256 must stand in the run record
(docs/evidence/run-2026-11-21.md) as committed at HEAD, and the new report must equal it
everywhere but in the accountant part and the settlement commit; the step names the parts that
differ and refuses otherwise. On the evaluation split the accountants' grades are refused without
the option, before the sealed folder is opened; on another split the report says that no earlier
one was given. --json never writes over a file, and the last line printed is the SHA-256 of the
JSON written (scripts/run_report.py).

Exit codes: 0 report printed, 3 refused, bad arguments included (nothing from the sealed folder
is printed).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys
from typing import Any, Mapping, Sequence

REPO = pathlib.Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from icfr_agent_evals import grader_prompt as gp  # noqa: E402


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gj = _load("grading_job")
rr = gj.rr
gc = gj.gc
gs = gj.gs

EXIT_OK, EXIT_REFUSED = 0, 3
EVIDENCE_DEFAULT = pathlib.Path("docs") / "evidence" / "grading" / gc.EVIDENCE_FILE
JUDGE_QUEUE_EVIDENCE_DEFAULT = pathlib.Path("docs") / "evidence" / "grading" / "judge-queue-2026-11-21.json"
RUN_RECORD = "docs/evidence/run-2026-11-21.md"
RESOLUTION_KEY = "resolution rate"
SEALED_NAMES: tuple[str, ...] = (*gc.PLAN_FILES, *gc.RESULT_FILES)
RESOLUTION_NOT_AVAILABLE = {
    "resolution rate": ("no queue disposition is recorded yet; dispositions go in runs/reviews/<run-id>-judge-queue/, "
                        "keyed by unit id, and are reported as counts per value and as the resolution rate "
                        "(decision D-R23, queue)"),
}


class Refused(rr.Refused):
    """The unseal step refuses; nothing from the sealed folder is printed."""


# --- Checks -----------------------------------------------------------------------------------

def _git(repo: pathlib.Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True)


def committed_evidence(repo: pathlib.Path, evidence: pathlib.Path) -> tuple[dict, str]:
    """The grading evidence body and its SHA-256, refused unless the file sits in the
    repository, is tracked at HEAD and has no change against HEAD."""
    repo, evidence = repo.resolve(), evidence.resolve()
    try:
        rel = evidence.relative_to(repo).as_posix()
    except ValueError:
        raise Refused("the grading evidence file is not inside the repository") from None
    if not evidence.is_file():
        raise Refused(f"the grading evidence file {rel} is missing")
    if _git(repo, "ls-files", "--error-unmatch", "--", rel).returncode != 0:
        raise Refused(f"the grading evidence file {rel} is not committed")
    if _git(repo, "cat-file", "-e", f"HEAD:{rel}").returncode != 0:
        raise Refused(f"the grading evidence file {rel} is not in the HEAD commit")
    if _git(repo, "diff", "--quiet", "HEAD", "--", rel).returncode != 0:
        raise Refused(f"the grading evidence file {rel} differs from the HEAD commit")
    data = evidence.read_bytes()
    try:
        body = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise Refused(f"the grading evidence file {rel} cannot be read: {type(e).__name__}") from None
    if not isinstance(body, dict) or body.get("evidence") != "full-run grading":
        raise Refused(f"{rel} is not a full-run grading evidence file")
    return body, gc.sha256_bytes(data)


def _log_set(entries: Sequence[Mapping[str, Any]], file_key: str) -> set[tuple[str, str, str]]:
    return {(str(e.get(file_key, "")), str(e.get("sha256", "")), str(e.get("eval_id", ""))) for e in entries}


def manifest_worker_logs(checks: Any) -> set[tuple[str, str, str]]:
    """The frozen manifest's worker logs, (file name, SHA-256, eval id): the record's runs
    that are not a template baseline, each also listed in the committed manifest."""
    rf = rr.load_review_freeze()
    record, manifest = checks.record, checks.first_manifest or {}
    workers = [record.runs[rid] for rid in rf.worker_run_ids(record)]
    found = _log_set(workers, "file_name")
    listed = _log_set(manifest.get("logs") or [], "file_name")
    if not found:
        raise Refused("the frozen record names no worker run")
    if not found <= listed:
        raise Refused("the frozen manifest's log list does not hold every worker run of the record")
    return found


def check_evidence_logs(evidence: Mapping[str, Any], checks: Any) -> None:
    want = manifest_worker_logs(checks)
    have = _log_set(evidence.get("worker_logs") or [], "file")
    if have != want:
        raise Refused(f"the grading evidence names {len(have - want)} worker log(s) the frozen manifest does not and "
                      f"leaves out {len(want - have)} it does; each is matched by file name, SHA-256 and eval id")
    run_commit = str((checks.first_manifest or {}).get("run_commit") or "")
    if not rr._same_commit(str(evidence.get("worker_run_commit") or ""), run_commit):
        raise Refused("the grading evidence's worker run commit is not the frozen manifest's run commit")


def check_sealed_files(sealed_dir: Any, evidence: Mapping[str, Any], repo: pathlib.Path) -> pathlib.Path:
    """The sealed folder, resolved, after every sealed file is checked against the SHA-256
    the evidence records for it."""
    try:
        folder = gc.check_sealed_dir(sealed_dir, repo)
    except gc.Refused as e:
        raise Refused(str(e)) from None
    recorded = dict(((evidence.get("sealed") or {}).get("files")) or {})
    if set(recorded) != set(SEALED_NAMES):
        raise Refused(f"the grading evidence lists sealed files {sorted(recorded)}, not {sorted(SEALED_NAMES)}")
    for name in SEALED_NAMES:
        path = folder / name
        if not path.is_file():
            raise Refused(f"the sealed file {name} is missing")
        if gc.sha256_file(path) != recorded[name]:
            raise Refused(f"the sealed file {name} does not match the SHA-256 the grading evidence records")
    return folder


def _read_sealed(folder: pathlib.Path, name: str) -> dict:
    body = json.loads((folder / name).read_text(encoding="utf-8"))
    if not isinstance(body, dict) or body.get("run") != evidence_run():
        raise Refused(f"the sealed file {name} is not a file of run {evidence_run()}")
    return body


def evidence_run() -> str:
    return gc.RUN_LABEL


def recompute(folder: pathlib.Path, evidence: Mapping[str, Any], *,
              resamples: int = gs.BOOTSTRAP_RESAMPLES) -> dict[str, Any]:
    """Rebuild the plan and the replies from the sealed files, recompute the four result
    files with the committed job code and refuse unless each equals its sealed bytes."""
    unit_map = _read_sealed(folder, gc.SEALED_UNIT_MAP)
    pool = _read_sealed(folder, gc.SEALED_DRAW_POOL)
    drawn = _read_sealed(folder, gc.SEALED_DRAWN)
    grader_replies = _read_sealed(folder, gc.SEALED_GRADER_REPLIES)["replies"]
    calibrator_replies = _read_sealed(folder, gc.SEALED_CALIBRATOR_REPLIES)["replies"]
    if _log_set(unit_map.get("worker_logs") or [], "file") != _log_set(evidence.get("worker_logs") or [], "file"):
        raise Refused("the sealed unit map names other worker logs than the grading evidence")
    seeds = dict(evidence.get("seeds") or {})
    if pool.get("seed") != seeds.get("calibrator_draw"):
        raise Refused("the sealed draw pool's seed is not the evidence's calibrator draw seed")
    bootstrap_seed = seeds.get("bootstrap")
    if isinstance(bootstrap_seed, bool) or not isinstance(bootstrap_seed, int):
        raise Refused("the grading evidence holds no bootstrap seed")
    units = dict(unit_map["units"])
    rows = list(drawn["rows"])
    no_grader = [u for u in units if u not in grader_replies]
    no_row_reply = [r["uid"] for r in rows if r["uid"] not in grader_replies or r["uid"] not in calibrator_replies]
    if no_grader or no_row_reply:
        raise Refused(f"{len(no_grader)} unit(s) have no grader reply of record and {len(no_row_reply)} drawn row(s) "
                      f"lack a reply of record from a judge")
    extra = (set(grader_replies) - set(units)) | (set(calibrator_replies) - {r["uid"] for r in rows})
    if extra:
        raise Refused(f"the sealed replies hold {len(extra)} unit id(s) outside the plan")
    plan = {"units": units, "generations": unit_map["generations"], "draw": {"rows": rows}}
    replies = {"grader": grader_replies, "calibrator": calibrator_replies}
    try:
        bodies = gj.result_bodies(plan, replies, {}, bootstrap_seed=bootstrap_seed, resamples=resamples)
    except Exception as e:  # noqa: BLE001 - a recompute that fails is a refusal, never a report
        raise Refused(f"the sealed results cannot be recomputed: {type(e).__name__}: {e}") from None
    for name in gc.RESULT_FILES:
        if gc.canonical_bytes(bodies[name]) != (folder / name).read_bytes():
            raise Refused(f"the recomputed {name} differs from the sealed one")
    return {"plan": plan, "aggregates": bodies[gc.SEALED_AGGREGATES], "queue": bodies[gc.SEALED_QUEUE]["items"],
            "worker_logs": unit_map["worker_logs"], "replies": replies}


def accountant_block(cpa_dir: Any, connections: Mapping[str, str], got: Mapping[str, Any], workers: Sequence[Any],
                     repo: pathlib.Path) -> dict[str, Any]:
    """The external CPA/CA baseline beside the graders (scripts/cpa_compare.py). Each plan is
    held to the draw, made again here from the first manifest and the worker logs given."""
    cc, cb = _load("cpa_compare"), _load("cpa_baseline")
    samples = {(w.model, str(s.id), int(s.epoch)): s for w in workers for s in w.log.samples or ()}

    def output_of(model: str, case: str, epoch: int) -> str | None:
        s = samples.get((model, case, epoch))
        return gc.completion(s) if s is not None and gc.classify_generation(s) == gc.GEN_GRADEABLE else None

    def expected(letter: str, committed: bytes) -> list[dict]:
        public, assignment = cb.selection_bodies(cb.eval_kinds(), (repo / cb.FIRST_MANIFEST).read_bytes())
        if public != committed:
            raise cc.CompareError("the committed selection file is not what the draw gives")
        try:
            return cb.expected_records(public, assignment, output_of, letter)
        except cb.Refused as e:
            raise cc.CompareError(str(e)) from e

    try:
        return cc.comparison_block(pathlib.Path(cpa_dir), repo, connections, ci=_load("calibration_import"),
                                   committed_gap=rr.load_report_figures().committed_gap, units=got["plan"]["units"],
                                   grader_replies=got["replies"]["grader"],
                                   calibrator_replies=got["replies"]["calibrator"], expected=expected,
                                   excluded={d: got["aggregates"]["claims"][d]["reasons"] for d in gp.DIMENSIONS
                                             if not got["aggregates"]["claims"][d]["kept"]})
    except (cc.CompareError, OSError) as e:
        raise Refused(f"accountant baseline: {e}") from e


# --- The report printed before the accountants' grades -----------------------------------------

def read_first_report(path: Any, repo: pathlib.Path) -> tuple[dict[str, Any], str]:
    """The first report's JSON and its SHA-256, refused unless that hash stands in the run record
    at HEAD and the report holds no accountant's grades."""
    try:
        data = pathlib.Path(path).read_bytes()
    except OSError as e:
        raise Refused(f"the first report cannot be read: {type(e).__name__}") from None
    sha = hashlib.sha256(data).hexdigest()
    record = _git(repo, "show", f"HEAD:{RUN_RECORD}")
    if record.returncode != 0 or sha.encode("ascii") not in record.stdout.lower():  # Windows prints hashes in capitals
        raise Refused(f"the first report's SHA-256 {sha} does not stand in {RUN_RECORD} as committed at HEAD")
    try:
        body = json.loads(data.decode("utf-8"))
    except ValueError as e:
        raise Refused(f"the first report cannot be read: {type(e).__name__}") from None
    if not isinstance(body, dict) or not all(isinstance(body.get(k), dict) for k in ("judge", "freezes", "not_available")):
        raise Refused("the first report is not a report of this step")
    if "accountants" in body["judge"]:
        raise Refused("the first report already holds accountants' grades; give the one printed before they were in")
    return body, sha


def without_accountants(payload: Mapping[str, Any]) -> dict[str, Any]:
    """A report as its JSON gives it, less what a later report with the accountants may change: their
    block, its text lines, their entry under not available, and the settlement commit (HEAD has
    moved on, if only by the commit that records the first report's hash)."""
    body = json.loads(rr._json_safe(payload))
    body["freezes"].pop("settlement_commit", None)
    body["not_available"].pop(rr.CPA_ITEM, None)
    if body["judge"].pop("accountants", None) is not None:
        added = _load("cpa_compare").comparison_lines(payload["judge"]["accountants"])
        body["judge"]["text"] = body["judge"]["text"][:-len(added)]
    return body


def check_same_as_first(payload: Mapping[str, Any], first: Mapping[str, Any]) -> None:
    """Refused, with the names of the top-level parts that differ and never a value, unless the new
    report equals the first one outside the accountant part."""
    new, old = without_accountants(payload), without_accountants(first)
    parts = [k for k in sorted({*new, *old})
             if k not in new or k not in old or rr._json_safe(new[k]) != rr._json_safe(old[k])]
    if parts:
        raise Refused(f"the report differs from the first one outside the accountant part, in: {', '.join(parts)}")


# --- The judge block --------------------------------------------------------------------------

def _rate_text(rate: Mapping[str, Any]) -> str:
    if rate["rate"] is None:
        return f"{rate['tagged']} of 0 (undefined)"
    return f"{rate['tagged']} of {rate['denominator']} ({rate['rate']:.4f})"


def _num(x: Any) -> str:
    return "n/a" if x is None else f"{x:.4f}"


OUTPUTS_NOTE = ("Clopper-Pearson over outputs: it treats outputs as independent, and tries of one case are not, so the "
                "interval is a little too narrow")


def _with_interval(row: Mapping[str, Any], count: str, total: str) -> dict[str, Any]:
    """A copy of a rate row with ci95, null when the rate is a rate of nothing."""
    return {**row, "ci95": rr.load_report_figures().clopper_pearson(row[count], row[total])}


def _interval(row: Mapping[str, Any]) -> str:
    ci = row["ci95"]
    return "undefined" if ci is None else f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def _names(worker_logs: Sequence[Mapping[str, Any]], workers: Sequence[Any]) -> dict[str, str]:
    """Model id to 'label (model id)', matched through the log SHA-256."""
    label_of = {w.sha256: w.label for w in workers}
    return {str(w["model"]): f"{label_of.get(w['sha256'], '?')} ({w['model']})" for w in worker_logs}


def _mean_difference(figure: Mapping[str, Any], dim: str) -> dict[str, Any]:
    """The signed grader-minus-calibrator mean of one sub-dimension on complete pairs, or {}."""
    if not figure.get("computed"):
        return {}
    per = ((figure.get("exclusion") or {}).get("gate") or {}).get("per_subdimension") or {}
    return dict((per.get(dim) or {}).get("mean_difference") or {})


def resolution_line(res: Mapping[str, Any]) -> str:
    """The one report line for recorded queue dispositions: counts only, never a unit."""
    r = res["resolution"]
    rate = (f"{r['disposed']} of 0 (undefined)" if r["rate"] is None
            else f"{r['disposed']} of {r['queue_items']} ({r['rate']:.4f})")
    counts = ", ".join(f"{v} {n}" for v, n in res["counts"].items())
    return (f"  resolution rate: {rate}, 95% {_interval(r)} ({OUTPUTS_NOTE}); counts per value: {counts}, undisposed "
            f"{res['undisposed']} (dispositions evidence {res['evidence_file']} sha256 {res['evidence_sha256']}; "
            f"no disposition changes any figure)")


def evidence_commits(repo: pathlib.Path, evidence: pathlib.Path) -> int:
    """How many commits in HEAD's history touch the dispositions evidence file. One that
    judge_queue.committed_evidence accepted, so it sits in the repository."""
    rel = evidence.resolve().relative_to(repo.resolve()).as_posix()
    got = _git(repo, "log", "--full-history", "--format=%H", "HEAD", "--", rel)
    if got.returncode != 0:
        raise Refused("git cannot list the commits of the dispositions evidence file")
    return len(got.stdout.split())


READINGS = {"primary": "primary", "sensitivity": "sensitivity", "primary_defect_dropped": "primary without defect epochs",
            "sensitivity_defect_dropped": "sensitivity without defect epochs"}


def judge_lines(block: Mapping[str, Any]) -> list[str]:
    more = rr.load_registered_lines()
    agg, names, modes = block["aggregates"], block["names"], block["reasoning_modes"]
    gate, br, claims = agg["gate"], agg["breaker"], agg["claims"]
    marks = {d: more.claim_mark(claims, d) for d in gp.DIMENSIONS}
    lines = ["== Judge results (unsealed, decision D-R23 unseal step; grader scores are of record)",
             f"  grading evidence {block['evidence_file']} sha256 {block['evidence_sha256']}; sealed files checked "
             f"{len(block['sealed_files'])}; recomputed results equal the sealed ones",
             f"  reliability gate (ICC(A,1) lower limit on complete pairs, threshold {gate['threshold']}): calibrator rows "
             f"{gate['rows']}, complete pairs {gate['pairs_complete']}, dropped {gate['pairs_dropped']}, neither "
             f"parsed {gate['neither_parsed']}"]
    for d in gp.DIMENSIONS:
        kept, reason, view = gs._figure_view(gate["complete"], d)
        boot = agg["bootstrap"].get(d, {})
        even = gate["break_even"].get(d, {})
        worst = gs._figure_view(gate["worst_case"], d)[2]
        interval = block["dimensions"][d]
        state = "kept" if kept else f"excluded ({reason})"
        diff = _mean_difference(gate["complete"], d)
        low = (view or {}).get("ci_lower")
        limit = _num(low) if low is None else rr.load_report_figures().digits_apart(low, float(gate["threshold"]))
        lines.append(f"    {d}: {state}; ICC(A,1) {_num((view or {}).get('estimate'))}, lower limit "
                     f"{limit}, upper limit {_num(interval['icc_a1']['ci_upper'])} (two-sided "
                     f"95%); grader minus calibrator {_num(diff.get('mean'))} "
                     f"[{_num(diff.get('ci_lower'))}, {_num(diff.get('ci_upper'))}] (paired 95% t interval, "
                     f"reported, not gated); case-cluster bootstrap lower limit "
                     f"{_num(boot.get('ci_lower'))} (reported, not gated); worst-case ICC(A,1) "
                     f"{_num((worst or {}).get('estimate'))} (reported, not gated); break-even dropped pairs "
                     f"{even.get('count')} ({even.get('reason') or 'first count below the threshold'}); scores on "
                     f"complete pairs {more.distribution_text(interval['distribution']) or 'none'}")
    lines.append(f"  circuit breaker (full run, limit {br['limit']}): pair rate {_rate_text(br['pair_rate'])}, "
                 f"generation rate {_rate_text(br['generation_rate'])}; trip {'yes' if br['trip'] else 'no'}")
    for model, r in sorted(br["per_worker"].items()):
        lines.append(f"    {names.get(model, model)}: pair rate {_rate_text(r['pair_rate'])}, generation rate "
                     f"{_rate_text(r['generation_rate'])} (descriptive, never a trip)")
    lines.append("  claims: " + "; ".join(
        f"{d} {'kept' if claims[d]['kept'] else 'excluded (' + ', '.join(claims[d]['reasons']) + ')'}"
        for d in gp.DIMENSIONS) + f"; anchors stand alone: {'yes' if claims['anchors_stand_alone'] else 'no'}")
    dis = block["disagreement"]
    lines.append(f"  disagreement rate (combined disagreement and low-confidence rate, section 7): pairs "
                 f"{_rate_text(dis['pair_rate'])}, 95% {_interval(dis['pair_rate'])}, generations "
                 f"{_rate_text(dis['generation_rate'])}, 95% {_interval(dis['generation_rate'])} ({OUTPUTS_NOTE})")
    q = agg["queue_counts"]
    lines.append(f"  disagreement queue: {q['items']} item(s) of {block['units']} unit(s) sent to the grader; by tag "
                 + ", ".join(f"{t} {n}" for t, n in q["by_tag"].items()))
    if block.get("resolution"):
        lines.append(resolution_line(block["resolution"]))
        if block["resolution_commits"] > 1:
            lines.append(f"  the dispositions evidence was committed more than once: {block['resolution_commits']} commits in "
                         "HEAD's history touch it (decision D-R25 allows a second record, with a DEVIATIONS.md row)")
    lines.append("  LLM means per worker and subset (mean of per-sample epoch means, normal 95% interval clipped to 0 to 3; "
                 "primary: conditional on a parsed worker output; sensitivity: worker format breaks counted as 0; each "
                 "reading with its own sample counts):")
    for model, per_subset in sorted(agg["means"].items()):
        lines.append(f"    {names.get(model, model)}:")
        for subset, per_dim in per_subset.items():
            for d in gp.DIMENSIONS:
                cells = [f"{words} {_num(m['mean'])} [{_num(m['ci95_low'])}, {_num(m['ci95_high'])}] (samples {m['samples']}, "
                         f"on fewer than four epochs {m['samples_fewer_than_4_epochs']}, ungraded generations "
                         f"{m['ungraded_generations']})"
                         for words, m in ((w, per_dim[d][r]) for r, w in READINGS.items())]
                lines.append(f"      {subset}, {d}{marks[d]}: {'; '.join(cells)}")
    lines.append(f"  {more.NO_COMPOSED_SCORE}")
    lines.append("  paired differences, all cases (first minus second, paired 95% t interval), with the reasoning mode each "
                 "worker was sent:")
    for p in agg["paired_differences"]:
        if p["subset"] != "all":
            continue
        res = p["result"] or {}
        lines.append(f"    {names.get(p['first'], p['first'])} minus {names.get(p['second'], p['second'])}, {p['dim']}"
                     f"{marks[p['dim']]}, {p['reading']} reading: "
                     f"{_num(res.get('mean'))} [{_num(res.get('ci_lower'))}, {_num(res.get('ci_upper'))}] "
                     f"(samples {p['samples']}; reasoning modes {modes.get(p['first'], 'unknown')} and "
                     f"{modes.get(p['second'], 'unknown')})")
    lines.append("  the paired differences of the other subsets are in the JSON (judge.aggregates)")
    lines.extend(more.look_lines(block["looks"]))
    return lines


def judge_block(checks: Any, workers: Sequence[Any], *, sealed_dir: Any, evidence_path: pathlib.Path,
                repo: pathlib.Path, resamples: int = gs.BOOTSTRAP_RESAMPLES, judge_queue_dir: Any = None,
                judge_queue_evidence: Any = None, cpa_dir: Any = None,
                cpa_connections: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Every check of steps 2 to 6, then the block run_report prints. Called by
    run_report.build_report only when both freeze checks pass. With judge_queue_dir, the
    recorded queue dispositions are checked against the recomputed queue and reported as
    counts and the resolution rate; without it (never on the evaluation split, see main), the
    resolution rate stays not available."""
    if not checks.passed:  # build_report never calls it then; a second guard all the same
        raise Refused("both run-report freeze checks must pass before the sealed folder is opened")
    evidence, evidence_sha = committed_evidence(repo, evidence_path)
    check_evidence_logs(evidence, checks)
    folder = check_sealed_files(sealed_dir, evidence, repo)
    got = recompute(folder, evidence, resamples=resamples)
    agg = got["aggregates"]
    more = rr.load_registered_lines()
    try:
        looks = more.look_block(repo, evidence, rr.load_report_figures().committed_gap)
    except more.LineError as e:
        raise Refused(f"acceptance looks: {e}") from None
    resolution, commits = None, None
    still = dict(RESOLUTION_NOT_AVAILABLE)
    if judge_queue_dir is not None:
        jq = _load("judge_queue")
        queue_evidence = (pathlib.Path(judge_queue_evidence) if judge_queue_evidence is not None
                          else repo / JUDGE_QUEUE_EVIDENCE_DEFAULT)
        run_id = str((getattr(checks.record, "meta", None) or {}).get("run_id") or "")
        resolution = jq.resolution_block(
            got["queue"], judge_queue_dir, queue_evidence, repo,
            queue_sha256=str(evidence["sealed"]["files"][gc.SEALED_QUEUE]), run=run_id)
        resolution = {**resolution, "resolution": _with_interval(resolution["resolution"], "disposed", "queue_items")}
        commits = evidence_commits(repo, queue_evidence)
        still.pop(RESOLUTION_KEY)
    block = {
        "evidence_file": evidence_path.name, "evidence_sha256": evidence_sha,
        "sealed_files": dict(evidence["sealed"]["files"]), "bootstrap_seed": evidence["seeds"]["bootstrap"],
        "units": len(got["plan"]["units"]), "names": _names(got["worker_logs"], workers),
        "aggregates": agg,
        "disagreement": {k: _with_interval(agg["breaker"][k], "tagged", "denominator") for k in ("pair_rate", "generation_rate")},
        "queue_volume": agg["queue_counts"]["items"],
        "resolution": resolution, "resolution_commits": commits,
        "still_not_available": still,
        "dimensions": more.dimension_rows(agg["gate"]["complete"], gp.DIMENSIONS),
        "looks": looks,
        "reasoning_modes": {w.model: w.reasoning_mode if w.reasoning_mode is not None else rr.reasoning_mode(w.log, w.name)
                            for w in workers},
    }
    block["text"] = judge_lines(block)
    if cpa_dir is not None:
        block["accountants"] = accountant_block(cpa_dir, cpa_connections or {}, got, workers, repo)
        block["text"] += _load("cpa_compare").comparison_lines(block["accountants"])
        block["fills"] = [rr.CPA_ITEM]
    return block


# --- CLI ----------------------------------------------------------------------------------------

def _connection(text: str) -> tuple[str, str]:
    letter, sep, words = text.partition("=")
    if not sep or len(letter) != 1 or not letter.isupper() or not words.strip():
        raise argparse.ArgumentTypeError(f"expected X=TEXT, got {text!r}")
    return letter, words.strip()


def parser() -> argparse.ArgumentParser:
    p = rr.parser()
    p.description = "The unseal-and-report step: run_report with the sealed grading results (no model call)."
    p.add_argument("--sealed-dir", required=True, help="the grading job's sealed folder, named _sealed")
    p.add_argument("--grading-evidence", default=None,
                   help=f"the committed grading evidence file (default {EVIDENCE_DEFAULT.as_posix()} in --repo)")
    p.add_argument("--judge-queue-dir", default=None,
                   help="the judge queue folder holding dispositions.csv (scripts/judge_queue.py record); "
                        "needed on the evaluation split; the resolution rate and counts per value are reported")
    p.add_argument("--judge-queue-evidence", default=None,
                   help=f"the committed dispositions evidence file (default "
                        f"{JUDGE_QUEUE_EVIDENCE_DEFAULT.as_posix()} in --repo, the only one the evaluation split takes); "
                        f"used with --judge-queue-dir")
    p.add_argument("--cpa-dir", default=None,
                   help="the private accountant folder holding plan-X.json and grades-X.csv (scripts/cpa_baseline.py)")
    p.add_argument("--cpa-connection", action="append", type=_connection, default=None, metavar="X=TEXT",
                   help="any connection of accountant X to the author, \"none\" included; one per grades file")
    p.add_argument("--first-report", default=None,
                   help="the JSON of the report printed before the accountants' grades were in; used with --cpa-dir, "
                        "which needs it on the evaluation split")
    return p


def main(argv: Sequence[str] | None = None, *, resamples: int = gs.BOOTSTRAP_RESAMPLES) -> int:
    args = parser().parse_args(argv)
    repo = pathlib.Path(args.repo) if args.repo else REPO
    evidence_path = pathlib.Path(args.grading_evidence) if args.grading_evidence else repo / EVIDENCE_DEFAULT
    connections = dict(args.cpa_connection or ())

    def judge(checks: Any, workers: Sequence[Any]) -> dict[str, Any]:
        return judge_block(checks, workers, sealed_dir=args.sealed_dir, evidence_path=evidence_path, repo=repo,
                           resamples=resamples, judge_queue_dir=args.judge_queue_dir,
                           judge_queue_evidence=args.judge_queue_evidence, cpa_dir=args.cpa_dir,
                           cpa_connections=connections)

    def before_figures() -> None:
        registered = repo / JUDGE_QUEUE_EVIDENCE_DEFAULT
        if args.judge_queue_evidence is not None and pathlib.Path(args.judge_queue_evidence).resolve() != registered.resolve():
            raise Refused("on the evaluation split --judge-queue-evidence may only name "
                          f"{JUDGE_QUEUE_EVIDENCE_DEFAULT.as_posix()}, the registered file")
        if args.cpa_dir is not None and args.first_report is None:
            raise Refused("on the evaluation split --cpa-dir needs --first-report: the report with the accountants' grades "
                          "must equal the one printed before they were in")
        rr.refuse_before_figures(repo, args.packet_dir, args.judge_queue_evidence)
        if args.judge_queue_dir is None:
            raise Refused("the judge queue is recorded, and the report would leave its dispositions out; add "
                          "--judge-queue-dir with the folder that holds dispositions.csv")

    try:
        rr.check_json_path(args.json_out)
        if args.judge_queue_evidence is not None and args.judge_queue_dir is None:
            raise Refused("--judge-queue-evidence needs --judge-queue-dir")
        if args.cpa_connection and args.cpa_dir is None:
            raise Refused("--cpa-connection needs --cpa-dir")
        if len(connections) != len(args.cpa_connection or ()):
            raise Refused("two --cpa-connection values for one accountant")
        if args.first_report is not None and args.cpa_dir is None:
            raise Refused("--first-report needs --cpa-dir")
        first = read_first_report(args.first_report, repo) if args.first_report is not None else None
        workers = [rr.LogInput(label, path, rr.read_log(path, f"worker {label}"), "worker")
                   for label, path in args.worker]
        template = rr.LogInput("template", args.template, rr.read_log(args.template, "template"), "template")
        text, payload = rr.build_report(
            workers, template, packet_dir=args.packet_dir, manifest=args.manifest, freeze_commit=args.freeze_commit,
            second_look_dir=args.second_look_dir, second_look_manifest=args.second_look_manifest,
            second_look_commit=args.second_look_commit, blind_check_dir=args.blind_check_dir, repo=args.repo,
            max_tokens_pin=args.max_tokens_pin, args=args, judge=judge, before_figures=before_figures)
        if payload["withheld"]:
            reasons = "; ".join(payload["withheld_reasons"])
            raise Refused(f"both run-report freeze checks must pass before the sealed folder is opened: {reasons}")
        if first is not None:
            check_same_as_first(payload, first[0])
            text += ("\nthe report equals the first one outside the accountant part; one other field is left out of the "
                     "comparison, the settlement commit, because HEAD has moved on since the first report; first report "
                     f"JSON sha256 {first[1]}")
        elif args.cpa_dir is not None:
            text += "\nno earlier report was given to compare this one with (--first-report)"
        if args.json_out:
            text += "\n" + rr.write_json(args.json_out, payload)
    except (rr.Refused, rr.GateError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except Exception as e:  # noqa: BLE001 - an unreadable input must never read as a report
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
