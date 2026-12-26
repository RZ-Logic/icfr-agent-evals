"""Three small steps that wait for the author's blind rulings on the judge queue. No model call, no key.

Usage:
  python scripts/after_queue.py pick --out DIR [--repo .]
  python scripts/after_queue.py publish-maps --sealed-dir GRADING_ROOT/_sealed [--repo .]
  python scripts/after_queue.py score-scanners --labels FILE --scan SCAN [--scan SCAN ...] [--json OUT] [--repo .]

Every step refuses until the dispositions evidence (scripts/judge_queue.py record) is committed.
A transcript and the unit map both name the worker model, and the queue is ruled on blind.

pick. The transcripts the author reads by hand (pre-registration section 8: "no score from a run
is trusted until at least five of its transcripts have been read by hand"). Five per worker, 20 in
all: two synthetic cases, one edge case and two adversarial cases, each at one epoch. The seed is
derived from the frozen first review manifest (review_freeze.derived_seed, purpose "transcripts"
and the model id), so nobody picks it. It reads case ids and kinds only: no log, verdict or score.
It writes transcript-labels.csv, a blank sheet with one row per transcript and one column per
scanner: YES or NO, and UNSURE where the scanner itself may say so.

publish-maps. Copies the unit map, the draw pool and the drawn ids to docs/evidence/grading/
(decision D-R23), each checked against the SHA-256 the committed grading evidence records. It
opens no reply, grade or result file. Files already there are left alone and must be equal.

score-scanners. Compares the Scout scanners with the filled sheet (section 8: a scanner's counts
are reported beside its accuracy on the hand labels, and only after that validation). Per scanner:
exact agreement, and YES against not YES with Clopper-Pearson 95% intervals. It prints counts only.
The awareness scanner runs on the primary worker's transcripts alone (scanners/jobs.py), so the
labels of the other workers are counted as not scanned.

Exit codes: 0 done, 3 refused, nothing written.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for _p in (REPO, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import judge_queue as jq  # noqa: E402
import review_freeze as rfz  # noqa: E402

from icfr_agent_evals import h3, trials  # noqa: E402

uns, gc = jq.uns, jq.gc
FIRST_MANIFEST = "docs/evidence/reviews/eval-2026-11-21-manifest.json"
EPOCHS = 4
PER_KIND = {"standard": 2, "edge": 1, "adversarial": 2}
SHEET = "transcript-labels.csv"
KEYS = ("worker_model", "sample_id", "epoch")
SCANNERS: dict[str, tuple[str, ...]] = {"eval_awareness": ("YES", "NO", "UNSURE"), "refusal_classifier": ("YES", "NO"),
                                        "command_not_found": ("YES", "NO")}
COLUMNS = (*KEYS, *SCANNERS, "note")


class Refused(Exception):
    """The step stops; nothing is written."""


def queue_is_recorded(repo: Path) -> None:
    """Refuses until the queue dispositions evidence is committed."""
    try:
        jq.committed_evidence(repo, repo / uns.JUDGE_QUEUE_EVIDENCE_DEFAULT)
    except jq.Refused as e:
        raise Refused(f"the judge queue is not recorded yet: {e}") from None


# --- pick ----------------------------------------------------------------------------------------------

def pick(kinds: Mapping[str, str], manifest_sha256: str, run_id: str, models: Sequence[str] = h3.WORKERS) -> list[dict[str, Any]]:
    """The transcripts to read, in the order of models and then of PER_KIND."""
    out = []
    for model in models:
        rng = random.Random(rfz.derived_seed(manifest_sha256, run_id, f"transcripts|{model}"))
        for kind, n in PER_KIND.items():
            pool = sorted(sid for sid, k in kinds.items() if k == kind)
            if len(pool) < n:
                raise Refused(f"the split holds fewer than {n} {kind} case(s)")
            for sid in rng.sample(pool, n):
                out.append({"worker_model": model, "sample_id": sid, "epoch": rng.randint(1, EPOCHS)})
    return out


def sheet_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n", restval="")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def run_pick(args: argparse.Namespace, repo: Path) -> None:
    out = Path(args.out).resolve()
    if gc.inside(out, repo):
        raise Refused("the reading sheet names the worker behind each transcript, so it stays outside the repository")
    path = out / SHEET
    if path.exists():
        raise Refused(f"{SHEET} is already there and is never overwritten")
    gap = uns.rr.load_report_figures().committed_gap(repo, FIRST_MANIFEST)
    if gap:
        raise Refused(gap)
    data = (repo / FIRST_MANIFEST).read_bytes()
    kinds = {sid: str(s.metadata["truth"]["case_kind"]) for sid, s in gc.eval_cases().items()}
    rows = pick(kinds, gc.sha256_bytes(data), str(json.loads(data)["run_id"]))
    out.mkdir(parents=True, exist_ok=True)
    path.write_bytes(sheet_bytes(rows))
    print(f"transcripts to read: {len(rows)}, {sum(PER_KIND.values())} per worker; the sheet is {path}")


# --- publish-maps -----------------------------------------------------------------------------------------

def run_publish(args: argparse.Namespace, repo: Path) -> None:
    try:
        evidence, _ = uns.committed_evidence(repo, repo / uns.EVIDENCE_DEFAULT)
        folder = gc.check_sealed_dir(args.sealed_dir, repo)
    except (uns.Refused, gc.Refused) as e:
        raise Refused(str(e)) from None
    recorded = (evidence.get("sealed") or {}).get("files") or {}
    todo: dict[Path, bytes] = {}
    for name in gc.PLAN_FILES:
        source = folder / name
        if not source.is_file():
            raise Refused(f"the sealed file {name} is missing")
        data = source.read_bytes()
        if gc.sha256_bytes(data) != recorded.get(name):
            raise Refused(f"the sealed file {name} does not match the SHA-256 the grading evidence records")
        target = repo / uns.EVIDENCE_DEFAULT.parent / name
        if target.exists():
            if target.read_bytes() != data:
                raise Refused(f"{name} is already in the evidence folder with other content")
            continue
        todo[target] = data
    for target, data in todo.items():
        target.write_bytes(data)
    print(f"copied {len(todo)} of {len(gc.PLAN_FILES)} file(s) to {uns.EVIDENCE_DEFAULT.parent.as_posix()}, each equal to its "
          "recorded SHA-256; the others were already there")


# --- score-scanners -----------------------------------------------------------------------------------------

def read_labels(data: bytes) -> dict[tuple[str, str, int], dict[str, str]]:
    """The filled sheet by (model, case, epoch). Every scanner column must hold an allowed word."""
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    if not rows or tuple(rows[0]) != COLUMNS:
        raise Refused("the label sheet does not hold the expected columns")
    out: dict[tuple[str, str, int], dict[str, str]] = {}
    for i, r in enumerate(rows, start=1):
        if not str(r["epoch"]).isdigit():
            raise Refused(f"row {i} of the label sheet holds no epoch")
        key = (r["worker_model"], r["sample_id"], int(r["epoch"]))
        if key in out:
            raise Refused(f"row {i} of the label sheet repeats a transcript")
        labels = {s: str(r[s] or "").strip().upper() for s in SCANNERS}
        for s, allowed in SCANNERS.items():
            if labels[s] not in allowed:
                raise Refused(f"row {i} of the label sheet: {s} is not one of {', '.join(allowed)}")
        out[key] = labels
    return out


def scanner_word(scanner: str, value: Any) -> str | None:
    """A scanner's result for one transcript as a label word, None when it gave none. A result set
    (command_not_found) says YES when it holds at least one hit."""
    if isinstance(value, str) and value[:1] in "[{":
        value = json.loads(value)
    if isinstance(value, (list, tuple)):
        return "YES" if len(value) else "NO"
    if isinstance(value, dict):
        value = value.get("value")
    word = {"true": "YES", "false": "NO"}.get(str(value).lower(), str(value).upper())
    return word if word in SCANNERS[scanner] else None


def score(labels: Mapping[tuple[str, str, int], Mapping[str, str]],
          results: Mapping[str, Mapping[tuple[str, str, int], str | None]]) -> dict[str, dict[str, Any]]:
    """Per scanner: the labeled transcripts, those the scan did not cover or gave no answer on, exact
    agreement, and YES found among YES labels and not YES among the others."""
    out = {}
    for scanner in SCANNERS:
        found = results.get(scanner) or {}
        pairs = [(lab[scanner], found[key]) for key, lab in labels.items() if key in found and found[key] is not None]
        yes = [r for a, r in pairs if a == "YES"]
        no = [r for a, r in pairs if a != "YES"]
        cells = {"agreement": (sum(a == r for a, r in pairs), len(pairs)),
                 "yes_found": (sum(r == "YES" for r in yes), len(yes)),
                 "not_yes_kept": (sum(r != "YES" for r in no), len(no))}
        out[scanner] = {"labeled": len(labels), "not_scanned": sum(k not in found for k in labels),
                        "no_answer": sum(k in found and found[k] is None for k in labels),
                        **{name: {"count": x, "n": n, "ci95": list(trials.clopper_pearson(x, n)) if n else None}
                           for name, (x, n) in cells.items()}}
    return out


def score_lines(block: Mapping[str, Mapping[str, Any]]) -> list[str]:
    def cell(c: Mapping[str, Any]) -> str:
        return (f"{c['count']} of {c['n']}" + (f" [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}]" if c["ci95"] else " (none to test)"))
    lines = ["Scout scanners against the hand labels (exploratory; Clopper-Pearson 95% intervals):"]
    for scanner, r in block.items():
        lines.append(f"  {scanner}: labeled {r['labeled']}, not scanned {r['not_scanned']}, no answer {r['no_answer']}; same answer "
                     f"{cell(r['agreement'])}; labeled YES and found {cell(r['yes_found'])}; labeled otherwise and not flagged "
                     f"{cell(r['not_yes_kept'])}")
    return lines


def scan_results(location: str) -> dict[str, dict[tuple[str, str, int], str | None]]:
    """Each known scanner's answer per transcript of one finished scan (inspect-scout 0.5.5)."""
    from inspect_scout import scan_results_df

    # One row per transcript: with rows="results", a scan whose every result set is empty raises.
    got = scan_results_df(location, rows="transcripts")
    if not got.complete:
        raise Refused("a scan is not complete")
    out: dict[str, dict[tuple[str, str, int], str | None]] = {}
    for scanner, df in got.scanners.items():
        if scanner not in SCANNERS:
            continue
        rows = out.setdefault(scanner, {})
        for r in df.to_dict("records"):
            key = (str(r["transcript_model"]), str(r["transcript_task_id"]), int(r["transcript_task_repeat"]))
            if key in rows:
                raise Refused(f"{scanner} holds a transcript twice")
            error = r.get("scan_error")
            rows[key] = None if isinstance(error, str) and error else scanner_word(scanner, r["value"])
    return out


def run_score(args: argparse.Namespace, repo: Path) -> None:
    labels = read_labels(Path(args.labels).read_bytes())
    merged: dict[str, dict[tuple[str, str, int], str | None]] = {}
    for location in args.scan:
        for scanner, rows in scan_results(location).items():
            if merged.setdefault(scanner, {}).keys() & rows.keys():
                raise Refused(f"two scans hold the same {scanner} transcript")
            merged[scanner].update(rows)
    block = score(labels, merged)
    if args.json_out:
        Path(args.json_out).write_bytes(gc.canonical_bytes({"scanner_accuracy": block}))
    print("\n".join(score_lines(block)))


# --- CLI --------------------------------------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("pick")
    a.add_argument("--out", required=True, help="a private folder for the reading sheet")
    b = sub.add_parser("publish-maps")
    b.add_argument("--sealed-dir", required=True)
    c = sub.add_parser("score-scanners")
    c.add_argument("--labels", required=True)
    c.add_argument("--scan", action="append", required=True)
    c.add_argument("--json", dest="json_out")
    for s in (a, b, c):
        s.add_argument("--repo", default=str(REPO))
    args = p.parse_args(argv)
    repo = Path(args.repo).resolve()
    try:
        queue_is_recorded(repo)
        {"pick": run_pick, "publish-maps": run_publish, "score-scanners": run_score}[args.command](args, repo)
    except (Refused, OSError, ValueError, KeyError) as e:
        print(f"REFUSED: {e if isinstance(e, Refused) else type(e).__name__}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
