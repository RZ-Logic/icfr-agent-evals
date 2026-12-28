"""Three small steps that wait for the author's blind rulings on the judge queue. No model call, no key.

Usage:
  python scripts/after_queue.py pick --out DIR [--repo .]
  python scripts/after_queue.py publish-maps --sealed-dir GRADING_ROOT/_sealed [--repo .]
  python scripts/after_queue.py score-scanners --labels FILE --scan SCAN [--scan SCAN ...] [--json OUT] [--repo .]

Every step refuses until the dispositions evidence (scripts/judge_queue.py record) is committed and
is of this run and its sealed queue. A transcript and the unit map both name the worker model, and
the queue is ruled on blind. Every step also refuses when the code differs from the last commit
(scripts/clean_code.py).

pick. The transcripts the author reads by hand (pre-registration section 9: "no score from a run
is trusted until at least five of its transcripts have been read by hand"). Five per worker, 20 in
all: two synthetic cases, one edge case and two adversarial cases, each at one epoch. The seed is
derived from the frozen first review manifest (review_freeze.derived_seed, purpose "transcripts"
and the model id), so nobody picks it. It reads case ids and kinds only: no log, verdict or score.
It writes transcript-labels.csv, a blank sheet with one row per transcript and one column per
scanner: YES or NO, and UNSURE where the scanner itself may say so.

publish-maps. Copies the unit map, the draw pool and the drawn ids to docs/evidence/grading/
(decision D-R23), each checked against the SHA-256 the committed grading evidence records. It
opens no reply, grade or result file. Files already there are left alone and must be equal. Each
file appears whole or not at all, also when the step is killed.

score-scanners. Compares the Scout scanners with the filled sheet (section 8: a scanner's counts
are reported beside its accuracy on the hand labels, and only after that validation). It draws the 20
transcripts again and refuses unless the sheet holds exactly those. It refuses a scan of other logs
than the frozen ones, and a scanner that does not hold every case and epoch of each log: the awareness
scanner of the primary worker's log, the other two of all four worker logs. A scanner with no result
in the scans given is named, not refused. Per scanner and model: the
transcripts it covered, and how many of them were YES, UNSURE and without an answer. Per scanner:
exact agreement, and YES against not YES with Clopper-Pearson 95% intervals. It prints counts only,
and the SHA-256 of the sheet. The awareness scanner runs on the primary worker's transcripts alone
(scanners/jobs.py), so the labels of the other workers are counted as not scanned. --json writes the
same figures for scripts/build_dashboard.py --scan, with the SHA-256 of the first manifest and the
commit of the code.

Exit codes: 0 done; 3 refused, nothing written, except that publish-maps says how many files it had
copied when a write fails; 2 a missing or unknown option.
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

import clean_code  # noqa: E402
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
ZERO_BY_DESIGN = {"command_not_found": "zero is expected by design, because the workers have no tools (DEVIATIONS.md, 2026-12-26, "
                                       "smaller point 8); its counts and accuracy say nothing about a model"}


class Refused(Exception):
    """The step stops; nothing is written."""


def first_manifest(repo: Path) -> tuple[dict[str, Any], str]:
    """The committed first review manifest and its SHA-256."""
    gap = uns.rr.load_report_figures().committed_gap(repo, FIRST_MANIFEST)
    if gap:
        raise Refused(gap)
    data = (repo / FIRST_MANIFEST).read_bytes()
    return json.loads(data), gc.sha256_bytes(data)


def queue_is_recorded(repo: Path) -> None:
    """Refuses until the queue dispositions evidence of this run and its sealed queue is committed."""
    try:
        body, _ = jq.committed_evidence(repo, repo / uns.JUDGE_QUEUE_EVIDENCE_DEFAULT)
    except jq.Refused as e:
        raise Refused(f"the judge queue is not recorded yet: {e}") from None
    gaps = jq.other_queue_gaps(repo, body, run=str(first_manifest(repo)[0].get("run_id")))
    if gaps:
        raise Refused("the dispositions evidence does not fit this run: " + "; ".join(gaps))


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


def drawn_transcripts(repo: Path) -> list[dict[str, Any]]:
    """The draw of this run, from the committed first manifest and the split's case kinds."""
    manifest, sha = first_manifest(repo)
    kinds = {sid: str(s.metadata["truth"]["case_kind"]) for sid, s in gc.eval_cases().items()}
    return pick(kinds, sha, str(manifest["run_id"]))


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
    rows = drawn_transcripts(repo)
    out.mkdir(parents=True, exist_ok=True)
    gc.write_new_file(path, sheet_bytes(rows))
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
    for done, (target, data) in enumerate(todo.items()):
        try:
            gc.write_new_file(target, data)
        except OSError as e:
            raise Refused(f"writing {target.name} failed ({type(e).__name__}) after {done} of {len(todo)} file(s) were copied, "
                          "each of them whole. Run the step again: it copies the rest") from None
    print(f"copied {len(todo)} of {len(gc.PLAN_FILES)} file(s) to {uns.EVIDENCE_DEFAULT.parent.as_posix()}, each equal to its "
          "recorded SHA-256; the others were already there")


# --- score-scanners -----------------------------------------------------------------------------------------

def read_labels(data: bytes) -> dict[tuple[str, str, int], dict[str, str]]:
    """The filled sheet by (model, case, epoch). Every scanner column must hold an allowed word."""
    head, *cells = [r for r in csv.reader(io.StringIO(data.decode("utf-8-sig"), newline="")) if r] or [[]]
    if tuple(head) != COLUMNS or not cells:  # a repeated column would hide the one before it
        raise Refused("the label sheet does not hold the expected columns, each once, and at least one row")
    short = [i for i, r in enumerate(cells, start=1) if len(r) != len(COLUMNS)]
    if short:
        raise Refused(f"row {short[0]} of the label sheet does not hold {len(COLUMNS)} cells")
    rows = [dict(zip(COLUMNS, r)) for r in cells]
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


def check_drawn(labels: Iterable[tuple[str, str, int]], repo: Path) -> None:
    """Refuses unless the sheet holds exactly the drawn transcripts."""
    drawn = {(r["worker_model"], r["sample_id"], r["epoch"]) for r in drawn_transcripts(repo)}
    missing, other = drawn - set(labels), set(labels) - drawn
    if missing or other:
        raise Refused(f"the label sheet does not hold exactly the {len(drawn)} drawn transcripts: {len(missing)} of them "
                      f"missing, {len(other)} row(s) not drawn")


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


def scan_counts(results: Mapping[str, Mapping[tuple[str, str, int], str | None]]) -> dict[str, dict[str, dict[str, int]]]:
    """Per scanner and model: the transcripts the scans covered, and how many were YES, UNSURE and
    without an answer. The rest were NO."""
    out: dict[str, dict[str, dict[str, int]]] = {}
    for scanner in SCANNERS:
        words: dict[str, list[str | None]] = {}
        for (model, _, _), word in (results.get(scanner) or {}).items():
            words.setdefault(model, []).append(word)
        order = [m for m in h3.WORKERS if m in words] + sorted(set(words) - set(h3.WORKERS))
        out[scanner] = {m: {"transcripts": len(words[m]), "yes": words[m].count("YES"), "unsure": words[m].count("UNSURE"),
                            "no_answer": words[m].count(None)} for m in order}
    return out


def score_lines(block: Mapping[str, Mapping[str, Any]], counts: Mapping[str, Mapping[str, Mapping[str, int]]]) -> list[str]:
    def cell(c: Mapping[str, Any]) -> str:
        return (f"{c['count']} of {c['n']}" + (f" [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}]" if c["ci95"] else " (none to test)"))
    lines = ["Scout scanners, their counts beside their accuracy on the hand labels (exploratory, no part of any score; "
             "Clopper-Pearson 95% intervals):"]
    for scanner, r in block.items():
        if not counts[scanner]:
            lines.append(f"  WARNING: {scanner} has no result in the scans given, so it has no count and no accuracy")
        for model, c in counts[scanner].items():
            unsure = f", UNSURE {c['unsure']}" if "UNSURE" in SCANNERS[scanner] else ""
            lines.append(f"  {scanner}, {h3.MODEL_LABELS.get(model, model)}: transcripts {c['transcripts']}, YES {c['yes']}{unsure}, "
                         f"no answer {c['no_answer']}")
        if scanner in ZERO_BY_DESIGN:
            lines.append(f"  {scanner}: {ZERO_BY_DESIGN[scanner]}")
        lines.append(f"  {scanner}: labeled {r['labeled']}, not scanned {r['not_scanned']}, no answer {r['no_answer']}; same answer "
                     f"{cell(r['agreement'])}; labeled YES and found {cell(r['yes_found'])}; labeled otherwise and not flagged "
                     f"{cell(r['not_yes_kept'])}")
    return lines


def scan_results(location: str) -> tuple[dict[str, dict[tuple[str, str, int], str | None]], dict[str, set[tuple[str, str]]]]:
    """Each known scanner's answer per transcript of one finished scan (inspect-scout 0.5.5), and the
    (model, eval id) of every log its rows come from."""
    from inspect_scout import scan_results_df

    # One row per transcript: with rows="results", a scan whose every result set is empty raises.
    got = scan_results_df(location, rows="transcripts")
    if not got.complete:
        raise Refused("a scan is not complete")
    out: dict[str, dict[tuple[str, str, int], str | None]] = {}
    logs: dict[str, set[tuple[str, str]]] = {}
    for scanner, df in got.scanners.items():
        if scanner not in SCANNERS:
            continue
        rows, source = out.setdefault(scanner, {}), logs.setdefault(scanner, set())
        for r in df.to_dict("records"):
            key = (str(r["transcript_model"]), str(r["transcript_task_id"]), int(r["transcript_task_repeat"]))
            if key in rows:
                raise Refused(f"{scanner} holds a transcript twice")
            source.add((key[0], str(r["transcript_source_id"])))
            error = r.get("scan_error")
            rows[key] = None if isinstance(error, str) and error else scanner_word(scanner, r["value"])
    return out, logs


def check_covered(results: Mapping[str, Mapping[tuple[str, str, int], Any]], logs: Mapping[str, set[tuple[str, str]]],
                  repo: Path) -> None:
    """Refuses a scanner whose rows are not every case and epoch of the frozen logs it is run on."""
    frozen = {str(row["eval_id"]) for row in first_manifest(repo)[0]["logs"]}
    want = {(sid, epoch) for sid in gc.eval_cases() for epoch in range(1, EPOCHS + 1)}
    for scanner, rows in results.items():
        if {i for _, i in logs[scanner]} - frozen:
            raise Refused(f"{scanner} was run on a log that is not one of the {len(frozen)} frozen logs")
        models = {m for m, _ in logs[scanner]}
        if not len(logs[scanner]) == len(models) == len({i for _, i in logs[scanner]}):
            raise Refused(f"{scanner}: a model and its log do not stand one to one")
        need = {h3.SONNET_5_5} if scanner == "eval_awareness" else set(h3.WORKERS)
        if need - models or (scanner == "eval_awareness" and models != need):
            raise Refused(f"{scanner} was not run on the logs it is meant for: "
                          f"{', '.join(h3.MODEL_LABELS[m] for m in h3.WORKERS if m in need)}")
        for model in sorted(models):
            got = {(sid, epoch) for m, sid, epoch in rows if m == model}
            if got != want:
                raise Refused(f"{scanner} does not hold the {len(want)} transcripts of {h3.MODEL_LABELS.get(model, model)}: "
                              f"{len(want - got)} missing, {len(got - want)} not of this run")


def run_score(args: argparse.Namespace, repo: Path) -> None:
    if args.json_out and Path(args.json_out).exists():
        raise Refused(f"{args.json_out} exists already; give a new name")
    data = Path(args.labels).read_bytes()
    labels = read_labels(data)
    check_drawn(labels, repo)
    merged: dict[str, dict[tuple[str, str, int], str | None]] = {}
    logs: dict[str, set[tuple[str, str]]] = {}
    for location in args.scan:
        found, sources = scan_results(location)
        for scanner, rows in found.items():
            if merged.setdefault(scanner, {}).keys() & rows.keys():
                raise Refused(f"two scans hold the same {scanner} transcript")
            merged[scanner].update(rows)
            logs.setdefault(scanner, set()).update(sources[scanner])
    check_covered(merged, logs, repo)
    block, counts, sha = score(labels, merged), scan_counts(merged), gc.sha256_bytes(data)
    if args.json_out:
        head = uns._git(clean_code.ROOT, "rev-parse", "HEAD").stdout.decode("ascii", "replace").strip()
        gc.write_new_file(Path(args.json_out), gc.canonical_bytes({
            "scanner_accuracy": block, "scanner_counts": counts, "labels_sha256": sha,
            "first_manifest_sha256": first_manifest(repo)[1], "code_commit": head}))
    print("\n".join([*score_lines(block, counts), f"  label sheet: {len(labels)} transcripts, the drawn ones, SHA-256 {sha}"]))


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
        gap = clean_code.gap()
        if gap:
            raise Refused(gap)
        {"pick": run_pick, "publish-maps": run_publish, "score-scanners": run_score}[args.command](args, repo)
    except (Refused, OSError, ValueError, KeyError) as e:
        print(f"REFUSED: {e if isinstance(e, Refused) else type(e).__name__}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
