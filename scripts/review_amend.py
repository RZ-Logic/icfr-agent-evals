"""Amendments to a frozen review record (pre-registration section 8, decision D-M). NO API key, no model call.

Usage:
  python scripts/review_amend.py validate --packet-dir D --second-look-dir D2 [--blind-check-dir D3] --filled A.csv
         --reviewer NAME --date YYYY-MM-DD [--unresolved N] [--repo .]
  python scripts/review_amend.py record   (the same arguments)

Section 8: "A verdict is never edited after the freeze. A correction is an `amendments.csv`
row in the private record (unit id, old and new verdict, reason, date), with a new manifest
commit that writes the amendment's own manifest file and never touches the frozen manifest."

`validate` refuses unless the first record matches its frozen manifest, both freezes pass
their checks, and every row names one packet unit once, repeats that unit's frozen verdict
exactly, changes it to an answer the packet allows, and gives a reason, the first reviewer's
name and a date from the second look's date to --date. A code audit row is refused: the second
look holds none. `record` runs the same checks, then writes amendments.csv into the packet
folder and docs/evidence/reviews/<run-id>-amendment-1-manifest.json. The manifest holds counts
and hashes only: no unit id, case, narrative, reason or worker run. Neither file is ever
overwritten, and no frozen file is touched. It never runs a git command that changes anything:
the author commits the manifest alone, with the printed trailer.

The frozen verdicts stay of record. This script computes no figure. `amended_record` gives the
record with the amendments applied, for the amended figures a run report shows beside the
frozen ones.

--unresolved is the number of second-look disagreements the re-check left open; no row is
written for them, and the first verdict stands. Every other disagreement either has a row or
kept its first verdict, so amended and unresolved disagreements together never exceed the
disagreements the second look counted.

Exit codes: 0 done; 3 refused (every gap found is listed, and nothing is written).
"""

from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from icfr_agent_evals import review_schema as rs  # noqa: E402


def _load_review_freeze() -> Any:
    path = Path(__file__).resolve().parent / "review_freeze.py"
    existing = sys.modules.get("review_freeze")
    if existing is not None and Path(getattr(existing, "__file__", "") or "").resolve() == path:
        return existing
    spec = importlib.util.spec_from_file_location("review_freeze", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["review_freeze"] = mod
    spec.loader.exec_module(mod)
    return mod


rf = _load_review_freeze()
Refused = rf.Refused

# old_* repeat the frozen row; sentence and error_type are used by a whole-narrative wrong only.
AMENDMENT_COLUMNS: tuple[str, ...] = (
    "unit_id", "row_kind", "old_verdict", "old_sentence", "old_error_type",
    "new_verdict", "new_sentence", "new_error_type", "reason", "reviewer", "date",
)
AMENDMENTS_FILE = "amendments.csv"
STATEMENT = ("The frozen verdicts stay of record. These amendments were recorded after the second-look freeze "
             "and before any review-settled figure of the run was computed.")


def _today() -> date:
    return rf.latest_local_date(datetime.now(timezone.utc))


def amendment_manifest_rel(run_id: str) -> str:
    return f"docs/evidence/reviews/{run_id}-amendment-1-manifest.json"


def amended_row(frozen: Mapping[str, str], amendment: Mapping[str, str]) -> dict[str, str]:
    """The frozen RB-7 row with the amendment's verdict, reason, reviewer and date. A finding
    keeps its routed sentence and route reason; a narrative takes the new sentence and type."""
    row = {**frozen, "verdict": amendment["new_verdict"], "note": amendment["reason"],
           "reviewer": amendment["reviewer"], "date": amendment["date"]}
    if frozen["row_kind"] == "narrative":
        row["sentence"], row["reason"] = amendment["new_sentence"], amendment["new_error_type"]
    return row


def amendment_gaps(rec: Any, rows: Sequence[Mapping[str, str]], *, reviewer: str, not_before: date | None,
                   until: date | None) -> list[str]:
    """Every gap of the rows against the frozen record; [] when they can be recorded."""
    if not rows:
        return ["the amendments file holds no row"]
    frozen = {r["unit_id"]: r for r in rec.rows}
    gaps: list[str] = []
    for uid, n in sorted(Counter(r["unit_id"] for r in rows).items()):
        if n > 1:
            gaps.append(f"unit {uid} has {n} amendment rows")
    for row in rows:
        uid = row["unit_id"]
        unit, old = rec.units.get(uid), frozen.get(uid)
        if unit is None or old is None:
            gaps.append(f"unit {uid!r} is not in the frozen record")
            continue
        kind = unit["row_kind"]
        if row["row_kind"] != kind:
            gaps.append(f"unit {uid}: row_kind is {row['row_kind']!r}, the record says {kind!r}")
            continue
        if kind not in ("finding", "narrative"):
            gaps.append(f"unit {uid}: a {kind} row is not amended here")
            continue
        narrative = kind == "narrative"
        want = (old["verdict"], old["sentence"] if narrative else "", old["reason"] if narrative else "")
        if (row["old_verdict"], row["old_sentence"], row["old_error_type"]) != want:
            gaps.append(f"unit {uid}: the old verdict is not the frozen one")
        if not narrative and (row["new_sentence"] or row["new_error_type"]):
            gaps.append(f"unit {uid}: a finding takes no sentence or error type")
        if (row["new_verdict"], row["new_sentence"], row["new_error_type"]) == want:
            gaps.append(f"unit {uid}: the new verdict is the frozen one")
        if row["new_verdict"] == "not_reviewed":
            gaps.append(f"unit {uid}: an amendment gives a verdict, never not_reviewed")
        if not row["reason"].strip():
            gaps.append(f"unit {uid}: reason blank")
        new = amended_row(old, row)
        check = rf._validate_narrative if narrative else rf._validate_finding
        gaps.extend(check(uid, unit, new))
        gaps.extend(rf._validate_common(uid, new, reviewer, until, not_before))
    return gaps


def amended_record(rec: Any, rows: Sequence[Mapping[str, str]]) -> Any:
    """A new record with the amendments applied; the frozen record is not changed."""
    by_id = {r["unit_id"]: r for r in rows}
    return replace(rec, rows=tuple(amended_row(r, by_id[r["unit_id"]]) if r["unit_id"] in by_id else r
                                   for r in rec.rows))


def _transitions(rows: Sequence[Mapping[str, str]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for kind in ("finding", "narrative"):
        counts = Counter(f"{r['old_verdict']} to {r['new_verdict']}" for r in rows if r["row_kind"] == kind)
        out[kind] = dict(sorted(counts.items()))
    return out


def _disagreement_units(rec: Any, d2: Path) -> list[set[str]]:
    """One set of unit ids per disagreement the second look counted (per worker run): the
    drawn narrative and every finding on it."""
    result = rf._read_json(d2 / rf.SECOND_LOOK_RESULT_FILE)
    units = rf.second_look_units(rec)
    out: list[set[str]] = []
    for run, block in result["runs"].items():
        on = {u["first_unit_id"]: {u["first_unit_id"], *u["finding_unit_ids"]} for u in units.get(run, ())}
        for uid in block["disagreeing_first_unit_ids"]:
            if uid not in on:
                raise Refused("a disagreement in the second-look result is not a second-look unit of its run")
            out.append(on[uid])
    return out


def prepare(args: Any, *, freeze_check: Any = None) -> tuple[Any, list[dict[str, str]], dict]:
    """Run every check. Returns (frozen record, rows, manifest payload) or raises Refused."""
    d, d2, repo = Path(args.packet_dir), Path(args.second_look_dir), Path(args.repo)
    man, mbytes, mpath, gaps = rf.check_record_files(str(d), repo=str(repo), manifest=None)
    run_id = str(man.get("run_id", ""))
    pr = rf.load_pilot_report()
    if freeze_check is None:
        more, first_commit = pr.freeze_commit_gaps(repo, mpath, mbytes, man, None)
        gaps.extend(more)
        _, _, more = rf.check_second_look_freeze(repo=str(repo), first_manifest_path=mpath,
                                                 first_freeze_commit=first_commit, second_look_dir=d2,
                                                 blind_check_dir=args.blind_check_dir)
    else:  # tests give a stand-in: the two freeze checks have tests of their own
        more = freeze_check()
    gaps.extend(more)
    if args.reviewer != man.get("reviewer"):
        gaps.append(f"--reviewer {args.reviewer!r} is not the first record's reviewer")
    until = rf._parse_date(args.date)
    if until is None:
        gaps.append(f"--date {args.date!r} is not YYYY-MM-DD")
    elif until > _today():
        gaps.append(f"--date {args.date} is after today")
    if gaps:
        raise Refused(gaps)
    sl_path = repo / rf.second_look_manifest_rel(run_id)
    sl_man = rf._read_json(sl_path)
    rec = rf.load_frozen_record(str(d))
    try:
        rows = rs.read_csv(args.filled, AMENDMENT_COLUMNS)
    except (OSError, ValueError) as e:
        raise Refused(f"cannot read the amendments file: {e}") from e
    gaps.extend(amendment_gaps(rec, rows, reviewer=args.reviewer, not_before=rf._parse_date(str(sl_man.get("date"))),
                               until=until))
    found = _disagreement_units(rec, d2)
    row_ids = {r["unit_id"] for r in rows}
    disagreements, on_disagreement = len(found), sum(1 for ids in found if ids & row_ids)
    outside = len(row_ids - set().union(*found))
    if args.unresolved < 0:
        gaps.append("--unresolved is negative")
    if on_disagreement + args.unresolved > disagreements:
        gaps.append(f"{on_disagreement} amended disagreement(s) plus {args.unresolved} unresolved is more than the "
                    f"{disagreements} the second look counted")
    if gaps:
        raise Refused(gaps)
    payload = {
        "manifest_version": "1", "kind": "review_amendment", "run_id": run_id, "amendment": 1,
        "first_manifest_sha256": rs.sha256_file(mpath), "second_look_manifest_sha256": rs.sha256_file(sl_path),
        "private_files": {}, "rows": len(rows), "transitions": _transitions(rows),
        "second_look_disagreements": disagreements, "disagreements_amended": on_disagreement,
        "disagreements_unresolved": args.unresolved, "rows_outside_disagreements": outside,
        "disagreements_first_verdict_kept": disagreements - on_disagreement - args.unresolved,
        "reviewer": args.reviewer, "date": args.date, "statement": STATEMENT,
    }
    return rec, rows, payload


def _print_counts(payload: Mapping[str, Any]) -> None:
    print(f"{payload['rows']} amendment(s): {payload['transitions']}")
    print(f"second-look disagreements {payload['second_look_disagreements']}: amended "
          f"{payload['disagreements_amended']}, unresolved {payload['disagreements_unresolved']}, first verdict kept "
          f"{payload['disagreements_first_verdict_kept']}")


def _validate(args: Any) -> int:
    _, _, payload = prepare(args)
    _print_counts(payload)
    return rf.EXIT_OK


def _record(args: Any, *, freeze_check: Any = None) -> int:
    _, rows, payload = prepare(args, freeze_check=freeze_check)
    private = Path(args.packet_dir) / AMENDMENTS_FILE
    public = Path(args.repo) / amendment_manifest_rel(payload["run_id"])
    taken = [f"{p.name} already exists; it is never overwritten" for p in (private, public) if p.exists()]
    if taken:
        raise Refused(taken)
    try:
        rs.write_csv(private, AMENDMENT_COLUMNS, rows)
        payload["private_files"] = {AMENDMENTS_FILE: rs.sha256_file(private)}
        rf._write_json(public, payload)
    except BaseException:
        for p in (private, public):  # neither existed before this call
            p.unlink(missing_ok=True)
        raise
    _print_counts(payload)
    print(public)
    print(rf.trailer(args.reviewer, args.date))
    return rf.EXIT_OK


COMMANDS = {"validate": _validate, "record": _record}


def parser() -> Any:
    p = rf._Parser(description="Amendments to a frozen review record; no model call")
    sub = p.add_subparsers(dest="command", required=True, parser_class=rf._Parser)
    for name in COMMANDS:
        s = sub.add_parser(name)
        s.add_argument("--packet-dir", required=True)
        s.add_argument("--second-look-dir", required=True)
        s.add_argument("--blind-check-dir", default=None)
        s.add_argument("--filled", required=True)
        s.add_argument("--reviewer", required=True)
        s.add_argument("--date", required=True)
        s.add_argument("--unresolved", type=int, default=0)
        s.add_argument("--repo", default=".")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except Refused as e:
        print(f"REFUSED: {len(e.gaps)} gap(s)", file=sys.stderr)
        for gap in e.gaps:
            print(f"  - {gap}", file=sys.stderr)
        return rf.EXIT_REFUSED
    except Exception as e:  # an unreadable input must never read as a record
        print(f"REFUSED: {type(e).__name__}: {e}", file=sys.stderr)
        return rf.EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
