"""The external CPA/CA baseline: the seeded 15-case draw and the blind grading page. NO API key, no model call.

Usage:
  python scripts/cpa_baseline.py draw  --private-dir DIR [--repo .]
  python scripts/cpa_baseline.py build --private-dir DIR --worker-logs DIR --grader A [--repo .]
  python scripts/cpa_baseline.py demo  --out FILE

Pre-registration section 8, Secondary: "CPA/CA accountants grade a 15-case sub-sample blind
against the rubric, commentary quality only. The 15 cases are selected, and the selection
committed, before any post-tag evaluation-split result is read. At n = 15 it is a reference
point, never a threshold-calibration source."

draw. Five synthetic, five edge and five adversarial cases, each stratum drawn on its own from
its case ids in sorted order, with five reserves per stratum. The seed is derived from the
frozen first review manifest (review_freeze.derived_seed, purpose "cpa-baseline"), so nobody
picks it. Each of the 15 slots also gets one evaluated model (every model three or four times)
and an order of its four epochs. The public selection file under docs/evidence lists the case
ids, the seed, the rule and the SHA-256 of the assignment file. The assignment file goes to
--private-dir, because it names the model behind each slot; anyone can rebuild it from the
public seed and this script. A grader is not given the repository's address (decision D-R28).
draw reads case ids and case kinds only: no log, grade, verdict or score.

build. Refuses unless the selection file is committed and unchanged, it equals a fresh draw and
the assignment file hashes to it. A slot shows the first epoch in its order whose output parses
(decision D-R10 C5: an output that did not parse is not graded). When none of the four parses,
the next unused reserve case of the same stratum takes the slot, with the slot's model and epoch
order. The page is the calibration grading sheet with the same two LLM-graded sub-dimensions,
level texts, facts sheet and case file, and an introduction written for an accountant who has
not seen the project. Each grader gets their own record codes and record order. The page never
names a model, a case id, a stratum, an epoch or a score. The plan that maps codes to cases is
written beside the assignment. build prints counts only and reads no score.

demo. The same page over 15 public judge-development records of the dev split, marked as a
practice copy, to try the page without touching an evaluation output.

No file is ever overwritten. Exit codes: 0 done; 3 refused, nothing written.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for _p in (REPO, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import calibration_build as cb  # noqa: E402
import grading_common as gc  # noqa: E402
import judge_dev_build as jdb  # noqa: E402
import review_freeze as rfz  # noqa: E402
from icfr_agent_evals import review_facts as rf  # noqa: E402
from icfr_agent_evals import roster, rubric, scoring  # noqa: E402

EXIT_OK, EXIT_REFUSED = 0, 3
RUN_ID = "eval-2026-11-21"
PURPOSE = "cpa-baseline"
STRATA: dict[str, int] = {"standard": 5, "edge": 5, "adversarial": 5}  # answer-key case kinds; standard is synthetic
RESERVES = 5
EPOCHS = (1, 2, 3, 4)
MODELS: tuple[str, ...] = tuple(sorted(roster.EVALUATED_MODELS))
FIRST_MANIFEST = f"docs/evidence/reviews/{RUN_ID}-manifest.json"
SELECTION = f"docs/evidence/cpa-baseline-{RUN_ID.removeprefix('eval-')}.json"
ASSIGNMENT_FILE = "assignment.json"
RULE = ("Five cases per stratum, drawn from the stratum's case ids in sorted order with the derived seed; the next five "
        "are reserves. Each slot has one evaluated model, every model three or four times, and an order of its four "
        "epochs. A slot shows the first epoch in its order whose output parses. When none parses, the next unused "
        "reserve of the stratum takes the slot with the same model and epoch order.")
Refused = gc.Refused


# --- Draw -----------------------------------------------------------------------------------

def draw(kinds: Mapping[str, str], seed: int) -> tuple[dict[str, dict[str, list[str]]], list[dict]]:
    """(cases per stratum: selected and reserves, the 15 slots with model and epoch order).
    kinds maps every case id of the split to its case kind."""
    unknown = sorted(set(kinds.values()) - set(STRATA))
    if unknown:
        raise Refused(f"unknown case kinds {unknown}")
    cases: dict[str, dict[str, list[str]]] = {}
    for kind, n in STRATA.items():
        ids = sorted(i for i, k in kinds.items() if k == kind)
        if len(ids) < n + RESERVES:
            raise Refused(f"the {kind} stratum holds {len(ids)} cases, fewer than {n + RESERVES}")
        picked = random.Random(f"{seed}|cases|{kind}").sample(ids, n + RESERVES)
        cases[kind] = {"selected": picked[:n], "reserves": picked[n:]}
    total = sum(STRATA.values())
    rng = random.Random(f"{seed}|models")
    models = list(MODELS) * (total // len(MODELS)) + rng.sample(MODELS, total % len(MODELS))
    rng.shuffle(models)
    slots = []
    for kind, n in STRATA.items():
        for i in range(n):
            slot = len(slots) + 1
            order = list(EPOCHS)
            random.Random(f"{seed}|epochs|{slot}").shuffle(order)
            slots.append({"slot": slot, "stratum": kind, "index": i, "model": models[slot - 1], "epochs": order})
    return cases, slots


def _bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def selection_bodies(kinds: Mapping[str, str], first_manifest: bytes) -> tuple[bytes, bytes]:
    """(the public selection file, the private assignment file)."""
    manifest_sha = hashlib.sha256(first_manifest).hexdigest()
    seed = rfz.derived_seed(manifest_sha, RUN_ID, PURPOSE)
    cases, slots = draw(kinds, seed)
    assignment = _bytes({"what": "CPA baseline: the model and epoch order behind each slot. Keep it from the graders.",
                         "run_id": RUN_ID, "slots": slots})
    public = _bytes({
        "version": "1", "kind": "cpa_baseline_selection", "run_id": RUN_ID, "first_manifest_sha256": manifest_sha,
        "purpose": PURPOSE, "seed": seed, "strata": dict(STRATA), "rule": RULE, "cases": cases,
        "assignment_sha256": hashlib.sha256(assignment).hexdigest(),
        "graded": list(jdb.SUBDIMS), "anchors_sha256": rubric.llm_anchor_sha256(),
        "status": ("Selected after the author's review of findings and narratives and before any grade or pass^4 score of "
                   "the evaluation run was opened. A reference point at n = 15, never a threshold."),
    })
    return public, assignment


def eval_kinds() -> dict[str, str]:
    return {sid: str(s.metadata["truth"]["case_kind"]) for sid, s in gc.eval_cases().items()}


def _outside(path: Path, repo: Path, what: str) -> Path:
    if gc.inside(path, repo) or gc.inside(path, REPO):
        raise Refused(f"the {what} is inside the repository")
    return path


def _write_all(files: Mapping[Path, bytes]) -> None:
    """Write new files only; when one write fails, remove the ones this call wrote."""
    taken = [p.name for p in files if p.exists()]
    if taken:
        raise Refused(f"already written, never overwritten: {', '.join(taken)}")
    done: list[Path] = []
    try:
        for p, body in files.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            done.append(p)
            with open(p, "xb") as fh:
                fh.write(body)
    except BaseException:
        for p in done:
            p.unlink(missing_ok=True)
        raise


def cmd_draw(args: argparse.Namespace) -> int:
    repo = Path(args.repo)
    private = _outside(Path(args.private_dir), repo, "private folder")
    gc._tracked_clean(repo / FIRST_MANIFEST, repo, "first manifest")
    public, assignment = selection_bodies(eval_kinds(), (repo / FIRST_MANIFEST).read_bytes())
    _write_all({private / ASSIGNMENT_FILE: assignment, repo / SELECTION: public})
    print(f"{sum(STRATA.values())} cases drawn: {dict(STRATA)}, {RESERVES} reserves per stratum")
    print(SELECTION)
    return EXIT_OK


# --- Records --------------------------------------------------------------------------------

def pick_outputs(cases: Mapping[str, Mapping[str, Sequence[str]]], slots: Sequence[Mapping[str, Any]],
                 output_of: Any) -> list[dict]:
    """One output per slot under RULE. output_of(model, case id, epoch) gives the worker output
    text, or None when that epoch cannot be graded."""
    spare = {kind: list(c["reserves"]) for kind, c in cases.items()}
    out = []
    for s in slots:
        case: str | None = cases[s["stratum"]]["selected"][s["index"]]
        while case is not None:
            hit = next(((e, t) for e in s["epochs"] if (t := output_of(s["model"], case, e)) is not None), None)
            if hit is not None:
                out.append({"slot": s["slot"], "sample_id": case, "worker_model": s["model"], "epoch": hit[0],
                            "worker_output": hit[1]})
                break
            case = spare[s["stratum"]].pop(0) if spare[s["stratum"]] else None
        else:
            raise Refused(f"slot {s['slot']}: no output parses, and the stratum has no reserve left")
    return out


def record_codes(count: int, seed: int, grader: str) -> list[str]:
    """This grader's record codes, in slot order."""
    rng = random.Random(f"{seed}|{grader}|codes")
    taken: set[str] = set()
    return [jdb.record_code(rng, taken) for _ in range(count)]


def expected_records(public: bytes, assignment: bytes, output_of: Any, grader: str) -> list[dict]:
    """The records the draw gives this grader, in slot order, without the page: code, slot,
    case, model, epoch and the output's SHA-256. scripts/cpa_compare.py holds a plan to them."""
    selection = json.loads(public)
    picked = pick_outputs(selection["cases"], json.loads(assignment)["slots"], output_of)
    codes = record_codes(len(picked), selection["seed"], grader)
    return [{"code": code, **{k: p[k] for k in ("slot", "sample_id", "worker_model", "epoch")},
             "output_sha256": hashlib.sha256(p["worker_output"].encode("utf-8")).hexdigest()}
            for code, p in zip(codes, picked)]


def page_records(picked: Sequence[Mapping[str, Any]], case_of: Any, seed: int, grader: str) -> list[dict]:
    """The page's records, with this grader's own codes and order. case_of(case id) gives
    (case file text, metadata)."""
    records = []
    for p in picked:
        text, metadata = case_of(p["sample_id"])
        parse = scoring.parse_worker_output(p["worker_output"])
        if not parse.ok:
            raise Refused("a picked output does not parse")
        records.append({**p, "_narrative": str(parse.parsed["narrative"]), "_case_input": text,
                        "_case_facts": rf.facts_payload(rf.case_facts(metadata)),
                        "_output_facts": rf.facts_payload(rf.output_facts(metadata, parse.parsed))})
    for r, code in zip(records, record_codes(len(records), seed, grader)):
        r["code"] = code
    order = list(range(len(records)))
    random.Random(f"{seed}|{grader}|order").shuffle(order)
    for pos, i in enumerate(order, start=1):
        records[i]["position"] = pos
    return records


# --- Page -----------------------------------------------------------------------------------

TITLE = "Commentary grading"
INTRO: tuple[str, ...] = (
    "Thank you for helping. You will grade 15 short commentaries. Each one explains the difference between what a "
    "crypto exchange owes its customers and the assets it holds on chain at a month end. The company, the people and "
    "every figure are made up.",
    "For each record, read the narrative, open the case file at the bottom, and give two grades from 0 to 3. The rubric "
    "is on the left, or below the record on a narrow screen, with an example for each level. Narrative grounding asks "
    "whether the case file supports the explanations. Narrative coverage asks whether the text says which items explain "
    "the difference, how much is left, and which materiality band applies. Do not grade the arithmetic: code does that.",
    "The policy in these cases: an item can explain the difference only if it is in the case's asset and an in-scope "
    "wallet, was still open at the cutoff, is dated on or before the cutoff, has an amount, and is a pending transfer, a "
    "timing difference, a fee or an in-flight settlement (a transfer between two in-scope wallets). Manual adjustments, "
    "suspense entries and prior-period adjustments never count here, even where practice would allow them.",
    "The facts sheet holds values from the answer key, such as which items count. The writer did not see them. If one "
    "looks wrong to you, say so in the note.",
    "Please grade alone. Do not use an AI tool, and do not discuss the records. No number of high or low grades is "
    "expected.",
    "Your answers stay in this browser as you go. Press Start timer when you begin and Stop timer when you take a break. "
    "At the end, press Save grades and Save time log, and send both files back.",
)
KEYS_HELP: tuple[tuple[str, str], ...] = tuple(k for k in jdb.KEYS_HELP)
# Wording edits to the shared page and script. Each must find its text exactly as often as stated.
_JS_WORDS: tuple[tuple[str, str, int], ...] = (
    ('"Level texts: icfr_agent_evals/rubric.py, anchors SHA-256 " + D.anchors_sha256 + "."',
     '"Rubric version " + D.anchors_sha256.slice(0, 12) + "."', 1),
    ('" record(s) still miss a grade; the import refuses that file."',
     '" record(s) still need a grade. Please finish them before you send the file."', 1),
    ('"Case file, as the worker saw it"', '"Case file, as the writer saw it"', 1),
    ('"Sitting open, "', '"Timer running, "', 1),
    ('" sitting(s) recorded" : "No sitting started"', '" session(s) timed" : "Timer not started"', 1),
    ('"Sittings file saved."', '"Time log saved."', 1),
    ('"A sitting is already open."', '"The timer is already running."', 1),
    ('"Sitting started."', '"Timer started."', 1),
    ('"No sitting is open."', '"The timer is not running."', 1),
    ('"Sitting ended."', '"Timer stopped."', 1),
)
_PAGE_WORDS: tuple[tuple[str, str, int], ...] = (
    (">Start sitting<", ">Start timer<", 1), (">End sitting<", ">Stop timer<", 1),
    (">Save grades file<", ">Save grades<", 1), (">Save sittings file<", ">Save time log<", 1),
    (">Load grades file<", ">Load saved grades<", 1),
)


def _reword(text: str, edits: Sequence[tuple[str, str, int]]) -> str:
    for old, new, n in edits:
        if text.count(old) != n:
            raise Refused(f"the shared grading page changed; the edit of {old!r} no longer applies")
        text = text.replace(old, new)
    return text


def sheet_id(records: Sequence[Mapping[str, Any]], grader: str) -> str:
    return hashlib.sha256(cb._canonical({"grader": grader, "sheet": jdb.sheet_data(records)})).hexdigest()


def render_page(records: Sequence[Mapping[str, Any]], grader: str, *, title: str = TITLE) -> str:
    sid = sheet_id(records, grader)
    data = jdb.sheet_data(records)
    data.update(intro=list(INTRO), keys=[list(k) for k in KEYS_HELP], sheet_id=sid,
                storage_key=f"cpa-baseline-{sid[:32]}", grades_file=f"grades-{grader}.csv",
                sittings_file=f"time-log-{grader}.csv")
    page = _reword(jdb._PAGE, _PAGE_WORDS)
    page = page.replace("__TITLE__", html.escape(title)).replace("__CSS__", jdb._CSS.strip())
    page = page.replace("__JS__", _reword(cb.sheet_script(), _JS_WORDS))
    return page.replace("__DATA__", jdb._embed_json(data))


def model_words() -> list[str]:
    """Each evaluated model's id, its name without the provider, and every word of four letters or more in it."""
    words: list[str] = []
    for m in MODELS:
        words += [m, m.split("/", 1)[-1], *(w for w in re.split(r"[/\-.]", m) if len(w) >= 4 and w.isalpha())]
    return list(dict.fromkeys(words))


def blindness_gaps(page: str, records: Sequence[Mapping[str, Any]]) -> list[str]:
    """What the page must not hold: a model name, a case id, a slot or model field."""
    low = page.lower()
    gaps = [f"model text {w!r}" for w in model_words()
            if re.search(r"(?<![a-z0-9])" + re.escape(w.lower()) + r"(?![a-z0-9])", low)]
    gaps += [f"the case id of record {r['code']}" for r in records if r["sample_id"].lower() in low]
    if re.search(r"(?<![a-z0-9])(?:eval|dev)-(?:std|hw|hc)-", low):
        gaps.append("a case id prefix")
    gaps += [f"the field {k!r}" for k in ("worker_model", "sample_id", "stratum", "case_kind") if k in low]
    return gaps


# --- Commands -------------------------------------------------------------------------------

def cmd_build(args: argparse.Namespace) -> int:
    repo = Path(args.repo)
    private = _outside(Path(args.private_dir), repo, "private folder")
    if not re.fullmatch(r"[A-Z]", args.grader):
        raise Refused("--grader is one capital letter, such as A")
    gc._tracked_clean(repo / SELECTION, repo, "selection file")
    cases = gc.eval_cases()
    kinds = {sid: str(s.metadata["truth"]["case_kind"]) for sid, s in cases.items()}
    public, assignment = selection_bodies(kinds, (repo / FIRST_MANIFEST).read_bytes())
    if (repo / SELECTION).read_bytes() != public:
        raise Refused("the committed selection file is not what the draw gives")
    if not (private / ASSIGNMENT_FILE).is_file() or (private / ASSIGNMENT_FILE).read_bytes() != assignment:
        raise Refused("the assignment file is missing or is not what the draw gives")
    logs = {w.model: w for w in gc.admit_worker_logs(gc.find_worker_logs(Path(args.worker_logs), MODELS, repo=repo),
                                                     cases=cases)}

    def output_of(model: str, case: str, epoch: int) -> str | None:
        sample = logs[model].by_key[(case, epoch)]
        return gc.completion(sample) if gc.classify_generation(sample) == gc.GEN_GRADEABLE else None

    selection = json.loads(public)
    picked = pick_outputs(selection["cases"], json.loads(assignment)["slots"], output_of)
    records = page_records(picked, lambda sid: (gc.input_text(cases[sid].input), dict(cases[sid].metadata)),
                           selection["seed"], args.grader)
    page = render_page(records, args.grader)
    gaps = blindness_gaps(page, records)
    if gaps:
        raise Refused("the page is not blind: " + "; ".join(gaps))
    body = page.encode("utf-8")
    drawn = {c for v in selection["cases"].values() for c in v["selected"]}
    plan = _bytes({"what": "CPA baseline plan: which output each code shows. Keep it from the graders.",
                   "grader": args.grader, "sheet_id": sheet_id(records, args.grader),
                   "page_sha256": hashlib.sha256(body).hexdigest(),
                   "selection_sha256": hashlib.sha256(public).hexdigest(),
                   "records": [{k: r[k] for k in ("code", "position", "slot", "sample_id", "worker_model", "epoch")}
                               | {"output_sha256": hashlib.sha256(r["worker_output"].encode("utf-8")).hexdigest()}
                               for r in sorted(records, key=lambda r: r["position"])]})
    out = private / f"grading-page-{args.grader}.html"
    _write_all({private / f"plan-{args.grader}.json": plan, out: body})
    print(f"{len(records)} records, {sum(r['sample_id'] not in drawn for r in records)} from the reserves")
    print(out)
    return EXIT_OK


def demo_records(grader: str = "PRACTICE") -> list[dict]:
    """15 public judge-development records of the dev split, as page records."""
    cases = {r["id"]: r for r in map(json.loads, (REPO / "data/dev/dev.jsonl").read_text("utf-8").splitlines())}
    picked = []
    for path in sorted((REPO / "data/dev/judge-dev").glob("*.json"))[:sum(STRATA.values())]:
        r = json.loads(path.read_text("utf-8"))
        picked.append({"slot": len(picked) + 1, "sample_id": r["sample_id"], "worker_model": "", "epoch": r["epoch"],
                       "worker_output": r["worker_output"]})
    return page_records(picked, lambda sid: (cases[sid]["input"], dict(cases[sid]["metadata"])), 0, grader)


def cmd_demo(args: argparse.Namespace) -> int:
    records = demo_records()
    page = render_page(records, "PRACTICE", title="Commentary grading: PRACTICE COPY")
    gaps = blindness_gaps(page, records)
    if gaps:
        raise Refused("the page is not blind: " + "; ".join(gaps))
    _write_all({_outside(Path(args.out), REPO, "output"): page.encode("utf-8")})
    print(f"{len(records)} practice records")
    print(args.out)
    return EXIT_OK


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise Refused(message)


def parser() -> argparse.ArgumentParser:
    p = _Parser(description="External CPA/CA baseline; no model call")
    sub = p.add_subparsers(dest="command", required=True, parser_class=_Parser)
    d = sub.add_parser("draw")
    b = sub.add_parser("build")
    for s in (d, b):
        s.add_argument("--private-dir", required=True)
        s.add_argument("--repo", default=".")
    b.add_argument("--worker-logs", required=True)
    b.add_argument("--grader", required=True)
    sub.add_parser("demo").add_argument("--out", required=True)
    return p


COMMANDS = {"draw": cmd_draw, "build": cmd_build, "demo": cmd_demo}


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parser().parse_args(argv)
        return COMMANDS[args.command](args)
    except Exception as e:  # an unreadable input must never read as a draw or a page
        name = "" if isinstance(e, Refused) else f"{type(e).__name__}: "
        print(f"REFUSED: {name}{e}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
