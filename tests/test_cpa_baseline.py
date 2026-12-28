"""scripts/cpa_baseline.py: the seeded 15-case draw and the blind grading page of the external CPA/CA baseline.

The draw is tested on made-up seeds, so no test prints or fixes the real selection. The worker
outputs are made up in the test. No test reads a log, runs a model or changes the repository.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import cpa_baseline as cpa  # noqa: E402

KINDS = {f"case-{kind}-{n:03d}": kind for kind in cpa.STRATA for n in range(24)}
MANIFEST = b'{"made": "up"}\n'


@pytest.fixture(scope="module")
def eval_cases():
    return cpa.gc.eval_cases()


def output(case="", narrative="The variance is unexplained."):
    return json.dumps({
        "asset": "BTC", "period": "2025-10", "variance_amount_usd": 1.0, "variance_direction": "surplus",
        "materiality_band": "M1", "narrative": narrative, "entities_cited": [], "reconciling_items": []})


# --- Draw -----------------------------------------------------------------------------------

def test_draw_gives_five_per_stratum_with_separate_reserves():
    cases, slots = cpa.draw(KINDS, 7)
    for kind, n in cpa.STRATA.items():
        both = cases[kind]["selected"] + cases[kind]["reserves"]
        assert (len(cases[kind]["selected"]), len(cases[kind]["reserves"])) == (n, cpa.RESERVES)
        assert len(set(both)) == len(both) and {KINDS[c] for c in both} == {kind}
    assert [s["slot"] for s in slots] == list(range(1, 16))
    assert all(sorted(s["epochs"]) == [1, 2, 3, 4] for s in slots)
    counts = Counter(s["model"] for s in slots)
    assert set(counts) == set(cpa.MODELS) and set(counts.values()) == {3, 4}


def test_draw_follows_the_seed_and_not_the_case_order():
    assert cpa.draw(KINDS, 7) == cpa.draw(dict(reversed(KINDS.items())), 7)
    assert cpa.draw(KINDS, 7) != cpa.draw(KINDS, 8)


def test_draw_refuses_an_unknown_kind_and_a_small_stratum():
    with pytest.raises(cpa.Refused, match="unknown case kinds"):
        cpa.draw({**KINDS, "x": "other"}, 7)
    with pytest.raises(cpa.Refused, match="fewer than 10"):
        cpa.draw({k: v for k, v in KINDS.items() if v != "edge"}, 7)


def test_the_public_selection_names_no_model_and_binds_the_assignment():
    public, assignment = cpa.selection_bodies(KINDS, MANIFEST)
    body = json.loads(public)
    assert not [w for w in cpa.model_words() if w.lower() in public.decode().lower()]
    assert body["assignment_sha256"] == cpa.hashlib.sha256(assignment).hexdigest()
    text = f"{hashlib.sha256(MANIFEST).hexdigest()}|eval-2026-11-21|cpa-baseline"   # as D-R27 states it
    assert body["seed"] == int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)
    assert body["graded"] == ["faithfulness.narrative_grounding", "completeness.narrative_coverage"]
    assert (public, assignment) == cpa.selection_bodies(KINDS, MANIFEST)


def test_the_evaluation_split_fits_the_draw(eval_cases):
    kinds = Counter(str(s.metadata["truth"]["case_kind"]) for s in eval_cases.values())
    assert set(kinds) == set(cpa.STRATA) and min(kinds.values()) >= 10


# --- Outputs --------------------------------------------------------------------------------

def test_an_epoch_that_does_not_parse_is_passed_over_and_then_the_reserve_steps_in():
    cases, slots = cpa.draw(KINDS, 7)
    first, second = slots[0], slots[1]
    gone = cases["standard"]["selected"][0]
    late = cases["standard"]["selected"][1]

    def output_of(model, case, epoch):
        if case == gone or (case == late and epoch != second["epochs"][3]):
            return None
        return f"{model}|{case}|{epoch}"

    picked = cpa.pick_outputs(cases, slots, output_of)
    assert len(picked) == 15 and len({p["sample_id"] for p in picked}) == 15
    assert picked[0]["sample_id"] == cases["standard"]["reserves"][0]
    assert (picked[0]["worker_model"], picked[0]["epoch"]) == (first["model"], first["epochs"][0])
    assert (picked[1]["sample_id"], picked[1]["epoch"]) == (late, second["epochs"][3])


def test_a_stratum_with_nothing_left_refuses():
    cases, slots = cpa.draw(KINDS, 7)
    with pytest.raises(cpa.Refused, match="no reserve left"):
        cpa.pick_outputs(cases, slots, lambda model, case, epoch: None)


# --- Page -----------------------------------------------------------------------------------

def test_the_practice_page_is_blind_and_worded_for_an_outsider():
    records = cpa.demo_records()
    page = cpa.render_page(records, "PRACTICE")
    assert len(records) == 15 and cpa.blindness_gaps(page, records) == []
    for word in ("sitting</button", "as the worker saw it", "the import refuses", "rubric.py"):
        assert word not in page
    assert "Do not use an AI tool" in page and "grades-PRACTICE.csv" in page


def test_each_grader_gets_other_codes_and_another_order():
    a, b = cpa.demo_records("A"), cpa.demo_records("B")
    assert {r["code"] for r in a}.isdisjoint(r["code"] for r in b)
    assert [r["position"] for r in a] != [r["position"] for r in b]
    assert cpa.sheet_id(a, "A") != cpa.sheet_id(b, "B")


def test_blindness_gaps_find_a_model_name_a_case_id_and_a_field():
    records = cpa.demo_records()
    for leak in (cpa.MODELS[0], records[0]["sample_id"], "eval-hw-001", "worker_model"):
        assert cpa.blindness_gaps(cpa.render_page(records, "A") + leak, records)


def test_no_evaluation_case_would_trip_the_blindness_check(eval_cases):
    # the check must refuse a leak, never the case text itself
    trips = 0
    for s in eval_cases.values():
        facts = json.dumps(cpa.rf.facts_payload(cpa.rf.case_facts(dict(s.metadata))), ensure_ascii=False)
        trips += bool(cpa.blindness_gaps(cpa.gc.input_text(s.input) + facts, []))
    assert trips == 0


def test_a_changed_shared_page_refuses():
    with pytest.raises(cpa.Refused, match="no longer applies"):
        cpa._reword("nothing here", (("something", "else", 1),))


# --- Commands -------------------------------------------------------------------------------

@pytest.fixture
def desk(tmp_path, monkeypatch, eval_cases):
    """A stand-in repository folder with a made-up first manifest, a private folder and made-up logs."""
    repo, private = tmp_path / "repo", tmp_path / "private"
    (repo / cpa.FIRST_MANIFEST).parent.mkdir(parents=True)
    (repo / cpa.FIRST_MANIFEST).write_bytes(MANIFEST)
    monkeypatch.setattr(cpa.gc, "_tracked_clean", lambda path, repo, what: str(path))
    monkeypatch.setattr(cpa.gc, "find_worker_logs", lambda folder, models, repo: [])
    keys = [(sid, e) for sid in eval_cases for e in cpa.EPOCHS]
    sample = SimpleNamespace(error=None, output=SimpleNamespace(completion=output()))
    logs = [SimpleNamespace(model=m, by_key=dict.fromkeys(keys, sample)) for m in cpa.MODELS]
    monkeypatch.setattr(cpa.gc, "admit_worker_logs", lambda paths, cases: logs)
    base = ["--private-dir", str(private), "--repo", str(repo)]
    return SimpleNamespace(repo=repo, private=private, draw=["draw", *base],
                           build=["build", *base, "--worker-logs", "unused", "--grader", "A"])


def test_draw_then_build_end_to_end(desk, capsys):
    assert cpa.main(desk.draw) == 0, capsys.readouterr().err
    selection = desk.repo / cpa.SELECTION
    before = selection.read_bytes()
    assert cpa.main(desk.build) == 0, capsys.readouterr().err
    said = capsys.readouterr().out
    assert "15 records, 0 from the reserves" in said
    assert not [m for m in cpa.MODELS if m in said]
    page = (desk.private / "grading-page-A.html").read_bytes()
    plan = json.loads((desk.private / "plan-A.json").read_text("utf-8"))
    assert plan["page_sha256"] == cpa.hashlib.sha256(page).hexdigest()
    chosen = {c for v in json.loads(before)["cases"].values() for c in v["selected"]}
    assert {r["sample_id"] for r in plan["records"]} == chosen
    assert selection.read_bytes() == before


def test_nothing_is_overwritten(desk, capsys):
    assert cpa.main(desk.draw) == 0 and cpa.main(desk.build) == 0
    files = {p: p.read_bytes() for p in desk.private.iterdir()}
    assert cpa.main(desk.draw) == cpa.EXIT_REFUSED and cpa.main(desk.build) == cpa.EXIT_REFUSED
    assert "never overwritten" in capsys.readouterr().err
    assert {p: p.read_bytes() for p in desk.private.iterdir()} == files


def test_build_refuses_a_changed_selection_or_assignment(desk, capsys):
    assert cpa.main(desk.draw) == 0
    selection, assignment = desk.repo / cpa.SELECTION, desk.private / cpa.ASSIGNMENT_FILE
    good = selection.read_bytes()
    selection.write_bytes(good.replace(b'"version": "1"', b'"version": "2"'))
    assert cpa.main(desk.build) == cpa.EXIT_REFUSED and "not what the draw gives" in capsys.readouterr().err
    selection.write_bytes(good)
    assignment.write_bytes(assignment.read_bytes() + b"\n")
    assert cpa.main(desk.build) == cpa.EXIT_REFUSED and "assignment file" in capsys.readouterr().err
    assert not (desk.private / "grading-page-A.html").exists()


def test_a_failed_write_leaves_nothing(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("x", "utf-8")
    with pytest.raises(OSError):
        cpa._write_all({tmp_path / "a.json": b"a", blocker / "b.json": b"b"})
    assert not (tmp_path / "a.json").exists()


@pytest.mark.parametrize("argv", [
    ["draw", "--private-dir", str(cpa.REPO / "runs")],
    ["demo", "--out", str(cpa.REPO / "page.html")],
    ["build", "--private-dir", "x", "--worker-logs", "y", "--grader", "AB"],
    ["nothing"],
])
def test_bad_arguments_are_refused(argv, capsys):
    assert cpa.main(argv) == cpa.EXIT_REFUSED
    assert "REFUSED" in capsys.readouterr().err


def test_source_text_follows_the_house_style():
    for path in (Path(cpa.__file__), Path(__file__)):
        raw = path.read_bytes()
        assert b"\r" not in raw
        assert chr(0x2014) not in raw.decode("utf-8") and chr(0x2013) not in raw.decode("utf-8")
