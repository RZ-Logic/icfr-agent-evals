"""scripts/review_amend.py: amendments to a frozen review record (pre-registration section 8, decision D-M).

Every packet and record here is synthetic, built in tmp_path, with reviewer SYNTHETIC-TEST.
No test runs git, calls a model or reads a log.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from icfr_agent_evals import review_schema as rs
from test_review_freeze import REVIEWER, _git, _second_look_fill, build, do_freeze, draw_argv, fill, mdir, rf, score_argv

if str(rf.SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(rf.SCRIPTS_DIR))
import review_amend as ra  # noqa: E402

DAY2 = "2026-11-12"  # the second look's date in the shared helpers
RUN = "dev-test-run"


@pytest.fixture
def scored(tmp_path, monkeypatch, capsys):
    """A frozen record and a scored second look that disagrees on one narrative (N_U1)."""
    env = build(tmp_path)
    code, _, err = do_freeze(monkeypatch, capsys, env, fill(env))
    assert code == 0, err
    _git(monkeypatch, env)
    assert rf.main(draw_argv(env)) == 0, capsys.readouterr().err
    filled = _second_look_fill(env, tmp_path / "second-look", flip_first=env.ids["N_U1"])
    assert rf.main(score_argv(env, filled)) == 0, capsys.readouterr().err
    capsys.readouterr()
    return env


def narrative_row(uid, **change):
    row = {"unit_id": uid, "row_kind": "narrative", "old_verdict": "none_wrong", "old_sentence": "",
           "old_error_type": "", "new_verdict": "wrong", "new_sentence": "1", "new_error_type": "amount",
           "reason": "synthetic reason", "reviewer": REVIEWER, "date": DAY2}
    return {**row, **change}


def finding_row(uid, **change):
    return narrative_row(uid, row_kind="finding", old_verdict="correct", new_sentence="", new_error_type="", **change)


def arguments(env, rows, *extra, command="record"):
    path = env.tmp / "amend.csv"
    rs.write_csv(path, ra.AMENDMENT_COLUMNS, rows)
    return ra.parser().parse_args([command, "--packet-dir", str(env.dir), "--second-look-dir",
                                   str(env.tmp / "second-look"), "--filled", str(path), "--reviewer", REVIEWER,
                                   "--date", DAY2, "--repo", str(env.tmp / "repo"), *extra])


def no_gaps():
    return []


def refusal(env, rows, *extra):
    with pytest.raises(ra.Refused) as e:
        ra.prepare(arguments(env, rows, *extra), freeze_check=no_gaps)
    return " | ".join(e.value.gaps)


def outputs(env):
    return env.dir / ra.AMENDMENTS_FILE, mdir(env) / f"{RUN}-amendment-1-manifest.json"


def snapshot(env):
    return {p: p.read_bytes() for root in (env.dir, env.tmp / "second-look", mdir(env))
            for p in root.rglob("*") if p.is_file()}


def test_record_writes_two_files_and_changes_no_frozen_file(scored, capsys):
    before = snapshot(scored)
    rows = [narrative_row(scored.ids["N_U1"])]
    assert ra._record(arguments(scored, rows), freeze_check=no_gaps) == 0
    private, public = outputs(scored)
    after = snapshot(scored)
    assert set(after) - set(before) == {private, public}
    assert all(after[p] == data for p, data in before.items())
    assert rs.read_csv(private, ra.AMENDMENT_COLUMNS) == rows
    man = json.loads(public.read_text(encoding="utf-8"))
    assert man["kind"] == "review_amendment" and man["rows"] == 1
    assert man["private_files"] == {ra.AMENDMENTS_FILE: rs.sha256_file(private)}
    assert man["first_manifest_sha256"] == rs.sha256_file(mdir(scored) / f"{RUN}-manifest.json")
    assert man["second_look_manifest_sha256"] == rs.sha256_file(mdir(scored) / f"{RUN}-second-look-manifest.json")
    assert man["transitions"] == {"finding": {}, "narrative": {"none_wrong to wrong": 1}}
    assert (man["second_look_disagreements"], man["disagreements_amended"], man["disagreements_unresolved"],
            man["disagreements_first_verdict_kept"], man["rows_outside_disagreements"]) == (1, 1, 0, 0, 0)
    assert capsys.readouterr().out.strip().splitlines()[-1] == f"Reviewed-by: {REVIEWER}, {DAY2}"


def test_the_public_manifest_names_no_unit_case_or_reason(scored):
    ra._record(arguments(scored, [narrative_row(scored.ids["N_U1"])]), freeze_check=no_gaps)
    text = outputs(scored)[1].read_text(encoding="utf-8")
    for hidden in (scored.ids["N_U1"], "case-u1", "synthetic reason", "alpha", "beta"):
        assert hidden not in text


def test_record_never_overwrites(scored):
    args = arguments(scored, [narrative_row(scored.ids["N_U1"])])
    ra._record(args, freeze_check=no_gaps)
    before = snapshot(scored)
    with pytest.raises(ra.Refused, match="never overwritten"):
        ra._record(args, freeze_check=no_gaps)
    assert snapshot(scored) == before


def test_a_failed_write_leaves_nothing(scored, monkeypatch):
    def broken(path, payload):
        raise OSError("disk full")
    monkeypatch.setattr(ra.rf, "_write_json", broken)
    with pytest.raises(OSError):
        ra._record(arguments(scored, [narrative_row(scored.ids["N_U1"])]), freeze_check=no_gaps)
    assert not any(p.exists() for p in outputs(scored))


@pytest.mark.parametrize("change, want", [
    ({"old_verdict": "wrong"}, "old verdict is not the frozen one"),
    ({"new_verdict": "none_wrong", "new_sentence": "", "new_error_type": ""}, "new verdict is the frozen one"),
    ({"reason": " "}, "reason blank"),
    ({"reviewer": "someone else"}, "reviewer is not"),
    ({"date": "2026-11-11"}, "before 2026-11-12"),
    ({"date": "2026-11-13"}, "after the freeze date"),
    ({"new_sentence": "99"}, "outside 1.."),
    ({"new_error_type": "made_up"}, "not one of ERROR_TYPES"),
    ({"new_verdict": "maybe"}, "not none_wrong or wrong"),
    ({"row_kind": "finding"}, "the record says 'narrative'"),
    ({"unit_id": "nope"}, "not in the frozen record"),
])
def test_a_bad_narrative_row_is_refused(scored, change, want):
    assert want in refusal(scored, [narrative_row(scored.ids["N_U1"], **change)])


def test_a_bad_finding_or_audit_row_is_refused(scored):
    uid = scored.ids["F_U1"]
    assert "never not_reviewed" in refusal(scored, [finding_row(uid, new_verdict="not_reviewed")])
    assert "not allowed for this route key" in refusal(scored, [finding_row(uid, new_verdict="maybe")])
    row = {**finding_row(uid), "new_sentence": "1"}
    assert "takes no sentence or error type" in refusal(scored, [row])
    audit = narrative_row(scored.ids["A_C"], row_kind="fm_audit", old_verdict="real_error")
    assert "is not amended here" in refusal(scored, [audit])


def test_empty_and_repeated_rows_are_refused(scored):
    assert "holds no row" in refusal(scored, [])
    row = narrative_row(scored.ids["N_U1"])
    assert "has 2 amendment rows" in refusal(scored, [row, row])


def test_disagreements_are_counted_once_and_never_exceeded(scored):
    # the narrative and a finding on it are one disagreement; a unit outside it is counted apart
    rows = [narrative_row(scored.ids["N_U1"]), finding_row(scored.ids["F_U1"]), narrative_row(scored.ids["N_U2"])]
    _, _, payload = ra.prepare(arguments(scored, rows), freeze_check=no_gaps)
    assert (payload["rows"], payload["disagreements_amended"], payload["rows_outside_disagreements"]) == (3, 1, 1)
    assert "is more than the 1" in refusal(scored, rows, "--unresolved", "1")
    assert "negative" in refusal(scored, rows, "--unresolved", "-1")
    _, _, payload = ra.prepare(arguments(scored, rows[2:], "--unresolved", "1"), freeze_check=no_gaps)
    assert (payload["disagreements_amended"], payload["disagreements_unresolved"]) == (0, 1)


def test_a_freeze_gap_or_a_changed_record_refuses(scored):
    args = arguments(scored, [narrative_row(scored.ids["N_U1"])])
    with pytest.raises(ra.Refused, match="second look is not frozen"):
        ra.prepare(args, freeze_check=lambda: ["second look is not frozen"])
    filled = scored.dir / next(iter(rs.RECORD_FILES.values()))
    filled.write_bytes(filled.read_bytes() + b"\n")
    with pytest.raises(ra.Refused, match="does not hash to the manifest"):
        ra.prepare(args, freeze_check=no_gaps)


def test_the_real_freeze_checks_run_by_default(scored, capsys):
    # the synthetic repo is no git repository, so the real checks must refuse
    args = arguments(scored, [narrative_row(scored.ids["N_U1"])])
    with pytest.raises(ra.Refused):
        ra._record(args)
    assert not any(p.exists() for p in outputs(scored))


def test_amended_record_changes_only_the_named_units(scored):
    rec = rf.load_frozen_record(str(scored.dir))
    rows = [narrative_row(scored.ids["N_U1"]), finding_row(scored.ids["F_U2"])]
    new = ra.amended_record(rec, rows)
    old_rows, new_rows = ({r["unit_id"]: r for r in x.rows} for x in (rec, new))
    assert {u for u in old_rows if old_rows[u] != new_rows[u]} == {scored.ids["N_U1"], scored.ids["F_U2"]}
    assert (new_rows[scored.ids["N_U1"]]["sentence"], new_rows[scored.ids["N_U1"]]["reason"]) == ("1", "amount")
    f_old, f_new = old_rows[scored.ids["F_U2"]], new_rows[scored.ids["F_U2"]]
    assert f_new["verdict"] == "wrong" and (f_new["sentence"], f_new["reason"]) == (f_old["sentence"], f_old["reason"])
    assert old_rows[scored.ids["N_U1"]]["verdict"] == "none_wrong"


def test_source_text_follows_the_house_style():
    for path in (Path(ra.__file__), Path(__file__)):
        raw = path.read_bytes()
        assert b"\r" not in raw
        assert chr(0x2014) not in raw.decode("utf-8") and chr(0x2013) not in raw.decode("utf-8")
