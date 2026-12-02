"""scripts/review_parts.py: part pages split from a review page, built on hand-built dev logs."""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from icfr_agent_evals import review_schema as rs
from test_review_packet import (AMOUNT, E, EDGE, MODEL_A, MODEL_B, S1, S2, SEED, STD, THIRD, answer, base_log,  # noqa: F401
                                make_log, route, rp, truths)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "review_parts.py"


def _load():
    spec = importlib.util.spec_from_file_location("review_parts", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


parts = _load()


def _data(page: str) -> dict:
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.DOTALL).group(1))


def _packet(base, truths, tmp_path, mode="review") -> Path:
    eps = []
    for case in (STD, EDGE, THIRD):
        t = truths[case]
        eps += [E(case, 1, answer(t, f"{S1} {S2}"), route(AMOUNT)),
                E(case, 2, answer(t, f"{S2} {S1}"), route(AMOUNT, "direction_negated: fell short")),
                E(case, 3, "not json at all", format_break=True)]
    pa = make_log(base, tmp_path / "a.eval", MODEL_A, eps)
    pb = make_log(base, tmp_path / "b.eval", MODEL_B, eps[:6])
    p = rp.build_packet(rp.load_runs([("alpha", pa), ("beta", pb)], SEED), run_id="parts-test", seed=SEED)
    out = tmp_path / "packet"
    rp.write_packet(p, str(out), mode=mode)
    return out


@pytest.fixture
def packet(base_log, truths, tmp_path):
    return _packet(base_log, truths, tmp_path)


def test_parts_cover_every_unit_once(packet):
    html = packet / rs.PACKET_FILES["html"]
    before = html.read_bytes()
    assert parts.main(["--packet-dir", str(packet)]) == 0
    assert html.read_bytes() == before
    out = parts.default_out(packet)
    assert out == packet.parent / "packet-parts"
    full = _data(before.decode("utf-8"))
    meta = json.loads((out / parts.PARTS_META).read_text(encoding="utf-8"))
    assert meta["source_sha256"] == rp._sha_text(before.decode("utf-8"))
    assert meta["units"] == len(full["order"]) and len(meta["parts"]) == 3
    joined, cases = [], []
    for k, entry in enumerate(meta["parts"], start=1):
        text = (out / entry["file"]).read_bytes().decode("utf-8")
        assert rp._sha_text(text) == entry["sha256"]
        d = _data(text)
        assert d["storage_key"] == full["storage_key"]
        assert d["all_order"] == full["order"] and set(d["index"]) == set(full["units"])
        assert d["part"] == {"k": k, "of": 3} and d["title"].endswith(f"part {k} of 3")
        assert all(d["units"][u] == full["units"][u] for u in d["units"])
        assert entry["units"] == len(d["order"]) and entry["cases"] == len(d["cases"])
        joined += d["order"]
        cases += [c["case_id"] for c in d["cases"]]
        assert text.lower().count("<script") == 2 and "<link" not in text.lower()
    assert sorted(joined) == sorted(full["order"]) and len(joined) == len(set(joined))
    assert cases == [c["case_id"] for c in full["cases"]]


def test_index_carries_every_export_field(packet):
    full = _data((packet / rs.PACKET_FILES["html"]).read_text(encoding="utf-8"))
    built = parts.build_parts(full, 2)
    for uid, u in full["units"].items():
        row = built[0]["index"][uid]
        assert row["kind"] == u["kind"] and row["allowed"] == u["allowed"]
        for key in ("route_key", "route_class", "reasons", "routed_sentences", "fm_code", "fm_reasons"):
            assert row.get(key) == u.get(key)


def test_part_script_edits_apply_once():
    js = parts.part_js()
    assert js.count("D.index[uid]") == 3 and "D.all_order.map" in js and "loaded[uid] = true" in js
    assert 'addEventListener("storage"' in js and "innerHTML" not in js
    with pytest.raises(RuntimeError):
        parts.part_js(rp._JS.replace("D.order.forEach(function(uid){ if (complete(uid)) n++; });", ""))


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_part_script_parses(tmp_path):
    f = tmp_path / "part.js"
    f.write_text(parts.part_js(), encoding="utf-8")
    assert subprocess.run(["node", "--check", str(f)], capture_output=True).returncode == 0


def test_tampered_page_refused(packet, capsys):
    html = packet / rs.PACKET_FILES["html"]
    page = html.read_text(encoding="utf-8")
    rs.write_lf(html, page.replace("<h1>", "<h1>X", 1))
    assert parts.main(["--packet-dir", str(packet)]) == 3
    assert "is not the page review_packet.py writes" in capsys.readouterr().err
    assert not parts.default_out(packet).exists()


def test_out_and_count_refusals(packet, tmp_path, capsys):
    assert parts.main(["--packet-dir", str(packet), "--out", str(packet / "parts")]) == 3
    assert "inside the packet folder" in capsys.readouterr().err
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "x").write_text("x")
    assert parts.main(["--packet-dir", str(packet), "--out", str(busy)]) == 3
    assert parts.main(["--packet-dir", str(packet), "--parts", "4", "--out", str(tmp_path / "p4")]) == 3
    assert "more than the 3 cases" in capsys.readouterr().err
    assert parts.main(["--packet-dir", str(packet), "--parts", "1", "--out", str(tmp_path / "p1")]) == 3
    assert parts.main(["--packet-dir", str(tmp_path / "none")]) == 3


def test_second_look_page_splits(base_log, truths, tmp_path):
    packet = _packet(base_log, truths, tmp_path, mode="second_look")
    assert parts.main(["--packet-dir", str(packet), "--parts", "2"]) == 0
    d = _data((parts.default_out(packet) / "part-1.html").read_text(encoding="utf-8"))
    assert d["mode"] == "second_look" and all(u["kind"] != "fm_audit" for u in d["index"].values())


def test_cut_points_balance():
    assert parts.cut_points([1] * 9, 3) == [3, 6]
    assert parts.cut_points([10, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], 2) == [1]
    assert parts.cut_points([1, 1, 50], 3) == [1, 2]


def test_texts_plain():
    for text in (*parts.PART_UI.values(), parts.PART_INTRO):
        assert rs.forbidden_word_hits(text) == []
    for f in (SCRIPT, Path(__file__)):
        assert not re.search("[" + chr(0x2013) + chr(0x2014) + "]", f.read_text(encoding="utf-8"))
