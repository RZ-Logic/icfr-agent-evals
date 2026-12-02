"""Split a review page into part pages, so a browser holds one part at a time. NO API key,
no model call.

Usage:
  python scripts/review_parts.py --packet-dir DIR [--parts 3] [--out DIR]

It reads DIR/reviewer/packet.html and nothing else. It refuses unless that page is
exactly what scripts/review_packet.py writes from the page's own data block, so every
part shows the same units, texts and facts as the page. Cases stay whole and in page
order, and the cuts give each part about the same number of units. Every unit is on
exactly one part.

What a part page does:
- It keeps answers in the same browser storage as packet.html (the same storage key),
  so an answer given on any part, or on packet.html, shows on all of them in the same
  browser. A save keeps the answers other parts wrote, so two open parts do not erase
  each other's answers.
- Save answers file writes the same answers file packet.html writes: every unit of the
  packet, in packet order. Each part carries a short index of every unit for this.
- Load answers file takes an answers file from any part or from packet.html.
- The count shows this part and the whole packet. Next unanswered and Mark the rest
  not_reviewed act on this part only.

The part pages are a reading aid, not packet files. They are written outside the packet
folder (by default DIR-parts beside it), since a second-look or blinding-check folder is
hashed whole. The freeze reads the answers file and packet.html, and this script changes
neither.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

_HERE = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return mod


rp = sys.modules.get("review_packet") or _load("review_packet")
rs = rp.rs

EXIT_OK, EXIT_REFUSED = 0, 3
DEFAULT_PARTS = 3
PARTS_META = "parts.json"
_DATA_RE = re.compile(r'<script type="application/json" id="data">(.*?)</script>', re.DOTALL)

PART_UI: dict[str, str] = {
    "progress": "This part: {n} of {m} answered. Whole packet: {t} of {a}.",
    "all_answered": "Every unit in this part has an answer.",
}
PART_EXEMPT: dict[str, str] = {
    "mark_rest": "Mark the rest of this part not_reviewed",
    "confirm_mark": ("Mark every unanswered finding in this part not_reviewed? Narrative records and code "
                     "audits are left as they are, and the other parts are not changed."),
}
PART_INTRO = (
    "Part {k} of {n}: {c}, {u}. Answers are shared with the other parts and with packet.html "
    "in this browser. Save answers file saves the answers for the whole packet, from every part. Open one "
    "part at a time, and close packet.html while a part is open."
)


class Refused(Exception):
    pass


def _swap(js: str, old: str, new: str) -> str:
    if js.count(old) != 1:
        raise RuntimeError(f"review page script changed; part script edit not found once: {old[:60]!r}")
    return js.replace(old, new)


def part_js(js: str = rp._JS) -> str:
    """The page script with these edits: completeness, saving and loading read the index of
    every unit; the count covers the part and the packet; a save keeps answers and
    sittings other pages stored; a write from another tab reloads this one."""
    js = _swap(js, "var u = D.units[uid], a = state.answers[uid];\n  if (!a || !a.verdict) return false;",
               "var u = D.index[uid], a = state.answers[uid];\n  if (!a || !a.verdict) return false;")
    js = _swap(js,
               "  var n = 0; D.order.forEach(function(uid){ if (complete(uid)) n++; });\n"
               "  document.getElementById(\"count\").textContent = fmt(U.progress, {n:n, m:D.order.length});",
               "  var n = 0, t = 0; D.order.forEach(function(uid){ if (complete(uid)) n++; });\n"
               "  D.all_order.forEach(function(uid){ if (complete(uid)) t++; });\n"
               "  document.getElementById(\"count\").textContent = fmt(U.progress, {n:n, m:D.order.length, t:t, "
               "a:D.all_order.length});")
    js = _swap(js, "return D.order.map(function(uid){\n    var u = D.units[uid], a = state.answers[uid] || {}, row = {};",
               "return D.all_order.map(function(uid){\n    var u = D.index[uid], a = state.answers[uid] || {}, row = {};")
    js = _swap(js, "var uid = r[idx.unit_id]; var u = D.units[uid];",
               "var uid = r[idx.unit_id]; var u = D.index[uid]; loaded[uid] = true;")
    js = _swap(js, "  var n = 0, skipped = 0, refused = 0;\n",
               "  var n = 0, skipped = 0, refused = 0; loaded = {};\n")
    js = _swap(js, "  save(); build();\n  document.getElementById(\"status\").textContent = fmt(U.loaded, ",
               "  save(); loaded = {}; build();\n  document.getElementById(\"status\").textContent = fmt(U.loaded, ")
    js = _swap(js,
               "function save(){ try { window.localStorage.setItem(STORE, JSON.stringify(state)); } "
               "catch (e) { storageWorks = false; } }",
               "var loaded = {};\n"
               "function save(){\n"
               "  try {\n"
               "    var raw = window.localStorage.getItem(STORE), s = raw ? JSON.parse(raw) : null;\n"
               "    if (s && typeof s === \"object\") {\n"
               "      var kept = s.answers || {};\n"
               "      Object.keys(kept).forEach(function(uid){ if (!(uid in D.units) && !loaded[uid]) "
               "state.answers[uid] = kept[uid]; });\n"
               "      var have = {}; state.sittings.forEach(function(x){ have[x.start + \"|\" + x.end] = true; });\n"
               "      (s.sittings || []).forEach(function(x){ if (x && !have[x.start + \"|\" + x.end]) "
               "{ have[x.start + \"|\" + x.end] = true; state.sittings.push(x); } });\n"
               "      state.sittings.sort(function(x, y){ return stamp(x.start) - stamp(y.start); });\n"
               "      if (!state.reviewer && s.reviewer) state.reviewer = s.reviewer;\n"
               "    }\n"
               "    window.localStorage.setItem(STORE, JSON.stringify(state));\n"
               "  } catch (e) { storageWorks = false; }\n"
               "}")
    js = _swap(js, "load(); build();\n})();",
               "window.addEventListener(\"storage\", function(e){ if (e.key === STORE) { load(); build(); } });\n"
               "load(); build();\n})();")
    return js


def read_page(packet_dir: str | Path) -> tuple[str, dict]:
    path = Path(packet_dir) / rs.PACKET_FILES["html"]
    if not path.is_file():
        raise Refused(f"no review page at {path}")
    text = path.read_bytes().decode("utf-8")
    found = _DATA_RE.findall(text)
    if len(found) != 1:
        raise Refused(f"{path} does not hold exactly one data block")
    data = json.loads(found[0])
    if rp.render_page(data) != text:
        raise Refused(f"{path} is not the page review_packet.py writes from its own data block")
    return text, data


def _case_units(data: Mapping[str, Any], case: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """(units answered on this case's cards, units shown there), in card order."""
    owned: list[str] = []
    shown: list[str] = []
    for nid in case["narratives"]:
        n = data["units"][nid]
        owned.append(nid)
        for card in n["findings"]:
            owned.extend(card["units"])
        owned.extend(n["audits"])
        shown.extend(r[0] for r in n["refs"])
    return owned, owned + [u for u in shown if u not in owned]


def cut_points(weights: Sequence[int], parts: int) -> list[int]:
    """Start index of each part after the first: contiguous, each part non-empty, each
    cut at the case boundary nearest an equal share of the units."""
    total = sum(weights)
    prefix = [0]
    for w in weights:
        prefix.append(prefix[-1] + w)
    cuts: list[int] = []
    prev = 0
    for k in range(1, parts):
        lo, hi = prev + 1, len(weights) - (parts - k)
        goal = total * k / parts
        best = min(range(lo, hi + 1), key=lambda i: (abs(prefix[i] - goal), i))
        cuts.append(best)
        prev = best
    return cuts


def _index(units: Mapping[str, Any]) -> dict[str, dict]:
    keep = ("kind", "allowed", "route_key", "route_class", "reasons", "routed_sentences", "fm_code", "fm_reasons")
    return {uid: {k: u[k] for k in keep if k in u} for uid, u in units.items()}


def build_parts(data: Mapping[str, Any], parts: int) -> list[dict]:
    cases = list(data["cases"])
    if parts < 2:
        raise Refused("--parts must be 2 or more")
    if parts > len(cases):
        raise Refused(f"--parts {parts} is more than the {len(cases)} cases on the page")
    per_case = [_case_units(data, c) for c in cases]
    cuts = cut_points([len(o) for o, _ in per_case], parts)
    bounds = list(zip([0, *cuts], [*cuts, len(cases)]))
    order = list(data["order"])
    index = _index(data["units"])
    seen: dict[str, int] = {}
    out = []
    for k, (a, b) in enumerate(bounds, start=1):
        owned = [u for o, _ in per_case[a:b] for u in o]
        shown = [u for _, s in per_case[a:b] for u in s]
        for uid in owned:
            if uid in seen:
                raise Refused(f"unit {uid} is on two cards")
            seen[uid] = k
        part = dict(data)
        part["title"] = f"{data['title']}, part {k} of {parts}"
        part["ui"] = {**data["ui"], **PART_UI}
        part["exempt"] = {**data["exempt"], **PART_EXEMPT}
        part["cases"] = cases[a:b]
        part["units"] = {uid: data["units"][uid] for uid in shown}
        part["order"] = [uid for uid in order if uid in set(owned)]
        part["all_order"] = order
        part["index"] = index
        part["part"] = {"k": k, "of": parts}
        out.append(part)
    if sorted(seen) != sorted(order) or len(order) != len(set(order)):
        raise Refused("the parts do not hold every unit of the page exactly once")
    for part in out:
        for n in (part["units"][nid] for c in part["cases"] for nid in c["narratives"]):
            if any(seen[r[0]] != part["part"]["k"] for r in n["refs"]):
                raise Refused("a finding shown under a second narrative is answered on another part")
    return out


def render_part(part: Mapping[str, Any]) -> str:
    k, n = part["part"]["k"], part["part"]["of"]
    line = PART_INTRO.format(k=k, n=n, c=_count(len(part["cases"]), "case"), u=_count(len(part["order"]), "unit"))
    return rp.render_page(part, js=part_js(), intro=(line, *rp.INTRO))


def _count(n: int, word: str) -> str:
    return f"{n:,} {word}" + ("" if n == 1 else "s")


def default_out(packet_dir: str | Path) -> Path:
    d = Path(packet_dir).resolve()
    return d.parent / f"{d.name}-parts"


def write_parts(packet_dir: str | Path, out: str | Path | None, parts: int) -> dict:
    src_text, data = read_page(packet_dir)
    out = Path(out) if out else default_out(packet_dir)
    pdir = Path(packet_dir).resolve()
    if out.resolve() == pdir or pdir in out.resolve().parents:
        raise Refused(f"--out {out} is inside the packet folder; part pages stay outside it")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise Refused(f"--out {out} exists and is not empty")
    built = build_parts(data, parts)
    out.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"source": rs.PACKET_FILES["html"], "source_sha256": rp._sha_text(src_text),
                            "storage_key": data["storage_key"], "units": len(data["order"]),
                            "cases": len(data["cases"]), "parts": []}
    for part in built:
        name = f"part-{part['part']['k']}.html"
        text = render_part(part)
        rs.write_lf(out / name, text)
        meta["parts"].append({"file": name, "sha256": rp._sha_text(text), "cases": len(part["cases"]),
                              "units": len(part["order"])})
    rs.write_lf(out / PARTS_META, rp._pretty_json(meta))
    return meta


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Split a review page into part pages (no model call).")
    p.add_argument("--packet-dir", required=True, help="folder holding reviewer/packet.html")
    p.add_argument("--parts", type=int, default=DEFAULT_PARTS, help=f"number of parts (default {DEFAULT_PARTS})")
    p.add_argument("--out", default=None, help="output folder, outside the packet folder (default: DIR-parts)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        meta = write_parts(args.packet_dir, args.out, args.parts)
    except (Refused, ValueError, OSError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    out = Path(args.out) if args.out else default_out(args.packet_dir)
    print(f"{len(meta['parts'])} part pages written to {out}: {_count(meta['cases'], 'case')}, {_count(meta['units'], 'unit')}")
    for p in meta["parts"]:
        print(f"  {p['file']}: {_count(p['cases'], 'case')}, {_count(p['units'], 'unit')}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
