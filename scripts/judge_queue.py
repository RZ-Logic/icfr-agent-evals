"""The judge-queue dispositions sheet (decision D-R23, queue). NO API key, no model call.

Usage:
  python scripts/judge_queue.py build <every scripts/unseal_report.py argument> [--queue-dir D]
  python scripts/judge_queue.py validate --queue-dir D --filled F.csv
  python scripts/judge_queue.py record --queue-dir D --filled F.csv [--repo R] [--evidence PATH]

Every queued judge item is resolved by hand with a logged disposition (pre-registration
section 7, decision D-R23, queue). The dispositions live in a sibling of the packet folder,
runs/reviews/<run-id>-judge-queue/, never inside it, keyed by unit id.

`build` runs exactly the unseal gate of scripts/unseal_report.py: both run-report freeze
checks must pass before the sealed folder is touched, then the grading evidence, the sealed
files and the recomputed results are checked as the unseal step checks them. It then admits
the worker logs, rebuilds the judge messages of every queue item and refuses unless each
hashes to the plan's recorded messages hash, so the author sees exactly what both judges
saw. It writes queue-blank.csv, queue-page.html and queue-meta.json into the queue folder.
The page and the sheet show the unit id, the tags, the judge messages, both judges' replies
and the allowed dispositions; never the worker model, its log, its sample id or its epoch.
`build` refuses if any worker model id appears in the page or the sheet, in any letter case. It prints the
folder and the item count only.

`validate` checks a filled sheet against the blank one and prints the counts per
disposition and the resolution rate. `record` runs the same checks, writes
dispositions.csv into the queue folder and the public evidence file, which holds counts
only. A partly filled sheet is recorded (decision D-R25); a sheet with no disposition at all
is refused unless the queue is empty, because it is most likely the blank one. Before
writing, it checks that --repo is a git work tree holding the evidence path, that the queue
folder is of the sealed queue the committed grading evidence names, and that the run has no
dispositions evidence yet, at the default path or at the one given.
It runs no git command that changes anything: the author commits the evidence file.
resolution_block is the check scripts/unseal_report.py runs on a recorded queue before it
reports the resolution rate.

Grader scores are of record. No disposition changes a grade, a mean, the reliability gate
or a breaker rate. No function here reads a grade.

Files are never overwritten. A refusal writes nothing: every check runs before the first
write, and if a write still fails, the files and folders that call made are removed. A run
that was killed between two writes cannot do that; the next refusal then says what it left
and what may be removed.

Exit codes: 0 done; 3 refused, bad arguments included (every gap found is listed).
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import importlib.util
import io
import json
import pathlib
import re
import subprocess
import sys
from collections import Counter
from typing import Any, Callable, Mapping, Sequence

REPO = pathlib.Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from icfr_agent_evals import grader_prompt as gp  # noqa: E402
from icfr_agent_evals import review_schema as rs  # noqa: E402


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


uns = _load("unseal_report")
rr, gc, gs = uns.rr, uns.gc, uns.gs

EXIT_OK, EXIT_REFUSED = 0, 3
QUEUE_DIR_SUFFIX = "-judge-queue"
PAGE_FILE = "queue-page.html"
BLANK_FILE = "queue-blank.csv"
META_FILE = "queue-meta.json"
RECORD_FILE = "dispositions.csv"
QUEUE_FILES: tuple[str, ...] = (PAGE_FILE, BLANK_FILE, META_FILE, RECORD_FILE)
CSV_COLUMNS = ("unit_id", "tags", "allowed_dispositions", "disposition", "disposition_note",
               "disposed_by", "disposed_on")
LIST_SEP = "|"
EVIDENCE_DEFAULT = pathlib.Path("docs") / "evidence" / "grading" / "judge-queue-2026-11-21.json"
EVIDENCE_KIND = "judge-queue dispositions"
FILLED_FILE_STEM = "queue-filled"     # saved as <stem>-<run>-<queue sha first 8>-<D>of<N>-<date>-<time>.csv
STATEMENT = ("Grader scores are of record. No disposition changes a grade, a mean, the reliability gate or a "
             "breaker rate.")

_WITH = gs.DISPOSITIONS_WITH_CALIBRATOR            # grader-correct, calibrator-correct, both-wrong, ambiguous
GRADER_WRONG = next(d for d in gs.DISPOSITIONS_NO_CALIBRATOR if d not in _WITH)
ALL_DISPOSITIONS: tuple[str, ...] = (*_WITH[:-1], GRADER_WRONG, _WITH[-1])
assert set(ALL_DISPOSITIONS) == {*gs.DISPOSITIONS_WITH_CALIBRATOR, *gs.DISPOSITIONS_NO_CALIBRATOR,
                                 *gs.DISPOSITIONS_GRADER_FAILED, *gs.DISPOSITIONS_GRADER_FAILED_NO_CALIBRATOR}
GRADER_CORRECT, CALIBRATOR_CORRECT, BOTH_WRONG, _, AMBIGUOUS = ALL_DISPOSITIONS

DISPOSITION_MEANS: dict[str, str] = {
    GRADER_CORRECT: "the grader's scores stand.",
    CALIBRATOR_CORRECT: "the calibrator's scores are right and the grader's are not.",
    BOTH_WRONG: "neither judge scored it right.",
    GRADER_WRONG: "no calibrator score and the grader is wrong.",
    AMBIGUOUS: "the rubric does not settle it; the case is flagged for the Verified subset.",
}
TAG_WORDS: dict[str, str] = {
    gs.TAG_DISAGREEMENT: "the two judges differ by more than 1 point on a sub-dimension",
    gs.TAG_GRADER_LOW: "the grader flags low confidence",
    gs.TAG_CALIBRATOR_LOW: "the calibrator flags low confidence",
    gs.TAG_GRADER_FAILED: "the grader reply did not parse",
    gs.TAG_CALIBRATOR_FAILED: "the calibrator reply did not parse",
}
assert set(TAG_WORDS) == set(gs.TAG_ORDER)
NO_FIGURE_CHANGES = "No disposition changes any grade, mean, gate or breaker rate."

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


class Refused(uns.Refused):
    """A refusal; carries every gap found. Nothing is written."""

    def __init__(self, gaps: Sequence[str] | str):
        self.gaps = [gaps] if isinstance(gaps, str) else list(gaps)
        super().__init__("; ".join(self.gaps))


def _today() -> _dt.date:
    """Today's local date."""
    return _dt.date.today()


# --- Small helpers ------------------------------------------------------------------------------

def tally(dispositions: Sequence[str]) -> dict[str, Any]:
    """Counts per disposition value (every value of ALL_DISPOSITIONS), the undisposed count
    and the resolution: disposed items over queue items, None when the queue is empty."""
    counts = {v: 0 for v in ALL_DISPOSITIONS}
    for d in dispositions:
        if d:
            counts[d] += 1
    n = len(dispositions)
    disposed = sum(counts.values())
    return {"counts": counts, "undisposed": n - disposed,
            "resolution": {"disposed": disposed, "queue_items": n, "rate": disposed / n if n else None}}


def rate_text(resolution: Mapping[str, Any]) -> str:
    """'D of N (0.xxxx)', or 'D of 0 (undefined)' for an empty queue."""
    if resolution["rate"] is None:
        return f"{resolution['disposed']} of 0 (undefined)"
    return f"{resolution['disposed']} of {resolution['queue_items']} ({resolution['rate']:.4f})"


def csv_bytes(rows: Sequence[Mapping[str, str]]) -> bytes:
    """The one byte form of a queue sheet: CSV_COLUMNS, LF line ends, UTF-8 without a byte
    order mark, quoting by the csv module."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(CSV_COLUMNS)
    for r in rows:
        w.writerow([r.get(c, "") or "" for c in CSV_COLUMNS])
    return buf.getvalue().encode("utf-8")


def parse_sheet(data: bytes, name: str) -> tuple[list[dict[str, str]], list[str]]:
    """The rows of a queue sheet as dicts over CSV_COLUMNS, and the gaps found reading it.
    Nothing is stripped: a byte order mark, a wrong header or a short row is a gap."""
    gaps: list[str] = []
    if data.startswith(b"\xef\xbb\xbf"):
        return [], [f"{name} starts with a byte order mark; save it as UTF-8 without one"]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return [], [f"{name} is not UTF-8"]
    try:
        parsed = list(csv.reader(io.StringIO(text, newline="")))
    except csv.Error as e:
        return [], [f"{name} is not readable CSV: {e}"]
    if not parsed:
        return [], [f"{name} is empty; its first line must be the header {','.join(CSV_COLUMNS)}"]
    if tuple(parsed[0]) != CSV_COLUMNS:
        return [], [f"{name} header is not {','.join(CSV_COLUMNS)}"]
    rows: list[dict[str, str]] = []
    for n, cells in enumerate(parsed[1:], start=2):
        if len(cells) != len(CSV_COLUMNS):
            gaps.append(f"{name} line {n} holds {len(cells)} field(s), not {len(CSV_COLUMNS)}")
            continue
        rows.append(dict(zip(CSV_COLUMNS, cells)))
    return rows, gaps


def _missing_dirs(folder: pathlib.Path) -> list[pathlib.Path]:
    """The folders on the way to folder that do not exist yet, deepest first."""
    out: list[pathlib.Path] = []
    folder = pathlib.Path(folder)
    while not folder.exists() and folder.parent != folder:
        out.append(folder)
        folder = folder.parent
    return out


def write_all_new(files: Sequence[tuple[pathlib.Path, bytes]]) -> None:
    """Write every file new, all or nothing. If any write fails or is interrupted, each file
    this call already wrote is removed (each was new, so removing it overwrites nothing), so
    are the folders this call made, and the failure is a refusal."""
    made: list[pathlib.Path] = []
    dirs: list[pathlib.Path] = []
    for path, _ in files:
        dirs += [d for d in _missing_dirs(pathlib.Path(path).parent) if d not in dirs]
    try:
        for path, data in files:
            gc.write_new_file(pathlib.Path(path), data)
            made.append(pathlib.Path(path))
    except BaseException as e:
        for path in made:
            try:
                path.unlink()
            except OSError:
                pass
        for d in sorted(dirs, key=lambda p: len(p.parts), reverse=True):
            try:
                d.rmdir()
            except OSError:
                pass
        if isinstance(e, Exception):
            raise Refused(f"cannot write {pathlib.Path(files[len(made)][0]).name}: {type(e).__name__}; "
                          f"nothing is kept") from None
        raise


def _emit(lines: Sequence[str]) -> None:
    """Print after the files are written. A console that cannot show a character gets an
    escaped form, never a refusal."""
    text = "\n".join(lines)
    try:
        print(text)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(enc, "backslashreplace").decode(enc))


def _embed_json(obj: Any) -> str:
    """JSON safe inside a script block: review_packet's escaping of <, > and &, which covers
    '</' and '<!--', plus U+2028 and U+2029."""
    rp = rr.load_review_packet()
    return rp._embed_json(obj).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


# --- The page -----------------------------------------------------------------------------------

UI_TEXT: dict[str, str] = {
    "next": "Next undisposed",
    "save": "Save dispositions",
    "load": "Load dispositions file",
    "reviewer": "Reviewer name",
    "date": "Date for new dispositions (YYYY-MM-DD)",
    "progress": "{n} of {m} disposed",
    "item": "Unit {id}",
    "messages": "Judge messages (what both judges saw)",
    "subdimension": "Sub-dimension",
    "grader": "Grader",
    "calibrator": "Calibrator",
    "no_reply": "no calibrator reply (not in the calibrator sample)",
    "not_parsed": "reply {s}; no score",
    "cell": "score {score}; low confidence {low}",
    "yes": "yes",
    "no": "no",
    "grader_raw": "Grader reply that did not parse",
    "calibrator_raw": "Calibrator reply that did not parse",
    "error": "Error",
    "note": "Note (optional, one line)",
    "clear": "Clear this disposition",
    "means": "What each disposition means",
    "all_done": "Every item is disposed.",
    "empty": "The queue is empty; there is nothing to dispose.",
    "loaded": ("Loaded {n} row(s): {a} added, {c} changed, {x} cleared; {m} unknown unit id(s) skipped; "
               "{t} row(s) of another queue (tags or allowed dispositions differ) refused; "
               "{k} value(s) not allowed for their item refused."),
    "confirm_load": ("This file would change {c} disposition(s) and clear {x} disposition(s) or note(s) already "
                     "kept in this browser. Load it anyway?"),
    "load_cancelled": "Load cancelled; nothing changed.",
    "other_reviewer": "The file names {n} reviewer(s) other than the reviewer box; a saved sheet carries the box name.",
    "not_sheet": ("That file is not a dispositions sheet: it has no unit_id, tags, allowed_dispositions and "
                  "disposition columns."),
    "no_reviewer": "Saved, but the reviewer name is empty; the sheet will not validate until it is filled.",
    "saved": "Saved as {f}.",
    "changed": "Unit {id}: disposition changed from {old} to {v}.",
    "bad_box": "The date box does not hold a date YYYY-MM-DD that is not after today; new dispositions get today's date.",
    "bad_date": "The date box does not hold a date YYYY-MM-DD that is not after today; this disposition is dated {d}.",
    "restamped": "{n} disposition date(s) that were not a date YYYY-MM-DD up to today are now {d}.",
    "confirm_clear": "Clear the disposition and the note of unit {id}?",
    "storage_off": "This browser does not keep answers between visits; save the dispositions file before closing.",
}

_CSS_EXTRA = """
.tags{margin:4px 0 8px;padding-left:20px;font-size:13px}
.choices{display:flex;flex-direction:column;gap:4px;margin:10px 0}
.choice{font-size:14px}
.help{font-size:12px;color:var(--mute);margin:6px 0 0;padding-left:20px}
.note{width:100%;margin-top:4px}
.card.done{border-left:4px solid var(--acc)}
.card.jump{outline:2px solid var(--acc)}
#date{width:11em}
"""

_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>__TITLE__</title>
<style>__CSS__</style></head><body>
<header><div class="wrap">
<h1>__TITLE__</h1>
<div class="bar"><i id="bar"></i></div><span class="count" id="count"></span>
<button type="button" id="next">__NEXT__</button>
<input type="text" id="reviewer" placeholder="__REVIEWER__" aria-label="__REVIEWER__">
<input type="text" id="date" placeholder="YYYY-MM-DD" aria-label="__DATE__" title="__DATE__">
<button type="button" id="save">__SAVE__</button>
<button type="button" id="load">__LOAD__</button><input type="file" id="file" accept=".csv,text/csv" hidden>
<div class="status" id="status"></div>
</div></header>
<main class="wrap">
<div class="intro">__INTRO__</div>
<div id="items"></div>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>__JS__</script>
</body></html>
"""

_JS = r"""
(function(){
"use strict";
var D = JSON.parse(document.getElementById("data").textContent);
var U = D.ui, STORE = D.storage_key;
// date is what was typed in the date box on this visit, null when nothing was; it is never kept
var state = {answers:{}, reviewer:"", date:null};
var nodes = {}, controls = {};
var byId = {};
var storageWorks = true, lastStatus = "";
D.items.forEach(function(it){ byId[it.unit_id] = it; });
function load(){
  try {
    var raw = window.localStorage.getItem(STORE);
    if (raw) {
      var s = JSON.parse(raw);
      if (s && typeof s === "object") { state.answers = s.answers || {}; state.reviewer = s.reviewer || ""; }
    }
  } catch (e) { storageWorks = false; }
}
function status(text){
  lastStatus = text || "";
  document.getElementById("status").textContent = storageWorks ? lastStatus : (U.storage_off + (lastStatus ? " " + lastStatus : ""));
}
function save(){
  try { window.localStorage.setItem(STORE, JSON.stringify({answers:state.answers, reviewer:state.reviewer})); }
  catch (e) { storageWorks = false; status(lastStatus); }
}
function el(tag, cls, text){ var n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; }
function fmt(s, vals){ return s.replace(/\{(\w+)\}/g, function(_, k){ return vals[k] == null ? "" : String(vals[k]); }); }
function pad(n){ return (n < 10 ? "0" : "") + n; }
function today(){ var d = new Date(); return d.getFullYear() + "-" + pad(d.getMonth() + 1) + "-" + pad(d.getDate()); }
function validDate(s){
  if (typeof s !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(s)) return false;
  var y = +s.slice(0, 4), m = +s.slice(5, 7), d = +s.slice(8, 10), t = new Date(y, m - 1, d);
  if (t.getFullYear() !== y || t.getMonth() !== m - 1 || t.getDate() !== d) return false;
  return s <= today();
}
function stampDate(){ return validDate(state.date) ? state.date : today(); }
function ans(uid){ return state.answers[uid] || (state.answers[uid] = {}); }
function isDone(uid){ var a = state.answers[uid]; return !!(a && a.disposition); }
function disposedCount(){ var n = 0; D.items.forEach(function(it){ if (isDone(it.unit_id)) n++; }); return n; }
function progress(){
  var n = disposedCount();
  document.getElementById("count").textContent = fmt(U.progress, {n:n, m:D.items.length});
  document.getElementById("bar").style.width = (D.items.length ? Math.round(100 * n / D.items.length) : 100) + "%";
}
function mark(uid){ if (nodes[uid]) nodes[uid].classList.toggle("done", isDone(uid)); }
function judgeText(view, dim){
  if (!view) return U.no_reply;
  if (view.status !== "parsed") return fmt(U.not_parsed, {s:view.status});
  var low = view.low_confidence[dim] ? U.yes : U.no;
  return fmt(U.cell, {score:view.scores[dim], low:low}) + "\n" + (view.reasons[dim] || "");
}
function rawBlock(parent, label, view){
  if (!view || (view.reply == null && view.error == null)) return;
  parent.appendChild(el("h4", null, label));
  if (view.error != null) parent.appendChild(el("div", "kv", U.error + ": " + view.error));
  if (view.reply != null) parent.appendChild(el("pre", null, view.reply));
}
function card(it){
  var uid = it.unit_id, box = el("section", "card");
  box.setAttribute("data-unit", uid);
  box.appendChild(el("h2", null, fmt(U.item, {id:uid})));
  var tags = el("ul", "tags");
  it.tags.forEach(function(t){ tags.appendChild(el("li", null, D.tag_words[t] || t)); });
  box.appendChild(tags);
  var det = el("details");
  det.appendChild(el("summary", null, U.messages));
  it.messages.forEach(function(m){ det.appendChild(el("h4", null, m.role)); det.appendChild(el("pre", null, m.content)); });
  box.appendChild(det);
  var tw = el("div", "tw"), t = el("table"), head = el("tr");
  [U.subdimension, U.grader, U.calibrator].forEach(function(h){ head.appendChild(el("th", null, h)); });
  t.appendChild(head);
  D.dims.forEach(function(d){
    var tr = el("tr");
    tr.appendChild(el("td", null, d)); tr.appendChild(el("td", null, judgeText(it.grader, d)));
    tr.appendChild(el("td", null, judgeText(it.calibrator, d)));
    t.appendChild(tr);
  });
  tw.appendChild(t); box.appendChild(tw);
  rawBlock(box, U.grader_raw, it.grader);
  rawBlock(box, U.calibrator_raw, it.calibrator);
  var a = state.answers[uid] || {};
  var choices = el("div", "choices"), radios = [];
  it.allowed.forEach(function(v){
    var lab = el("label", "choice"), r = document.createElement("input");
    r.type = "radio"; r.name = "d-" + uid; r.value = v; r.checked = a.disposition === v;
    r.setAttribute("data-unit", uid); r.setAttribute("data-value", v);
    r.addEventListener("change", function(){
      if (!r.checked) return;
      var x = ans(uid), old = x.disposition;
      x.disposition = v; x.on = stampDate();
      save(); mark(uid); progress();
      // a radio that keeps focus turns arrow keys into a silent change of value; let them scroll instead
      r.blur();
      if (old && old !== v) status(fmt(U.changed, {id:uid, old:old, v:v}));
      else if (state.date !== null && !validDate(state.date)) status(fmt(U.bad_date, {d:x.on}));
    });
    radios.push(r);
    lab.appendChild(r); lab.appendChild(document.createTextNode(" " + v)); choices.appendChild(lab);
  });
  box.appendChild(choices);
  var note = el("input", "note");
  note.type = "text"; note.value = a.note || ""; note.placeholder = U.note;
  note.setAttribute("aria-label", U.note); note.setAttribute("data-note", uid);
  note.addEventListener("input", function(){ ans(uid).note = note.value; save(); });
  box.appendChild(note);
  controls[uid] = {radios: radios, note: note};
  var clear = el("button", null, U.clear);
  clear.type = "button"; clear.setAttribute("data-clear", uid);
  clear.addEventListener("click", function(){
    var cur = state.answers[uid];
    if (!cur || (!cur.disposition && !cur.note)) return;
    if (!window.confirm(fmt(U.confirm_clear, {id:uid}))) return;
    delete state.answers[uid];
    radios.forEach(function(x){ x.checked = false; });
    note.value = "";
    save(); mark(uid); progress();
  });
  box.appendChild(clear);
  var help = el("ul", "help");
  help.appendChild(el("li", null, U.means));
  it.allowed.forEach(function(v){ help.appendChild(el("li", null, v + ": " + D.means[v])); });
  box.appendChild(help);
  return box;
}
function build(){
  var list = document.getElementById("items");
  while (list.firstChild) list.removeChild(list.firstChild);
  nodes = {}; controls = {};
  D.items.forEach(function(it){ var b = card(it); nodes[it.unit_id] = b; list.appendChild(b); mark(it.unit_id); });
  document.getElementById("reviewer").value = state.reviewer;
  document.getElementById("date").value = state.date === null ? today() : state.date;
  progress();
  if (!D.items.length) status(U.empty);
  else if (!storageWorks) status(lastStatus);
}
function rows(){
  return D.items.map(function(it){
    var a = state.answers[it.unit_id] || {}, done = !!a.disposition;
    return {unit_id: it.unit_id, tags: it.tags.join(D.sep), allowed_dispositions: it.allowed.join(D.sep),
            disposition: done ? a.disposition : "", disposition_note: done ? (a.note || "") : "",
            disposed_by: done ? state.reviewer : "", disposed_on: done ? (a.on || "") : ""};
  });
}
function csvField(v){ v = v == null ? "" : String(v); return /[",\n\r]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
function csvText(cols, rs){ var out = cols.join(",") + "\n"; rs.forEach(function(r){ out += cols.map(function(c){ return csvField(r[c]); }).join(",") + "\n"; }); return out; }
function fileName(n){
  var d = new Date(), safe = String(D.run).replace(/[^A-Za-z0-9._-]/g, "_");
  var when = today().replace(/-/g, "") + "-" + pad(d.getHours()) + pad(d.getMinutes()) + pad(d.getSeconds());
  return D.file_stem + "-" + safe + "-" + D.queue_sha8 + "-" + n + "of" + D.items.length + "-" + when + ".csv";
}
function download(name, text){
  var blob = new Blob([text], {type:"text/csv;charset=utf-8"});
  var link = document.createElement("a");
  var made = URL.createObjectURL.call(URL, blob);
  link.download = name; link.href = made; document.body.appendChild(link); link.click();
  setTimeout(function(){ document.body.removeChild(link); URL.revokeObjectURL.call(URL, made); }, 0);
}
function parseCsv(text){
  var out = [], row = [], f = "", i = 0, q = false;
  text = text.replace(/^\uFEFF/, "");
  while (i < text.length) {
    var c = text[i];
    if (q) { if (c === '"') { if (text[i + 1] === '"') { f += '"'; i += 2; continue; } q = false; i++; continue; } f += c; i++; continue; }
    if (c === '"') { q = true; i++; continue; }
    if (c === ",") { row.push(f); f = ""; i++; continue; }
    if (c === "\r") { i++; continue; }
    if (c === "\n") { row.push(f); out.push(row); row = []; f = ""; i++; continue; }
    f += c; i++;
  }
  if (f !== "" || row.length) { row.push(f); out.push(row); }
  return out;
}
function cell(r, idx, c){ return c in idx ? (r[idx[c]] || "") : ""; }
function restore(text){
  var all = parseCsv(text); if (!all.length) { status(U.not_sheet); return; }
  var idx = {}; all[0].forEach(function(h, i){ idx[h] = i; });
  if (["unit_id", "tags", "allowed_dispositions", "disposition"].some(function(c){ return !(c in idx); })) { status(U.not_sheet); return; }
  var plan = [], skipped = 0, refused = 0, other = 0, added = 0, changed = 0, cleared = 0, names = {};
  all.slice(1).forEach(function(r){
    if (r.length === 1 && r[0] === "") return;
    var uid = cell(r, idx, "unit_id"), it = byId[uid];
    if (!it) { skipped++; return; }
    if (cell(r, idx, "tags") !== it.tags.join(D.sep) || cell(r, idx, "allowed_dispositions") !== it.allowed.join(D.sep)) { other++; return; }
    var v = cell(r, idx, "disposition");
    if (v && it.allowed.indexOf(v) < 0) { refused++; return; }
    var cur = state.answers[uid] || {}, note = v ? cell(r, idx, "disposition_note") : "", on = v ? cell(r, idx, "disposed_on") : "";
    if (!v) { if (cur.disposition || cur.note) cleared++; }
    else if (!cur.disposition) added++;
    else if (cur.disposition !== v || (cur.note || "") !== note || (cur.on || "") !== on) changed++;
    var by = v ? cell(r, idx, "disposed_by") : "";
    if (by) names[by] = true;
    plan.push({uid: uid, v: v, note: note, on: on});
  });
  if ((changed || cleared) && !window.confirm(fmt(U.confirm_load, {c:changed, x:cleared}))) { status(U.load_cancelled); return; }
  var named = Object.keys(names);
  if (!state.reviewer && named.length) state.reviewer = named[0];
  plan.forEach(function(p){
    if (!p.v) { delete state.answers[p.uid]; return; }
    var a = ans(p.uid); a.disposition = p.v; a.note = p.note; a.on = p.on;
  });
  save(); build();
  var msg = fmt(U.loaded, {n:plan.length, a:added, c:changed, x:cleared, m:skipped, t:other, k:refused});
  var others = named.filter(function(n){ return n !== state.reviewer; }).length;
  status(others ? msg + " " + fmt(U.other_reviewer, {n:others}) : msg);
}
function nextOpen(){
  var uid = null;
  for (var i = 0; i < D.items.length; i++) { if (!isDone(D.items[i].unit_id)) { uid = D.items[i].unit_id; break; } }
  if (uid === null) { status(U.all_done); return; }
  var box = nodes[uid];
  box.classList.add("jump"); box.scrollIntoView({block:"center"});
  setTimeout(function(){ box.classList.remove("jump"); }, 1500);
}
document.getElementById("reviewer").addEventListener("input", function(e){ state.reviewer = e.target.value; save(); });
document.getElementById("date").addEventListener("input", function(e){
  state.date = e.target.value;
  if (validDate(state.date)) {
    var n = 0;
    D.items.forEach(function(it){
      var a = state.answers[it.unit_id];
      if (a && a.disposition && !validDate(a.on)) { a.on = state.date; n++; }
    });
    if (n) status(fmt(U.restamped, {n:n, d:state.date}));
  } else status(U.bad_box);
  save();
});
document.getElementById("next").addEventListener("click", nextOpen);
document.getElementById("save").addEventListener("click", function(){
  var rs = rows(), name = fileName(disposedCount());
  download(name, csvText(D.columns, rs));
  var any = rs.some(function(r){ return r.disposition; });
  status(any && !state.reviewer ? U.no_reviewer : fmt(U.saved, {f:name}));
});
var fileIn = document.getElementById("file");
document.getElementById("load").addEventListener("click", function(){ fileIn.click(); });
fileIn.addEventListener("change", function(){
  var f = fileIn.files && fileIn.files[0]; if (!f) return;
  var rd = new FileReader(); rd.onload = function(){ restore(String(rd.result)); fileIn.value = ""; }; rd.readAsText(f);
});
load(); build();
})();
"""


def _intro(run_id: str, n: int) -> list[str]:
    return [
        f"The judge queue of run {run_id}: {n} item(s), in unit-id order. Each item is shown by its unit id only, "
        "with no worker model, log, sample id or epoch. Unit ids were assigned in a seeded shuffle.",
        "For each item, read the judge messages and both judges' replies, then pick one of the dispositions the "
        "item allows. A note is optional. Grader scores are of record. " + NO_FIGURE_CHANGES,
        "Answers are kept in this browser. Save dispositions downloads the sheet; give that file to "
        "scripts/judge_queue.py validate and then record. Load dispositions file reads a saved sheet back.",
        "The date box starts at today's date on every visit. A date typed there holds until the page is closed, and "
        "dispositions already given keep their own date.",
    ]


def page_data(run_id: str, queue_sha: str, items: Sequence[Mapping[str, Any]],
              messages: Mapping[str, Sequence[Mapping[str, str]]]) -> dict[str, Any]:
    """The page's data block: each item's unit id, tags, allowed dispositions, judge
    messages and both judges' reply views. No model id, log, sample id or epoch."""
    out = []
    for it in items:
        uid = str(it["unit_id"])
        out.append({"unit_id": uid, "tags": list(it["tags"]), "allowed": list(it["allowed_dispositions"]),
                    "messages": [{"role": str(m["role"]), "content": str(m["content"])} for m in messages[uid]],
                    "grader": it.get("grader"), "calibrator": it.get("calibrator")})
    return {"title": f"Judge queue dispositions: run {run_id}", "run": run_id,
            "storage_key": f"judge-queue:{run_id}:{queue_sha}", "columns": list(CSV_COLUMNS), "sep": LIST_SEP,
            "dims": list(gp.DIMENSIONS), "tag_words": TAG_WORDS, "means": DISPOSITION_MEANS, "ui": UI_TEXT,
            "file_stem": FILLED_FILE_STEM, "queue_sha8": str(queue_sha)[:8], "items": out}


def render_page(data: Mapping[str, Any]) -> str:
    """The self-contained page: no external asset, data as escaped JSON, every data string
    inserted with textContent."""
    import html

    esc = html.escape
    rp = rr.load_review_packet()
    ui = data["ui"]
    intro = "".join(f"<p>{esc(p)}</p>" for p in _intro(data["run"], len(data["items"])))
    page = _PAGE
    for marker, value in (("__CSS__", (rp._CSS.strip() + _CSS_EXTRA)), ("__NEXT__", esc(ui["next"])),
                          ("__REVIEWER__", esc(ui["reviewer"])), ("__DATE__", esc(ui["date"])),
                          ("__SAVE__", esc(ui["save"])), ("__LOAD__", esc(ui["load"])),
                          ("__INTRO__", intro), ("__TITLE__", esc(data["title"]))):
        page = page.replace(marker, value)
    # script and data last, so no marker inside data is ever replaced
    page = page.replace("__JS__", _JS.strip())
    return page.replace("__DATA__", _embed_json(data))


def blank_rows(items: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    return [{"unit_id": str(it["unit_id"]), "tags": LIST_SEP.join(it["tags"]),
             "allowed_dispositions": LIST_SEP.join(it["allowed_dispositions"]), "disposition": "",
             "disposition_note": "", "disposed_by": "", "disposed_on": ""} for it in items]


# --- build --------------------------------------------------------------------------------------

def _model_strings(worker_logs: Sequence[Mapping[str, Any]]) -> list[str]:
    """Every worker model id and the part of it after the provider, longest first."""
    out: set[str] = set()
    for w in worker_logs:
        model = str(w.get("model") or "")
        if model:
            out.add(model)
            tail = model.split("/", 1)[-1]
            if tail:
                out.add(tail)
    return sorted(out, key=lambda s: (-len(s), s))


def model_word_items(items: Sequence[Mapping[str, Any]], messages: Mapping[str, Sequence[Mapping[str, str]]]) -> int:
    """Queue items whose judge messages or replies name a model word as a whole word, by the
    review packet's test (review_schema.model_hint_hits). Counted and disclosed, never
    redacted, as the review packet does for worker texts."""
    n = 0
    for it in items:
        uid = str(it["unit_id"])
        texts = [str(m.get("content") or "") for m in messages.get(uid, [])]
        texts += [json.dumps(it.get("grader"), sort_keys=True), json.dumps(it.get("calibrator"), sort_keys=True)]
        if any(rs.model_hint_hits(t) for t in texts):
            n += 1
    return n


def unfinished_build(folder: pathlib.Path) -> str | None:
    """What to say of a queue folder a killed build left, else None. queue-meta.json is written
    last, so a folder that holds the sheet or the page without it was never finished. A folder
    that holds a record is not spoken for here."""
    folder = pathlib.Path(folder)
    left = [name for name in (BLANK_FILE, PAGE_FILE) if (folder / name).exists()]
    if not left or (folder / META_FILE).exists() or (folder / RECORD_FILE).exists():
        return None
    return (f"the judge queue folder holds {' and '.join(left)} but no {META_FILE}, which build writes last: that build "
            f"was cut off and nothing was recorded from it. This folder may be deleted (only the queue files, if it "
            f"holds anything else); then run build again")


def write_queue(folder: pathlib.Path, *, run_id: str, items: Sequence[Mapping[str, Any]],
                messages: Mapping[str, Sequence[Mapping[str, str]]], queue_sha: str, evidence_file: str,
                evidence_sha: str, worker_logs: Sequence[Mapping[str, Any]], built_on: str) -> dict[str, Any]:
    """Write queue-blank.csv, queue-page.html and queue-meta.json into folder, after every
    check: none of the four queue files exists, items are in unit-id order and no worker
    model id appears in the page or the sheet, in any letter case. Returns the meta body."""
    folder = pathlib.Path(folder)
    gaps: list[str] = []
    present = [name for name in QUEUE_FILES if (folder / name).exists()]
    if present:
        gaps.append(unfinished_build(folder) or f"the judge queue folder already holds {', '.join(present)}; "
                    f"queue files are never overwritten")
    uids = [str(it["unit_id"]) for it in items]
    if uids != sorted(uids) or len(set(uids)) != len(uids):
        gaps.append("the queue items are not in unit-id order or repeat a unit id")
    missing = [u for u in uids if u not in messages]
    if missing:
        gaps.append(f"{len(missing)} queue item(s) have no rebuilt judge messages")
    if gaps:
        raise Refused(gaps)
    blank = csv_bytes(blank_rows(items))
    page = render_page(page_data(run_id, queue_sha, items, messages)).encode("utf-8")
    shown = (page + b"\n" + blank).lower()        # a model id counts in any letter case
    leaks = [s for s in _model_strings(worker_logs) if s.lower().encode("utf-8") in shown]
    if leaks:
        raise Refused(f"{len(leaks)} worker model id string(s) appear in the page or the sheet (a judge message or "
                      f"reply quotes one), so the queue cannot be shown blind; nothing is written")
    meta = {"run": run_id, "queue_items": len(items), "by_tag": gs.queue_counts(items)["by_tag"],
            "model_word_items": model_word_items(items, messages), "queue_json_sha256": queue_sha,
            "grading_evidence": {"file": evidence_file, "sha256": evidence_sha},
            "files": {BLANK_FILE: gc.sha256_bytes(blank), PAGE_FILE: gc.sha256_bytes(page)},
            "built_on": built_on, "statement": STATEMENT}
    write_all_new([(folder / BLANK_FILE, blank), (folder / PAGE_FILE, page),
                   (folder / META_FILE, gc.canonical_bytes(meta))])
    return meta


def default_admit(paths: Sequence[str]) -> tuple[list[Any], dict[str, Any]]:
    """The worker logs admitted as the grading job admits them, and the rebuilt evaluation
    cases."""
    cases = gc.eval_cases()
    return gc.admit_worker_logs([pathlib.Path(p) for p in paths], cases=cases), cases


def _inside_or_equal(a: pathlib.Path, b: pathlib.Path) -> bool:
    return a == b or b in a.parents


def unsealed_queue(args: argparse.Namespace, *, resamples: int = gs.BOOTSTRAP_RESAMPLES) -> dict[str, Any]:
    """The unseal gate of scripts/unseal_report.py: both run-report freeze checks through
    run_report.build_report, then, inside its judge callback, the committed grading
    evidence, its worker logs, the sealed files and the recompute. Refused unless every
    check passes; nothing from the sealed folder is printed."""
    repo = pathlib.Path(args.repo) if args.repo else REPO
    evidence_path = pathlib.Path(args.grading_evidence) if args.grading_evidence else repo / uns.EVIDENCE_DEFAULT
    got: dict[str, Any] = {}

    def judge(checks: Any, workers: Sequence[Any]) -> dict[str, Any]:
        if not checks.passed:
            raise Refused("both run-report freeze checks must pass before the sealed folder is opened")
        evidence, evidence_sha = uns.committed_evidence(repo, evidence_path)
        uns.check_evidence_logs(evidence, checks)
        folder = uns.check_sealed_files(args.sealed_dir, evidence, repo)
        rec = uns.recompute(folder, evidence, resamples=resamples)
        got.update(rec)
        got.update(evidence=evidence, evidence_sha=evidence_sha, evidence_file=evidence_path.name,
                   run_id=str((checks.record.meta or {}).get("run_id") or ""), sealed_folder=folder)
        return {"text": [], "still_not_available": {}}

    workers = [rr.LogInput(label, path, rr.read_log(path, f"worker {label}"), "worker") for label, path in args.worker]
    template = rr.LogInput("template", args.template, rr.read_log(args.template, "template"), "template")
    _, payload = rr.build_report(
        workers, template, packet_dir=args.packet_dir, manifest=args.manifest, freeze_commit=args.freeze_commit,
        second_look_dir=args.second_look_dir, second_look_manifest=args.second_look_manifest,
        second_look_commit=args.second_look_commit, blind_check_dir=args.blind_check_dir, repo=args.repo,
        max_tokens_pin=args.max_tokens_pin, args=args, judge=judge)
    if payload["withheld"]:
        reasons = "; ".join(payload["withheld_reasons"])
        raise Refused(f"both run-report freeze checks must pass before the sealed folder is opened: {reasons}")
    if "queue" not in got:
        raise Refused("the unseal checks did not run")
    if not got["run_id"]:
        raise Refused("the frozen record's packet-meta.json names no run id")
    return got


def rebuilt_messages(got: Mapping[str, Any], worker_paths: Sequence[str],
                     admit: Callable[[Sequence[str]], tuple[Sequence[Any], Mapping[str, Any]]]) -> dict[str, list]:
    """The judge messages of every queue item, rebuilt from the admitted worker logs and the
    rebuilt cases, each refused unless it hashes to the plan's messages hash."""
    logs, cases = admit(worker_paths)
    have = {(str(w.model), str(w.sha256)) for w in logs}
    want = {(str(w["model"]), str(w["sha256"])) for w in got["worker_logs"]}
    if have != want:
        raise Refused("the admitted worker logs are not the logs the sealed unit map names (matched by model and "
                      "SHA-256)")
    by_model = {str(w.model): w for w in logs}
    units = got["plan"]["units"]
    out: dict[str, list] = {}
    bad = 0
    for it in got["queue"]:
        uid = str(it["unit_id"])
        unit = units.get(uid)
        if unit is None:
            raise Refused(f"queue item {uid} is not a unit of the plan")
        try:
            msgs = gc.unit_messages(unit, by_model, cases)
        except gc.Refused as e:
            raise Refused(str(e)) from None
        if gc.messages_sha256(msgs) != unit.get("messages_sha256"):
            bad += 1
            continue
        out[uid] = msgs
    if bad:
        raise Refused(f"the rebuilt judge messages of {bad} queue item(s) do not hash to the plan's messages hash, "
                      f"so the page could not show what the judges saw")
    return out


def queue_folder(args: argparse.Namespace, run_id: str, sealed_folder: pathlib.Path) -> pathlib.Path:
    """The queue folder: --queue-dir, or <packet-dir parent>/<run-id>-judge-queue. Refused
    inside the packet folder or the sealed folder."""
    packet = pathlib.Path(args.packet_dir).resolve()
    folder = (pathlib.Path(args.queue_dir) if args.queue_dir else packet.parent / f"{run_id}{QUEUE_DIR_SUFFIX}")
    folder = folder.resolve()
    if _inside_or_equal(folder, packet):
        raise Refused("the judge queue folder must not be the packet folder or sit inside it")
    if _inside_or_equal(folder, pathlib.Path(sealed_folder).resolve()):
        raise Refused("the judge queue folder must not be the sealed folder or sit inside it")
    return folder


def cmd_build(args: argparse.Namespace, *, resamples: int, admit: Callable | None) -> int:
    got = unsealed_queue(args, resamples=resamples)
    folder = queue_folder(args, got["run_id"], got["sealed_folder"])
    messages = rebuilt_messages(got, [p for _, p in args.worker], admit or default_admit)
    queue_sha = str(((got["evidence"].get("sealed") or {}).get("files") or {}).get(gc.SEALED_QUEUE) or "")
    meta = write_queue(folder, run_id=got["run_id"], items=got["queue"], messages=messages, queue_sha=queue_sha,
                       evidence_file=got["evidence_file"], evidence_sha=got["evidence_sha"],
                       worker_logs=got["worker_logs"], built_on=_today().isoformat())
    _emit([f"judge queue folder: {folder}",
           f"queue items: {meta['queue_items']}" if meta["queue_items"] else
           "queue items: 0 (the queue is empty; the sheet and the page hold no item)",
           f"items whose judge messages or replies name a model word (shown, not redacted): "
           f"{meta['model_word_items']}"])
    return EXIT_OK


# --- validate and record ------------------------------------------------------------------------

def _read_json(path: pathlib.Path, what: str) -> dict:
    try:
        body = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise Refused(f"cannot read the {what} {path.name}: {type(e).__name__}") from None
    if not isinstance(body, dict):
        raise Refused(f"the {what} {path.name} is not a JSON object")
    return body


def _iso(text: str) -> _dt.date | None:
    if not _DATE_RE.fullmatch(text or ""):
        return None
    try:
        return _dt.date.fromisoformat(text)
    except ValueError:
        return None


def check_filled(queue_dir: Any, filled: Any) -> dict[str, Any]:
    """Every check of a filled sheet against the queue folder; refused with every gap found.
    Returns the meta, the rows in unit-id order and the tally."""
    folder = pathlib.Path(queue_dir)
    meta_path = folder / META_FILE
    if not meta_path.is_file():
        raise Refused(unfinished_build(folder) or f"{META_FILE} is missing from the judge queue folder; run build first")
    meta = _read_json(meta_path, "queue meta file")
    gaps: list[str] = []
    files = meta.get("files") or {}
    for name in (BLANK_FILE, PAGE_FILE):
        path = folder / name
        if not path.is_file():
            gaps.append(f"{name} is missing from the judge queue folder")
        elif gc.sha256_file(path) != files.get(name):
            gaps.append(f"{name} does not hash to {META_FILE}")
    built_on = _iso(str(meta.get("built_on") or ""))
    if built_on is None:
        gaps.append(f"{META_FILE} holds no built_on date")
    if gaps:
        raise Refused(gaps)
    blank, blank_gaps = parse_sheet((folder / BLANK_FILE).read_bytes(), BLANK_FILE)
    if blank_gaps:
        raise Refused(blank_gaps)
    if len(blank) != meta.get("queue_items"):
        raise Refused(f"{BLANK_FILE} holds {len(blank)} row(s), not the {meta.get('queue_items')} of {META_FILE}")
    filled = pathlib.Path(filled)
    try:
        data = filled.read_bytes()
    except OSError as e:
        raise Refused(f"cannot read the filled sheet {filled.name}: {type(e).__name__}") from None
    rows, gaps = parse_sheet(data, filled.name)
    if not rows and gaps:
        raise Refused(gaps)
    want = [r["unit_id"] for r in blank]
    ids = [r["unit_id"] for r in rows]
    if ids != want:
        want_set, id_set = set(want), set(ids)
        missing = [u for u in want if u not in id_set]
        extra = [u for u in ids if u not in want_set]
        dup = sorted(u for u, n in Counter(ids).items() if n > 1)
        if missing:
            gaps.append(f"{len(missing)} queue item(s) have no row: {', '.join(missing[:10])}")
        if extra:
            gaps.append(f"{len(extra)} row(s) name a unit id outside the queue: {', '.join(extra[:10])}")
        if dup:
            gaps.append(f"{len(dup)} unit id(s) have more than one row: {', '.join(dup[:10])}")
        if not missing and not extra and not dup:
            gaps.append("the rows are not in the blank sheet's unit-id order")
    blank_by = {r["unit_id"]: r for r in blank}
    today = _today()
    seen: set[str] = set()
    for r in rows:
        uid = r["unit_id"]
        b = blank_by.get(uid)
        if b is None or uid in seen:
            continue
        seen.add(uid)
        for c in CSV_COLUMNS:
            if "\n" in r[c] or "\r" in r[c]:
                gaps.append(f"unit {uid}: {c} holds a line break; keep each field on one line")
        if r["tags"] != b["tags"]:
            gaps.append(f"unit {uid}: tags differ from the blank sheet")
        if r["allowed_dispositions"] != b["allowed_dispositions"]:
            gaps.append(f"unit {uid}: allowed_dispositions differ from the blank sheet")
        d = r["disposition"]
        allowed = b["allowed_dispositions"].split(LIST_SEP) if b["allowed_dispositions"] else []
        if not d:
            set_cols = [c for c in ("disposition_note", "disposed_by", "disposed_on") if r[c]]
            if set_cols:
                gaps.append(f"unit {uid}: {', '.join(set_cols)} set with no disposition")
            continue
        if d not in allowed:
            gaps.append(f"unit {uid}: disposition {d!r} is not one this item allows ({', '.join(allowed)})")
        if not r["disposed_by"].strip():
            gaps.append(f"unit {uid}: disposed_by is empty")
        on = _iso(r["disposed_on"])
        if on is None:
            gaps.append(f"unit {uid}: disposed_on {r['disposed_on']!r} is not a date YYYY-MM-DD")
        elif built_on is not None and on < built_on:
            gaps.append(f"unit {uid}: disposed_on {on.isoformat()} is before the queue was built ({built_on.isoformat()})")
        elif on > today:
            gaps.append(f"unit {uid}: disposed_on {on.isoformat()} is after today ({today.isoformat()})")
    reviewers = sorted({r["disposed_by"] for r in rows if r["disposition"] and r["disposed_by"]})
    if len(reviewers) > 1:
        gaps.append(f"the sheet names {len(reviewers)} reviewers in disposed_by; one reviewer disposes the queue")
    if gaps:
        raise Refused(gaps)
    t = tally([r["disposition"] for r in rows])
    dates = sorted(r["disposed_on"] for r in rows if r["disposition"])
    return {"meta": meta, "rows": rows, **t, "reviewer": reviewers[0] if reviewers else None,
            "first_disposed_on": dates[0] if dates else None, "last_disposed_on": dates[-1] if dates else None}


def summary_lines(result: Mapping[str, Any]) -> list[str]:
    lines = [f"queue items: {result['resolution']['queue_items']}"]
    lines += [f"  {v}: {n}" for v, n in result["counts"].items()]
    lines.append(f"  undisposed: {result['undisposed']}")
    lines.append(f"resolution rate: {rate_text(result['resolution'])}")
    return lines


def cmd_validate(args: argparse.Namespace) -> int:
    result = check_filled(args.queue_dir, args.filled)
    print("\n".join(summary_lines(result)))
    return EXIT_OK


def evidence_body(result: Mapping[str, Any], *, meta_sha: str, record_sha: str, recorded_on: str) -> dict[str, Any]:
    meta = result["meta"]
    return {"evidence": EVIDENCE_KIND, "run": meta.get("run"), "queue_items": result["resolution"]["queue_items"],
            "queue_json_sha256": meta.get("queue_json_sha256"), "queue_meta_sha256": meta_sha,
            "dispositions_csv_sha256": record_sha, "counts": dict(result["counts"]),
            "undisposed": result["undisposed"], "resolution": dict(result["resolution"]),
            "reviewer": result["reviewer"], "first_disposed_on": result["first_disposed_on"],
            "last_disposed_on": result["last_disposed_on"], "recorded_on": recorded_on, "statement": STATEMENT}


def evidence_target_gaps(repo: pathlib.Path, evidence_path: pathlib.Path) -> list[str]:
    """Why the evidence file could not be written where resolution_block will look for it:
    --repo must be a git work tree and the evidence path must sit inside it, under a folder
    (or a folder still to be made), not under a file. Runs a read-only git query only."""
    repo = pathlib.Path(repo)
    if not repo.is_dir():
        return [f"the repository folder {repo} does not exist; give --repo as the repository"]
    gaps: list[str] = []
    probe = subprocess.run(["git", "-C", str(repo), "rev-parse", "--is-inside-work-tree"], capture_output=True)
    if probe.returncode != 0 or probe.stdout.strip() != b"true":
        gaps.append(f"the repository folder {repo} is not a git work tree; the evidence file must be committed there")
    target = pathlib.Path(evidence_path).resolve()
    try:
        target.relative_to(repo.resolve())
    except ValueError:
        gaps.append(f"the evidence file {target.name} is not inside the repository {repo}")
    nearest = target.parent
    while not nearest.exists() and nearest.parent != nearest:
        nearest = nearest.parent
    if not nearest.is_dir():
        gaps.append(f"the evidence file {target.name} would sit under {nearest.name}, which is a file, not a folder")
    return gaps


def other_queue_gaps(repo: pathlib.Path, body: Mapping[str, Any], run: str | None = None) -> list[str]:
    """Why body, a queue-meta.json or a dispositions evidence, is not of the sealed queue the committed
    grading evidence names. With run, the frozen record's run id, body must name that run too."""
    try:
        evidence, _ = uns.committed_evidence(pathlib.Path(repo), pathlib.Path(repo) / uns.EVIDENCE_DEFAULT)
    except uns.Refused as e:
        return [f"the grading evidence that names the sealed queue: {e}"]
    want = ((evidence.get("sealed") or {}).get("files") or {}).get(gc.SEALED_QUEUE)
    gaps = []
    if not want or body.get("queue_json_sha256") != want:
        gaps.append("it was made from another queue: its queue_json_sha256 is not the SHA-256 of the sealed queue.json "
                    "the committed grading evidence records")
    if run is not None and body.get("run") != run:
        gaps.append("it names another run than the frozen record")
    return gaps


def cmd_record(args: argparse.Namespace) -> int:
    folder = pathlib.Path(args.queue_dir)
    repo = pathlib.Path(args.repo) if args.repo else REPO
    evidence_path = pathlib.Path(args.evidence) if args.evidence else repo / EVIDENCE_DEFAULT
    gaps: list[str] = []
    result = None
    try:
        result = check_filled(folder, args.filled)
    except Refused as e:
        gaps += e.gaps
    if result is not None and result["resolution"]["queue_items"] and not result["resolution"]["disposed"]:
        gaps.append(f"the filled sheet holds no disposition for any of the {result['resolution']['queue_items']} queue "
                    f"item(s), so it is most likely the blank sheet; give the sheet saved from the page. A partly "
                    f"filled sheet is allowed (decision D-R25). Nothing was written")
    if (folder / RECORD_FILE).exists() and not evidence_path.exists():
        gaps.append(f"{RECORD_FILE} already exists in the judge queue folder and the evidence file "
                    f"{evidence_path.name} does not: the record step was cut off between its two writes, unless the "
                    f"evidence file was written to another path or moved. {RECORD_FILE} is never overwritten. If no "
                    f"evidence file was ever written or committed, remove {RECORD_FILE} by hand, add a row to "
                    f"DEVIATIONS.md (decision D-R25) and run record again")
    elif (folder / RECORD_FILE).exists():
        gaps.append(f"{RECORD_FILE} already exists in the judge queue folder; it is never overwritten")
    if evidence_path.exists():
        gaps.append(f"the evidence file {evidence_path.name} already exists; it is never overwritten")
    elif (repo / EVIDENCE_DEFAULT).exists():
        gaps.append(f"this run has a dispositions evidence file already, {EVIDENCE_DEFAULT.name}; one run has one record")
    target_gaps = evidence_target_gaps(repo, evidence_path)
    gaps += target_gaps
    if result is not None and not target_gaps:
        gaps += [f"{META_FILE} in the judge queue folder: {g}" for g in other_queue_gaps(repo, result["meta"])]
    if gaps or result is None:
        raise Refused(gaps)
    recorded_on = _today().isoformat()
    record = csv_bytes(result["rows"])
    body = evidence_body(result, meta_sha=gc.sha256_file(folder / META_FILE), record_sha=gc.sha256_bytes(record),
                         recorded_on=recorded_on)
    lines = [*summary_lines(result), f"wrote {RECORD_FILE} in {folder}",
             f"wrote {evidence_path} (counts only; the author commits it)"]
    if result["reviewer"]:
        lines += ["commit trailer (copy the next line into the commit message):",
                  f"Dispositioned-by: {result['reviewer']}, {recorded_on}"]
    else:
        lines.append("no item is disposed, so there is no reviewer for a commit trailer")
    write_all_new([(folder / RECORD_FILE, record), (evidence_path, gc.canonical_bytes(body))])
    _emit(lines)
    return EXIT_OK


# --- Library function for scripts/unseal_report.py ----------------------------------------------

def committed_evidence(repo: pathlib.Path, evidence: pathlib.Path) -> tuple[dict, str]:
    """The dispositions evidence body and its SHA-256, refused unless the file sits in the
    repository, is tracked at HEAD and has no change against HEAD."""
    repo, evidence = pathlib.Path(repo).resolve(), pathlib.Path(evidence).resolve()
    try:
        rel = evidence.relative_to(repo).as_posix()
    except ValueError:
        raise Refused("the dispositions evidence file is not inside the repository") from None
    if not evidence.is_file():
        raise Refused(f"the dispositions evidence file {rel} is missing")

    def git(*a: str) -> int:
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True).returncode

    if git("ls-files", "--error-unmatch", "--", rel) != 0:
        raise Refused(f"the dispositions evidence file {rel} is not committed")
    if git("cat-file", "-e", f"HEAD:{rel}") != 0:
        raise Refused(f"the dispositions evidence file {rel} is not in the HEAD commit")
    if git("diff", "--quiet", "HEAD", "--", rel) != 0:
        raise Refused(f"the dispositions evidence file {rel} differs from the HEAD commit")
    data = evidence.read_bytes()
    try:
        body = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise Refused(f"the dispositions evidence file {rel} cannot be read: {type(e).__name__}") from None
    if not isinstance(body, dict) or body.get("evidence") != EVIDENCE_KIND:
        raise Refused(f"{rel} is not a {EVIDENCE_KIND} evidence file")
    return body, gc.sha256_bytes(data)


def resolution_block(queue_items: Sequence[Mapping], queue_dir: str | pathlib.Path,
                     evidence_path: str | pathlib.Path, repo: str | pathlib.Path, *,
                     queue_sha256: str | None = None, run: str | None = None) -> dict:
    """The recorded dispositions of the recomputed queue, as counts per value and the
    resolution rate. Refused unless the evidence file is committed, dispositions.csv hashes
    to it, its unit ids are the queue's in order, every disposition is empty or one the
    recomputed item allows, and the evidence's counts, undisposed count and resolution equal
    what dispositions.csv gives. When queue_sha256 (the sealed queue.json's SHA-256 the
    grading evidence records) or run (the frozen record's run id) is given, the evidence
    must name the same, so a record made from another queue build is refused. It reads no
    grade and changes nothing in the aggregates."""
    evidence_path = pathlib.Path(evidence_path)
    body, sha = committed_evidence(pathlib.Path(repo), evidence_path)
    gaps: list[str] = []
    if queue_sha256 is not None and body.get("queue_json_sha256") != queue_sha256:
        gaps.append("the dispositions evidence was made from another queue: its queue_json_sha256 is not the "
                    "SHA-256 of the sealed queue.json the grading evidence records")
    if run is not None and body.get("run") != run:
        gaps.append("the dispositions evidence names another run than the frozen record")
    path = pathlib.Path(queue_dir) / RECORD_FILE
    if not path.is_file():
        raise Refused([*gaps, f"{RECORD_FILE} is missing from the judge queue folder"])
    data = path.read_bytes()
    if gc.sha256_bytes(data) != body.get("dispositions_csv_sha256"):
        gaps.append(f"{RECORD_FILE} does not match the SHA-256 the dispositions evidence records")
    rows, read_gaps = parse_sheet(data, RECORD_FILE)
    if read_gaps:
        raise Refused(gaps + read_gaps)
    want = [str(i["unit_id"]) for i in queue_items]
    if [r["unit_id"] for r in rows] != want:
        gaps.append(f"the unit ids of {RECORD_FILE} are not the recomputed queue's, in order")
    allowed = {str(i["unit_id"]): tuple(i["allowed_dispositions"]) for i in queue_items}
    bad = [r["unit_id"] for r in rows if r["disposition"] and r["disposition"] not in allowed.get(r["unit_id"], ())]
    if bad:
        gaps.append(f"{len(bad)} disposition(s) in {RECORD_FILE} are not allowed for their recomputed queue item")
    if gaps:
        raise Refused(gaps)
    t = tally([r["disposition"] for r in rows])
    for key in ("counts", "undisposed", "resolution"):
        if body.get(key) != t[key]:
            gaps.append(f"the dispositions evidence's {key} differ from what {RECORD_FILE} gives")
    if body.get("queue_items") != len(want):
        gaps.append("the dispositions evidence's queue_items differ from the recomputed queue")
    if gaps:
        raise Refused(gaps)
    return {"evidence_file": evidence_path.name, "evidence_sha256": sha, "queue_items": len(want),
            "counts": t["counts"], "undisposed": t["undisposed"], "resolution": t["resolution"]}


# --- CLI ----------------------------------------------------------------------------------------

COMMANDS = ("build", "validate", "record")


def build_parser() -> argparse.ArgumentParser:
    p = uns.parser()
    p.prog = "judge_queue.py build"
    p.description = ("Build the judge-queue dispositions sheet and page after the unseal gate (no model call). "
                     "Takes every scripts/unseal_report.py argument.")
    p.add_argument("--queue-dir", default=None,
                   help=f"the judge queue folder (default <packet-dir parent>/<run-id>{QUEUE_DIR_SUFFIX})")
    return p


def sheet_parser(command: str) -> argparse.ArgumentParser:
    p = rr._Parser(prog=f"judge_queue.py {command}", add_help=False,
                   description=("Check a filled dispositions sheet." if command == "validate" else
                                "Check a filled dispositions sheet, then write dispositions.csv and the public "
                                "evidence file (counts only)."))
    p.add_argument("-h", "--help", action=rr._HelpAction, help="show this help and exit 3")
    p.add_argument("--queue-dir", required=True, help="the judge queue folder written by build")
    p.add_argument("--filled", required=True, help="the filled sheet saved from the page")
    if command == "record":
        p.add_argument("--repo", default=None, help="the repository (default: this repository)")
        p.add_argument("--evidence", default=None,
                       help=f"the public evidence file (default {EVIDENCE_DEFAULT.as_posix()} in --repo)")
    return p


def _usage() -> str:
    return "usage: judge_queue.py {build,validate,record} ... (see the module docstring)"


def main(argv: Sequence[str] | None = None, *, resamples: int = gs.BOOTSTRAP_RESAMPLES,
         admit: Callable[[Sequence[str]], tuple[Sequence[Any], Mapping[str, Any]]] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS:
        print(_usage(), file=sys.stderr)
        print(f"REFUSED: give one command of {', '.join(COMMANDS)}", file=sys.stderr)
        return EXIT_REFUSED
    command, rest = argv[0], argv[1:]
    args = (build_parser() if command == "build" else sheet_parser(command)).parse_args(rest)
    try:
        if command == "build":
            return cmd_build(args, resamples=resamples, admit=admit)
        if command == "validate":
            return cmd_validate(args)
        return cmd_record(args)
    except Refused as e:
        if len(e.gaps) == 1:
            print(f"REFUSED: {e.gaps[0]}", file=sys.stderr)
        else:
            print(f"REFUSED: {len(e.gaps)} gap(s)", file=sys.stderr)
            for gap in e.gaps:
                print(f"  - {gap}", file=sys.stderr)
        return EXIT_REFUSED
    except (rr.Refused, rr.GateError, gc.Refused) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except Exception as e:  # noqa: BLE001 - an unreadable input must never read as a sheet
        print(f"REFUSED: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
