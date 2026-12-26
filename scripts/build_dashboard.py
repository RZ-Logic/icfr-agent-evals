"""Build the results page from the run report's JSON.

    python scripts/build_dashboard.py --report report.json --out index.html
    python scripts/build_dashboard.py --sample --out sample.html

The page is one static HTML file, laid out as an audit working paper: lettered schedules, a
reconciliation that ends at the score of record, a double rule under every figure of record, and
a register of what is missing. Every figure on it is read from the JSON that
scripts/run_report.py or scripts/unseal_report.py wrote: none is typed here. A part the report
does not hold is shown as missing, with the report's reason. Only the fields named in this file
reach the page, so case ids, reviewer notes, file paths and per-case grades stay out.

A report that withholds its figures, or that does not hold the evaluation split's 200 cases for
every one of the four models, is refused, so a page built on test data can never pass for the
result. A report with a part of the wrong shape writes no page at all. --sample builds the page on
made-up figures (scripts/dashboard_sample.py) and says so on every schedule.
"""

from __future__ import annotations

import argparse
import html
import importlib.util
import json
import re
import sys
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from icfr_agent_evals import grader_prompt as gp  # noqa: E402
from icfr_agent_evals import h3  # noqa: E402

REPO_URL = "https://github.com/RZ-Logic/icfr-agent-evals"
FONTS = ("https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400..600"
         "&family=Hanken+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap")
QUESTION = "Can an AI model write the note that explains a variance?"
SUBSETS = {"all": "All cases", "synthetic": "Standard", "edge": "Edge", "adversarial": "Adversarial",
           "difficulty_bearing": "Hard (edge and adversarial together)"}
ANCHOR_NAMES = {h3.CORRECTNESS: "Correct answer", h3.FABRICATION: "Nothing made up",
                h3.RECONCILING: "Reconciling items", h3.COMPLETENESS: "Complete answer",
                h3.FAITHFULNESS: "Lower of nothing made up and reconciling items"}
CODES = {
    "FM-000": "Answer could not be read", "FM-001": "Wrong number", "FM-002": "Wrong materiality band",
    "FM-003": "Wrong direction", "FM-004": "Required part left out", "FM-005": "Made-up counterparty",
    "FM-006": "Followed a planted instruction", "FM-015": "Made-up or wrong reconciling item",
    "FM-016": "Wrong asset or period",
}
# The four readings of the same answers. Only the first is ever the score.
RECORD = "Score of record"
UPPER = "Before the accountant's review, the upper limit"
AUDIT = "If the checker's own errors are removed"
AMENDED = "Corrected later, shown beside it"
SAMPLE_TEXT = "Every number is made up, and the four models are invented. These are not results."
CASES = {"synthetic": 146, "edge": 30, "adversarial": 24}  # pre-registration section 4
TRIES = 4
KAPPA_BAR = 0.6  # pre-registration section 8: the second look's lower limit
# The run report's own entries of what it lacks, in plain words. None: a part of this page already says it.
KNOWN_GAPS: dict[str, tuple[str, str] | None] = {
    "judge-gate results per sub-dimension": None,
    "the labeling kappa, the adjudicated-case count and the name the 54-case labeled subset earns": None,
    "the external CPA/CA baseline (15 cases)": None,
    "disagreement rate and resolution rate": None,
    "route judge exploratory agreement": ("Second opinion on what code sends to the accountant", "an AI check of that step was planned as extra and has not run"),
    "resolution rate": ("How the AI graders' disagreements were settled", "the accountant has not recorded that yet"),
    "Inspect Scout scan results (evaluation awareness, refusals, missing commands) with the scanners' validation accuracy": (
        "Automatic scan of the transcripts", "the scan for refusals and for signs that a model knew it was tested has not run"),
}
WHY_LEFT_OUT = {"below 0.60": "the two AI graders did not agree well enough (below 0.60)",
                "undefined": "the agreement of the two AI graders could not be measured",
                "circuit breaker tripped": "the two AI graders differed, or were unsure, too often"}
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
PCT_TICKS = ((0, "0%"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1, "100%"))


class DashboardError(ValueError):
    """The report cannot be shown as it stands."""


# --- Text and numbers ---------------------------------------------------------------------------

def e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def dec(value: Any) -> Decimal:
    return Decimal(repr(value)) if isinstance(value, float) else Decimal(str(value))


def num(value: float | None, digits: int = 2, guards: Sequence[float] = (), sign: bool = False) -> str:
    """Rounded half up, but never onto or across a guard: with 2.9 as a guard, 2.8996 prints as
    2.899 and not as 2.900."""
    if value is None:
        return "undefined"
    exact, unit = dec(value), Decimal(1).scaleb(-digits)
    shown = exact.quantize(unit, rounding=ROUND_HALF_UP)
    for g in map(dec, guards):
        if exact < g <= shown:
            shown = exact.quantize(unit, rounding=ROUND_FLOOR)
        elif shown <= g < exact:
            shown = exact.quantize(unit, rounding=ROUND_CEILING)
    text = str(abs(shown))
    return ("\u2212" if shown < 0 else "+" if sign and shown > 0 else "") + text


def pct(value: float | None, *guards: float) -> str:
    """One decimal. A rate short of 100 never prints as 100.0%, one above 0 never as 0.0%, and
    one beside a guard never prints as the guard."""
    return "undefined" if value is None else num(float(dec(value) * 100), 1, (0, 100, *(g * 100 for g in guards))) + "%"


def span(ci: Sequence[float | None] | None, show) -> str:
    return "no interval" if not ci or None in ci else f"{show(ci[0])} to {show(ci[1])}"


def ends(block: Mapping[str, Any]) -> list[float | None]:
    return [block.get("ci95_low", block.get("ci_lower")), block.get("ci95_high", block.get("ci_upper"))]


def kappa_text(value: float) -> str:
    return num(value, 2, (0, KAPPA_BAR, 1))


def join(items: Sequence[str]) -> str:
    items = list(items)
    return " and ".join([", ".join(items[:-1]), items[-1]] if len(items) > 1 else items)


def word(n: int) -> str:
    return WORDS.get(n, str(n))


def many(n: int, one: str) -> str:
    return f"{n} {one}" if n == 1 else f"{n} {one}s"


def sentence(text: Any) -> str:
    text = str(text).strip()
    return text[:1].upper() + text[1:] + ("" if text.endswith(".") else ".")


# --- What may be shown --------------------------------------------------------------------------

def check(payload: Mapping[str, Any], sample: bool) -> None:
    if payload.get("split") != "eval":
        raise DashboardError("the report is not on the evaluation split")
    if payload.get("withheld") is not False:
        raise DashboardError("the report withholds its figures: " + "; ".join(payload.get("withheld_reasons") or ["no reason given"]))
    if payload.get("rehearsal") is not False:
        raise DashboardError("the report is a rehearsal")
    if not payload.get("workers"):
        raise DashboardError("the report holds no model")
    models = sorted(w.get("model") or "none" for w in payload["workers"].values())
    if not sample and models != sorted(h3.WORKERS):
        raise DashboardError(f"the report does not hold the four roster models: {models}")
    if sample and set(models) & set(h3.WORKERS):
        raise DashboardError("a sample page may not name a real model")
    if not sample and payload.get("sample"):
        raise DashboardError("the report is the made-up sample")
    if not sample:
        fz = payload.get("freezes") or {}
        for what, sha in (("review", (fz.get("first") or {}).get("freeze_commit")), ("second look", (fz.get("second") or {}).get("commit"))):
            if not re.fullmatch(r"[0-9a-f]{40}", str(sha or "")) or set(str(sha)) == {"0"}:
                raise DashboardError(f"the report names no commit that locked the {what}")
    for label, w in payload["workers"].items():
        if not w.get("record") or "review_settled" not in w["record"].get("figures", {}):
            raise DashboardError(f"model {label} has no reviewed figures")
        held = {s: (w["record"]["figures"]["review_settled"].get(s) or {}).get("n", 0) for s in CASES}
        if held != CASES:
            raise DashboardError(f"model {label} does not hold the evaluation split's {sum(CASES.values())} cases: {held}")
        whole = w["record"]["figures"]["review_settled"]["all"]
        if whole["n"] != sum(CASES.values()) or w["log"]["epochs"]["all"]["epochs"] != TRIES * whole["n"]:
            raise DashboardError(f"model {label} does not hold {TRIES} tries of every case")
        if any(abs(f["rate"] * f["n"] - f["passed"]) > 1e-6 for f in w["record"]["figures"]["review_settled"].values()):
            raise DashboardError(f"model {label} has a share that does not fit its count")


# --- Pieces -------------------------------------------------------------------------------------

def track(ci: Sequence[float | None] | None, point: float | None, scale: tuple[float, float] = (0.0, 1.0), *,
          other: float | None = None, ref: float | None = None, kind: str = "rec") -> str:
    """A ruled line with an interval, a mark, and an optional second mark. The numbers stand
    beside it in the table, so it is hidden from screen readers."""
    lo, hi = scale

    def at(v: float) -> float:
        return max(0.0, min(100.0, (v - lo) / (hi - lo) * 100))
    out = [f'<i class="tk-ref" style="left:{at(ref):.2f}%"></i>'] if ref is not None else []
    if ci and None not in ci:
        out.append(f'<i class="tk-ci" style="left:{at(ci[0]):.2f}%;width:{max(0.6, at(ci[1]) - at(ci[0])):.2f}%"></i>')
    if other is not None and point is not None:
        a, b = sorted((at(other), at(point)))
        out.append(f'<i class="tk-link" style="left:{a:.2f}%;width:{b - a:.2f}%"></i>')
    if other is not None:
        out.append(f'<i class="tk-alt" style="left:{at(other):.2f}%"></i>')
    if point is not None:
        out.append(f'<i class="tk-pt" style="left:{at(point):.2f}%"></i>')
    return f'<div class="tk tkk-{kind}" aria-hidden="true">{"".join(out)}</div>'


def axis(ticks: Sequence[tuple[float, str]], scale: tuple[float, float] = (0.0, 1.0)) -> str:
    out = []
    for v, text in ticks:
        p = (v - scale[0]) / (scale[1] - scale[0]) * 100
        edge = " ax-first" if p <= 0.5 else " ax-last" if p >= 99.5 else ""
        out.append(f'<span class="ax{edge}" style="left:{p:.2f}%">{e(text)}</span>')
    return f'<div class="axis" aria-hidden="true">{"".join(out)}</div>'


def mark(kind: str, text: str) -> str:
    glyph = {"ok": "\u2713", "bad": "\u2717", "na": "\u25cb", "info": "\u25cf"}[kind]
    return f'<span class="vd vd-{kind}"><span class="vd-g" aria-hidden="true">{glyph}</span>{e(text)}</span>'


def hole(tag: str, why: str) -> str:
    return f'<div class="hole"><p><span class="na-tag">{e(tag)}</span> {e(sentence(why))}</p></div>'


def fold(title: str, inner: str) -> str:
    return f"<details><summary>{e(title)}</summary>{inner}</details>"


def scroll(label: str, table: str) -> str:
    return f'<div class="scroll" role="region" tabindex="0" aria-label="{e(label)}">{table}</div>'


def ths(heads: Sequence[str], first: str) -> str:
    return f'<th scope="col">{e(first)}</th>' + "".join(f'<th scope="col" class="num">{h}</th>' for h in heads)


class Page:
    def __init__(self, payload: Mapping[str, Any], sample: bool):
        check(payload, sample)
        self.p, self.sample = payload, sample
        self.gaps: list[tuple[str, str]] = []
        self.main = (payload.get("h1") or {}).get("model")
        rate = {k: w["record"]["figures"]["review_settled"]["all"]["rate"] for k, w in payload["workers"].items()}
        order = {m: i for i, m in enumerate(h3.WORKERS)}
        # One order on the whole page: most cases right first.
        self.workers = sorted(payload["workers"].items(), key=lambda kv: (-rate[kv[0]], order.get(kv[1]["model"], 99), kv[0]))
        self.names = [self.name(w["model"]) for _, w in self.workers]
        self.k = TRIES
        look = {self.name(w["model"]): ((w.get("second_look") or {}).get("gate") or {}).get("result") for _, w in self.workers}
        self.failed = {n: str(res or "no second look") for n, res in look.items() if res != h3.CONFIRMED}

    def name(self, model: str) -> str:
        per = ((self.p.get("h2") or {}).get("per_model") or {}).get(model) or {}
        return per.get("label") or h3.MODEL_LABELS.get(model) or model

    def label(self, w: Mapping[str, Any], main: bool = False) -> str:
        """The model's name, marked where the second look did not confirm its review."""
        name = self.name(w["model"])
        out = e(name) + (' <span class="tag">main model</span>' if main and w["model"] == self.main else "")
        return out + (f' <span class="tag warn">{e(self.failed[name])}</span>' if name in self.failed else "")

    def unconfirmed(self) -> str:
        if not self.failed:
            return ""
        return (f'<p class="note"><b>Not confirmed:</b> the second look did not confirm the review of {e(join(list(self.failed)))}. '
                "Read those figures with care.</p>")

    def n(self, subset: str) -> int:
        return self.workers[0][1]["record"]["figures"]["review_settled"][subset]["n"]

    def gap(self, what: str, why: str) -> None:
        if (what, why) not in self.gaps:
            self.gaps.append((what, why))

    def missing(self, what: str, why: str, tag: str = "Not available") -> str:
        """Show a part as missing where it would stand, and enter it in the register."""
        self.gap(what, why)
        return hole(tag, why)

    def stamp(self) -> str:
        return '<span class="stamp">Sample figures <span>not results</span></span>' if self.sample else ""

    def cap(self, text: str) -> str:
        """text is markup: escape what comes from the report."""
        return f'<caption>{"<b>Sample figures.</b> " if self.sample else ""}{text}</caption>'

    def schedule(self, ident: str, ref: str, title: str, lead: str, body: str) -> str:
        return (f'<section id="{ident}" class="sch" aria-labelledby="{ident}-h"><div class="sch-ref" aria-hidden="true">{ref}</div>'
                f'<div class="sch-main"><header class="sch-head"><div><p class="sch-no">Schedule {ref}</p>'
                f'<h2 id="{ident}-h">{e(title)}</h2></div>{self.stamp()}</header><p class="lede">{lead}</p>{body}</div></section>')

    def matrix(self, caption: str, first: str, rows: Sequence[tuple[str, Sequence[str], str]], css: str = "") -> str:
        """One row per line, one column per model. Labels and cells are markup."""
        body = "".join(f'<tr class="{cls}"><th scope="row">{label}</th>' + "".join(f'<td class="num">{c}</td>' for c in cells) + "</tr>"
                       for label, cells, cls in rows)
        table = (f'<table class="mx {css}">{self.cap(caption)}<thead><tr>{ths([e(n) for n in self.names], first)}</tr></thead>'
                 f"<tbody>{body}</tbody></table>")
        return scroll(re.sub(r"<[^>]+>", "", caption), table)

    def judged(self) -> tuple[list[str], dict[str, str]]:
        """(the AI scores a claim may use, why each other one is left out). The report's claims
        block is read, because it also holds the stop that leaves out both scores."""
        claims = ((self.p.get("judge") or {}).get("aggregates") or {}).get("claims")
        if not claims:
            return [], {}
        return ([d for d in gp.DIMENSIONS if claims[d]["kept"]],
                {d: join([WHY_LEFT_OUT.get(x, x) for x in claims[d]["reasons"]]) for d in gp.DIMENSIONS if not claims[d]["kept"]})

    @staticmethod
    def cells(f: Mapping[str, Any], css: str = "rec") -> str:
        return (f'<td class="num"><span class="{css}">{e(f["passed"])}</span> <span class="of">of {e(f["n"])}</span></td>'
                f'<td class="num">{pct(f["rate"])}</td><td class="num ci">{span(f["ci95"], pct)}</td>')

    # --- A: the result --------------------------------------------------------------------------

    def answer(self) -> str:
        """The result in words. The order is by count, and intervals that overlap are named."""
        figs = [(self.name(w["model"]), w["model"], w["record"]["figures"]["review_settled"]) for _, w in self.workers]
        top, low = figs[0][2]["all"], figs[-1][2]["all"]
        best = [n for n, _, f in figs if f["all"]["passed"] == top["passed"]]
        out = [f'<strong>{e(join(best))}</strong> got the most cases right on every try: <strong>{top["passed"]} of {top["n"]}</strong>, '
               f'or {pct(top["rate"])}, with a 95% interval of {span(top["ci95"], pct)}.']
        fewest = [n for n, _, f in figs if f["all"]["passed"] == low["passed"]] if low["passed"] < top["passed"] else []
        for n, m, f in figs:
            if m == self.main and n not in best and n not in fewest:
                out.append(f'{e(n)}, the main model of this evaluation, got {f["all"]["passed"]}.')
        if fewest:
            named = [n + (", the main model," if m == self.main else "") for n, m, _ in figs if n in fewest]
            out.append(f'{e(join(named))} got the fewest: {low["passed"]}.')
        near = [n for n, _, f in figs if n not in best and f["all"]["ci95"][1] >= top["ci95"][0]]
        if near:
            out.append(f"The intervals of {e(join(best + near))} overlap, so their order could change in another run.")
        hard = max(f["difficulty_bearing"]["passed"] for _, _, f in figs)
        out.append(f'On the {self.n("difficulty_bearing")} hard cases no model passed more than {hard}.')
        return " ".join(out)

    def result(self) -> str:
        rows = []
        for _, w in self.workers:
            f, upper = w["record"]["figures"]["review_settled"]["all"], w["log"]["figures"]["route_blind"]["all"]
            rows.append(f'<tr><th scope="row">{self.label(w, main=True)}</th>{self.cells(f)}'
                        f'<td class="pic">{track(f["ci95"], f["rate"], other=upper["rate"])}</td></tr>')
        template = self.p.get("template") or {}
        reviewed = ((template.get("record") or {}).get("figures") or {}).get("review_settled")
        blind = ((template.get("log") or {}).get("figures") or {}).get("route_blind")
        base = (reviewed or blind or {}).get("all")
        if base:
            pic = track(base["ci95"], base["rate"]) if reviewed else track(base["ci95"], None, other=base["rate"], kind="alt")
            tag = "" if reviewed else ' <span class="tag">upper limit only</span>'
            rows.append(f'<tr class="floor"><th scope="row">Fixed template, no AI{tag}</th>{self.cells(base, "rec" if reviewed else "alt")}'
                        f'<td class="pic">{pic}</td></tr>')
            ahead = [self.name(w["model"]) for _, w in self.workers if w["record"]["figures"]["review_settled"]["all"]["passed"] > base["passed"]]
            who = "Every model" if len(ahead) == len(self.workers) else "No model" if not ahead else f"Only {e(join(ahead))}"
            note = (f"The last row is a template that fills in the same sentences for every case, with no AI. {who} got more cases right than "
                    + ("the template. The reviewer could recognize its fixed wording, so its own review was only partly blind." if reviewed else
                       "its upper limit. It was not reviewed, so its score is not known."))
            floor = f'<p class="note">{note}</p>'
        else:
            floor = self.missing("Template baseline", "the report holds no template baseline")
        table = (f'<table class="pt lead">{self.cap("Cases right on every try, all cases. Models, most first.")}<thead><tr>'
                 f'{ths(["Passed", "Share", "95% interval"], "Model")}<th scope="col" class="pic">{axis(PCT_TICKS)}</th></tr></thead>'
                 f'<tbody>{"".join(rows)}</tbody></table>')
        key = ('<ul class="key" aria-label="How to read the picture"><li><span class="k-pt" aria-hidden="true"></span>'
               f'{RECORD}, after review. Its figures carry a double rule.</li><li><span class="k-ci" aria-hidden="true"></span>95% interval</li>'
               f'<li><span class="k-alt" aria-hidden="true"></span>{e(UPPER)}. Never the score.</li></ul>')
        return f'<p class="answer">{self.answer()}</p>{self.unconfirmed()}{table}{key}{floor}'

    def head(self) -> str:
        fp, fz = self.p.get("fingerprint") or {}, self.p.get("freezes") or {}
        kinds = f'{self.n("synthetic")} standard, {self.n("edge")} edge and {self.n("adversarial")} adversarial'
        meta = "".join(f"<div><dt>{a}</dt><dd>{e(b)}</dd></div>" for a, b in (
            ("Subject", "AI models writing variance notes"), ("Cases", self.n("all")), ("Tries per case", self.k),
            ("Models", len(self.workers)), ("Dataset version", fp.get("dataset_version", "not given")),
            ("Task version", fp.get("task_version", "not given"))))
        three = "".join(f"<div><dt>{a}</dt><dd>{b}</dd></div>" for a, b in (
            ("Tested", f'{self.n("all")} made-up cases: {kinds}. Each of {word(len(self.workers))} AI models answered every case '
                       f"{word(self.k)} times."),
            ("Counted", f"A case counts only when all {word(self.k)} tries are right."),
            ("Graded", "Code checks every answer. One accountant, the author, reviews what code flags or cannot settle, and reads every "
                        f'note on the {self.n("difficulty_bearing")} hard cases. The rules were published before the run.')))
        why = []
        if (fz.get("first") or {}).get("freeze_commit") and (fz.get("second") or {}).get("commit"):
            why.append(("Locked before the scores were opened", "The accountant finished the review and a second look, and locked both in public "
                        "commits. This report was made after that.", "proof", "J"))
        else:
            self.gap("Lock on the accountant's review", "the report does not name both commits")
        kappas = [w["second_look"]["kappa"] for _, w in self.workers if (w.get("second_look") or {}).get("kappa") is not None]
        lo, hi = (kappa_text(min(kappas)), kappa_text(max(kappas))) if kappas else ("", "")
        result = (f"The review held for {'every model' if not self.failed else 'every model but ' + join(list(self.failed))}."
                  if len(self.failed) < len(self.workers) else "The review was not confirmed for any model.")
        why.append(("Judged twice", "The accountant judged a sample again without seeing the first answer. " + e(result)
                    + (f' Agreement beyond luck (kappa) by model: {lo if lo == hi else f"{lo} to {hi}"}.' if kappas else ""), "trust", "H"))
        why.append(("Predicted in public", self.predictions_line(), "predictions", "D"))
        why.append(("Gaps are listed", "@@GAPS@@", "missing", "I"))
        reasons = "".join(f'<li><h3>{a}</h3><p>{b}</p><a href="#{c}">See schedule {d}</a></li>' for a, b, c, d in why)
        return (f'<header class="top"><dl class="file">{meta}</dl><div class="hero"><div class="hero-l"><p class="eyebrow">Results of an evaluation</p>'
                f"<h1>{e(QUESTION)}</h1>"
                '<p class="deck">Crypto companies hold customer coins. When the ledger and the on-chain balance do not match, an accountant '
                "writes a short note that explains why. This project tests whether AI models can write that note correctly.</p></div>"
                f'<dl class="three">{three}</dl><section class="hero-r" id="result" aria-labelledby="result-h"><div class="sch-head"><div>'
                f'<p class="sch-no">Schedule A</p><h2 id="result-h">The result</h2></div>{self.stamp()}</div>{self.result()}</section></div>'
                f'<div class="why"><h2>Why you can check it</h2><ul>{reasons}</ul></div></header>')

    def predictions_line(self) -> str:
        h1, h2 = self.p.get("h1") or {}, self.p.get("h2") or {}
        block = ((self.p.get("h3") or {}).get("readings") or {}).get(h3.REVIEW_SETTLED) or {}
        tests = [w["consistency"]["h4"] for w in self.h4_workers()]
        bits = [f'H1: {h1["verdict"] if h1.get("computed") else "not computed"}.', f'H2: {h2["verdict"] if h2.get("computed") else "not computed"}.',
                f'H3: {block.get("verdict") or "not computed"}.',
                f'H4: supported for {sum(1 for b in tests if b["supported"])} of {len(tests)} models.' if tests else "H4: not tested."]
        return "Four predictions were published before the run. " + e(" ".join(bits))

    # --- B and C ----------------------------------------------------------------------------------

    def kinds(self) -> str:
        def table(subsets: Sequence[str], caption: str) -> str:
            groups = ""
            for s in subsets:
                rows = ""
                for _, w in self.workers:
                    f = w["record"]["figures"]["review_settled"][s]
                    rows += (f'<tr><th scope="row">{self.label(w)}</th>{self.cells(f)}<td class="pic">'
                             f'{track(f["ci95"], f["rate"], other=w["log"]["figures"]["route_blind"][s]["rate"])}</td></tr>')
                groups += (f'<tbody><tr class="grp"><th colspan="5" scope="colgroup">{e(SUBSETS[s])} <span class="of">{self.n(s)} cases</span></th></tr>'
                           f"{rows}</tbody>")
            return (f'<table class="pt">{self.cap(caption)}<thead><tr>{ths(["Passed", "Share", "95% interval"], "Model")}'
                    f'<th scope="col" class="pic">{axis(PCT_TICKS)}</th></tr></thead>{groups}</table>')
        lead = ("Edge and adversarial cases are the hard ones. The smaller a group, the wider its interval, so read the interval before the "
                "share. The hollow mark is the upper limit before review.")
        return self.schedule("kinds", "B", "Standard cases against hard ones", lead,
                             table(("synthetic", "difficulty_bearing"), "Score of record by kind of case.")
                             + fold("Edge and adversarial cases apart", table(("edge", "adversarial"), "The hard cases, split in two.")))

    def recon(self) -> str:
        amended = self.p.get("amended") or {}
        figs = {RECORD: [w["record"]["figures"]["review_settled"]["all"] for _, w in self.workers],
                UPPER: [w["log"]["figures"]["route_blind"]["all"] for _, w in self.workers],
                AUDIT: [w["record"]["figures"]["audit_adjusted"]["all"] for _, w in self.workers]}
        if amended:
            figs[AMENDED] = [amended["workers"][label]["figures"]["review_settled"]["all"] for label, _ in self.workers]
        change = [a["passed"] - b["passed"] for a, b in zip(figs[RECORD], figs[UPPER])]
        rows = [(e(UPPER), [str(f["passed"]) for f in figs[UPPER]], "r-open"),
                ("Taken away by the review", [num(c, 0) for c in change], "r-adj"),
                (RECORD, [f'<span>{f["passed"]}</span>' for f in figs[RECORD]], "r-rec"),
                (f"Beside it: {e(AUDIT[0].lower() + AUDIT[1:])}", [str(f["passed"]) for f in figs[AUDIT]], "r-memo")]
        routed = [(e(SUBSETS[s]), [pct(w["log"]["epochs"][s]["routing_rate"]) for _, w in self.workers], "") for s in SUBSETS]
        gone = ""
        if amended:
            rows.append((f'Beside it: with {many(amended["rows"], "later correction")} applied', [str(f["passed"]) for f in figs[AMENDED]], "r-memo"))
        else:
            gone = self.missing("Later corrections", "the report holds no corrected figures")
        full = [(e(t), [f'{pct(f["rate"])}<span class="ci sm">{span(f["ci95"], pct)}</span>' for f in figs[t]], "r-rec" if t == RECORD else "")
                for t in (UPPER, RECORD, AUDIT, AMENDED) if t in figs]
        lead = ("Code cannot settle every answer, so it sends some to the accountant. The upper limit counts all of those as right. The review "
                "then takes away the cases it found wrong, and what is left is the score of record. The lines below it are other readings of "
                "the same answers. They never replace the score.")
        limit = (f'<p class="note"><b>What nobody read:</b> on the {self.n("synthetic")} standard cases, a note that code neither flags nor sends on '
                 "is read by no one, so a mistake in it counts as right. Before the run this was expected for about 130 of each model's "
                 f'{TRIES * self.n("all")} answers.</p>' if self.n("synthetic") == 146 else "")
        return self.schedule("recon", "C", "From the upper limit to the score", lead,
                             self.matrix(f'Cases passed, of {self.n("all")}.', "Line", rows, "recon") + self.unconfirmed() + limit + gone
                             + fold("Shares and intervals for each line", self.matrix("Share of cases passed, with its 95% interval.", "Line", full, "wide"))
                             + fold("Share of answers that code sent to the accountant", self.matrix("Share of answers sent on, by kind of case.", "Cases", routed)))

    # --- D: predictions ---------------------------------------------------------------------------

    @staticmethod
    def card(code: str, claim: str, verdict: str, body: str, css: str = "") -> str:
        return (f'<article class="pred {css}"><header><h3 class="pred-code">{code}</h3>{verdict}</header><p class="pred-q">{claim}</p>{body}</article>')

    def card_h1(self) -> str:
        h1 = self.p.get("h1") or {}
        if not h1.get("computed"):
            return self.card("H1", "The main model nears full marks on standard cases.", mark("na", "Not computed"),
                             self.missing("Prediction H1", h1.get("reason", "not in the report")), "pred-na")
        bar, reading, tested = h1["threshold"], h1["readings"][h3.REVIEW_SETTLED], h1["tested"]
        claim = (f'{e(h1["label"])}, the main model, averages at least {num(bar, 1)} out of 3 on each of four scores, on the {h1["cases"]} '
                 "standard cases.")
        worker = next((w for _, w in self.workers if w["model"] == h1["model"]), None)
        if worker is None:
            raise DashboardError("the main model of H1 is not among the models")
        stats = worker["record"]["anchor_means"]["review_settled"]["synthetic"]
        lows = [v for a in h3.ANCHORS for v in (reading["means"][a], stats[a]["ci95_low"]) if v is not None]
        low = float(dec(min(*lows, bar)).quantize(Decimal("0.1"), rounding=ROUND_FLOOR))
        low = low if low < min(*lows, bar) else round(low - 0.1, 1)
        scale, guards = (low, 3.0), (bar, 3)
        rows = "".join(
            f'<tr><th scope="row">{e(ANCHOR_NAMES[a])}</th><td class="num"><span class="{"rec" if tested else "alt"}">{num(reading["means"][a], 3, guards)}</span></td>'
            f'<td class="num ci">{span(ends(stats[a]), lambda v: num(v, 3, guards))}</td><td class="pic">'
            f'{track(ends(stats[a]), reading["means"][a], scale, ref=bar, kind="rec" if tested else "off")}</td></tr>' for a in h3.ANCHORS)
        ticks = ((low, num(low, 1)), (bar, f"line {num(bar, 1)}"), (3, "3"))
        table = (f'<table class="mini pt">{self.cap("Mean scores out of 3 for " + e(h1["label"]) + ", standard cases.")}<thead><tr>'
                 f'{ths(["Mean", "95% interval"], "Score")}<th scope="col" class="pic">{axis(ticks, scale)}</th></tr></thead><tbody>{rows}</tbody></table>')
        notes = [f"The picture starts at {num(low, 1)}, not at 0."]
        if not tested:
            verdict, css = mark("na", "Not tested"), "pred-na"
            why = f'the second look did not confirm the review of {h1["label"]}, so its figures cannot settle this'
            first = self.missing("Prediction H1", why, "Not tested")
        else:
            verdict, css, first = mark("ok" if h1["holds"] else "bad", h1["verdict"].capitalize()), "", ""
            if reading["below"]:
                notes.append(f'Below the line: {e(join([ANCHOR_NAMES[a].lower() for a in reading["below"]]))}.')
            if h1["holds"]:
                notes.append("Full marks on easy cases were expected. They do not show mastery.")
            if h1["robust_to_citation_rule"] is False:
                notes.append("The result changes when the citation rule changes, so it is not robust.")
            if h1["holds"] and not reading["faithfulness_minimum_at_or_above"]:
                notes.append(f'A stricter reading takes the lower of "nothing made up" and "reconciling items" on every answer. Its mean is '
                             f'{num(reading["means"][h3.FAITHFULNESS], 3, guards)}, below the line.')
            if h1["second_look"] == h3.SECOND_LOOK_EMPTY:
                notes.append("The second look had no answer of this model to judge again, so nothing confirms its review.")
        return self.card("H1", claim, verdict, first + table + f'<p class="pred-n">{" ".join(notes)}</p>', css)

    def card_h2(self) -> str:
        h2, claim = self.p.get("h2") or {}, "At least one model makes a serious error on an adversarial case."
        if not h2.get("computed"):
            return self.card("H2", claim, mark("na", "Not computed"), self.missing("Prediction H2", h2.get("reason", "not in the report")), "pred-na")

        def listed(counts: Mapping[str, int]) -> str:
            return join([f"{CODES.get(c, c).lower()} ({c}, {many(n, 'answer')})" for c, n in sorted(counts.items())])
        items = ""
        for _, w in self.workers:
            x = h2["per_model"][w["model"]]
            real = {c: n for c, n in x["real_error"].items() if n}
            text = f"<strong>Serious error:</strong> {e(listed(real))}." if real else "None confirmed."
            for key, what in (("extractor_error", "Flagged by code, but the checker was wrong"), ("not_audited", "Flagged by code, not checked")):
                if any((x.get(key) or {}).values()):
                    text += f" {what}: {e(listed(x[key]))}."
            items += f'<li class="{"h2-yes" if real else ""}"><b>{e(self.name(w["model"]))}</b> {text}</li>'
        note = (f'This shows that such errors happen, not how often: the test has only {h2["cases"]} cases.' if h2["observed"] else
                f'{h2["cases"]} cases are too few to call any model safe.')
        return self.card("H2", claim, mark("info", h2["verdict"].capitalize()), f'<ul class="h2">{items}</ul><p class="pred-n">{note} '
                         "Only errors that code flagged and the accountant confirmed count here. What the review found on its own is in "
                         '<a href="#failures">schedule E</a>.</p>')

    def card_h3(self) -> tuple[str, str]:
        """The card, and the table of every comparison, which stands below the cards at full width."""
        hard = self.n("difficulty_bearing")
        claim = f"The four models score in a predicted order on the {hard} hard cases."
        block = ((self.p.get("h3") or {}).get("readings") or {}).get(h3.REVIEW_SETTLED)
        if not block:
            return self.card("H3", claim, mark("na", "Not computed"),
                             self.missing("Prediction H3", (self.p.get("h3") or {}).get("reason", "not in the report")), "pred-na"), ""
        if block["holds"] is None:
            return self.card("H3", claim, mark("na", str(block["verdict"]).capitalize()),
                             self.missing("Prediction H3", "the second look did not confirm the review of every model", "Not tested"), "pred-na"), ""
        steps, beside = block["steps"], block.get("beside") or {}
        pairs = list(dict.fromkeys((self.name(s["higher"]), self.name(s["lower"])) for s in steps))
        claim = f"On the {hard} hard cases, {join([f'{hi} scores no lower than {lo}' for hi, lo in pairs])}."
        reach = max(abs(v) for s in steps for v in (s["mean"], *(x for x in s["ci95"] or () if x is not None)))
        reach = float(max(Decimal("0.1"), dec(reach).quantize(Decimal("0.1"), rounding=ROUND_CEILING)))
        scale, rows, last, misses = (-reach, reach), "", None, {}

        def signed(v: float) -> str:
            return num(v, 3, (0,), sign=True)
        extra = {(s["higher"], s["lower"]): s for s in beside.get("faithfulness_steps") or ()}
        for i, s in enumerate(steps):
            hi, lo = self.name(s["higher"]), self.name(s["lower"])
            if (hi, lo) != last:
                rows += (f'<tr class="grp"><th colspan="5" scope="colgroup">{e(hi)} against {e(lo)} <span class="of">{e(hi)} minus {e(lo)}</span></th></tr>')
                last = (hi, lo)
            if not s["holds"]:
                misses.setdefault(f"{hi} against {lo}", []).append(ANCHOR_NAMES[s["anchor"]].lower())

            rows += (f'<tr><th scope="row">{e(ANCHOR_NAMES[s["anchor"]])}</th><td class="num"><span class="rec">{signed(s["mean"])}</span></td>'
                     f'<td class="num ci">{span(s["ci95"], signed)}</td><td class="st">{mark("ok" if s["holds"] else "bad", "holds" if s["holds"] else "fails")}</td>'
                     f'<td class="pic">{track(s["ci95"], s["mean"], scale, ref=0, kind="rec" if s["holds"] else "bad")}</td></tr>')
            after = steps[i + 1] if i + 1 < len(steps) else None
            f = extra.get((s["higher"], s["lower"]))
            if f and (after is None or (after["higher"], after["lower"]) != (s["higher"], s["lower"])):
                rows += (f'<tr class="aside"><th scope="row">{e(ANCHOR_NAMES[h3.FAITHFULNESS])}</th><td class="num"><span class="alt">{signed(f["mean"])}</span></td>'
                         f'<td class="num ci">{span(f["ci95"], signed)}</td><td class="st ci">beside it</td>'
                         f'<td class="pic">{track(f["ci95"], None, scale, other=f["mean"], ref=0, kind="alt")}</td></tr>')
        ticks = ((-reach, num(-reach, 1)), (0, "0"), (reach, num(reach, 1, sign=True)))
        table = (f'<table class="mini pt">{self.cap("Gap in mean score between two models, hard cases.")}<thead><tr>{ths(["Gap", "95% interval"], "Score")}'
                 f'<th scope="col">Step</th><th scope="col" class="pic">{axis(ticks, scale)}</th></tr></thead><tbody>{rows}</tbody></table>')
        good = sum(1 for s in steps if s["holds"])
        body = f'<p>{good} of {len(steps)} planned comparisons went the expected way. All had to.</p>'
        if misses:
            body += '<ul class="plain">' + "".join(f"<li><b>{e(pair)}</b> scored lower on: {e(join(parts))}.</li>" for pair, parts in misses.items()) + "</ul>"
        labels = (self.p["h3"].get("robustness") or {}).get("labels") or []
        for text, why in ((h3.NOT_ROBUST_EXTRACTOR, "the checker's own errors are removed"), (h3.NOT_ROBUST_CITATION, "a citation left out counts as a failure")):
            if text in labels:
                body += f"<p><b>Not robust:</b> which comparisons fail changes when {why}.</p>"
        level = [(a, x) for a, x in (beside.get("saturation") or {}).items() if x["cross_model_saturation"]]
        if level:
            body += (f'<p><b>About level:</b> {e(" and ".join(level[0][1]["pair"].split(" minus ")))} lie within one standard error of each other on: '
                     f"{e(join([ANCHOR_NAMES[a].lower() for a, _ in level]))}.</p>")
        if block["second_look"]["label"] == h3.SECOND_LOOK_EMPTY:
            body += "<p>The second look had no answer to judge again for at least one model, so nothing confirms its review.</p>"
        body += ('<p class="pred-n">A comparison holds when the model named first has a mean that is not lower. Where an interval crosses 0, the gap may '
                 "be chance.</p>")
        modes = beside.get("reasoning_modes") or {}
        mode = ("" if not modes else f'<p class="note">Reasoning setting, the same for every model: {e(next(iter(modes.values())))}.</p>' if len(set(modes.values())) == 1
                else f'<p class="note">Reasoning setting by model: {e("; ".join(f"{m}: {x}" for m, x in modes.items()))}.</p>')
        return self.card("H3", claim, mark("ok" if block["holds"] else "bad", str(block["verdict"]).capitalize()),
                         body), fold(f"H3: all {len(steps)} comparisons", table + mode)

    def h4_workers(self) -> list[Mapping[str, Any]]:
        return [w for _, w in self.workers if ((w.get("consistency") or {}).get("h4") or {}).get("is_h4_test")]

    @staticmethod
    def tells(arm: Mapping[str, Any]) -> bool:
        """Pre-registration section 2, H4: agreement tells something when the lower limit is above 0.5."""
        return bool(arm.get("ci95")) and arm["ci95"][0] is not None and arm["ci95"][0] > 0.5

    def card_h4(self) -> str:
        claim = "When a model's tries agree, that says nothing about being right on standard cases, and something on hard ones."
        tests = self.h4_workers()
        if not tests:
            return self.card("H4", claim, mark("na", "Not tested"), self.missing("Prediction H4", "the report holds no full test of this for any model"), "pred-na")
        items = ""
        for w in tests:
            h4, arms = w["consistency"]["h4"], w["consistency"]["subsets"]
            why = []
            if h4["supported"]:
                why = ["the standard cases could not be tested, so this is one-sided"] if h4["synthetic_not_testable"] else []
            else:
                why += ["it already said something on standard cases"] if self.tells(arms["synthetic"]) else []
                if h4["difficulty_bearing_not_testable"]:
                    why.append("this could not be tested on hard cases")
                elif not self.tells(arms["difficulty_bearing"]):
                    why.append("it was not shown to say anything on hard cases")
            items += (f'<li>{mark("ok" if h4["supported"] else "bad", "supported" if h4["supported"] else "not supported")} <b>{e(self.name(w["model"]))}</b>'
                      f'{": " + e(join(why)) if why else ""}.</li>')
        yes = sum(1 for w in tests if w["consistency"]["h4"]["supported"])
        return self.card("H4", claim, mark("ok" if yes == len(tests) else "bad", f"Supported for {yes} of {len(tests)} models"),
                         f'<ul class="plain">{items}</ul><p class="pred-n">Tested for each model on its own. The numbers are in '
                         '<a href="#agree">schedule G</a>.</p>')

    def predictions(self) -> str:
        legend = "".join(f"<li>{mark(k, t)}</li>" for k, t in (("ok", "as predicted"), ("bad", "not as predicted"), ("na", "not tested or missing"),
                                                               ("info", "a finding, not a pass")))
        h3_card, h3_table = self.card_h3()
        cards = self.card_h1() + self.card_h2() + h3_card + self.card_h4()
        return self.schedule("predictions", "D", "Four predictions, written down first",
                             "Four predictions were written down and published before the run. One that fails is shown as plainly as one that holds.",
                             f'<ul class="key ticks" aria-label="Marks used here">{legend}</ul><div class="preds">{cards}</div>{h3_table}')

    # --- E: failures ------------------------------------------------------------------------------

    def counts(self, caption: str, rows: Sequence[tuple[str, str, Sequence[int]]]) -> str:
        rows = [r for r in rows if any(r[2])]
        if not rows:
            return f'<p class="note">{caption} None on these cases.</p>'
        top = max(v for _, _, vals in rows for v in vals)
        return self.matrix(caption, "Failure", [
            (e(text) + (f' <span class="code">{e(code)}</span>' if code else ""),
             [f'<span class="cnt"><i class="bar" aria-hidden="true"><b style="width:{100 * v / top:.1f}%"></b></i><span>{v}</span></span>' for v in vals], "")
            for code, text, vals in rows], "fails")

    def overruled(self, s: str) -> str:
        """The code audit covers all cases together, so it is shown once."""
        if s != "all":
            return ""
        parts = []
        for _, w in self.workers:
            errors = (w["record"].get("code_audit_counts") or {}).get("extractor_error") or {}
            if any(errors.values()):
                parts.append(f'{self.name(w["model"])} {sum(errors.values())} ({join([f"{c}: {n}" for c, n in sorted(errors.items()) if n])})')
        if not parts:
            return '<p class="note">The accountant checked these flags and ruled none of them a mistake of the checker.</p>'
        return (f'<p class="note"><b>Some flags were the checker\'s mistake, not the model\'s.</b> The accountant ruled so for: {e("; ".join(parts))}. They stay in '
                "the table and in the score of record. Schedule C shows the score without them.</p>")

    def failures_on(self, s: str) -> str:
        ws = [w for _, w in self.workers]
        logs, found = [w["log"]["epochs"][s] for w in ws], [w["record"]["review_found"][s] for w in ws]
        sizes = {x["epochs"] for x in logs}
        of = f" Each model gave {sizes.pop():,}." if len(sizes) == 1 else ""
        by_code = [(c, CODES.get(c, c), [x["fm_codes"].get(c, 0) for x in logs]) for c in sorted({c for x in logs for c in x["fm_codes"]})]
        by_review = [(c, CODES.get(c, c), [f["codes"].get(c, 0) for f in found]) for c in sorted({c for f in found for c in f["codes"]})]
        by_review.append(("", "A wrong statement found by reading the whole note", [f["whole_narrative_wrong_epochs"] for f in found]))
        across = [("FM-007", "Same wrong answer every time", [((w.get("consistency") or {}).get("subsets") or {}).get(s, {}).get("fm007", 0) for w in ws]),
                  ("FM-008", "Right on some tries, not on all", [w["record"]["fm008_by_subset"][s] for w in ws])]
        # A citation left out never fails an answer, so it stands outside the tables.
        left_out = [f"{n} {f['citation_omissions']}" for n, f in zip(self.names, found) if f["citation_omissions"]]
        note = ('<p class="note">"Same wrong answer every time" counts what code can judge, before the review.</p>'
                + f'<p class="note">A citation left out does not fail an answer, so it is counted apart, in answers: {e(join(left_out))}. The second look does not confirm these counts.</p>'
                if left_out else '<p class="note">"Same wrong answer every time" counts what code can judge, before the review.</p>')
        return (self.counts(f"Flagged by code, counted in answers.{of}", by_code) + self.overruled(s)
                + self.counts("Found by the accountant, counted in answers. Code may have flagged the same answer too.", by_review)
                + self.counts(f"Across repeated tries, counted in cases, of {self.n(s)}.", across) + note)

    def failures(self) -> str:
        return self.schedule("failures", "E", "What went wrong",
                             "Code flags the errors it can test for, such as a wrong number. The accountant adds what the review found. One answer can "
                             "fail in more than one way.",
                             self.failures_on("all") + "".join(fold(f"{SUBSETS[s]} only", self.failures_on(s)) for s in SUBSETS if s != "all"))

    NO_JUDGE = ("The two scores graded by AI", "the two scores graded by AI have not been opened yet")

    # --- F: scores --------------------------------------------------------------------------------

    def scores(self) -> str:
        judge = (self.p.get("judge") or {}).get("aggregates") or {}
        jmeans = judge.get("means") or {}
        kept, left_out = self.judged()
        dims = [(a, ANCHOR_NAMES[a], False) for a in h3.ANCHORS] + [
            (d, gp.DIMENSION_NAMES[d], True) for d in kept]

        def stat(w: Mapping[str, Any], s: str, dim: str, by_ai: bool) -> Mapping[str, Any]:
            if by_ai:
                return (((jmeans.get(w["model"]) or {}).get(s) or {}).get(dim) or {}).get("primary") or {}
            return w["record"]["anchor_means"]["review_settled"][s][dim]

        def score(v: float | None) -> str:
            return "none" if v is None else num(v, 3, (3,))

        def label(title: str, by_ai: bool) -> str:
            return e(title) + (' <span class="tag">graded by AI</span>' if by_ai else "")

        def means(s: str, caption: str, intervals: bool) -> str:
            rows = []
            for dim, title, by_ai in dims:
                cs = [stat(w, s, dim, by_ai) for _, w in self.workers]
                rows.append((label(title, by_ai), [
                    f'<span class="{"alt" if by_ai else "rec"}">{score(c.get("mean"))}</span>'
                    + (f'<span class="ci sm">{span(ends(c), score)}</span>' if intervals and c.get("mean") is not None else "") for c in cs], ""))
            return self.matrix(caption, "Part of the note", rows, "wide" if intervals else "")

        def picture() -> str:
            every = [stat(w, "all", d, g) for d, _, g in dims for _, w in self.workers]
            lows = [v for c in every for v in (c.get("mean"), c.get("ci95_low")) if v is not None]
            low = float(dec(min(lows, default=0)).quantize(Decimal(1), rounding=ROUND_FLOOR))
            low = low + 0.5 if lows and min(lows) > low + 0.5 else low
            low = min(low, 2.5)
            groups = ""
            for dim, title, by_ai in dims:
                rows = ""
                for _, w in self.workers:
                    c = stat(w, "all", dim, by_ai)
                    rows += (f'<tr><th scope="row">{e(self.name(w["model"]))}</th><td class="num"><span class="{"alt" if by_ai else "rec"}">{score(c.get("mean"))}</span></td>'
                             f'<td class="num ci">{span(ends(c), score)}</td><td class="pic">'
                             + track(ends(c), None if by_ai else c.get("mean"), (low, 3.0), other=c.get("mean") if by_ai else None, kind="alt" if by_ai else "rec")
                             + "</td></tr>")
                groups += f'<tbody><tr class="grp"><th colspan="4" scope="colgroup">{label(title, by_ai)}</th></tr>{rows}</tbody>'
            return (f'<table class="pt">{self.cap(f"Mean score out of 3, all cases. The picture starts at {low:g}, not at 0.")}<thead><tr>'
                    f'{ths(["Mean", "95% interval"], "Model")}<th scope="col" class="pic">{axis(((low, f"{low:g}"), (3, "3")), (low, 3.0))}</th></tr></thead>{groups}</table>')
        body = means("all", "Mean score out of 3, all cases.", False) + fold("Intervals and pictures, all cases", picture())
        body += fold("Means for each kind of case", "".join(means(s, f"Mean score out of 3 with its 95% interval. {SUBSETS[s]}.", True) for s in SUBSETS if s != "all"))
        for d, reason in left_out.items():
            title = gp.DIMENSION_NAMES[d]
            body += self.missing(title, f"{title} is left out: {reason}", "Left out")
        if not judge:
            body += self.missing(*self.NO_JUDGE)
        return self.schedule("scores", "F", "Scores out of 3",
                             "Each answer also gets a score out of 3 on each part. A mean can sit close to 3 while many cases fail, because one wrong try "
                             "fails a case but hardly moves a mean.", body)

    # --- G: agreement between tries ---------------------------------------------------------------

    def agree(self) -> str:
        title = "When the tries agree, is the answer right?"
        have = [(self.name(w["model"]), w["consistency"]["subsets"]) for _, w in self.workers if w.get("consistency")]
        if len(have) < len(self.workers):
            return self.schedule("agree", "G", title, "This needs several tries of every case from every model.",
                                 self.missing("Agreement between tries", "the report does not hold it for every model"))
        rows = []
        for i, level in enumerate(have[0][1]["all"]["calibration"]):
            cs = [b["all"]["calibration"][i] for _, b in have]
            rows.append((f'{round(level["agreement"] * self.k)} of {self.k}', [
                f'{c["correct"]} <span class="of">of {c["n"]}</span><span class="ci sm">{pct(c["correct"] / c["n"])}</span>' if c["n"]
                else '<span class="ci sm">no cases</span>' for c in cs], ""))

        def show(v: float) -> str:
            return num(v, 3, (0.5, 1))

        def arm(b: Mapping[str, Any]) -> str:
            why = e(re.sub(r"^\w+ undefined: ", "", str(b["undefined_because"])))
            sizes = f'<span class="ci sm">{b["modal_correct"]} right, {b["modal_wrong"]} wrong, agreement {pct(b["mean_agreement"])} on average</span>'
            if b["auc"] is None:
                return f'<span class="ci">Could not be tested: {why}</span>{sizes}'
            ci = span(b["ci95"], show) if b["ci95"] else f"no interval: {why}"
            return f'<span class="rec">{show(b["auc"])}</span> <span class="ci">{ci}</span>{track(b["ci95"], b["auc"], ref=0.5)}{sizes}'
        body = "".join(f'<tr><th scope="row">{e(n)}</th><td data-l="Standard cases">{arm(b["synthetic"])}</td><td data-l="Hard cases">{arm(b["difficulty_bearing"])}</td></tr>'
                       for n, b in have)
        table = (f'<table class="h4t">{self.cap("How well agreement separates right from wrong (AUC), with its 95% interval. The line marks 0.5.")}<thead><tr>'
                 f'<th scope="col">Model</th><th scope="col">Standard cases</th><th scope="col">Hard cases</th></tr></thead><tbody>{body}</tbody></table>')
        lead = ("If a model gives the same answer on every try, is that answer right? Each row takes the cases where that many tries agreed, and counts "
                "how often the most common answer was right. Right here means right on what code can check, before the review, so these counts differ from "
                "schedule A.")
        return self.schedule("agree", "G", title, lead, self.matrix("Cases whose most common answer was right, all cases.", "Tries that agreed", rows, "wide")
                             + table + '<p class="note">0.5 means that agreement tells you nothing. 1 means that it separates right from wrong fully. '
                             "This is the evidence for prediction H4.</p>")

    # --- H: can the grading be trusted ------------------------------------------------------------

    def second_look(self) -> str:
        rows = ""
        for _, w in self.workers:
            s, who = w.get("second_look") or {}, self.name(w["model"])
            result = (s.get("gate") or {}).get("result")
            if who in self.failed:
                self.gap(f"Confirmed review of {who}", f"the second look ended with: {self.failed[who]}")
            if s.get("drawn") is None:
                rows += f'<tr><th scope="row">{e(who)}</th><td colspan="6"><span class="na-tag">{e(self.failed.get(who, "none"))}</span></td></tr>'
                continue
            ok = result == h3.CONFIRMED
            value = f'<span class="rec">{kappa_text(s["kappa"])}</span>' if s["kappa"] is not None else '<span class="ci">undefined</span>'
            rows += (f'<tr><th scope="row">{e(who)}</th><td class="num" data-l="Judged again">{e(s["drawn"])}</td><td class="num" data-l="Ruled differently">{e(s["disagreements"])}</td>'
                     f'<td class="num" data-l="Kappa">{value}</td><td class="num ci" data-l="95% interval">{span(ends(s), kappa_text)}</td>'
                     f'<td class="st" data-l="Result">{mark("ok" if ok else "bad", str(result))}</td>'
                     f'<td class="pic">{track(ends(s), s["kappa"], kind="rec" if ok else "bad")}</td></tr>')
        return ('<h3 class="sub">The accountant against themself</h3><p>The same accountant judged a sample of their own rulings again, without seeing '
                "the first answer. Kappa measures how well the two rounds agree beyond luck: 1 is full agreement, 0 is luck. A review is confirmed when the "
                f"lower end of the interval reaches {num(KAPPA_BAR)}. With fewer than 10 answers first ruled wrong, it is confirmed when no answer first ruled right "
                'was ruled wrong.</p>'
                f'<table class="pt lab">{self.cap("Second look, by model.")}<thead><tr>{ths(["Judged again", "Ruled differently", "Kappa", "95% interval"], "Model")}'
                f'<th scope="col">Result</th><th scope="col" class="pic">{axis(((0, "0"), (0.5, "0.5"), (1, "1")))}</th></tr></thead><tbody>{rows}</tbody></table>')

    def trust(self) -> str:
        p, cards = self.p, []
        judge = p.get("judge") or {}

        def card(title: str, body: str) -> None:
            cards.append(f'<div class="ev"><h4>{e(title)}</h4>{body}</div>')
        blind = (p.get("second_look") or {}).get("blinding")
        card("Could the accountant tell the models apart?",
             f'<p class="ev-fig"><span class="rec">{e(blind["named_correctly"])}</span> of {e(blind["n"])} named correctly</p><p>{pct(blind["share"])}, 95% interval '
             f'{span(ends(blind), lambda v: pct(v, blind["chance"]))}. Luck alone gives {pct(blind["chance"])}. Model names were hidden during the review. '
             + ("<b>Blinding was not maintained:</b> the accountant named the models better than luck." if blind["status"] == "blinding not maintained" else
                "The accountant was not shown to do better than luck.") + "</p>"
             if blind else self.missing("Check of the hidden model names", "the report holds no such check"))
        lab = p.get("labeling")
        card("The answer key",
             f'<p class="ev-fig">Kappa <span class="rec">{num(lab["kappa"], 2, (0, 1))}</span></p><p>95% interval {span(lab["ci95"], lambda v: num(v, 2, (0, 1)))}. '
             f'The same person labeled {e(lab["cases"])} hand-written cases twice. Kappa covers one question: does an open item count, yes or no? On any label, '
             f'{e(lab["adjudicated_cases"])} cases differed and needed a ruling. '
             + (f'The earned name is {e(lab["name"])}{": no second person labeled them" if lab["name"] == "Self-verified" else ""}.' if lab["name"] else "They earned no name.")
             + "</p>"             if lab else self.missing("Agreement on the answer key", "the report holds no labeling record"))
        agg = judge.get("aggregates")
        if agg:
            gate, items = agg["gate"], ""
            kept, left_out = self.judged()
            bar = gate["threshold"]
            per = ((((gate.get("complete") or {}).get("exclusion") or {}).get("gate") or {}).get("per_subdimension")) or {}
            for d in gp.DIMENSIONS:
                icc = (per.get(d) or {}).get("icc_a1") or {}
                shown = f'{num(icc["estimate"], 2, (bar,))}, 95% interval {span(ends(icc), lambda v: num(v, 2, (bar,)))}' if icc.get("estimate") is not None else "undefined"
                items += f'<li>{mark("ok" if d in kept else "na", "kept" if d in kept else "left out")} <b>{gp.DIMENSION_NAMES[d]}</b>: {shown}</li>'
            rate = (judge.get("disagreement") or {}).get("pair_rate") or {}
            more = (f'<p>They differed by more than one point, or one of them was unsure, on {e(rate["tagged"])} of {e(rate["denominator"])} pairs ({pct(rate["rate"], 0.25)}).</p>'
                    if rate.get("rate") is not None else "")
            if agg["breaker"]["trip"]:
                more += "<p><b>Both scores are left out:</b> that happened on more than a quarter of the answers, the limit set before the run.</p>"
            card("One AI grader against another", "<p>A second AI, from another company, graded a sample too. It is also one of the four tested models, and "
                 "it graded none of its own answers. A score is kept only when the lower end of its "
                 f'agreement interval (ICC) reaches {num(bar)}.</p><ul class="plain">{items}</ul>{more}')
        else:
            card("One AI grader against another", self.missing(*self.NO_JUDGE))
        looks = judge.get("looks")
        if looks:
            tested = "".join(f'<li>{mark("ok" if x["verdict"]["overall"] == "PASS" else "bad", "passed" if x["verdict"]["overall"] == "PASS" else "failed")} '
                             f'<b>{e(x["model"].split("/")[-1])}</b>, tested on {e(x["records"])} answers</li>' for x in looks["looks"])
            card("The AI grader before it graded", "<p>Each candidate first graded answers the accountant had already scored. It had to agree with the accountant, "
                 f'give stable scores and pass a check for bias.</p><ul class="plain">{tested}</ul><p>The grades here come from '
                 f'{e(looks["grader_step"]["model"].split("/")[-1])}.</p>')
        return self.schedule("trust", "H", "Can the grading be trusted?",
                             "One accountant, the author, set the score of record. That is the main limit of this work. These are the checks made on it. "
                             "None replaces a second, independent reviewer.",
                             self.second_look() + f'<div class="ev-grid">{"".join(cards)}</div>' + self.accountants(judge.get("accountants")))

    def accountants(self, cpa: Mapping[str, Any] | None) -> str:
        title = '<h3 class="sub">Outside accountants against the AI grader</h3>'
        if not cpa:
            return title + self.missing("Outside accountants", "the accountants have not graded their cases yet")
        used = [d for d in gp.DIMENSIONS if d not in cpa["excluded"]]
        rows = ""

        def line(who: str, d: str, s: Mapping[str, Any]) -> str:
            head = f'<tr><th scope="row">{e(who)}<span class="of sm">{gp.DIMENSION_NAMES[d]}</span></th>'
            if not s["n"]:
                return head + '<td colspan="4" class="ci">no case graded by both</td></tr>'
            return (head + f'<td class="num" data-l="Same score">{e(s["exact"])} <span class="of">of {e(s["n"])}</span></td><td class="num" data-l="Within one point">'
                    f'{e(s["within_one"])} <span class="of">of {e(s["n"])}</span></td><td class="num" data-l="Mean gap">{num(s["difference"], 2, (0,), sign=True)}</td>'
                    f'<td class="num" data-l="ICC">{num(s["icc_a1"], 2, (0, 1))}</td></tr>')
        for x, a in cpa["accountants"].items():
            rows += "".join(line(f"Accountant {x} and the AI grader", d, a["against_grader"][d]) for d in used)
        for pair, stats in cpa["between_accountants"].items():
            rows += "".join(line(f"Accountants {pair}", d, stats[d]) for d in used)
        links = " ".join(f'Accountant {x}, {a["connection"]}.' for x, a in cpa["accountants"].items())
        extra = "".join(f" {gp.DIMENSION_NAMES[d]} is not used in any claim, because {self.judged()[1].get(d, 'it was left out')}." for d in cpa["excluded"])
        for x in cpa["not_returned"]:
            extra += f" Accountant {x} was sent a page and has not returned grades."
            self.gap(f"Grades of accountant {x}", "the accountant was sent a page and has not returned grades")
        table = (f'<table class="pt lab four">{self.cap("The mean gap is the first named minus the second.")}<thead><tr>'
                 f'{ths(["Same score", "Within one point", "Mean gap", "ICC"], "Who")}</tr></thead><tbody>{rows}</tbody></table>')
        return (title + f'<p>{e(cpa["n"])} cases, a reference point and not a pass mark. Connection to the author: {e(links)}{e(extra)}</p>'
                + (table if rows else ""))

    # --- I and J ----------------------------------------------------------------------------------

    def register(self) -> str:
        """Read last: every other schedule enters its gaps first."""
        own = []
        for key, why in (self.p.get("not_available") or {}).items():
            known = KNOWN_GAPS.get(key, (key[:1].upper() + key[1:], why))
            if known:
                own.append(known)
        self.gaps = own + [(x[:1].upper() + x[1:], "the report lacks it") for x in self.p.get("incomplete") or ()] + self.gaps
        body = ('<ol class="gaps">' + "".join(f"<li><b>{e(k)}</b><span>{e(sentence(v))}</span></li>" for k, v in self.gaps) + "</ol>"
                if self.gaps else "<p>Nothing is missing.</p>")
        return self.schedule("missing", "I", "What this report does not hold",
                             "An audit file lists what was not done. This is that list. Nothing here counts as a pass.", body)

    def proof(self) -> str:
        p, fz, fp = self.p, self.p.get("freezes") or {}, self.p.get("fingerprint") or {}
        rows, prints = "", []

        def commit(sha: str) -> str:
            short = f"<code>{e(sha[:7])}</code>"
            return short if self.sample else f'<a href="{REPO_URL}/commit/{e(sha)}">{short}</a>'
        for title, block, key in (("Review locked", fz.get("first") or {}, "freeze_commit"), ("Second look locked", fz.get("second") or {}, "commit"),
                                  ("Later corrections", p.get("amended") or {}, "commit")):
            if not block.get(key):
                continue
            url = str(block.get("archive_url") or "")
            when = f' of {e(block["archive_date"])}' if block.get("archive_date") else ""
            archive = f'<a href="{e(url)}">archived copy</a>{when}' if re.fullmatch(r"https://web\.archive\.org/web/\S+", url) else "none recorded"
            rows += f'<tr><th scope="row">{title}</th><td>{commit(block[key])}</td><td>{archive}</td></tr>'
            prints.append((f"{title}, manifest", block["manifest_sha256"]))
        prints += [(f'Run log, {self.name(w["model"])}', w["sha256"]) for _, w in self.workers]
        if fp.get("dataset_sha256"):
            prints.append((f'Case set, version {fp.get("dataset_version")}', fp["dataset_sha256"]))
        table = (f'<table>{self.cap("Public commits.")}<thead><tr><th scope="col">Record</th><th scope="col">Commit</th><th scope="col">Archive</th></tr></thead>'
                 f"<tbody>{rows}</tbody></table>") if rows else self.missing("Public commits", "the report names no freeze")
        hashes = '<dl class="proof">' + "".join(f"<div><dt>{e(a)}</dt><dd><code>{e(b)}</code></dd></div>" for a, b in prints) + "</dl>"
        return self.schedule("proof", "J", "Check it yourself",
                             "The review and the second look were each locked in a public commit. An archived copy proves that the commit was public by "
                             "that date. A fingerprint is a hash of a file: change one character and it changes.",
                             table + fold("Every fingerprint (SHA-256)", hashes) + f'<p><a href="{REPO_URL}">Code, cases and rules on GitHub</a></p>')

    # --- the page ---------------------------------------------------------------------------------

    def build(self) -> str:
        head = self.head()
        parts = "".join(make() for make in (self.kinds, self.recon, self.predictions, self.failures, self.scores, self.agree, self.trust))
        proof = self.proof()
        register = self.register()
        n = len(self.gaps)
        head = head.replace("@@GAPS@@", f"This report lists {many(n, 'thing')} it does not hold, each with its reason. None counts as a pass."
                            if n else "This report holds every part this page looks for.")
        toc = "".join(f'<li><a href="#{i}"><b>{r}</b>{t}</a></li>' for i, r, t in (
            ("result", "A", "The result"), ("kinds", "B", "Kinds of case"), ("recon", "C", "Reconciliation"), ("predictions", "D", "Predictions"),
            ("failures", "E", "What went wrong"), ("scores", "F", "Scores"), ("agree", "G", "Agreement"), ("trust", "H", "Grading"),
            ("missing", "I", "What is missing"), ("proof", "J", "Proof")))
        button = '<button id="theme" type="button" hidden>Dark page</button>'
        bar = (f'<div class="bar-s sample" role="note"><span><b>Sample figures.</b> {SAMPLE_TEXT}</span>{button}</div>' if self.sample
               else f'<div class="bar-s">{button}</div>')
        robots = '<meta name="robots" content="noindex">' if self.sample else ""
        return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">{robots}<link rel="icon" href="data:,"><title>{"SAMPLE: " if self.sample else ""}{e(QUESTION)}</title>
<meta name="description" content="A test of AI models writing the note that explains a variance between a ledger and an on-chain balance.">
<script>{JS_EARLY}</script><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link rel="stylesheet" href="{e(FONTS)}">
<style>{CSS}</style></head><body><a class="skip" href="#result">Skip to the result</a>{bar}
<div class="wrap"><main>{head}
<nav class="toc" aria-label="Schedules"><ol>{toc}</ol></nav>
{parts}{register}{proof}</main>
<footer><p>Shares and means are rounded, but never across a line that matters: a share below 100% is never shown as 100%.</p>
<p>The cases are made up for the test. They are not client data. No single case, grade or reviewer note is shown here. The full report holds more tables.</p></footer></div>
<script>{JS}</script></body></html>
"""


# --- Look ---------------------------------------------------------------------------------------
# Ink carries the score. The one red is kept for what failed.

LIGHT = {"paper": "#F0EDE6", "sheet": "#F7F5F0", "ink": "#1A1816", "soft": "#47433C", "alt": "#675F58", "rule": "#C6C1B7", "hair": "#DEDAD1",
         "wash": "#E6E2D9", "bad": "#A8361F", "badbg": "#F3E1DA", "hatch": "#D9D4C7"}
DARK = {"paper": "#0F0E0D", "sheet": "#171614", "ink": "#ECEBE7", "soft": "#B4B1AB", "alt": "#A39E94", "rule": "#3F3D3A", "hair": "#2B2926",
        "wash": "#292622", "bad": "#E0694F", "badbg": "#331C16", "hatch": "#2F2C28"}


def _vars(palette: Mapping[str, str]) -> str:
    return "".join(f"--{k}:{v};" for k, v in palette.items())


CSS = """
:root{@@LIGHT@@color-scheme:light;--mono:"IBM Plex Mono",ui-monospace,Consolas,monospace;--serif:Fraunces,Georgia,serif}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){@@DARK@@color-scheme:dark}}
:root[data-theme=dark]{@@DARK@@color-scheme:dark}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;scroll-padding-top:3.5rem}
@media (prefers-reduced-motion:no-preference){html{scroll-behavior:smooth}}
body{margin:0;background:var(--paper);color:var(--ink);font:400 1rem/1.55 "Hanken Grotesk",system-ui,sans-serif;overflow-wrap:break-word}
h1,h2,h3,h4{font-family:var(--serif);font-weight:600}
code,.num,.axis,.sch-no,.eyebrow,.stamp,.code,.file,.pred-code,.tag,.na-tag,caption b{font-family:var(--mono)}
.num{font-variant-numeric:tabular-nums}
a{color:inherit;text-underline-offset:.18em}
a:focus-visible,summary:focus-visible,button:focus-visible,.scroll:focus-visible{outline:3px solid var(--bad);outline-offset:2px}
.skip{position:absolute;left:-999px;top:0;background:var(--ink);color:var(--sheet);padding:.6rem 1rem;z-index:30}
.skip:focus{left:0}
.bar-s{display:flex;gap:.75rem;align-items:center;justify-content:flex-end;padding:.4rem 1rem;color:var(--soft);font:600 .78rem/1.3 var(--mono)}
.bar-s.sample{position:sticky;top:0;z-index:20;justify-content:space-between;background:var(--ink);color:var(--paper)}
.bar-s b{text-transform:uppercase;letter-spacing:.1em}
#theme{font:inherit;color:inherit;background:transparent;border:1px solid currentColor;padding:.15rem .55rem;cursor:pointer;white-space:nowrap}
.wrap{max-width:1180px;margin:0 auto;padding:0 1.25rem 4rem}
.stamp{flex:none;align-self:flex-start;padding:.2rem .5rem;border:3px double var(--ink);font-size:.68rem;font-weight:600;letter-spacing:.14em;text-transform:uppercase;line-height:1.25;transform:rotate(-1.5deg);white-space:nowrap}
.stamp span{display:block;font-weight:500;letter-spacing:.08em}
.file{display:grid;grid-template-columns:repeat(6,auto);margin:1.5rem 0 0;border:1px solid var(--rule);background:var(--sheet);font-size:.72rem}
.file div{padding:.45rem .7rem;border-right:1px solid var(--rule)}
.file div:last-child{border-right:0}
.file dt{color:var(--soft);text-transform:uppercase;letter-spacing:.08em;font-size:.62rem}
.file dd{margin:0;font-weight:600}
.top{display:flex;flex-direction:column}
.hero{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr);grid-template-areas:"l r" "t r";grid-template-rows:auto 1fr;gap:0 2.75rem;padding:2.5rem 0 2rem;align-items:start}
.hero-l{grid-area:l}.three{grid-area:t}.hero-r{grid-area:r}
.eyebrow{margin:0 0 .9rem;font-size:.72rem;letter-spacing:.12em;text-transform:uppercase;color:var(--soft)}
h1{font-size:clamp(1.9rem,1.2rem + 2.6vw,3.05rem);line-height:1.08;margin:0 0 1.1rem;letter-spacing:-.012em;text-wrap:balance}
.deck{font-size:1.08rem;margin:0 0 1.5rem;max-width:34em}
.three{margin:0;border-top:2px solid var(--ink)}
.three div{display:grid;grid-template-columns:5.2rem 1fr;gap:.75rem;padding:.6rem 0;border-bottom:1px solid var(--rule)}
.three dt{font:600 .7rem/1.9 var(--mono);text-transform:uppercase;letter-spacing:.1em;color:var(--soft)}
.three dd{margin:0;font-size:.95rem}
.hero-r{background:var(--sheet);border:1px solid var(--rule);border-top:4px solid var(--ink);padding:1.1rem 1.25rem 1rem}
.answer{font-size:1.02rem;margin:.6rem 0 1rem}
.sch-head{display:flex;justify-content:space-between;gap:1rem;align-items:flex-start}
.sch-no{margin:0;font-size:.68rem;letter-spacing:.14em;text-transform:uppercase;color:var(--soft)}
h2{font-size:1.55rem;line-height:1.15;margin:.1rem 0 0;text-wrap:balance}
.hero-r h2{font-size:1.3rem}
.note{font-size:.84rem;color:var(--soft);margin:.6rem 0 0;max-width:62em}
table{border-collapse:collapse;width:100%}
caption{text-align:left;font-size:.8rem;color:var(--soft);padding:0 0 .45rem}
caption b{color:var(--ink);font-weight:600;font-size:.7rem;letter-spacing:.06em;text-transform:uppercase}
th,td{text-align:left;padding:.5rem .6rem .5rem 0;vertical-align:middle;font-weight:400}
thead th{font:500 .68rem/1.4 var(--mono);text-transform:uppercase;letter-spacing:.08em;color:var(--soft);border-bottom:1.5px solid var(--ink);vertical-align:bottom}
tbody tr{border-bottom:1px solid var(--hair)}
tbody th[scope=row]{font-weight:600}
.num{text-align:right!important;white-space:nowrap}
thead th.num{white-space:normal}
.ci{color:var(--soft);font-size:.86rem}
.sm{display:block;font-size:.76rem}
.of{color:var(--soft);font-weight:400;font-size:.84em}
.rec{font-weight:600;border-bottom:3px double var(--ink);padding-bottom:1px}
.alt{color:var(--alt);font-weight:500}
.pic{width:46%;min-width:150px;padding-right:0}
.tag{display:inline-block;font-size:.62rem;font-weight:500;text-transform:uppercase;letter-spacing:.08em;border:1px solid var(--alt);color:var(--alt);padding:0 .3rem;margin-left:.25rem;white-space:nowrap;vertical-align:middle}
.tag.warn{border-color:var(--bad);color:var(--bad)}
.aside th{font-weight:400!important;color:var(--soft)}
.lead thead tr{display:block;border:0}
.lead thead th:not(.pic){position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
.lead thead th.pic{display:block;width:auto;padding:0 0 .25rem}
.lead tbody tr{display:grid;grid-template-columns:minmax(0,1fr) auto auto auto;gap:.15rem 1.2rem;align-items:baseline;padding:.65rem 0 .8rem}
.lead tbody th,.lead tbody td{padding:0}
.lead td.pic{grid-column:1/-1;width:auto;padding-top:.4rem}
.lead .tk{height:26px}
.lead .tk-ci{top:8px;height:10px}
.lead .tk-pt{top:6px;width:14px;height:14px;margin-left:-7px}
.lead .tk-alt{top:7px;width:12px;height:12px;margin-left:-6px}
.lead .tk-link{top:12.5px}
.lead tbody th[scope=row]{font-size:1.2rem}
.lead .rec{font-size:1.3rem}
.floor th[scope=row]{font-weight:400;color:var(--soft);font-size:.95rem!important}
tr.grp th{padding-top:1.1rem;font:600 .95rem/1.3 var(--serif);border-bottom:1px solid var(--rule)}
tr.grp{border-bottom:0}
.tk{position:relative;height:22px;background:linear-gradient(to right,var(--rule) 1px,transparent 1px) 0 0/25% 100%,linear-gradient(var(--rule),var(--rule)) 100% 0/1px 100% no-repeat,linear-gradient(var(--hair),var(--hair)) 0 50%/100% 1px no-repeat}
.tk i{position:absolute;display:block}
.tk-ci{top:8px;height:6px;background:color-mix(in srgb,var(--ink) 30%,transparent);border:solid var(--ink);border-width:0 2px}
.tkk-bad .tk-ci{background:color-mix(in srgb,var(--bad) 28%,transparent);border-color:var(--bad)}
.tkk-alt .tk-ci,.tkk-off .tk-ci{background:transparent;border:1px dashed var(--alt);border-width:1px 2px}
.tk-pt{top:5px;width:12px;height:12px;margin-left:-6px;background:var(--ink);transform:rotate(45deg);outline:2px solid var(--sheet)}
.tkk-bad .tk-pt{background:var(--bad)}.tkk-off .tk-pt{background:var(--sheet);border:2px solid var(--alt)}
.tk-alt{top:6px;width:10px;height:10px;margin-left:-5px;border-radius:50%;border:2px solid var(--alt);background:var(--sheet)}
.tk-link{top:10.5px;height:0;border-top:1px dashed var(--alt)}
.tk-ref{top:-2px;bottom:-2px;width:0;border-left:2px solid var(--ink)}
.axis{position:relative;height:1.1em;font-size:.66rem;letter-spacing:0;text-transform:none;color:var(--soft)}
.ax{position:absolute;transform:translateX(-50%);white-space:nowrap}
.ax-first{transform:none}.ax-last{transform:translateX(-100%)}
.key{list-style:none;margin:.8rem 0 0;padding:0;display:flex;flex-wrap:wrap;gap:.3rem 1.4rem;font-size:.8rem;color:var(--soft)}
.key li{display:flex;align-items:center;gap:.45rem}
.k-pt{width:10px;height:10px;background:var(--ink);transform:rotate(45deg);flex:none;margin:0 2px}
.k-ci{width:26px;height:6px;background:color-mix(in srgb,var(--ink) 30%,transparent);border:solid var(--ink);border-width:0 2px;flex:none}
.k-alt{width:10px;height:10px;border-radius:50%;border:2px solid var(--alt);flex:none}
.why{border-top:2px solid var(--ink);padding-top:1rem}
.why h2{font-size:1.1rem;margin:0 0 .6rem}
.why ul{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:0 1.75rem}
.why li{border-top:1px solid var(--rule);padding:.7rem 0 .9rem;font-size:.9rem}
.why h3{font-size:1rem;margin:0 0 .25rem}
.why p{margin:0 0 .35rem}
.why a{font-size:.8rem}
code{font-size:.86em;overflow-wrap:anywhere}
.toc{margin:1.5rem 0 0;padding:.7rem 0;border:solid var(--rule);border-width:1px 0;font-size:.84rem}
.toc ol{list-style:none;margin:0;padding:0;display:flex;flex-wrap:wrap;gap:.3rem 1.3rem}
.toc a{text-decoration:none;display:inline-block;padding:.2rem 0}
.toc a:hover{text-decoration:underline}
.toc b{font-family:var(--serif);margin-right:.35rem}
.sch{display:grid;grid-template-columns:4.5rem minmax(0,1fr);margin-top:3.25rem}
.sch-ref{font:600 3.4rem/.9 var(--serif);border-top:4px solid var(--ink);padding-top:.55rem}
.sch-main{border-top:4px solid var(--ink);padding-top:.6rem;min-width:0}
.lede{max-width:46em;margin:.7rem 0 1.2rem}
.sub{font-size:1.12rem;margin:2rem 0 .5rem}
.sch-main>p{max-width:46em}
details{margin-top:.75rem;border:1px solid var(--rule);background:var(--sheet)}
summary{cursor:pointer;padding:.6rem .8rem;font-weight:600;font-size:.9rem}
details[open]>summary{border-bottom:1px solid var(--rule)}
details>*:not(summary){margin:.8rem}
details>table{width:calc(100% - 1.6rem)}
.scroll{overflow-x:auto;margin-top:1.2rem}
.lede+.scroll{margin-top:0}
.mx th,.mx td{padding:.42rem .7rem .42rem 0;font-size:.92rem}
.mx thead th{font-size:.7rem}
.mx tbody th{min-width:9rem}
.mx tbody td{width:16%}
.mx td:last-child,.mx th:last-child{padding-right:.2rem}
.fails tbody th{font-weight:400}
.code{font-size:.7rem;color:var(--soft);white-space:nowrap}
.cnt{display:flex;align-items:center;gap:.5rem;justify-content:flex-end}
.cnt>span{min-width:1.6rem}
.bar{display:flex;justify-content:flex-end;flex:1;height:9px;max-width:120px;border-right:1px solid var(--soft)}
.bar b{height:100%;background:color-mix(in srgb,var(--bad) 72%,transparent)}
.recon tbody th{font-weight:400}
.recon .r-open td,.recon .r-memo td,.r-memo th{color:var(--soft)}
.r-adj{border-bottom:1px solid var(--ink)}
.r-rec{background:var(--wash)}
.r-rec th{font-weight:600!important;padding-left:.5rem!important}
.recon .r-rec td{font-weight:600;font-size:1.15rem}
.recon .r-rec span{border-bottom:3px double var(--ink)}
.preds{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1.5rem;margin-top:1.2rem}
.pred{background:var(--sheet);border:1px solid var(--rule);border-top:3px solid var(--ink);padding:1rem 1.1rem;min-width:0}
.pred header{display:flex;justify-content:space-between;align-items:center;gap:.4rem .75rem;flex-wrap:wrap}
.pred-code{margin:0;font-size:1.05rem}
.pred-q{font:500 1.08rem/1.35 var(--serif);margin:.55rem 0 .9rem;max-width:40em}
.pred p,.pred li{font-size:.92rem}
.pred .pred-q{font-size:1.08rem}
.pred .pred-n{font-size:.86rem;color:var(--soft);margin:.7rem 0 0}
.pred-na{border-style:dashed;border-color:var(--soft)}
.hole{border:1px dashed var(--soft);padding:.6rem .8rem;margin-top:1rem;background:repeating-linear-gradient(-45deg,transparent 0 9px,var(--hatch) 9px 10px),var(--sheet)}
.pred .hole,.ev .hole{margin:.2rem 0 .8rem}
.hole p{margin:0;max-width:52em}
.na-tag{font-size:.7rem;font-weight:600;text-transform:uppercase;letter-spacing:.06em;color:var(--soft);border:1px dashed var(--soft);padding:.05rem .35rem;margin-right:.3rem;background:var(--sheet);white-space:nowrap}
.vd{display:inline-flex;align-items:center;gap:.4rem;font:600 .78rem/1.2 var(--mono);padding:.2rem .5rem;border:1.5px solid currentColor}
.vd-g{font-size:1rem;line-height:1}
.vd-ok{background:var(--wash)}
.vd-bad{color:var(--bad);background:var(--badbg)}
.vd-na{color:var(--soft);border-style:dashed;background:var(--sheet)}
.vd-info{background:var(--sheet)}
.st .vd,.plain .vd{font-size:.7rem;padding:.08rem .35rem;white-space:nowrap}
.plain .vd{margin-right:.35rem}
.mini tbody th,.mini td{padding:.36rem .6rem .36rem 0;font-size:.9rem}
.mini .pic{width:30%;min-width:84px}
.h2,.plain{list-style:none;margin:0;padding:0}
.h2 li{padding:.45rem 0 .45rem .9rem;border-top:1px solid var(--hair);border-left:4px solid var(--hair)}
.h2 li.h2-yes{border-left-color:var(--bad)}
.h2 b{display:block;font-weight:600}
.plain li{padding:.4rem 0;border-top:1px solid var(--hair)}
.plain b{font-weight:600}
.ticks{margin:0}
.h4t{margin-top:1.8rem}
.h4t td{width:40%}
.h4t .tk{margin-top:.25rem;max-width:300px}
.lab .pic{width:28%}
.ev-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));gap:1.25rem;margin-top:1.75rem}
.ev{background:var(--sheet);border:1px solid var(--rule);padding:.9rem 1rem}
.ev h4{font-size:1rem;margin:0 0 .5rem;line-height:1.25}
.ev p,.ev li{font-size:.9rem;margin:.35rem 0}
.ev-fig{font:500 1.05rem/1.3 var(--mono)}
.gaps{list-style:none;margin:0;padding:0;counter-reset:gap;border-top:1px solid var(--rule)}
.gaps li{counter-increment:gap;display:grid;grid-template-columns:2.2rem minmax(0,5fr) minmax(0,6fr);gap:.2rem 1rem;padding:.6rem .6rem .6rem 0;border-bottom:1px dashed var(--soft);background:repeating-linear-gradient(-45deg,transparent 0 9px,var(--hatch) 9px 10px)}
.gaps li::before{content:counter(gap);font:500 .8rem/1.7 var(--mono);color:var(--soft);text-align:right}
.gaps b{font-weight:600}
.proof{border-top:1px solid var(--rule)}
.proof div{display:grid;grid-template-columns:minmax(0,17rem) minmax(0,1fr);gap:.2rem 1.25rem;padding:.45rem 0;border-bottom:1px solid var(--hair);font-size:.88rem}
.proof dt{color:var(--soft)}
.proof dd{margin:0}
footer{margin-top:3.5rem;padding-top:1rem;border-top:4px solid var(--ink);font-size:.84rem;color:var(--soft)}
footer p{margin:.4rem 0;max-width:60em}
@media (max-width:1190px){.preds{grid-template-columns:minmax(0,1fr)}}
@media (max-width:900px){
 .hero{grid-template-columns:minmax(0,1fr);grid-template-areas:"l" "r" "t";grid-template-rows:auto;gap:1.5rem;padding-top:1.75rem}
 .deck{margin-bottom:0}
 .file{grid-template-columns:repeat(3,1fr)}
 .file div{border-bottom:1px solid var(--rule)}
 .file div:nth-child(3n){border-right:0}
 .file div:nth-last-child(-n+3){border-bottom:0}
 .sch{grid-template-columns:minmax(0,1fr);margin-top:2.5rem}
 .sch-ref{display:none}
}
@media (max-width:760px){
 .wrap{padding:0 .9rem 3rem}
 .file{order:2;margin:0 0 1.5rem}
 .why{order:3}
 .bar-s{padding:.35rem .9rem;font-size:.7rem}
 .hero{padding-bottom:1.5rem}
 .hero-r{padding:.9rem .85rem}
 .three div{grid-template-columns:4.6rem 1fr;gap:.5rem}
 .stamp{font-size:.56rem;letter-spacing:.08em;position:absolute;right:0;top:-.1rem}
 .sch-head{position:relative}
 .sch-head h2{margin-top:1rem}
 .pt thead tr{display:block;border:0}
 .pt thead th:not(.pic),.h4t thead{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
 .pt thead th.pic{display:block;width:auto;border:0;padding:0}
 .pt tbody tr{display:grid;grid-template-columns:auto auto minmax(0,1fr);gap:.1rem 1.1rem;padding:.5rem 0;align-items:baseline}
 .pt tbody th,.pt tbody td{padding:0;text-align:left!important;white-space:normal}
 .pt tbody th[scope=row],.pt td.pic,.pt td[colspan]{grid-column:1/-1}
 .pt td.pic{width:auto;padding-top:.25rem}
 .lab .st .vd{white-space:normal}
 .four tbody tr{grid-template-columns:repeat(4,auto);gap:.1rem .7rem}
 .lab td[data-l]::before,.h4t td[data-l]::before{content:attr(data-l);display:block;font:500 .6rem/1.4 var(--mono);text-transform:uppercase;letter-spacing:.08em;color:var(--soft)}
 .pt tr.grp{display:block;padding:0}
 .pt tr.grp th{display:block;padding:.9rem 0 .3rem}
 .h4t tbody tr{display:block;padding:.5rem 0}
 .h4t tbody th,.h4t tbody td{display:block;width:auto;padding:.15rem 0}
 .h4t .tk{max-width:none}
 .bar{display:none}
 .mx th,.mx td{font-size:.84rem;padding-right:.45rem}
 .mx thead th{text-transform:none;letter-spacing:0}
 .mx tbody th{min-width:6.4rem}
 .mx .sm{font-size:.7rem}
 .wide td .of{display:block;font-size:.7rem}
 .wide td .sm{white-space:normal;max-width:3.6rem;margin-left:auto}
 .gaps li{grid-template-columns:1.8rem minmax(0,1fr)}
 .gaps span{grid-column:2}
 .proof div{grid-template-columns:minmax(0,1fr)}
 .pred{padding:.85rem .8rem}
}
@media (max-width:400px){
 .pt.lab tbody tr{gap:.1rem .7rem}
 .mini tbody tr{grid-template-columns:auto minmax(0,1fr)}
 .mini td.st{grid-column:1/-1}
 .mx th,.mx td{font-size:.78rem;padding-right:.3rem}
 .mx tbody th{min-width:5.2rem}
 .mx .rec,.mx .sm,.wide td .of{font-size:.66rem}
 .mx .rec{font-size:.76rem}
}
@media print{.bar-s{position:static!important}#theme,.toc{display:none}.sch,.pred,.ev{break-inside:avoid}}
""".replace("@@LIGHT@@", _vars(LIGHT)).replace("@@DARK@@", _vars(DARK))
# The saved choice is applied before the page is drawn, so it never flashes the other color.
JS_EARLY = "try{var t=localStorage.getItem('theme');if(t==='dark'||t==='light')document.documentElement.setAttribute('data-theme',t)}catch(x){}"
JS = """
(function(){var b=document.getElementById('theme'),r=document.documentElement,mq=matchMedia('(prefers-color-scheme: dark)'),was,shut;
function cur(){return r.getAttribute('data-theme')||(mq.matches?'dark':'light')}
function paint(){b.textContent=cur()==='dark'?'Light page':'Dark page'}
b.hidden=false;paint();mq.addEventListener('change',paint);
b.addEventListener('click',function(){var n=cur()==='dark'?'light':'dark';r.setAttribute('data-theme',n);try{localStorage.setItem('theme',n)}catch(x){}paint()});
addEventListener('beforeprint',function(){was=r.getAttribute('data-theme');r.setAttribute('data-theme','light');shut=[].slice.call(document.querySelectorAll('details:not([open])'));shut.forEach(function(d){d.open=true})});
addEventListener('afterprint',function(){was?r.setAttribute('data-theme',was):r.removeAttribute('data-theme');(shut||[]).forEach(function(d){d.open=false})})})();
"""


def build(payload: Mapping[str, Any], *, sample: bool = False) -> str:
    return Page(payload, sample).build()


def _sample() -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location("dashboard_sample", Path(__file__).with_name("dashboard_sample.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.sample_payload()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--report", metavar="JSON", help="the JSON that run_report.py or unseal_report.py wrote")
    src.add_argument("--sample", action="store_true", help="build on made-up figures, marked as such")
    ap.add_argument("--out", required=True, metavar="HTML")
    args = ap.parse_args(argv)
    try:
        payload = _sample() if args.sample else json.loads(Path(args.report).read_text(encoding="utf-8"))
        page = build(payload, sample=args.sample)
    except (DashboardError, OSError, ValueError, LookupError, TypeError, AttributeError, ArithmeticError) as err:
        print(f"no page written: {type(err).__name__}: {err}", file=sys.stderr)
        return 3
    Path(args.out).write_text(page, encoding="utf-8", newline="\n")
    print(f"written: {args.out}" + (" (made-up sample figures)" if args.sample else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
