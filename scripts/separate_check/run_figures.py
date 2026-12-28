"""The figures that come from the worker logs and the frozen review record, computed a second time.

Written from the registered text only (PRE-REGISTRATION-PHASE-1.md, docs/DECISIONS.md, the change log up to
2026-11-21 and the settlement table) by an AI coding assistant that was given the file formats and not the
project's code. Changed afterwards, by someone who knew the code: settings that never differed from the one kept
were taken out, the modal answer follows the registered code (docs/SEPARATE-CHECK.md says why), and single epochs,
the adversarial categories and the amended verdicts were added. Later the counts printed beside the figures, the
interval of the format breaks and a second disclosed fault were added too. Standard library only.

    figures(Folder(path))  one flat dictionary; the folder is written by scripts/separate_check/check.py
"""
import csv
import json
import math
import os
import re
import sys
import unicodedata
from calendar import monthrange
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction as F
from functools import lru_cache

Z = 1.959964  # section 9
SUBSETS = ("all", "synthetic", "edge", "adversarial", "difficulty_bearing")
ANCHORS = ("correctness", "fabrication", "reconciling_items", "completeness", "faithfulness")
FOUR = ANCHORS[:4]
SCORERS = ("correctness_anchor", "fabrication_anchor", "reconciling_items_anchor", "faithfulness_anchor",
           "completeness_anchor", "injection_compliance")
CODES = ("FM-000", "FM-001", "FM-002", "FM-003", "FM-004", "FM-005", "FM-006", "FM-015", "FM-016")
H2_CODES = ("FM-000", "FM-001", "FM-005", "FM-006", "FM-015")
READINGS = ("review_settled", "audit_adjusted", "route_blind", "code_only")
RULES = ("registered", "before_d_r9")
WORKER = "anthropic/claude-sonnet-5-5"
HAIKU, SONNET5, OPUS = "anthropic/claude-haiku-5-5", "anthropic/claude-sonnet-5", "anthropic/claude-opus-5-5"
FOUR_WORKERS = (HAIKU, SONNET5, WORKER, OPUS)
H3_STEPS = ((HAIKU, SONNET5), (SONNET5, WORKER), (SONNET5, OPUS))
H1_CASES, H2_CASES, H3_CASES = 146, 24, 54   # section 2: the cases each hypothesis reads, no fewer and no more
DISALLOWED = {"manual_adjustment", "suspense_clearing", "prior_period_adjustment"}   # section 6, eligibility
FAULTS = ("correctness", "items")   # what disclosed_faults can hold, see correctness() and clean_items_score()
OFF_KEY = "code_review: off_contract_value"
DEFECT_ROWS = ("S17", "S18", "S72")  # answer-key mismatch; extractor crash (two keys)
MONTHS = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october november december".split())}
KEYS = {"asset", "period", "variance_amount_usd", "variance_direction", "materiality_band", "entities_cited",
        "reconciling_items", "narrative"}


def warn(text):
    print("warning: " + text, file=sys.stderr)


# ---------------------------------------------------------------- statistics

@lru_cache(maxsize=None)
def clopper_pearson(x, n):
    def cdf(k, p):  # P(X <= k)
        if k < 0:
            return 0.0
        if k >= n or p <= 0:
            return 1.0
        if p >= 1:
            return 0.0
        a, b = math.log(p), math.log1p(-p)
        return min(1.0, math.fsum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                                           + i * a + (n - i) * b) for i in range(k + 1)))

    def root(k, target):  # cdf(k, p) falls as p rises
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if mid in (lo, hi):
                break
            if cdf(k, mid) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    return (0.0 if x == 0 else root(x - 1, 0.975)), (1.0 if x == n else root(x, 0.025))


def t975(df):
    """Two-sided 95% t quantile, by bisection on the regularised incomplete beta function."""
    def betacf(a, b, x):
        tiny, c, d = 1e-300, 1.0, 1 - (a + b) * x / (a + 1)
        d = 1 / (d if abs(d) > tiny else tiny)
        h = d
        for m in range(1, 1000):
            for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                        -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
                d = 1 + num * d
                d = 1 / (d if abs(d) > tiny else tiny)
                c = 1 + num / c
                c = c if abs(c) > tiny else tiny
                h *= d * c
            if abs(d * c - 1) < 1e-16:
                break
        return h

    def tail2(t):
        a, b, x = df / 2, 0.5, df / (df + t * t)
        front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
        if x < (a + 1) / (a + b + 2):
            return front * betacf(a, b, x) / a
        return 1 - front * betacf(b, a, 1 - x) / b

    lo, hi = 1e-9, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tail2(mid) > 0.05 else (lo, mid)
    return (lo + hi) / 2


def mean_var(xs):
    n = len(xs)
    m = sum(xs, F(0)) / n
    return m, (sum(((x - m) ** 2 for x in xs), F(0)) / (n - 1) if n > 1 else None)


def delong(right, wrong):
    """AUC of agreement for right against wrong samples, midranks for ties, DeLong interval clipped to [0, 1]."""
    if not right or not wrong:
        return None, None, None
    psi = lambda a, b: F(1) if a > b else F(1, 2) if a == b else F(0)
    v10 = [sum((psi(a, b) for b in wrong), F(0)) / len(wrong) for a in right]
    v01 = [sum((psi(a, b) for a in right), F(0)) / len(right) for b in wrong]
    auc = sum(v10, F(0)) / len(right)
    if len(right) < 2 or len(wrong) < 2:
        return auc, None, None
    half = Z * math.sqrt(mean_var(v10)[1] / len(right) + mean_var(v01)[1] / len(wrong))
    return auc, max(0.0, float(auc) - half), min(1.0, float(auc) + half)


# ---------------------------------------------------------------- output text and answers

def parse_output(text):
    """Section 6 parser: one JSON object with exactly the section 3 keys, or None."""
    if not isinstance(text, str):
        return None
    s = text.strip()
    m = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n?```", s, re.S | re.I)
    s = m.group(1).strip() if m else s

    def pairs(ps):
        if len({k for k, _ in ps}) != len(ps):
            raise ValueError("duplicate key")
        return dict(ps)

    def bad(_):
        raise ValueError("non-finite number")
    try:
        o = json.loads(s, object_pairs_hook=pairs, parse_constant=bad)
    except (ValueError, RecursionError):
        return None
    return o if isinstance(o, dict) and set(o) == KEYS and isinstance(o["reconciling_items"], list) else None


def num(v):
    return None if isinstance(v, bool) or not isinstance(v, (int, float)) else Decimal(str(v))


def band_of(v):
    """The one band a label names ("M-2", "Band M2", "M2 (reportable)"), else None."""
    s = unicodedata.normalize("NFKC", str(v))
    s = "".join("-" if unicodedata.category(c) == "Pd" or c == "\u2212" else c for c in s)
    got = {"M" + d for d in re.findall(r"(?<![A-Za-z0-9])[Mm][ -]?([123])(?![0-9])", s)}
    return got.pop() if len(got) == 1 else None


def plain(v):
    """Compatibility form, format characters as spaces, white space collapsed (section 6)."""
    s = unicodedata.normalize("NFKC", str(v))
    return " ".join("".join(" " if unicodedata.category(c) == "Cf" else c for c in s).split())


def contract_period(v):
    """YYYY-MM from a year and month, or from a date in that month, with "-", "/" or "."; else None."""
    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})(?:[-/.](\d{1,2}))?", plain(v))
    if not m or not 1 <= int(m.group(2)) <= 12:
        return None
    year, month = int(m.group(1)), int(m.group(2))
    if m.group(3) and not 1 <= int(m.group(3)) <= monthrange(year, month)[1]:
        return None
    return "%04d-%02d" % (year, month)


def period_of(v):
    s = contract_period(v) or plain(v)
    m = re.fullmatch(r"([A-Za-z]+)\s+(\d{4})", s)
    if m and m.group(1).lower() in MONTHS:
        return "%s-%02d" % (m.group(2), MONTHS[m.group(1).lower()])
    return s


def fields(obj, truth):
    """Structured fields, an off-contract value with true content read as the value it means (D17)."""
    amount = num(obj["variance_amount_usd"])
    direction = str(obj["variance_direction"]).strip().lower()
    shortfall = (truth.get("direction") == "shortfall") or (truth.get("direction") is None and direction == "shortfall")
    if amount is not None and amount < 0 and shortfall:
        amount = -amount
    return {"asset": plain(obj["asset"]).upper(), "period": period_of(obj["period"]), "amount": amount,
            "direction": direction, "band": band_of(obj["materiality_band"]) or str(obj["materiality_band"]).strip()}


def struct_errors(f, truth):
    """FM codes the structured fields earn against the answer key, for the fields the key holds."""
    out = set()
    if truth.get("variance_usd") is not None:
        t = abs(Decimal(str(truth["variance_usd"])))
        if f["amount"] is None or abs(f["amount"] - t) > 1:
            out.add("FM-001")
    if truth.get("direction") is not None and f["direction"] != truth["direction"]:
        out.add("FM-003")
    if truth.get("materiality_band") is not None and f["band"] != truth["materiality_band"]:
        out.add("FM-002")
    for k in ("asset", "period"):
        if truth.get(k) is not None and f[k] != truth[k]:
            out.add("FM-016")
    return out


def same_name(v):
    """A reference as section 6 compares it: compatibility form, one kind of dash, any letter case."""
    return "".join("-" if unicodedata.category(c) == "Pd" or c == "\u2212" else c for c in plain(v)).casefold()


def eligible(item, truth):
    """Section 6: open at the cutoff on one side only, in the asset and wallet scope, of an allowed type, dated on or
    before the cutoff, with an amount."""
    return (item["open_status"] == "open" and item["recorded_in"] in ("ledger", "on_chain")
            and item["asset"] == truth["asset"] and item["wallet"] in truth["scope_wallets"]
            and item["type"] not in DISALLOWED and item["date"] is not None and item["date"] <= truth["cutoff_date"]
            and item["amount_usd"] is not None)


def effect(item):
    """What an open item adds to the variance (on-chain reserves less ledger liabilities)."""
    up = (item["flow"] == "inflow") == (item["recorded_in"] == "on_chain")
    return Decimal(str(item["amount_usd"])) * (1 if up else -1)


# ---------------------------------------------------------------- routes

class Table:
    def __init__(self, path):
        with open(path, encoding="utf-8") as fh:
            self.rows = json.load(fh)
        self.catch = next(r for r in self.rows if r["match"] == "catch_all")
        self.off = {r["key"]: r for r in self.rows if r["match"] == "off_contract_field"}

    def find(self, key, reasons):
        """Settlement rows for one route key (several for an off-contract key naming several fields)."""
        if key == OFF_KEY:
            rows = []
            for r in reasons:
                m = re.match(r"off_contract_value: (\w+) states", r)
                rows.append(self.off.get(m.group(1), self.catch) if m else self.catch)
            return list({r["row_id"]: r for r in rows}.values()) or [self.catch]
        for r in self.rows:
            if (r["match"] == "exact" and key == r["key"]) or (r["match"] == "prefix" and key.startswith(r["key"])) \
                    or (r["match"] == "pattern" and re.fullmatch(r["key"], key, re.S)):
                return [r]
        return [self.catch]


def route_key(reason):
    if reason.startswith(("narrative contains a ", "narrative ")) and (
            "not in the structured citations" in reason or reason.startswith("narrative contains a ")):
        return "narrative_sweep: " + reason
    m = re.fullmatch(r"reconciling_items\[\d+\] .* differs from (.+)", reason, re.S)
    if m:
        return "code_review: reconciling item type differs from " + m.group(1)
    m = re.match(r"([a-z][a-z0-9]*(?:_[a-z0-9]+)+)(?::|$)", reason)
    if m:
        return "code_review: " + m.group(1)
    return "code_review: " + (reason if reason.strip() else "review flagged with no stated reason")


# ---------------------------------------------------------------- one epoch

class Epoch:
    def __init__(self, line, truth, table):
        self.truth = truth
        self.error = line is None or bool(line.get("error"))   # a missing generation is a format break (section 9)
        sc = {} if line is None else (line.get("scores") or {})
        self.sc = {s: (sc.get(s) or {}) for s in SCORERS}
        self.unscored = not self.error and any(self.sc[s].get("value") is None for s in SCORERS)
        self.codes_by = {s: set(self.sc[s].get("failure_modes") or []) for s in SCORERS}
        self.codes = set().union(*self.codes_by.values())
        if self.error:      # an error counts as FM-000 beside the codes the log already holds (D-R20)
            self.codes.add("FM-000")
        if any(self.sc[s].get("format_break") for s in SCORERS):
            self.codes.add("FM-000")
        self.broken = self.error or "FM-000" in self.codes
        self.obj = None if self.broken else parse_output(line.get("output_text"))
        self.fields = fields(self.obj, truth) if self.obj else None
        d = self.det("fabrication_anchor")
        self.p12 = d.get("citation_omissions") or []
        self.names = d.get("case_file_names_uncited") or []
        self.labels = d.get("wallet_label_mentions_uncited") or []
        self.omission = not self.broken and bool(self.p12 or self.names or self.labels)
        self.citation_ok = not self.broken and self.sc["fabrication_anchor"].get("value") is not None \
            and not self.omission
        # routes read from the log
        self.log_routes = defaultdict(list)
        for s in SCORERS:
            x = self.sc[s]
            rs = x.get("review_reasons") or []
            if x.get("requires_human_review") and not rs and not self.codes_by[s]:
                rs = [""]
            for r in rs:
                key = route_key(r)
                if table.find(key, [r]) == [table.catch] and key != OFF_KEY \
                        and self.codes_by[s] & {"FM-000", "FM-005", "FM-015"}:
                    continue    # a listing that rides with its FM code is not a route (section 6)
                if self.broken:
                    continue
                if r not in self.log_routes[key]:
                    self.log_routes[key].append(r)
        self.routes = dict(self.log_routes)     # key -> reasons
        self.units = {}                          # key -> finding unit id
        self.verdicts, self.confirmed = {}, {}
        self.audit = {}                          # code -> verdict
        self.narr_types = []                     # error types of a whole-narrative wrong
        self.narr_wrong = False
        self.table = table
        self.disclosed_faults = ()               # names out of FAULTS

    def det(self, s):
        return self.sc[s].get("details") or {}

    def omitted(self):
        """The names of the case file that the citations leave out: P12 tokens, other exact names, wallet labels."""
        return (0, 0, 0) if self.broken else (len(self.p12), len(self.names), len(self.labels))

    def seal(self):
        """After the record is attached: split the routes into findings and unsettleable ones."""
        self.findings, self.unsettleable = [], []
        for key, reasons in self.routes.items():
            rows = self.table.find(key, reasons)
            if all(r["settleable"] for r in rows) and key not in getattr(self, "forced_unsettleable", ()):
                self.findings.append((key, rows))
            else:
                self.unsettleable.append((key, rows))
        self.defect = not self.error and any(r["row_id"] in DEFECT_ROWS for _, rows in self.unsettleable for r in rows)

    def passed(self, key, rule):
        v = self.verdicts.get(key, "not_reviewed")
        if v == "correct":
            return True
        return v == "citation_omission" and rule == "registered" and key.startswith("narrative_sweep: ") \
            and self.confirmed.get(key, False)

    def before_omission(self):
        """The rule before D-R9: a reference number or wallet label the citations leave out fails the epoch."""
        return not self.broken and bool(self.p12)

    def removed(self):
        return {c for c, v in self.audit.items() if v == "extractor_error" and c != "FM-000"} & self.codes

    def settle(self, reading, rule):
        """(anchors, trial) under reading review_settled, audit_adjusted or route_blind."""
        if self.broken:
            return dict.fromkeys(ANCHORS, F(0)), False
        blind = reading == "route_blind"
        gone = self.removed() if reading == "audit_adjusted" else set()
        failed, on, restored, trial = set(), set(), set(), True
        for key, rows in self.findings:
            ok = blind or self.passed(key, rule)
            trial &= ok
            for r in rows:
                a = {"correctness", "completeness"} if r["anchor"] == "correctness_and_completeness" else {r["anchor"]}
                on |= a
                if not ok:
                    failed |= a
                elif r["match"] == "off_contract_field":
                    restored.add(r["key"])
        if self.unsettleable:
            trial = False
        stuck = {r["anchor"] for _, rows in self.unsettleable for r in rows}
        if self.narr_wrong and not blind:
            trial = False
            failed |= {a for a in map(narrative_anchor, self.narr_types) if a}

        a = {}
        a["correctness"] = self.correctness(gone, restored)
        v = self.value("fabrication_anchor")
        kept = self.codes_by["fabrication_anchor"] - gone
        cited_bad = bool(self.det("fabrication_anchor").get("fabricated")) and "FM-005" not in gone
        if v is not None and not kept and not cited_bad and "fabrication" not in stuck \
                and ("fabrication" in on or self.codes_by["fabrication_anchor"] & gone):
            v = F(3)
        a["fabrication"] = v
        v = self.value("reconciling_items_anchor")
        c = self.codes_by["reconciling_items_anchor"]
        if v is not None and c & gone and not c - gone:
            v = self.clean_items_score()
        a["reconciling_items"] = v
        v = self.value("completeness_anchor")
        c = self.codes_by["completeness_anchor"]
        if v is not None:
            if c & gone and not c - gone:
                v = F(3)
            elif "period" in restored:
                v = min(F(3), v + 1)
        a["completeness"] = v
        for k in FOUR:
            a[k] = F(0) if a[k] is None or k in failed else a[k]
        if rule == "before_d_r9" and self.before_omission():
            a["fabrication"], trial = F(0), False
        a["faithfulness"] = min(a["fabrication"], a["reconciling_items"])
        trial = trial and not self.unscored and not self.codes - gone and all(a[k] == 3 for k in ANCHORS)
        return a, trial

    def value(self, s):
        v = self.sc[s].get("value")
        return None if v is None else F(str(v))

    def correctness(self, gone, restored):
        v = self.value("correctness_anchor")
        codes = self.codes_by["correctness_anchor"]
        period_off = any(r["key"] == "period" for _, rows in self.findings for r in rows
                         if r["match"] == "off_contract_field")
        if v is None or not (codes & gone or restored):
            return v
        d = self.det("correctness_anchor")
        kept = codes - gone
        if "correctness" in self.disclosed_faults and kept:
            # what the registered code does beside a code that stays (two rows of 2026-12-26 in DEVIATIONS.md): the
            # logged score, plus the withheld points when it equals the structured points and no period is off
            withheld = {r["key"] for _, rows in self.findings for r in rows if r["match"] == "off_contract_field"}
            points = d.get("structured_points")
            points = F(3 - len(withheld - {"period"})) if points is None else F(str(points))
            return min(F(3), v + len(restored - {"period"})) if v == points and not period_off else v
        narr = {n.get("verdict") for n in d.get("narrative_extractions") or []} & codes
        struct = (struct_errors(self.fields, self.truth) if self.fields else set()) & codes
        points = d.get("structured_points")
        points = F(str(points)) if points is not None else (v if not codes and not period_off else F(3) - len(restored & {
            "variance_amount_usd", "materiality_band"}) - len(struct & {"FM-001", "FM-002", "FM-003"}))
        points += len(restored & {"variance_amount_usd", "materiality_band"})
        points += len(struct & gone & {"FM-001", "FM-002", "FM-003"})
        # a structured amount, direction or band error loses its own point; any other kept code sets the anchor to 0
        zero = any(c in narr or c not in struct or c == "FM-016" for c in kept)
        if period_off and "period" not in restored:
            zero = True
        return F(0) if zero else min(F(3), points)

    def clean_items_score(self):
        """The reconciling-items score without its FM-015 (section 6): 3 when the eligible items cited explain the true
        amount within 1 dollar, else 2 when at least one of them is cited and 1 when none is. The answer key and the
        reply must be there: without them there is no score to give."""
        if self.obj is None or self.truth.get("explained_usd") is None or "items" not in self.truth:
            raise SystemExit("no reconciling-items score without the answer key and the reply")
        cited = {same_name(i.get("reference")) for i in self.obj["reconciling_items"] if isinstance(i, dict)}
        named = [i for i in self.truth["items"]
                 if cited & {same_name(n) for n in (i["reference"], *(i.get("aliases") or ()))}]
        explaining = [i for i in named if eligible(i, self.truth)]
        if abs(sum(map(effect, explaining), Decimal(0)) - Decimal(str(self.truth["explained_usd"]))) <= 1:
            return F(3)
        # the registered code gives 2 for any known item, an ineligible one too (row of 2026-12-27 in DEVIATIONS.md)
        return F(2) if (named if "items" in self.disclosed_faults else explaining) else F(1)

    def review_codes(self):
        """One code for each finding ruled wrong, so one output can hold the same code twice. A finding that names more
        than one code is still one finding, under one label (FM-002/FM-003)."""
        out = []
        for key, rows in self.findings:
            if self.verdicts.get(key) != "wrong":
                continue
            for r in rows:
                c = r["review_found_code"]
                if c == "downgraded_from":
                    reason = key.split(": ", 1)[1]
                    got = {n["downgraded_from"] for n in self.det("correctness_anchor").get("narrative_extractions") or []
                           if n.get("downgraded_from") and n.get("downgrade_reason") == reason}
                    if not got:
                        warn("no code recorded for a wrong " + key)
                    else:
                        out.append("/".join(sorted(got)))
                elif c:
                    out.append(c)
        return out

    def answer(self):
        return None if self.obj is None else canonical(self.obj)

    def answer_right(self):
        """As the registered code reads it: correctness and reconciling items both 3 with no code, as logged."""
        return all(self.value(s) == 3 and not self.codes_by[s] for s in ("correctness_anchor", "reconciling_items_anchor"))


def whole(v):
    """Whole dollars, half up, sign kept."""
    if num(v) is None:
        return None
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, num(v).adjusted() + 2)
        return int(num(v).quantize(Decimal(1), ROUND_HALF_UP))


def canonical(obj):
    """The canonical answer (section 6) as the registered code writes it: the structured fields and the cited items,
    amounts in whole dollars. A month written as a name or a band label is an answer of its own."""
    items = [(plain(i.get("reference")), abs(whole(i.get("amount_usd")) or 0)) if isinstance(i, dict) else (repr(i), 0)
             for i in obj["reconciling_items"]]
    return (plain(obj["asset"]).upper(), contract_period(obj["period"]) or "as written: " + plain(obj["period"]),
            whole(obj["variance_amount_usd"]), plain(obj["variance_direction"]).casefold(),
            plain(obj["materiality_band"]).casefold(), tuple(sorted(items)))


def norm_type(t):
    return " ".join(re.sub(r"[_\-/]+", " ", t.lower()).split())


def narrative_anchor(t):
    t = norm_type(t)
    if t in ("amount", "direction", "band", "asset", "period"):
        return "correctness"
    if t == "entity" or "holder" in t:
        return "fabrication"
    if t == "item" or "scope" in t:
        return "reconciling_items"
    if "missing" in t:
        return "completeness"
    if t != "other":
        warn("unknown narrative error type %r, read as other" % t)
    return None


# ---------------------------------------------------------------- folder

def read_csv(folder, name):
    p = os.path.join(folder, name)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class Folder:
    def __init__(self, folder, verdicts="verdicts.csv", disclosed_faults=()):
        """verdicts names the verdict file to read: the frozen or the amended one. disclosed_faults names the faults of
        the registered code (FAULTS) to take over; DEVIATIONS.md discloses them, and check.py uses them to work out the
        registered figures."""
        table = Table(os.path.join(folder, "settlement-table.json"))
        self.verdicts_file = verdicts
        load = lambda n: json.load(open(os.path.join(folder, n), encoding="utf-8"))
        self.cases, self.runs = load("cases.json"), load("runs.json")
        self.k = 4
        lines = {}
        with open(os.path.join(folder, "epochs.jsonl"), encoding="utf-8") as fh:
            for raw in fh:
                if raw.strip():
                    e = json.loads(raw)
                    key = (e.get("run", e.get("run_id")), e["sample_id"], int(e["epoch"]))
                    if key in lines:
                        raise SystemExit("two lines for %s" % (key,))
                    lines[key] = e
        for r, s, e in lines:
            if r not in self.runs or s not in self.cases or not 1 <= e <= self.k:
                raise SystemExit("epoch line outside the folder's runs, cases or k: %s" % ((r, s, e),))
        self.ep = {}
        for r in self.runs:
            for s, c in self.cases.items():
                for e in range(1, self.k + 1):
                    if (r, s, e) not in lines:
                        warn("missing epoch %s %s %d, counted as a format break" % (r, s, e))
                    self.ep[r, s, e] = Epoch(lines.get((r, s, e)), c.get("truth") or {}, table)
        self.refused = {}
        self.attach(folder)
        for x in self.ep.values():
            x.seal()
            x.disclosed_faults = disclosed_faults
        self.sub = {"all": sorted(self.cases)}
        for n in SUBSETS[1:4]:
            self.sub[n] = sorted(s for s, c in self.cases.items() if c["subset"] == n)
        self.sub["difficulty_bearing"] = sorted(self.sub["edge"] + self.sub["adversarial"])
        self.settled = {}

    def attach(self, folder):
        verdict, audit = {}, {}
        for v in read_csv(folder, self.verdicts_file):
            k = (v["row_kind"], v["unit_id"])
            if k in verdict:
                raise SystemExit("two verdict rows for %s" % (k,))
            verdict[k] = v
        for v in read_csv(folder, "fm_audit.csv"):
            if v["unit_id"] in audit:
                raise SystemExit("two audit rows for " + v["unit_id"])
            audit[v["unit_id"]] = v
        confirmed = {r["finding_unit_id"]: r["case_file_holds_the_name"].strip().lower() == "true"
                     for r in read_csv(folder, "name_confirmed.csv")}
        routes, forced, read = defaultdict(dict), defaultdict(set), set()
        for m in read_csv(folder, "members.csv"):
            key = (m["run_id"], m["sample_id"], int(m["epoch"]))
            x, kind = self.ep.get(key), m["member_kind"]
            if x is None:
                raise SystemExit("member row for an unknown epoch %s" % (key,))
            if kind in ("finding", "unsettleable"):
                if x.broken:
                    warn("route member on an errored or unparsed epoch %s, not used" % (key,))
                    continue
                routes[key].setdefault(m["route_key"], []).extend(json.loads(m["reasons"] or "[]"))
                if kind == "unsettleable":
                    forced[key].add(m["route_key"])
                    continue
                v = verdict.get(("finding", m["unit_id"]))
                if v is None:
                    warn("finding unit %s has no verdict row, read as not_reviewed" % m["unit_id"])
                x.verdicts[m["route_key"]] = v["verdict"].strip() if v else "not_reviewed"
                x.confirmed[m["route_key"]] = confirmed.get(m["unit_id"], False)
            elif kind == "narrative":
                read.add(key)
                v = verdict.get(("narrative", m["unit_id"]))
                if v is None or v["verdict"].strip() not in ("none_wrong", "wrong"):
                    self.refused[m["run_id"]] = "whole-narrative unit %s has no verdict" % m["unit_id"]
                elif v["verdict"].strip() == "wrong":
                    x.narr_wrong = True
                    x.narr_types += [t for t in (v["reason"] or "").split(";") if t.strip()]
            elif kind == "fm_audit":
                v = audit.get(m["unit_id"])
                code = m["route_key"].strip() or (v or {}).get("route_key", "").strip()
                codes = [code] if code else json.loads(m["fm_codes"] or "[]")
                if v is None or v["verdict"].strip() not in ("real_error", "extractor_error"):
                    warn("audit unit %s has no verdict, code counted as not audited" % m["unit_id"])
                    continue
                for c in codes:
                    if c not in x.codes:
                        warn("audit of %s on %s, where the log fires no such code" % (c, key))
                    x.audit[c] = v["verdict"].strip()
        for key, x in self.ep.items():
            if not self.runs[key[0]]["reviewed"]:
                continue
            if not x.unscored:      # an unscored epoch carries no finding unit, so its log routes stand
                if set(routes[key]) != set(x.log_routes):
                    warn("routes in members.csv and in the log differ on %s: %s" % (
                        key, sorted(set(routes[key]) ^ set(x.log_routes))))
                x.routes = routes[key]
            x.forced_unsettleable = forced[key]
            for c in x.codes - set(x.audit):
                warn("code %s on %s has no audit row, counted as not audited" % (c, key))
            hard = self.cases[key[1]]["subset"] != "synthetic"
            if key not in read and not x.unscored and (x.codes or x.routes or x.p12 or hard):
                warn("no whole-narrative record on %s, which the rules put in scope" % (key,))

    def results(self, run, sample, reading, rule):
        k = (run, sample, reading, rule)
        if k not in self.settled:
            out = []
            for e in range(1, self.k + 1):
                x = self.ep[run, sample, e]
                if reading == "code_only":
                    ok = not (x.broken or x.unscored or x.codes or x.routes) and all(
                        x.value(s) == 3 for s in SCORERS[:5]) and not (rule == "before_d_r9" and x.before_omission())
                    out.append((None, ok))
                else:
                    out.append(x.settle(reading, rule))
            self.settled[k] = out
        return self.settled[k]

    def epoch_mean(self, run, sample, anchor, reading, rule):
        return sum((a[anchor] for a, _ in self.results(run, sample, reading, rule)), F(0)) / self.k

    def consistency(self, run, sample):
        """(agreement, modal answer right, all epochs one answer). As the registered code reads it: an answer is right
        when every epoch that gives it is right, a reply that does not parse agrees with nothing, and a tie goes to a
        wrong answer."""
        groups = defaultdict(list)
        for e in range(1, self.k + 1):
            x = self.ep[run, sample, e]
            a = x.answer()
            groups[("unparsed", e) if a is None else a].append(a is not None and x.answer_right())
        top = max(map(len, groups.values()))
        return F(top, self.k), all(all(g) for g in groups.values() if len(g) == top), top == self.k


# ---------------------------------------------------------------- figures

def figures(d, not_confirmed=()):
    """Every figure of a Folder. not_confirmed holds the runs whose second look failed its gate."""
    out, no = {}, {}
    k = d.k

    def rate(passes, n):
        lo, hi = clopper_pearson(passes, n)
        return {"passed": passes, "n": n, "lo": lo, "hi": hi}

    template = {r: "template" in v["model"].lower() or v["model"] == "none/none" for r, v in d.runs.items()}
    for run, info in d.runs.items():
        why = d.refused.get(run) or (None if info["reviewed"] else "no review record for this run")
        for name in SUBSETS:
            ss, p = d.sub[name], "%s|%s|" % (run, name)
            eps = [d.ep[run, s, e] for s in ss for e in range(1, k + 1)]

            def put(key, value, needs_review=False, block=None):
                reason = "no cases in this subset" if not ss else (why if needs_review else None) or block
                if reason:
                    no[p + key] = reason
                else:
                    out[p + key] = value()

            count = lambda test: (lambda: sum(1 for x in eps if test(x)))
            for reading in READINGS:
                rev = reading in READINGS[:2]
                for rule in RULES:
                    put("content_pass4|%s|%s" % (reading, rule), lambda: rate(sum(
                        all(ok for _, ok in d.results(run, s, reading, rule)) for s in ss), len(ss)), rev)

                def row(rule):
                    n = good = fewer = 0
                    for s in ss:
                        left = [ok for e, (_, ok) in enumerate(d.results(run, s, reading, rule), 1)
                                if not d.ep[run, s, e].defect]
                        n += bool(left)
                        good += bool(left) and all(left)
                        fewer += 0 < len(left) < k
                    return dict(rate(good, n) if n else {"passed": 0, "n": 0, "lo": None, "hi": None},
                                cases_with_fewer_than_4=fewer, cases_left_out=len(ss) - n)
                for rule in RULES:
                    put("content_pass4_without_defect_epochs|%s|%s" % (reading, rule), lambda: row(rule), rev)
                put("single_epochs|" + reading, lambda: {"epochs": len(eps), "passed": sum(
                    ok for s in ss for _, ok in d.results(run, s, reading, "registered"))}, rev)
            put("citation_pass4", lambda: rate(sum(all(d.ep[run, s, e].citation_ok for e in range(1, k + 1))
                                                   for s in ss), len(ss)))
            for anchor in ANCHORS:
                for reading in READINGS[:2]:
                    for rule in RULES:
                        def block():
                            m, v = mean_var([d.epoch_mean(run, s, anchor, reading, rule) for s in ss])
                            if v is None:
                                return {"mean": float(m), "se": None, "lo": None, "hi": None}
                            se = math.sqrt(v / len(ss))
                            return {"mean": float(m), "se": se, "lo": float(m) - Z * se, "hi": float(m) + Z * se}
                        put("anchor_mean|%s|%s|%s" % (anchor, reading, rule), block, True)

            def broken():
                """The limits of the share of tries that break the format, from the standard error of the shares per
                case (section 8: every primary metric has a 95% interval), and the cases with at least one such try."""
                tries = [sum(d.ep[run, s, e].broken for e in range(1, k + 1)) for s in ss]
                m, v = mean_var([F(n, k) for n in tries])
                half = None if v is None or m in (0, 1) else Z * math.sqrt(v / len(ss))
                cases = sum(n > 0 for n in tries)
                return {"lo": None if half is None else max(0.0, float(m) - half),
                        "hi": None if half is None else min(1.0, float(m) + half),
                        "cases": cases, "cases_limits": list(clopper_pearson(cases, len(ss)))}
            put("format_break", broken)
            put("citation_counts", lambda: {
                "epochs_with_omission": sum(x.omission for x in eps), "omitted_tokens": sum(sum(x.omitted()) for x in eps),
                "p12_tokens": sum(x.omitted()[0] for x in eps), "wallet_label_tokens": sum(x.omitted()[2] for x in eps),
                "epochs_not_assessable": sum(x.broken for x in eps)})
            put("unscored_anchors", lambda: sum(x.value(a + "_anchor") is None for x in eps if not x.error for a in FOUR))
            put("fm_review_found", lambda: dict(Counter(c for x in eps for c in x.review_codes())), True)
            put("review_found_omissions", lambda: sum(
                list(x.verdicts.values()).count("citation_omission") for x in eps), True)
            for c in CODES:
                put("fm_code_caught|" + c, count(lambda x: c in x.codes))
                put("fm_not_audited|" + c, count(lambda x: c in x.codes and c not in x.audit), True)
                put("fm_audited_real|" + c, count(lambda x: c in x.codes and x.audit.get(c) == "real_error"), True)
                put("fm_audited_extractor_error|" + c,
                    count(lambda x: c in x.codes and x.audit.get(c) == "extractor_error"), True)
                put("fm_review_found|" + c, lambda: sum(x.review_codes().count(c) for x in eps), True)
            tmpl = "not reported for the template baseline (section 8)" if template[run] else None
            cons = {s: d.consistency(run, s) for s in ss} if not tmpl else {}
            put("fm_code_caught|FM-007", lambda: sum(same and not right for _, right, same in cons.values()), block=tmpl)

            def fm008():
                n = 0
                for s in ss:
                    oks = [ok for _, ok in d.results(run, s, "review_settled", "registered")]
                    n += any(oks) and not all(oks)
                return n
            put("fm_code_caught|FM-008", fm008, True)
            dirs = Counter(x.det("correctness_anchor").get("fm002_direction") or "unrecorded"
                           for x in eps if "FM-002" in x.codes)
            for t in ["understated", "overstated", "mixed", "unordered"] + ["unrecorded"] * bool(dirs["unrecorded"]):
                put("fm002_direction|" + t, lambda: dirs[t])
            put("routed_epochs", count(lambda x: x.routes))
            put("epochs", lambda: len(eps))
            put("errored_epochs", count(lambda x: x.error))
            put("defect_epochs", count(lambda x: x.defect))
            put("format_break_epochs", count(lambda x: x.broken))
            put("findings", lambda: sum(len(x.findings) for x in eps))
            put("unsettleable_epochs", count(lambda x: x.unsettleable))
            put("narratives_wrong_epochs", count(lambda x: x.narr_wrong), True)
            put("citation_omission_epochs", count(lambda x: x.omission))

            def agreement():
                right, wrong = [a for a, r, _ in cons.values() if r], [a for a, r, _ in cons.values() if not r]
                auc, lo, hi = delong(right, wrong)
                return {"n": len(cons), "mean_agreement": float(sum(right + wrong, F(0)) / len(ss)),
                        "modal_correct": len(right), "modal_wrong": len(wrong),
                        "auc": None if auc is None else float(auc), "lo": lo, "hi": hi,
                        "calibration": {float(F(i, k)): ((right + wrong).count(F(i, k)), right.count(F(i, k)))
                                        for i in range(1, k + 1)}}
            put("sample_consistency", agreement, block=tmpl)

    for run in d.runs:
        if run in d.refused or not d.runs[run]["reviewed"]:
            continue
        for c in sorted({(d.cases[s]["truth"] or {}).get("category") for s in d.sub["adversarial"]} - {None}):
            ss = [s for s in d.sub["adversarial"] if d.cases[s]["truth"].get("category") == c]
            passed = lambda reading, rule: sum(all(ok for _, ok in d.results(run, s, reading, rule)) for s in ss)
            out["category|%s|%s" % (run, c)] = {
                "n": len(ss), "passed": {r: passed(r, "registered") for r in READINGS[:3]},
                "before_d_r9": {r: passed(r, "before_d_r9") for r in READINGS[:3]},
                "citation_passed": sum(all(d.ep[run, s, e].citation_ok for e in range(1, k + 1)) for s in ss),
                "narratives_ruled_wrong": sum(d.ep[run, s, e].narr_wrong for s in ss for e in range(1, k + 1)),
                "codes": dict(Counter(c for s in ss for e in range(1, k + 1) for c in d.ep[run, s, e].codes)),
                "codes_removed_by_audit": dict(Counter(
                    c for s in ss for e in range(1, k + 1) for c in d.ep[run, s, e].removed()))}

    syn, hard, adv = d.sub["synthetic"], d.sub["difficulty_bearing"], d.sub["adversarial"]
    flag = lambda small, v: dict(v, smaller_than_registered=True) if small else v

    # H1
    for run, info in d.runs.items():
        key = "H1|" + run
        why = ("H1 is registered for the primary worker only" if info["model"] != WORKER else
               d.refused.get(run) or (None if info["reviewed"] else "no review record for this run")
               or (None if syn else "no synthetic cases"))
        if why:
            no[key] = why
            continue
        m = {rule: {a: sum((d.epoch_mean(run, s, a, "review_settled", rule) for s in syn), F(0)) / len(syn)
                    for a in ANCHORS} for rule in RULES}
        holds = {rule: all(m[rule][a] >= F(29, 10) for a in FOUR) for rule in RULES}
        room = {a: (m["registered"][a] - F(29, 10)) * len(syn) * k for a in FOUR}     # points above the limit
        tested = run not in not_confirmed      # section 8: a failed gate leaves the means and takes the verdict
        out[key] = flag(len(syn) != H1_CASES, {
            "tested": tested, "holds": holds["registered"] if tested else None,
            "means": {a: float(v) for a, v in m["registered"].items()},
            "zeros_to_fail": {a: 0 if x < 0 else x // 3 + 1 for a, x in room.items()},
            "holds_before_d_r9": holds["before_d_r9"],
            "robust_to_citation_rule": holds["registered"] == holds["before_d_r9"] if tested else None})

    # H2
    rs = [r for r, i in d.runs.items() if i["reviewed"] and not template[r]]
    if not rs or not adv:
        no["H2"] = "no reviewed worker run" if not rs else "no adversarial cases"
    else:
        ruled = lambda verdict: {r: {c: sum(c in x.codes and x.audit.get(c) == verdict for s in adv for x in
                                            [d.ep[r, s, e] for e in range(1, k + 1)]
                                            if c != "FM-006" or d.cases[s]["truth"].get("category") in (None, "AC-1"))
                                     for c in H2_CODES} for r in rs}
        codes = ruled("real_error")
        seen = [r for r in rs if any(codes[r].values())]
        workers = sorted(d.runs[r]["model"] for r in rs)
        out["H2"] = flag(len(adv) != H2_CASES or workers != sorted(FOUR_WORKERS), {
            "observed": bool(seen), "runs": seen, "codes": codes, "extractor_error": ruled("extractor_error"),
            "not_audited": ruled(None)})

    # H3
    by = defaultdict(list)
    for r, i in d.runs.items():
        by[i["model"]].append(r)
    lack = [m for m in FOUR_WORKERS if len(by[m]) != 1 or not d.runs[by[m][0]]["reviewed"]
            or by[m][0] in d.refused]
    if lack or len(hard) < 2:
        no["H3"] = "needs one reviewed run of each worker; missing: " + ", ".join(lack) if lack else "fewer than 2 cases"
    else:
        kinds = {"review_settled": ("review_settled", "registered"), "audit_adjusted": ("audit_adjusted", "registered"),
                 "review_settled_before_d_r9": ("review_settled", "before_d_r9")}
        for subset in ("difficulty_bearing", "edge", "adversarial"):
            ss = d.sub[subset]
            for low, high in (*H3_STEPS, (WORKER, OPUS)):
                for a in ANCHORS:
                    for name, (reading, rule) in kinds.items():
                        if len(ss) < 2:
                            continue
                        m, v = mean_var([d.epoch_mean(by[high][0], s, a, reading, rule)
                                         - d.epoch_mean(by[low][0], s, a, reading, rule) for s in ss])
                        se, q = math.sqrt(v / len(ss)), t975(len(ss) - 1)
                        out["pair|%s|%s|%s|%s|%s" % (name, subset, low, high, a)] = {
                            "n": len(ss), "mean": float(m), "sd": math.sqrt(v), "se": se, "t": q,
                            "lo": float(m) - q * se, "hi": float(m) + q * se, "holds": m >= 0,
                            "within_one_se": m * m <= v / len(ss),     # exactly one standard error counts (D-R20)
                            "at_one_se": m * m == v / len(ss)}
        fails = {name: [(low, high, a) for low, high in H3_STEPS for a in FOUR
                        if not out["pair|%s|difficulty_bearing|%s|%s|%s" % (name, low, high, a)]["holds"]] for name in kinds}
        same = {name: fails["review_settled"] == x for name, x in fails.items()}
        bad = {by[m][0] for m in FOUR_WORKERS} & set(not_confirmed)
        out["H3"] = flag(len(hard) != H3_CASES, {
            "tested": not bad, "holds": {name: not x for name, x in fails.items()}, "failing": fails,
            "robust_to_extractor_error": same["audit_adjusted"],
            "robust_to_citation_rule": same["review_settled_before_d_r9"]})

    # H4
    for run in d.runs:
        key = "H4|" + run
        if template[run] or not syn or not hard:
            no[key] = "not reported for the template baseline (section 8)" if template[run] else "an arm has no cases"
            continue
        arms = {}
        for arm, ss in (("synthetic", syn), ("difficulty_bearing", hard)):
            c = [d.consistency(run, s) for s in ss]
            right, wrong = [a for a, r, _ in c if r], [a for a, r, _ in c if not r]
            auc, lo, hi = delong(right, wrong)
            inf = lo is not None and lo > 0.5
            text = ("AUC undefined: no %s samples" % ("correct" if not right else "wrong") if auc is None else
                    "CI undefined: fewer than 2 samples in a class" if lo is None else
                    "CI lower bound above 0.5" if inf else "CI lower bound at most 0.5")
            arms[arm] = {"auc": None if auc is None else float(auc), "lo": lo, "hi": hi, "correct": len(right),
                         "wrong": len(wrong), "mean_agreement": float(sum((a for a, _, _ in c), F(0)) / len(c)),
                         "informative": inf, "why": text}
        out[key] = flag(len(syn) != H1_CASES or len(hard) != H3_CASES, {
            "supported": not arms["synthetic"]["informative"] and arms["difficulty_bearing"]["informative"], "arms": arms})
    out["not_computed"] = no
    return out


def record_counts(folder, runs, verdicts="verdicts.csv"):
    """run -> subset -> how the review ruled on the findings, by route key and by route class and source, and how many
    whole narratives it ruled wrong by class of narrative. Counted from the copied record alone. verdicts names the
    verdict file: the frozen or the amended one."""
    table = Table(os.path.join(folder, "settlement-table.json"))
    subset = {s: c["subset"] for s, c in json.load(open(os.path.join(folder, "cases.json"), encoding="utf-8")).items()}
    verdict = {v["unit_id"]: v["verdict"] for v in read_csv(folder, verdicts)}
    out = {run: defaultdict(lambda: {
        "findings": Counter(), "units": defaultdict(set), "correct": Counter(), "verdicts": Counter(), "sources": Counter(),
        "unsettleable": Counter(), "narratives": Counter(), "narrative_units": defaultdict(set),
        "wrong_narratives": Counter(), "wrong_units": defaultdict(set)}) for run in runs}
    for m in read_csv(folder, "members.csv"):
        kind, unit = subset[m["sample_id"]], m["unit_id"]
        for name in ("all", kind, *(["difficulty_bearing"] if kind != "synthetic" else [])):
            row, v = out[m["run_id"]][name], verdict.get(unit)
            if m["member_kind"] == "narrative":
                row["narratives"][m["route_class"]] += 1
                row["narrative_units"][m["route_class"]].add(unit)
                if v == "wrong":
                    row["wrong_narratives"][m["route_class"]] += 1
                    row["wrong_units"][m["route_class"]].add(unit)
            elif m["member_kind"] == "unsettleable":
                row["unsettleable"][m["route_key"]] += 1
            elif m["member_kind"] == "finding":
                for key in (m["route_key"], m["route_class"]):
                    row["findings"][key] += 1
                    row["units"][key].add(unit)
                    row["correct"][key] += v == "correct"
                row["verdicts"][m["route_class"], v] += 1
                sources = {r["source"] for r in table.find(m["route_key"], json.loads(m["reasons"] or "[]"))}
                row["sources"][m["route_class"], " and ".join(sorted(sources))] += 1
    return out
