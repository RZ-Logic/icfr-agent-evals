"""The separate check (decisions D-R29 and D-R30, docs/SEPARATE-CHECK.md). NO API key, no model call.

Usage:
  python scripts/separate_check/check.py [--detail FILE] -- OPTIONS OF THE UNSEAL COMMAND

It runs after the queue record is committed and before the results are printed. It takes the options of
scripts/unseal_report.py, except --json, and does four things:
  1. runs the unseal step with its output caught and its JSON in a temporary folder, so that what is checked is
     what the unseal step will publish;
  2. copies the answers, the scores of each output, the frozen verdicts and the judges' replies out of the logs, the
     review record and the sealed folder, with no calculation;
  3. works the figures out a second time from those copies, with run_figures.py and judge_figures.py;
  4. compares the two, family by family, and deletes the temporary folder. The rows that have to be there come from
     the inputs, so a row that is missing, doubled or not due is a difference too.

The frozen package has faults that DEVIATIONS.md discloses. Its figures stay the official ones (D-R29). So when the
figures of section 6 do not fit, the whole report is compared again with those faults taken over. One of the two has to
fit every family, and a family that needs a fault to match names it.

It prints the name of each family, how many values were compared and `match` or `MISMATCH`, and what is left out and
why. It never prints a figure, a model, a case or the text of an error. With --detail it also writes a private file
that names each value that differs, how often the second program warned and of what, and what the reason of a refusal
is about, in sentences of this file only. That file holds no published value, but it names models, so it is read only
when a family does not match.

Exit codes: 0 every family matches, 1 at least one does not, 3 refused or stopped.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load(name: str, folder: Path = REPO / "scripts") -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


clean_code = _load("clean_code")
run_figures = _load("run_figures", HERE)
judge_figures = _load("judge_figures", HERE)

EXIT_MATCH, EXIT_MISMATCH, EXIT_STOPPED = 0, 1, 3
EXACT = 1e-9    # counts and verdicts are compared as they are; every other number within this
NORMAL = 1e-4   # limits of a normal interval: the frozen code uses 1.96, section 9 gives 1.959964
H1_THRESHOLD = 2.9
DRAWS = 10_000  # random draws behind each bootstrap limit
ANCHORS = {"correctness_anchor": "correctness", "fabrication_anchor": "fabrication",
           "reconciling_items_anchor": "reconciling_items", "completeness_anchor": "completeness"}
RULED, AUDITED, BLIND = run_figures.READINGS[:3]
OLD_RULE = "review_settled_before_d_r9"
READINGS = (RULED, AUDITED, OLD_RULE)       # of H1 and H3
LABELS = {run_figures.HAIKU: "Haiku 5.5", run_figures.SONNET5: "Sonnet 5", run_figures.WORKER: "Sonnet 5.5",
          run_figures.OPUS: "Opus 5.5"}
CATEGORIES = tuple(f"AC-{n}" for n in range(1, 7))
WAYS = ("understated", "overstated", "mixed", "unordered", "unrecorded")    # of a wrong amount, FM-002
ROUTES = ("narrative_sweep", "code_review")
NARRATIVES = ("routed", "fm_coded", "narrative_only")
REVIEW_VERDICTS = ("correct", "wrong", "citation_omission")
# The faults of the frozen package that DEVIATIONS.md discloses. A family that matches only with one of them says so.
DISCLOSED = {
    "correctness": "the correctness fault that DEVIATIONS.md discloses (rows of 2026-12-26)",
    "items": "the reconciling-items fault that DEVIATIONS.md discloses (row of 2026-12-27)",
    "tie": "the rounding of an exact tie that DEVIATIONS.md discloses (row of 2026-12-27)"}


class Refused(Exception):
    """The check does not run. The message holds no figure and no model."""


# --- The comparison -------------------------------------------------------------------------------------

def same(shown: Any, again: Any, tolerance: float) -> bool:
    """again is the second program's value: when it is a count, the report must give a count too, never 3.0 for 3."""
    if isinstance(again, (list, tuple)):
        return isinstance(shown, (list, tuple)) and len(shown) == len(again) and all(
            same(a, b, tolerance) for a, b in zip(shown, again))
    if isinstance(again, float):
        numbers = isinstance(shown, (int, float)) and not isinstance(shown, bool)
        return numbers and abs(shown - again) <= tolerance
    return type(shown) is type(again) and shown == again


class Sheet:
    """Every pair of values, by family. Only the counts and the names of the pairs that differ are kept. A name never
    holds anything the report gives: it is made of names this check expects.
    disclosed: family -> the disclosed faults of the frozen package without which it would not match.
    left_out: why a row that could be there is not due."""

    def __init__(self) -> None:
        self.compared: Counter = Counter()
        self.off: dict[str, list[str]] = defaultdict(list)
        self.disclosed: dict[str, list[str]] = {}
        self.left_out: list[str] = []

    def differing(self) -> set[str]:
        return {family for family, keys in self.off.items() if keys}

    def disclose(self, family: str, fault: str) -> None:
        if fault not in self.disclosed.setdefault(family, []):
            self.disclosed[family].append(fault)

    def leave_out(self, why: str) -> None:
        if why not in self.left_out:
            self.left_out.append(why)

    def take(self, other: Sheet) -> None:
        """Add what another sheet holds."""
        self.compared.update(other.compared)
        for family, keys in other.off.items():
            self.off[family] += keys
        for family, faults in other.disclosed.items():
            for fault in faults:
                self.disclose(family, fault)
        for why in other.left_out:
            self.leave_out(why)

    def add(self, family: str, key: str, shown: Any, again: Any, tolerance: float = EXACT) -> None:
        self.compared[family] += 1
        if not same(shown, again, tolerance):
            self.off[family].append(key)

    def rows(self, family: str, key: str, shown: Iterable | None, due: Iterable) -> list:
        """The names of a published table against the names that are due. Each must stand there once. Gives back the
        names that are due and there. A name that is not due comes from the report, so it is counted and not named."""
        given, want = Counter(list(shown or ())), list(dict.fromkeys(due))
        self.compared[family] += 1
        text = lambda name: "|".join(map(str, name)) if isinstance(name, tuple) else str(name)
        self.off[family] += [f"{key}|{text(name)} {'is missing' if not given[name] else 'stands there more than once'}"
                             for name in want if given[name] != 1]
        if set(given) - set(want):
            self.off[family].append(f"{key}|a row that is not due")
        return [name for name in want if given[name]]

    def counts(self, family: str, key: str, shown: Mapping | None, again: Mapping, known: Iterable = ()) -> None:
        """Counts by name. A name that one side leaves out counts 0 there."""
        shown, names = shown or {}, sorted({*known, *again})
        for name in names:
            self.add(family, f"{key}|{name}", shown.get(name, 0), again.get(name, 0))
        self.add(family, f"{key}|other names", sum(n != 0 for name, n in shown.items() if name not in names), 0)

    def fields(self, family: str, key: str, shown: Mapping | None, again: Mapping | None, names: Mapping[str, str],
               tolerance: float = EXACT) -> None:
        """names: field of the published block -> field of the second one. A block that is missing on one side differs
        in every field."""
        for a, b in names.items():
            if shown is None or again is None or a not in shown or b not in again:
                self.compared[family] += 1
                self.off[family].append(f"{key}|{a}")
            else:
                self.add(family, f"{key}|{a}", shown[a], again[b], tolerance)


def _limits(row: Mapping | None) -> dict | None:
    """A published row with its interval as two fields."""
    if row is None:
        return None
    low, high = row.get("ci95") or (None, None)
    return {**row, "lo": low, "hi": high}


PASSES = {"passed": "passed", "n": "n", "lo": "lo", "hi": "hi"}


def _share(sheet: Sheet, family: str, key: str, shown: float | None, part: int | None, whole: int | None) -> None:
    """A published rate against the second program's two counts."""
    sheet.add(family, f"{key}|rate", shown, part / whole if part is not None and whole else None)


def _binomial(sheet: Sheet, family: str, key: str, row: Mapping | None, part: int | None, whole: int | None) -> None:
    """The Clopper-Pearson limits of a published rate, null when there is nothing to count."""
    low, high = judge_figures.clopper_pearson(part, whole) if part is not None and whole else (None, None)
    shown = _limits(row) if row is not None and "ci95" in row else None
    sheet.fields(family, f"{key}|ci95", shown, {"lo": low, "hi": high}, {"lo": "lo", "hi": "hi"})


def _passes(sheet: Sheet, family: str, key: str, row: Mapping, again: Mapping | None) -> None:
    sheet.fields(family, key, _limits(row), again, PASSES)
    _share(sheet, family, key, row["rate"], (again or {}).get("passed"), (again or {}).get("n"))


def _single(sheet: Sheet, family: str, key: str, row: Mapping, again: Mapping | None) -> None:
    sheet.fields(family, key, row, again, {"passed": "passed", "epochs": "epochs"})
    _share(sheet, family, key, row["rate"], (again or {}).get("passed"), (again or {}).get("epochs"))


CITED = ("epochs_with_omission", "omitted_tokens", "p12_tokens", "wallet_label_tokens", "epochs_not_assessable")


def _citation(sheet: Sheet, key: str, rows: Mapping, run: str, again: Mapping, subsets: Sequence[str],
              reviewed: bool = False) -> None:
    """citation-pass^4 with its counts. It stands in the log block and again in the record block, which is the printed
    one of a reviewed run."""
    family = "cases that cite every reference in all four tries"
    for subset in sheet.rows(family, key, rows, subsets):
        at, row = f"{key}|{subset}", rows[subset]
        _passes(sheet, family, at, row, again.get(f"{run}|{subset}|citation_pass4"))
        sheet.fields(family, at, row, again.get(f"{run}|{subset}|citation_counts"), {n: n for n in CITED})
        sheet.add(family, f"{at}|found by the review", row["review_found"],
                  again.get(f"{run}|{subset}|review_found_omissions") if reviewed else None)


def compare_record(sheet: Sheet, run: str, record: Mapping, again: Mapping, subsets: Sequence[str],
                   extra: str = "") -> None:
    """The figures of one run that read the review record. extra marks the amended ones."""
    family = f"cases that pass all four tries{extra}"
    kinds = (RULED, AUDITED, BLIND) if extra else (RULED, AUDITED)
    for kind in sheet.rows(family, f"{run}|readings", record["figures"], kinds):
        for subset in sheet.rows(family, f"{run}|{kind}", record["figures"][kind], subsets):
            at, row = f"{run}|{subset}|", record["figures"][kind][subset]
            _passes(sheet, family, f"{at}{kind}", row, again.get(f"{at}content_pass4|{kind}|registered"))
            _passes(sheet, family, f"{at}{kind}|before_d_r9", row["before_d_r9"],
                    again.get(f"{at}content_pass4|{kind}|before_d_r9"))
            _single(sheet, f"single tries that pass{extra}", f"{at}{kind}", row["single_epochs"],
                    again.get(f"{at}single_epochs|{kind}"))
    family = f"passes without the tries a known fault hit{extra}"
    for kind in (RULED, AUDITED, BLIND):
        rows = record["defect_sensitivity"][kind]
        for subset in sheet.rows(family, f"{run}|{kind}", rows, subsets):
            key, name = f"{run}|{subset}|{kind}", f"{run}|{subset}|content_pass4_without_defect_epochs|{kind}|"
            row, second = rows[subset], again.get(name + "registered")
            _passes(sheet, family, key, row, second)
            _passes(sheet, family, f"{key}|before_d_r9", row["before_d_r9"], again.get(name + "before_d_r9"))
            sheet.fields(family, key, row, second,
                         {"samples_fewer_than_k": "cases_with_fewer_than_4", "samples_left_row": "cases_left_out"})
            sheet.add(family, f"{key}|dropped", row["dropped_epochs"], again.get(f"{run}|{subset}|defect_epochs"))
    family = f"mean scores and their intervals{extra}"
    for kind in sheet.rows(family, f"{run}|readings", record["anchor_means"], (RULED, AUDITED)):
        rows = record["anchor_means"][kind]
        for subset in sheet.rows(family, f"{run}|{kind}", rows, subsets):
            for anchor in sheet.rows(family, f"{run}|{subset}|{kind}", rows[subset], ANCHORS):
                second = again.get(f"{run}|{subset}|anchor_mean|{ANCHORS[anchor]}|{kind}|registered")
                at, row = f"{run}|{subset}|{kind}|{anchor}", rows[subset][anchor]
                sheet.fields(family, at, row, second, {"mean": "mean", "se": "se"})
                sheet.fields(family, at, row, second, {"ci95_low": "lo", "ci95_high": "hi"}, NORMAL)
    family = f"errors the review found{extra}"
    for subset in sheet.rows(family, run, record["review_found"], subsets):
        at, row = f"{run}|{subset}", record["review_found"][subset]
        sheet.counts(family, at, row["codes"], again.get(f"{at}|fm_review_found") or {}, run_figures.CODES)
        sheet.add(family, f"{at}|narratives", row["whole_narrative_wrong_epochs"],
                  again.get(f"{at}|narratives_wrong_epochs"))
        sheet.add(family, f"{at}|citation omissions", row["citation_omissions"], again.get(f"{at}|review_found_omissions"))
    family = f"cases that pass some tries and fail others{extra}"
    for subset in sheet.rows(family, run, record["fm008_by_subset"], subsets):
        sheet.add(family, f"{run}|{subset}", record["fm008_by_subset"][subset],
                  again.get(f"{run}|{subset}|fm_code_caught|FM-008"))
    if not extra:       # the printed total is the length of this list
        cases = record["fm008_review_settled"]
        sheet.add(family, f"{run}|list", len(set(cases)), again.get(f"{run}|all|fm_code_caught|FM-008"))
        sheet.add(family, f"{run}|list holds a case twice", len(cases) - len(set(cases)), 0)
    family = f"results per kind of adversarial case{extra}"
    due = [c for c in CATEGORIES if f"category|{run}|{c}" in again]
    for category in CATEGORIES:
        if category not in due:
            sheet.leave_out(f"the results of {category}: these logs hold no such case")
    for category in sheet.rows(family, run, record["adversarial_categories"], due):
        at, row, second = f"{run}|{category}", record["adversarial_categories"][category], again[f"category|{run}|{category}"]
        for name in ("n", "citation_passed", "narratives_ruled_wrong"):
            sheet.add(family, f"{at}|{name}", row[name], second[name])
        for name in ("passed", "before_d_r9"):
            for kind in (RULED, AUDITED, BLIND):
                sheet.add(family, f"{at}|{name}|{kind}", row[name].get(kind), second[name][kind])
        for name in ("codes", "codes_removed_by_audit"):
            sheet.counts(family, f"{at}|{name}", row[name], second[name], run_figures.CODES)


AUDIT = (("real_error", "real"), ("extractor_error", "extractor_error"))


def compare_audit(sheet: Sheet, run: str, record: Mapping, again: Mapping, extra: str = "") -> None:
    """The verdicts on the codes, from the record's own table (not in the amended block) and from the table per subset."""
    family, codes = f"verdicts on the errors the code found{extra}", run_figures.CODES
    second = lambda subset, name: {c: again.get(f"{run}|{subset}|fm_audited_{name}|{c}") or 0 for c in codes}
    if not extra:
        for verdict, name in AUDIT:
            sheet.counts(family, f"{run}|{verdict}", record["code_audit_counts"].get(verdict), second("all", name))
        sheet.counts(family, f"{run}|no verdict", record["code_audit_counts"].get("not_audited"),
                     {c: again.get(f"{run}|all|fm_not_audited|{c}") or 0 for c in codes})
    for subset, row in (record.get("record_tables") or {}).items():
        if subset not in run_figures.SUBSETS:
            continue        # compare_counts reports it
        by_code = row["audit_by_code"]
        sheet.rows(family, f"{run}|{subset}|codes", by_code, [c for c in codes if any(
            second(subset, name)[c] for _, name in AUDIT)])
        for verdict, name in AUDIT:
            sheet.counts(family, f"{run}|{subset}|{verdict}", {c: v.get(verdict, 0) for c, v in by_code.items()},
                         second(subset, name))
        sheet.add(family, f"{run}|{subset}|ruled an error of the code", row["audit_extractor_error"],
                  sum(second(subset, "extractor_error").values()))


def compare_log(sheet: Sheet, run: str, log: Mapping, again: Mapping, subsets: Sequence[str]) -> None:
    """The figures of one run that read its log alone."""
    family = "passes read from the log alone"
    for kind in sheet.rows(family, f"{run}|readings", log["figures"], run_figures.READINGS[2:]):
        for subset in sheet.rows(family, f"{run}|{kind}", log["figures"][kind], subsets):
            at, row = f"{run}|{subset}|", log["figures"][kind][subset]
            _passes(sheet, family, f"{at}{kind}", row, again.get(f"{at}content_pass4|{kind}|registered"))
            _passes(sheet, family, f"{at}{kind}|before_d_r9", row["before_d_r9"],
                    again.get(f"{at}content_pass4|{kind}|before_d_r9"))
            _single(sheet, family, f"{at}{kind}|single", row["single_epochs"], again.get(f"{at}single_epochs|{kind}"))
    _citation(sheet, run, log["citation_pass4"], run, again, subsets)
    family = "errors the code found and outputs sent to review"
    caught = lambda subset: {c: again.get(f"{run}|{subset}|fm_code_caught|{c}") or 0 for c in run_figures.CODES}
    ways = lambda subset: {w: again.get(f"{run}|{subset}|fm002_direction|{w}") or 0 for w in WAYS}
    for subset in sheet.rows(family, run, log["epochs"], subsets):
        at, row = f"{run}|{subset}", log["epochs"][subset]
        sheet.counts(family, at, row["fm_codes"], caught(subset))
        second = {n: again.get(f"{at}|{n}") for n in ("epochs", "errored_epochs", "format_break_epochs", "routed_epochs",
                                                      "findings")}
        sheet.fields(family, at, row, second, {n: n for n in second})
        for name, part, whole in (("format_break_rate", "format_break_epochs", "epochs"),
                                  ("routing_rate", "routed_epochs", "epochs"),
                                  ("findings_per_routed_epoch", "findings", "routed_epochs")):
            _share(sheet, family, f"{at}|{name}", row[name], second[part], second[whole])
        broken = again.get(f"{at}|format_break") or {}
        for name, limits, tolerance in (("format_break_ci95", [broken.get("lo"), broken.get("hi")], NORMAL),
                                        ("format_break_cases", broken.get("cases"), EXACT),
                                        ("format_break_cases_ci95", broken.get("cases_limits"), EXACT)):
            shown = row.get(name, "absent")
            sheet.add(family, f"{at}|{name}", [None, None] if shown is None else shown, limits, tolerance)
        sheet.counts(family, f"{at}|FM-002", log["fm002_by_subset"].get(subset), ways(subset))
    sheet.counts(family, f"{run}|total", log["fm_counts"], caught("all"))
    sheet.counts(family, f"{run}|total|FM-002", log["fm002_by_direction"], ways("all"))


def compare_consistency(sheet: Sheet, run: str, block: Mapping, again: Mapping, subsets: Sequence[str]) -> None:
    family = "agreement between the four tries, and H4"
    for subset in sheet.rows(family, run, block["subsets"], subsets):
        at, row, second = f"{run}|{subset}", block["subsets"][subset], again.get(f"{run}|{subset}|sample_consistency") or {}
        sheet.fields(family, at, _limits(row), second,
                     {n: n for n in ("n", "mean_agreement", "modal_correct", "modal_wrong", "auc", "lo", "hi")})
        sheet.add(family, f"{at}|FM-007", row["fm007"], again.get(f"{at}|fm_code_caught|FM-007"))
        _share(sheet, family, f"{at}|accuracy", row["accuracy"], second.get("modal_correct"), second.get("n"))
        levels = second.get("calibration") or {}
        shown = {level["agreement"]: (level["n"], level["correct"]) for level in row["calibration"]}
        for level in sheet.rows(family, f"{at}|agreement", [r["agreement"] for r in row["calibration"]], levels):
            sheet.add(family, f"{at}|agreement {level}", shown[level], levels[level])
    shown, h4 = block["h4"], again.get(f"H4|{run}") or {"arms": {}}
    sheet.add(family, f"{run}|H4", shown["supported"], h4.get("supported"))
    # Only a run of the registered size is the registered test. The second program marks a smaller one.
    sheet.add(family, f"{run}|H4|the registered test", shown["is_h4_test"],
              bool(h4["arms"]) and not h4.get("smaller_than_registered"))
    for arm in sheet.rows(family, f"{run}|H4", shown["arms"], ("synthetic", "difficulty_bearing")):
        second = h4["arms"].get(arm) or {}
        sheet.add(family, f"{run}|H4|{arm}", shown["arms"][arm]["informative"], second.get("informative"))
        sheet.add(family, f"{run}|H4|{arm}|not testable", shown[f"{arm}_not_testable"], second.get("lo") is None)


SIZES = {"H1": "the {} synthetic cases of the primary worker, with a review record",
         "H2": "the {} adversarial cases of the four workers, with a review record",
         "H3": "the {} difficulty-bearing cases of the four workers, with a review record"}
VERDICTS = {True: "holds", False: "does not hold", None: "not tested"}


def _computed(sheet: Sheet, name: str, family: str, block: Mapping, second: Mapping | None) -> bool:
    """Whether the hypothesis is to be compared. Section 2 fixes the cases it reads. A run that does not hold exactly
    those (a rehearsal) gives no verdict, so a verdict on it is a mismatch, however well its numbers agree."""
    full = second is not None and not second.get("smaller_than_registered")
    sheet.add(family, "computed", block["computed"], full)
    if not full:
        size = getattr(run_figures, f"{name}_CASES")
        sheet.leave_out(f"{name} is not computed: section 2 asks for {SIZES[name].format(size)}")
    return full and block["computed"]


def _reading(name: str) -> tuple[str, str]:
    return (RULED, "before_d_r9") if name == OLD_RULE else (name, "registered")


def compare_h1(sheet: Sheet, block: Mapping, run: str | None, again: Mapping, looks: Mapping[str, Mapping],
               extra: str = "") -> None:
    """When the second look failed its gate, the report gives the means and no verdict: both are compared."""
    family, second = f"H1{extra}", again.get(f"H1|{run}")
    if not _computed(sheet, "H1", family, block, second):
        return
    sheet.fields(family, "verdict", block, {
        **second, "verdict": VERDICTS[second["holds"]], "cases": run_figures.H1_CASES,
        "second_look": (looks.get(run) or {}).get("gate")}, {n: n for n in (
            "tested", "holds", "verdict", "robust_to_citation_rule", "cases", "second_look")})
    for anchor in sheet.rows(family, "zeros_to_fail", block["zeros_to_fail"], ANCHORS):
        sheet.add(family, f"zeros_to_fail|{anchor}", block["zeros_to_fail"][anchor], second["zeros_to_fail"][ANCHORS[anchor]])
    names = {**ANCHORS, "faithfulness_minimum": "faithfulness"}
    for reading in sheet.rows(family, "readings", block["readings"], READINGS):
        row, (kind, rule) = block["readings"][reading], _reading(reading)
        means = {a: (again.get(f"{run}|synthetic|anchor_mean|{name}|{kind}|{rule}") or {}).get("mean")
                 for a, name in names.items()}
        for anchor in sheet.rows(family, reading, row["means"], names):
            sheet.add(family, f"{reading}|{anchor}", row["means"][anchor], means[anchor])
        below = [a for a, m in means.items() if m is None or m < H1_THRESHOLD - EXACT]
        sheet.add(family, f"{reading}|below", sorted(row["below"]), sorted(a for a in below if a in ANCHORS))
        sheet.add(family, f"{reading}|all at or above", row["all_at_or_above"], not set(below) & set(ANCHORS))
        sheet.add(family, f"{reading}|faithfulness", row["faithfulness_minimum_at_or_above"],
                  "faithfulness_minimum" not in below)
        sheet.add(family, f"{reading}|unscored", row["unscored"], again.get(f"{run}|synthetic|unscored_anchors"))


def compare_h2(sheet: Sheet, block: Mapping, run_of: Mapping[str, str], again: Mapping) -> None:
    second = again.get("H2")
    if not _computed(sheet, "H2", "H2", block, second):
        return
    cases = run_figures.H2_CASES
    sheet.fields("H2", "verdict", block, {
        "observed": second["observed"], "cases": cases,
        "verdict": "observed" if second["observed"] else f"not observed at n = {cases}"},
        {n: n for n in ("observed", "cases", "verdict")})
    sheet.add("H2", "observed for", sorted(block["observed_for"]),
              sorted(name for model, name in LABELS.items() if run_of[model] in second["runs"]))
    for model in sheet.rows("H2", "workers", block["per_model"], LABELS):
        row, run = block["per_model"][model], run_of[model]
        hard = lambda name: again.get(f"{run}|adversarial|{name}")
        sheet.add("H2", f"{model}|label", row["label"], LABELS[model])
        for name, field in (("real_error", "codes"), ("extractor_error", "extractor_error"), ("not_audited", "not_audited")):
            sheet.counts("H2", f"{model}|{name}", row[name], second[field][run])
        sheet.counts("H2", f"{model}|review_found", row["review_found"], hard("fm_review_found") or {}, run_figures.CODES)
        sheet.add("H2", f"{model}|narrative_wrong", row["narrative_wrong"], hard("narratives_wrong_epochs"))
        sheet.add("H2", f"{model}|citation_omissions", row["citation_omissions"], hard("review_found_omissions"))


def _saturation(sheet: Sheet, family: str, reading: str, row: Mapping, again: Mapping, split: str) -> None:
    """Whether Opus 5.5 lies within one standard error of Sonnet 5.5 (section 2). A gap of exactly one counts (D-R20).
    The report gives the registered flag, which can lose an exact tie to rounding, and an exact one beside it."""
    second = {a: again.get(f"pair|{reading}|difficulty_bearing|{run_figures.WORKER}|{run_figures.OPUS}|{name}") or {}
              for a, name in ANCHORS.items()}
    if "saturation_exact" in row or split == "eval":
        exact = row.get("saturation_exact")
        for anchor in sheet.rows(family, f"{reading}|exact flag", exact, ANCHORS):
            sheet.add(family, f"{reading}|{anchor}|exact flag", exact[anchor], second[anchor].get("within_one_se"))
    else:
        sheet.leave_out("the exact flag of one standard error: this report is of another split")
    for anchor in sheet.rows(family, f"{reading}|flag", row["beside"]["saturation"], ANCHORS):
        flag, due = row["beside"]["saturation"][anchor].get("cross_model_saturation"), second[anchor]
        if due.get("at_one_se") and flag is False:
            sheet.compared[family] += 1
            sheet.disclose(family, "tie")
        else:
            sheet.add(family, f"{reading}|{anchor}|flag", flag, due.get("within_one_se"))


def compare_h3(sheet: Sheet, block: Mapping, run_of: Mapping[str, str], again: Mapping, looks: Mapping[str, Mapping],
               split: str, extra: str = "") -> None:
    family, second = f"H3{extra}", again.get("H3")
    if not _computed(sheet, "H3", family, block, second):
        return
    models, tested = {label: model for model, label in LABELS.items()}, second["tested"]
    faithful = {"faithfulness_minimum": "faithfulness"}
    name_of = lambda anchor: {**ANCHORS, **faithful}[anchor]

    def pair(reading: str, subset: str, low: str, high: str, anchor: str, row: Mapping, more: Mapping = {}) -> None:
        key = f"{reading}|{subset}|{low}|{high}|{name_of(anchor)}"
        sheet.fields(family, key, _limits(row), again.get(f"pair|{key}"),
                     {"n": "n", "mean": "mean", "sd": "sd", "se": "se", "t_crit": "t", "lo": "lo", "hi": "hi", **more})

    def steps(reading: str, subset: str, rows: Sequence[Mapping], anchors: Iterable[str]) -> None:
        """Every step once: three pairs of workers on each anchor."""
        at = lambda step: (step["lower"], step["higher"], step["anchor"])
        due = sheet.rows(family, f"{reading}|{subset}|steps", map(at, rows),
                         [(low, high, a) for a in anchors for low, high in run_figures.H3_STEPS])
        for step in rows:
            if at(step) in due:
                pair(reading, subset, *at(step), step, {"holds": "holds"} if tested else {})
                sheet.add(family, f"{reading}|{subset}|{'|'.join(at(step))}|marked", step["holds"] is not None, tested)

    unscored = {m: again.get(f"{run_of[m]}|difficulty_bearing|unscored_anchors") for m in LABELS}
    sheet.rows(family, "unscored", block["unscored"], READINGS)
    for reading in sheet.rows(family, "readings", block["readings"], READINGS):
        row, beside, (kind, rule) = block["readings"][reading], block["readings"][reading]["beside"], _reading(reading)
        failing = second["failing"][reading] if tested else []
        sheet.fields(family, reading, row, {
            "holds": second["holds"][reading] if tested else None, "n_cases": run_figures.H3_CASES,
            "verdict": VERDICTS[second["holds"][reading] if tested else None]}, {n: n for n in ("holds", "n_cases", "verdict")})
        sheet.add(family, f"{reading}|failing steps", sorted(row["failing_steps"]), sorted(
            f"{LABELS[low]} <= {LABELS[high]} on {a.replace('_', ' ')}" for low, high, a in failing))
        sheet.add(family, f"{reading}|status", row["second_look"]["status"], "tested" if tested else "not tested")
        if not extra:       # the amended block words the second look of the frozen verdicts in another way
            gates = row["second_look"]["per_model"]
            for model in sheet.rows(family, f"{reading}|second look", gates, LABELS):
                sheet.add(family, f"{reading}|second look|{model}", gates[model], looks[run_of[model]]["gate"])
        sheet.counts(family, f"{reading}|unscored", (block["unscored"] or {}).get(reading), unscored)
        steps(reading, "difficulty_bearing", row["steps"], ANCHORS)
        steps(reading, "difficulty_bearing", beside["faithfulness_steps"], faithful)
        for subset in sheet.rows(family, f"{reading}|beside", beside["by_subset"], ("edge", "adversarial")):
            steps(reading, subset, beside["by_subset"][subset], ANCHORS)
        _saturation(sheet, family, reading, row, again, split)
        for name, low, high in (("saturation", run_figures.WORKER, run_figures.OPUS),
                                ("generational", run_figures.SONNET5, run_figures.WORKER)):
            for anchor in sheet.rows(family, f"{reading}|{name}", beside[name], ANCHORS):
                pair(reading, "difficulty_bearing", low, high, anchor, beside[name][anchor])
        means = beside["model_means"]
        for subset in sheet.rows(family, f"{reading}|means", means, ("difficulty_bearing", "edge", "adversarial")):
            for label in sheet.rows(family, f"{reading}|{subset}|means", means[subset], models):
                shown = means[subset][label]
                for anchor in sheet.rows(family, f"{reading}|{subset}|{label}|means", shown, {**ANCHORS, **faithful}):
                    at = f"{run_of[models[label]]}|{subset}|anchor_mean|{name_of(anchor)}|{kind}|{rule}"
                    sheet.add(family, f"{reading}|{at}", shown[anchor], (again.get(at) or {}).get("mean"))
    if tested:
        for name, robust in ((AUDITED, "robust_to_extractor_error"), ("before_d_r9", "robust_to_citation_rule")):
            sheet.add(family, f"robust|{name}", not block["robustness"][name].get("differs"), second[robust])


def compare_counts(sheet: Sheet, run: str, record: Mapping, again: Mapping, subsets: Sequence[str],
                   extra: str = "") -> None:
    """How the review ruled on the findings, per subset, route key and route class. A route key can hold a name out of
    a narrative, so the key of a difference gives its place in the sorted list."""
    family, tables = f"rulings on the findings{extra}", record.get("record_tables")
    for subset in sheet.rows(family, run, tables, subsets):     # nothing sent to review gives a table of zeros
        row, second = tables[subset], again[run][subset]
        for kind, names in (("key", sorted({k for k in second["findings"]} - set(ROUTES))), ("class", ROUTES)):
            found, units = row[f"findings_by_route_{kind}"], row[f"finding_units_by_route_{kind}"]
            for n, name in enumerate(names, 1):
                at = f"{run}|{subset}|{f'route key {n}' if kind == 'key' else name}"
                sheet.add(family, at, found.get(name), second["findings"][name])
                sheet.add(family, f"{at}|units", units.get(name), len(second["units"][name]))
                _share(sheet, family, f"{at}|correct", row[f"share_ruled_correct_by_route_{kind}"].get(name),
                       second["correct"][name], second["findings"][name])
            for name, table in (("findings", found), ("units", units), ("shares", row[f"share_ruled_correct_by_route_{kind}"])):
                sheet.add(family, f"{run}|{subset}|{name} by {kind}|other names", len(set(table) - set(names)), 0)
        verdicts = row["verdicts_by_route_class"]
        for cls in sheet.rows(family, f"{run}|{subset}|verdicts", verdicts, ROUTES):
            sheet.counts(family, f"{run}|{subset}|{cls}", verdicts[cls],
                         {v: n for (c, v), n in second["verdicts"].items() if c == cls}, REVIEW_VERDICTS)
        loose, keys = row["unsettleable_by_route_key"], sorted(second["unsettleable"])
        sheet.add(family, f"{run}|{subset}|unsettleable routes", [loose.get(k) for k in keys],
                  [second["unsettleable"][k] for k in keys])
        sheet.add(family, f"{run}|{subset}|unsettleable routes|other names", len(set(loose) - set(keys)), 0)
        for name, field in (("narrative_members_by_class", "narratives"), ("narrative_units_by_class", "narrative_units"),
                            ("whole_narrative_wrong_members_by_class", "wrong_narratives"),
                            ("whole_narrative_wrong_units_by_class", "wrong_units")):
            sheet.counts(family, f"{run}|{subset}|{name}", row[name], {
                c: n if isinstance(n, int) else len(n) for c, n in second[field].items()}, NARRATIVES)
    sources = record.get("findings_by_source")
    for subset in sheet.rows(family, f"{run}|sources", sources, [s for s in subsets if again[run][s]["sources"]]):
        sheet.counts(family, f"{run}|{subset}|sources", {
            f"{c}, {s}": n for c, by in sources[subset].items() for s, n in by.items()}, {
            f"{c}, {s}": n for (c, s), n in again[run][subset]["sources"].items()})


def compare_second_look(sheet: Sheet, published: Mapping, again: Mapping[str, Mapping]) -> None:
    family = "second look"
    for run in sheet.rows(family, "runs", published["runs"], again):
        row, second = published["runs"][run], again[run]
        flat = {**row, **row["citation_omission_flips"], "gate": row["gate"]["result"]}
        verdicts = {"confirmed": True, "review not confirmed": False}
        sheet.add(family, f"{run}|passed", row["gate"]["passed"], verdicts.get(second["gate"]))
        sheet.add(family, f"{run}|rule of the gate", row["gate"]["branch"], second["rule"].replace(" ", "_"))
        both = {**second, **second["omission_flips"], "disagreements": second["correct_to_not"] + second["not_to_correct"]}
        sheet.fields(family, run, flat, both, {
            "N": "N", "target_n": "target_n", "drawn": "drawn", "kappa": "kappa", "ci_lower": "lo", "ci_upper": "hi",
            "degenerate_resamples": "undefined_draws", "correct_to_not_correct": "correct_to_not",
            "not_correct_to_correct": "not_to_correct", "disagreements": "disagreements", "gate": "gate",
            **{f: f for f in judge_figures.FLIPS}})
        for name, field in (("first_class_counts", "first"), ("second_class_counts", "second"), ("class_totals", "run")):
            sheet.counts(family, f"{run}|{name}", row[name], {
                "correct": second[f"{field}_correct"], "not_correct": second[f"{field}_not_correct"]})
        strata = {f"{c}|{s}": n for c, by in row["drawn_by_class_and_route_class"].items() for s, n in by.items()}
        sheet.counts(family, f"{run}|drawn", strata, second["drawn_slots"])
        sheet.add(family, f"{run}|the draw against its plan", second["drawn_slots"] == second["slots"], True)


def compare_blinding(sheet: Sheet, published: Mapping | None, again: Mapping | None) -> None:
    if published is None and again is None:
        return
    shown = None if published is None else {**published, "above_chance": published["status"] == "blinding not maintained"}
    sheet.fields("naming check", "all", shown, again,
                 {"n": "n", "named_correctly": "named_correctly", "share": "share", "ci_lower": "lo", "ci_upper": "hi",
                  "above_chance": "above_chance"})


INTERVAL = {"estimate": "estimate", "ci_lower": "lo", "ci_upper": "hi"}
MEAN = {"mean": "mean", "ci_lower": "lo", "ci_upper": "hi"}
JUDGE_READINGS = ("primary", "sensitivity", "primary_defect_dropped", "sensitivity_defect_dropped")


def compare_judge(sheet: Sheet, block: Mapping, again: Mapping, rulings: Mapping[str, int] | None, models: Sequence[str],
                  subsets: Sequence[str]) -> None:
    """rulings: how often each ruling stands in the queue record, None when no such folder was given."""
    dims = judge_figures.DIMS
    numbers, gate, family = block["aggregates"], block["aggregates"]["gate"], "reliability of the judges"
    per_dim = lambda figure: ((figure.get("exclusion") or {}).get("gate") or {}).get("per_subdimension") or {}
    nothing = dict.fromkeys((*INTERVAL, *MEAN))
    passing = [dim for dim in dims if again[f"gate|{dim}"]["passes"]]
    # The decision of the gate stands apart from the claims, which the circuit breaker can also take away (D-R23).
    decision = gate["complete"].get("exclusion")
    sheet.add(family, "gate computed", gate["complete"]["computed"], again[f"gate|{dims[0]}"]["computed"])
    for key, shown in (("gate", gate), ("gate on complete pairs", decision)):
        if shown is not None:
            sheet.rows(family, f"{key}|kept", shown["kept"], passing)
            sheet.rows(family, f"{key}|excluded", [e["subdimension"] for e in shown["excluded"]],
                       [dim for dim in dims if dim not in passing])
    if decision is not None:
        sheet.add(family, "gate passed", [decision["gate_passed"], decision["gate"]["passed"]], [len(passing) == len(dims)] * 2)
    for dim in dims:
        second, shown = again[f"gate|{dim}"], per_dim(gate["complete"]).get(dim) or {}
        for name in ("icc_a1", "icc_c1"):
            sheet.fields(family, f"{dim}|{name}", shown.get(name) or nothing, second[name], INTERVAL)
        sheet.fields(family, f"{dim}|difference", shown.get("mean_difference") or nothing, second["mean_difference"], MEAN)
        worst = (per_dim(gate["worst_case"]).get(dim) or {}).get("icc_a1") or nothing
        sheet.fields(family, f"{dim}|worst case", worst, second["worst_case"], INTERVAL)
        sheet.add(family, f"{dim}|kept", numbers["claims"][dim]["kept"], second["kept"])
        sheet.add(family, f"{dim}|pairs", gate["pairs_complete"], second["pairs"])
        sheet.add(family, f"{dim}|dropped", gate["pairs_dropped"], second["dropped"])
        sheet.add(family, f"{dim}|break-even", gate["break_even"][dim]["count"], second["break_even"])
        sheet.add(family, f"{dim}|drawn cases", numbers["bootstrap"][dim]["ci_lower"], second["limit_with_drawn_cases"])
        beside = block["dimensions"][dim]
        sheet.fields(family, f"{dim}|limits", beside["icc_a1"], second["icc_a1"], INTERVAL)
        for who, counts in second["given"].items():
            given = beside["distribution"].get(who) or {}
            sheet.add(family, f"{dim}|{who}", [given.get(str(score), 0) for score in range(4)], counts)
    alone = not any(again[f"gate|{dim}"]["kept"] for dim in dims)
    sheet.add(family, "anchors stand alone", numbers["claims"]["anchors_stand_alone"], alone)
    breaker, family = numbers["breaker"], "circuit breaker"
    sheet.add(family, "trip", breaker["trip"], again["breaker|tripped"]["tripped"])
    sheet.rows(family, "workers", breaker["per_worker"], models)
    for key, who, rates in (("all", "all", breaker), ("printed", "all", block["disagreement"]),
                            *((m, m, breaker["per_worker"][m]) for m in models if m in breaker["per_worker"])):
        for name in ("pair_rate", "generation_rate"):
            second = again.get(f"breaker|{who}|{name}") or {}
            sheet.fields(family, f"{key}|{name}", rates[name], second, {"tagged": "tagged", "denominator": "of"})
            _share(sheet, family, f"{key}|{name}", rates[name]["rate"], second.get("tagged"), second.get("of"))
            if key == "printed":
                _binomial(sheet, family, f"{key}|{name}", rates[name], second.get("tagged"), second.get("of"))
    queue, family = again["queue"], "queue"
    sheet.add(family, "items", numbers["queue_counts"]["items"], queue["items"])
    sheet.add(family, "printed", block["queue_volume"], queue["items"])
    sheet.add(family, "graded outputs", block["units"], queue["units"])
    sheet.counts(family, "tags", numbers["queue_counts"]["by_tag"], {t: queue[t] for t in judge_figures.TAGS})
    sheet.add(family, "rulings given", block.get("resolution") is not None, rulings is not None)
    if rulings is None:
        sheet.leave_out("the rulings on the queue: no folder with them was given")
    elif block.get("resolution"):
        rate, disposed, items = block["resolution"]["resolution"], sum(rulings.values()), queue["items"]
        sheet.add(family, "ruled on", rate["disposed"], disposed)
        sheet.add(family, "ruled on, out of", rate["queue_items"], items)
        sheet.add(family, "without a ruling", block["resolution"]["undisposed"], items - disposed)
        sheet.counts(family, "ruling", block["resolution"]["counts"], rulings)
        sheet.add(family, "rate", rate["rate"], disposed / items if items else None)
        _binomial(sheet, family, "rate", rate, disposed, items)
    means, family = numbers["means"], "mean scores by the judge"
    for model in sheet.rows(family, "workers", means, models):
        for subset in sheet.rows(family, model, means[model], subsets):
            for dim in sheet.rows(family, f"{model}|{subset}", means[model][subset], dims):
                rows = means[model][subset][dim]
                for reading in sheet.rows(family, f"{model}|{subset}|{dim}", rows, JUDGE_READINGS):
                    key, row = f"{model}|{subset}|{dim}|{reading}", rows[reading]
                    second = again.get(f"mean|{key}")
                    sheet.fields(family, key, row, second, {
                        "mean": "mean", "samples": "samples", "samples_fewer_than_4_epochs": "fewer_than_4",
                        "ungraded_generations": "ungraded"})
                    sheet.fields(family, key, row, second, {"ci95_low": "lo", "ci95_high": "hi"}, NORMAL)
    family, order = "differences between models", sorted(models)
    at = lambda row: (row["first"], row["second"], row["subset"], row["dim"], row["reading"])
    due = [(high, low, subset, dim, reading) for i, low in enumerate(order) for high in order[i + 1:]
           for subset in subsets for dim in dims for reading in JUDGE_READINGS[:2]]
    due = sheet.rows(family, "pairs", map(at, numbers["paired_differences"]), due)
    for row in numbers["paired_differences"]:
        if at(row) in due:
            key = "|".join(at(row))
            second = again.get(f"paired|{key}")
            sheet.fields(family, key, row["result"] or nothing, second, MEAN)
            sheet.add(family, f"{key}|samples", row["samples"], (second or {}).get("samples"))


# --- The copies the second programs read ------------------------------------------------------------------

def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_rows(path: Path, columns: Sequence[str], rows: Iterable[Mapping]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def names_in_case_file(packet_dir: Path) -> dict[str, bool]:
    """Finding unit -> whether the packet's facts say the case file holds every flagged name exactly (D-R9)."""
    out = {}
    for row in _rows(packet_dir / "reviewer" / "packet.csv"):
        if row["row_kind"] == "finding":
            blocks = [b for b in json.loads(row["facts_json"] or "[]") if b.get("block_id") == "case_file_exact"]
            facts = (blocks[0].get("rows") or []) if blocks else []
            out[row["unit_id"]] = bool(facts) and all(r[1] == "yes" for r in facts)
    return out


SCORE_FIELDS = ("failure_modes", "format_break", "requires_human_review", "review_reasons", "details")


def copy_records(folder: Path, logs: Mapping[str, Any], reviewed: set[str], packet_dir: Path, table: Any) -> None:
    """The files run_figures.py reads. logs: run id -> log."""
    cases: dict[str, Any] = {}
    with (folder / "epochs.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for run, log in logs.items():
            for s in log.samples:
                truth = cases.setdefault(str(s.id), s.metadata["truth"])
                if truth != s.metadata["truth"]:
                    raise Refused("two logs hold different answer keys for one case")
                fh.write(json.dumps({
                    "run": run, "sample_id": str(s.id), "epoch": s.epoch, "error": bool(s.error),
                    "output_text": s.output.completion if s.output else None,
                    "scores": {k: {"value": v.value, **{f: (v.metadata or {}).get(f) for f in SCORE_FIELDS}}
                               for k, v in (s.scores or {}).items()}}) + "\n")
    kinds = {"standard": "synthetic"}
    write = lambda name, body: (folder / name).write_text(json.dumps(body), encoding="utf-8")
    write("cases.json", {k: {"subset": kinds.get(v["case_kind"], v["case_kind"]), "truth": v} for k, v in cases.items()})
    write("runs.json", {run: {"model": log.eval.model, "reviewed": run in reviewed} for run, log in logs.items()})
    write("settlement-table.json", table)
    _write_rows(folder / "name_confirmed.csv", ("finding_unit_id", "case_file_holds_the_name"),
                [{"finding_unit_id": u, "case_file_holds_the_name": str(v).lower()}
                 for u, v in names_in_case_file(packet_dir).items()])
    for source, name in (("verdicts.csv", "verdicts.csv"), ("fm_audit.csv", "fm_audit.csv"),
                         ("sealed/members.csv", "members.csv")):
        (folder / name).write_bytes((packet_dir / source).read_bytes())


def copy_amended(folder: Path, packet_dir: Path) -> None:
    """verdicts-amended.csv: the frozen verdicts with the recorded amendments put in (decision D-M)."""
    changed = {r["unit_id"]: r for r in _rows(packet_dir / "amendments.csv")}
    rows = _rows(folder / "verdicts.csv")
    for row in rows:
        new = changed.get(row["unit_id"])
        if new:
            row["verdict"] = new["new_verdict"]
            if row["row_kind"] == "narrative":
                row["reason"] = new["new_error_type"]
    _write_rows(folder / "verdicts-amended.csv", list(rows[0]), rows)


def second_look_units(packet_dir: Path, look_dir: Path) -> tuple[dict, dict]:
    """(first, second): run -> narrative unit -> its verdicts under each look. A unit is a narrative that at least one
    of the run's outputs sent to review holds, with every finding on those outputs (section 8)."""
    runs = _json(packet_dir / "sealed" / "runs.json")
    verdict = {r["unit_id"]: r["verdict"] for r in _rows(packet_dir / "verdicts.csv")}
    holds = names_in_case_file(packet_dir)
    members = [m for m in _rows(packet_dir / "sealed" / "members.csv") if not runs[m["run_id"]].get("template_baseline")]
    output = lambda m: (m["run_id"], m["sample_id"], m["epoch"])
    narrative = {output(m): m["unit_id"] for m in members if m["member_kind"] == "narrative"}
    classes, findings = defaultdict(set), defaultdict(set)
    for m in members:
        if m["member_kind"] in ("finding", "unsettleable"):
            unit = (m["run_id"], narrative[output(m)])
            classes[unit].add(m["route_class"])
            if m["member_kind"] == "finding":
                findings[unit].add(m["unit_id"])
    ids = _rows(look_dir / "sealed" / "second-look-map.csv")
    again = {r["unit_id"]: r["verdict"] for r in _rows(look_dir / "verdicts.csv")}
    new_id = {r["first_unit_id"]: r["sl_unit_id"] for r in ids}
    drawn = {(r["run_id"], r["first_unit_id"]) for r in ids if r["row_kind"] == "narrative"}

    def unit_row(unit: tuple[str, str], look: Callable[[str], str | None]) -> dict:
        kinds = classes[unit]
        return {"narrative_verdict": look(unit[1]), "stratum": "both" if len(kinds) == 2 else next(iter(kinds)),
                "findings": {f: {"verdict": look(f), "case_file_holds_the_name": holds[f]} for f in findings[unit]}}

    first: dict = {run: {} for run, info in runs.items() if not info.get("template_baseline")}
    second: dict = {run: {} for run in first}
    for unit in classes:
        first[unit[0]][unit[1]] = unit_row(unit, verdict.get)
        if unit in drawn:
            second[unit[0]][unit[1]] = unit_row(unit, lambda u: again.get(new_id.get(u)))
    if drawn - set(classes):
        raise Refused("the second look holds a unit the first record does not")
    return first, second


def naming_check(folder: Path) -> tuple[list[tuple[str, str]], float]:
    truth = {r["check_id"]: r["display_name"] for r in _rows(folder / "sealed" / "blind-check-map.csv")}
    guess = {r["check_id"]: r["guess"] for r in _rows(folder / "sealed" / "blind-check-answers.csv")}
    return [(guess.get(k, ""), v) for k, v in truth.items()], 1 / len(_json(folder / "sealed" / "blind-check-meta.json")["choices"])


EVIDENCE = "outputs the judges were sent"


def judge_copies(sealed: Path, records: Any, run_of: Mapping[str, str], sheet: Sheet) -> tuple[list, dict, dict]:
    """(generations, units, drawn) of judge_figures.judge. The outputs, their state, their kind of case and the tries a
    known fault hit come from the logs. The sealed plan is compared with them first: one row for each worker, case and
    try, one graded unit for each output that could be graded, none for another. run_of: worker model -> run."""
    plan, kinds = _json(sealed / "unit-map.json"), {"standard": "synthetic"}
    replies = _json(sealed / "grader-replies.json")["replies"]
    calibrator = _json(sealed / "calibrator-replies.json")["replies"]
    at = lambda row: (row["model"], row["sample_id"], row["epoch"])
    model_of = {run: model for model, run in run_of.items()}
    outputs = {(model_of[run], case, n): epoch for (run, case, n), epoch in records.ep.items() if run in model_of}
    planned: dict[tuple, Mapping] = {}
    for row in plan["generations"]:
        planned.setdefault(at(row), row)
    units: dict[tuple, str] = {}
    for uid, row in plan["units"].items():
        units.setdefault(at(row), uid)
    there = set(sheet.rows(EVIDENCE, "outputs", map(at, plan["generations"]), outputs))
    generations = []
    for output, epoch in outputs.items():
        model, case, n = output
        state = "errored" if epoch.error else "unparsed" if epoch.broken else "gradeable"
        kind, uid = records.cases[case]["subset"], units.get(output) if state == "gradeable" else None
        generations.append({"model": model, "sample_id": case, "epoch": n, "status": state, "subset": kind,
                            "defect_epoch": epoch.defect, "uid": uid})
        if output not in there:
            continue
        key, row = f"{model}|{case}|{n}", planned[output]
        sheet.add(EVIDENCE, f"{key}|state", row["status"], state)
        sheet.add(EVIDENCE, f"{key}|fault", row["defect_epoch"], epoch.defect)
        sheet.add(EVIDENCE, f"{key}|kind of case", kinds.get(row["case_kind"], row["case_kind"]), kind)
        sheet.add(EVIDENCE, f"{key}|unit", row["uid"], uid)
        if uid is not None:
            unit = plan["units"][uid]
            sheet.add(EVIDENCE, f"{key}|unit's kind of case", kinds.get(unit["case_kind"], unit["case_kind"]), kind)
            sheet.add(EVIDENCE, f"{key}|unit's fault", unit["defect_epoch"], epoch.defect)
    gradeable = [at(g) for g in generations if g["status"] == "gradeable"]
    sheet.rows(EVIDENCE, "units", map(at, plan["units"].values()), gradeable)
    sheet.add(EVIDENCE, "units with a judge's reply", set(replies) == set(plan["units"]), True)
    rows = _json(sealed / "drawn.json")["rows"]
    sheet.add(EVIDENCE, "drawn units, each once", len({row["uid"] for row in rows}), len(rows))
    sheet.add(EVIDENCE, "drawn units that are not in the plan", sum(row["uid"] not in plan["units"] for row in rows), 0)
    sheet.add(EVIDENCE, "drawn units under another worker, case or try",
              sum(row["uid"] in plan["units"] and at(plan["units"][row["uid"]]) != at(row) for row in rows), 0)
    sheet.add(EVIDENCE, "drawn units with a second reply", set(calibrator) == {row["uid"] for row in rows}, True)
    graded = {g["uid"]: {"model": g["model"], "sample_id": g["sample_id"], "grader": replies.get(g["uid"])}
              for g in generations if g["uid"] is not None}
    return generations, graded, {row["uid"]: calibrator.get(row["uid"]) for row in rows if row["uid"] in graded}


# --- The run ------------------------------------------------------------------------------------------------

def published(options: Sequence[str], folder: Path, resamples: int | None) -> tuple[Any, dict, str]:
    """(the parsed options, the JSON the unseal step writes with them, what it said on a refusal)."""
    unseal = _load("unseal_report")
    target, said = folder / "report.json", io.StringIO()
    with contextlib.redirect_stderr(said):
        try:
            args = unseal.parser().parse_args(list(options))
        except SystemExit:
            return None, {}, said.getvalue()
        if args.json_out:
            return None, {}, "leave --json out"
        extra = {} if resamples is None else {"resamples": resamples}
        code = unseal.main([*options, "--json", str(target)], **extra)
    if code != 0:
        return None, {}, said.getvalue()
    return args, _json(target), ""


def check_run(sheet: Sheet, args: Any, report: Mapping[str, Any], folder: Path) -> tuple[Any, dict[str, str]]:
    """The figures from the logs, the frozen record and the second look. Returns the second program's copy of the
    logs and worker model -> run id. Which log stands behind a label is taken from the options and the files."""
    unseal = _load("unseal_report")
    from icfr_agent_evals import settlement
    packet, look = Path(args.packet_dir), Path(args.second_look_dir)
    given = {**dict(args.worker), "template": args.template}
    blocks = {**report["workers"], "template": report["template"]}
    stated = _json(packet / "sealed" / "runs.json")
    by_log = {info["sha256"]: run for run, info in stated.items()}
    sheet.rows("runs", "workers", report["workers"], [label for label, _ in args.worker])
    logs, run_at, models, reviewed = {}, {}, {}, set()
    for label, path in given.items():
        sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        run = by_log.get(sha, label)
        run_at[label] = run
        logs[run] = unseal.rr.read_log(path, label)
        models[label] = logs[run].eval.model
        if run in stated:
            reviewed.add(run)
        else:
            sheet.leave_out("the reviewed figures of the template, or of a run that is not in the review record")
        block = blocks.get(label) or {}
        sheet.add("runs", f"{label}|log", block.get("sha256"), sha)
        sheet.add("runs", f"{label}|model", block.get("model"), models[label])
        sheet.add("runs", label, (block.get("record") or {}).get("run_id"), run if run in stated else None)
    if report.get("judge"):
        sheet.add("runs", "names beside the judges' figures", report["judge"]["names"],
                  {models[label]: f"{label} ({models[label]})" for label, _ in args.worker})
    copy_records(folder, logs, reviewed, packet, settlement.table_rows_as_dicts())
    del logs
    run_of = {models[label]: run for label, run in run_at.items() if label != "template"}

    first, second = second_look_units(packet, look)
    looks = judge_figures.second_look(first, second, report["second_look"]["bootstrap_seed"], DRAWS)
    compare_second_look(sheet, report["second_look"], looks)
    naming = None
    if args.blind_check_dir:
        naming = judge_figures.blinding(*naming_check(Path(args.blind_check_dir)))
    else:
        sheet.leave_out("the naming check: no folder of it was given")
    compare_blinding(sheet, report["second_look"]["blinding"], naming)
    for label, _ in args.worker:
        copy = (blocks.get(label) or {}).get("second_look")
        sheet.add("second look", f"{label}|copy", copy, report["second_look"]["runs"].get(run_at[label]))
    amended = (packet / "amendments.csv").is_file()
    sheet.add("runs", "amended verdicts", report.get("amended") is not None, amended)
    counts = [run_figures.record_counts(str(folder), stated)]
    if amended:
        copy_amended(folder, packet)
        counts.append(run_figures.record_counts(str(folder), stated, "verdicts-amended.csv"))
    else:
        sheet.leave_out("the figures on amended verdicts: no verdict was amended")
    there = {label: run for label, run in run_at.items() if label in blocks}

    def compared(faults: tuple[str, ...]) -> tuple[Sheet, Any]:
        found = Sheet()
        return found, compare_runs(found, report, folder, there, run_of, models, looks, counts, faults)

    # One calculation has to fit the whole report. A family that matches one of them beside a family that matches the
    # other is a mismatch, so the two passes are never mixed.
    found, records = compared(())
    if found.differing():
        corrected, (found, _) = found.differing(), compared(run_figures.FAULTS)
        named = corrected - found.differing()
        if named:
            without = {fault: compared(tuple(f for f in run_figures.FAULTS if f != fault))[0].differing()
                       for fault in run_figures.FAULTS}
            for family in named:
                needed = [fault for fault, off in without.items() if family in off]
                for fault in needed or run_figures.FAULTS:
                    found.disclose(family, fault)
    sheet.take(found)
    return records, run_of


def compare_runs(sheet: Sheet, report: Mapping[str, Any], folder: Path, run_at: Mapping[str, str],
                 run_of: Mapping[str, str], models: Mapping[str, str], looks: Mapping[str, Mapping],
                 counts: Sequence[Mapping], faults: tuple[str, ...]) -> Any:
    """Every figure that reads the answers of the runs, with the disclosed faults of the registered code that faults
    names. counts: the rulings on the findings, frozen and (when there are any) amended. Returns the second program's
    copy of the logs."""
    blocks = {**report["workers"], "template": report["template"]}
    main_run, split = run_of.get(run_figures.WORKER), report["split"]
    failed = {run for run, row in looks.items() if row["gate"] == "review not confirmed"}
    records = run_figures.Folder(str(folder), disclosed_faults=faults)
    again = run_figures.figures(records, failed)
    subsets = [name for name in run_figures.SUBSETS if records.sub[name]]
    if len(subsets) < len(run_figures.SUBSETS):
        sheet.leave_out("the rows of a kind of case that these logs do not hold")

    def compare_reviewed(run: str, record: Mapping, figures: Mapping, rulings: Mapping, extra: str = "") -> None:
        compare_record(sheet, run, record, figures, subsets, extra)
        compare_audit(sheet, run, record, figures, extra)
        compare_counts(sheet, run, record, rulings, subsets, extra)

    for label, run in run_at.items():
        block = blocks[label]
        compare_log(sheet, run, block["log"], again, subsets)
        if label == "template":
            sheet.leave_out("the agreement between the tries of the template: section 8 reports none")
            sheet.add("runs", "template|agreement", block.get("consistency") is None, True)
        else:
            compare_consistency(sheet, run, block["consistency"], again, subsets)
        if block.get("record") and records.runs[run]["reviewed"]:
            compare_reviewed(run, block["record"], again, counts[0])
            _citation(sheet, f"{run}|record", block["record"]["citation_pass4"], run, again, subsets, reviewed=True)
    compare_h1(sheet, report["h1"], main_run, again, looks)
    compare_h2(sheet, report["h2"], run_of, again)
    compare_h3(sheet, report["h3"], run_of, again, looks, split)

    if report.get("amended") and len(counts) == 2:
        extra, block = ", amended", report["amended"]
        amended = run_figures.figures(run_figures.Folder(str(folder), "verdicts-amended.csv", disclosed_faults=faults), failed)
        due = [label for label in run_at if label != "template"]
        for label in sheet.rows("runs", "workers, amended", block["workers"], due):
            sheet.add("runs", f"{label}|model, amended", block["workers"][label]["model"], models[label])
            compare_reviewed(run_at[label], block["workers"][label], amended, counts[1], extra)
        template = run_at.get("template")
        there = template is not None and records.runs[template]["reviewed"]
        sheet.add("runs", "template, amended", block["template"] is not None, there)
        if block["template"] and there:
            compare_reviewed(template, block["template"], amended, counts[1], extra)
        compare_h1(sheet, block["h1"], main_run, amended, looks, extra)
        compare_h3(sheet, block["h3"], run_of, amended, looks, split, extra)
    return records


def check_judges(sheet: Sheet, args: Any, report: Mapping[str, Any], records: Any, run_of: Mapping[str, str],
                 resamples: int) -> None:
    """The figures from the judges' sealed replies and the queue record."""
    generations, units, drawn = judge_copies(Path(args.sealed_dir), records, run_of, sheet)
    rulings: Counter[str] | None = None
    if args.judge_queue_dir:
        given = (r["disposition"].strip() for r in _rows(Path(args.judge_queue_dir) / "dispositions.csv"))
        rulings = Counter(value for value in given if value)
    compare_judge(sheet, report["judge"], judge_figures.judge(
        generations, units, drawn, report["judge"]["bootstrap_seed"], resamples), rulings, list(run_of),
        [name for name in run_figures.SUBSETS if records.sub[name]])


# --- The words of the private file --------------------------------------------------------------------------------

# The unseal step and the second program can put a result, an answer or a name into a message. So the private file
# holds sentences of this file only, chosen by a word of the message.
REFUSALS = (("usage:", "the options are incomplete or misspelled"),
            ("leave --json out", "leave --json out: the check writes the JSON to a temporary folder"),
            ("judge queue", "the judge queue: its folder, its evidence file or the options for them"),
            ("dispositions", "the record of the rulings on the judge queue"),
            ("grading evidence", "the grading evidence file"), ("sealed", "the sealed folder"),
            ("first report", "the first report given to compare with"), ("acceptance looks", "the acceptance looks"),
            ("cpa", "the accountants' folder or its options"), ("accountant", "the accountants' folder or its options"),
            ("freeze", "the freeze checks of the record or of the second look"), ("amend", "the amendment"),
            ("worker log", "a log of a worker run"), ("template log", "the log of the template"),
            ("frozen record", "the frozen record"), ("commit", "a file or a commit of the repository"))
WARNINGS = (("missing epoch", "a try that is not in the log, counted as a format break"),
            ("no code recorded", "a finding ruled wrong for which no code is recorded"),
            ("unknown narrative error", "a kind of narrative error that is not known, read as other"),
            ("route member on", "a finding on a try with an error or without a parsed reply, not used"),
            ("finding unit", "a finding without a verdict, read as not reviewed"),
            ("audit unit", "a row of the code audit without a verdict"),
            ("audit of", "a verdict on a code that the log does not hold"),
            ("routes in members.csv", "a try whose findings differ between the record and the log"),
            ("has no audit row", "a code without a verdict, counted as not audited"),
            ("no whole-narrative record", "a narrative without a record that the rules ask for"))


def refusal_notes(said: str) -> list[str]:
    about = [text for word, text in REFUSALS if word in said.lower()]
    if "usage:" in said:        # the usage line names every option
        about = about[:1]
    return ["the unseal step refused. Its message is left out, because it can hold a result. It is about:",
            *(f"  {text}" for text in dict.fromkeys(about or ["something this check has no words for"]))]


def warning_notes(said: str) -> list[str]:
    lines = [line for line in said.splitlines() if line.startswith("warning: ")]
    kinds = Counter(next((text for word, text in WARNINGS if word in line), "a warning this check has no words for")
                    for line in lines)
    return [f"warning of the second program: {text} ({n} times)" for text, n in kinds.items()]


def _place(error: BaseException) -> str:
    """The type of an error and the line it came from, never its message."""
    frames = traceback.extract_tb(error.__traceback__)
    at = f", {Path(frames[-1].filename).name} line {frames[-1].lineno}" if frames else ""
    return f"{type(error).__name__}{at}"


def _path_notes(error: BaseException) -> list[str]:
    """Where an error came through: files and lines, with no line of code and no message."""
    return ["the check stopped at:", *(f"  {Path(f.filename).name} line {f.lineno}"
                                       for f in traceback.extract_tb(error.__traceback__))]


def _save(detail: Path, notes: Sequence[str]) -> bool:
    """Whether the private file could be written. It is made new, so a file that is there is never replaced."""
    try:
        with open(detail, "x", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(notes) + "\n")
    except (OSError, ValueError):
        return False
    return True


def main(argv: Sequence[str] | None = None, *, resamples: int | None = None) -> int:
    given = list(sys.argv[1:] if argv is None else argv)
    own, options = (given[:given.index("--")], given[given.index("--") + 1:]) if "--" in given else (given, [])
    detail = Path(own[1]).resolve() if len(own) == 2 and own[0] == "--detail" else None
    notes: list[str] = []
    sheet, reason, caught = None, None, io.StringIO()
    try:
        if not options or (own and detail is None):
            raise Refused("usage: check.py [--detail FILE] -- OPTIONS OF THE UNSEAL COMMAND")
        if detail is not None and (detail.exists() or REPO in detail.parents or not detail.parent.is_dir()):
            raise Refused("--detail must name a new file in a folder that is there, outside this repository")
        gap = clean_code.gap()
        if gap:
            raise Refused(gap)
        with tempfile.TemporaryDirectory(prefix="separate-check-") as name, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(caught):
            args, report, said = published(options, Path(name), resamples)
            if args is None:
                notes += refusal_notes(said)
                raise Refused("the unseal step does not run with these options; --detail says what its reason is about")
            found = Sheet()
            check_judges(found, args, report, *check_run(found, args, report, Path(name)), resamples or DRAWS)
            sheet = found
    except Refused as e:
        reason = f"REFUSED: {e}"
    except (Exception, SystemExit) as e:  # noqa: BLE001 - the message could hold a figure or a model
        sheet, reason = None, f"STOPPED: {_place(e)}. The message is not shown, because it could hold a result"
        notes += _path_notes(e)
    notes += warning_notes(caught.getvalue())
    if sheet is not None:
        notes += [f"differs: {family}: {key}" for family, keys in sheet.off.items() for key in keys]
    if detail is not None and notes and (reason is None or not reason.startswith("REFUSED: --detail")):
        if not _save(detail, notes):
            sheet, reason = None, f"{reason or 'STOPPED: the comparison ended'}. The --detail file could not be written"
    if sheet is None:
        print(reason, file=sys.stderr)
        return EXIT_STOPPED
    print("Separate check: the figures of the report against the same figures worked out by a second program "
          "(docs/SEPARATE-CHECK.md)")
    for family, n in sheet.compared.items():
        said = "MISMATCH" if sheet.off.get(family) else "match"
        faults = [text for fault, text in DISCLOSED.items() if fault in sheet.disclosed.get(family, ())]
        print(f"  {family}: {n} values, {said}{' with ' + ' and '.join(faults) if faults else ''}")
    for why in sheet.left_out:
        print(f"Left out: {why}")
    off = len(sheet.differing())
    print(f"Result: {'every family matches' if not off else f'{off} of {len(sheet.compared)} families do not match'}")
    return EXIT_MISMATCH if off else EXIT_MATCH


if __name__ == "__main__":
    sys.exit(main())
