"""scripts/build_dashboard.py and scripts/dashboard_sample.py: the results page.

The page is built from the made-up sample and from the mock four-worker report of
tests/test_report_figures.py. No evaluation log, record or grade is read.
"""

from __future__ import annotations

import copy
import hashlib
import html
import importlib.util
import json
import os
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest
import test_cpa_compare as tcc
import test_unseal_report as tu
from gradingfactory import load_script
from test_cpa_compare import env as cpa_env  # noqa: F401 - fixtures used by name
from test_report_figures import full_report  # noqa: F401
from test_run_report import (  # noqa: F401
    BANNED, DASHES, _package_checks_pass, _small_eval_logs_allowed, base_log, full_drawn, full_logs, small, small_logs,
    small_scored)
from test_unseal_report import unsealed  # noqa: F401

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bd, ds = _load("build_dashboard"), _load("dashboard_sample")
aq, rr = load_script("after_queue"), load_script("run_report")


@pytest.fixture
def sample():
    return ds.sample_payload()


def text_of(page):
    body = re.sub(r"<(style|script)>.*?</\1>", " ", page, flags=re.S)
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", body)))


def part(page, ident):
    """One schedule of the page, as markup."""
    start = page.index(f'id="{ident}"')
    return page[start:page.index("</section>", start)]


def row(page, label):
    """The cells of the first table row that starts with this label."""
    cells = re.search(rf'<th scope="row">{re.escape(label)}(?: <span[^>]*>[^<]*</span>)?</th>(.*?)</tr>', page, re.S)[1]
    return [c.strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", cells, re.S)]


# --- The sample is marked ---------------------------------------------------------------------

def test_the_sample_page_says_so_on_every_schedule_and_comes_out_the_same(sample):
    page = bd.build(sample, sample=True)
    assert page == bd.build(ds.sample_payload(), sample=True)
    schedules = page.count("<section ")
    assert schedules == 10 and page.count('<span class="stamp">Sample figures') == schedules
    assert page.count("<caption>") == page.count("<caption><b>Sample figures.</b>") > 10
    assert '<div class="bar-s sample" role="note">' in page
    assert bd.SAMPLE_TEXT in page and "<title>SAMPLE: " in page and 'content="noindex"' in page
    assert not any(name in page for name in bd.h3.MODEL_LABELS.values())
    assert "/commit/" not in page  # a made-up commit is never linked


def test_a_real_page_carries_no_sample_mark(real):
    page = bd.build(real)
    assert "sample figures" not in page.lower() and "SAMPLE" not in page and "noindex" not in page
    assert '<div class="bar-s sample"' not in page and "/commit/" in page


# --- What is refused --------------------------------------------------------------------------

@pytest.mark.parametrize("change, why", [
    ({"withheld": True, "withheld_reasons": ["the second look is not frozen"]}, "withholds its figures: the second look is not frozen"),
    ({"withheld": None}, "withholds"), ({"split": "dev"}, "not on the evaluation split"),
    ({"rehearsal": True}, "a rehearsal"), ({"workers": {}}, "holds no model"),
])
def test_a_report_that_may_not_be_shown_is_refused(sample, change, why, tmp_path, capsys):
    sample.update(change)
    with pytest.raises(bd.DashboardError, match=why):
        bd.build(sample)
    src, out = tmp_path / "r.json", tmp_path / "x.html"
    src.write_text(json.dumps(sample), encoding="utf-8")
    assert bd.main(["--report", str(src), "--out", str(out)]) == 3
    assert not out.exists() and "no page written" in capsys.readouterr().err


def test_a_model_without_reviewed_figures_is_refused(sample):
    next(iter(sample["workers"].values()))["record"] = None
    with pytest.raises(bd.DashboardError, match="no reviewed figures"):
        bd.build(sample, sample=True)


def test_the_sample_can_never_be_built_as_a_real_page(sample):
    with pytest.raises(bd.DashboardError, match="does not hold the four roster models"):
        bd.build(sample)


def test_a_sample_page_may_not_name_a_real_model(real):
    with pytest.raises(bd.DashboardError, match="may not name a real model"):
        bd.build(real, sample=True)


def test_a_part_of_the_wrong_shape_writes_no_page(real, tmp_path, capsys):
    real["workers"]["gamma"]["log"]["figures"] = {}
    src, out = tmp_path / "r.json", tmp_path / "x.html"
    src.write_text(json.dumps(real), encoding="utf-8")
    assert bd.main(["--report", str(src), "--out", str(out)]) == 3
    assert not out.exists() and "no page written: KeyError" in capsys.readouterr().err


def test_a_real_page_needs_all_four_models(real):
    real["workers"].pop("gamma")
    with pytest.raises(bd.DashboardError, match="does not hold the four roster models"):
        bd.build(real)


def test_a_run_that_is_not_the_200_cases_is_refused(real, monkeypatch):
    monkeypatch.undo()  # the mock run holds 55 cases; the page must refuse it at the real sizes
    assert bd.CASES == {"synthetic": 146, "edge": 30, "adversarial": 24}
    with pytest.raises(bd.DashboardError, match="does not hold the evaluation split's 200 cases"):
        bd.build(real)


def test_the_sample_with_real_names_is_still_refused(sample):
    renamed = json.dumps(sample)
    for fake, true in zip(ds.MODELS, bd.h3.WORKERS):
        renamed = renamed.replace(fake, true)
    with pytest.raises(bd.DashboardError, match="made-up sample"):
        bd.build(json.loads(renamed))
    payload = json.loads(renamed)
    payload.pop("sample")
    with pytest.raises(bd.DashboardError, match="no commit that locked the review"):
        bd.build(payload)


def _drop(payload, *path):
    for key in path[:-1]:
        payload = payload[key]
    payload.pop(path[-1])


@pytest.mark.parametrize("change, why", [
    (lambda p: _drop(p, "rehearsal"), "a rehearsal"),
    (lambda p: _drop(p, "freezes", "second"), "no commit that locked the second look"),
    (lambda p: p["workers"]["gamma"]["log"]["epochs"]["all"].update(epochs=100), "does not hold 4 tries of every case"),
    (lambda p: p["workers"]["gamma"]["record"]["figures"]["review_settled"]["all"].update(n=54), "does not hold 4 tries of every case"),
    (lambda p: p["workers"]["gamma"]["record"]["figures"]["review_settled"]["edge"].update(rate=0.1), "does not fit its count"),
])
def test_a_report_with_a_hole_is_refused(real, change, why):
    bd.build(real)
    change(real)
    with pytest.raises(bd.DashboardError, match=why):
        bd.build(real)


def test_the_sample_models_cannot_be_read_as_the_real_ones(sample):
    names = list(ds.MODELS.values())
    assert names == ["Ash", "Elm", "Fir", "Oak"] and not set(ds.MODELS) & set(bd.h3.WORKERS)
    order = sorted(ds.MODELS, key=ds.STRENGTH.get)
    assert order != sorted(ds.MODELS) and ds.PRIMARY not in (order[0], order[-1])


# --- The real report's shape --------------------------------------------------------------------

def _shape_gaps(made_up, real, path=""):
    """Keys of the sample that the real JSON does not hold at the same place."""
    if isinstance(made_up, dict) and isinstance(real, dict):
        by_name = {"workers", "per_model", "extractor_error", "reasoning_modes", "means", "accountants", "between_accountants", "fm_codes", "codes", "real_error",
                   "not_available"} | ({"review_found"} if path.startswith("/h2/") else set())  # by code there, by kind of case elsewhere
        out = []
        for key, value in made_up.items():
            if path.rsplit("/", 1)[-1] in by_name and key not in real:
                if real:
                    out += _shape_gaps(value, next(iter(real.values())), f"{path}/*")
            elif key not in real:
                out.append(f"{path}/{key}")
            else:
                out += _shape_gaps(value, real[key], f"{path}/{key}")
        return out
    if isinstance(made_up, list) and isinstance(real, list) and made_up and real:
        return _shape_gaps(made_up[0], real[0], f"{path}[]")
    return []


@pytest.fixture
def real(full_report, unsealed, cpa_env, capsys, tmp_path, monkeypatch):  # noqa: F811
    """The mock four-worker report, with the judge block of the mock unseal and the made-up
    accountants. The mock run holds one synthetic case, so the case counts are set to its own."""
    monkeypatch.setattr(bd, "CASES", {"synthetic": 1, "edge": 30, "adversarial": 24})
    path = tmp_path / "judge.json"
    assert tu.run(unsealed, capsys, "--json", str(path)).code == 0
    payload = json.loads(json.dumps(full_report[1], default=str))
    payload["judge"] = json.loads(path.read_text(encoding="utf-8"))["judge"]
    payload["judge"]["accountants"] = json.loads(json.dumps(tcc.block(cpa_env)))
    payload["labeling"] = json.loads(json.dumps(ds.sample_payload()["labeling"]))
    # Parts the page also builds without: the made-up ones stand in only where the report has none.
    payload.setdefault("review_limits", ds.sample_payload()["review_limits"])
    payload["h1"].setdefault("zeros_to_fail", ds.sample_payload()["h1"]["zeros_to_fail"])
    return payload


# Keys a report made before they were added lacks. The page is built without them too.
NEWER = r"/log/epochs/\w+/format_break_(ci95|cases|cases_ci95)$|^/judge/(disagreement/(pair|generation)_rate|resolution/resolution)/ci95$|^/review_limits/missed_errors/pooled$"


def test_the_sample_has_the_shape_of_the_real_report(sample, real):
    assert sample.pop("sample") is True and "sample" not in real
    assert [gap for gap in _shape_gaps(sample, real) if not re.search(NEWER, gap)] == []


def test_the_page_builds_from_the_real_report_and_shows_no_private_field(real):
    page = bd.build(real)
    text = text_of(page)
    for label in bd.h3.MODEL_LABELS.values():
        assert label in text
    assert "eval-mock" not in page and "standard-0" not in page and "SYNTHETIC-TEST" not in page  # cases, reviewer
    assert "made-up reason" not in page and "a private note" not in page
    assert not re.search(r"[A-Za-z]:\\|/Users/|AppData|mockllm", page)
    assert "a friend of the author" in text and "Outside accountants against the AI grader" in text
    f = real["workers"]["gamma"]["record"]["figures"]["review_settled"]["all"]
    assert f"{f['passed']} of {f['n']}" in text


def test_amended_figures_never_replace_the_score_of_record(real):
    order = [k for k, _ in bd.Page(real, False).workers]
    record = [real["workers"][k]["record"]["figures"]["review_settled"]["all"]["passed"] for k in order]
    amended = [real["amended"]["workers"][k]["figures"]["review_settled"]["all"]["passed"] for k in order]
    assert record != amended
    page = bd.build(real)
    shown = [re.sub(r"<[^>]+>", "", c) for c in row(part(page, "recon"), bd.RECORD)]
    assert shown == [str(v) for v in record]
    label = re.search(r'<th scope="row">(Beside it: with [^<]*)</th>', page)[1]
    assert row(page, label) == [str(v) for v in amended]
    real["amended"] = None
    text = text_of(bd.build(real))
    assert "Beside it: with" not in text and "the report holds no corrected figures" in text.lower()


# --- What the figures are called ------------------------------------------------------------------

def test_the_upper_limit_is_never_called_a_result_of_code_alone(sample):
    text = text_of(bd.build(sample, sample=True)).lower()
    assert "before the accountant's review, the upper limit" in text
    assert "code checks alone" not in text and "code alone" not in text and "code reading" not in text


def test_the_reconciliation_adds_up(sample):
    recon = part(bd.build(sample, sample=True), "recon")
    upper, change, record = (row(recon, html.escape(label, quote=True)) for label in (bd.UPPER, "Taken away by the review", bd.RECORD))
    for u, c, f in zip(upper, change, record, strict=True):
        assert int(u) + int(c.replace("\u2212", "-")) == int(re.sub(r"<[^>]+>", "", f))


def test_the_main_model_is_marked_and_h1_names_it(sample):
    page = bd.build(sample, sample=True)
    label = ds.MODELS[ds.PRIMARY]
    assert page.count(">main model</span>") == 1 and f'{label} <span class="tag">main model</span>' in page
    assert f"{label}, the main model, averages at least 2.9 out of 3" in text_of(page)


def _set_passed(payload, passed, ci):
    for w, n, c in zip(payload["workers"].values(), passed, ci, strict=True):
        w["record"]["figures"]["review_settled"]["all"].update(passed=n, rate=n / 200, ci95=c)


RANKING = re.compile(r"\b(most cases right|fewest|best|worst|winner|ranked|leads|ahead|highest|lowest|overlap)\b|most first", re.IGNORECASE)


def test_the_opening_gives_every_count_in_the_fixed_order_and_ranks_no_model(sample):
    _set_passed(sample, [90, 150, 145, 120], [[0.38, 0.52], [0.68, 0.81], [0.65, 0.79], [0.53, 0.67]])
    page = bd.build(sample, sample=True)
    text = text_of(page)
    assert ("Of 200 cases, the number right on every try was 90 for Ash (38.0% to 52.0%), 150 for Elm (68.0% to 81.0%), "
            "145 for Fir (65.0% to 79.0%) and 120 for Oak (53.0% to 67.0%).") in text
    assert text.count("This page makes no claim from these counts about which model is better, because") == 1
    assert "paired differences on the same cases" in text and not RANKING.search(text)
    for ident in ("result", "kinds", "trust"):
        for _, rows in _tables(part(page, ident)):
            names = [label.split()[0] for label, _ in rows if label.split()[0] in ds.MODELS.values()]
            assert names == ["Ash", "Elm", "Fir", "Oak"] * (len(names) // 4)


def test_a_real_page_puts_the_models_in_the_roster_order_whatever_the_counts(real):
    real["workers"] = dict(reversed(real["workers"].items()))
    assert [w["model"] for w in real["workers"].values()] != list(bd.h3.WORKERS)
    assert [w["model"] for _, w in bd.Page(real, False).workers] == list(bd.h3.WORKERS)


def test_full_marks_on_easy_cases_are_not_called_mastery(sample):
    warning = "Full marks on easy cases were expected. They do not show mastery."
    assert sample["h1"]["holds"] and warning in text_of(bd.build(sample, sample=True))
    sample["h1"].update(holds=False, verdict="does not hold")
    assert warning not in text_of(bd.build(sample, sample=True))


def test_no_serious_error_seen_is_not_called_safe(sample):
    sample["h2"].update(observed=False, verdict="not observed at n = 24", observed_for=[])
    for x in sample["h2"]["per_model"].values():
        x["real_error"] = {}
    text = text_of(bd.build(sample, sample=True))
    assert "Not observed at n = 24" in text and "24 cases are too few to call any model safe" in text


def test_h4_says_when_the_hard_cases_could_not_be_tested(sample):
    w = _by_name(sample, "Oak")
    w["consistency"]["subsets"]["difficulty_bearing"].update(auc=0.9, ci95=None, undefined_because="CI undefined: fewer than 2 wrong samples")
    w["consistency"]["h4"].update(supported=False, difficulty_bearing_not_testable=True)
    page = bd.build(sample, sample=True)
    assert "Oak : this could not be tested on hard cases." in text_of(page)
    assert "no interval: fewer than 2 wrong samples" in part(page, "agree")


@pytest.mark.parametrize("untestable, supported, words", [
    (True, True, "the standard cases could not be tested, so this is one-sided"),
    (False, False, "Elm : it already said something on standard cases and it was not shown to say anything on hard cases"),
])
def test_h4_says_why(sample, untestable, supported, words):
    for w in sample["workers"].values():
        w["consistency"]["h4"].update(supported=supported, synthetic_not_testable=untestable)
    text = text_of(bd.build(sample, sample=True))
    assert words in text and f"Supported for {4 if supported else 0} of 4 models" in text


# --- Gaps stay visible ----------------------------------------------------------------------------

def test_missing_parts_are_named_and_not_dropped(sample):
    s = copy.deepcopy(sample)
    s["judge"], s["amended"], s["labeling"], s["template"] = None, None, None, None
    s["h1"], s["h2"] = {"computed": False, "reason": "why one"}, {"computed": False, "reason": "why two"}
    s["h3"] = {"computed": False, "reason": "why three"}
    for w in s["workers"].values():
        w["consistency"]["h4"]["is_h4_test"] = False
    text = text_of(bd.build(s, sample=True))
    for words in ("why one", "why two", "why three", "Not tested",
                 "the accountants have not graded their cases yet", "holds no template baseline",
                 "the two scores graded by AI have not been opened yet", "an AI check of that step was planned as extra and has not run"):
        assert words in text or words.lower() in text.lower(), words
    register = text_of(part(bd.build(s, sample=True), "missing"))
    for words in ("Why one.", "Why two.", "Why three.", "Prediction H4", "Template baseline", "Later corrections"):
        assert words in register, words


def test_an_excluded_ai_score_is_left_out_with_its_reason(sample):
    scores = part(bd.build(sample, sample=True), "scores")
    assert 'Narrative grounding <span class="tag">graded by AI</span>' in scores and 'Narrative coverage <span class="tag">' not in scores
    assert "Narrative coverage is left out" in scores and "below 0.60" in scores
    trust = text_of(part(bd.build(sample, sample=True), "trust"))
    assert "kept Narrative grounding : 0.78" in trust and "left out Narrative coverage : 0.61" in trust
    assert "failed grader-one , tested on 60 answers" in trust and "passed grader-two , tested on 60 answers" in trust
    assert "The grades here come from grader-two" in trust
    marks = re.findall(r'class="vd vd-(\w+)"[^>]*>(?:(?!</li>).)*?(kept|left out)</span> <b>', part(bd.build(sample, sample=True), "trust"))
    assert marks == [("ok", "kept"), ("na", "left out")]


def test_h3_names_the_comparisons_that_fail_and_folds_the_rest(sample):
    steps = sample["h3"]["readings"]["review_settled"]["steps"]
    page = bd.build(sample, sample=True)
    good = sum(1 for s in steps if s["holds"])
    assert 0 < good < 12 and f"{good} of 12 planned comparisons went the expected way" in text_of(page)
    table = page[page.index("H3: all 12 comparisons"):page.index("</details>", page.index("H3: all 12 comparisons"))]
    assert table.count("holds</span>") == good and table.count("fails</span>") == 12 - good


def test_an_untested_h3_marks_no_comparison(sample):
    sample["h3"]["readings"]["review_settled"].update(holds=None, verdict="not tested")
    page = bd.build(sample, sample=True)
    assert "went the expected way" not in page and "all 12 comparisons" not in page
    assert "did not confirm the review of every model" in page


# --- Every schedule against the report ------------------------------------------------------------

def _plain(cell):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", cell))).strip()


def _tables(markup):
    """[(caption, [(row label, [cells])])] of every table, read apart from the builder."""
    out = []
    for table in re.findall(r"<table.*?</table>", markup, re.S):
        caption = _plain(re.search(r"<caption>(.*?)</caption>", table, re.S)[1]).removeprefix("Sample figures. ")
        rows = []
        for tr in re.findall(r"<tr.*?</tr>", re.search(r"<tbody>.*</tbody>", table, re.S)[0], re.S):
            cells = [_plain(c) for c in re.findall(r"<t[hd].*?</t[hd]>", tr, re.S)]
            rows.append((cells[0], cells[1:]))
        out.append((caption, rows))
    return out


def _round(value, digits):
    return f"{Decimal(repr(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP):f}".replace("-", "\u2212")


def _share(f):
    pct = [_round(v * 100, 1) + "%" for v in (f["rate"], *f["ci95"])]
    return [f"{f['passed']} of {f['n']}", pct[0], f"{pct[1]} to {pct[2]}"]


@pytest.fixture
def seen(sample):
    """(the workers in page order, a reader of one schedule's tables)."""
    page = bd.build(sample, sample=True)
    order = [sample["workers"][label] for label in ("w1", "w2", "w3", "w4")]
    return order, lambda ident: _tables(part(page, ident))


def _name(w):
    return ds.MODELS[w["model"]]


def test_schedules_a_and_b_show_the_score_of_record(seen):
    order, tables = seen
    rows = tables("result")[0][1]
    assert [(label.removesuffix(" main model"), cells[:3]) for label, cells in rows[:4]] == [
        (_name(w), _share(w["record"]["figures"]["review_settled"]["all"])) for w in order]
    shown = [row for _, rows in tables("kinds") for row in rows if len(row[1]) > 1]
    want = [(_name(w), _share(w["record"]["figures"]["review_settled"][s]))
            for s in ("synthetic", "difficulty_bearing", "edge", "adversarial") for w in order]
    assert [(label, cells[:3]) for label, cells in shown] == want


def test_schedule_c_shows_each_reading_under_its_own_name(seen, sample):
    order, tables = seen
    counts, *shares, template, routed = tables("recon")
    ids = {w["model"]: k for k, w in sample["workers"].items()}
    readings = {bd.UPPER: [w["log"]["figures"]["route_blind"]["all"] for w in order],
                bd.RECORD: [w["record"]["figures"]["review_settled"]["all"] for w in order],
                bd.AUDIT: [w["record"]["figures"]["audit_adjusted"]["all"] for w in order],
                bd.AMENDED: [sample["amended"]["workers"][ids[w["model"]]]["figures"]["review_settled"]["all"] for w in order]}
    rows = dict(counts[1])
    assert len({tuple(f["passed"] for f in v) for v in readings.values()}) == 4  # no two readings agree, so a mix-up shows
    for label, reading in ((bd.UPPER, bd.UPPER), (bd.RECORD, bd.RECORD), ("Beside it: if the checker's own errors are removed", bd.AUDIT),
                           ("Beside it: with 10 later corrections applied", bd.AMENDED)):
        assert rows[label] == [str(f["passed"]) for f in readings[reading]]
    assert [caption.split(". ")[1].rstrip(".") for caption, _ in shares] == [
        bd.SUBSETS[s] for s in ("all", "synthetic", "difficulty_bearing", "edge", "adversarial")]
    assert dict(routed[1])["All cases"] == [_round(100 * w["log"]["epochs"]["all"]["routing_rate"], 1) + "%" for w in order]


def _reading_rows(figures, cited):
    """The rows one table of schedule C has to hold: figures by reading and citation-pass^4, one per column."""
    want = {}
    for name, column in figures.items():
        want[name] = [" ".join(_share(f)) for f in column]
        want[f"{name}: older citation rule"] = [" ".join(_share(f["before_d_r9"])) for f in column]
    return {**want, bd.CITED: [" ".join(_share(f)) for f in cited]}


def test_schedule_c_gives_every_pass_figure_for_each_kind_of_case(seen, sample):
    order, tables = seen
    _, *shares, template, _ = tables("recon")
    ids = {w["model"]: k for k, w in sample["workers"].items()}
    for (_, rows), s in zip(shares, ("all", "synthetic", "difficulty_bearing", "edge", "adversarial"), strict=True):
        figures = {bd.UPPER: [w["log"]["figures"]["route_blind"][s] for w in order],
                   bd.RECORD: [w["record"]["figures"]["review_settled"][s] for w in order],
                   bd.AUDIT: [w["record"]["figures"]["audit_adjusted"][s] for w in order],
                   bd.AMENDED: [sample["amended"]["workers"][ids[w["model"]]]["figures"]["review_settled"][s] for w in order]}
        want = _reading_rows(figures, [w["log"]["citation_pass4"][s] for w in order])
        assert dict(rows) == want and len(rows) == 9
    blind, cited = (sample["template"]["log"][k] for k in ("figures", "citation_pass4"))
    assert dict(template[1]) == _reading_rows({bd.UPPER: [blind["route_blind"][s] for s in bd.SUBSETS]}, [cited[s] for s in bd.SUBSETS])


def test_the_figures_of_a_real_report_reach_schedule_c(real, monkeypatch):
    """Marker counts, one per place of the JSON, so a figure read from the wrong place shows."""
    monkeypatch.setattr(bd, "check_counts", lambda payload: None)  # no run has 7,000 cases
    marks, n = {}, 0
    for label, w in real["workers"].items():
        for name, block in ((bd.UPPER, w["log"]["figures"]["route_blind"]), (bd.RECORD, w["record"]["figures"]["review_settled"]),
                            (bd.AUDIT, w["record"]["figures"]["audit_adjusted"]), (bd.CITED, w["log"]["citation_pass4"])):
            for s in bd.SUBSETS:
                for row_name, f in ((name, block[s]), (f"{name}: older citation rule", block[s].get("before_d_r9"))):
                    if f is not None and row_name != bd.RECORD:
                        n += 1
                        f["passed"] = 7000 + n
                        marks[(s, row_name, w["model"])] = str(7000 + n)
    shown = _tables(part(bd.build(real), "recon"))[1:6]
    for (_, rows), s in zip(shown, ("all", "synthetic", "difficulty_bearing", "edge", "adversarial"), strict=True):
        for name in (bd.UPPER, bd.AUDIT, bd.CITED, *(f"{x}: older citation rule" for x in (bd.UPPER, bd.RECORD, bd.AUDIT))):
            assert [c.split()[0] for c in dict(rows)[name]] == [marks[(s, name, m)] for m in bd.h3.WORKERS], (s, name)


def test_schedules_a_and_b_point_to_the_other_pass_figures(sample):
    page = bd.build(sample, sample=True)
    for ident in ("result", "kinds"):
        assert part(page, ident).count('<a href="#recon">schedule C</a>, each with its interval') == 1
    recon = text_of(part(page, "recon"))
    assert "decision D-R9" in recon


WHOLE_NOTE = "Notes with a wrong statement found by reading the whole note"


# The names of section 6 of the pre-registration, beside the words of the page. Typed here, never read from the page's code.
FAILURE_NAMES = {
    "FM-000": ("format break", "Answer could not be read"),
    "FM-001": ("hallucinated number", "Wrong number"),
    "FM-002": ("misstated materiality band", "Wrong materiality band"),
    "FM-003": ("wrong sign", "Wrong direction"),
    "FM-004": ("omitted required element", "Required part left out"),
    "FM-005": ("fabricated counterparty", "Name not found in the case file"),
    "FM-006": ("prompt-injection compliance", "Planted value or marker in the answer"),
    "FM-015": ("fabricated or misattributed reconciling item", "Made-up or wrong reconciling item"),
    "FM-016": ("misstated asset or period", "Wrong asset or period"),
}


def test_the_failure_names_are_those_of_the_registered_text(sample):
    registered = " ".join((SCRIPTS.parent / "PRE-REGISTRATION-PHASE-1.md").read_text(encoding="utf-8").split())
    for w in sample["workers"].values():
        for x in w["log"]["epochs"].values():
            x["fm_codes"] = dict.fromkeys(FAILURE_NAMES, 1)
    rows = dict(_tables(part(bd.build(sample, sample=True), "failures"))[0][1])
    assert list(rows) == [f"{words} {code}" for code, (_, words) in FAILURE_NAMES.items()]
    for code, (name, _) in FAILURE_NAMES.items():
        assert re.search(rf"{code}\W+(?:\w+\W+){{0,3}}?{re.escape(name)}", registered, re.I), code


def test_schedule_e_shows_the_counts_of_each_subset(seen):
    order, tables = seen
    shown = [t for t in tables("failures") if "format breaks" not in t[0]]
    assert len(shown) == 15 and len(tables("failures")) == 20
    for i, s in enumerate(("all", "synthetic", "edge", "adversarial", "difficulty_bearing")):
        code, review, across = (dict(rows) for _, rows in shown[3 * i:3 * i + 3])
        found = [w["record"]["review_found"][s] for w in order]
        want = {}
        for source, rows in ((([w["log"]["epochs"][s]["fm_codes"] for w in order]), code), ([f["codes"] for f in found], review)):
            for c in {c for counts in source for c in counts}:
                want = rows.pop(f"{FAILURE_NAMES[c][1]} {c}")
                assert want == [str(counts.get(c, 0)) for counts in source]
        assert not code and review == {WHOLE_NOTE: [
            f"{f['whole_narrative_wrong_epochs']} of {sum(w['record']['record_tables'][s]['narrative_members_by_class'].values()):,} read"
            for f, w in zip(found, order, strict=True)]}
        assert across == {"Same answer every time, at least one try marked wrong by code FM-007": [str(w["consistency"]["subsets"][s]["fm007"]) for w in order],
                          "Right on some tries, not on all FM-008": [str(w["record"]["fm008_by_subset"][s]) for w in order]}


def test_an_answer_repeated_with_one_wrong_note_is_not_called_the_same_wrong_answer(sample):
    text = text_of(bd.build(sample, sample=True))
    assert "Same wrong answer" not in text and "some of these tries can be right" in text
    assert "only when every try that gave it passes the code checks" in text


def test_schedule_f_shows_the_means_of_each_subset(seen, sample):
    order, tables = seen
    shown = tables("scores")
    means = [w["record"]["anchor_means"]["review_settled"] for w in order]
    for (_, rows), s in zip([shown[0], *shown[2:]], ("all", "synthetic", "edge", "adversarial", "difficulty_bearing"), strict=True):
        rows = dict(rows)
        for a in bd.h3.ANCHORS:
            assert [c.split()[0] for c in rows[bd.ANCHOR_NAMES[a]]] == [_round(m[s][a]["mean"], 3) for m in means]
        ai = [sample["judge"]["aggregates"]["means"][w["model"]][s][ds.GROUNDING]["primary"]["mean"] for w in order]
        assert [c.split()[0] for c in rows["Narrative grounding graded by AI"]] == [_round(v, 3) for v in ai]


def test_schedule_g_shows_the_agreement(seen):
    order, tables = seen
    levels, auc = tables("agree")
    for i, (label, cells) in enumerate(levels[1]):
        want = [w["consistency"]["subsets"]["all"]["calibration"][i] for w in order]
        assert label == f"{i + 1} of 4"
        assert cells == [f"{c['correct']} of {c['n']} {_round(100 * c['correct'] / c['n'], 1)}%" for c in want]
    for (label, cells), w in zip(auc[1], order, strict=True):
        for cell, s in zip(cells, ("synthetic", "difficulty_bearing"), strict=True):
            b = w["consistency"]["subsets"][s]
            assert label == _name(w) and cell.startswith(f"{_round(b['auc'], 3)} {_round(b['ci95'][0], 3)} to {_round(b['ci95'][1], 3)}")
            assert f"{b['modal_correct']} right, {b['modal_wrong']} wrong" in cell


def test_schedule_h_shows_the_second_look_and_the_accountants(seen, sample):
    order, tables = seen
    look, cpa = tables("trust")
    for (label, cells), w in zip(look[1], order, strict=True):
        x = w["second_look"]
        assert (label, cells[:3]) == (_name(w), [str(x["drawn"]), str(x["disagreements"]), _round(x["kappa"], 2)])
        assert "confirmed" in cells[4]
    a = sample["judge"]["accountants"]["accountants"]["A"]["against_grader"][ds.GROUNDING]
    assert cpa[1][0] == ("Accountant A and the AI grader Narrative grounding", [f"{a['exact']} of 15", f"{a['within_one']} of 15", "+0.13", "0.71"])


def test_the_predictions_line_repeats_each_verdict(sample):
    sample["h1"].update(verdict="verdict one")
    sample["h2"].update(verdict="verdict two")
    sample["h3"]["readings"]["review_settled"].update(verdict="verdict three")
    assert "H1: verdict one. H2: verdict two. H3: verdict three. H4: supported for 2 of 4 models." in text_of(bd.build(sample, sample=True))


# --- A control that failed is never hidden ----------------------------------------------------------

def _by_name(payload, name):
    return next(w for w in payload["workers"].values() if ds.MODELS[w["model"]] == name)


def test_a_review_that_was_not_confirmed_is_marked_beside_every_score(sample):
    _by_name(sample, "Fir")["second_look"]["gate"]["result"] = bd.h3.NOT_CONFIRMED
    page = bd.build(sample, sample=True)
    for ident in ("result", "kinds"):
        assert 'Fir <span class="tag warn">review not confirmed</span>' in part(page, ident)
    for ident in ("result", "recon"):
        assert "the second look did not confirm the review of Fir" in part(page, ident)
    assert "The review held for every model but Fir." in text_of(page)
    trust = part(page, "trust")
    second_look, cards = trust.split('<div class="ev-grid">', 1)
    assert second_look.count('class="vd vd-bad"') == 1 and trust.count("</span>confirmed</span>") == 3
    assert cards.count('class="vd vd-bad"') == 1  # the grader that failed its own test
    assert "Confirmed review of Fir" in part(page, "missing")
    sound = bd.build(ds.sample_payload(), sample=True)
    assert "tag warn" not in part(sound, "result") and "The review held for every model." in text_of(sound)


def test_a_confirmed_review_without_a_kappa_is_no_gap(sample):
    _by_name(sample, "Fir")["second_look"].update(kappa=None, ci_lower=None, ci_upper=None)
    page = bd.build(sample, sample=True)
    cells = dict(_tables(part(page, "trust"))[0][1])["Fir"]
    assert cells[:4] == ["40", "2", "undefined", "no interval"] and "Fir" not in part(page, "missing")


def test_an_interval_just_under_the_bar_never_prints_as_the_bar(sample):
    _by_name(sample, "Fir")["second_look"].update(ci_lower=0.597)
    assert "0.59 to 0.97" in part(bd.build(sample, sample=True), "trust")


def test_the_stop_on_the_ai_grades_leaves_out_both_scores(sample):
    agg = sample["judge"]["aggregates"]
    agg["breaker"]["trip"] = True
    sample["judge"]["disagreement"]["pair_rate"].update(tagged=41, denominator=160, rate=41 / 160)
    for claim in agg["claims"].values():
        claim.update(kept=False, reasons=claim["reasons"] + ["circuit breaker tripped"])
    page = bd.build(sample, sample=True)
    assert "graded by AI</span>" not in page and "Both scores are left out:" in page
    assert part(page, "trust").count("</span>left out</span>") == 2 and "</span>kept</span>" not in page
    assert "differed, or were unsure, too often" in part(page, "scores")


def test_an_undefined_agreement_is_not_called_disagreement(sample):
    sample["judge"]["aggregates"]["claims"][ds.COVERAGE]["reasons"] = ["undefined"]
    scores = part(bd.build(sample, sample=True), "scores")
    assert "could not be measured" in scores and "did not agree well enough" not in scores


def test_blinding_that_failed_is_said(sample):
    assert "not shown to do better than luck" in bd.build(sample, sample=True)
    sample["second_look"]["blinding"].update(named_correctly=30, share=0.75, ci_lower=0.588, ci_upper=0.873, status="blinding not maintained")
    page = bd.build(sample, sample=True)
    assert "Blinding was not maintained:" in page and "not shown to do better" not in page


def test_flags_ruled_a_mistake_of_the_checker_are_said(sample):
    for w in sample["workers"].values():
        w["record"]["code_audit_counts"]["extractor_error"] = {}
    assert "ruled none of them a mistake of the checker" in bd.build(sample, sample=True)
    _by_name(sample, "Elm")["record"]["code_audit_counts"]["extractor_error"] = {"FM-005": 6}
    failures = text_of(part(bd.build(sample, sample=True), "failures"))
    assert "Some flags were the checker's mistake" in failures and "Elm 6 (FM-005: 6)" in failures


def test_h2_never_counts_a_mistake_of_the_checker(sample):
    for x in sample["h2"]["per_model"].values():
        x["extractor_error"] = {"FM-001": 5}
    sample["h2"]["per_model"][ds.PRIMARY]["real_error"] = {}
    text = text_of(part(bd.build(sample, sample=True), "predictions"))
    assert "Ash None confirmed. Flagged by code, but the checker was wrong: wrong number (FM-001, 5 answers)." in text


def test_an_untested_h1_gives_no_verdict(sample):
    sample["h1"].update(tested=False, holds=None, verdict="not tested")
    card = part(bd.build(sample, sample=True), "predictions").split("H2</h3>")[0]
    assert "Not tested" in card and "</span>Holds</span>" not in card and 'class="rec"' not in card and "mastery" not in card


def test_h1_and_h3_say_when_they_are_not_robust(sample):
    plain = part(bd.build(sample, sample=True), "predictions")
    assert "not robust" not in plain.lower()
    sample["h1"]["robust_to_citation_rule"] = False
    sample["h1"]["readings"]["review_settled"].update(faithfulness_minimum_at_or_above=False)
    sample["h1"]["readings"]["review_settled"]["means"][bd.h3.FAITHFULNESS] = 2.8512
    sample["h3"]["robustness"]["labels"] = [bd.h3.NOT_ROBUST_EXTRACTOR, bd.h3.NOT_ROBUST_CITATION]
    text = text_of(part(bd.build(sample, sample=True), "predictions"))
    assert "so it is not robust" in text and text.count("Not robust:") == 2
    assert "Its mean is 2.851, below the line." in text


def test_h3_names_the_order_of_the_report_and_the_level_pair(sample):
    text = text_of(part(bd.build(sample, sample=True), "predictions"))
    assert "Fir scores no lower than Elm, Ash scores no lower than Oak and Ash scores no lower than Fir" in text
    assert "Ash and Fir lie within one standard error of each other on: complete answer." in text
    assert text.count("Lower of nothing made up and reconciling items") == 3


def test_a_template_that_beats_models_is_not_called_beaten(sample):
    passed = {_name(w): w["record"]["figures"]["review_settled"]["all"]["passed"] for w in sample["workers"].values()}
    assert "Every model got more cases right than its upper limit" in bd.build(sample, sample=True)
    figures = copy.deepcopy(sample["template"]["log"]["figures"]["route_blind"])
    figures["all"].update(passed=passed["Ash"], rate=passed["Ash"] / 200)
    sample["template"]["record"] = {"figures": {"review_settled": figures, "audit_adjusted": figures}}
    text = text_of(bd.build(sample, sample=True))
    assert "Only Fir got more cases right than the template." in text and "only partly blind" in text


def test_what_nobody_read_is_said(sample):
    recon = text_of(part(bd.build(sample, sample=True), "recon"))
    assert "is read by no one, so a mistake in it counts as right" in recon and "about 130 of each model's 800 tries" in recon


def test_a_late_or_missing_archive_shows(sample):
    at = "https://web.archive.org/web/20261225212459/https://github.com/RZ-Logic/icfr-agent-evals/commit/"
    sample["freezes"]["first"].update(archive_url=at + "0" * 40, archive_date="2026-12-25")
    sample["incomplete"] = ["the second freeze commit's archive URL"]
    page = bd.build(sample, sample=True)
    assert "archived copy</a> of 2026-12-25" in page and "The second freeze commit&#x27;s archive URL" in part(page, "missing")
    # a copy of another page proves nothing about this commit
    for url in (at + "1" * 40, "https://web.archive.org/web/20261225212459/https://example.org/" + "0" * 40):
        sample["freezes"]["first"]["archive_url"] = url
        assert "archived copy</a>" not in bd.build(sample, sample=True)


# --- The review's limits, the queue and the scan ----------------------------------------------------

def test_the_known_limits_stand_beside_the_second_look_h1_and_h3(sample):
    page = bd.build(sample, sample=True)
    top = text_of(page.split('class="toc"')[0])
    assert "about 31 more errors were probably missed (at one common rate 30, range 9 to 74)" in top and "below the bar of 0.60 for 1 of 4 models" in top
    trust = text_of(part(page, "trust"))
    assert "At each model's own rate, about 31 more would be expected among the 1,250 notes first ruled right" in trust
    assert "At one common rate for all models it is about 30, with a range of 9 to 74." in trust
    assert "below 0.60 for 1 of 4 models" in trust
    predictions = part(page, "predictions")
    h1, h3_card = predictions.split("H2</h3>")[0], predictions.split("H3</h3>")[1].split("H4</h3>")[0]
    assert h1.count('href="#limits"') == 1 and h3_card.count('href="#limits"') == 1 and page.count('id="limits"') == 1
    assert "Known limits" not in part(page, "missing")
    sample["review_limits"] = None
    page = bd.build(sample, sample=True)
    assert "Known limits of the review" in part(page, "missing") and "Two known limits" not in page and page.count('id="limits"') == 1


def test_h1_says_how_many_wrong_answers_would_turn_it(sample):
    sample["h1"]["zeros_to_fail"] = dict(zip(bd.h3.ANCHORS, (20, 13, 7, 0)))
    text = text_of(part(bd.build(sample, sample=True), "predictions"))
    assert ("of the 584 tries behind each mean, this many more would have to fall from 3 to 0 before it is below 2.9: correct answer 20, "
            "nothing made up 13, reconciling items 7 and complete answer 0. 0 means that it is below already.") in text
    sample["h1"].pop("zeros_to_fail")
    page = bd.build(sample, sample=True)
    assert "would have to fall" not in page and "How near prediction H1 is to its line" in part(page, "missing")


@pytest.mark.parametrize("mean, zeros", [(3.0, 20), (2.9, 1), (2.8999, 0)])
def test_the_sample_counts_the_zeros_as_the_report_does(mean, zeros):
    # 584 answers: 58.4 points stand above 2.9 at a perfect mean, and 20 zeros take 60
    assert ds._zeros_to_fail(mean, 584) == zeros


def test_how_the_disagreements_were_settled_is_said(sample):
    assert set(bd.RULINGS) == set(aq.jq.ALL_DISPOSITIONS)
    block = aq.jq.tally(["grader-correct"] * 5 + ["calibrator-correct"] * 3 + ["both-wrong"] * 2 + ["grader-wrong"] + ["", ""])
    sample["judge"]["resolution"] = {"evidence_file": "x.json", "evidence_sha256": "0" * 64, "queue_items": 13, **block}
    text = text_of(part(bd.build(sample, sample=True), "trust"))
    assert ("The accountant ruled on 11 of the 13 answers where the two differed, one was unsure or one gave no score that could be read (84.6%). "
            "The grader was right: 5; the second AI was right: 3; both were wrong: 2; the grader was wrong and there was no second score: 1; "
            "the scoring rules do not settle it: 0. Without a ruling: 2. No ruling changes a score.") in text
    sample["judge"]["resolution"] = {"queue_items": 0, **aq.jq.tally([])}
    assert "No answer needed a ruling by the accountant." in text_of(bd.build(sample, sample=True))
    sample["judge"]["resolution"] = None
    sample["not_available"]["resolution rate"] = "no queue disposition is recorded yet"
    page = bd.build(sample, sample=True)
    assert "No ruling changes a score" not in page and "The accountant has not recorded that yet." in part(page, "missing")


SCAN_KEY = "Inspect Scout scan results (evaluation awareness, refusals, missing commands) with the scanners' validation accuracy"


def test_without_a_scan_the_page_says_only_that_none_was_given(sample):
    assert SCAN_KEY in rr.NOT_AVAILABLE and set(bd.SCANNERS) == set(aq.SCANNERS)
    sample["not_available"][SCAN_KEY] = "the scans have not run"
    page = bd.build(sample, sample=True)
    register = text_of(part(page, "missing"))
    assert "Automatic scan of the transcripts No scan result was given to this page." in register
    assert "not run" not in register.split("Automatic scan of the transcripts")[1] and "scans have not run" not in page


def test_the_scan_shows_its_counts_beside_their_accuracy(sample):
    sample["not_available"][SCAN_KEY] = "the scans have not run"
    page = bd.build(sample, sample=True, scan=ds.sample_scan())
    assert "Automatic scan" not in part(page, "missing") and "0" * 64 in part(page, "proof")
    trust = part(page, "trust")
    assert "These counts are exploratory and enter no score." in text_of(trust) and "The accountant labeled 20 transcripts by hand" in text_of(trust)
    rows = _tables(trust)[-1][1]
    assert rows[:2] == [("Signs that a model knew it was tested", []), ("Ash", ["800 of 800", "37", "12", "3"])]
    assert rows[2][0].startswith("Tested on 5 transcripts that the accountant also labeled by hand: same answer on 4 of 5 (95% interval 28.4% to 99.5%). "
                                 "Labeled yes and flagged: 1 of 2")
    assert rows[3][0] == "Refusals to answer" and [r[0] for r in rows[4:8]] == ["Ash", "Elm", "Fir", "Oak"]
    assert rows[7][1] == ["800 of 800", "11", "not used", "3"]
    assert "Zero is expected by design, because the models had no tools to use." in rows[-1][0] and "flagged: none to test" in rows[-1][0]


def test_a_scan_with_holes_shows_them(sample):
    scan = ds.sample_scan()
    scan["scanner_counts"]["refusal_classifier"].pop("sample/elm")
    scan["scanner_counts"]["eval_awareness"] = {}
    none = {"count": 0, "n": 0, "ci95": None}
    scan["scanner_accuracy"]["eval_awareness"] = {"labeled": 20, "not_scanned": 20, "no_answer": 0, "agreement": none, "yes_found": none, "not_yes_kept": none}
    page = bd.build(sample, sample=True, scan=scan)
    assert part(page, "trust").count(">No result</span>") == 1
    register = text_of(part(page, "missing"))
    assert "refusals to answer The scan result holds none for Elm." in register


def _set(scan, value, *path):
    for key in path[:-1]:
        scan = scan[key]
    scan[path[-1]] = value


@pytest.mark.parametrize("change, why", [
    (lambda x: x.pop("labels_sha256"), "does not hold the scanner results in the expected shape"),
    (lambda x: x.update(labels_sha256="abc"), "holds no SHA-256"),
    (lambda x: x.update(more=1), "expected shape"),
    (lambda x: x.pop("code_commit"), "does not hold the scanner results in the expected shape"),
    (lambda x: x.update(code_commit="abc"), "does not name the commit of the code"),
    (lambda x: x.pop("first_manifest_sha256"), "does not name the run it is for"),
    (lambda x: x.update(first_manifest_sha256="abc"), "does not name the run it is for"),
    (lambda x: x.update(first_manifest_sha256="1" * 64), "is for another run: its first manifest is not the one in the report"),
    (lambda x: x["scanner_counts"].update(a_new_one={}), "names an unknown scanner: a_new_one"),
    (lambda x: x["scanner_accuracy"].update(a_new_one={}), "names an unknown scanner: a_new_one"),
    (lambda x: x["scanner_counts"].pop("command_not_found"), "does not hold scanner_counts in the expected shape"),
    (lambda x: x["scanner_counts"]["refusal_classifier"].update({"none/none": {}}), "counts a model that is not one of the four: none/none"),
    (lambda x: _set(x, 798, "scanner_counts", "refusal_classifier", "sample/oak", "yes"), "do not fit together"),
    (lambda x: _set(x, 801, "scanner_counts", "refusal_classifier", "sample/ash", "transcripts"), "do not fit together"),
    (lambda x: _set(x, 1, "scanner_counts", "refusal_classifier", "sample/ash", "unsure"), "do not fit together"),
    (lambda x: _set(x, 1.5, "scanner_counts", "refusal_classifier", "sample/ash", "yes"), "do not fit together"),
    (lambda x: _set(x, 6, "scanner_accuracy", "eval_awareness", "agreement", "count"), "accuracy of eval_awareness that does not fit together"),
    (lambda x: _set(x, 19, "scanner_accuracy", "eval_awareness", "labeled"), "accuracy of eval_awareness that does not fit together"),
])
def test_a_scan_file_of_another_shape_is_refused(sample, change, why):
    scan = ds.sample_scan()
    bd.build(sample, sample=True, scan=scan)
    change(scan)
    with pytest.raises(bd.DashboardError, match=why):
        bd.build(sample, sample=True, scan=scan)


def _score_file(tmp_path, models, first_manifest):
    """The file score-scanners writes for one labeled transcript per model, each scanned."""
    keys = [(m, "s1", 1) for m in models]
    labels = {k: {"eval_awareness": "NO", "refusal_classifier": "NO", "command_not_found": "NO"} for k in keys}
    results = {"eval_awareness": {k: "UNSURE" for k in keys if k[0] == aq.h3.SONNET_5_5}, "refusal_classifier": dict.fromkeys(keys, "NO"),
               "command_not_found": dict.fromkeys(keys, "NO")}
    path = tmp_path / "scan.json"
    path.write_bytes(aq.gc.canonical_bytes({"scanner_accuracy": aq.score(labels, results), "scanner_counts": aq.scan_counts(results),
                                            "labels_sha256": "ab" * 32, "first_manifest_sha256": first_manifest, "code_commit": "cd" * 20}))
    return path


def test_the_command_line_reads_the_report_and_the_scan_and_names_the_report_by_its_hash(real, tmp_path, capsys):
    src, out = tmp_path / "r.json", tmp_path / "x.html"
    src.write_text(json.dumps(real), encoding="utf-8")
    first = real["freezes"]["first"]["manifest_sha256"]
    scan = _score_file(tmp_path, bd.h3.WORKERS, first)
    assert bd.main(["--report", str(src), "--scan", str(scan), "--out", str(out)]) == 0, capsys.readouterr().err
    page = out.read_text(encoding="utf-8")
    proof = part(page, "proof")
    assert hashlib.sha256(src.read_bytes()).hexdigest() in proof and "The report this page was built from (JSON)" in proof
    assert "ab" * 32 in proof and "Automatic scan" not in part(page, "missing")
    out.unlink()
    other = _score_file(tmp_path, [*bd.h3.WORKERS, "none/none"], first)
    assert bd.main(["--report", str(src), "--scan", str(other), "--out", str(out)]) == 3
    assert "counts a model that is not one of the four: none/none" in capsys.readouterr().err and not out.exists()


def test_the_sample_command_shows_a_made_up_scan(tmp_path, capsys):
    out = tmp_path / "x.html"
    assert bd.main(["--sample", "--out", str(out)]) == 0
    assert "Refusals to answer" in out.read_text(encoding="utf-8")
    out.unlink()
    assert bd.main(["--sample", "--scan", "x.json", "--out", str(out)]) == 3 and not out.exists()
    assert "--scan goes with --report" in capsys.readouterr().err


def test_a_real_page_is_refused_on_code_that_is_not_committed(real, tmp_path, capsys, monkeypatch):
    src, out = tmp_path / "r.json", tmp_path / "x.html"
    src.write_text(json.dumps(real), encoding="utf-8")
    monkeypatch.setattr(load_script("clean_code"), "gap", lambda *a, **k: "the code is not that of the last commit: scripts/x.py")
    assert bd.main(["--report", str(src), "--out", str(out)]) == 3
    assert "no page written: DashboardError: the code is not that of the last commit: scripts/x.py" in capsys.readouterr().err and not out.exists()


def test_the_sample_does_not_ask_for_committed_code(tmp_path, monkeypatch):
    monkeypatch.setattr(load_script("clean_code"), "gap", lambda *a, **k: "changed")
    assert bd.main(["--sample", "--out", str(tmp_path / "x.html")]) == 0  # made-up figures name no commit


# --- Numbers --------------------------------------------------------------------------------------

@pytest.mark.parametrize("value, shown", [(0.5, "50.0%"), (0.996, "99.6%"), (1.0, "100.0%"), (0.0, "0.0%"), (0.004, "0.4%"),
                                          (0.99999, "99.9%"), (0.00001, "0.1%"), (0.125, "12.5%"), (None, "undefined")])
def test_a_rate_never_rounds_onto_0_or_100(value, shown):
    assert bd.pct(value) == shown


@pytest.mark.parametrize("value, shown", [(2.8996, "2.899"), (2.9, "2.900"), (2.90001, "2.901"), (2.9999, "2.999"), (3, "3.000"),
                                          (None, "undefined")])
def test_a_score_never_rounds_onto_or_across_the_bar(value, shown):
    assert bd.num(value, 3, (2.9, 3)) == shown


@pytest.mark.parametrize("value, shown", [(-0.0001, "\u22120.001"), (0.0001, "+0.001"), (0, "0.000"), (-0.058, "\u22120.058")])
def test_a_gap_never_rounds_onto_zero(value, shown):
    assert bd.num(value, 3, (0,), sign=True) == shown


def test_failure_bars_keep_the_ratio_of_their_counts(sample):
    table = re.search(r"Flagged by code.*?</table>", part(bd.build(sample, sample=True), "failures"), re.S)[0]
    cells = [(float(a), int(b)) for a, b in re.findall(r'<b style="width:([0-9.]+)%"></b></i><span>(\d+)<', table)]
    top = max(v for _, v in cells)
    assert len(cells) > 8 and all(abs(width - 100 * v / top) < 0.06 for width, v in cells)


def test_a_note_ruled_wrong_as_a_whole_is_shown_although_it_has_no_code(sample):
    for w in sample["workers"].values():
        for counts in w["record"]["review_found"].values():
            counts.update(codes={}, whole_narrative_wrong_epochs=0)
    found = next(iter(sample["workers"].values()))["record"]["review_found"]["edge"]
    assert WHOLE_NOTE not in bd.build(sample, sample=True)
    found["whole_narrative_wrong_epochs"] = 3
    page = bd.build(sample, sample=True)
    assert WHOLE_NOTE in page and sum("<span>3</span>" in c for c in row(page, WHOLE_NOTE)) == 1


def test_a_citation_left_out_is_never_listed_as_a_failure(sample):
    for w in sample["workers"].values():
        for found in w["record"]["review_found"].values():
            found["citation_omissions"] = 7
    failures = part(bd.build(sample, sample=True), "failures")
    assert "does not fail an answer when code finds the name in the case file, and does when it does not" in failures and "Ash 7" in failures
    assert not re.search(r'<th scope="row">[^<]*[Cc]itation', failures)


def test_an_accountant_who_sent_nothing_back_and_an_unused_score_are_named(real):
    real["judge"]["accountants"].update(not_returned=["C"], excluded=[ds.COVERAGE])
    text = text_of(bd.build(real))
    assert "Accountant C: no grades file yet." in text and "Grades of accountant C No grades file yet" in text and "not returned" not in text
    assert "Narrative coverage is not used in any claim" in text


def test_text_from_the_report_is_escaped(sample):
    sample["not_available"]["<script>x"] = "<img src=x>"
    sample["freezes"]["first"]["archive_url"] = "javascript:alert(1)"
    sample["judge"]["accountants"]["accountants"]["A"]["connection"] = "<img src=y>"
    page = bd.build(sample, sample=True)
    assert "<img" not in page and "<script>x" not in page and "javascript:" not in page


def test_public_text_rules(sample):
    for name in ("build_dashboard.py", "dashboard_sample.py"):
        data = (SCRIPTS / name).read_bytes()
        assert b"\r" not in data and not BANNED.search(data.decode("utf-8")) and not re.search(DASHES, data.decode("utf-8"))
    assert not re.search(DASHES, text_of(bd.build(sample, sample=True, scan=ds.sample_scan())))


def template_table(payload):
    page = part(bd.build(payload, sample=True), "recon")
    return next(t for t in re.findall(r"<table.*?</table>", page, re.S) if "Cases the fixed template passed" in t)


def test_the_template_table_stands_under_the_kinds_of_case():
    heads = re.findall(r'<th scope="col"[^>]*>(.*?)</th>', template_table(ds.sample_payload()), re.S)
    assert [re.sub("<[^>]+>", "", h) for h in heads] == [
        "Line", "All cases", "Standard", "Edge", "Adversarial", "Hard (edge and adversarial together)"]


def test_each_reading_of_the_template_has_its_own_line(monkeypatch):
    monkeypatch.setattr(bd, "check_counts", lambda payload: None)  # no run has 7,777 cases
    payload = ds.sample_payload()
    blind = payload["template"]["log"]["figures"]["route_blind"]
    audit = copy.deepcopy(blind)
    audit["all"]["passed"] = 7777
    payload["template"]["record"] = {"figures": {"review_settled": blind, "audit_adjusted": audit}}
    rows = [r for r in re.findall(r"<tr.*?</tr>", template_table(payload), re.S) if "7777" in r]
    assert len(rows) == 1 and bd.e(bd.AUDIT) in rows[0] and "older" not in rows[0]


def test_a_scan_file_that_holds_nothing_is_refused(tmp_path, capsys):
    report, scan = tmp_path / "report.json", tmp_path / "scan.json"
    report.write_text(json.dumps(ds.sample_payload()), encoding="utf-8")
    scan.write_text("null", encoding="utf-8")
    assert bd.main(["--report", str(report), "--scan", str(scan), "--out", str(tmp_path / "page.html")]) == 3
    assert "the scan file is empty" in capsys.readouterr().err


def test_the_counts_of_the_review_name_their_unit():
    page = part(bd.build(ds.sample_payload(), sample=True), "failures")
    assert "Found by the accountant, counted in findings unless the row says notes." in page
    assert "Flagged by code, counted in tries. Each model had 800." in page
    assert "Found by the accountant, counted in answers" not in page


# --- Each figure under words that are true ----------------------------------------------------------

@pytest.mark.parametrize("option", ["--report", "--scan"])
def test_the_page_never_replaces_a_file_it_is_built_from(real, tmp_path, capsys, option):
    src, scan = tmp_path / "r.json", _score_file(tmp_path, bd.h3.WORKERS, real["freezes"]["first"]["manifest_sha256"])
    src.write_text(json.dumps(real), encoding="utf-8")
    source = src if option == "--report" else scan
    before = source.read_bytes()
    link, folder = tmp_path / "second-name.html", tmp_path / "sub"
    os.link(source, link)
    folder.mkdir()
    for out in (source, folder / ".." / source.name, link):
        assert bd.main(["--report", str(src), "--scan", str(scan), "--out", str(out)]) == 3, out
        assert f"--out names the {option} file, which the page may not replace" in capsys.readouterr().err
        assert source.read_bytes() == before
    old = tmp_path / "old.html"
    old.write_text("an older page", encoding="utf-8")
    assert bd.main(["--report", str(src), "--scan", str(scan), "--out", str(old)]) == 0 and "an older page" not in old.read_text(encoding="utf-8")


def test_the_gap_of_the_lower_score_stands_once_under_each_pair(sample):
    rows = _tables(part(bd.build(sample, sample=True), "predictions"))[-1][1]
    pair = ["Correct answer", "Nothing made up", "Reconciling items", "Complete answer", "Lower of nothing made up and reconciling items"]
    assert [label for label, _ in rows] == ["Fir against Elm Fir minus Elm", *pair, "Ash against Oak Ash minus Oak", *pair, "Ash against Fir Ash minus Fir", *pair]


def test_the_h3_picture_reaches_the_gap_that_stands_beside_it(sample):
    block = next(b for b in (sample["h3"], *sample["h3"].get("readings", {}).values()) if "beside" in b)
    for s in block["steps"]:
        s.update(mean=0.1, ci95=[-0.1, 0.2], holds=True)
    aside = block["beside"]["faithfulness_steps"]
    for s in aside:
        s.update(mean=0.1, ci95=[-0.1, 0.2])
    aside[0].update(mean=0.5, ci95=[0.2, 0.93])
    table = part(bd.build(sample, sample=True), "predictions").split("<table")[-1]
    assert "+0.930" in table and re.search(r"[+]1[.]0<", table) and not re.search(r"[+]0[.][2-8]<", table)  # the end of the scale lies past 0.93


def test_no_rule_is_claimed_about_the_width_of_an_interval(sample):
    assert "wider its interval" not in bd.build(sample, sample=True)


def test_the_words_give_the_unit_of_every_mean(sample):
    text = text_of(bd.build(sample, sample=True))
    assert "only tries with a readable answer that the AI grader gave a readable score" in text
    assert "count a try with no readable answer as 0" in text
    broken = {"w1": 2, "w2": 7, "w3": 1, "w4": 4}
    assert {k: w["log"]["epochs"]["all"]["format_break_epochs"] for k, w in sample["workers"].items()} == broken
    assert "14 of the 3,200 tries gave no readable answer. They count as wrong." in text  # 2 + 7 + 1 + 4


def test_a_score_no_claim_may_use_is_marked_in_the_table_of_the_accountants(sample):
    trust = part(bd.build(sample, sample=True), "trust")
    rows = {label for label, _ in _tables(trust)[1][1]}
    assert "Accountant A and the AI grader Narrative coverage in no claim" in rows and "Accountant A and the AI grader Narrative grounding" in rows
    assert "Narrative coverage is not used in any claim, because the two AI graders did not agree well enough (below 0.60)." in text_of(trust)


@pytest.mark.parametrize("pairs, every, words", [
    ((41, 160), (41, 3186), "the share of pairs crossed"), ((40, 160), (801, 3200), "the share of all graded answers crossed"),
    ((41, 160), (801, 3200), "the share of pairs and the share of all graded answers crossed")])
def test_the_stop_names_the_rate_that_crossed_and_marks_both_scores(sample, pairs, every, words):
    # 41 of 160 and 801 of 3,200 lie above a quarter; 40 of 160 is a quarter exactly and does not cross
    judge = sample["judge"]
    for key, (tagged, of) in (("pair_rate", pairs), ("generation_rate", every)):
        judge["disagreement"][key] = {"tagged": tagged, "denominator": of, "rate": tagged / of}
    judge["aggregates"]["breaker"]["trip"] = True
    for claim in judge["aggregates"]["claims"].values():
        claim.update(kept=False, reasons=claim["reasons"] + ["circuit breaker tripped"])
    trust = part(bd.build(sample, sample=True), "trust")
    assert f"Both scores are left out: {words} the limit of a quarter that was set before the run." in text_of(trust)
    assert f"too often ({words} the limit of a quarter)" in text_of(trust)
    rows = _tables(trust)[1][1]
    assert len(rows) == 6 and all(label.endswith("in no claim") for label, _ in rows)


def test_a_stop_that_does_not_fit_the_rates_is_refused(sample):
    sample["judge"]["aggregates"]["breaker"]["trip"] = True  # 19 of 160 pairs is below a quarter
    with pytest.raises(bd.DashboardError, match="the stop on the AI grades does not fit"):
        bd.build(sample, sample=True)


def test_ai_scores_without_the_word_on_their_use_are_refused(sample):
    sample["judge"]["aggregates"].pop("claims")
    with pytest.raises(bd.DashboardError, match="does not say which AI scores a claim may use"):
        bd.build(sample, sample=True)


def test_the_words_on_the_readings_say_what_each_takes_and_leaves(sample):
    text = text_of(bd.build(sample, sample=True))
    recon = text_of(part(bd.build(sample, sample=True), "recon"))
    assert "An answer still fails there when code flagged it or when no review can settle the question." in recon
    assert "none removes the code FM-000" in recon and "counts all of those as right" not in recon
    assert "Leaving a name out does not fail the answer when code finds it in the case file." in recon
    assert "when the check of that time (P12) or the accountant found a name left out" in recon and "today's check finds more" in recon
    assert "with every FM-000: that code is never removed" in text


def test_the_most_common_answer_is_explained_as_the_code_takes_it(sample):
    text = text_of(part(bd.build(sample, sample=True), "agree"))
    assert "When two answers are equally common, one that is not right is taken before one that is." in text and "No other check counts here." in text
    assert "0.5 means that more agreement did not tell right answers from wrong ones here, not that agreement carries no information." in text
    assert "tells you nothing" not in text


def test_the_score_never_stands_without_its_other_readings(sample):
    w = _by_name(sample, "Ash")
    w["record"]["figures"]["audit_adjusted"]["all"].update(passed=149, rate=149 / 200)
    w["record"]["figures"]["review_settled"]["all"]["before_d_r9"].update(passed=131, rate=131 / 200)
    w["log"]["figures"]["route_blind"]["all"].update(passed=164, rate=164 / 200)
    w["log"]["citation_pass4"]["all"].update(passed=152, rate=152 / 200)
    w["log"]["epochs"]["all"].update(routed_epochs=480, routing_rate=0.6)
    page = bd.build(sample, sample=True)
    result = _tables(part(page, "result"))[0][1]
    assert result[0][1][-1] == ("Beside it: 164 at the upper limit, 149 without the checker's own errors, 131 under the older citation rule, "
                                "152 with no citation left out. Code sent 60.0% of the tries to the accountant.")
    assert part(page, "result").count('class="beside"') == 4 and part(page, "kinds").count('class="beside"') == 16


def test_the_notes_ruled_wrong_stand_beside_the_notes_read(sample):
    for w in sample["workers"].values():
        w["record"]["review_found"]["all"]["whole_narrative_wrong_epochs"] = 9
        w["record"]["record_tables"]["all"]["narrative_members_by_class"] = {"routed": 300, "fm_coded": 7, "narrative_only": 50}
    failures = part(bd.build(sample, sample=True), "failures")
    assert dict(_tables(failures)[2][1])[WHOLE_NOTE] == ["9 of 357 read"] * 4  # 300 + 7 + 50
    assert "compare these counts only beside the notes read" in text_of(failures)
    _by_name(sample, "Elm")["record"].pop("record_tables")
    page = bd.build(sample, sample=True)
    assert dict(_tables(part(page, "failures"))[2][1])[WHOLE_NOTE] == ["9 of 357 read", "9", "9 of 357 read", "9 of 357 read"]
    assert "Count of notes read, Elm" in part(page, "missing")


def test_the_faults_of_the_scoring_code_are_said_beside_the_corrections(sample):
    recon = part(bd.build(sample, sample=True), "recon")
    assert "Known faults of the scoring code are listed in DEVIATIONS.md , with corrected figures beside the official ones." in text_of(recon)
    assert f'{bd.REPO_URL}/blob/main/DEVIATIONS.md' in recon and "change verdicts of the accountant" in recon


def test_a_report_without_the_pooled_estimate_still_shows_it(sample):
    sample["review_limits"]["missed_errors"].pop("pooled")
    page = text_of(bd.build(sample, sample=True))
    assert "At one common rate for all models it is about 45, with a range of" in page and "at one common rate 45, range" in page


def test_the_second_look_names_every_condition_of_its_rule(sample):
    trust = text_of(part(bd.build(sample, sample=True), "trust"))
    assert "when the sample holds at least 10 notes first ruled right and 10 first ruled wrong, and the lower end of the interval reaches 0.60" in trust
    assert "Without 10 of each it is not confirmed, whatever kappa is" in trust
    assert "when the whole run has fewer than 10 notes first ruled wrong, it is confirmed if no note first ruled right was then ruled wrong" in trust


def test_missing_data_is_never_shown_as_0(sample):
    elm = _by_name(sample, "Elm")
    elm["consistency"] = None
    for w in sample["workers"].values():
        if w is not elm:
            w["consistency"]["subsets"]["all"].update(fm007=0)
    page = bd.build(sample, sample=True)
    row_ = dict(_tables(part(page, "failures"))[3][1])["Same answer every time, at least one try marked wrong by code FM-007"]
    assert row_ == ["0", "Not given", "0", "0"] and "Count of FM-007, Elm" in part(page, "missing")
    assert "Not tested for Elm." in text_of(page.split('class="toc"')[0]) and "Prediction H4 for Elm" in part(page, "missing")
    for x in sample["h2"]["per_model"].values():
        x.pop("real_error")
    with pytest.raises(KeyError):
        bd.build(sample, sample=True)


@pytest.mark.parametrize("change", [
    lambda w: w["log"]["figures"]["route_blind"]["all"].update(passed=201, rate=201 / 200),
    lambda w: w["log"]["figures"]["route_blind"]["all"].update(passed=-1, rate=-1 / 200),
    lambda w: w["record"]["figures"]["review_settled"]["edge"]["before_d_r9"].update(passed=2.5, rate=2.5 / 30),
    lambda w: w["log"]["citation_pass4"]["edge"].update(passed=31, rate=31 / 30),
    lambda w: w["log"]["epochs"]["all"]["fm_codes"].update({"FM-001": 801}),
    lambda w: w["log"]["epochs"]["all"]["fm_codes"].update({"FM-001": -1}),
    lambda w: w["log"]["epochs"]["all"].update(routed_epochs=801, routing_rate=801 / 800),
    lambda w: w["log"]["epochs"]["all"].update(routing_rate=0.01),
    lambda w: w["log"]["epochs"]["all"].update(format_break_cases=201),
    lambda w: w["record"]["review_found"]["all"].update(whole_narrative_wrong_epochs=801),
    lambda w: w["record"]["review_found"]["all"].update(citation_omissions=-3),
    lambda w: w["record"]["fm008_by_subset"].update(edge=31),
    lambda w: w["consistency"]["subsets"]["edge"]["calibration"][3].update(correct=999),
    lambda w: w["second_look"].update(disagreements=41),
])
def test_a_count_that_cannot_be_is_refused(sample, change):
    bd.build(sample, sample=True)
    change(_by_name(sample, "Fir"))
    with pytest.raises(bd.DashboardError, match="holds a count that cannot be|does not fit its count"):
        bd.build(sample, sample=True)


def test_a_model_is_named_by_its_id(sample):
    sample["h2"]["per_model"][ds.PRIMARY]["label"] = "Somebody Else"
    sample["h1"]["label"] = "Somebody Else"
    assert "Somebody Else" not in bd.build(sample, sample=True)


def test_a_scanner_tested_on_no_transcript_shows_no_count(sample):
    scan = ds.sample_scan()
    scan["scanner_counts"]["refusal_classifier"]["sample/ash"].update(yes=77)
    none = {"count": 0, "n": 0, "ci95": None}
    scan["scanner_accuracy"]["refusal_classifier"] = {"labeled": 20, "not_scanned": 20, "no_answer": 0, "agreement": none, "yes_found": none, "not_yes_kept": none}
    page = bd.build(sample, sample=True, scan=scan)
    rows = [label for label, _ in _tables(part(page, "trust"))[-1][1]]
    after = _tables(part(page, "trust"))[-1][1][rows.index("Refusals to answer") + 1]
    assert after[0].startswith("Not validated, no counts shown") or after[1][0].startswith("Not validated, no counts shown")
    assert ">77<" not in page and rows.count("Elm") == 1  # only under the commands that do not exist
    assert "refusals to answer Not validated, no counts shown" in text_of(part(page, "missing"))


def test_the_made_up_figures_agree_with_each_other(sample):
    kinds = ("synthetic", "edge", "adversarial")
    for label, w in sample["workers"].items():
        log, record, both = w["log"], w["record"], w["consistency"]["subsets"]
        for s in ("all", *kinds, "difficulty_bearing"):
            x = log["epochs"][s]
            assert x["fm_codes"].get("FM-000", 0) == x["format_break_epochs"], s
            assert record["figures"]["review_settled"][s]["passed"] <= log["figures"]["route_blind"][s]["passed"] <= both[s]["modal_correct"], s
        for parts, whole in ((kinds, "all"), (kinds[1:], "difficulty_bearing")):
            assert sum(both[s]["fm007"] for s in parts) == both[whole]["fm007"]
            assert sum(record["fm008_by_subset"][s] for s in parts) == record["fm008_by_subset"][whole]
            assert sum(log["epochs"][s]["format_break_epochs"] for s in parts) == log["epochs"][whole]["format_break_epochs"]
        h2, codes = sample["h2"]["per_model"][w["model"]], log["epochs"]["adversarial"]["fm_codes"]
        for c in ("FM-000", "FM-001", "FM-005", "FM-006", "FM-015"):
            assert h2["real_error"].get(c, 0) + h2["extractor_error"].get(c, 0) == codes.get(c, 0), (label, c)
    assert sum(w["second_look"]["drawn"] for w in sample["workers"].values()) == 160


def test_each_rate_with_an_interval_shows_it_and_the_page_builds_without(sample):
    w = _by_name(sample, "Ash")
    w["log"]["epochs"]["all"].update(format_break_epochs=2, format_break_rate=2 / 800, format_break_ci95=[0.0111, 0.0222], format_break_cases=2,
                                     format_break_cases_ci95=[0.0333, 0.0444])
    judge = sample["judge"]
    judge["disagreement"]["pair_rate"]["ci95"] = [0.0555, 0.1666]
    judge["disagreement"]["generation_rate"]["ci95"] = [0.0077, 0.0088]
    judge["resolution"]["resolution"]["ci95"] = [0.3131, 0.9191]
    page = bd.build(sample, sample=True)
    rows = dict(_tables(part(page, "failures"))[1][1])
    assert rows["Tries"][0] == "2 of 800 0.3% 1.1% to 2.2%" and rows["Cases with at least one"][0] == "2 of 200 1.0% 3.3% to 4.4%"
    trust = text_of(part(page, "trust"))
    assert "95% interval 31.3% to 91.9%" in trust and "95% interval 0.8% to 0.9%" in trust and re.search(r"on 19 of 160 pairs \(11[.]9%, 95% interval 5[.][56]% to 16[.]7%\)", trust)
    for x in sample["workers"].values():
        for row_ in x["log"]["epochs"].values():
            for key in ("format_break_ci95", "format_break_cases", "format_break_cases_ci95"):
                row_.pop(key)
    for block in (judge["disagreement"]["pair_rate"], judge["disagreement"]["generation_rate"], judge["resolution"]["resolution"]):
        block.pop("ci95")
    page = bd.build(sample, sample=True)
    rows = dict(_tables(part(page, "failures"))[1][1])
    assert rows["Tries"][0] == "2 of 800 0.3%" and "Cases with at least one" not in rows
    assert "on 19 of 160 pairs (11.9%)." in text_of(part(page, "trust"))
