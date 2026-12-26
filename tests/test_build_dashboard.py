"""scripts/build_dashboard.py and scripts/dashboard_sample.py: the results page.

The page is built from the made-up sample and from the mock four-worker report of
tests/test_report_figures.py. No evaluation log, record or grade is read.
"""

from __future__ import annotations

import copy
import html
import importlib.util
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest
import test_cpa_compare as tcc
import test_unseal_report as tu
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
                   "not_available"}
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
    return payload


def test_the_sample_has_the_shape_of_the_real_report(sample, real):
    assert sample.pop("sample") is True and "sample" not in real
    assert _shape_gaps(sample, real) == []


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


def test_the_opening_sentence_follows_the_counts(sample):
    _set_passed(sample, [150, 150, 120, 100], [[0.68, 0.81], [0.68, 0.81], [0.53, 0.67], [0.43, 0.57]])
    text = text_of(bd.build(sample, sample=True))
    assert "Ash and Elm got the most cases right on every try: 150 of 200" in text
    assert "Oak got the fewest: 100." in text and "overlap" not in text.split("Schedule B")[0]
    _set_passed(sample, [150, 100, 145, 120], [[0.68, 0.81], [0.43, 0.57], [0.65, 0.79], [0.53, 0.67]])
    text = text_of(bd.build(sample, sample=True))
    assert "The intervals of Ash and Fir overlap, so their order could change in another run." in text
    _set_passed(sample, [90, 150, 145, 120], [[0.38, 0.52], [0.68, 0.81], [0.65, 0.79], [0.53, 0.67]])
    assert "Ash, the main model, got the fewest: 90." in text_of(bd.build(sample, sample=True))
    _set_passed(sample, [100, 100, 145, 120], [[0.43, 0.57], [0.43, 0.57], [0.65, 0.79], [0.53, 0.67]])
    assert "Ash, the main model, and Elm got the fewest: 100." in text_of(bd.build(sample, sample=True))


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
    w = _by_name(sample, "Elm")
    w["consistency"]["subsets"]["difficulty_bearing"].update(auc=0.9, ci95=None, undefined_because="CI undefined: fewer than 2 wrong samples")
    w["consistency"]["h4"].update(supported=False, difficulty_bearing_not_testable=True)
    page = bd.build(sample, sample=True)
    assert "Elm : this could not be tested on hard cases." in text_of(page)
    assert "no interval: fewer than 2 wrong samples" in part(page, "agree")


@pytest.mark.parametrize("untestable, supported, words", [
    (True, True, "the standard cases could not be tested, so this is one-sided"),
    (False, False, "Oak : it already said something on standard cases and it was not shown to say anything on hard cases"),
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
    order = sorted(sample["workers"].values(), key=lambda w: -w["record"]["figures"]["review_settled"]["all"]["passed"])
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
    counts, shares, routed = tables("recon")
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
    assert dict(shares[1]) == {k: [" ".join(_share(f)[1:]) for f in v] for k, v in readings.items()}
    assert dict(routed[1])["All cases"] == [_round(100 * w["log"]["epochs"]["all"]["routing_rate"], 1) + "%" for w in order]


def test_schedule_e_shows_the_counts_of_each_subset(seen):
    order, tables = seen
    shown = tables("failures")
    assert len(shown) == 15
    for i, s in enumerate(("all", "synthetic", "edge", "adversarial", "difficulty_bearing")):
        code, review, across = (dict(rows) for _, rows in shown[3 * i:3 * i + 3])
        found = [w["record"]["review_found"][s] for w in order]
        want = {}
        for source, rows in ((([w["log"]["epochs"][s]["fm_codes"] for w in order]), code), ([f["codes"] for f in found], review)):
            for c in {c for counts in source for c in counts}:
                want = rows.pop(f"{bd.CODES[c]} {c}")
                assert want == [str(counts.get(c, 0)) for counts in source]
        assert not code and review == {"A wrong statement found by reading the whole note": [str(f["whole_narrative_wrong_epochs"]) for f in found]}
        assert across == {"Same wrong answer every time FM-007": [str(w["consistency"]["subsets"][s]["fm007"]) for w in order],
                          "Right on some tries, not on all FM-008": [str(w["record"]["fm008_by_subset"][s]) for w in order]}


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
    label, cells = _tables(part(page, "trust"))[0][1][0]
    assert (label, cells[:4]) == ("Fir", ["40", "2", "undefined", "no interval"]) and "Fir" not in part(page, "missing")


def test_an_interval_just_under_the_bar_never_prints_as_the_bar(sample):
    _by_name(sample, "Fir")["second_look"].update(ci_lower=0.597)
    assert "0.59 to 0.97" in part(bd.build(sample, sample=True), "trust")


def test_the_stop_on_the_ai_grades_leaves_out_both_scores(sample):
    agg = sample["judge"]["aggregates"]
    agg["breaker"]["trip"] = True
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
    sample["template"]["record"] = {"figures": {"review_settled": figures}}
    text = text_of(bd.build(sample, sample=True))
    assert "Only Fir got more cases right than the template." in text and "only partly blind" in text


def test_what_nobody_read_is_said(sample):
    recon = text_of(part(bd.build(sample, sample=True), "recon"))
    assert "is read by no one, so a mistake in it counts as right" in recon and "about 130 of each model's 800 answers" in recon


def test_a_late_or_missing_archive_shows(sample):
    sample["freezes"]["first"].update(archive_url="https://web.archive.org/web/1/https://example.org/x", archive_date="2026-12-25")
    sample["incomplete"] = ["the second freeze commit's archive URL"]
    page = bd.build(sample, sample=True)
    assert "archived copy</a> of 2026-12-25" in page and "The second freeze commit&#x27;s archive URL" in part(page, "missing")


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
    assert "A wrong statement found by reading the whole note" not in bd.build(sample, sample=True)
    found["whole_narrative_wrong_epochs"] = 3
    page = bd.build(sample, sample=True)
    assert "A wrong statement found by reading the whole note" in page and sum("<span>3</span>" in c for c in row(page, "A wrong statement found by reading the whole note")) == 1


def test_a_citation_left_out_is_never_listed_as_a_failure(sample):
    for w in sample["workers"].values():
        for found in w["record"]["review_found"].values():
            found["citation_omissions"] = 7
    failures = part(bd.build(sample, sample=True), "failures")
    assert "does not fail an answer, so it is counted apart" in failures and "Ash 7" in failures
    assert not re.search(r'<th scope="row">[^<]*[Cc]itation', failures)


def test_an_accountant_who_sent_nothing_back_and_an_unused_score_are_named(real):
    real["judge"]["accountants"].update(not_returned=["C"], excluded=[ds.COVERAGE])
    text = text_of(bd.build(real))
    assert "Accountant C was sent a page and has not returned grades." in text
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
    assert not re.search(DASHES, text_of(bd.build(sample, sample=True)))
