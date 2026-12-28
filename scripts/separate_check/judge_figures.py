"""The figures that come from the judges' replies, the second look and the naming check, computed a second time.

Written from the registered text only (PRE-REGISTRATION-PHASE-1.md, docs/DECISIONS.md and the published formulas) by
an AI coding assistant that was given the file formats and not the project's code. Changed afterwards, by someone who
knew the code: settings were taken out where the registered text leaves one reading, and the figures without defect
epochs, the interval with cases drawn at random and the counts per judge were added. Later the ungraded outputs, the
drawn counts taken from the drawn units and the interval of two constant judges were added. The random draws are made
the way the report makes them (Python's random.Random with the recorded seed), because two different sets of draws
never give the same limit. Everything computed from the draws is this file's own. Standard library only.

    judge(generations, units, drawn, seed, resamples)     the gate, the breaker, the queue, the means
    second_look(first, second, seed, resamples)           per worker run
    blinding(pairs, chance)                               the naming check
"""
import math
import random
from collections import Counter, defaultdict
from fractions import Fraction
from statistics import NormalDist

GROUND, COVER = "faithfulness.narrative_grounding", "completeness.narrative_coverage"
DIMS = (GROUND, COVER)
Z = NormalDist().inv_cdf(0.975)
SUBSETS = {"all": None, "synthetic": {"synthetic"}, "edge": {"edge"}, "adversarial": {"adversarial"},
           "difficulty_bearing": {"edge", "adversarial"}}
STRATA = ("both", "code_review", "narrative_sweep")
TAGS = ("disagreement_over_1_point", "grader_low_confidence", "calibrator_low_confidence", "grader_reply_failed",
        "calibrator_reply_failed")
FLIPS = tuple(f"{a}_to_{b}" for x in ("wrong", "correct") for a, b in (("citation_omission", x), (x, "citation_omission")))


# ---------------------------------------------------------------- distributions

def betainc(a, b, x):
    """Regularised incomplete beta I_x(a, b), continued fraction (modified Lentz)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    if x > (a + 1) / (a + b + 2):
        return 1.0 - betainc(b, a, 1.0 - x)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)) / a
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 100000):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            step = c * d
            h *= step
        if abs(step - 1.0) < 1e-16:
            break
    return front * h


def beta_quantile(p, a, b):
    """x with I_x(a, b) = p. Bisection on log x, so a tiny x keeps its precision."""
    lo, hi = -745.0, 0.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if betainc(a, b, math.exp(mid)) < p:
            lo = mid
        else:
            hi = mid
    return math.exp((lo + hi) / 2)


def f_quantile_975(d1, d2):
    """Upper 2.5 percent point of F(d1, d2): z = d2/(d1 F + d2) is Beta(d2/2, d1/2) with lower tail 0.025."""
    z = beta_quantile(0.025, d2 / 2, d1 / 2)
    return d2 * (1 - z) / (d1 * z)


def t_quantile_975(df):
    return math.sqrt(f_t(df))


def f_t(df):
    """The square of a two-sided 95% t is F(1, df) at 0.95."""
    z = beta_quantile(0.05, df / 2, 0.5)
    return df * (1 - z) / z


def clopper_pearson(x, n):
    lo = 0.0 if x == 0 else beta_quantile(0.025, x, n - x + 1)
    hi = 1.0 if x == n else 1.0 - beta_quantile(0.025, n - x, x + 1)
    return lo, hi


# ---------------------------------------------------------------- agreement statistics

def mean_squares(rows):
    """Two-way layout, exact sums (scores are integers)."""
    n, k = len(rows), len(rows[0])
    total = sum(sum(r) for r in rows)
    corr = Fraction(total * total, n * k)
    ss_t = sum(v * v for r in rows for v in r) - corr
    ss_r = Fraction(sum(sum(r) ** 2 for r in rows), k) - corr
    ss_c = Fraction(sum(sum(r[j] for r in rows) ** 2 for j in range(k)), n) - corr
    ss_e = ss_t - ss_r - ss_c
    return n, k, ss_r / (n - 1), ss_c / (k - 1), ss_e / ((n - 1) * (k - 1))


UNDEF = {"estimate": None, "lo": None, "hi": None}


def icc_a1(rows):
    """McGraw and Wong 1996, ICC(A,1), two-way model, with its 95% interval (Satterthwaite df)."""
    if len(rows) < 2:
        return dict(UNDEF)
    n, k, msr, msc, mse = mean_squares(rows)
    den = msr + (k - 1) * mse + Fraction(k, n) * (msc - mse)
    if den == 0:
        return dict(UNDEF)
    rho = (msr - mse) / den
    if rho == 1:  # MSE = MSC = 0: both limits equal 1 for every F, though the df is 0/0
        return {"estimate": 1.0, "lo": 1.0, "hi": 1.0}
    if msr == 0 and mse == 0:  # two constant, unequal columns: both limits have the numerator 0 for every F
        return {"estimate": 0.0, "lo": 0.0, "hi": 0.0}
    a = k * rho / (n * (1 - rho))
    b = 1 + k * rho * (n - 1) / (n * (1 - rho))
    vden = (a * msc) ** 2 / (k - 1) + (b * mse) ** 2 / ((n - 1) * (k - 1))
    if vden == 0:
        return {"estimate": float(rho), "lo": None, "hi": None}
    v = float((a * msc + b * mse) ** 2 / vden)
    if v <= 0:
        return {"estimate": float(rho), "lo": None, "hi": None}
    R, C, E = float(msr), float(msc), float(mse)
    f1, f2 = f_quantile_975(n - 1, v), f_quantile_975(v, n - 1)
    rest = k * C + (k * n - k - n) * E
    return {"estimate": float(rho), "lo": n * (R - f1 * E) / (f1 * rest + n * R),
            "hi": n * (f2 * R - E) / (rest + n * f2 * R)}


def icc_c1(rows):
    """McGraw and Wong 1996, ICC(C,1), exact F interval."""
    if len(rows) < 2:
        return dict(UNDEF)
    n, k, msr, msc, mse = mean_squares(rows)
    if msr + (k - 1) * mse == 0:
        return dict(UNDEF)
    est = float((msr - mse) / (msr + (k - 1) * mse))
    if mse == 0:
        return {"estimate": est, "lo": 1.0, "hi": 1.0}
    f = float(msr / mse)
    d1, d2 = n - 1, (n - 1) * (k - 1)
    fl, fu = f / f_quantile_975(d1, d2), f * f_quantile_975(d2, d1)
    return {"estimate": est, "lo": (fl - 1) / (fl + k - 1), "hi": (fu - 1) / (fu + k - 1)}


def mean_interval(values, kind, clip=None):
    n = len(values)
    if n == 0:
        return {"mean": None, "lo": None, "hi": None}
    exact = [Fraction(v) for v in values]
    m = sum(exact) / n
    if n < 2:
        return {"mean": float(m), "lo": None, "hi": None}
    se = math.sqrt(sum((v - m) ** 2 for v in exact) / (n - 1) / n)
    q = t_quantile_975(n - 1) if kind == "t" else Z
    lo, hi = float(m) - q * se, float(m) + q * se
    if clip:
        lo, hi = max(clip[0], lo), min(clip[1], hi)
    return {"mean": float(m), "lo": lo, "hi": hi}


def kappa(pairs):
    """Cohen's kappa of two yes/no readings, exact. None when the expected agreement is 1."""
    n = len(pairs)
    yes_1, yes_2 = sum(a for a, _ in pairs), sum(b for _, b in pairs)
    chance = yes_1 * yes_2 + (n - yes_1) * (n - yes_2)          # n^2 times the expected agreement
    return Fraction(n * sum(a == b for a, b in pairs) - chance, n * n - chance) if n * n != chance else None


def kappa_with_draws(pairs, seed, resamples):
    """Kappa, its 95% limits over units drawn at random with replacement, and the draws where it is undefined (each
    counts as 0)."""
    if not pairs:
        return None, None, None, 0
    rng, values = random.Random(seed), []
    for _ in range(resamples):
        values.append(kappa(rng.choices(pairs, k=len(pairs))))
    undefined = sum(v is None for v in values)
    values = sorted(Fraction(0) if v is None else v for v in values)
    if kappa(pairs) is None:
        return None, None, None, undefined
    return (float(kappa(pairs)), float(values[math.floor(0.025 * resamples)]),
            float(values[math.ceil(0.975 * resamples) - 1]), undefined)


def icc_with_draws(cases, seed, resamples):
    """The lower limit of ICC(A,1) with whole cases drawn at random. cases: one list of score pairs per case."""
    rng, values = random.Random(seed), []
    for _ in range(resamples):
        rows = [row for i in rng.choices(range(len(cases)), k=len(cases)) for row in cases[i]]
        if len(rows) < 2:
            continue
        n, k, msr, msc, mse = mean_squares(rows)
        den = msr + (k - 1) * mse + Fraction(k, n) * (msc - mse)
        if den != 0:
            values.append(float((msr - mse) / den))
    values.sort()
    return values[math.floor(0.025 * len(values))] if values else None


# ---------------------------------------------------------------- D-R23 and D-R25, the judges

def at_least(x, limit):
    return x is not None and x >= limit


def parsed(reply):
    return reply is not None and reply["status"] == "parsed"


def flagged(reply):
    return parsed(reply) and any(reply["low_confidence"].get(d) for d in DIMS)


def differ(g, c):
    return parsed(g) and parsed(c) and any(abs(g["scores"][d] - c["scores"][d]) > 1 for d in DIMS)


def worst_case_rows(drawn, dim):
    """drawn: (grader reply, calibrator reply) in unit-id order."""
    rows, grader_low = [], True
    for g, c in drawn:
        gs = g["scores"][dim] if parsed(g) else None
        cs = c["scores"][dim] if parsed(c) else None
        if gs is None and cs is None:
            gs, cs = (0, 3) if grader_low else (3, 0)
            grader_low = not grader_low
        elif gs is None:
            gs = 0 if cs >= 2 else 3
        elif cs is None:
            cs = 0 if gs >= 2 else 3
        rows.append((gs, cs))
    return rows


def break_even(pairs):
    """How many added pairs at the largest possible disagreement take the lower limit below 0.60. None when as many
    added pairs as there are pairs do not."""
    rows = list(pairs)
    for k in range(1, len(pairs) + 1):
        rows.append((0, 3) if k % 2 == 1 else (3, 0))
        if not at_least(icc_a1(rows)["lo"], 0.60):
            return k
    return None


def judge(generations, units, drawn, seed, resamples):
    """generations: model, sample_id, epoch, subset, status, defect_epoch, uid. units: uid -> model, sample_id and the
    grader's reply. drawn: uid -> the calibrator's reply. A reply: status, scores and low_confidence per
    sub-dimension."""
    out = {}
    order = sorted(drawn)
    both = [(units[u]["grader"], drawn[u]) for u in order]
    complete = [u for u in order if parsed(units[u]["grader"]) and parsed(drawn[u])]

    def rates(model):
        mine = lambda u: model is None or units[u]["model"] == model
        pairs = [u for u in complete if mine(u)]
        graded = [u for u in units if mine(u) and parsed(units[u]["grader"])]
        tagged = lambda u: flagged(units[u]["grader"]) or (
            u in drawn and (flagged(drawn[u]) or differ(units[u]["grader"], drawn[u])))
        return {"pair_rate": {"tagged": sum(map(tagged, pairs)), "of": len(pairs)},
                "generation_rate": {"tagged": sum(map(tagged, graded)), "of": len(graded)}}

    for model in (None, *sorted({u["model"] for u in units.values()})):
        for name, r in rates(model).items():
            out[f"breaker|{model or 'all'}|{name}"] = r
    tripped = any(r["of"] and 4 * r["tagged"] > r["of"] for r in rates(None).values())
    out["breaker|tripped"] = {"tripped": tripped}

    for dim in DIMS:
        of = lambda u: (units[u]["grader"]["scores"][dim], drawn[u]["scores"][dim])
        pairs = [of(u) for u in complete]
        a1 = icc_a1(pairs)
        passes = at_least(a1["lo"], 0.60)
        cases = defaultdict(list)
        for u in complete:
            cases[units[u]["sample_id"]].append(of(u))
        out[f"gate|{dim}"] = {
            "icc_a1": a1, "icc_c1": icc_c1(pairs), "pairs": len(pairs), "dropped": len(drawn) - len(pairs),
            "computed": len(pairs) >= 2, "passes": passes, "kept": passes and not tripped,
            "worst_case": icc_a1(worst_case_rows(both, dim)),
            "break_even": break_even(pairs) if passes else 0,
            "mean_difference": mean_interval([g - c for g, c in pairs], "t"),
            "given": {who: [sum(p[i] == score for p in pairs) for score in range(4)]
                      for i, who in enumerate(("grader", "calibrator"))},
            "limit_with_drawn_cases": icc_with_draws([cases[s] for s in sorted(cases)], seed, resamples)}

    tags, items = Counter(), 0
    for u, unit in units.items():
        g, c = unit["grader"], drawn.get(u)
        hit = [t for t, yes in zip(TAGS, (differ(g, c), flagged(g), flagged(c), not parsed(g),
                                          c is not None and not parsed(c))) if yes]
        items += bool(hit)
        tags.update(hit)
    out["queue"] = {"items": items, "units": len(units), **{t: tags[t] for t in TAGS}}

    models = sorted({g["model"] for g in generations})
    subset_of = {g["sample_id"]: g["subset"] for g in generations}
    values, ungraded = defaultdict(lambda: defaultdict(list)), []
    for g in generations:
        reply = units[g["uid"]]["grader"] if g["uid"] in units else None
        if g["status"] == "gradeable" and not parsed(reply):
            ungraded.append(g)      # a failed reply stays missing in both readings and is counted (D-R23)
        for dim in DIMS:
            kinds = {}
            if g["status"] != "gradeable":
                kinds["sensitivity"] = 0
            elif parsed(reply):
                kinds["primary"] = kinds["sensitivity"] = reply["scores"][dim]
            for kind, score in kinds.items():
                values[g["model"], dim, kind][g["sample_id"]].append(score)
                if not g["defect_epoch"]:
                    values[g["model"], dim, kind + "_defect_dropped"][g["sample_id"]].append(score)
    means = {k: {s: Fraction(sum(v), len(v)) for s, v in by.items()} for k, by in values.items()}
    for name, members in SUBSETS.items():
        inside = lambda s: members is None or subset_of[s] in members
        for dim in DIMS:
            for kind in ("primary", "sensitivity", "primary_defect_dropped", "sensitivity_defect_dropped"):
                for model in models:
                    got = {s: v for s, v in means.get((model, dim, kind), {}).items() if inside(s)}
                    out[f"mean|{model}|{name}|{dim}|{kind}"] = {
                        **mean_interval([got[s] for s in sorted(got)], "normal", (0.0, 3.0)), "samples": len(got),
                        "fewer_than_4": sum(len(values[model, dim, kind][s]) < 4 for s in got),
                        "ungraded": sum(g["model"] == model and inside(g["sample_id"]) and not (
                            kind.endswith("_defect_dropped") and g["defect_epoch"]) for g in ungraded)}
            for kind in ("primary", "sensitivity"):
                for i, low in enumerate(models):
                    for high in models[i + 1:]:
                        x, y = means.get((high, dim, kind), {}), means.get((low, dim, kind), {})
                        gaps = [x[s] - y[s] for s in sorted(x) if s in y and inside(s)]
                        out[f"paired|{high}|{low}|{name}|{dim}|{kind}"] = {**mean_interval(gaps, "t"),
                                                                           "samples": len(gaps)}
    return out


# ---------------------------------------------------------------- section 8, the second look

def is_correct(unit):
    return unit["narrative_verdict"] == "none_wrong" and all(
        f["verdict"] == "correct" or (f["verdict"] == "citation_omission" and f["case_file_holds_the_name"])
        for f in unit["findings"].values())


def largest_remainder(slots, sizes):
    """Split slots over strata in proportion to size; ties go to the stratum name that sorts first."""
    total = sum(sizes.values())
    quota = {k: Fraction(slots * v, total) for k, v in sizes.items()}
    got = {k: math.floor(q) for k, q in quota.items()}
    left = slots - sum(got.values())
    for k in sorted(sizes, key=lambda k: (-(quota[k] - got[k]), k))[:left]:
        got[k] += 1
    return got


def plan_draw(sizes_correct, sizes_wrong):
    """Target size and slots of one worker run from its stratum sizes."""
    n_c, n_w = sum(sizes_correct.values()), sum(sizes_wrong.values())
    big = n_c + n_w
    target = min(big, max(100, -(-big // 10)))
    w_slots = min(n_w, 50)
    c_slots = target - w_slots
    split = {}
    for cls, sizes, slots in (("not_correct", sizes_wrong, w_slots), ("correct", sizes_correct, c_slots)):
        part = dict(sizes) if sum(sizes.values()) <= slots else largest_remainder(slots, sizes)
        split.update({f"{cls}|{k}": v for k, v in part.items()})
    return big, target, {"correct": c_slots, "not_correct": w_slots}, split


def second_look(first, second, seed, resamples):
    """first and second: run -> unit id -> narrative_verdict, stratum, and findings by id with verdict and
    case_file_holds_the_name. second holds the drawn units only."""
    out = {}
    for run, mine in first.items():
        again = second.get(run, {})
        sizes = {True: Counter(), False: Counter()}
        for x in mine.values():
            sizes[is_correct(x)][x["stratum"]] += 1
        big, target, _, slots = plan_draw(sizes[True], sizes[False]) if mine else (0, 0, None, {})
        ids = sorted(again)
        a, b = [is_correct(mine[u]) for u in ids], [is_correct(again[u]) for u in ids]
        value, lo, hi, undefined = kappa_with_draws(list(zip(a, b)), seed, resamples)
        lost, gained = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
        flips = Counter(f"{old['verdict']}_to_{again[u]['findings'][f]['verdict']}"
                        for u in ids for f, old in mine[u]["findings"].items())
        if sum(sizes[False].values()) < 10:
            rule, confirmed = "no overturn", lost == 0
        elif sum(a) >= 10 and len(a) - sum(a) >= 10:
            rule, confirmed = "kappa", at_least(lo, 0.60)
        else:
            rule, confirmed = "too few per class", False
        drawn = Counter(f"{'correct' if ok else 'not_correct'}|{mine[u]['stratum']}" for u, ok in zip(ids, a))
        out[run] = {"N": big, "target_n": target, "drawn": len(ids),
                    "slots": {f"{c}|{s}": slots.get(f"{c}|{s}", 0) for c in ("correct", "not_correct") for s in STRATA},
                    "drawn_slots": {f"{c}|{s}": drawn[f"{c}|{s}"] for c in ("correct", "not_correct") for s in STRATA},
                    "first_correct": sum(a), "second_correct": sum(b), "run_correct": sum(sizes[True].values()),
                    "first_not_correct": len(a) - sum(a), "second_not_correct": len(b) - sum(b),
                    "run_not_correct": sum(sizes[False].values()), "rule": "empty" if not mine else rule,
                    "kappa": value, "lo": lo, "hi": hi, "undefined_draws": undefined, "correct_to_not": lost,
                    "not_to_correct": gained, "omission_flips": {f: flips[f] for f in FLIPS},
                    "gate": "second look empty" if not mine else ("confirmed" if confirmed else "review not confirmed")}
    return out


def blinding(pairs, chance):
    """pairs: (name guessed, true name), one per narrative shown."""
    n, x = len(pairs), sum(a == b for a, b in pairs)
    lo, hi = clopper_pearson(x, n)
    return {"n": n, "named_correctly": x, "share": x / n, "lo": lo, "hi": hi, "above_chance": lo > chance}
