# The separate check

The results of the evaluation run are computed once by the report scripts. Before they are printed, a second program works the same figures out again and the two are compared. This page says what is compared, how close the two must be, what the check cannot see, and what happens when they differ. It was written on 2026-12-27, before the judge queue was built, before any review-settled figure of the run was computed and before any sealed grade was opened (decision D-R30).

## The order

1. The record of the judge queue is committed.
2. The separate check runs. It prints the name of each family of figures, how many values were compared, and `match` or `MISMATCH`. Then it prints a line for each part that is left out, with the reason. It prints no figure and no model.
3. Only when every family matches, the unseal command runs and prints the results.

```
python scripts/separate_check/check.py --detail FILE -- OPTIONS OF THE UNSEAL COMMAND
```

The options after `--` are the ones the unseal command gets, without `--json`. Exit code 0 means that every family matches, 1 that at least one does not, and 3 that the check refused, stopped, or could not write `FILE`.

The frozen package has three faults that this check would report. `DEVIATIONS.md` discloses them, the registered figure stays the official one, and the corrected figure is published beside it.

1. When an output keeps a correctness code, its correctness score can differ from section 6 (two rows of 2026-12-26).
2. When the audit takes an FM-015 away, the reconciling-items score gives partial credit for any known item (row of 2026-12-27 on three smaller places).
3. A difference between two models of exactly one standard error can be lost to rounding (row of 2026-12-27 on that clause of H3).

The second program first works out the whole report as section 6 asks. If any family differs, it works out the whole report again with the first two faults taken over, and that second calculation decides every family, also those that matched at first. One calculation has to fit the whole report, so a disclosed fault in one family cannot hide an error in another. A family that needs a fault says so in its line, for example `match with the correctness fault that DEVIATIONS.md discloses`. The third fault is recognized by an exact calculation. If a family still differs, its line says `MISMATCH`, and `FILE` names what differs in the second calculation.

The check knows which rows must be there. It takes them from the options, the logs, the frozen record and the sealed folder, not from the report. A row that is missing, doubled or not due is a mismatch.

The check runs the real unseal step inside itself, so the results exist for a moment in a temporary folder that is deleted at the end. The author cannot see them there without a deliberate step. If the check is stopped by force, that folder (its name starts with `separate-check-`) is deleted unread. `FILE` must lie outside this repository. It is written only when there is something to say: the names of the values that differ, what the reason of a refusal is about, or kinds of warnings. Every sentence in it is a fixed one of the check, so it holds no value and no words of an error message. It can name a model, so it is read only when the check does not end with a match.

## What is compared

| Group | Families |
|---|---|
| From the logs alone | which log and model stand behind each label, passes on the route-blind and code-only readings, citation-pass^4 with its counts, error codes, format breaks with their intervals, outputs sent to review, agreement between the four tries, H4 |
| With the review record | content-pass^4 (review-settled and audit-adjusted, each also under the old citation rule and without the tries a known fault hit), the share of single tries that pass (review-settled and audit-adjusted, under the present rule), mean scores, errors the review found, verdicts on the errors the code found, rulings on the findings by route and by source, narratives of each class and how many were ruled wrong, results per kind of adversarial case |
| With the amended record | the same figures again with the recorded amendments |
| Predictions | H1, H2 and H3, each step of H3 and the figures printed beside it |
| Checks on the review | the second look (kappa and its limits, the drawn counts, the gate) and the naming check |
| The judges | the sealed plan against the logs (which outputs were sent, under which worker, case and try), reliability, circuit breaker, queue counts, the rates with their intervals, mean scores, differences between models |

Counts, verdicts and gates must be equal. Other numbers may differ by at most 0.000000001. The limits of a normal interval may differ by at most 0.0001, because the frozen package multiplies by 1.96 and section 9 gives 1.959964. Text is not compared.

## Where the second program comes from

`run_figures.py` and `judge_figures.py` were first written by an AI coding assistant from the registered text: the pre-registration, the rulings and the settlement table. It was given the format of the files and not the code of this project. On the development pilot its figures and the project's figures were then compared, and each difference was explained. On made-up records the figures of the judges were compared in the same way.

After that the two files were changed by a second assistant that knew the project's code. So they are not fully independent any more. The changes are:

- Settings were taken out where the registered text leaves one reading.
- The modal answer follows the registered code. Section 6 does not give the exact rule, and the first version read it in another way. `DEVIATIONS.md` (row of 2026-12-27) says what the rule of the code counts.
- The random draws of the bootstrap are made in the same way as in the report, with the recorded seeds. Two sets of draws made in different ways never give the same limits. What is computed from the draws is the second program's own.
- The first two faults listed above can be switched on for the second calculation. The rules for them were written from the code and from their rows in `DEVIATIONS.md`.
- After the outside review of 2026-12-27 a third assistant tightened the comparison and added the intervals and the exact rule for one standard error. To learn which figures the report prints, it also read parts of the scripts and of the package that show how those are calculated. The new rules follow the registered text, but they are less independent for it.
- Single tries, the kinds of adversarial case, the amended record, the counts of rulings, the figures printed beside H3 and some counts of the judges were added.

## What the check cannot see

- An error that both programs make. They read the same registered text, and both take the settlement table from the package.
- An error in the scores that the frozen package wrote into the logs. The second program reads those scores. It does not score an answer again.
- An error in reading the raw reply of a judge. Both programs start from the parsed replies in the sealed folder.
- A wrong verdict or a wrong answer key.
- The figures of `scripts/disclosure_counts.py`. That script runs after the unseal and is not part of the report.
- These published figures, which the second program does not work out:
  - from the logs: refused and empty outputs, how the broken and the carried tries split into errored and unscored ones, the kinds of omitted names, and the mean scores of the template baseline on the route-blind reading
  - from the review: its totals over all runs together, the number of tries that a known fault hit over the whole run and per kind of finding, the hours of the review, changes of error type at the second look, and the number of cases that an amendment moved
  - from the judges: the figures beside the reliability gate that decide nothing, such as the spread of the scores and the parts of the ICC
- Settings and descriptions, such as seeds, thresholds, the figures of the run configuration and the wording beside the robustness of H3.
- The acceptance looks of the calibration and the check of the author against themself. They were published before the run, and they were worked out a second time during the review of the code on 2026-12-27.
- The two known limits of the review that the report repeats from the rows of 2026-12-26 in `DEVIATIONS.md`.
- The words of the report and of the results page.

In three rare cases the check would report a mismatch although no result is wrong:

- The two judges differ in a very lopsided way. The frozen package can then give no limits where the registered formula gives some. The gate fails either way.
- Only one pair of judge scores is complete. The report then leaves out the mean difference and the score counts. This run has 240 pairs.
- A try has no injection score. The second program counts it as failed, and the report can count it as passed.

## When a family does not match

No result is printed while a family does not match. Case 4 is the one exception.

1. The cause is looked for on made-up data or on the development pilot, with the names in `FILE` and without opening a value of the run.
2. If the second program is wrong, it is corrected, the correction is committed with a line in `DEVIATIONS.md`, and the check runs again.
3. If a script of the report is wrong, it is corrected in the same way, and the check runs again.
4. If the frozen package is wrong, the package is not changed (decision D-R29). The registered figure stays the official one. The corrected figure is published beside it, and `DEVIATIONS.md` names the family that differs and the figures that are touched. That row is committed before the unseal runs. For the three faults described under "The order" the rows are already there, so the check ends with a match.
5. If the cause cannot be found without opening a value, `DEVIATIONS.md` says so before the value is opened.
