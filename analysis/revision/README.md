# Revision analyses (TOSEM major revision)

Scripts used to audit and recompute the accuracy results for the revision.
All inputs are the per-class F1 values reported in the paper's result tables
(`tables.json`) plus the GEPA results; nothing here is simulated, except the
power analysis in `rq2_exact_power.py` / `rq2_friedman.py`, which is a simulation
by design.

Run from this folder, in this order:

| Step | Script | Output | Purpose |
|---|---|---|---|
| 1 | `check_averages.py` | console | Flags reported averages that are not the support-weighted mean of the class F1 values (R1 comment on Table 4) |
| 2 | `recompute_rq1.py` | `corrected.json` | Recomputes the averages and the RQ1 Wilcoxon tests, Holm-corrected |
| 3 | `add_gepa.py` | `corrected_gepa.json` | Adds the GEPA rows and checks their averages |
| 4 | `rq1_with_gepa.py` | console | RQ1 with six baselines: one-sided vs classical, two-sided vs PE2 and GEPA, Holm across six |
| 5 | `rq2_friedman.py` | console | RQ2 Friedman tests (dataset and LLM effects), Kendall's W |
| 6 | `rq2_exact_power.py` | `powercurve.json` | Exact Friedman p-values (k = 5, b = 3) and power by simulation |
| 7 | `gen_tables.py`, `gen_tables_gepa.py` | `tables_*.tex` | LaTeX result tables |
| 8 | `summary_facts.py` | console | Counts used in the text (best strategy per cell, shortfalls) |

`../../scripts/make_fig_wf1.py` draws the weighted-F1 comparison figure from
`corrected_gepa.json` (run it from the repository root).

Test-set supports used for the support-weighted averages: PROMISE NFR 102/148,
SecReq 75/129; PROMISE-Refined is the unweighted mean of its four binary tasks.
