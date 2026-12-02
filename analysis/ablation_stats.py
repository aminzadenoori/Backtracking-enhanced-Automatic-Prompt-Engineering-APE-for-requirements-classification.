#!/usr/bin/env python3
"""
Compute the ablation results from real run logs and write the LaTeX tables.

Input: one CSV row per run (dataset, llm, seed, variant), columns:
  dataset, llm, seed, variant            variant in {A0, A1, A2, A3, PE2}
  test_wf1                               test weighted-F1 of the final prompt
  test_minority_f1                       F1 of the smaller class (binary task)
  gen_input_tokens, gen_output_tokens    proposer calls only
  loop_input_tokens                      whole loop (proposer + D_pool + D_val classification)
  wall_clock_min                         whole optimisation loop
  n_backtracks, best_iter                search behaviour
  plateau_end                            1 if no improvement in the last X iterations, else 0
  fallback_iters, iters                  iterations using the empty-category fallback / total

Usage: python analysis/ablation_stats.py runs.csv --out ablation_out
Writes: ablation_table.tex, ablation_table_perclass.tex, ablation_numbers.txt
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


def holm(ps):
    """Holm-Bonferroni adjusted p-values."""
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj, run, m = np.empty_like(ps), 0.0, len(ps)
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        adj[i] = run
    return adj

VARS = ["A1", "A2", "A3"]
NAMES = {"A0": "A0 BT-APE (full)", "A1": "A1 w/o backtracking", "A2": "A2 w/o balanced batch",
         "A3": "A3 w/o bounded context", "PE2": "PE2 (reference)"}


def paired(cell, var, metric):
    """Per-cell (mean over seeds) difference var - A0, Wilcoxon two-sided, CI, r."""
    a = cell.xs("A0", level="variant")[metric]
    b = cell.xs(var, level="variant")[metric]
    d = (b - a).dropna()
    n = len(d)
    ci = stats.t.interval(0.95, n - 1, loc=d.mean(), scale=stats.sem(d)) if n > 1 else (np.nan, np.nan)
    nz = d[d != 0]
    if len(nz) == 0:
        return d.mean(), ci, 1.0, 0.0, n
    w = stats.wilcoxon(nz, alternative="two-sided")
    z = stats.norm.isf(w.pvalue / 2)
    return d.mean(), ci, w.pvalue, z / np.sqrt(len(nz)), n


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.csv)

    # completeness check: every variant must have every (dataset, llm, seed)
    keys = df.groupby(["dataset", "llm", "seed"]).size().index
    for v in ["A0"] + VARS:
        have = set(df[df.variant == v].set_index(["dataset", "llm", "seed"]).index)
        missing = set(keys) - have
        if missing:
            raise SystemExit(f"{v} is missing {len(missing)} runs, e.g. {sorted(missing)[:3]}")

    # per cell: mean over seeds, plus seed SD of test wF1
    cell = df.groupby(["variant", "dataset", "llm"]).agg(
        test_wf1=("test_wf1", "mean"), sd_wf1=("test_wf1", "std"),
        minority_f1=("test_minority_f1", "mean"),
        gen_in=("gen_input_tokens", "mean"), loop_in=("loop_input_tokens", "mean"),
        minutes=("wall_clock_min", "mean"), backtracks=("n_backtracks", "mean"),
        best_iter=("best_iter", "mean"), plateau=("plateau_end", "mean"),
        fallback=("fallback_iters", "sum"), iters=("iters", "sum"))

    metrics = ["test_wf1", "minutes", "gen_in", "minority_f1", "sd_wf1"]
    res = {m: {v: paired(cell, v, m) for v in VARS} for m in metrics}
    # Holm across the three variants, separately for each metric
    for m in metrics:
        adj = holm([res[m][v][2] for v in VARS])
        for v, p in zip(VARS, adj):
            res[m][v] = res[m][v] + (p,)

    mean = cell.groupby("variant").mean(numeric_only=True)
    lines = []
    for v in ["A0"] + VARS + (["PE2"] if "PE2" in mean.index else []):
        r = mean.loc[v]
        if v in VARS:
            d, _, _, _, _, ph = res["test_wf1"][v]
            dt, _, _, _, _, pt = res["minutes"][v]
            dw, dtm = f"${d:+.3f}$ ({fmt_p(ph)})", f"${dt:+.1f}$ ({fmt_p(pt)})"
        else:
            dw = dtm = "--"
        if v == "PE2":
            lines.append(r"\midrule")
        lines.append(f"{NAMES[v]} & {r.test_wf1:.3f} & {dw} & {r.gen_in:,.0f} & {r.loop_in/1e6:.2f}M & "
                     f"{r.minutes:.1f} & {dtm} \\\\".replace(",", "{,}"))
    tab = (r"\begin{table}[H]\color{blue}" "\n" r"\centering" "\n"
           r"\caption{Ablation results (mean over 15 cells $\times$ 5 seeds). $\Delta$: paired difference from A0 "
           r"(per-cell means), two-sided Wilcoxon signed-rank test, Holm-corrected across the three variants.}" "\n"
           r"\label{tab:ablation-results}" "\n" r"\small" "\n" r"\resizebox{\textwidth}{!}{%" "\n"
           r"\begin{tabular}{@{}lcccccc@{}}" "\n" r"\toprule" "\n"
           r"\textbf{Variant} & \textbf{Test $wF_1$} & \textbf{$\Delta wF_1$ ($p$)} & \textbf{Input tokens (gen.)} & "
           r"\textbf{Input tokens (loop)} & \textbf{Wall-clock (min)} & \textbf{$\Delta$ time ($p$)} \\" "\n"
           r"\midrule" "\n" + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}}" "\n" r"\end{table}" "\n")
    (out / "ablation_table.tex").write_text(tab)

    pl = []
    for v in ["A0"] + VARS:
        r = mean.loc[v]
        fb = cell.xs(v, level="variant")
        fbr = 100 * fb.fallback.sum() / fb.iters.sum() if fb.iters.sum() else 0
        pl.append(f"{NAMES[v]} & {r.minority_f1:.3f} & {r.sd_wf1:.3f} & {r.backtracks:.1f} & "
                  f"{100*r.plateau:.0f}\\% & {r.best_iter:.1f} & {fbr:.1f}\\% \\\\")
    (out / "ablation_table_perclass.tex").write_text(
        r"\begin{tabular}{@{}lcccccc@{}}" "\n" r"\toprule" "\n"
        r"\textbf{Variant} & \textbf{Minority-class F1} & \textbf{SD $wF_1$ (seeds)} & \textbf{Backtracks} & "
        r"\textbf{Plateau end} & \textbf{Iteration of $p^*$} & \textbf{Fallback iters} \\" "\n"
        r"\midrule" "\n" + "\n".join(pl) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")

    share = 100 * (mean.gen_in / mean.loop_in)
    with open(out / "ablation_numbers.txt", "w") as f:
        f.write("Numbers for the Results text (all paired vs A0, n = per-cell means)\n\n")
        for m in metrics:
            f.write(f"[{m}]\n")
            for v in VARS:
                d, ci, p, r, n, ph = res[m][v]
                f.write(f"  {v}: delta={d:+.4f}  95%CI=[{ci[0]:+.4f}, {ci[1]:+.4f}]  p={p:.4f}  "
                        f"p_holm={ph:.4f}  r={r:.2f}  n={n}\n")
        f.write("\nProposer share of loop input tokens (%):\n")
        for v, s in share.items():
            f.write(f"  {v}: {s:.2f}%\n")
    print((out / "ablation_numbers.txt").read_text())


if __name__ == "__main__":
    main()
