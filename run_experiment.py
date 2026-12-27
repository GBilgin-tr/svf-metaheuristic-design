#!/usr/bin/env python
"""Run the full benchmark and write figures plus an Excel report."""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from svf_opt import config, montecarlo, plotting, statistics
from svf_opt.algorithms import ALGORITHMS
from svf_opt.eseries import SERIES_DICT
from svf_opt.experiment import run_one_task


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="3 targets instead of 91")
    p.add_argument("--runs", type=int, default=config.N_RUNS, help="runs per case (>= 2 for std)")
    p.add_argument("--max-evals", type=int, default=config.MAX_EVALS,
                   help=f"evaluations per run (>= {config.N_CHECKPOINTS})")
    p.add_argument("--jobs", type=int, default=config.N_JOBS, help="parallel jobs (-1 = all cores)")
    p.add_argument("--out", default="results", help="output directory")
    args = p.parse_args()
    if args.max_evals < config.N_CHECKPOINTS:
        p.error(f"--max-evals must be at least {config.N_CHECKPOINTS}")
    return args


def build_settings(args, n_targets, total_runs):
    rows = [
        ("Budget (evaluations / run)", args.max_evals),
        ("Equal budget?", "Yes - verified by assertion"),
        ("POP_SIZE", config.POP_SIZE),
        ("Initial population", "same seed => same pop0 for all algorithms"),
        ("VS/TS start", "best member of pop0"),
        ("ABC food sources", "POP_SIZE"),
        ("DE parameters", "scheduled F (0.9->0.4), CR (0.7->0.9)"),
        ("RNG stream", "independent per algorithm: [seed, algo_id]"),
        ("Runs per (series, target, algorithm)", args.runs),
        ("Seed rule", "SEED_BASE + 100000*series + 1000*target + run"),
        ("Number of targets", n_targets),
        ("Total runs", total_runs),
        ("Wilcoxon", "two-sided signed-rank, zero_method='wilcox', Holm correction"),
        ("Wilcoxon alpha", config.WILCOXON_ALPHA),
        ("Success threshold", config.SUCCESS_THRESHOLD),
        ("MC samples / distribution", f"{config.MC_SAMPLES} / {config.MC_DISTRIBUTION}"),
        ("MC R tolerances", str(config.MC_TOL_R)),
        ("MC C tolerances", str(config.MC_TOL_C)),
        ("MC spec (w, Q)",
         f"+/-{config.MC_SPEC_W*100:.0f}%, +/-{config.MC_SPEC_Q*100:.0f}%"),
    ]
    return pd.DataFrame(rows, columns=["Setting", "Value"])


def main():
    args = parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    fig_dir = os.path.join(args.out, "figs")
    os.makedirs(fig_dir, exist_ok=True)

    targets = np.linspace(6500, 7500, 3) if args.quick else np.linspace(5000, 50000, 91)
    algo_names = list(ALGORITHMS)
    series_names = list(SERIES_DICT)
    total_runs = len(series_names) * len(targets) * len(algo_names) * args.runs
    print(f"{len(algo_names)} algorithms | {len(series_names)} series | {len(targets)} targets | "
          f"N={args.runs} | {args.max_evals} evaluations per run | {total_runs} runs\n")

    tasks = []
    for s_i, (s_name, s_array) in enumerate(SERIES_DICT.items()):
        for t_i, w_val in enumerate(targets):
            for algo_name in algo_names:
                for run in range(args.runs):
                    seed = config.SEED_BASE + 100000 * s_i + 1000 * t_i + run
                    tasks.append((s_name, s_array, algo_name, w_val, seed, run))

    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_one_task)(*t, max_evals=args.max_evals) for t in tasks)
    df_runs = pd.DataFrame([r for r, _ in results])
    histories = {a: [] for a in algo_names}
    for t, (_, h) in zip(tasks, results):
        histories[t[2]].append(h)

    bad = df_runs[df_runs["Evals_Used"] != args.max_evals]
    assert bad.empty, f"Unequal budget:\n{bad.groupby('Algorithm')['Evals_Used'].describe()}"
    print(f"\n[OK] Every run used {args.max_evals} evaluations")

    df_block = (df_runs.groupby(["E-Series", "Algorithm", "Target_W"])["Total_Design_Error"]
                .median().reset_index())

    b = df_runs.loc[df_runs["Total_Design_Error"].idxmin()]
    print("\n" + "=" * 60 + "\n BEST SINGLE RUN\n" + "=" * 60)
    print(f"Algorithm: {b['Algorithm']} | Series: {b['E-Series']} | "
          f"Target w: {b['Target_W']:.2f} | Error: {b['Total_Design_Error']:.6e}")
    print("R (kOhm):", [b[f"R{i}"] for i in range(1, 7)], "| C (nF):", [b["C1"], b["C2"]])
    print(f"w = {b['Calc_W']:.2f} rad/s | Q = {b['Calc_Q']:.5f}")

    run_stats = statistics.summarize_runs(df_runs)
    print("\n" + "=" * 100 + "\n RUN STATISTICS (ALL)\n" + "=" * 100)
    print(run_stats[run_stats["Scope"] == "ALL"].drop(columns=["Scope"]).to_string(
        index=False,
        float_format=lambda v: f"{v:.3e}" if abs(v) < 1e-2 or abs(v) > 1e4 else f"{v:.3f}"))

    per_series, overall, df_ranked = statistics.analyze_rankings(df_block)
    statistics.print_rankings(per_series, overall, args.max_evals)
    df_pairs = statistics.wilcoxon_pairwise(df_block, algo_names)
    df_vs_best = statistics.wilcoxon_vs_best(df_pairs, per_series, overall)
    statistics.print_wilcoxon(df_vs_best)

    plotting.plot_median_error(df_runs, series_names, algo_names, args.max_evals, fig_dir)
    plotting.plot_convergence(histories, algo_names, args.max_evals, fig_dir)
    plotting.plot_rankings(per_series, overall, series_names, fig_dir)
    plotting.plot_boxplot(df_runs, algo_names, fig_dir)

    mc_table, mc_best = montecarlo.run_monte_carlo_on_results(df_runs)
    montecarlo.print_monte_carlo(mc_table)
    plotting.plot_monte_carlo(mc_best, fig_dir)
    plotting.plot_yield_by_algorithm(mc_table, fig_dir)

    print("\nTop 10 single runs:")
    print(df_runs.sort_values("Total_Design_Error").head(10).to_string(index=False))

    report = os.path.join(args.out, "svf_total_design_error_results.xlsx")
    sheets = {"Settings": build_settings(args, len(targets), total_runs), "All_Runs": df_runs,
              "Run_Statistics": run_stats, "Block_Median_Ranks": df_ranked,
              "Overall_Ranking": overall, "Ranking_By_Series": per_series,
              "Wilcoxon_Pairwise": df_pairs, "Wilcoxon_vs_Best": df_vs_best}
    with pd.ExcelWriter(report) as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
        for scope in ["ALL"] + series_names:
            statistics.wilcoxon_matrix(df_pairs, scope, algo_names).to_excel(
                writer, sheet_name=f"Wilcoxon_p_{scope}")
        mc_table.to_excel(writer, sheet_name="Monte_Carlo", index=False)
    print(f"\nResults saved to {report}")


if __name__ == "__main__":
    main()
