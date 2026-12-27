"""Rankings, run statistics and Holm-corrected Wilcoxon tests."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from . import config


def analyze_rankings(df, threshold=config.SUCCESS_THRESHOLD):
    df = df.copy()
    df["Rank"] = df.groupby(["E-Series", "Target_W"])["Total_Design_Error"].rank(method="average")
    df["Is_Win"] = df["Rank"] <= df.groupby(["E-Series", "Target_W"])["Rank"].transform("min")
    df["Success"] = df["Total_Design_Error"] < threshold

    def summarize(g):
        return pd.Series({
            "Mean_Rank": g["Rank"].mean(),
            "Median_Error": g["Total_Design_Error"].median(),
            "Geo_Mean_Error": np.exp(np.log(g["Total_Design_Error"].clip(lower=1e-12)).mean()),
            "Worst_Error": g["Total_Design_Error"].max(),
            "Wins": int(g["Is_Win"].sum()),
            "Success_Rate_%": 100.0 * g["Success"].mean(),
            "Cases": len(g)})

    per_series = df.groupby(["E-Series", "Algorithm"]).apply(summarize).reset_index()
    per_series["Series_Position"] = (per_series.groupby("E-Series")["Mean_Rank"]
                                     .rank(method="min").astype(int))
    per_series = per_series.sort_values(["E-Series", "Series_Position"]).reset_index(drop=True)
    overall = df.groupby("Algorithm").apply(summarize).reset_index()
    overall["Overall_Position"] = overall["Mean_Rank"].rank(method="min").astype(int)
    overall = overall.sort_values("Overall_Position").reset_index(drop=True)
    return per_series, overall, df


def print_rankings(per_series, overall, max_evals):
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    fmt = {"Mean_Rank": "{:.2f}".format, "Median_Error": "{:.3e}".format,
           "Geo_Mean_Error": "{:.3e}".format, "Worst_Error": "{:.3e}".format,
           "Success_Rate_%": "{:.1f}".format}
    print("\n" + "=" * 78)
    print(f" OVERALL RANKING ({max_evals} evaluations per run, equal budget) ")
    print("=" * 78)
    print(overall.to_string(index=False, formatters=fmt))
    for s in per_series["E-Series"].unique():
        print("\n" + "-" * 78 + f"\n RANKING WITHIN {s}\n" + "-" * 78)
        print(per_series[per_series["E-Series"] == s].drop(columns=["E-Series"])
              .to_string(index=False, formatters=fmt))


def summarize_runs(df_runs, threshold=config.SUCCESS_THRESHOLD):
    rows = []
    scopes = [("ALL", df_runs)] + [(s, g) for s, g in df_runs.groupby("E-Series")]
    for scope, sub in scopes:
        for algo, g in sub.groupby("Algorithm"):
            e = g["Total_Design_Error"]
            within = g.groupby(["E-Series", "Target_W"])["Total_Design_Error"].std(ddof=1).mean()
            rows.append({
                "Scope": scope, "Algorithm": algo, "Total_Runs": len(g),
                "Mean_Error": e.mean(), "Std_Error": e.std(ddof=1), "Median_Error": e.median(),
                "Q1_Error": e.quantile(.25), "Q3_Error": e.quantile(.75),
                "IQR_Error": e.quantile(.75) - e.quantile(.25),
                "Min_Error": e.min(), "Max_Error": e.max(),
                "Mean_Within_Target_Std": within,
                "Success_Rate_%": 100.0 * (e < threshold).mean(),
                "Mean_Evals_Used": g["Evals_Used"].mean(),
                "Mean_Runtime_s": g["Runtime_s"].mean(),
                "Total_Runtime_s": g["Runtime_s"].sum()})
    return pd.DataFrame(rows).sort_values(["Scope", "Median_Error"]).reset_index(drop=True)


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj, running = np.empty(m), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def wilcoxon_pairwise(df_block, algo_names, alpha=config.WILCOXON_ALPHA):
    rows = []
    for scope in ["ALL"] + list(df_block["E-Series"].unique()):
        sub = df_block if scope == "ALL" else df_block[df_block["E-Series"] == scope]
        piv = sub.pivot_table(index=["E-Series", "Target_W"], columns="Algorithm",
                              values="Total_Design_Error")
        scope_rows = []
        for a, b in combinations(algo_names, 2):
            d = (piv[a] - piv[b]).dropna()
            nz = d[d != 0]
            if len(nz) == 0:
                stat, p, rb = np.nan, 1.0, 0.0
            else:
                try:
                    res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
                    stat, p = float(res.statistic), float(res.pvalue)
                except ValueError:
                    stat, p = np.nan, 1.0
                ranks = rankdata(np.abs(nz.values))
                w_pos, w_neg = ranks[nz.values > 0].sum(), ranks[nz.values < 0].sum()
                rb = (w_neg - w_pos) / (w_pos + w_neg)
            scope_rows.append({"Scope": scope, "Algo_A": a, "Algo_B": b, "N_Pairs": len(d),
                               "N_NonZero": len(nz), "Median_Error_A": piv[a].median(),
                               "Median_Error_B": piv[b].median(),
                               "Median_Diff_A_minus_B": d.median() if len(d) else np.nan,
                               "W_Statistic": stat, "p_value": p, "Rank_Biserial": rb})
        adj = holm_adjust([r["p_value"] for r in scope_rows])
        for r, pa in zip(scope_rows, adj):
            r["p_Holm"], r["Significant"] = pa, bool(pa < alpha)
            rb = r["Rank_Biserial"]
            better = r["Algo_A"] if rb > 0 else r["Algo_B"] if rb < 0 else "tie"
            r["Better"] = better if (r["Significant"] or better == "tie") else better + " (n.s.)"
        rows.extend(scope_rows)
    return pd.DataFrame(rows)


def wilcoxon_matrix(df_pairs, scope, algo_names, col="p_Holm"):
    m = pd.DataFrame(np.nan, index=algo_names, columns=algo_names)
    for _, r in df_pairs[df_pairs["Scope"] == scope].iterrows():
        m.loc[r["Algo_A"], r["Algo_B"]] = r[col]
        m.loc[r["Algo_B"], r["Algo_A"]] = r[col]
    return m


def wilcoxon_vs_best(df_pairs, per_series_rank, overall_rank):
    best = {"ALL": overall_rank.sort_values("Mean_Rank").iloc[0]["Algorithm"]}
    for s in per_series_rank["E-Series"].unique():
        sub = per_series_rank[per_series_rank["E-Series"] == s]
        best[s] = sub.sort_values("Mean_Rank").iloc[0]["Algorithm"]
    rows = []
    for scope, b in best.items():
        sub = df_pairs[(df_pairs["Scope"] == scope)
                       & ((df_pairs["Algo_A"] == b) | (df_pairs["Algo_B"] == b))]
        for _, r in sub.iterrows():
            other = r["Algo_B"] if r["Algo_A"] == b else r["Algo_A"]
            rb = r["Rank_Biserial"] if r["Algo_A"] == b else -r["Rank_Biserial"]
            rows.append({"Scope": scope, "Best_Algorithm": b, "Compared_With": other,
                         "N_NonZero": r["N_NonZero"], "p_value": r["p_value"],
                         "p_Holm": r["p_Holm"], "Rank_Biserial_(best_vs_other)": rb,
                         "Significant": r["Significant"]})
    return pd.DataFrame(rows)


def print_wilcoxon(df_vs_best, alpha=config.WILCOXON_ALPHA):
    print("\n" + "=" * 90)
    print(f" WILCOXON (best mean-rank algorithm vs. others, Holm, alpha={alpha}) ")
    print("=" * 90)
    for scope in df_vs_best["Scope"].unique():
        sub = df_vs_best[df_vs_best["Scope"] == scope]
        print(f"\n--- Scope: {scope} | best: {sub['Best_Algorithm'].iloc[0]} ---")
        print(sub[["Compared_With", "N_NonZero", "p_value", "p_Holm",
                   "Rank_Biserial_(best_vs_other)", "Significant"]].to_string(
            index=False, formatters={"p_value": "{:.3e}".format, "p_Holm": "{:.3e}".format,
                                     "Rank_Biserial_(best_vs_other)": "{:+.2f}".format}))
