"""All figures, saved as PNG files."""

import os

import matplotlib.pyplot as plt
import numpy as np

from . import config


def save(fig_dir, name):
    os.makedirs(fig_dir, exist_ok=True)
    plt.savefig(f"{fig_dir}/{name}.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close("all")


def plot_median_error(df_runs, series_names, algo_names, max_evals, fig_dir):
    plt.figure(figsize=(14, 7))
    x, width = np.arange(len(series_names)), 0.1
    for i, a in enumerate(algo_names):
        med = [df_runs[(df_runs["E-Series"] == s) & (df_runs["Algorithm"] == a)]
               ["Total_Design_Error"].median() for s in series_names]
        plt.bar(x + i * width, med, width=width, label=a)
    plt.yscale("log")
    plt.xticks(x + width * 3.5, series_names)
    plt.title(f"Median Total Design Error (equal budget = {max_evals} evals)", fontweight="bold")
    plt.legend(title="Algorithms", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    save(fig_dir, "median_error")


def plot_convergence(histories, algo_names, max_evals, fig_dir):
    plt.figure(figsize=(10, 5.5))
    xs = np.arange(1, config.N_CHECKPOINTS + 1) * (max_evals // config.N_CHECKPOINTS)
    for a in algo_names:
        H = np.clip(np.array(histories[a]), 1e-12, None)
        plt.plot(xs, np.exp(np.log(H).mean(axis=0)), lw=2, label=a)
    plt.yscale("log")
    plt.xlabel("Objective function evaluations")
    plt.ylabel("Geometric-mean best error")
    plt.title("Convergence vs. Evaluations (all runs, equal budget)", fontweight="bold")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    save(fig_dir, "convergence_by_evals")


def plot_rankings(per_series, overall, series_names, fig_dir):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(overall["Algorithm"], overall["Mean_Rank"], color="steelblue")
    ax.set_title("Overall Mean Rank (lower is better, equal budget)", fontweight="bold")
    ax.set_ylabel("Mean rank")
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    for i, v in enumerate(overall["Mean_Rank"]):
        ax.text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    save(fig_dir, "mean_rank")

    algos = list(overall["Algorithm"])
    x = np.arange(len(algos))
    width = 0.8 / len(series_names)
    fig, ax = plt.subplots(figsize=(11, 5))
    for k, s in enumerate(series_names):
        sub = per_series[per_series["E-Series"] == s].set_index("Algorithm").loc[algos]
        ax.bar(x + k * width, sub["Mean_Rank"], width=width, label=s)
    ax.set_xticks(x + width * (len(series_names) - 1) / 2)
    ax.set_xticklabels(algos)
    ax.set_title("Mean Rank per Algorithm and E-Series", fontweight="bold")
    ax.legend(title="E-Series")
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    save(fig_dir, "mean_rank_by_series")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(overall["Algorithm"], overall["Wins"], color="seagreen")
    ax.set_title("Wins per Algorithm (ties count for all tied)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    save(fig_dir, "wins")


def plot_boxplot(df_runs, algo_names, fig_dir):
    fig, ax = plt.subplots(figsize=(11, 5))
    data = [np.clip(df_runs[df_runs["Algorithm"] == a]["Total_Design_Error"].values, 1e-12, None)
            for a in algo_names]
    try:
        ax.boxplot(data, tick_labels=algo_names, showfliers=False)
    except TypeError:  # Matplotlib < 3.9
        ax.boxplot(data, labels=algo_names, showfliers=False)
    ax.set_yscale("log")
    ax.set_title("Error Distribution Across All Runs", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    save(fig_dir, "boxplot")


def plot_monte_carlo(best_per_series, fig_dir):
    names = list(best_per_series.keys())
    fig, axes = plt.subplots(2, len(names), figsize=(5 * len(names), 7), squeeze=False)
    for k, s in enumerate(names):
        info, mc = best_per_series[s], best_per_series[s]["mc"]
        ax = axes[0][k]
        ax.hist(mc["w_samples"], bins=60, color="steelblue", alpha=0.85)
        ax.axvline(info["target"], color="k", ls="--")
        ax.axvspan(info["target"] * (1 - config.MC_SPEC_W),
                   info["target"] * (1 + config.MC_SPEC_W), color="green", alpha=0.12)
        ax.set_title(f"{s} ({info['algo']}): w0 spread", fontweight="bold")
        ax = axes[1][k]
        ax.hist(mc["q_samples"], bins=60, color="darkorange", alpha=0.85)
        ax.axvline(config.Q_TARGET, color="k", ls="--")
        ax.axvspan(config.Q_TARGET * (1 - config.MC_SPEC_Q),
                   config.Q_TARGET * (1 + config.MC_SPEC_Q), color="green", alpha=0.12)
        ax.set_title(f"Yield {mc['Yield_%']:.1f}% | Q spread", fontweight="bold")
    plt.tight_layout()
    save(fig_dir, "monte_carlo")


def plot_yield_by_algorithm(mc_table, fig_dir):
    series_names = list(mc_table["E-Series"].unique())
    algos = list(mc_table["Algorithm"].unique())
    x, width = np.arange(len(algos)), 0.8 / len(series_names)
    fig, ax = plt.subplots(figsize=(11, 5))
    for k, s in enumerate(series_names):
        sub = mc_table[mc_table["E-Series"] == s].set_index("Algorithm").reindex(algos)
        ax.bar(x + k * width, sub["Yield_%"], width=width, label=s)
    ax.set_xticks(x + width * (len(series_names) - 1) / 2)
    ax.set_xticklabels(algos)
    ax.set_ylabel("Yield (%)")
    ax.legend(title="E-Series")
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    save(fig_dir, "yield")
