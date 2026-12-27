"""Monte Carlo component-tolerance analysis."""

import numpy as np
import pandas as pd

from . import config
from .model import calculate_q_svf, calculate_w_svf


def monte_carlo_design(R_kohm, C_nF, tol_r, tol_c, w_target, n=config.MC_SAMPLES,
                       dist=config.MC_DISTRIBUTION, rng=None):
    rng = rng or np.random.default_rng(config.MC_SEED)

    def perturb(nominal, tol):
        if dist == "gaussian":
            return nominal * (1.0 + rng.normal(0.0, tol / 3.0, size=n))
        return nominal * (1.0 + rng.uniform(-tol, tol, size=n))

    R_s = [perturb(r * 1e3, tol_r) for r in R_kohm]
    C_s = [perturb(c * 1e-9, tol_c) for c in C_nF]
    w, q = calculate_w_svf(R_s, C_s), calculate_q_svf(R_s, C_s)
    Rn, Cn = [r * 1e3 for r in R_kohm], [c * 1e-9 for c in C_nF]
    w_dev = (w - w_target) / w_target
    q_dev = (q - config.Q_TARGET) / config.Q_TARGET
    in_spec = (np.abs(w_dev) <= config.MC_SPEC_W) & (np.abs(q_dev) <= config.MC_SPEC_Q)
    return {"W_Nominal": calculate_w_svf(Rn, Cn), "Q_Nominal": calculate_q_svf(Rn, Cn),
            "W_Mean": np.nanmean(w), "W_Std": np.nanstd(w),
            "W_WorstDev_%": 100 * np.nanmax(np.abs(w_dev)),
            "Q_Mean": np.nanmean(q), "Q_Std": np.nanstd(q),
            "Q_WorstDev_%": 100 * np.nanmax(np.abs(q_dev)),
            "Yield_%": 100 * np.mean(in_spec), "w_samples": w, "q_samples": q}


def run_monte_carlo_on_results(df_results, n=config.MC_SAMPLES):
    """Analyse the lowest-error design of every (series, algorithm) pair."""
    rng = np.random.default_rng(config.MC_SEED)
    rows, best_per_series = [], {}
    for (s, algo), g in df_results.groupby(["E-Series", "Algorithm"]):
        best = g.loc[g["Total_Design_Error"].idxmin()]
        R = [best[f"R{i}"] for i in range(1, 7)]
        C = [best["C1"], best["C2"]]
        mc = monte_carlo_design(R, C, config.MC_TOL_R[s], config.MC_TOL_C[s],
                                best["Target_W"], n=n, rng=rng)
        rows.append({"E-Series": s, "Algorithm": algo, "Target_W": best["Target_W"],
                     "Design_Error": best["Total_Design_Error"],
                     **{k: v for k, v in mc.items() if k not in ("w_samples", "q_samples")}})
        cur = best_per_series.get(s)
        if cur is None or best["Total_Design_Error"] < cur["error"]:
            best_per_series[s] = {"algo": algo, "target": best["Target_W"],
                                  "error": best["Total_Design_Error"], "mc": mc}
    mc_table = (pd.DataFrame(rows)
                .sort_values(["E-Series", "Yield_%"], ascending=[True, False])
                .reset_index(drop=True))
    return mc_table, best_per_series


def print_monte_carlo(mc_table):
    cols = ["E-Series", "Algorithm", "Target_W", "Design_Error", "W_Std", "W_WorstDev_%",
            "Q_Mean", "Q_Std", "Q_WorstDev_%", "Yield_%"]
    print("\n" + "=" * 100)
    print(f" MONTE CARLO ({config.MC_SAMPLES} samples, {config.MC_DISTRIBUTION}) | "
          f"spec: w +/-{config.MC_SPEC_W*100:.0f}%, Q +/-{config.MC_SPEC_Q*100:.0f}% ")
    print("=" * 100)
    for s in mc_table["E-Series"].unique():
        print(f"\n--- {s} ---")
        print(mc_table[mc_table["E-Series"] == s][cols]
              .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
