"""Single-run worker."""

import time
import warnings

import numpy as np

from . import config
from .algorithms import ALGORITHMS
from .evaluator import BudgetExhausted, Evaluator
from .model import calculate_q_svf, calculate_w_svf


def run_one_task(s_name, s_array, algo_name, w_val, seed, run,
                 max_evals=config.MAX_EVALS):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    max_idx = len(s_array) - 1
    # Same seed => identical initial population for every algorithm
    pop0 = np.random.default_rng(seed).uniform(0, max_idx, size=(config.POP_SIZE, config.N_DIM))
    # Independent random stream per algorithm
    rng = np.random.default_rng([seed, config.ALGO_IDS[algo_name]])
    ev = Evaluator(s_array, w_val, max_evals=max_evals)

    t0 = time.perf_counter()
    try:
        ALGORITHMS[algo_name](ev, rng, pop0, max_idx)
    except BudgetExhausted:
        pass
    runtime = time.perf_counter() - t0

    idx = ev.best_idx
    R = [s_array[idx[j]] for j in range(6)]
    C = [s_array[idx[j]] for j in range(6, 8)]
    w_calc = calculate_w_svf(np.array(R) * 1e3, np.array(C) * 1e-9)
    q_calc = calculate_q_svf(np.array(R) * 1e3, np.array(C) * 1e-9)
    hist = np.full(config.N_CHECKPOINTS, ev.best)
    hist[:len(ev.history)] = ev.history[:config.N_CHECKPOINTS]
    rec = {"E-Series": s_name, "Algorithm": algo_name, "Target_W": w_val, "Run": run + 1,
           "Seed": seed, "Total_Design_Error": ev.best, "Evals_Used": ev.n,
           "R1": R[0], "R2": R[1], "R3": R[2], "R4": R[3], "R5": R[4], "R6": R[5],
           "C1": C[0], "C2": C[1], "Calc_W": w_calc, "Calc_Q": q_calc, "Runtime_s": runtime}
    return rec, hist
