"""Default experiment settings."""

Q_TARGET = 0.707
MAX_EVALS = 50000
POP_SIZE = 50
N_DIM = 8  # R1..R6, C1, C2
N_CHECKPOINTS = 100
SUCCESS_THRESHOLD = 1e-3

N_RUNS = 10
SEED_BASE = 2024
WILCOXON_ALPHA = 0.05
N_JOBS = -1

MC_SAMPLES = 10000
MC_SEED = 123
MC_DISTRIBUTION = "uniform"  # "uniform" or "gaussian"
MC_TOL_R = {"E12": 0.10, "E24": 0.05, "E96": 0.01}
MC_TOL_C = {"E12": 0.10, "E24": 0.05, "E96": 0.01}
MC_SPEC_W = 0.05
MC_SPEC_Q = 0.10

# Stable algorithm IDs, used to derive independent RNG streams
ALGO_IDS = {"DE": 1, "GA": 2, "PSO": 3, "GWO": 4, "ABC": 5, "HS": 6, "VS": 7, "TS": 8}
