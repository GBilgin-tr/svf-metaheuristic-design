"""Budget-counting objective function."""

import numpy as np

from . import config
from .model import calculate_q_svf, calculate_w_svf


class BudgetExhausted(Exception):
    """Raised when an algorithm asks for more evaluations than allowed."""


class Evaluator:
    def __init__(self, series, w_target, max_evals=config.MAX_EVALS,
                 n_ckpt=config.N_CHECKPOINTS):
        self.series = series
        self.w_target = w_target
        self.max_evals = max_evals
        self.max_idx = len(series) - 1
        self.n = 0
        self.best = np.inf
        self.best_idx = None
        self.step = max(1, max_evals // n_ckpt)
        self.history = []

    @property
    def progress(self):
        return min(1.0, self.n / self.max_evals)

    def __call__(self, x):
        """Return the total design error of a vector of series indices."""
        if self.n >= self.max_evals:
            raise BudgetExhausted
        x = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(x)):
            f, idx = 1e9, None
        else:
            idx = np.clip(np.round(x), 0, self.max_idx).astype(int)
            R = self.series[idx[:6]] * 1e3   # kOhm -> Ohm
            C = self.series[idx[6:]] * 1e-9  # nF -> F
            w = calculate_w_svf(R, C)
            q = calculate_q_svf(R, C)
            f = (abs(w - self.w_target) / self.w_target) / 2 \
                + (abs(q - config.Q_TARGET) / config.Q_TARGET) / 2
            if not np.isfinite(f):
                f = 1e9
        self.n += 1
        if f < self.best and idx is not None:
            self.best, self.best_idx = f, idx.copy()
        if self.n % self.step == 0:
            self.history.append(self.best)
        return f
