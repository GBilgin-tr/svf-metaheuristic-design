import numpy as np
import pytest

from svf_opt.algorithms import ALGORITHMS
from svf_opt.eseries import SERIES_DICT
from svf_opt.experiment import run_one_task
from svf_opt.model import calculate_q_svf, calculate_w_svf
from svf_opt.statistics import holm_adjust


def test_series_sizes():
    assert [len(SERIES_DICT[s]) for s in ("E12", "E24", "E96")] == [36, 72, 288]


def test_model_with_equal_components():
    R, C = [1e4] * 6, [1e-8] * 2
    assert calculate_w_svf(R, C) == pytest.approx(1e4)
    assert calculate_q_svf(R, C) == pytest.approx(1.0)


@pytest.mark.parametrize("algo", list(ALGORITHMS))
def test_budget_and_reproducibility(algo):
    args = ("E12", SERIES_DICT["E12"], algo, 7000.0, 1, 0)
    a, hist = run_one_task(*args, max_evals=600)
    b, _ = run_one_task(*args, max_evals=600)
    assert a["Evals_Used"] == 600
    assert a["Total_Design_Error"] == b["Total_Design_Error"]
    assert np.all(np.diff(hist) <= 0)


def test_holm():
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
