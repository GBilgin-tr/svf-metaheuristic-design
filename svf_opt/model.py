"""State-variable filter equations (R in ohms, C in farads)."""

import numpy as np


def calculate_w_svf(R, C):
    """Natural frequency w0 in rad/s."""
    return np.sqrt((R[3] / R[2]) * (1.0 / (C[0] * C[1] * R[4] * R[5])))


def calculate_q_svf(R, C):
    """Quality factor Q."""
    R1, R2, R3, R4, R5, R6 = R
    C1, C2 = C
    return ((R3 * (R1 + R2)) / (R1 * (R3 + R4))) * np.sqrt((R4 * R5 * C1) / (R3 * R6 * C2))
