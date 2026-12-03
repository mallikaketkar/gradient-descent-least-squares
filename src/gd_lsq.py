"""Gradient descent for linear least squares, compared with QR.

We solve   minimize f(x) = 1/2 ||Ax - b||_2^2
with gradient descent:
    x^(k+1) = x^(k) - t * grad f(x^(k)),   grad f(x) = A^T (A x - b)
and compare against the direct QR solution x* = R^{-1} Q^T b.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "co2_mlo_monthly.csv"


# --------------------------------------------------------------------------
# Data and model
# --------------------------------------------------------------------------

def load_data(path: Path | str = DATA_FILE) -> tuple[np.ndarray, np.ndarray]:
    """Return (decimal year, CO2 in ppm) from the NOAA Mauna Loa monthly file."""
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("decimal_date"):
                continue
            rows.append([float(v) for v in line.split(",")])
    data = np.array(rows)
    years, co2 = data[:, 0], data[:, 1]
    keep = co2 > 0  # NOAA marks missing months with negative values
    return years[keep], co2[keep]


def time_scale(years: np.ndarray) -> tuple[float, float]:
    """Midpoint and half-width of the time range, used to map years to [-1, 1]."""
    mid = (years.min() + years.max()) / 2
    half = (years.max() - years.min()) / 2
    return mid, half


def scale_time(years: np.ndarray) -> np.ndarray:
    """tau = time centered and scaled to run exactly from -1 to 1."""
    mid, half = time_scale(years)
    return (years - mid) / half


def build_design_matrix(years: np.ndarray) -> np.ndarray:
    """Columns: 1, tau, tau^2, sin(2 pi s), cos(2 pi s).

    s is time in years (the decimal date) and tau is s scaled to [-1, 1].
    The model  CO2 ~ x0 + x1 tau + x2 tau^2 + x3 sin(2 pi s) + x4 cos(2 pi s)
    is curved in time but linear in the unknowns x. The trend uses tau so the
    numbers stay small; the sine and cosine use s so their period is one year.
    """
    tau = scale_time(years)
    return np.column_stack([
        np.ones_like(tau),
        tau,
        tau ** 2,
        np.sin(2 * np.pi * years),
        np.cos(2 * np.pi * years),
    ])


# --------------------------------------------------------------------------
# Objective
# --------------------------------------------------------------------------

def f(A: np.ndarray, b: np.ndarray, x: np.ndarray) -> float:
    """f(x) = 1/2 ||Ax - b||^2."""
    r = A @ x - b
    return 0.5 * float(r @ r)


def grad_f(A: np.ndarray, b: np.ndarray, x: np.ndarray) -> np.ndarray:
    """grad f(x) = A^T (Ax - b). Costs about 4mn flops."""
    return A.T @ (A @ x - b)


# --------------------------------------------------------------------------
# Solvers
# --------------------------------------------------------------------------

def solve_qr(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Direct least squares solution via the reduced QR factorization A = QR."""
    Q, R = np.linalg.qr(A)  # reduced: Q is m x n, R is n x n
    return np.linalg.solve(R, Q.T @ b)


def solve_normal_equations(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Direct solution of A^T A x = A^T b with a Cholesky factorization."""
    L = np.linalg.cholesky(A.T @ A)
    y = np.linalg.solve(L, A.T @ b)
    return np.linalg.solve(L.T, y)


@dataclass
class GDResult:
    x: np.ndarray
    iterations: int
    converged: bool
    f_history: list[float] = field(default_factory=list)
    rel_error_history: list[float] = field(default_factory=list)


def gradient_descent(
    A: np.ndarray,
    b: np.ndarray,
    t: float,
    x0: np.ndarray | None = None,
    tol: float = 1e-6,
    max_iter: int = 10_000,
    x_ref: np.ndarray | None = None,
) -> GDResult:
    """Fixed-step gradient descent: x^(k+1) = x^(k) - t A^T (A x^(k) - b).

    Stops when ||x^(k) - x_ref|| / ||x_ref|| < tol if a reference solution is
    given, otherwise when ||grad f|| / ||A^T b|| < tol.
    Converges for 0 < t < 2 / sigma_max(A)^2.
    """
    x = np.zeros(A.shape[1]) if x0 is None else np.array(x0, dtype=float)
    scale = np.linalg.norm(A.T @ b)
    res = GDResult(x=x, iterations=0, converged=False)

    def rel_err(v):
        return np.linalg.norm(v - x_ref) / np.linalg.norm(x_ref) if x_ref is not None else np.nan

    res.f_history.append(f(A, b, x))
    res.rel_error_history.append(rel_err(x))
    g = grad_f(A, b, x)
    for k in range(1, max_iter + 1):
        x = x - t * g                      # x^(k) = x^(k-1) - t grad f(x^(k-1))
        g = grad_f(A, b, x)                # gradient at the new point
        res.f_history.append(f(A, b, x))
        e = rel_err(x)
        res.rel_error_history.append(e)
        if not np.isfinite(res.f_history[-1]):
            break  # diverged
        done = e < tol if x_ref is not None else np.linalg.norm(g) / scale < tol
        if done:
            res.converged = True
            break
    res.iterations = len(res.f_history) - 1
    res.x = x
    return res


def step_size_limit(A: np.ndarray) -> float:
    """Largest stable fixed step: 2 / sigma_max^2."""
    sigma_max = np.linalg.svd(A, compute_uv=False)[0]
    return 2.0 / sigma_max ** 2


def flop_counts(m: int, n: int, iterations: int) -> dict[str, int]:
    """Leading-order flop counts used in the slides."""
    return {
        "gd_per_iteration": 4 * m * n,
        "gd_total": 4 * m * n * iterations,
        "qr": 2 * m * n ** 2 - (2 * n ** 3) // 3,
        "normal_equations": m * n ** 2 + n ** 3 // 3,
    }
