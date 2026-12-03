"""Run every experiment from the presentation and save the figures.

Usage:  python run_experiments.py
Writes figures/*.png and results.json, and prints a summary table.
"""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.gd_lsq import (
    build_design_matrix,
    flop_counts,
    gradient_descent,
    load_data,
    scale_time,
    time_scale,
    solve_normal_equations,
    solve_qr,
)

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False})


def main():
    years, b = load_data()
    A = build_design_matrix(years)
    m, n = A.shape
    sigma = np.linalg.svd(A, compute_uv=False)
    sigma_max = sigma[0]
    print(f"Data: {m} months, {years.min():.2f} to {years.max():.2f}; A is {m} x {n}")
    print(f"sigma_max = {sigma_max:.3f}, step size limit 2/sigma_max^2 = {2 / sigma_max**2:.3e}")

    # ---- Direct solvers ----
    x_qr = solve_qr(A, b)
    reps = 200  # average over repeats: one run is dominated by startup overhead
    t0 = time.perf_counter()
    for _ in range(reps):
        solve_qr(A, b)
    t_qr = (time.perf_counter() - t0) / reps
    x_ne = solve_normal_equations(A, b)
    rel_ne = np.linalg.norm(x_ne - x_qr) / np.linalg.norm(x_qr)

    # ---- Fit summary ----
    fit = A @ x_qr
    rms = float(np.sqrt(np.mean((fit - b) ** 2)))
    amplitude = float(np.hypot(x_qr[3], x_qr[4]))
    tau = scale_time(years)
    _, half = time_scale(years)
    # d/ds of x0 + x1 tau + x2 tau^2, with dtau/ds = 1/half: ppm per year
    rate = lambda k: float((x_qr[1] + 2 * x_qr[2] * tau[k]) / half)
    print(f"Fit: rms error {rms:.2f} ppm, yearly cycle +/- {amplitude:.2f} ppm, "
          f"trend {rate(0):.2f} ppm/yr ({int(years[0])}) to {rate(-1):.2f} ppm/yr ({int(years[-1])})")

    # ---- Gradient descent, step size sweep ----
    sweep = {}
    for c in [0.5, 1.0, 1.9, 2.1]:
        r = gradient_descent(A, b, t=c / sigma_max**2, tol=1e-6, max_iter=300, x_ref=x_qr)
        sweep[c] = r
        if r.converged:
            status = f"{r.iterations} iterations to 6 correct digits"
        elif r.rel_error_history[-1] > r.rel_error_history[0]:
            status = "diverges"
        else:
            status = "still converging after 300 iterations"
        print(f"t = {c}/sigma_max^2: {status}")

    gd = gradient_descent(A, b, t=1 / sigma_max**2, tol=1e-6, max_iter=10_000, x_ref=x_qr)
    x = np.zeros(n)
    t0 = time.perf_counter()
    for _ in range(20):  # time the bare iteration loop, without the bookkeeping
        x = np.zeros(n)
        for _ in range(gd.iterations):
            x = x - (A.T @ (A @ x - b)) / sigma_max**2
    t_gd = (time.perf_counter() - t0) / 20

    flops = flop_counts(m, n, gd.iterations)
    print("\nMethod              Iterations   Flops          Time")
    print(f"QR                  direct       {flops['qr']:>12,}   {t_qr*1e3:.3f} ms")
    print(f"Normal equations    direct       {flops['normal_equations']:>12,}   (rel. diff from QR {rel_ne:.1e})")
    print(f"Gradient descent    {gd.iterations:<12} {flops['gd_total']:>12,}   {t_gd*1e3:.3f} ms")

    # ---- Figures ----
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(years, b, ".", ms=3, label="NOAA data")
    ax.plot(years, fit, lw=1.5, label="least squares fit")
    ax.set_xlabel("year"); ax.set_ylabel("CO$_2$ (ppm)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "fit.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    for c, r in sweep.items():
        ax.semilogy(np.maximum(r.rel_error_history, 1e-16), lw=2, label=f"t = {c}/σ_max²")
    ax.axhline(1e-6, ls="--", color="gray", lw=1)
    ax.set_xlabel("iteration k"); ax.set_ylabel("‖x⁽ᵏ⁾ − x*‖ / ‖x*‖"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "step_size_sweep.png", dpi=150); plt.close(fig)

    results = {
        "m": m, "n": n, "sigma_max": sigma_max,
        "x_qr": x_qr.tolist(), "rms_ppm": rms, "seasonal_amplitude_ppm": amplitude,
        "trend_ppm_per_year": {"start": rate(0), "end": rate(-1)},
        "normal_eq_rel_diff_from_qr": rel_ne,
        "gd_iterations_to_1e-6": {str(c): (r.iterations if r.converged else None) for c, r in sweep.items()},
        "flops": flops, "time_ms": {"qr": t_qr * 1e3, "gd": t_gd * 1e3},
    }
    Path("results.json").write_text(json.dumps(results, indent=2))
    print("\nSaved figures/ and results.json")


if __name__ == "__main__":
    main()
