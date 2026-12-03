import numpy as np

from src.gd_lsq import (
    build_design_matrix,
    gradient_descent,
    load_data,
    solve_normal_equations,
    solve_qr,
    step_size_limit,
)


def test_gd_matches_qr_on_random_problem():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(200, 5))
    b = rng.normal(size=200)
    x_qr = solve_qr(A, b)
    t = 0.5 * step_size_limit(A)  # t = 1 / sigma_max^2
    r = gradient_descent(A, b, t=t, tol=1e-10, max_iter=50_000, x_ref=x_qr)
    assert r.converged
    assert np.allclose(r.x, x_qr, rtol=1e-8)


def test_qr_matches_lstsq_and_normal_equations():
    years, b = load_data()
    A = build_design_matrix(years)
    x_qr = solve_qr(A, b)
    x_ls = np.linalg.lstsq(A, b, rcond=None)[0]
    assert np.allclose(x_qr, x_ls)
    assert np.allclose(solve_normal_equations(A, b), x_qr)


def test_step_too_large_diverges():
    years, b = load_data()
    A = build_design_matrix(years)
    t = 1.05 * step_size_limit(A)  # just past 2 / sigma_max^2
    r = gradient_descent(A, b, t=t, max_iter=300, x_ref=solve_qr(A, b))
    assert not r.converged
    assert r.rel_error_history[-1] > r.rel_error_history[0]


def test_function_decreases_each_step():
    years, b = load_data()
    A = build_design_matrix(years)
    r = gradient_descent(A, b, t=0.5 * step_size_limit(A), max_iter=100)
    f = np.array(r.f_history)
    assert np.all(np.diff(f) <= 1e-9 * f[:-1])  # f(x^(k+1)) <= f(x^(k))


def test_stops_on_gradient_without_reference():
    years, b = load_data()
    A = build_design_matrix(years)
    r = gradient_descent(A, b, t=0.5 * step_size_limit(A), tol=1e-10, max_iter=10_000)
    assert r.converged
    assert np.allclose(r.x, solve_qr(A, b), rtol=1e-6)


def test_time_scaled_exactly_to_unit_interval():
    from src.gd_lsq import scale_time
    years, _ = load_data()
    tau = scale_time(years)
    assert np.isclose(tau.min(), -1) and np.isclose(tau.max(), 1)
