#!/usr/bin/env python3
"""Symbolic and exact-rational verification suite for TC-WP-2026-03 (v2.0).

Scope (documented transparently in Appendix B of TC-WP-2026-03.tex):
  This script verifies selected symbolic algebraic identities, definite integrals,
  exact finite-dimensional counterexamples, and numerical regression invariants
  supporting Sections 2--5 and Appendix A. All checks use a fail-closed runtime
  verifier (_SuiteChecker.require) that remains active under `python -O` and
  counts executed predicates dynamically. See Table B.1 in Appendix B for the
  item-by-item verification coverage matrix.

Author: Transfinite Capital Research <contact@transfinitecapital.com>
License: CC-BY-4.0
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PYDEPS = PROJECT_ROOT / "work" / "pydeps"
if PYDEPS.exists() and str(PYDEPS) not in sys.path:
    sys.path.insert(0, str(PYDEPS))

try:
    import sympy as sp
    HAS_SYMPY = True
except Exception:
    sp = None  # type: ignore[assignment]
    HAS_SYMPY = False

import numpy as np


class _SuiteChecker:
    """Fail-closed check counter immune to python -O optimization stripping."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.count = 0

    def require(self, condition: object, message: str = "check failed") -> None:
        if not bool(condition):
            raise RuntimeError(f"[{self.name}] Verification failure: {message}")
        self.count += 1


def verify_suite_1_prop_2_1_and_garch() -> int:
    """Suite 1: Proposition 2.1, Remark 2.2 outlier limits, and exogenous GARCH moments."""
    chk = _SuiteChecker("Suite 1")

    omega = Fraction(8, 100)
    a_arch = Fraction(22, 100)
    b_garch = Fraction(70, 100)
    e_psi = a_arch + b_garch
    e_psi2 = 3 * a_arch**2 + 2 * a_arch * b_garch + b_garch**2
    e_sig2 = omega / (1 - e_psi)
    gamma_sig = (omega**2 + 2 * omega * e_psi * e_sig2) / (1 - e_psi2)
    chk.require(e_sig2 == Fraction(1, 1), f"Expected unit E[sigma^2], got {e_sig2}")
    chk.require(e_psi2 == Fraction(9432, 10000), f"Expected E[psi^2]=0.9432, got {e_psi2}")
    chk.require(gamma_sig == Fraction(192, 71), f"Expected gamma_sigma=192/71, got {gamma_sig}")

    if not HAS_SYMPY:
        return chk.count

    w = sp.Symbol("w", positive=True)
    nu_s = sp.Symbol("nu_s", positive=True)

    nu_val = nu_s + 4
    pdf_chi2 = (w ** (nu_val / 2 - 1) * sp.exp(-w / 2)) / (
        2 ** (nu_val / 2) * sp.gamma(nu_val / 2)
    )
    ew_inv1 = sp.simplify(sp.integrate(w ** (-1) * pdf_chi2, (w, 0, sp.oo)))
    ew_inv2 = sp.simplify(sp.integrate(w ** (-2) * pdf_chi2, (w, 0, sp.oo)))
    chk.require(sp.simplify(ew_inv1 - 1 / (nu_val - 2)) == 0, "E[w^-1] mismatch")
    chk.require(
        sp.simplify(ew_inv2 - 1 / ((nu_val - 2) * (nu_val - 4))) == 0,
        "E[w^-2] mismatch",
    )

    nu_val8 = nu_s + 8
    pdf_chi2_8 = (w ** (nu_val8 / 2 - 1) * sp.exp(-w / 2)) / (
        2 ** (nu_val8 / 2) * sp.gamma(nu_val8 / 2)
    )
    ew_inv4 = sp.simplify(sp.integrate(w ** (-4) * pdf_chi2_8, (w, 0, sp.oo)))
    expected_inv4 = 1 / (
        (nu_val8 - 2) * (nu_val8 - 4) * (nu_val8 - 6) * (nu_val8 - 8)
    )
    chk.require(sp.simplify(ew_inv4 - expected_inv4) == 0, "E[w^-4] mismatch")
    chk.require(sp.limit(ew_inv4, nu_s, 0, dir="+") == sp.oo, "nu->8+ pole mismatch")

    es2 = sp.simplify((nu_val - 2) * ew_inv1)
    es4 = sp.simplify((nu_val - 2) ** 2 * ew_inv2)
    kappa_nu = sp.simplify(3 * es4)
    chk.require(es2 == 1, "Unit covariance normalization failed")
    chk.require(
        sp.simplify(kappa_nu - 3 * (nu_val - 2) / (nu_val - 4)) == 0,
        "Kurtosis factor mismatch",
    )

    n_sym = sp.Symbol("n", integer=True, positive=True)
    tr_s, tr_s2 = sp.symbols("tr_s tr_s2", positive=True)
    gam_sym = sp.Symbol("gamma_sig", positive=True)

    single_var = sp.simplify((kappa_nu / 3) * (tr_s**2 + 2 * tr_s2) - tr_s2)
    risk_n = sp.simplify(single_var / n_sym)
    expected_risk = ((kappa_nu / 3) * tr_s**2 + (2 * kappa_nu / 3 - 1) * tr_s2) / n_sym
    chk.require(sp.simplify(risk_n - expected_risk) == 0, "i.i.d. Frobenius risk mismatch")
    chk.require(
        sp.simplify(sp.limit(risk_n, nu_s, sp.oo) - (tr_s**2 + tr_s2) / n_sym) == 0,
        "Gaussian limit mismatch",
    )
    chk.require(sp.limit(risk_n, nu_s, 0, dir="+") == sp.oo, "nu->4+ pole mismatch")

    rho = sp.Symbol("rho", positive=True)
    n_test = 6
    lag_direct = sum((n_test - h) * rho**h for h in range(1, n_test))
    lag_closed = rho * ((n_test - 1) - n_test * rho + rho**n_test) / (1 - rho) ** 2
    chk.require(sp.simplify(lag_direct - lag_closed) == 0, "Geometric lag sum mismatch")

    garch_diag = sp.simplify(
        ((gam_sym * kappa_nu / 3) * (tr_s**2 + 2 * tr_s2) - tr_s2) / n_sym
    )
    garch_expected = (
        (gam_sym * kappa_nu / 3) * tr_s**2 + (2 * gam_sym * kappa_nu / 3 - 1) * tr_s2
    ) / n_sym
    chk.require(sp.simplify(garch_diag - garch_expected) == 0, "GARCH diagonal risk mismatch")

    R = sp.Symbol("R", positive=True)
    p_sym, n_pos = sp.symbols("p_sym n_pos", positive=True)
    tr_S_out = R**2 / n_pos
    tr_S2_out = R**4 / n_pos**2
    mu_out = tr_S_out / p_sym
    d2_out = (tr_S2_out - p_sym * (mu_out**2)) / p_sym
    b_bar2_out = (R**4 / n_pos - tr_S2_out) / (p_sym * n_pos)
    lw_ratio_lim = sp.simplify(sp.limit(b_bar2_out / d2_out, R, sp.oo))
    chk.require(
        sp.simplify(lw_ratio_lim - (1 - 1 / n_pos) / (1 - 1 / p_sym)) == 0,
        "Remark 2.2 LW single-outlier limit mismatch",
    )

    oas_num = (1 - 2 / p_sym) * tr_S2_out + tr_S_out**2
    oas_den = (n_pos + 1 - 2 / p_sym) * (tr_S2_out - tr_S_out**2 / p_sym)
    oas_ratio_lim = sp.simplify(sp.limit(oas_num / oas_den, R, sp.oo))
    chk.require(
        sp.simplify(oas_ratio_lim - 2 / (n_pos + 1 - 2 / p_sym)) == 0,
        "Remark 2.2 OAS single-outlier limit mismatch",
    )

    return chk.count


def verify_suite_2_thm_3_1_coercivity_and_counterexamples() -> int:
    """Suite 2: Theorem 3.1 separation (M1), Hadamard coercivity (M2), CWH oracle & F2/F3 counterexamples."""
    chk = _SuiteChecker("Suite 2")

    s1, s2 = Fraction(9, 5), Fraction(1, 5)
    T_true = s1**2 + s2**2
    chk.require(T_true == Fraction(82, 25), "T_true mismatch")
    tr_M0_sq = Fraction(4, 1)
    p_f, n_f = Fraction(2, 1), Fraction(1, 1)
    T_hat_pilot = (tr_M0_sq - p_f**3 / (n_f * (p_f + 2))) / (
        1 + (p_f - 2) / (n_f * (p_f + 2))
    )
    chk.require(
        T_hat_pilot == Fraction(2, 1) and T_hat_pilot != T_true,
        "F2 pilot bias counterexample mismatch",
    )

    V_ora_ex = (p_f**3 + (p_f - 2) * T_true) / (n_f * (p_f + 2))
    alpha_ora_ex = V_ora_ex / (V_ora_ex + (T_true - p_f))
    chk.require(alpha_ora_ex == Fraction(25, 41), "alpha_ora^* counterexample mismatch")

    lhs_bad = (1 - Fraction(1, 10)) * 2 * Fraction(4 - 1, 4)
    chk.require(lhs_bad == Fraction(27, 20) > Fraction(1, 1), "M2 subspace counterexample mismatch")

    if not HAS_SYMPY:
        return chk.count

    alpha, mu_hat = sp.symbols("alpha mu_hat", positive=True)
    G_sym, I_sym = sp.symbols("G_sym I_sym", positive=True)
    alpha_prime = 1 - (1 - alpha) / mu_hat
    tau_prime = alpha / (mu_hat - 1 + alpha)
    pl_rhs = sp.simplify((1 - alpha_prime) * G_sym + alpha_prime * tau_prime * I_sym)
    rt_rhs = sp.simplify(((1 - alpha) * G_sym + alpha * I_sym) / mu_hat)
    chk.require(sp.simplify(pl_rhs - rt_rhs) == 0, "M1 variational reparameterization mismatch")

    k1 = sp.Symbol("k1", positive=True)
    dk2, dk3 = sp.symbols("dk2 dk3", nonnegative=True)
    k2 = k1 + dk2
    k3 = k2 + dk3
    b11, b12, b21, b22, b31, b32 = sp.symbols("b11 b12 b21 b22 b31 b32", real=True)
    B_mat = sp.Matrix([[b11, b12], [b21, b22], [b31, b32]])
    K_diag = sp.diag(k1, k2, k3)
    det_gram_K = sp.expand((B_mat.T * K_diag * B_mat).det())
    det_gram_I = sp.expand((B_mat.T * B_mat).det())
    cb_gap = sp.factor(det_gram_K - k1 * k2 * det_gram_I)
    m13 = b11 * b32 - b12 * b31
    m23 = b21 * b32 - b22 * b31
    expected_cb_gap = sp.expand(k1 * dk3 * m13**2 + k2 * (dk2 + dk3) * m23**2)
    chk.require(sp.simplify(cb_gap - expected_cb_gap) == 0, "Cauchy-Binet coercivity gap mismatch")

    p, n, tr_ss2 = sp.symbols("p n tr_ss2", positive=True)
    lmin_env = alpha / (1 + (1 - alpha) * (p - 1))
    kappa_env = p / lmin_env
    chk.require(sp.simplify(lmin_env.subs(alpha, 1) - 1) == 0, "lmin envelope at alpha=1 failed")
    chk.require(sp.simplify(kappa_env.subs(alpha, 1) - p) == 0, "kappa envelope at alpha=1 failed")

    V = (p**3 + (p - 2) * tr_ss2) / (n * (p + 2))
    B2 = tr_ss2 - p
    alpha_r = sp.Symbol("alpha_r", real=True)
    R_ora = (1 - alpha_r) ** 2 * V + alpha_r**2 * B2
    alpha_star = sp.solve(sp.Eq(sp.diff(R_ora, alpha_r), 0), alpha_r)[0]
    chk.require(sp.simplify(sp.diff(R_ora, alpha_r, 2) - 2 * (V + B2)) == 0, "Convexity check failed")

    num_cf = p**2 + (1 - 2 / p) * tr_ss2
    den_cf = (p**2 - n * p - 2 * n) + (n + 1 + 2 * (n - 1) / p) * tr_ss2
    chk.require(sp.simplify(alpha_star - num_cf / den_cf) == 0, "CWH oracle closed-form mismatch")
    chk.require(sp.simplify((num_cf / den_cf).subs(tr_ss2, p) - 1) == 0, "Isotropic alpha_ora=1 failed")

    gap_p = sp.Symbol("gap_p", nonnegative=True)
    v_upper_diff = sp.together(2 * p**2 / n - V.subs(tr_ss2, p**2 - gap_p))
    expected_v_diff = (6 * p**2 + (p - 2) * gap_p) / (n * (p + 2))
    chk.require(sp.simplify(v_upper_diff - expected_v_diff) == 0, "Exact 6*p^2 variance gap failed")

    phi = sp.Symbol("phi", real=True)
    v1_sq = (sp.Rational(9, 5) * sp.cos(phi) ** 2) / (
        sp.Rational(9, 5) * sp.cos(phi) ** 2 + sp.Rational(1, 5) * sp.sin(phi) ** 2
    )
    ev1_sq = sp.simplify(sp.integrate(v1_sq, (phi, 0, sp.pi / 2)) / (sp.pi / 2))
    t_tan = sp.Symbol("t_tan", positive=True)
    ev1_sq_tan = sp.simplify(
        (2 / sp.pi) * sp.integrate(9 / ((9 + t_tan**2) * (1 + t_tan**2)), (t_tan, 0, sp.oo))
    )
    chk.require(
        ev1_sq == sp.Rational(3, 4) and ev1_sq_tan == sp.Rational(3, 4),
        "Elliptical direction expectation E[v_1^2]=3/4 failed",
    )

    h = sp.Symbol("h", real=True)
    a_of_h = sp.simplify(1 - h / (1 + h - h**2))
    R_rt_h = (
        2 * h**2
        - 2 * h * (2 * (sp.Rational(9, 5) * ev1_sq + sp.Rational(1, 5) * (1 - ev1_sq)) - 2)
        + ((sp.Rational(9, 5) - 1) ** 2 + (sp.Rational(1, 5) - 1) ** 2)
    )
    chk.require(
        sp.simplify(R_rt_h - (2 * h**2 - sp.Rational(8, 5) * h + sp.Rational(32, 25))) == 0,
        "Exact fixed-point Frobenius risk parabola failed",
    )
    h_opt = sp.solve(sp.Eq(sp.diff(R_rt_h, h), 0), h)[0]
    a_rt_opt = sp.simplify(a_of_h.subs(h, h_opt))
    chk.require(h_opt == sp.Rational(2, 5), "h_opt != 2/5")
    chk.require(a_rt_opt == sp.Rational(21, 31), "a_rt_opt != 21/31")
    chk.require(a_rt_opt != sp.Rational(25, 41), "Surrogate vs fixed-point optima must differ")

    return chk.count


def verify_suite_3_prop_3_3_and_f1_repair() -> int:
    """Suite 3: Projective contraction, global (1-eta) bound (M3.4), and F1.4 relative-whitening repair."""
    chk = _SuiteChecker("Suite 3")

    chk.require(
        Fraction(1, 4) * Fraction(1 + Fraction(1, 8), 1 - Fraction(1, 8)) == Fraction(9, 28),
        "9/28 resolvent ratio failed",
    )
    chk.require(Fraction(9, 28) < Fraction(1, 2), "9/28 < 1/2 failed")
    chk.require(Fraction(28, 19) * Fraction(2 * 9, 7) == Fraction(72, 19) < Fraction(6, 1), "72/19 < 6 failed")
    chk.require(36 * 768 == 27648, "27648 constant failed")
    chk.require(4 * (128**2) == 65536, "65536 constant failed")
    chk.require(4.0 * math.exp(-2.0) < math.log(18.0), "4*exp(-2) < log(18) failed")
    chk.require(
        27648.0 * math.log(18.0) + 65536.0 < (2**18) * math.log(18.0),
        "Sharp concentration constant budget failed",
    )

    if not HAS_SYMPY:
        return chk.count

    alpha = sp.Symbol("alpha", positive=True)
    oma = sp.Symbol("oma", positive=True)
    g_max = sp.Symbol("g_max", positive=True)
    xi = sp.Symbol("xi", nonnegative=True)
    gap_xi = sp.Symbol("gap_xi", nonnegative=True)

    eta = alpha / (alpha + oma * g_max)
    beta_s = sp.Symbol("beta_s", nonnegative=True)
    beta = 1 + beta_s
    omg = sp.Symbol("omg", nonnegative=True)
    gamma = 1 - omg

    upper_diff = sp.simplify(
        ((1 - eta) * beta + eta) * (oma * xi + alpha) - (oma * beta * xi + alpha)
    )
    lower_diff = sp.simplify(
        (oma * gamma * xi + alpha) - ((1 - eta) * gamma + eta) * (oma * xi + alpha)
    )
    chk.require(sp.simplify(upper_diff - oma * eta * beta_s * (g_max - xi)) == 0, "Upper sandwich failed")
    chk.require(sp.simplify(lower_diff - oma * eta * omg * (g_max - xi)) == 0, "Lower sandwich failed")
    chk.require(sp.simplify(upper_diff.subs(g_max - xi, gap_xi)) >= 0, "Sandwich positivity failed")

    t_eta = sp.Symbol("t_eta", positive=True)
    eta_sub = 1 / (1 + t_eta)
    gamma_sub = 1 / (1 + sp.Symbol("t_gam", nonnegative=True))
    mult_diff_exact = sp.factor(
        (1 - eta_sub) - ((1 - eta_sub) * gamma_sub) / ((1 - eta_sub) * gamma_sub + eta_sub)
    )
    chk.require(mult_diff_exact >= 0, "M3.4 global (1-eta) multiplier bound failed")

    u, v = sp.symbols("u v", nonnegative=True)
    kap_s = sp.Symbol("kap_s", nonnegative=True)
    kappa_0 = 1 + kap_s
    f_u = sp.log((1 - eta) * sp.exp(u) + eta)
    h_v = -sp.log((1 - eta) * sp.exp(-v) + eta)
    df_du = sp.simplify(sp.diff(f_u, u))
    dh_dv = sp.simplify(sp.diff(h_v, v))
    rho_H = sp.simplify(1 - alpha / (alpha + oma * g_max * kappa_0))
    chk.require(sp.simplify(df_du.subs(u, sp.log(kappa_0)) - rho_H) == 0, "df/du max failed")
    chk.require(sp.simplify(sp.diff(df_du, u)) > 0, "f convexity failed")
    chk.require(sp.factor(sp.diff(dh_dv, v)) < 0, "h concavity failed")
    chk.require(sp.factor(rho_H - dh_dv.subs(v, 0)) >= 0, "rho_H >= 1 - eta failed")

    c_b, dc = sp.symbols("c_b dc", positive=True)
    c_a = c_b + dc
    u_a, u_b = sp.symbols("u_a u_b", positive=True)
    R_rem = sp.Symbol("R_rem", nonnegative=True)
    num_exch = sp.expand(
        (c_a * u_a**2 - c_b * u_b**2) * (c_a * u_b**2 + c_b * u_a**2 + R_rem)
        + (c_a * u_b**2 - c_b * u_a**2) * (c_a * u_a**2 + c_b * u_b**2 + R_rem)
    )
    expected_exch = sp.expand(
        2 * (c_a**2 - c_b**2) * u_a**2 * u_b**2 + (c_a - c_b) * (u_a**2 + u_b**2) * R_rem
    )
    chk.require(sp.simplify(num_exch - expected_exch) == 0, "Exchangeability identity failed")
    chk.require(expected_exch > 0, "Exchangeability positivity failed")

    d_b, dd = sp.symbols("d_b dd", positive=True)
    d_a = d_b + dd
    ratio_gap = sp.factor((c_a * d_a) / (c_b * d_b) - (c_a / c_b))
    chk.require(ratio_gap > 0, "Relative-whitening condition bound c_max/c_min <= kappa failed")

    eta_h = sp.Symbol("eta_h", positive=True)
    ed_s, eu_s, ev_s = sp.symbols("ed_s eu_s ev_s", nonnegative=True)
    e_delta, eu, ev = 1 + ed_s, 1 + eu_s, 1 + ev_s
    slack1_sub = sp.expand(
        e_delta * ((1 - eta_h) * eu + eta_h) - eu * ((1 - eta_h) + eta_h * ev)
    )
    target_lhs_rhs = sp.expand(ed_s - (eta_h - ed_s * (1 - eta_h)) * (eu * ev - 1))
    chk.require(
        sp.simplify((target_lhs_rhs - slack1_sub) - ed_s * (1 - eta_h) * (1 + eu_s) * ev_s) == 0,
        "Nonlinear resolvent slack identity failed",
    )

    x_pos = sp.Symbol("x_pos", positive=True)
    g_tail = x_pos**2 * sp.exp(-x_pos)
    crit_pts = sp.solve(sp.Eq(sp.diff(g_tail, x_pos), 0), x_pos)
    chk.require(crit_pts == [2], "x^2 exp(-x) critical point != 2")
    chk.require(sp.simplify(g_tail.subs(x_pos, 2) - 4 * sp.exp(-2)) == 0, "4*exp(-2) max failed")
    chk.require(bool(4 * sp.exp(-2) < sp.log(18)), "Symbolic 4*exp(-2) < log(18) failed")

    t1, t2, t3 = sp.symbols("t1 t2 t3", real=True)
    thetas = [t1, t2, t3]
    lhs_cheb = sum(t * (1 - sp.exp(-t)) for t in thetas) - sp.Rational(1, 3) * sum(
        thetas
    ) * sum(1 - sp.exp(-t) for t in thetas)
    rhs_cheb = sp.Rational(1, 6) * sum(
        (ti - tj) * (sp.exp(-tj) - sp.exp(-ti)) for ti in thetas for tj in thetas
    )
    chk.require(sp.simplify(lhs_cheb - rhs_cheb) == 0, "Chebyshev geodesic identity failed")

    return chk.count


def verify_suite_4_spherical_and_nonlinear_kernel() -> int:
    """Suite 4: Spherical Haar / Beta moments (Appendix A.1) and Epanechnikov Hilbert transform."""
    chk = _SuiteChecker("Suite 4")
    if not HAS_SYMPY:
        return chk.count

    p_sym = sp.Symbol("p_sym", positive=True)
    eu2 = sp.gammasimp(
        (sp.beta(sp.Rational(3, 2), (p_sym - 1) / 2) / sp.beta(sp.Rational(1, 2), (p_sym - 1) / 2)).rewrite(sp.gamma)
    )
    eu4 = sp.gammasimp(
        (sp.beta(sp.Rational(5, 2), (p_sym - 1) / 2) / sp.beta(sp.Rational(1, 2), (p_sym - 1) / 2)).rewrite(sp.gamma)
    )
    eu2_u2 = sp.simplify((1 - p_sym * eu4) / (p_sym * (p_sym - 1)))
    chk.require(sp.simplify(eu2 - 1 / p_sym) == 0, "E[u_1^2] failed")
    chk.require(sp.simplify(eu4 - 3 / (p_sym * (p_sym + 2))) == 0, "E[u_1^4] failed")
    chk.require(sp.simplify(eu2_u2 - 1 / (p_sym * (p_sym + 2))) == 0, "E[u_1^2 u_2^2] failed")

    a11, a12, a13, a22, a23, a33 = sp.symbols("a11 a12 a13 a22 a23 a33", real=True)
    b11, b12, b13, b22, b23, b33 = sp.symbols("b11 b12 b13 b22 b23 b33", real=True)
    A = sp.Matrix([[a11, a12, a13], [a12, a22, a23], [a13, a23, a33]])
    B = sp.Matrix([[b11, b12, b13], [b12, b22, b23], [b13, b23, b33]])
    theta, phi = sp.symbols("theta phi", real=True)
    u_vec = sp.Matrix(
        [sp.sin(theta) * sp.cos(phi), sp.sin(theta) * sp.sin(phi), sp.cos(theta)]
    )
    integrand = sp.expand(
        (u_vec.T * A * u_vec)[0] * (u_vec.T * B * u_vec)[0] * sp.sin(theta) / (4 * sp.pi)
    )
    lhs_s2 = sp.simplify(sp.integrate(sp.integrate(integrand, (phi, 0, 2 * sp.pi)), (theta, 0, sp.pi)))
    rhs_s2 = sp.simplify((sp.trace(A) * sp.trace(B) + 2 * sp.trace(A * B)) / 15)
    chk.require(sp.simplify(lhs_s2 - rhs_s2) == 0, "S^2 quadratic-form integral failed")

    ps = sp.Symbol("ps", nonnegative=True)
    for k in range(1, 7):
        moment_k = sp.gammasimp(
            p_sym**k
            * sp.gamma(sp.Rational(1, 2) + k)
            / sp.gamma(sp.Rational(1, 2))
            * sp.gamma(p_sym / 2)
            / sp.gamma(p_sym / 2 + k)
        )
        double_fact = sp.factorial2(2 * k - 1)
        diff_mom = sp.together((double_fact - moment_k).subs(p_sym, 1 + ps))
        num_m, den_m = sp.fraction(diff_mom)
        chk.require(
            all(c >= 0 for c in sp.expand(num_m).as_poly(ps).coeffs()) and sp.expand(den_m) > 0,
            f"Beta sub-chi2 dominance failed at k={k}",
        )

    for m in range(1, 11):
        ratio = sp.Rational(int(sp.factorial2(4 * m - 1)), int(sp.factorial(2 * m)))
        chk.require(ratio <= 4**m, f"MGF coefficient bound failed at m={m}")

    t_var = sp.Symbol("t_var", real=True)
    u_big = sp.Symbol("u_big", positive=True)
    kap_e = sp.Rational(3, 4) / sp.sqrt(5) * (1 - t_var**2 / 5)
    chk.require(sp.simplify(sp.integrate(kap_e, (t_var, -sp.sqrt(5), sp.sqrt(5))) - 1) == 0, "Epanechnikov mass")
    chk.require(sp.simplify(sp.integrate(t_var**2 * kap_e, (t_var, -sp.sqrt(5), sp.sqrt(5))) - 1) == 0, "Epanechnikov var")

    h_kap = -3 * u_big / (10 * sp.pi) + (3 / (4 * sp.sqrt(5) * sp.pi)) * (
        1 - u_big**2 / 5
    ) * sp.log((u_big - sp.sqrt(5)) / (u_big + sp.sqrt(5)))
    asymp_prod = sp.limit(u_big * h_kap, u_big, sp.oo)
    chk.require(sp.simplify(asymp_prod + 1 / sp.pi) == 0, "Hilbert transform asymptotic failed")

    return chk.count


def verify_suite_5_gmv_leverage_and_regressions() -> int:
    """Suite 5: Theorem 4.1, Corollary 4.2 p=1000 attainment, and numerical regression checks."""
    chk = _SuiteChecker("Suite 5")

    p_att = 1000
    n_plus, n_minus = 900, 100
    u_dot_s = Fraction(n_plus - n_minus, p_att)
    chk.require(u_dot_s == Fraction(4, 5), "u_dot_s != 4/5")
    v_norm_sq = (25 * 1 - 40 * u_dot_s + 16 * 1) / Fraction(9, 1)
    u_dot_v = (5 * u_dot_s - 4 * 1) / Fraction(3, 1)
    chk.require(v_norm_sq == Fraction(1, 1) and u_dot_v == Fraction(0, 1), "v orthonormal check failed")

    coeff_u_in_Bu = Fraction(8, 5) + Fraction(6, 5) * Fraction(-4, 3)
    coeff_s_in_Bu = Fraction(6, 5) * Fraction(5, 3)
    chk.require(coeff_u_in_Bu == Fraction(0, 1) and coeff_s_in_Bu == Fraction(2, 1), "B*u = 2*s check failed")

    w_plus = Fraction(1, 800)
    w_minus = Fraction(-1, 800)
    chk.require(n_plus * w_plus + n_minus * w_minus == Fraction(1, 1), "Budget sum != 1")
    gross_lev_exact = n_plus * abs(w_plus) + n_minus * abs(w_minus)
    kap_exact = Fraction(4, 1)
    kantorovich_bound_exact = (kap_exact + 1) / (2 * 2)
    chk.require(
        gross_lev_exact == Fraction(5, 4) == kantorovich_bound_exact,
        "Exact rational p=1000 leverage attainment failed",
    )

    ones_1k = np.ones(p_att, dtype=np.float64)
    u_1k = ones_1k / math.sqrt(p_att)
    s_1k = np.concatenate([np.ones(n_plus), -np.ones(n_minus)]) / math.sqrt(p_att)
    v_1k = (s_1k - 0.8 * u_1k) / 0.6
    q_1k = (u_1k + 2.0 * v_1k) / math.sqrt(5.0)
    Sigma_1k = np.eye(p_att) - 0.75 * np.outer(q_1k, q_1k)
    eigs_1k = np.linalg.eigvalsh(Sigma_1k)
    cond_1k = float(eigs_1k[-1] / eigs_1k[0])
    L_1k = np.linalg.cholesky(Sigma_1k)
    y_1k = np.linalg.solve(L_1k.T, np.linalg.solve(L_1k, ones_1k))
    w_1k = y_1k / float(np.sum(y_1k))
    chk.require(abs(cond_1k - 4.0) < 1e-11, f"Float64 kappa(Sigma_1k)={cond_1k} != 4")
    chk.require(abs(float(np.sum(np.abs(w_1k))) - 1.25) < 1e-12, "Float64 ||w_1k||_1 != 1.25")

    def _unit_rt_fixed_point(X_mat: np.ndarray, alpha_val: float) -> np.ndarray:
        norms = np.linalg.norm(X_mat, axis=1, keepdims=True)
        U_dir = X_mat / norms
        n_obs, p_dim = U_dir.shape
        Sig = np.eye(p_dim, dtype=np.float64)
        for _ in range(200):
            L = np.linalg.cholesky(Sig)
            V = np.linalg.solve(L, U_dir.T)
            quad = np.sum(V * V, axis=0)
            W = U_dir / np.sqrt(quad)[:, None]
            G = (p_dim / n_obs) * (W.T @ W)
            T_mat = (1.0 - alpha_val) * G + alpha_val * np.eye(p_dim)
            Sig_next = T_mat * (p_dim / float(np.trace(T_mat)))
            if np.linalg.norm(Sig_next - Sig, ord="fro") / np.linalg.norm(Sig, ord="fro") <= 1e-12:
                Sig = Sig_next
                break
            Sig = Sig_next
        return Sig

    X_base = np.eye(2, dtype=np.float64)
    X_scaled = np.diag([1e-10, 1.0])
    Sig_base = _unit_rt_fixed_point(X_base, 0.5)
    Sig_scaled = _unit_rt_fixed_point(X_scaled, 0.5)
    chk.require(np.linalg.norm(Sig_base - np.eye(2), ord="fro") < 1e-14, "X=I_2 fixed point != I_2")
    chk.require(np.linalg.norm(Sig_base - Sig_scaled, ord="fro") == 0.0, "1e-10 scaling invariance failed")

    for _, n_test in [(102, 2), (500, 1), (50, 10**8)]:
        a_min = min(0.99, 1e-3 / math.sqrt(n_test))
        chk.require(0.0 < a_min < 1.0, "Vanishing floor domain check failed")
    chk.require(min(0.99, 1e-3 / math.sqrt(10**10)) == 1e-8, "Vanishing floor asymptotic decay failed")

    if not HAS_SYMPY:
        return chk.count

    s1, s2, s3 = sp.symbols("s1 s2 s3", positive=True)
    h11, h12, h13, h22, h23, h33 = sp.symbols("h11 h12 h13 h22 h23 h33", real=True)
    Sigma = sp.diag(s1, s2, s3)
    Sigma_inv_half = sp.diag(1 / sp.sqrt(s1), 1 / sp.sqrt(s2), 1 / sp.sqrt(s3))
    Sigma_hat = sp.Matrix([[h11, h12, h13], [h12, h22, h23], [h13, h23, h33]])
    ones = sp.Matrix([1, 1, 1])

    Sigma_inv = Sigma.inv()
    V_star = 1 / (ones.T * Sigma_inv * ones)[0]
    Sigma_hat_inv = Sigma_hat.inv()
    w_hat = (Sigma_hat_inv * ones) / (ones.T * Sigma_hat_inv * ones)[0]
    vr_minus_1 = sp.together(((w_hat.T * Sigma * w_hat)[0] / V_star) - 1)

    A = Sigma_inv_half * Sigma_hat * Sigma_inv_half
    A_inv = A.inv()
    e_star = (Sigma_inv_half * ones) / sp.sqrt((ones.T * Sigma_inv * ones)[0])
    P_perp = sp.eye(3) - e_star * e_star.T
    perp_vec = P_perp * A_inv * e_star
    rhs_identity = sp.together((perp_vec.dot(perp_vec)) / ((e_star.T * A_inv * e_star)[0]) ** 2)
    chk.require(sp.simplify(vr_minus_1 - rhs_identity) == 0, "3x3 GMV Pythagorean identity failed")

    m = sp.Symbol("m", positive=True)
    dm = sp.Symbol("dm", nonnegative=True)
    M = m + dm
    kappa = M / m
    mu = sp.Symbol("mu", positive=True)
    kantorovich_diff = sp.simplify(
        (m + M) ** 2 / (4 * m * M) - ((m + M) * mu - m * M) / mu**2
    )
    expected_sq = ((m + M) * mu - 2 * m * M) ** 2 / (4 * m * M * mu**2)
    chk.require(sp.simplify(kantorovich_diff - expected_sq) == 0, "Kantorovich square-completion failed")

    w_star = M / (m + M)
    ratio_attained = (w_star * m**2 + (1 - w_star) * M**2) / (
        w_star * m + (1 - w_star) * M
    ) ** 2 - 1
    kantorovich_rhs = (kappa - 1) ** 2 / (4 * kappa)
    chk.require(sp.simplify(ratio_attained - kantorovich_rhs) == 0, "Harmonic-mean attainment failed")
    chk.require(
        sp.simplify(1 + kantorovich_rhs - (kappa + 1) ** 2 / (4 * kappa)) == 0,
        "Corollary 4.2 gross-leverage envelope failed",
    )

    return chk.count


def verify_suite_6_radial_ambiguity_and_fold_centering() -> int:
    """Suite 6: Radial-ambiguity GMV minimax regret, fold-training centering invariance, and estimated-origin witness."""
    chk = _SuiteChecker("Suite 6")

    # 1. Exact rational check of 2-asset radial-ambiguity counterexample at a = 4/5 = 0.8:
    # Z = (cos theta, sin theta), R^2(theta) = 1 +- a cos(2 theta) => Sigma^{(+)} = diag((2+a)/4, (2-a)/4),
    # Sigma^{(-)} = diag((2-a)/4, (2+a)/4), V_* = (4 - a^2)/16, minimax regret = a^2 / (4 - a^2) = 4/21.
    a_rat = Fraction(4, 5)
    sig_plus = (Fraction(2, 1) + a_rat) / 4, (Fraction(2, 1) - a_rat) / 4
    sig_minus = (Fraction(2, 1) - a_rat) / 4, (Fraction(2, 1) + a_rat) / 4
    inv_p0, inv_p1 = 1 / sig_plus[0], 1 / sig_plus[1]
    w_opt_plus = (inv_p0 / (inv_p0 + inv_p1), inv_p1 / (inv_p0 + inv_p1))
    inv_m0, inv_m1 = 1 / sig_minus[0], 1 / sig_minus[1]
    w_opt_minus = (inv_m0 / (inv_m0 + inv_m1), inv_m1 / (inv_m0 + inv_m1))
    chk.require(
        w_opt_plus == (Fraction(3, 10), Fraction(7, 10))
        and w_opt_minus == (Fraction(7, 10), Fraction(3, 10)),
        "Opposite optimal GMV weights (0.3, 0.7) vs (0.7, 0.3) failed",
    )
    v_star_rat = (4 - a_rat**2) / 16
    var_ew_plus = Fraction(1, 4) * (sig_plus[0] + sig_plus[1])
    regret_minimax = (var_ew_plus - v_star_rat) / v_star_rat
    chk.require(regret_minimax == Fraction(4, 21), f"Expected minimax regret 4/21, got {regret_minimax}")

    # 2. Fold-training centering vs whole-window pre-centering validation-perturbation invariance
    rng = np.random.Generator(np.random.PCG64(20260306))
    W_base = rng.normal(0.001, 0.02, size=(10, 4))
    W_pert = W_base.copy()
    W_pert[8, :] += np.array([0.35, -0.20, 0.15, -0.40])  # perturb validation-only row 8

    def _fit_fold_weights(W_mat: np.ndarray, fold_only_center: bool) -> np.ndarray:
        if fold_only_center:
            mu_tr = np.mean(W_mat[:8, :], axis=0, keepdims=True)
            X_tr = W_mat[:8, :] - mu_tr
        else:
            mu_all = np.mean(W_mat, axis=0, keepdims=True)
            X_tr = (W_mat - mu_all)[:8, :]
        U_tr = X_tr / np.linalg.norm(X_tr, axis=1, keepdims=True)
        Sig = np.eye(4, dtype=np.float64)
        for _ in range(120):
            L = np.linalg.cholesky(Sig)
            V = np.linalg.solve(L, U_tr.T)
            q = np.sum(V * V, axis=0)
            W_u = U_tr / np.sqrt(q)[:, None]
            T_m = 0.75 * (4.0 / 8.0) * (W_u.T @ W_u) + 0.25 * np.eye(4)
            Sig_n = T_m * (4.0 / float(np.trace(T_m)))
            if np.linalg.norm(Sig_n - Sig, ord="fro") <= 1e-13:
                Sig = Sig_n
                break
            Sig = Sig_n
        ones4 = np.ones(4, dtype=np.float64)
        y = np.linalg.solve(Sig, ones4)
        return y / float(np.sum(y))

    w_fold_base = _fit_fold_weights(W_base, fold_only_center=True)
    w_fold_pert = _fit_fold_weights(W_pert, fold_only_center=True)
    w_whole_base = _fit_fold_weights(W_base, fold_only_center=False)
    w_whole_pert = _fit_fold_weights(W_pert, fold_only_center=False)
    chk.require(
        float(np.linalg.norm(w_fold_base - w_fold_pert)) == 0.0,
        "Fold-training centering must have 0.0 shift under validation perturbation",
    )
    chk.require(
        float(np.linalg.norm(w_whole_base - w_whole_pert)) > 1e-3,
        "Whole-window pre-centering leakage witness failed to shift weights",
    )

    # 3. Estimated-origin c = (1, 0), held-out x = r*(0, 1), pilot I_2 preference reversal
    # u(r) = (x - c)/||x - c||_2 = (-1, r)/sqrt(1 + r^2) => losses 1/(1+r^2) vs r^2/(1+r^2)
    def _cand_losses(r_val: Fraction) -> tuple[Fraction, Fraction]:
        return Fraction(1, 1) / (1 + r_val**2), (r_val**2) / (1 + r_val**2)

    l1_half, l2_half = _cand_losses(Fraction(1, 2))
    l1_two, l2_two = _cand_losses(Fraction(2, 1))
    chk.require(
        l1_half == Fraction(4, 5) and l2_half == Fraction(1, 5) and l1_half > l2_half,
        "Estimated-origin r=1/2 loss check failed",
    )
    chk.require(
        l1_two == Fraction(1, 5) and l2_two == Fraction(4, 5) and l1_two < l2_two,
        "Estimated-origin r=2 preference reversal check failed",
    )

    if not HAS_SYMPY:
        return chk.count

    theta = sp.Symbol("theta", real=True)
    a_sym = sp.Symbol("a_sym", positive=True)
    delta = sp.Symbol("delta", real=True)
    r2_plus = 1 + a_sym * sp.cos(2 * theta)
    s11_p = sp.simplify(sp.integrate(r2_plus * sp.cos(theta) ** 2, (theta, 0, 2 * sp.pi)) / (2 * sp.pi))
    s22_p = sp.simplify(sp.integrate(r2_plus * sp.sin(theta) ** 2, (theta, 0, 2 * sp.pi)) / (2 * sp.pi))
    s12_p = sp.simplify(sp.integrate(r2_plus * sp.cos(theta) * sp.sin(theta), (theta, 0, 2 * sp.pi)) / (2 * sp.pi))
    chk.require(
        sp.simplify(s11_p - (2 + a_sym) / 4) == 0
        and sp.simplify(s22_p - (2 - a_sym) / 4) == 0
        and s12_p == 0,
        "Symbolic circular integration of radial-ambiguity covariance failed",
    )
    # Verify w = (1/2 + delta, 1/2 - delta) excess variance over V_* = (4 - a^2)/16
    v_star_sym = (4 - a_sym**2) / 16
    var_w_plus = s11_p * (sp.Rational(1, 2) + delta) ** 2 + s22_p * (sp.Rational(1, 2) - delta) ** 2
    excess_delta0 = sp.simplify((var_w_plus.subs(delta, 0) - v_star_sym) / v_star_sym)
    chk.require(
        sp.simplify(excess_delta0 - a_sym**2 / (4 - a_sym**2)) == 0,
        "Symbolic minimax regret formula a^2/(4-a^2) failed",
    )

    return chk.count


def main() -> int:
    c1 = verify_suite_1_prop_2_1_and_garch()
    c2 = verify_suite_2_thm_3_1_coercivity_and_counterexamples()
    c3 = verify_suite_3_prop_3_3_and_f1_repair()
    c4 = verify_suite_4_spherical_and_nonlinear_kernel()
    c5 = verify_suite_5_gmv_leverage_and_regressions()
    c6 = verify_suite_6_radial_ambiguity_and_fold_centering()
    total = c1 + c2 + c3 + c4 + c5 + c6
    mode = "SymPy + Exact-Rational/Numerical" if HAS_SYMPY else "Exact-Rational/Numerical fallback"
    print(
        f"TC-WP-2026-03 verification ({mode}; 6 suites, {total} fail-closed checks: "
        f"S1={c1}, S2={c2}, S3={c3}, S4={c4}, S5={c5}, S6={c6}): ALL CHECKS PASSED."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
