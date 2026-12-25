#!/usr/bin/env python3
"""Symbolic and finite-grid computer-algebra sanity checks for TC-WP-2026-01 (v2.2).

Scope note:
  Executes ten deterministic symbolic and finite-grid algebraic consistency
  checks via SymPy (using explicit fail-closed exceptions rather than Python
  assert statements so optimized `-O` runs cannot skip checks). These checks
  verify closed-form variational duals, algebraic identities, finite-matrix
  resampling expectations, GARCH moment arithmetic, combinatorial rank
  formulas, and high-dimensional prefix-optimism sharpness / history-erasure
  witnesses; probabilistic limit theorems (such as mixing CLTs and fourth-order
  cumulant summability) are proved analytically in Appendix A of the manuscript.

Checks:
  1. Sub-Gaussian Legendre-Fenchel dual minimization (Appendix Lemma A.1(a)).
  2. Sub-Gamma Legendre-Fenchel dual positive-branch interiority, strict
     convexity, block rescaling, and c -> 0+ recovery (Appendix Lemma A.1(b)).
  3. Algebraic Cauchy-Schwarz parity slack identity and Remark 3.3 geometric
     mixing exponent threshold eta*C > 1 + p/(2*(p - 1)).
  4. Symbolic Gaussian half-normal integral sqrt(2/pi)*sigma_bar, symbolic
     trapezoid-concavity step for sqrt(x), and finite-grid verification of
     (1/T)*sum_{t=1}^T sqrt(t) <= (2/3)*sqrt(T)*(1 + 3/(4*T)) (Proposition 3.4).
  5. Finite-grid SparseValidate transcript universe bound N(T,B0,q) <= (q*T+1)^B0
     and deflated levels at T in {60, 100, 196} (Propositions 3.7 & 3.12).
  6. Symbolic all-a Gaussian AR(1) block-variance identity, bivariate Gaussian
     KL divergence -1/2*log(1 - rho^(2a)), asymptotic crossover rho_crit, and
     explicit finite-sample n=2, rho=0.40 non-underestimation check (Lemma A.4).
  7. Finite-matrix circular SB doubly-stochastic unbiasedness E*[X_bar*] == X_bar
     versus non-circular MBB boundary-deficit formula (Proposition 3.9).
  8. Symbolic SB geometric survival sum, Bartlett linear jump sum L*(L+2)/6,
     Bernoulli jump polynomial non-negativity, truncated Abel summation-by-parts
     and exact re-centering identity for Lemma A.3, exact GARCH-t_6 kurtosis
     291/41, finite (4 + 2*delta)-th moment contraction at delta = 0.25, and
     symbolic Student-t_6 innovation correlation (9*pi/32)*rho_lat.
  9. Finite-B plus-one rank super-uniformity (contrasted against the B=20
     ordinary quantile counterexample 2/21 > 0.05), exact integer Bonferroni
     grids at B in {1199, 2999, 29999}, exhaustive finite-vector k-max superset
     monotonicity & pointwise envelope min(m_s, z_[k]), and symbolic FDP-StepM
     critical stopping inequality gamma*(k_0 + F) < k_0.
 10. Signed-weight chi_d attainment recurrence on kappa=(0,0.3,0,0.85,0),
     a=(2,0,-1,3,-1), v=1 (upper bound 6.84089702448, ratio 0.9988676 at d=512)
     plus symbolic Gaussian square-MGF integral sqrt(2), scalar odd/even
     sign-reuse witness at n=252, m=64 (EA=17.346958), and exact 8-cell
     trivariate Gaussian sign CMI I(U; W_2 | W_1) > 64*k_hist at a=1/2, eps=1e-6
     (Proposition 3.5 & Remark 3.6).

Author: Transfinite Capital Research <contact@transfinitecapital.com>
License: CC-BY-4.0
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LOCAL_PYDEPS = HERE.parents[2] / "work" / "pydeps"
if LOCAL_PYDEPS.is_dir() and str(LOCAL_PYDEPS) not in sys.path:
    sys.path.insert(0, str(LOCAL_PYDEPS))

import sympy as sp  # noqa: E402


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def verify_sub_gaussian_dual() -> dict[str, Any]:
    lam, info, sigma, n_eff = sp.symbols("lambda I sigma n_eff", positive=True, real=True)
    obj = info / lam + (lam * sigma**2) / (2 * n_eff)
    d1 = sp.diff(obj, lam)
    d2 = sp.diff(d1, lam)
    roots = sp.solve(sp.Eq(d1, 0), lam)
    _require(len(roots) == 1, "Expected unique positive stationary root for sub-Gaussian dual.")
    lam_star = sp.simplify(roots[0])
    _require(sp.simplify(d2.subs(lam, lam_star)).is_positive is True, "Second derivative not positive.")
    val_star = sp.simplify(obj.subs(lam, lam_star))
    _require(
        sp.simplify(val_star - sp.sqrt(2 * sigma**2 * info / n_eff)) == 0,
        "Sub-Gaussian minimum mismatch.",
    )
    return {
        "check": "sub_gaussian_dual",
        "scope": "symbolic_calculus",
        "passed": True,
        "minimum": str(val_star),
    }


def verify_sub_gamma_dual() -> dict[str, Any]:
    info, nu, c, n_eff = sp.symbols("I nu c n_eff", positive=True, real=True)
    lam = sp.Symbol("lambda", positive=True, real=True)
    obj = info / lam + (nu * lam) / (2 * (1 - c * lam))
    d1 = sp.simplify(sp.diff(obj, lam))
    pos_eq = sp.Eq(sp.sqrt(nu) / (sp.sqrt(2) * (1 - c * lam)), sp.sqrt(info) / lam)
    roots = sp.solve(pos_eq, lam)
    _require(len(roots) == 1, "Expected unique positive-branch root for sub-Gamma dual.")
    lam_star = sp.simplify(roots[0])
    _require(sp.simplify(d1.subs(lam, lam_star)) == 0, "Stationarity failed at lam_star.")
    _require(lam_star.is_positive is True, "lam_star must be positive.")
    _require(sp.simplify(1 - c * lam_star).is_positive is True, "lam_star must lie below 1/c.")
    _require(
        sp.simplify(sp.diff(obj, lam, 2).subs(lam, lam_star)).is_positive is True,
        "Sub-Gamma second derivative not positive.",
    )
    val_star = sp.simplify(obj.subs(lam, lam_star))
    expected = sp.sqrt(2 * nu * info) + c * info
    _require(sp.simplify(val_star - expected) == 0, "Sub-Gamma minimum mismatch.")
    val_scaled = sp.simplify(val_star.subs({nu: nu / n_eff, c: c / n_eff}))
    _require(
        sp.simplify(sp.limit(val_scaled, c, 0, dir="+") - sp.sqrt(2 * nu * info / n_eff)) == 0,
        "Sub-Gamma c -> 0+ limit did not recover sub-Gaussian bound.",
    )
    return {
        "check": "sub_gamma_dual",
        "scope": "symbolic_calculus",
        "passed": True,
        "minimum": str(expected),
    }


def verify_parity_algebra_and_mixing_exponent() -> dict[str, Any]:
    i1, i2, sigma, n_even = sp.symbols("I_1 I_2 sigma n", positive=True, real=True)
    parity_avg = sp.Rational(1, 2) * (
        sp.sqrt(2 * sigma**2 * i1 / (n_even / 2)) + sp.sqrt(2 * sigma**2 * i2 / (n_even / 2))
    )
    cs_upper = sp.sqrt(2 * sigma**2 * (i1 + i2) / n_even)
    sq_diff = sp.simplify(cs_upper**2 - parity_avg**2)
    expected_sq_diff = (sigma**2 / n_even) * (sp.sqrt(i1) - sp.sqrt(i2)) ** 2
    _require(sp.simplify(sq_diff - expected_sq_diff) == 0, "Cauchy-Schwarz parity identity mismatch.")

    p = sp.Symbol("p", positive=True, real=True)
    thresh = 1 + p / (2 * (p - 1))
    at_thresh = sp.simplify((1 - thresh) * (p - 1) / p)
    _require(at_thresh == -sp.Rational(1, 2), "Mixing exponent threshold mismatch.")
    return {
        "check": "parity_cauchy_schwarz_algebra_and_mixing_exponent",
        "scope": "symbolic_algebra",
        "passed": True,
        "cauchy_schwarz_gap_identity": str(expected_sq_diff),
        "mixing_exponent_threshold": str(thresh),
    }


def verify_constructive_lower_bound_and_ensemble_scaling() -> dict[str, Any]:
    sigma_bar = sp.Symbol("sigma_bar", positive=True, real=True)
    x = sp.Symbol("x", real=True)
    half_norm_mean = 2 * sp.integrate(
        x * sp.exp(-(x**2) / (2 * sigma_bar**2)) / (sp.sqrt(2 * sp.pi) * sigma_bar),
        (x, 0, sp.oo),
    )
    _require(
        sp.simplify(half_norm_mean - sp.sqrt(2 / sp.pi) * sigma_bar) == 0,
        "Half-normal expectation mismatch.",
    )

    # Symbolic integral identity on [t-1, t]: int_{t-1}^t sqrt(x) dx = (2/3)*(t^(3/2) - (t-1)^(3/2))
    t_sym = sp.Symbol("t", positive=True, integer=True)
    seg_int = sp.integrate(sp.sqrt(x), (x, t_sym - 1, t_sym))
    _require(
        sp.simplify(seg_int - sp.Rational(2, 3) * (t_sym ** sp.Rational(3, 2) - (t_sym - 1) ** sp.Rational(3, 2))) == 0,
        "Segment integral mismatch.",
    )

    # Finite-grid verification of (1/T)*sum_{t=1}^T sqrt(t) <= (2/3)*sqrt(T)*(1 + 3/(4*T)) for T = 1..200
    for t_val in range(1, 201):
        lhs = sum(math.sqrt(float(t)) for t in range(1, t_val + 1)) / float(t_val)
        rhs = (2.0 / 3.0) * math.sqrt(float(t_val)) * (1.0 + 0.75 / float(t_val))
        _require(lhs <= rhs + 1e-12, f"Ensemble sqrt sum bound failed at T={t_val}.")

    return {
        "check": "constructive_lower_bound_and_chain_rule_ensemble",
        "scope": "symbolic_integral_and_finite_grid_T_1_to_200",
        "passed": True,
        "single_coord_abs_mean": str(half_norm_mean),
        "normalized_chain_rule_leading_constant": "2/3",
    }


def verify_sparse_holdout_and_reusable_fwer_cost() -> dict[str, Any]:
    for t_val in (1, 10, 60, 100, 150, 196):
        for b0_val in (0, 1, 2, 4):
            for q_val in (1, 2, 4):
                exact_count = sum(
                    math.comb(t_val, j) * (q_val**j) for j in range(0, min(b0_val, t_val) + 1)
                )
                upper_count = (q_val * t_val + 1) ** b0_val
                _require(exact_count <= upper_count, "Transcript polynomial bound failed.")

    exact_60 = 1 + 60 + math.comb(60, 2)
    exact_100 = 1 + 100 + math.comb(100, 2)
    exact_196 = 1 + 196 + math.comb(196, 2)
    _require(exact_60 == 1831 and exact_100 == 5051 and exact_196 == 19307, "Transcript count mismatch.")
    alpha_adj_100 = sp.Rational(5, 100) / sp.Integer(exact_100)
    _require(float(alpha_adj_100) < 1e-5, "Deflated alpha at T=100 expected below 1e-5.")
    return {
        "check": "sparse_holdout_and_reusable_fwer_cost",
        "scope": "finite_combinatorial_grid_and_exact_rational",
        "passed": True,
        "transcript_counts": {"T60_B2_q1": exact_60, "T100_B2_q1": exact_100, "T196_B2_q1": exact_196},
        "deflated_alpha_T100_B2_q1": f"{float(alpha_adj_100):.6e}",
    }


def verify_ar1_variance_kl_and_crit_rho() -> dict[str, Any]:
    a = sp.Symbol("a", integer=True, positive=True)
    h = sp.Symbol("h", integer=True, positive=True)
    rho = sp.Symbol("rho", real=True)
    closed_form = (1 / a) * ((1 + rho) / (1 - rho) - (2 * rho * (1 - rho**a)) / (a * (1 - rho) ** 2))
    for test_a in (1, 2, 4, 12, 24, 30):
        explicit_sum = (test_a + 2 * sum((test_a - k) * rho**k for k in range(1, test_a))) / (test_a**2)
        _require(
            sp.simplify(explicit_sum - sp.cancel(closed_form.subs(a, test_a))) == 0,
            f"AR(1) block variance mismatch at a={test_a}.",
        )
    u = sp.Symbol("u", positive=True, real=True)
    p_a = sp.Symbol("p_a", positive=True, real=True)  # represents (1 - u)**a
    symbolic_sum_u = (a + 2 * sp.summation((a - h) * ((1 - u) ** h), (h, 1, a - 1))) / (a**2)
    closed_form_u = closed_form.subs(rho, 1 - u)
    diff_general = sp.simplify(
        (symbolic_sum_u - closed_form_u)
        .subs({(1 - u) ** (a - 1): p_a / (1 - u), (1 - u) ** (a + 1): p_a * (1 - u), (1 - u) ** a: p_a})
    )
    _require(diff_general == 0, f"General symbolic AR(1) block variance identity failed: {diff_general}")

    r = sp.Symbol("r", real=True)
    sigma_mat = sp.Matrix([[1, r], [r, 1]])
    kl_gauss = sp.Rational(1, 2) * (sp.trace(sigma_mat) - 2 - sp.log(sigma_mat.det()))
    _require(sp.simplify(kl_gauss + sp.Rational(1, 2) * sp.log(1 - r**2)) == 0, "Gaussian KL mismatch.")

    rho_crit = sp.simplify(
        sp.solve(sp.Eq(sp.Rational(2, 1) / sp.pi * (1 + rho) / (1 - rho), 2 * sp.log(2)), rho)[0]
    )
    rho_crit_float = float(rho_crit.evalf())
    _require(0.3705 < rho_crit_float < 0.3706, "rho_crit numeric range mismatch.")

    # Explicit finite-n check at n = 2, rho = 0.40 > rho_crit showing crossover is asymptotic:
    scaled_exact_n2 = math.sqrt((2.0 / math.pi) * (1.0 + 0.40))
    scaled_iid_bd = math.sqrt(2.0 * math.log(2.0))
    _require(scaled_exact_n2 < scaled_iid_bd, "Expected finite-sample n=2 plug-in above bias at rho=0.40.")

    return {
        "check": "ar1_block_variance_kl_and_asymptotic_critical_rho",
        "scope": "symbolic_all_a_and_asymptotic_vs_finite_n2_check",
        "passed": True,
        "rho_crit_exact": str(rho_crit),
        "rho_crit_numeric": round(rho_crit_float, 6),
    }


def verify_circular_vs_noncircular_mbb_centering() -> dict[str, Any]:
    p = sp.Symbol("p", positive=True, real=True)
    for n_val in (6, 10):
        xs = sp.symbols(f"x1:{n_val + 1}", real=True)
        x_vec = sp.Matrix(xs)
        x_bar = sum(xs) / sp.Integer(n_val)
        u_unif = sp.Matrix([sp.Rational(1, n_val)] * n_val)
        p_circ = sp.zeros(n_val, n_val)
        for i in range(n_val):
            p_circ[i, (i + 1) % n_val] = 1
        t_sb = p * (sp.ones(n_val, n_val) / sp.Integer(n_val)) + (1 - p) * p_circ
        _require(sp.simplify(t_sb.T * u_unif - u_unif) == sp.zeros(n_val, 1), "SB stationary law not uniform.")
        _require(sp.simplify((u_unif.T * x_vec)[0] - x_bar) == 0, "SB expectation not equal to sample mean.")

        for b_val in range(2, n_val // 2 + 1):
            n_blocks = n_val - b_val + 1
            e_mbb = sum(
                sum(xs[s : s + b_val]) / sp.Integer(b_val) for s in range(n_blocks)
            ) / sp.Integer(n_blocks)
            x_boundary = sum(
                (b_val - r) * (xs[r - 1] + xs[n_val - r]) for r in range(1, b_val)
            ) / sp.Integer(b_val * (b_val - 1))
            formula = sp.Rational(b_val - 1, n_val - b_val + 1) * (x_bar - x_boundary)
            _require(
                sp.simplify(sp.expand(e_mbb - x_bar) - sp.expand(formula)) == 0,
                f"MBB boundary deficit mismatch at n={n_val}, b={b_val}.",
            )
    return {
        "check": "circular_sb_vs_noncircular_mbb_bias",
        "scope": "symbolic_finite_matrices_n_6_and_10",
        "passed": True,
    }


def verify_hac_identities_garch_moments_and_t6_correlation() -> dict[str, Any]:
    p = sp.Symbol("p", positive=True, real=True)
    h, L = sp.symbols("h L", integer=True, positive=True)
    geom_closed = ((1 - p) / p) * (1 - (1 - p) ** L)
    for test_L in (1, 5, 10, 15):
        _require(
            sp.simplify(sum((1 - p) ** k for k in range(1, test_L + 1)) - geom_closed.subs(L, test_L)) == 0,
            "Geometric survival sum mismatch.",
        )
    # Bernoulli jump inequality 0 <= 1 - (1 - p)^h <= h*p for p in (0, 1) and h = 1..15:
    q = sp.Symbol("q", positive=True, real=True)  # q = 1 - p in (0, 1), p = 1 - q
    for h_val in range(1, 16):
        # h*(1 - q) - (1 - q^h) = (1 - q) * sum_{j=0}^{h-1} (1 - q^j) >= 0 for q in (0, 1)
        factored_diff = sp.expand(h_val * (1 - q) - (1 - q**h_val))
        decomp = sp.expand((1 - q) * sum(1 - q**j for j in range(h_val)))
        _require(sp.simplify(factored_diff - decomp) == 0, "Bernoulli polynomial decomposition failed.")

    bartlett_lin = sp.summation((1 - h / (L + 1)) * h, (h, 1, L))
    _require(sp.simplify(bartlett_lin - L * (L + 2) / sp.Integer(6)) == 0, "Bartlett linear sum mismatch.")

    # Exact truncated Abel summation-by-parts & exact re-centering identity for Lemma A.3
    n_val = 8
    cs = sp.symbols(f"c1:{n_val + 1}", real=True)
    L_val = 5
    for m_trunc in range(1, L_val + 1):
        u_partials = [sum(cs[:r]) for r in range(1, m_trunc + 1)]
        lhs_abel = sum((1 - sp.Rational(k, L_val + 1)) * cs[k - 1] for k in range(1, m_trunc + 1))
        rhs_abel = (
            sum(u_partials[: m_trunc - 1]) / sp.Integer(L_val + 1)
            + (1 - sp.Rational(m_trunc, L_val + 1)) * u_partials[m_trunc - 1]
        )
        _require(sp.simplify(lhs_abel - rhs_abel) == 0, "Truncated Abel summation-by-parts failed.")

    d_mean = sum(cs) / sp.Integer(n_val)
    for h_lag in (1, 2, 3):
        g_hat = sum((cs[t] - d_mean) * (cs[t + h_lag] - d_mean) for t in range(n_val - h_lag)) / sp.Integer(n_val)
        g_tilde = sum(cs[t] * cs[t + h_lag] for t in range(n_val - h_lag)) / sp.Integer(n_val)
        rec_formula = (
            -(1 + sp.Rational(h_lag, n_val)) * (d_mean**2)
            + (d_mean / sp.Integer(n_val)) * (sum(cs[:h_lag]) + sum(cs[n_val - h_lag :]))
        )
        _require(sp.simplify(sp.expand(g_hat - g_tilde) - sp.expand(rec_formula)) == 0, "Re-centering identity failed.")

    # Exact GARCH(1,1) Student-t_6 fourth moment == 291/41 and (4 + 2*delta)-th contraction at delta = 0.25
    nu = sp.Integer(6)
    kappa_t6 = sp.Rational(3 * (nu - 2), nu - 4)
    alpha_g = sp.Rational(6, 100)
    beta_g = sp.Rational(88, 100)
    omega_g = 1 - alpha_g - beta_g
    fourth_moment_cond = sp.simplify(alpha_g**2 * kappa_t6 + 2 * alpha_g * beta_g + beta_g**2)
    _require(fourth_moment_cond == sp.Rational(9016, 10000), "GARCH fourth-moment contraction mismatch.")
    uncond_kurt = sp.simplify(kappa_t6 * (omega_g**2 + 2 * omega_g * (alpha_g + beta_g)) / (1 - fourth_moment_cond))
    _require(uncond_kurt == sp.Rational(291, 41), f"Expected exact kurtosis 291/41, got {uncond_kurt}.")

    # Verify E[(alpha_g * eps^2 + beta_g)^(2 + delta)] < 1 at delta = 0.25 (4.5-th moment < 6):
    # eps^2 = 4 * Z^2 / V where Z^2 ~ chi^2_1 and V ~ chi^2_6 => eps^2 / 4 ~ (1/6) * F(1, 6),
    # i.e. W = eps^2 has density (3/4) * (1 + w/4)^(-7/2) / Beta(1/2, 3) on (0, oo)
    w = sp.Symbol("w", positive=True, real=True)
    # Since 2 * Beta(1/2, 3) = 2 * (sqrt(pi) * 2) / (15 * sqrt(pi) / 8) = 32 / 15:
    pdf_eps2 = sp.Rational(15, 32) * (w ** (-sp.Rational(1, 2))) * ((1 + w / 4) ** (-sp.Rational(7, 2)))
    _require(sp.simplify(sp.integrate(pdf_eps2, (w, 0, sp.oo)) - 1) == 0, "eps^2 PDF normalization failed.")
    _require(sp.simplify(sp.integrate(w * pdf_eps2, (w, 0, sp.oo)) - 1) == 0, "eps^2 unit variance failed.")
    _require(sp.simplify(sp.integrate((w**2) * pdf_eps2, (w, 0, sp.oo)) - 6) == 0, "eps^2 fourth moment != 6.")
    contraction_225 = float(
        sp.Integral(
            ((sp.Rational(6, 100) * w + sp.Rational(88, 100)) ** sp.Rational(9, 4)) * pdf_eps2,
            (w, 0, sp.oo),
        ).evalf(15)
    )
    _require(contraction_225 < 0.94, f"Expected 4.5-th moment GARCH contraction < 1, got {contraction_225}.")

    # Exact Student-t_6 coordinatewise chi^2_6 scaling correlation attenuation: (E[sqrt(4/V)])^2 = 9*pi/32
    v = sp.Symbol("v", positive=True, real=True)
    chi2_6_pdf = (v**2) * sp.exp(-v / 2) / sp.Integer(16)
    e_scale = sp.simplify(sp.integrate(sp.sqrt(4 / v) * chi2_6_pdf, (v, 0, sp.oo)))
    corr_factor = sp.simplify(e_scale**2)
    _require(corr_factor == sp.Rational(9, 32) * sp.pi, f"Expected 9*pi/32, got {corr_factor}.")

    return {
        "check": "hac_identities_garch_t6_moments_and_correlation_factor",
        "scope": "symbolic_identities_and_quadrature_4p5_moment",
        "passed": True,
        "garch_t6_contraction_order2": float(fourth_moment_cond),
        "garch_t6_contraction_order2p25": round(contraction_225, 6),
        "garch_t6_unconditional_kurtosis_exact": "291/41",
        "garch_t6_unconditional_kurtosis": round(float(uncond_kurt), 6),
        "t6_innovation_correlation_factor": "9*pi/32",
        "t6_innovation_correlation_factor_numeric": round(float(corr_factor.evalf()), 6),
    }


def verify_stepdown_rank_kmax_and_fdp_index() -> dict[str, Any]:
    alpha_q = sp.Rational(5, 100)
    for b_val, m_val, expected_pts in ((1199, 30, 2), (2999, 30, 5), (29999, 15, 100)):
        grid_pts = (b_val + 1) * alpha_q / m_val
        _require(grid_pts.is_integer is True and int(grid_pts) == expected_pts, "Bonferroni grid mismatch.")

    for b_val in (20, 499, 1199, 2999):
        rej_plus_one = sum(1 for r in range(b_val + 1) if sp.Rational(1 + r, b_val + 1) <= alpha_q)
        _require(
            sp.Rational(rej_plus_one, b_val + 1) == sp.Rational(int(sp.floor((b_val + 1) * alpha_q)), b_val + 1),
            "Plus-one rank super-uniformity failed.",
        )

    # Explicit B = 20, alpha = 0.05 contrast: ordinary 19th order statistic of 20 draws gives 2/21 > 0.05,
    # whereas plus-one rank gives 1/21 <= 0.05:
    _require(sp.Rational(2, 21) > alpha_q and sp.Rational(1, 21) <= alpha_q, "B=20 rank contrast check failed.")

    # Exhaustive finite-vector verification of k-max superset monotonicity & pointwise envelope min(m_s, z_[k])
    vec = (-1.4, 2.7, 0.3, 4.1, 1.9, -0.2)
    m_len = len(vec)

    def k_max(vals: list[float], k_idx: int) -> float:
        s_vals = sorted(vals, reverse=True)
        return s_vals[k_idx - 1]

    for k_idx in (1, 2, 3):
        for r_sub in range(k_idx, m_len):
            for sub_a in itertools.combinations(range(m_len), r_sub):
                val_a = k_max([vec[i] for i in sub_a], k_idx)
                for extra in range(m_len):
                    if extra not in sub_a:
                        val_c = k_max([vec[i] for i in sub_a] + [vec[extra]], k_idx)
                        _require(val_c >= val_a, "k-max superset monotonicity failed.")

        z_k_all = k_max(list(vec), k_idx)
        for stage_s in range(k_idx, m_len + 1):
            p_set = list(range(stage_s - 1))
            k_set = list(range(stage_s - 1, m_len))
            max_over_subsets = max(
                k_max([vec[i] for i in sub_i] + [vec[j] for j in k_set], k_idx)
                for sub_i in itertools.combinations(p_set, k_idx - 1)
            )
            m_s = max(vec[j] for j in k_set)
            _require(abs(max_over_subsets - min(m_s, z_k_all)) < 1e-12, "Pointwise k-max envelope mismatch.")

    # FDP-StepM stopping inequality gamma * (k_0 + F) < k_0 for k_0 = floor(gamma * F / (1 - gamma)) + 1
    for f_alt in range(0, 31):
        for gam_num in (1, 2, 5):  # gamma in {0.05, 0.10, 0.25}
            gamma_q = sp.Rational(gam_num, 20)
            k0 = int(sp.floor(gamma_q * f_alt / (1 - gamma_q))) + 1
            _require(gamma_q * (k0 + f_alt) < k0, "FDP-StepM stopping index inequality failed.")

    return {
        "check": "stepdown_plus_one_rank_kmax_envelope_and_fdp_index",
        "scope": "exact_rational_and_exhaustive_finite_set_checks",
        "passed": True,
        "bonferroni_grids_verified": {"B1199_m30": 2, "B2999_m30": 5, "B29999_m15": 100},
    }


def verify_signed_prefix_sharpness_and_history_erasure() -> dict[str, Any]:
    # (a) Symbolic chi_d mean recurrence & Gaussian square-MGF integral sqrt(2) + signed-weight attainment
    r_sym, xi_sym = sp.symbols("r xi", real=True)
    sq_mgf_int = sp.simplify(
        sp.integrate(sp.exp(xi_sym**2 / 4 - xi_sym**2 / 2), (xi_sym, -sp.oo, sp.oo)) / sp.sqrt(2 * sp.pi)
    )
    _require(sp.simplify(sq_mgf_int - sp.sqrt(2)) == 0, "Gaussian square-MGF integral != sqrt(2).")

    chi_means_sym: dict[int, sp.Expr] = {}
    for d_int in range(1, 7):
        chi_pdf = (r_sym ** (d_int - 1)) * sp.exp(-(r_sym**2) / 2) / (
            (sp.Integer(2) ** (sp.Rational(d_int, 2) - 1)) * sp.gamma(sp.Rational(d_int, 2))
        )
        chi_means_sym[d_int] = sp.simplify(sp.integrate(r_sym * chi_pdf, (r_sym, 0, sp.oo)))
    _require(sp.simplify(chi_means_sym[1] - sp.sqrt(2 / sp.pi)) == 0, "chi_1 mean mismatch.")
    _require(sp.simplify(chi_means_sym[2] - sp.sqrt(sp.pi / 2)) == 0, "chi_2 mean mismatch.")
    for d_int in range(1, 5):
        _require(
            sp.simplify(chi_means_sym[d_int + 2] - sp.Rational(d_int + 1, d_int) * chi_means_sym[d_int]) == 0,
            f"chi_d recurrence failed at d={d_int}.",
        )

    # Exact recurrence evaluation of mu_d = E[chi_d] up to d = 512
    mu_table: dict[int, float] = {1: math.sqrt(2.0 / math.pi), 2: math.sqrt(math.pi / 2.0)}
    for d_cur in range(1, 511):
        mu_table[d_cur + 2] = ((d_cur + 1.0) / float(d_cur)) * mu_table[d_cur]

    kappas = (0.0, 0.3, 0.0, 0.85, 0.0)
    a_weights = (2.0, 0.0, -1.0, 3.0, -1.0)
    v_scale = 1.0
    cum_k = [sum(kappas[: t_i + 1]) for t_i in range(len(kappas))]
    upper_bound_r1 = v_scale * sum(abs(a_w) * math.sqrt(2.0 * kt) for a_w, kt in zip(a_weights, cum_k))
    _require(abs(upper_bound_r1 - 6.84089702448) < 1e-10, f"Unexpected R1 upper bound: {upper_bound_r1}")

    d_grid = (1, 2, 4, 16, 64, 256, 512)
    ratios: dict[str, float] = {}
    prev_ea = 0.0
    for d_val in d_grid:
        mu_d = mu_table[d_val]
        ea_d = 0.0
        for t_i, a_w in enumerate(a_weights):
            qt = sum(1.0 - math.exp(-2.0 * kappas[s_i] / float(d_val)) for s_i in range(t_i + 1))
            if qt > 0.0:
                ea_d += abs(a_w) * v_scale * mu_d * math.sqrt(qt)
        _require(ea_d > prev_ea and ea_d < upper_bound_r1, f"Non-monotone or invalid attainment at d={d_val}.")
        prev_ea = ea_d
        ratios[f"d{d_val}"] = round(ea_d / upper_bound_r1, 7)
    _require(abs(ratios["d512"] - 0.9988676) < 1e-6, f"Expected ratio ~0.9988676 at d=512, got {ratios['d512']}.")

    # (b) Scalar odd/even sign-reuse witness (Wang, Lei & Fienberg 2016, Sec. 3.3 / Ex. 8) at n = 252, m = 64
    n_obs, m_pairs = 252, 64
    ea_sign_witness = math.sqrt(2.0 / (math.pi * float(n_obs))) * sum(
        math.sqrt(float(j)) for j in range(1, m_pairs + 1)
    )
    r1_sign_bound = (1.0 / math.sqrt(float(n_obs))) * (
        sum(math.sqrt(2.0 * float(j - 1) * math.log(2.0)) for j in range(1, m_pairs + 1))
        + sum(math.sqrt(2.0 * float(j) * math.log(2.0)) for j in range(1, m_pairs + 1))
    )
    _require(abs(ea_sign_witness - 17.346958) < 1e-6, f"Scalar sign witness mismatch: {ea_sign_witness}")
    _require(ea_sign_witness < r1_sign_bound, "Scalar sign witness exceeded Eq. R1 index-budget bound.")

    # (c) Exact 8-cell trivariate Gaussian sign CMI via Sheppard's orthant formula at a = 1/2, eps = 1e-6
    a_var = sp.Rational(1, 2)
    eps_var = sp.Rational(1, 10**6)
    k_hist_exact = float((sp.Rational(1, 2) * sp.log((1 - a_var) / (1 - a_var - eps_var))).evalf(20))
    rho_xa = sp.sqrt(a_var)
    rho_xab = sp.sqrt(a_var + eps_var)
    rho_aab = sp.sqrt(a_var / (a_var + eps_var))

    orthant_probs: dict[tuple[int, int, int], float] = {}
    for s_u in (-1, 1):
        for s_1 in (-1, 1):
            for s_2 in (-1, 1):
                p_expr = sp.Rational(1, 8) + (
                    sp.asin(s_u * s_1 * rho_xa)
                    + sp.asin(s_u * s_2 * rho_xab)
                    + sp.asin(s_1 * s_2 * rho_aab)
                ) / (4 * sp.pi)
                p_val = float(p_expr.evalf(25))
                _require(p_val > 0.0, "Orthant probability must be positive.")
                orthant_probs[(s_u, s_1, s_2)] = p_val
    _require(abs(sum(orthant_probs.values()) - 1.0) < 1e-14, "8-cell orthant probabilities did not sum to 1.")

    cmi_3sign = 0.0
    for s_1 in (-1, 1):
        p_w1 = sum(orthant_probs[(u, s_1, w2)] for u in (-1, 1) for w2 in (-1, 1))
        for s_u in (-1, 1):
            p_u_g1 = sum(orthant_probs[(s_u, s_1, w2)] for w2 in (-1, 1)) / p_w1
            for s_2 in (-1, 1):
                p_2_g1 = sum(orthant_probs[(u, s_1, s_2)] for u in (-1, 1)) / p_w1
                p_joint_g1 = orthant_probs[(s_u, s_1, s_2)] / p_w1
                cmi_3sign += p_w1 * p_joint_g1 * math.log(p_joint_g1 / (p_u_g1 * p_2_g1))

    q_flip = (orthant_probs[(1, 1, -1)] + orthant_probs[(-1, 1, -1)]) / 0.5
    p_pos = (orthant_probs[(1, 1, 1)] + orthant_probs[(1, 1, -1)]) / 0.5
    r_flip = orthant_probs[(1, 1, -1)] / (0.5 * q_flip)
    bern_kl_lb = q_flip * (
        r_flip * math.log(r_flip / p_pos) + (1.0 - r_flip) * math.log((1.0 - r_flip) / (1.0 - p_pos))
    )
    ratio_cmi_to_hist = cmi_3sign / k_hist_exact
    _require(cmi_3sign >= bern_kl_lb > 64.0 * k_hist_exact, "History-erasure CMI inequality failed.")
    _require(abs(cmi_3sign - 6.496002e-5) < 1e-9, f"Unexpected 3-sign CMI: {cmi_3sign}")

    return {
        "check": "signed_prefix_sharpness_sign_witness_and_history_erasure",
        "scope": "symbolic_chi_recurrence_and_exact_8cell_sheppard_orthant_cmi",
        "passed": True,
        "r1_upper_bound": round(upper_bound_r1, 11),
        "d512_attainment_ratio": ratios["d512"],
        "scalar_sign_witness_n252_m64": round(ea_sign_witness, 6),
        "history_tagged_k_hist": round(k_hist_exact, 12),
        "bernoulli_kl_lower_bound": round(bern_kl_lb, 10),
        "exact_3sign_cmi": round(cmi_3sign, 10),
        "cmi_to_khist_ratio": round(ratio_cmi_to_hist, 4),
    }


def run_all_verifications() -> dict[str, Any]:
    checks = [
        verify_sub_gaussian_dual(),
        verify_sub_gamma_dual(),
        verify_parity_algebra_and_mixing_exponent(),
        verify_constructive_lower_bound_and_ensemble_scaling(),
        verify_sparse_holdout_and_reusable_fwer_cost(),
        verify_ar1_variance_kl_and_crit_rho(),
        verify_circular_vs_noncircular_mbb_centering(),
        verify_hac_identities_garch_moments_and_t6_correlation(),
        verify_stepdown_rank_kmax_and_fdp_index(),
        verify_signed_prefix_sharpness_and_history_erasure(),
    ]
    return {
        "sympy_version": sp.__version__,
        "all_passed": all(c["passed"] for c in checks),
        "checks": checks,
    }


if __name__ == "__main__":
    summary = run_all_verifications()
    print(json.dumps(summary, indent=2))
    sys.exit(0 if summary["all_passed"] else 1)
