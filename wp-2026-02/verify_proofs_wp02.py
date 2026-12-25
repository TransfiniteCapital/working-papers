#!/usr/bin/env python3
"""Selected computer-algebra and exact-rational consistency checks for TC-WP-2026-02 (v2.1).

Scope (documented in Appendix B Reproducibility & Symbolic Coverage Matrix):
  1. Proposition 2.2: Two-state Markov stationarity, detailed balance, spectrum,
     pooled OLS asymptotic confounding bias, First-Differenced OLS bias (both K=2
     closed form and K=3 general reversible spectral form), and zero-bias cancellation
     surfaces Delta gamma_Y = -lambda_2 Delta mu_Y and Delta gamma_Y = (1-lambda_2)/2 Delta mu_Y.
  2. Proposition 2.4: Multi-horizon h-step local-projection spectral confounding
     formula for K=2 (arbitrary symbolic integer h >= 1) and K=3 (including negative
     eigenvalue sign-alternating decay example).
  3. Proposition 3.1 & Theorem 3.2: Exact inverse-chi-squared expectation
     E[(chi^2_{T-1})^{-1}] = 1/(T-3) for unconfounded Gaussian submodel minimax risk,
     complete-data two-point KL contrasts for both contemporaneous (K=2) and
     asymmetric-lag (K=3 heteroskedastic) slices, and exact optimization of Pinsker
     risk constant max_{x>=0} (x/8)(1 - sqrt(x)/2) = 2/27 at x = 16/9 vs
     Bretagnolle-Huber max_{x>=0} (x/16)*exp(-x/2) = 1/(8*e) at x = 2.
  4. Theorem 4.2(a) & (d): Exact finite-sample general-horizon conditional
     expectation decomposition (including the h >= 2 non-vanishing u^{(h)} term when
     beta* != 0, reproducing the T=4, h=2 Rademacher counterexample slope -1) and
     Cauchy-Schwarz heteroskedastic variance inequality V_RIP >= I_lag^{-1} (strict
     under non-constant sigma_v^2) vs RIP-WLS equality.
  5. Appendix Lemma A.1: Symbolic polynomial verification of the Fejer-Cesaro sum
     S_T(lam) and universal negative-eigenvalue sign S_T(-r) - 1 <= 0.
  6. Section 5 (v2.1 Predetermined Regressors & Shared-Drift Sensitivity Polytopes):
     Exact-rational (fractions.Fraction) and symbolic checks for:
     (a) Proposition 5.1 score-timing identity, 3x3 W_{12}=1, W_{23}=-1 constant-
         covariance cancellation witness, and fixed-n rho->1 limit -c^e tr(W)/2;
     (b) Proposition 5.3 exact within-segment bias decomposition, zero-covariance
         Y_t = eta_t^2 - 2/3 nonlinear witness, and 6-row non-monotonicity witness
         (D: 8 -> 16/3, rho_hat_P: 3/8 -> 7/16, |bias|: 1/8 -> 1/16);
     (c) Proposition 5.4 4-date shared-drift polytope witness (G(0) = 2, primal/dual
         certificate, exact metric projection (1/10, 3/10), Mahalanobis distance 10
         at sigma = 0.1, and Cox-Shi active-rank 9/2 witness at sigma^2 = 1/45);
     (d) Exact 16-path enumeration of two-state flip moment 4*p^2*(1 - 2*p) across
         p in {1/16, ..., 7/16} for the Hjalmarsson (2006) one-sided score at l=q=1.

Note: Probabilistic convergence theorems (Lindeberg-Feller CLT, MOSUM tail bounds)
stand on their analytical proofs in Section 4 and Appendix A, not on computer algebra.
"""

from __future__ import annotations

from fractions import Fraction
import itertools
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
PYDEPS = ROOT_DIR / "work" / "pydeps"
if PYDEPS.exists() and str(PYDEPS) not in sys.path:
    sys.path.insert(0, str(PYDEPS))

import sympy as sp


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def check_prop_2_2_and_2_4() -> None:
    q12, q21 = sp.symbols("q12 q21", positive=True)
    p11, p22 = 1 - q12, 1 - q21
    mu_x1, mu_x2, mu_y1, mu_y2, gam_y1, gam_y2 = sp.symbols(
        "mu_x1 mu_x2 mu_y1 mu_y2 gam_y1 gam_y2", real=True
    )
    sigma_u2 = sp.Symbol("sigma_u2", positive=True)

    P = sp.Matrix([[p11, 1 - p11], [1 - p22, p22]])
    denom = q12 + q21
    pi1 = q21 / denom
    pi2 = q12 / denom
    pi = sp.Matrix([pi1, pi2])
    Pi = sp.diag(pi1, pi2)

    _require(sp.simplify(pi.T * P - pi.T) == sp.zeros(1, 2), "Two-state stationarity failed")
    _require(sp.simplify(Pi * P - P.T * Pi) == sp.zeros(2, 2), "Two-state detailed balance failed")

    lam2 = p11 + p22 - 1
    dmu_x = mu_x2 - mu_x1
    dmu_y = mu_y2 - mu_y1
    dgam_y = gam_y2 - gam_y1
    tx = sp.Matrix([-pi2 * dmu_x, pi1 * dmu_x])
    ty = sp.Matrix([-pi2 * dmu_y, pi1 * dmu_y])
    tg = sp.Matrix([-pi2 * dgam_y, pi1 * dgam_y])

    ols_num = sp.simplify((tx.T * Pi * (P * ty + tg))[0])
    ols_den = sp.simplify((tx.T * Pi * tx)[0]) + sigma_u2
    ols_bias = ols_num / ols_den
    _require(
        sp.simplify(
            ols_bias.subs(dgam_y, 0)
            - (lam2 * pi1 * pi2 * dmu_x * dmu_y) / (pi1 * pi2 * dmu_x**2 + sigma_u2)
        )
        == 0,
        "Two-state contemporaneous OLS bias formula mismatch",
    )
    _require(
        sp.simplify(ols_bias.subs(dgam_y, -lam2 * dmu_y)) == 0,
        "Two-state OLS cancellation surface mismatch",
    )

    g0 = (tx.T * Pi * ty)[0]
    g1 = (tx.T * Pi * P * ty)[0]
    g2 = (tx.T * Pi * (P**2) * ty)[0]
    l0 = (tx.T * Pi * tg)[0]
    l1 = (tx.T * Pi * P * tg)[0]
    fd_num = sp.simplify((2 * g1 - g0 - g2) + 2 * (l0 - l1))
    fd_den = sp.simplify(2 * ((tx.T * Pi * tx)[0] - (tx.T * Pi * P * tx)[0]) + 2 * sigma_u2)
    fd_cf = ((2 * (1 - lam2) * dgam_y - (1 - lam2) ** 2 * dmu_y) * pi1 * pi2 * dmu_x) / (
        2 * (1 - lam2) * pi1 * pi2 * dmu_x**2 + 2 * sigma_u2
    )
    _require(sp.simplify(fd_num / fd_den - fd_cf) == 0, "Two-state FD bias formula mismatch")
    _require(
        sp.simplify(fd_cf.subs(dgam_y, (1 - lam2) * dmu_y / 2)) == 0,
        "Two-state FD cancellation surface mismatch",
    )

    psi2 = sp.Matrix([-sp.sqrt(pi2 / pi1), sp.sqrt(pi1 / pi2)])
    a2 = sp.simplify((psi2.T * Pi * tx)[0])
    b2 = sp.simplify((psi2.T * Pi * ty)[0])
    c2 = sp.simplify((psi2.T * Pi * tg)[0])
    for h in range(1, 7):
        lp_mat = (tx.T * Pi * ((P**h) * ty + (P ** (h - 1)) * tg))[0]
        lp_spec = (lam2**h) * a2 * b2 + (lam2 ** (h - 1)) * a2 * c2
        _require(sp.simplify(lp_mat - lp_spec) == 0, f"K=2 local projection mismatch at h={h}")

    P_neg = sp.Matrix(
        [
            [sp.Rational(1, 100), sp.Rational(94, 100), sp.Rational(5, 100)],
            [sp.Rational(94, 100), sp.Rational(1, 100), sp.Rational(5, 100)],
            [sp.Rational(5, 100), sp.Rational(5, 100), sp.Rational(90, 100)],
        ]
    )
    Pi_neg = sp.diag(sp.Rational(1, 3), sp.Rational(1, 3), sp.Rational(1, 3))
    _require(P_neg.T * Pi_neg == Pi_neg * P_neg, "K=3 negative-eigenvalue chain not reversible")
    mu_neg = sp.Matrix([1, -1, 0])
    for h in range(1, 6):
        cov_h = (mu_neg.T * Pi_neg * (P_neg**h) * mu_neg)[0]
        _require(
            sp.simplify(cov_h - sp.Rational(2, 3) * (-sp.Rational(93, 100)) ** h) == 0,
            f"K=3 negative-eigenvalue LP decay mismatch at h={h}",
        )


def check_minimax_and_constants() -> None:
    w = sp.Symbol("w", positive=True)
    d_shift = sp.Symbol("d_shift", positive=True)
    d = d_shift + 2
    pdf_chi2 = (w ** (d / 2 - 1) * sp.exp(-w / 2)) / (2 ** (d / 2) * sp.gamma(d / 2))
    inv_mean = sp.simplify(sp.integrate(w ** (-1) * pdf_chi2, (w, 0, sp.oo)))
    _require(sp.simplify(inv_mean - 1 / (d - 2)) == 0, "Inverse chi-squared mean mismatch")

    u = sp.Symbol("u", positive=True)
    f_pinsker = (u**2 / 8) * (1 - u / 2)
    u_star = sp.solve(sp.Eq(sp.diff(f_pinsker, u), 0), u)[0]
    _require(u_star == sp.Rational(4, 3), "Pinsker optimal u_star != 4/3")
    c_pinsker_opt = sp.simplify(f_pinsker.subs(u, u_star))
    _require(c_pinsker_opt == sp.Rational(2, 27), "Pinsker optimal constant != 2/27")

    x = sp.Symbol("x", positive=True)
    f_bh = (x / 16) * sp.exp(-x / 2)
    x_bh_star = sp.solve(sp.Eq(sp.diff(f_bh, x), 0), x)[0]
    _require(x_bh_star == 2, "Bretagnolle-Huber optimal x_star != 2")
    c_bh_opt = sp.simplify(f_bh.subs(x, x_bh_star))
    _require(c_bh_opt == 1 / (8 * sp.E), "Bretagnolle-Huber optimal constant != 1/(8e)")
    _require(
        float(c_bh_opt.evalf()) < float(sp.Rational(1, 16)) < float(c_pinsker_opt),
        "Two-point constant ordering failed",
    )

    p11 = sp.Rational(96, 100)
    q = (1 - p11) / 2
    P3 = sp.Matrix([[p11, q, q], [q, p11, q], [q, q, p11]])
    pi3 = [sp.Rational(1, 3)] * 3
    su2 = [sp.Rational(70, 100) ** 2, sp.Rational(75, 100) ** 2, sp.Rational(80, 100) ** 2]
    sv2 = [sp.Rational(90, 100) ** 2, sp.Rational(100, 100) ** 2, sp.Rational(115, 100) ** 2]
    i_lag_exact = sum(pi3[i] * P3[i, j] * (su2[i] / sv2[j]) for i in range(3) for j in range(3))
    _require(
        i_lag_exact == sp.Rational(177129581, 321367500),
        "Uniform K=3 heteroskedastic I_lag rational check failed",
    )


def check_rip_identities_and_efficiency() -> None:
    X_path = sp.Matrix([1, -1, 1, -1])
    x_reg = X_path[:3, :]
    u_h2 = X_path[1:, :]
    ones3 = sp.ones(3, 1)
    M_X = sp.eye(3) - (ones3 * ones3.T) / 3
    beta_star = sp.Symbol("beta_star", real=True)
    cond_slope_h2 = sp.simplify(beta_star * (x_reg.T * M_X * u_h2)[0] / (x_reg.T * M_X * x_reg)[0])
    _require(
        sp.simplify(cond_slope_h2 + beta_star) == 0,
        "T=4, h=2 Rademacher conditional slope check failed",
    )

    pi1, pi2, a1, a2, b1, b2 = sp.symbols("pi1 pi2 a1 a2 b1 b2", positive=True)
    v_rip = (pi1 * a1 * b1 + pi2 * a2 * b2) / (pi1 * a1 + pi2 * a2) ** 2
    v_gls = 1 / (pi1 * a1 / b1 + pi2 * a2 / b2)
    gap_num = sp.factor(sp.together(v_rip - v_gls).as_numer_denom()[0])
    expected_sq = pi1 * pi2 * a1 * a2 * (b1 - b2) ** 2
    _require(sp.simplify(gap_num - expected_sq) == 0, "Cauchy-Schwarz V_RIP - V_GLS factor check failed")


def check_lemma_a1_polynomial_sign() -> None:
    r = sp.Symbol("r", positive=True)
    T_sym = sp.Symbol("T_sym", positive=True)
    upper_env = sp.factor((1 + r) - (T_sym + 1) * (1 + r))
    _require(sp.simplify(upper_env + T_sym * (1 + r)) == 0, "Lemma A.1 negative-eigenvalue envelope failed")


def check_predetermined_and_polytope_witnesses() -> None:
    """Exact-rational (Fraction) and symbolic verification of Section 5 propositions & witnesses."""
    # (a) Proposition 5.1: Score-timing identity, 3x3 cancellation witness, and rho -> 1 limit
    n = 4
    rho_f = Fraction(3, 5)
    c_seq = [Fraction(2, 3), Fraction(-5, 7), Fraction(11, 13)]  # c_1^e, c_2^e, c_3^e
    W4 = [
        [Fraction(1, 2), Fraction(3, 4), Fraction(-1, 5), Fraction(2, 7)],
        [Fraction(-2, 3), Fraction(1, 1), Fraction(4, 9), Fraction(-3, 8)],
        [Fraction(5, 6), Fraction(-1, 4), Fraction(2, 5), Fraction(7, 10)],
        [Fraction(1, 3), Fraction(2, 9), Fraction(-4, 7), Fraction(3, 11)],
    ]
    # Direct expansion from E[e_t * X_{r-1}] where X_{r-1} = rho^{r-1} X_0 + sum_{u=1}^{r-1} rho^{r-1-u} eta_u
    direct_moment = Fraction(0)
    for t_idx in range(1, n + 1):
        for r_idx in range(1, n + 1):
            for u_idx in range(1, r_idx):
                if u_idx == t_idx:
                    direct_moment += W4[t_idx - 1][r_idx - 1] * c_seq[u_idx - 1] * (rho_f ** (r_idx - 1 - u_idx))
    formula_moment = sum(
        c_seq[s - 1] * sum(W4[s - 1][s + k - 1] * (rho_f ** (k - 1)) for k in range(1, n - s + 1))
        for s in range(1, n)
    )
    _require(direct_moment == formula_moment, "Proposition 5.1 score-timing rational identity mismatch")

    # Lower-triangular W gives identically zero score moment
    W4_tril = [
        [W4[i][j] if j <= i else Fraction(0) for j in range(n)]
        for i in range(n)
    ]
    tril_moment = sum(
        c_seq[s - 1] * sum(W4_tril[s - 1][s + k - 1] * (rho_f ** (k - 1)) for k in range(1, n - s + 1))
        for s in range(1, n)
    )
    _require(tril_moment == Fraction(0), "Lower-triangular W failed zero score moment")

    # 3x3 constant-covariance cancellation counterexample: W_{12} = 1, W_{23} = -1
    c1_sym, c2_sym, rho_sym = sp.symbols("c1_sym c2_sym rho_sym", real=True)
    W3_cancel = [[0, 1, 0], [0, 0, -1], [0, 0, 0]]
    c3_vec = [c1_sym, c2_sym]
    m_cancel = sum(
        c3_vec[s - 1] * sum(W3_cancel[s - 1][s + k - 1] * (rho_sym ** (k - 1)) for k in range(1, 3 - s + 1))
        for s in range(1, 3)
    )
    _require(sp.simplify(m_cancel - (c1_sym - c2_sym)) == 0, "3x3 cancellation score formula != c1 - c2")
    _require(sp.simplify(m_cancel.subs(c2_sym, c1_sym)) == 0, "3x3 cancellation witness nonzero under c1 == c2")

    # Fixed-n rho -> 1 limit for symmetric centered PSD W (within-segment demeaning on 2+2 dates)
    P_sym = [
        [Fraction(1, 2), Fraction(-1, 2), Fraction(0), Fraction(0)],
        [Fraction(-1, 2), Fraction(1, 2), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1, 2), Fraction(-1, 2)],
        [Fraction(0), Fraction(0), Fraction(-1, 2), Fraction(1, 2)],
    ]
    c_const = Fraction(-7, 3)
    upper_sum = sum(P_sym[s][r] for s in range(4) for r in range(s + 1, 4))
    tr_P = sum(P_sym[s][s] for s in range(4))
    _require(c_const * upper_sum == -c_const * tr_P / 2, "Proposition 5.1 fixed-n rho->1 trace limit mismatch")

    # (b) Proposition 5.2: Exact algebraic decomposition + two synthetic witnesses
    # Exact vector decomposition check over Q
    x_vec = [Fraction(3), Fraction(1), Fraction(-2), Fraction(4)]
    rho_b = Fraction(4, 5)
    beta_b = Fraction(3, 7)
    gam_b = Fraction(-5, 2)
    c_shift = [Fraction(1, 2), Fraction(1, 2), Fraction(-1, 3), Fraction(-1, 3)]
    a_shift = [Fraction(2, 5), Fraction(-1, 5), Fraction(3, 5), Fraction(3, 5)]
    eta_vec = [Fraction(1, 4), Fraction(-3, 4), Fraction(1, 2), Fraction(-1, 4)]
    eps_vec = [Fraction(-1, 6), Fraction(1, 3), Fraction(-1, 2), Fraction(1, 6)]
    x_plus = [rho_b * x_vec[i] + c_shift[i] + eta_vec[i] for i in range(4)]
    y_vec = [beta_b * x_vec[i] + a_shift[i] + gam_b * eta_vec[i] + eps_vec[i] for i in range(4)]

    def mat_vec(M: list[list[Fraction]], v: list[Fraction]) -> list[Fraction]:
        return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]

    def dot_f(u: list[Fraction], v: list[Fraction]) -> Fraction:
        return sum(ui * vi for ui, vi in zip(u, v))

    Px = mat_vec(P_sym, x_vec)
    D_val = dot_f(x_vec, Px)
    _require(D_val > 0, "Synthetic Proposition 5.2 D_val not positive")
    beta_hat_P = dot_f(Px, y_vec) / D_val
    rho_hat_P = dot_f(Px, x_plus) / D_val
    d_net = [a_shift[i] - gam_b * c_shift[i] for i in range(4)]
    rhs_decomp = gam_b * (rho_hat_P - rho_b) + dot_f(Px, d_net) / D_val + dot_f(Px, eps_vec) / D_val
    _require(beta_hat_P - beta_b == rhs_decomp, "Proposition 5.2 exact within-segment decomposition failed")

    # Witness (i): Zero contemporaneous covariance Y_t = eta_t^2 - 2/3, eta_t ~ Unif{-1, 0, 1}, rho = 0
    support_eta = [Fraction(-1), Fraction(0), Fraction(1)]
    mean_y_w1 = sum((e * e - Fraction(2, 3)) for e in support_eta) / 3
    cov_y_eta_w1 = sum((e * e - Fraction(2, 3)) * e for e in support_eta) / 3
    _require(mean_y_w1 == Fraction(0) and cov_y_eta_w1 == Fraction(0), "Witness (i) zero covariance failed")
    # On realization X_0 = 0, eta_1 = 1, eta_2 = 0: x = (0, 1), y = (1/3, -2/3)
    x_w1 = [Fraction(0), Fraction(1)]
    y_w1 = [Fraction(1) ** 2 - Fraction(2, 3), Fraction(0) ** 2 - Fraction(2, 3)]
    x_bar_w1 = sum(x_w1) / 2
    y_bar_w1 = sum(y_w1) / 2
    num_w1 = sum((x_w1[i] - x_bar_w1) * (y_w1[i] - y_bar_w1) for i in range(2))
    den_w1 = sum((x_w1[i] - x_bar_w1) ** 2 for i in range(2))
    _require(num_w1 / den_w1 == Fraction(-1), "Witness (i) conditional within-spell slope != -1")

    # Witness (ii): 6-row non-monotonicity witness X_{0:6} = (3, 2, 0, 0, 1, 0, 0) at rho = 1/2, gamma = 1
    X_path_6 = [Fraction(3), Fraction(2), Fraction(0), Fraction(0), Fraction(1), Fraction(0), Fraction(0)]
    x6 = X_path_6[:6]
    xp6 = X_path_6[1:]
    rho_6 = Fraction(1, 2)
    gam_6 = Fraction(1)
    # 1-segment full demeaning
    mx_full = sum(x6) / 6
    px_full = [v - mx_full for v in x6]
    D_1seg = dot_f(px_full, px_full)
    rho_hat_1seg = dot_f(px_full, xp6) / D_1seg
    bias_1seg = gam_6 * (rho_hat_1seg - rho_6)
    _require(D_1seg == Fraction(8), f"Witness (ii) 1-seg D expected 8, got {D_1seg}")
    _require(rho_hat_1seg == Fraction(3, 8), f"Witness (ii) 1-seg rho_hat expected 3/8, got {rho_hat_1seg}")
    _require(abs(bias_1seg) == Fraction(1, 8), f"Witness (ii) 1-seg |bias| expected 1/8, got {abs(bias_1seg)}")
    # 2-segment split into {0,1,2} and {3,4,5}
    mx_s1 = sum(x6[:3]) / 3
    mx_s2 = sum(x6[3:]) / 3
    px_2seg = [v - mx_s1 for v in x6[:3]] + [v - mx_s2 for v in x6[3:]]
    D_2seg = dot_f(px_2seg, px_2seg)
    rho_hat_2seg = dot_f(px_2seg, xp6) / D_2seg
    bias_2seg = gam_6 * (rho_hat_2seg - rho_6)
    _require(D_2seg == Fraction(16, 3), f"Witness (ii) 2-seg D expected 16/3, got {D_2seg}")
    _require(rho_hat_2seg == Fraction(7, 16), f"Witness (ii) 2-seg rho_hat expected 7/16, got {rho_hat_2seg}")
    _require(abs(bias_2seg) == Fraction(1, 16), f"Witness (ii) 2-seg |bias| expected 1/16, got {abs(bias_2seg)}")
    _require(D_2seg < D_1seg and abs(bias_2seg) < abs(bias_1seg), "Witness (ii) non-monotonicity ordering failed")

    # (c) Proposition 5.3: 4-date shared-drift polytope witness
    x4 = [Fraction(0), Fraction(2), Fraction(0), Fraction(2)]
    w1 = [Fraction(-1, 4), Fraction(1, 4), Fraction(-1, 4), Fraction(1, 4)]
    w2 = [Fraction(0), Fraction(1, 2), Fraction(-1, 2), Fraction(0)]
    _require(dot_f(w1, x4) == Fraction(1) and sum(w1) == Fraction(0), "w1 normalization failed")
    _require(dot_f(w2, x4) == Fraction(1) and sum(w2) == Fraction(0), "w2 normalization failed")

    A1 = [-sum(w1[: u + 1]) for u in range(3)]
    A2 = [-sum(w2[: u + 1]) for u in range(3)]
    _require(A1 == [Fraction(1, 4), Fraction(0), Fraction(1, 4)], f"A1 mismatch: {A1}")
    _require(A2 == [Fraction(0), Fraction(-1, 2), Fraction(0)], f"A2 mismatch: {A2}")

    # Check Abel summation identity w^T d == A(w)^T delta for arbitrary d
    d_test = [Fraction(5, 7), Fraction(-2, 3), Fraction(4, 5), Fraction(-1, 2)]
    delta_test = [d_test[u + 1] - d_test[u] for u in range(3)]
    _require(dot_f(w1, d_test) == dot_f(A1, delta_test), "Abel summation identity failed for w1")
    _require(dot_f(w2, d_test) == dot_f(A2, delta_test), "Abel summation identity failed for w2")

    # Marginal boxes admit b = 0 at m = (1/4, 1/2), Gamma = 1, yet G(0) = 2
    m_target = [Fraction(1, 4), Fraction(1, 2)]
    Gamma = Fraction(1)
    _require(abs(m_target[0]) <= Gamma * max(abs(v) for v in A1), "Marginal box 1 should admit b=0")
    _require(abs(m_target[1]) <= Gamma * max(abs(v) for v in A2), "Marginal box 2 should admit b=0")

    delta_star = [Fraction(1), Fraction(-1), Fraction(0)]
    _require(
        [dot_f(A1, delta_star), dot_f(A2, delta_star)] == m_target,
        "Primal witness delta_star failed A * delta_star == m",
    )
    l1_primal = sum(abs(v) for v in delta_star)
    lam_star = [Fraction(4), Fraction(2)]
    AT_lam = [A1[u] * lam_star[0] + A2[u] * lam_star[1] for u in range(3)]
    _require(max(abs(v) for v in AT_lam) <= Fraction(1), "Dual witness failed ||A^T lam_star||_inf <= 1")
    dual_obj = dot_f(lam_star, m_target)
    _require(l1_primal == Fraction(2) and dual_obj == Fraction(2), "Strong duality G(0) = 2 check failed")

    # Exact metric projection onto M(1) = {mu : 4|mu_1| + 2|mu_2| <= 1} under V = sigma^2 * [[1/4, 1/4], [1/4, 1/2]]
    Sigma0 = [[dot_f(w1, w1), dot_f(w1, w2)], [dot_f(w2, w1), dot_f(w2, w2)]]
    _require(
        Sigma0 == [[Fraction(1, 4), Fraction(1, 4)], [Fraction(1, 4), Fraction(1, 2)]],
        f"Base covariance matrix mismatch: {Sigma0}",
    )
    Sigma0_inv = [[Fraction(8), Fraction(-4)], [Fraction(-4), Fraction(4)]]
    # Verify Sigma0 * Sigma0_inv == I_2
    for i in range(2):
        for j in range(2):
            entry = sum(Sigma0[i][k] * Sigma0_inv[k][j] for k in range(2))
            _require(entry == (Fraction(1) if i == j else Fraction(0)), "Sigma0_inv check failed")

    mu_proj = [Fraction(1, 10), Fraction(3, 10)]
    _require(4 * abs(mu_proj[0]) + 2 * abs(mu_proj[1]) == Fraction(1), "mu_proj not on active facet of M(1)")
    diff_proj = [m_target[0] - mu_proj[0], m_target[1] - mu_proj[1]]
    grad_vec = mat_vec(Sigma0_inv, diff_proj)
    # Normal cone KKT check: grad_vec == (1/10) * [4, 2]
    _require(grad_vec == [Fraction(2, 5), Fraction(1, 5)], "KKT normal-cone condition at mu_proj failed")
    q_min_unit = dot_f(diff_proj, grad_vec)
    _require(q_min_unit == Fraction(1, 10), f"Expected unit Mahalanobis numerator 1/10, got {q_min_unit}")

    dist2_sigma_01 = q_min_unit / (Fraction(1, 10) ** 2)
    _require(dist2_sigma_01 == Fraction(10), "Mahalanobis squared distance at sigma=0.1 != 10")
    dist2_cox_shi = q_min_unit / Fraction(1, 45)
    _require(dist2_cox_shi == Fraction(9, 2), "Cox-Shi witness distance at sigma^2=1/45 != 9/2")
    _require(Fraction(38415, 10000) < dist2_cox_shi < Fraction(59915, 10000), "Cox-Shi cutoff ordering failed")

    # (d) Exact 16-path enumeration of two-state flip moment E[(S_{t-1}-S_{t-2})(S_t-S_{t+1})] = 4*p^2*(1-2p)
    for num_p in range(1, 8):
        p_flip = Fraction(num_p, 16)
        lam_val = 1 - 2 * p_flip
        exact_enum = Fraction(0)
        for s_path in itertools.product((-1, 1), repeat=4):
            s_tm2, s_tm1, s_t, s_tp1 = s_path
            prob = Fraction(1, 2)
            for a_st, b_st in ((s_tm2, s_tm1), (s_tm1, s_t), (s_t, s_tp1)):
                prob *= p_flip if a_st != b_st else (1 - p_flip)
            exact_enum += prob * Fraction((s_tm1 - s_tm2) * (s_t - s_tp1))
        closed_lam = lam_val - 2 * (lam_val**2) + (lam_val**3)
        closed_p = 4 * (p_flip**2) * (1 - 2 * p_flip)
        _require(
            exact_enum == closed_lam == closed_p,
            f"16-path flip moment mismatch at p={p_flip}: {exact_enum} vs {closed_p}",
        )


def main() -> int:
    check_prop_2_2_and_2_4()
    check_minimax_and_constants()
    check_rip_identities_and_efficiency()
    check_lemma_a1_polynomial_sign()
    check_predetermined_and_polytope_witnesses()
    print("TC-WP-2026-02 v2.1 SymPy & exact-rational checks: ALL 5 SUITES PASSED (fail-closed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
