#!/usr/bin/env python3
r"""Reproducible Monte Carlo & Real Public Empirical Suite for TC-WP-2026-03 (v2.1).

Paper: "Finite-Sample Risk Bounds for Robust Maronna-Tyler Spectral Shrinkage
        under Heavy-Tailed Elliptical Innovations and Serial Volatility Scaling"
Author: Transfinite Capital Research <contact@transfinitecapital.com>
License: CC-BY-4.0

Key v2.1 Methodological & Computational Features:
  1. Single-thread BLAS guard (OMP/OPENBLAS/MKL/NUMEXPR/VECLIB = 1) set prior to
     NumPy/SciPy imports and concurrent pool.submit(...) scheduling across
     max_workers = 6 without sequential pool.map barriers or tail stalls.
  2. Strict unit-direction pre-normalization u_t = x_t / ||x_t||_2 before all
     Regularized Tyler fixed-point solves (exact floating-point radial invariance)
     and real Cholesky triangular solves iterated to relative Frobenius residual
     ||Phi_alpha(Sigma) - Sigma||_F / ||Sigma||_F <= 1e-10 (max_iter = 250),
     recording iterations, residuals, and nonconvergence counts.
  3. Leak-free fold-specific training centering (center_within_folds=True) inside
     5-fold cross-validated RT-CV-GMV on all rolling empirical windows, plus
     Benjamini-Hochberg (q = 0.05) and Bonferroni (alpha = 0.05) multiplicity
     adjustments across estimator-vs-LW circular block-bootstrap contrasts.
  4. Eleven competitive estimators in synthetic benchmarks (10 in rolling OOS
     empirical GMV portfolios) across nonsingular (p < n) and singular (p > n)
     regimes, complete Proposition 2.1 validation, matched-sample singular floor
     ablation, fixed-alpha O(1/n) concentration scaling, and 2001-2024 Kenneth
     French 49-industry and 95-portfolio rolling out-of-sample GMV backtests.

Concurrency capped strictly at max_workers = 6 with 1 BLAS thread per worker.
"""

from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_var, "1")
    os.environ[_var] = "1"

import csv
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
MANIFEST_PATH = DATA_DIR / "manifest_wp03.json"
RESULTS_JSON_PATH = SCRIPT_DIR / "results_wp03.json"
TABLES_TEX_PATH = SCRIPT_DIR / "tables_wp03.tex"
FIGURES_TEX_PATH = SCRIPT_DIR / "figures_wp03.tex"

MASTER_SEED = 202603
MAX_WORKERS = 6
RT_REL_TOL = 1e-10
RT_MAX_ITER = 250
PSEUDOINV_REL_CUTOFF = 1e-8

CV_ALPHA_GRID_DESC = (
    1.00,
    0.90,
    0.78,
    0.64,
    0.48,
    0.34,
    0.22,
    0.12,
    0.04,
)


# =============================================================================
# 1. Deterministic RNG, Ground-Truth Scatter Designs & Data Generators
# =============================================================================


def make_pcg64_rng(seed: int) -> np.random.Generator:
    """Create a deterministic NumPy Generator backed explicitly by PCG64."""
    return np.random.Generator(np.random.PCG64(seed))


def alpha_min_vanishing(n_eff: float) -> float:
    """Valid vanishing floor alpha_min(n) = min(0.99, 10^{-3} / sqrt(n)) in (0, 0.99]."""
    return min(0.99, 1e-3 / math.sqrt(max(float(n_eff), 1.0)))


def build_factor_toeplitz_covariance(p: int) -> np.ndarray:
    """Construct Gram-Schmidt orthonormalized 3-factor + Toeplitz scatter in M_p."""
    idx = np.arange(p, dtype=np.float64)
    u = idx / max(p - 1, 1)

    v1 = 0.25 + 1.80 * u
    b1 = v1 / np.linalg.norm(v1)

    v2 = np.cos(math.pi * (idx + 0.5) / p)
    v2 = v2 - float(np.dot(b1, v2)) * b1
    b2 = v2 / np.linalg.norm(v2)

    v3 = np.sin(2.0 * math.pi * (idx + 0.5) / p)
    v3 = v3 - float(np.dot(b1, v3)) * b1 - float(np.dot(b2, v3)) * b2
    b3 = v3 / np.linalg.norm(v3)

    factor_part = (
        (0.50 * p) * np.outer(b1, b1)
        + (0.20 * p) * np.outer(b2, b2)
        + (0.10 * p) * np.outer(b3, b3)
    )
    dist = np.abs(idx[:, None] - idx[None, :])
    idio_std = 0.35 + 1.35 * (u**1.2)
    idio_corr = 0.40**dist
    idio_part = (idio_std[:, None] * idio_std[None, :]) * idio_corr
    raw = factor_part + idio_part
    raw = 0.5 * (raw + raw.T)
    return raw * (p / float(np.trace(raw)))


def build_autoregressive_toeplitz_covariance(p: int, rho: float = 0.55) -> np.ndarray:
    """Construct autoregressive Toeplitz scatter Sigma_{ij} = rho^{|i-j|} in M_p."""
    idx = np.arange(p, dtype=np.float64)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def build_controlled_kappa_scatter(p: int, kappa_target: float = 4.0) -> np.ndarray:
    """Construct diagonal scatter Sigma_S in M_p with exact condition number kappa_target."""
    idx = np.arange(p, dtype=np.float64)
    raw_eigs = kappa_target ** (idx / max(p - 1, 1))
    eigs = raw_eigs * (p / float(np.sum(raw_eigs)))
    return np.diag(eigs)


def sample_single_window(
    rng: np.random.Generator,
    n: int,
    p: int,
    chol_sigma: np.ndarray,
    dist_name: str,
    garch_burn: int = 500,
) -> np.ndarray:
    """Generate one (n, p) sample matrix under the specified innovation regime."""
    Z = rng.normal(0.0, 1.0, size=(n, p)) @ chol_sigma.T

    if dist_name == "gaussian":
        return Z

    if dist_name.startswith("t_"):
        nu = float(dist_name.split("_", 1)[1])
        w = rng.chisquare(df=nu, size=(n, 1))
        if nu > 2.0:
            return Z * np.sqrt((nu - 2.0) / w)
        return Z * np.sqrt(nu / w)

    if dist_name.startswith("exo_garch_"):
        suffix = dist_name.replace("exo_garch_", "")
        total = n + garch_burn
        eta = rng.normal(0.0, 1.0, size=total)
        sig2 = np.empty(total, dtype=np.float64)
        sig2[0] = 1.0
        omega, a_arch, b_garch = 0.08, 0.22, 0.70
        for t in range(1, total):
            sig2[t] = omega + (a_arch * (eta[t - 1] ** 2) + b_garch) * sig2[t - 1]
        vol = np.sqrt(sig2[garch_burn:])[:, None]
        if suffix == "gaussian":
            return vol * Z
        nu = float(suffix.lstrip("t"))
        w = rng.chisquare(df=nu, size=(n, 1))
        return vol * Z * np.sqrt((nu - 2.0) / w)

    raise ValueError(f"Unknown distribution specification: {dist_name}")


# =============================================================================
# 2. Core Covariance / Scatter Estimators & Real Cholesky Fixed-Point Solver
# =============================================================================


def normalize_unit_directions(X: np.ndarray) -> tuple[np.ndarray, int]:
    """Normalize each nonzero observation row to unit Euclidean norm."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    zero_mask = norms[:, 0] == 0.0
    zero_count = int(np.sum(zero_mask))
    if zero_count == 0:
        return X / norms, 0
    U = np.zeros_like(X)
    nz = ~zero_mask
    U[nz] = X[nz] / norms[nz]
    U[zero_mask, 0] = 1.0
    return U, zero_count


def solve_rt_cholesky(
    U: np.ndarray,
    alpha: float,
    tol: float = RT_REL_TOL,
    max_iter: int = RT_MAX_ITER,
    Sigma_init: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve Phi_alpha(Sigma) = Sigma on M_p via real Cholesky forward substitution."""
    n_obs, p = U.shape
    a = float(alpha)
    eye_p = np.eye(p, dtype=np.float64)
    if a >= 1.0 - 1e-15:
        return eye_p, {
            "iterations": 0,
            "rel_residual": 0.0,
            "abs_residual": 0.0,
            "nonconverged": False,
            "chol_fallbacks": 0,
        }

    if Sigma_init is None:
        Sigma = eye_p.copy()
    else:
        Sigma = Sigma_init * (p / float(np.trace(Sigma_init)))

    U_T = U.T
    chol_fallbacks = 0
    rel_res = math.inf
    abs_res = math.inf
    k_used = 0

    for k in range(1, max_iter + 1):
        k_used = k
        try:
            L = linalg.cholesky(Sigma, lower=True, check_finite=False)
            V = linalg.solve_triangular(L, U_T, lower=True, check_finite=False)
            quad = np.sum(V * V, axis=0)
        except linalg.LinAlgError:
            chol_fallbacks += 1
            eigvals, eigvecs = np.linalg.eigh(Sigma)
            eigvals = np.maximum(eigvals, 1e-13)
            V = (eigvecs.T @ U_T) / np.sqrt(eigvals)[:, None]
            quad = np.sum(V * V, axis=0)

        W = U / np.sqrt(quad)[:, None]
        G = (p / n_obs) * (W.T @ W)
        T_mat = (1.0 - a) * G + a * eye_p
        T_mat = 0.5 * (T_mat + T_mat.T)
        Sigma_next = T_mat * (p / float(np.trace(T_mat)))

        diff_norm = float(np.linalg.norm(Sigma_next - Sigma, ord="fro"))
        base_norm = max(float(np.linalg.norm(Sigma, ord="fro")), 1e-15)
        abs_res = diff_norm
        rel_res = diff_norm / base_norm
        Sigma = Sigma_next
        if rel_res <= tol:
            break

    nonconverged = bool(rel_res > tol)
    return Sigma, {
        "iterations": k_used,
        "rel_residual": rel_res,
        "abs_residual": abs_res,
        "nonconverged": nonconverged,
        "chol_fallbacks": chol_fallbacks,
    }


def cwh_oracle_surrogate_formula(p: int, n_eff: float, tr_ss2: float) -> float:
    """Chen-Wiesel-Hero (2011, Theorem 2, eq. 12) oracle surrogate coefficient alpha_ora^*."""
    pf = float(p)
    nf = float(n_eff)
    num = (pf**2) + (1.0 - 2.0 / pf) * tr_ss2
    den = (pf**2 - nf * pf - 2.0 * nf) + (nf + 1.0 + 2.0 * (nf - 1.0) / pf) * tr_ss2
    if den <= 1e-14:
        return 1.0
    return float(num / den)


def ledoit_wolf_linear(X_c: np.ndarray, S: np.ndarray, n_eff: int) -> np.ndarray:
    """Linear Ledoit-Wolf (2004, JMVA) shrinkage toward (tr(S)/p) * I_p."""
    n_obs, p = X_c.shape
    eye_p = np.eye(p, dtype=np.float64)
    mu = float(np.trace(S)) / p
    diff_S = S - mu * eye_p
    d2 = float(np.sum(diff_S * diff_S)) / p
    if d2 <= 1e-18:
        return mu * eye_p

    # Under sample covariance S = (1/n_eff) sum x_t x_t^T, scale fourth-moment variance consistently
    S_unbiased_n = (X_c.T @ X_c) / n_obs
    mu_n = float(np.trace(S_unbiased_n)) / p
    d2_n = float(np.sum((S_unbiased_n - mu_n * eye_p) ** 2)) / p
    norm_x2 = np.sum(X_c * X_c, axis=1)
    b_bar2 = (float(np.sum(norm_x2 * norm_x2)) / n_obs - float(np.sum(S_unbiased_n**2))) / (
        p * n_obs
    )
    delta = 1.0 if d2_n <= 1e-18 else float(np.clip(b_bar2 / d2_n, 0.0, 1.0))
    return (1.0 - delta) * S + (delta * mu) * eye_p


def oas_linear(S: np.ndarray, n_eff: int) -> tuple[np.ndarray, float]:
    """Oracle Approximating Shrinkage (Chen et al. 2010, IEEE TSP)."""
    p = S.shape[0]
    eye_p = np.eye(p, dtype=np.float64)
    tr_S = float(np.trace(S))
    tr_S2 = float(np.sum(S * S))
    denom = (n_eff + 1.0 - 2.0 / p) * (tr_S2 - (tr_S * tr_S) / p)
    if denom <= 1e-18:
        return (tr_S / p) * eye_p, 1.0
    num = (1.0 - 2.0 / p) * tr_S2 + (tr_S * tr_S)
    rho = float(np.clip(num / denom, 0.0, 1.0))
    return (1.0 - rho) * S + (rho * (tr_S / p)) * eye_p, rho


def _epanechnikov_hilbert(u: np.ndarray) -> np.ndarray:
    """Exact Hilbert transform (H kappa_E)(u) of unit-variance Epanechnikov kernel."""
    s5 = math.sqrt(5.0)
    out = -3.0 * u / (10.0 * math.pi)
    mask = np.abs(np.abs(u) - s5) > 1e-12
    if np.any(mask):
        um = u[mask]
        log_term = np.log(np.abs((s5 - um) / (s5 + um)))
        out[mask] += (3.0 / (4.0 * s5 * math.pi)) * (1.0 - (um * um) / 5.0) * log_term
    return out


def ledoit_wolf_nonlinear_2020(S: np.ndarray, n_eff: int) -> np.ndarray:
    """Analytical Nonlinear Shrinkage (Ledoit & Wolf 2020, AoS, Section 4 & Appendix C)."""
    p = S.shape[0]
    tr_S = float(np.trace(S))
    if tr_S <= 1e-18:
        return np.eye(p, dtype=np.float64)

    eigvals, eigvecs = np.linalg.eigh(0.5 * (S + S.T))
    c = p / float(n_eff)
    h = float(n_eff) ** (-1.0 / 3.0)
    s5 = math.sqrt(5.0)

    if p <= n_eff:
        lam = np.maximum(eigvals, 1e-12 * max(float(eigvals[-1]), 1e-12))
        h_j = lam * h
        U_mat = (lam[:, None] - lam[None, :]) / h_j[None, :]
        kap = (3.0 / (4.0 * s5)) * np.maximum(0.0, 1.0 - (U_mat * U_mat) / 5.0)
        f_hat = np.mean(kap / h_j[None, :], axis=1)
        Hf_hat = np.mean(_epanechnikov_hilbert(U_mat) / h_j[None, :], axis=1)
        denom = (math.pi * c * lam * f_hat) ** 2 + (
            1.0 - c - math.pi * c * lam * Hf_hat
        ) ** 2
        d_tilde = lam / np.maximum(denom, 1e-15)
    else:
        n_null = p - n_eff
        lam_pos = np.maximum(eigvals[n_null:], 1e-12 * max(float(eigvals[-1]), 1e-12))
        h_j = lam_pos * h
        U_mat = (lam_pos[:, None] - lam_pos[None, :]) / h_j[None, :]
        kap = (3.0 / (4.0 * s5)) * np.maximum(0.0, 1.0 - (U_mat * U_mat) / 5.0)
        f_under = np.mean(kap / h_j[None, :], axis=1)
        Hf_under = np.mean(_epanechnikov_hilbert(U_mat) / h_j[None, :], axis=1)
        d_pos = 1.0 / np.maximum(
            (math.pi**2) * lam_pos * (f_under**2 + Hf_under**2), 1e-15
        )
        u0 = np.full(1, -1.0 / h, dtype=np.float64)
        h_kap_0 = float(_epanechnikov_hilbert(u0)[0])
        H_tilde_0 = float(np.mean(h_kap_0 / h_j))
        if H_tilde_0 > 1e-15:
            d_zero = 1.0 / (math.pi * (c - 1.0) * H_tilde_0)
        else:
            d_zero = float(np.min(d_pos))
        d_tilde = np.concatenate([np.full(n_null, d_zero, dtype=np.float64), d_pos])

    # Enforce monotonicity / positivity floor and trace preservation (Ledoit & Wolf 2020)
    d_tilde = np.maximum(d_tilde, 1e-10 * float(np.mean(d_tilde)))
    d_tilde *= tr_S / float(np.sum(d_tilde))
    Sigma_nl = (eigvecs * d_tilde[None, :]) @ eigvecs.T
    return 0.5 * (Sigma_nl + Sigma_nl.T)


def spatial_sign_linear_shrinkage(
    X_c: np.ndarray, n_eff: int, kind: str = "lw"
) -> np.ndarray:
    """Spatial-sign unit-direction projection followed by LW or OAS linear shrinkage."""
    n_obs, p = X_c.shape
    U, _ = normalize_unit_directions(X_c)
    X_sign = math.sqrt(float(p)) * U
    S_sign = (X_sign.T @ X_sign) / n_obs
    if kind == "lw":
        return ledoit_wolf_linear(X_sign, S_sign, n_eff=n_eff)
    if kind == "oas":
        Sig, _ = oas_linear(S_sign, n_eff=n_eff)
        return Sig
    raise ValueError(f"Unknown spatial-sign shrinkage kind: {kind}")


def regularized_student_t5_estimator(
    X_c: np.ndarray,
    n_eff: int,
    nu_m: float = 5.0,
    tol: float = RT_REL_TOL,
    max_iter: int = RT_MAX_ITER,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Geodesically convex ridge-regularized Student-t_5 M-estimator (Ollila & Tyler 2014)."""
    n_obs, p = X_c.shape
    eye_p = np.eye(p, dtype=np.float64)
    row_sq = np.sum(X_c * X_c, axis=1) / p
    tau_0 = max(float(np.median(row_sq)), 1e-15)
    X_std = X_c / math.sqrt(tau_0)

    # Adaptive radial-robust shrinkage weight from spatial-sign OAS
    U, _ = normalize_unit_directions(X_c)
    S_sign = (p / n_obs) * (U.T @ U)
    _, rho_sign_oas = oas_linear(S_sign, n_eff=n_eff)
    a_min = max(alpha_min_vanishing(n_eff), 0.02)
    alpha_t5 = float(np.clip(rho_sign_oas, a_min, 0.99))

    Sigma = eye_p.copy()
    X_T = X_std.T
    rel_res = math.inf
    k_used = 0
    for k in range(1, max_iter + 1):
        k_used = k
        L = linalg.cholesky(Sigma, lower=True, check_finite=False)
        V = linalg.solve_triangular(L, X_T, lower=True, check_finite=False)
        quad = np.sum(V * V, axis=0)
        weights = (p + nu_m) / (nu_m + quad)
        M_t = ((X_std * weights[:, None]).T @ X_std) / n_obs
        Sig_raw = (1.0 - alpha_t5) * M_t + alpha_t5 * eye_p
        Sig_raw = 0.5 * (Sig_raw + Sig_raw.T)
        Sigma_next = Sig_raw * (p / float(np.trace(Sig_raw)))
        rel_res = float(np.linalg.norm(Sigma_next - Sigma, ord="fro")) / max(
            float(np.linalg.norm(Sigma, ord="fro")), 1e-15
        )
        Sigma = Sigma_next
        if rel_res <= tol:
            break

    return Sigma, {
        "alpha": alpha_t5,
        "iterations": k_used,
        "rel_residual": rel_res,
        "nonconverged": bool(rel_res > tol),
    }


def rt_cwh_estimator(
    X_c: np.ndarray, n_eff: int
) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
    """Chen, Wiesel & Hero (2011, eqs. 12-13) spatial-sign plug-in Regularized Tyler."""
    n_obs, p = X_c.shape
    U, _ = normalize_unit_directions(X_c)
    S_sign = (p / n_obs) * (U.T @ U)
    tr_sign_sq = float(np.sum(S_sign * S_sign))
    a_raw = cwh_oracle_surrogate_formula(p, n_eff, tr_sign_sq)
    a_floor = alpha_min_vanishing(n_eff)
    hit_floor = bool(a_raw <= a_floor + 1e-15)
    alpha_cwh = float(np.clip(a_raw, a_floor, 1.0))
    Sigma, info = solve_rt_cholesky(U, alpha_cwh)
    return Sigma, alpha_cwh, hit_floor, info


def rt_pilot_estimator(
    X_c: np.ndarray,
    n_eff: int,
    floor_override: float | None = None,
) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
    """Heuristic pilot-whitened plug-in Regularized Tyler (default vanishing floor, no 1-n/p barrier)."""
    n_obs, p = X_c.shape
    U, _ = normalize_unit_directions(X_c)
    a_floor = alpha_min_vanishing(n_eff) if floor_override is None else float(floor_override)
    a_pilot = max(a_floor, min(0.25, p / (2.0 * max(n_eff, 1))))

    Sigma_pilot, _ = solve_rt_cholesky(U, a_pilot, tol=1e-8, max_iter=120)
    L_p = linalg.cholesky(Sigma_pilot, lower=True, check_finite=False)
    V_0 = linalg.solve_triangular(L_p, U.T, lower=True, check_finite=False)
    quad_0 = np.sum(V_0 * V_0, axis=0)
    W_0 = U / np.sqrt(quad_0)[:, None]
    M_tilde = (p / n_obs) * (W_0.T @ W_0)
    M_0 = M_tilde * (p / float(np.trace(M_tilde)))

    tr_M0_sq = float(np.sum(M_0 * M_0))
    T_hat = max(
        float(p),
        (tr_M0_sq - (p**3) / (n_eff * (p + 2.0)))
        / (1.0 + (p - 2.0) / (n_eff * (p + 2.0))),
    )
    a_raw = cwh_oracle_surrogate_formula(p, n_eff, T_hat)
    hit_floor = bool(a_raw <= a_floor + 1e-15)
    alpha_hat = float(np.clip(a_raw, a_floor, 1.0))
    Sigma, info = solve_rt_cholesky(U, alpha_hat)
    return Sigma, alpha_hat, hit_floor, info


def gmv_weights_spd(Sigma: np.ndarray) -> np.ndarray:
    """Exact GMV portfolio weights for strictly SPD estimator via Cholesky (zero artificial ridge)."""
    p = Sigma.shape[0]
    ones = np.ones(p, dtype=np.float64)
    try:
        c_fac, low = linalg.cho_factor(0.5 * (Sigma + Sigma.T), lower=True, check_finite=False)
        sol = linalg.cho_solve((c_fac, low), ones, check_finite=False)
    except linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(0.5 * (Sigma + Sigma.T))
        inv_eig = 1.0 / np.maximum(eigvals, 1e-12 * max(float(eigvals[-1]), 1e-12))
        sol = (eigvecs * inv_eig[None, :]) @ (eigvecs.T @ ones)
    return sol / float(np.sum(sol))


def gmv_weights_sample(S: np.ndarray, is_singular: bool) -> np.ndarray:
    """GMV weights for Sample Covariance (Cholesky if full rank & well-conditioned, else range-restricted S^+)."""
    p = S.shape[0]
    ones = np.ones(p, dtype=np.float64)
    S_sym = 0.5 * (S + S.T)
    if not is_singular:
        eigvals, eigvecs = np.linalg.eigh(S_sym)
        lmax = max(float(eigvals[-1]), 1e-15)
        if eigvals[0] > PSEUDOINV_REL_CUTOFF * lmax:
            try:
                c_fac, low = linalg.cho_factor(S_sym, lower=True, check_finite=False)
                sol = linalg.cho_solve((c_fac, low), ones, check_finite=False)
                return sol / float(np.sum(sol))
            except linalg.LinAlgError:
                pass
    else:
        eigvals, eigvecs = np.linalg.eigh(S_sym)
        lmax = max(float(eigvals[-1]), 1e-15)

    tol = PSEUDOINV_REL_CUTOFF * lmax
    inv_eig = np.where(eigvals > tol, 1.0 / np.maximum(eigvals, 1e-15), 0.0)
    sol = (eigvecs * inv_eig[None, :]) @ (eigvecs.T @ ones)
    denom = float(np.sum(sol))
    if abs(denom) <= 1e-15:
        return ones / p
    return sol / denom


def rt_cv_estimator(
    X_input: np.ndarray,
    n_eff: int,
    criterion: str = "gmv",
    n_folds: int = 5,
    alpha_grid_desc: tuple[float, ...] = CV_ALPHA_GRID_DESC,
    center_within_folds: bool = False,
) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
    """Vectorized 5-fold contiguous cross-validated Regularized Tyler (criterion in {'gmv', 'frob_tyler'}).

    When center_within_folds=True (rolling empirical windows), each fold's mean mu_tr_f
    is estimated strictly on that fold's training rows, both training and validation
    slices are centered by mu_tr_f alone (eliminating validation-to-training centering
    leakage), and the post-selection refit centers the full historical window.
    """
    n_obs, p = X_input.shape
    a_floor = alpha_min_vanishing(n_eff)
    grid = tuple(sorted({max(a_floor, float(a)) for a in alpha_grid_desc}, reverse=True))

    folds = np.array_split(np.arange(n_obs), n_folds)
    tr_lists: list[np.ndarray] = []
    va_slices: list[np.ndarray] = []
    uva_slices: list[np.ndarray] = []
    n_tr_counts = np.empty(n_folds, dtype=np.float64)

    if center_within_folds:
        for f_idx in range(n_folds):
            tr_mask = np.ones(n_obs, dtype=bool)
            tr_mask[folds[f_idx]] = False
            W_tr_f = X_input[tr_mask]
            mu_tr_f = np.mean(W_tr_f, axis=0, keepdims=True)
            X_tr_f = W_tr_f - mu_tr_f
            u_tr_f, _ = normalize_unit_directions(X_tr_f)
            X_va_f = X_input[folds[f_idx]] - mu_tr_f
            u_va_f, _ = normalize_unit_directions(X_va_f)
            tr_lists.append(u_tr_f)
            va_slices.append(X_va_f)
            uva_slices.append(u_va_f)
            n_tr_counts[f_idx] = float(len(u_tr_f))
        X_refit = X_input - np.mean(X_input, axis=0, keepdims=True)
        U_full, _ = normalize_unit_directions(X_refit)
    else:
        U_full, _ = normalize_unit_directions(X_input)
        va_slices = [X_input[f] for f in folds]
        uva_slices = [U_full[f] for f in folds]
        for f_idx in range(n_folds):
            tr_mask = np.ones(n_obs, dtype=bool)
            tr_mask[folds[f_idx]] = False
            u_tr_f = U_full[tr_mask]
            tr_lists.append(u_tr_f)
            n_tr_counts[f_idx] = float(len(u_tr_f))

    n_tr_max = int(max(len(u) for u in tr_lists))
    U_tr_batch = np.zeros((n_folds, n_tr_max, p), dtype=np.float64)
    tr_valid = np.zeros((n_folds, n_tr_max), dtype=bool)
    for f_idx, u_tr_f in enumerate(tr_lists):
        m_f = len(u_tr_f)
        U_tr_batch[f_idx, :m_f, :] = u_tr_f
        tr_valid[f_idx, :m_f] = True
    U_tr_T_batch = np.swapaxes(U_tr_batch, 1, 2)  # (n_folds, p, n_tr_max)
    n_tr_scale = (p / n_tr_counts)[:, None, None]

    eye_p = np.eye(p, dtype=np.float64)
    eye_batch = np.broadcast_to(eye_p, (n_folds, p, p)).copy()
    ones = np.ones(p, dtype=np.float64)
    ones_batch = np.ones((n_folds, p, 1), dtype=np.float64)
    losses = np.zeros(len(grid), dtype=np.float64)

    Sig_batch = eye_batch.copy()
    for g_idx, a_val in enumerate(grid):
        if a_val >= 1.0 - 1e-15:
            if criterion == "gmv":
                w_ew = ones / p
                losses[g_idx] = sum(float(np.sum((X_va @ w_ew) ** 2)) for X_va in va_slices)
            elif criterion == "frob_tyler":
                # At Sig = I_p, logdet(I_p) = 0 and u^T I_p^{-1} u = 1 => log(1) = 0
                losses[g_idx] = 0.0
            else:
                raise ValueError(f"Unknown CV criterion: {criterion}")
            continue

        for _ in range(60):
            L_b = np.linalg.cholesky(Sig_batch)
            V_b = np.linalg.solve(L_b, U_tr_T_batch)
            quad_b = np.where(tr_valid, np.sum(V_b * V_b, axis=1), 1.0)
            W_b = U_tr_batch / np.sqrt(quad_b)[:, :, None]
            G_b = n_tr_scale * np.matmul(np.swapaxes(W_b, 1, 2), W_b)
            T_b = (1.0 - a_val) * G_b + a_val * eye_batch
            T_b = 0.5 * (T_b + np.swapaxes(T_b, 1, 2))
            tr_b = np.trace(T_b, axis1=1, axis2=2)
            Sig_next = T_b * (p / tr_b)[:, None, None]

            diff_b = np.sqrt(np.sum((Sig_next - Sig_batch) ** 2, axis=(1, 2)))
            base_b = np.maximum(np.sqrt(np.sum(Sig_batch * Sig_batch, axis=(1, 2))), 1e-15)
            Sig_batch = Sig_next
            if float(np.max(diff_b / base_b)) <= 1e-6:
                break

        L_b = np.linalg.cholesky(Sig_batch)
        if criterion == "gmv":
            y_b = np.linalg.solve(np.swapaxes(L_b, 1, 2), np.linalg.solve(L_b, ones_batch))[:, :, 0]
            w_b = y_b / np.sum(y_b, axis=1, keepdims=True)
            loss_acc = 0.0
            for f_idx, X_va in enumerate(va_slices):
                r_oof = X_va @ w_b[f_idx]
                loss_acc += float(np.sum(r_oof * r_oof))
            losses[g_idx] = loss_acc
        elif criterion == "frob_tyler":
            loss_acc = 0.0
            for f_idx, U_va in enumerate(uva_slices):
                L_f = L_b[f_idx]
                logdet_f = 2.0 * float(np.sum(np.log(np.diag(L_f))))
                V_va = linalg.solve_triangular(L_f, U_va.T, lower=True, check_finite=False)
                quad_va = np.sum(V_va * V_va, axis=0)
                loss_acc += float(np.sum(p * np.log(quad_va) + logdet_f))
            losses[g_idx] = loss_acc
        else:
            raise ValueError(f"Unknown CV criterion: {criterion}")

    best_idx = int(np.argmin(losses))
    alpha_cv = float(grid[best_idx])
    hit_floor = bool(alpha_cv <= a_floor + 1e-15)
    Sigma, info = solve_rt_cholesky(U_full, alpha_cv, tol=RT_REL_TOL, max_iter=RT_MAX_ITER)
    return Sigma, alpha_cv, hit_floor, info


# =============================================================================
# 3. Evaluation Helpers & Worker Functions for ProcessPoolExecutor(max_workers=6)
# =============================================================================


def evaluate_single_estimator(
    Sigma_hat: np.ndarray,
    Sigma_true: np.ndarray,
    norm_true_fro: float,
    v_star: float,
    is_sample: bool = False,
    is_singular_sample: bool = False,
) -> dict[str, float | None]:
    """Compute unrounded RFE, unclipped condition number, OOS GMV VR, and Gross Leverage."""
    p = Sigma_true.shape[0]
    S_sym = 0.5 * (Sigma_hat + Sigma_hat.T)
    tr_val = max(float(np.trace(S_sym)), 1e-15)
    S_norm = S_sym * (p / tr_val)

    rfe = float(np.linalg.norm(S_norm - Sigma_true, ord="fro")) / norm_true_fro

    if is_sample and is_singular_sample:
        cond: float | None = None
        w_hat = gmv_weights_sample(S_norm, is_singular=True)
    elif is_sample:
        eigvals = np.linalg.eigvalsh(S_norm)
        cond = float(eigvals[-1] / max(float(eigvals[0]), 1e-15))
        w_hat = gmv_weights_sample(S_norm, is_singular=False)
    else:
        eigvals = np.linalg.eigvalsh(S_norm)
        cond = float(eigvals[-1] / max(float(eigvals[0]), 1e-15))
        w_hat = gmv_weights_spd(S_norm)

    vr = float(w_hat @ Sigma_true @ w_hat) / v_star
    gross_lev = float(np.sum(np.abs(w_hat)))
    return {
        "rfe": rfe,
        "cond": cond,
        "gmv_vr": vr,
        "gross_leverage": gross_lev,
    }


def _summarize_array(arr: np.ndarray) -> dict[str, float]:
    """Return full unrounded mean, MC SE, SD, median, Q25, Q75, and IQR."""
    m = len(arr)
    mean_v = float(np.mean(arr))
    sd_v = float(np.std(arr, ddof=1)) if m > 1 else 0.0
    se_v = sd_v / math.sqrt(m) if m > 1 else 0.0
    q25, med, q75 = [float(x) for x in np.percentile(arr, [25.0, 50.0, 75.0])]
    return {
        "mean": mean_v,
        "se": se_v,
        "sd": sd_v,
        "median": med,
        "q25": q25,
        "q75": q75,
        "iqr": q75 - q25,
    }


def _worker_mc_cell(task: dict[str, Any]) -> dict[str, Any]:
    """Worker executing M replications of a single (p, n, dist_name) Monte Carlo cell."""
    seed = int(task["seed"])
    p = int(task["p"])
    n = int(task["n"])
    dist_name = str(task["dist_name"])
    m_rep = int(task["m_rep"])

    rng = make_pcg64_rng(seed)
    Sigma_true = build_factor_toeplitz_covariance(p)
    chol_sigma = linalg.cholesky(Sigma_true, lower=True)
    norm_true_fro = float(np.linalg.norm(Sigma_true, ord="fro"))
    ones = np.ones(p, dtype=np.float64)
    v_star = 1.0 / float(ones @ np.linalg.solve(Sigma_true, ones))
    eye_p = np.eye(p, dtype=np.float64)
    is_sing = p > n

    est_keys = [
        "ew",
        "sample",
        "lw",
        "oas",
        "lw_nl",
        "sign_lw",
        "sign_oas",
        "reg_t5",
        "rt_cwh",
        "rt_pilot",
        "rt_cv_gmv",
    ]
    metrics_store: dict[str, dict[str, list[float]]] = {
        k: {"rfe": [], "cond": [], "gmv_vr": [], "gross_leverage": []} for k in est_keys
    }
    rt_diag: dict[str, dict[str, list[float]]] = {
        k: {"alpha": [], "hit_floor": [], "iterations": [], "rel_residual": [], "nonconverged": []}
        for k in ("rt_cwh", "rt_pilot", "rt_cv_gmv")
    }

    for _ in range(m_rep):
        X = sample_single_window(rng, n=n, p=p, chol_sigma=chol_sigma, dist_name=dist_name)
        S_hat = (X.T @ X) / n
        LW_hat = ledoit_wolf_linear(X, S_hat, n_eff=n)
        OAS_hat, _ = oas_linear(S_hat, n_eff=n)
        LWNL_hat = ledoit_wolf_nonlinear_2020(S_hat, n_eff=n)
        SignLW_hat = spatial_sign_linear_shrinkage(X, n_eff=n, kind="lw")
        SignOAS_hat = spatial_sign_linear_shrinkage(X, n_eff=n, kind="oas")
        RegT5_hat, _ = regularized_student_t5_estimator(X, n_eff=n)
        RTCWH_hat, a_cwh, hf_cwh, info_cwh = rt_cwh_estimator(X, n_eff=n)
        RTPilot_hat, a_pil, hf_pil, info_pil = rt_pilot_estimator(X, n_eff=n)
        RTCV_hat, a_cv, hf_cv, info_cv = rt_cv_estimator(X, n_eff=n, criterion="gmv")

        est_mats = {
            "ew": eye_p,
            "sample": S_hat,
            "lw": LW_hat,
            "oas": OAS_hat,
            "lw_nl": LWNL_hat,
            "sign_lw": SignLW_hat,
            "sign_oas": SignOAS_hat,
            "reg_t5": RegT5_hat,
            "rt_cwh": RTCWH_hat,
            "rt_pilot": RTPilot_hat,
            "rt_cv_gmv": RTCV_hat,
        }
        for ekey, mat in est_mats.items():
            ev = evaluate_single_estimator(
                mat,
                Sigma_true,
                norm_true_fro,
                v_star,
                is_sample=(ekey == "sample"),
                is_singular_sample=(ekey == "sample" and is_sing),
            )
            metrics_store[ekey]["rfe"].append(float(ev["rfe"]))  # type: ignore[arg-type]
            if ev["cond"] is not None:
                metrics_store[ekey]["cond"].append(float(ev["cond"]))
            metrics_store[ekey]["gmv_vr"].append(float(ev["gmv_vr"]))  # type: ignore[arg-type]
            metrics_store[ekey]["gross_leverage"].append(float(ev["gross_leverage"]))  # type: ignore[arg-type]

        for rkey, aval, hf, inf in [
            ("rt_cwh", a_cwh, hf_cwh, info_cwh),
            ("rt_pilot", a_pil, hf_pil, info_pil),
            ("rt_cv_gmv", a_cv, hf_cv, info_cv),
        ]:
            rt_diag[rkey]["alpha"].append(aval)
            rt_diag[rkey]["hit_floor"].append(1.0 if hf else 0.0)
            rt_diag[rkey]["iterations"].append(float(inf["iterations"]))
            rt_diag[rkey]["rel_residual"].append(float(inf["rel_residual"]))
            rt_diag[rkey]["nonconverged"].append(1.0 if inf["nonconverged"] else 0.0)

    lw_vr_arr = np.array(metrics_store["lw"]["gmv_vr"], dtype=np.float64)
    lw_rfe_arr = np.array(metrics_store["lw"]["rfe"], dtype=np.float64)

    out_estimators: dict[str, Any] = {}
    for ekey in est_keys:
        rfe_arr = np.array(metrics_store[ekey]["rfe"], dtype=np.float64)
        vr_arr = np.array(metrics_store[ekey]["gmv_vr"], dtype=np.float64)
        lev_arr = np.array(metrics_store[ekey]["gross_leverage"], dtype=np.float64)
        cond_list = metrics_store[ekey]["cond"]

        entry: dict[str, Any] = {
            "rfe": _summarize_array(rfe_arr),
            "gmv_vr": _summarize_array(vr_arr),
            "gross_leverage": _summarize_array(lev_arr),
            "paired_diff_vs_lw": {
                "rfe_diff_mean": float(np.mean(rfe_arr - lw_rfe_arr)),
                "rfe_diff_se": float(np.std(rfe_arr - lw_rfe_arr, ddof=1) / math.sqrt(m_rep)),
                "gmv_vr_diff_mean": float(np.mean(vr_arr - lw_vr_arr)),
                "gmv_vr_diff_se": float(np.std(vr_arr - lw_vr_arr, ddof=1) / math.sqrt(m_rep)),
            },
        }
        if len(cond_list) == 0:
            entry["cond"] = None
            entry["singular_rank_deficient"] = True
        else:
            entry["cond"] = _summarize_array(np.array(cond_list, dtype=np.float64))

        if ekey in rt_diag:
            d = rt_diag[ekey]
            entry["shrinkage_and_solver"] = {
                "alpha": _summarize_array(np.array(d["alpha"], dtype=np.float64)),
                "floor_hit_rate": float(np.mean(d["hit_floor"])),
                "mean_iterations": float(np.mean(d["iterations"])),
                "max_iterations": int(np.max(d["iterations"])),
                "mean_rel_residual": float(np.mean(d["rel_residual"])),
                "max_rel_residual": float(np.max(d["rel_residual"])),
                "nonconverged_count": int(np.sum(d["nonconverged"])),
            }
        out_estimators[ekey] = entry

    tr_ss2_true = float(np.sum(Sigma_true * Sigma_true))
    return {
        "task_id": task["task_id"],
        "p": p,
        "n": n,
        "p_over_n": p / float(n),
        "distribution": dist_name,
        "replications_M": m_rep,
        "population_kappa": float(
            np.linalg.eigvalsh(Sigma_true)[-1] / np.linalg.eigvalsh(Sigma_true)[0]
        ),
        "alpha_ora_star_true": cwh_oracle_surrogate_formula(p, n, tr_ss2_true),
        "estimators": out_estimators,
    }


def _worker_kurtosis_point(task: dict[str, Any]) -> dict[str, Any]:
    """Worker for Proposition 2.1 kurtosis sweep & GARCH-t10 lag validation."""
    seed = int(task["seed"])
    p = int(task["p"])
    n = int(task["n"])
    m_rep = int(task["m_rep"])
    dist_name = str(task["dist_name"])
    label = str(task["label"])
    nu_val = task["nu_val"]

    rng = make_pcg64_rng(seed)
    Sigma_true = build_factor_toeplitz_covariance(p)
    chol_sigma = linalg.cholesky(Sigma_true, lower=True)

    sample_sq_err = np.empty(m_rep, dtype=np.float64)
    rt_sq_err = np.empty(m_rep, dtype=np.float64)

    for r in range(m_rep):
        X = sample_single_window(rng, n=n, p=p, chol_sigma=chol_sigma, dist_name=dist_name)
        S_hat = (X.T @ X) / n
        RT_hat, _, _, _ = rt_pilot_estimator(X, n_eff=n)
        sample_sq_err[r] = float(np.sum((S_hat - Sigma_true) ** 2))
        rt_sq_err[r] = float(np.sum((RT_hat - Sigma_true) ** 2))

    return {
        "label": label,
        "dist_name": dist_name,
        "nu_val": nu_val,
        "sample_mse": _summarize_array(sample_sq_err),
        "rt_pilot_mse": _summarize_array(rt_sq_err),
    }


def _worker_singular_ablation(task: dict[str, Any]) -> dict[str, Any]:
    """Worker for matched-sample singular shrinkage-floor & calibration ablation (M8/F2)."""
    seed = int(task["seed"])
    p = int(task["p"])
    n = int(task["n"])
    m_rep = int(task["m_rep"])

    rng_cal = make_pcg64_rng(seed)
    rng_eval = make_pcg64_rng(seed + 50000)

    Sigma_true = build_factor_toeplitz_covariance(p)
    chol_sigma = linalg.cholesky(Sigma_true, lower=True)
    norm_true_fro = float(np.linalg.norm(Sigma_true, ord="fro"))
    ones = np.ones(p, dtype=np.float64)
    v_star = 1.0 / float(ones @ np.linalg.solve(Sigma_true, ones))
    tr_ss2_true = float(np.sum(Sigma_true * Sigma_true))
    alpha_ora_true = cwh_oracle_surrogate_formula(p, n, tr_ss2_true)

    # Step 1: Independent 200-draw calibration sample to select out-of-sample best fixed alphas
    fixed_grid = [round(0.04 * i, 2) for i in range(1, 25)] + [1.00]
    cal_rfe = np.zeros(len(fixed_grid), dtype=np.float64)
    cal_vr = np.zeros(len(fixed_grid), dtype=np.float64)
    eye_p = np.eye(p, dtype=np.float64)
    for _ in range(200):
        X_cal = sample_single_window(rng_cal, n=n, p=p, chol_sigma=chol_sigma, dist_name="t_3.2")
        U_cal, _ = normalize_unit_directions(X_cal)
        Sig_w = eye_p
        for idx_g, a_g in enumerate(reversed(fixed_grid)):
            pos = len(fixed_grid) - 1 - idx_g
            Sig_g, _ = solve_rt_cholesky(U_cal, a_g, tol=1e-8, max_iter=120, Sigma_init=Sig_w)
            Sig_w = Sig_g
            ev_g = evaluate_single_estimator(Sig_g, Sigma_true, norm_true_fro, v_star)
            cal_rfe[pos] += float(ev_g["rfe"])  # type: ignore[arg-type]
            cal_vr[pos] += float(ev_g["gmv_vr"])  # type: ignore[arg-type]

    alpha_best_fixed_frob = float(fixed_grid[int(np.argmin(cal_rfe))])
    alpha_best_fixed_gmv = float(fixed_grid[int(np.argmin(cal_vr))])

    # Step 2: Matched-sample evaluation across M = m_rep draws
    legacy_floor = max(0.0, 1.0 - n / float(p)) + 0.02
    vanishing_fl = alpha_min_vanishing(n)

    variants = [
        "rt_unclipped_pilot",
        "rt_legacy_clamped_pilot",
        "rt_floor_only",
        "rt_cwh",
        "rt_cv_frob",
        "rt_cv_gmv",
        "rt_best_fixed_frob",
        "rt_best_fixed_gmv",
    ]
    store: dict[str, dict[str, list[float]]] = {
        v: {"alpha": [], "hit_floor": [], "rfe": [], "gmv_vr": [], "gross_leverage": [], "rel_res": []}
        for v in variants
    }

    for _ in range(m_rep):
        X = sample_single_window(rng_eval, n=n, p=p, chol_sigma=chol_sigma, dist_name="t_3.2")
        U, _ = normalize_unit_directions(X)

        S_unc, a_unc, hf_unc, i_unc = rt_pilot_estimator(X, n_eff=n, floor_override=None)
        S_leg, a_leg, hf_leg, i_leg = rt_pilot_estimator(X, n_eff=n, floor_override=legacy_floor)
        S_flo, i_flo = solve_rt_cholesky(U, legacy_floor)
        S_cwh, a_cwh, hf_cwh, i_cwh = rt_cwh_estimator(X, n_eff=n)
        S_cvf, a_cvf, hf_cvf, i_cvf = rt_cv_estimator(X, n_eff=n, criterion="frob_tyler")
        S_cvg, a_cvg, hf_cvg, i_cvg = rt_cv_estimator(X, n_eff=n, criterion="gmv")
        S_bff, i_bff = solve_rt_cholesky(U, alpha_best_fixed_frob)
        S_bfg, i_bfg = solve_rt_cholesky(U, alpha_best_fixed_gmv)

        runs = [
            ("rt_unclipped_pilot", S_unc, a_unc, hf_unc, i_unc),
            ("rt_legacy_clamped_pilot", S_leg, a_leg, hf_leg, i_leg),
            ("rt_floor_only", S_flo, legacy_floor, True, i_flo),
            ("rt_cwh", S_cwh, a_cwh, hf_cwh, i_cwh),
            ("rt_cv_frob", S_cvf, a_cvf, hf_cvf, i_cvf),
            ("rt_cv_gmv", S_cvg, a_cvg, hf_cvg, i_cvg),
            ("rt_best_fixed_frob", S_bff, alpha_best_fixed_frob, False, i_bff),
            ("rt_best_fixed_gmv", S_bfg, alpha_best_fixed_gmv, False, i_bfg),
        ]
        for vkey, mat, aval, hf, inf in runs:
            ev = evaluate_single_estimator(mat, Sigma_true, norm_true_fro, v_star)
            store[vkey]["alpha"].append(aval)
            store[vkey]["hit_floor"].append(1.0 if hf else 0.0)
            store[vkey]["rfe"].append(float(ev["rfe"]))  # type: ignore[arg-type]
            store[vkey]["gmv_vr"].append(float(ev["gmv_vr"]))  # type: ignore[arg-type]
            store[vkey]["gross_leverage"].append(float(ev["gross_leverage"]))  # type: ignore[arg-type]
            store[vkey]["rel_res"].append(float(inf["rel_residual"]))

    summary_variants: dict[str, Any] = {}
    for vkey in variants:
        s = store[vkey]
        summary_variants[vkey] = {
            "alpha": _summarize_array(np.array(s["alpha"], dtype=np.float64)),
            "floor_hit_rate": float(np.mean(s["hit_floor"])),
            "rfe": _summarize_array(np.array(s["rfe"], dtype=np.float64)),
            "gmv_vr": _summarize_array(np.array(s["gmv_vr"], dtype=np.float64)),
            "gross_leverage": _summarize_array(np.array(s["gross_leverage"], dtype=np.float64)),
            "max_rel_residual": float(np.max(s["rel_res"])),
        }

    return {
        "p": p,
        "n": n,
        "p_over_n": p / float(n),
        "replications_M": m_rep,
        "likelihood_threshold_1_minus_n_over_p": 1.0 - n / float(p),
        "legacy_floor_1_minus_n_over_p_plus_002": legacy_floor,
        "vanishing_floor_alpha_min": vanishing_fl,
        "true_alpha_ora_star": alpha_ora_true,
        "independent_cal_best_fixed_frob_alpha": alpha_best_fixed_frob,
        "independent_cal_best_fixed_gmv_alpha": alpha_best_fixed_gmv,
        "variants": summary_variants,
    }


def _compute_population_rt_fixed_point_diagonal(
    diag_S: np.ndarray, alpha: float, seed: int, n_quad: int = 1_500_000
) -> np.ndarray:
    """Compute diagonal population fixed point D = Sigma_RT^*(alpha) in M_p to ~1e-12 residual."""
    p = len(diag_S)
    rng = make_pcg64_rng(seed)
    G = rng.normal(0.0, 1.0, size=(n_quad, p))
    # Antithetic sign-invariant squared unit directions U_sq in R^{n_quad x p}
    G_sq = G * G
    U_sq = G_sq / np.sum(G_sq, axis=1, keepdims=True)

    d = np.ones(p, dtype=np.float64)
    for _ in range(250):
        c = diag_S / d
        denom = U_sq @ c
        mean_weights = np.mean(U_sq / denom[:, None], axis=0)
        t_vec = (1.0 - alpha) * p * diag_S * mean_weights + alpha
        d_next = t_vec * (p / float(np.sum(t_vec)))
        if float(np.linalg.norm(d_next - d)) <= 1e-13:
            d = d_next
            break
        d = d_next
    return np.diag(d)


def _worker_concentration_n(task: dict[str, Any]) -> dict[str, Any]:
    """Worker for fixed-alpha finite-sample concentration scaling E||Sigma_hat - D||_F^2 vs n."""
    seed = int(task["seed"])
    p = int(task["p"])
    n = int(task["n"])
    alpha = float(task["alpha"])
    m_rep = int(task["m_rep"])
    D_star = np.array(task["D_star"], dtype=np.float64)
    Sigma_S = np.array(task["Sigma_S"], dtype=np.float64)

    rng = make_pcg64_rng(seed)
    chol_S = linalg.cholesky(Sigma_S, lower=True)
    sq_errs = np.empty(m_rep, dtype=np.float64)
    max_res = 0.0

    for r in range(m_rep):
        X = sample_single_window(rng, n=n, p=p, chol_sigma=chol_S, dist_name="t_3.2")
        U, _ = normalize_unit_directions(X)
        Sig_hat, inf = solve_rt_cholesky(U, alpha, tol=1e-11, max_iter=250)
        sq_errs[r] = float(np.sum((Sig_hat - D_star) ** 2))
        max_res = max(max_res, float(inf["rel_residual"]))

    summ = _summarize_array(sq_errs)
    return {
        "p": p,
        "n": n,
        "alpha": alpha,
        "replications_M": m_rep,
        "mse_to_pop_fixed_point": summ,
        "n_times_mse": n * summ["mean"],
        "n_times_mse_se": n * summ["se"],
        "max_rel_residual": max_res,
    }


# =============================================================================
# 4. Section 6 Real Public Rolling Out-of-Sample GMV Portfolio Study
# =============================================================================


def load_and_verify_public_datasets() -> dict[str, dict[str, Any]]:
    """Load staged Ken French CSVs and verify SHA-256 digests against manifest_wp03.json."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for key in ("kf49", "kf100"):
        meta = manifest["datasets"][key]
        csv_path = DATA_DIR / meta["subset_csv_file"]
        raw_bytes = csv_path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest().lower()
        if sha != meta["subset_csv_sha256"]:
            raise RuntimeError(f"SHA-256 mismatch on {csv_path.name}: {sha} != {meta['subset_csv_sha256']}")

        rows = list(csv.reader(raw_bytes.decode("utf-8").splitlines()))
        assets = rows[0][1:]
        dates = [r[0] for r in rows[1:]]
        # Convert percent returns (e.g. -3.4100 = -3.41%) to decimal returns (-0.0341)
        rets_dec = np.array([[float(v) / 100.0 for v in r[1:]] for r in rows[1:]], dtype=np.float64)
        out[key] = {
            "meta": meta,
            "assets": assets,
            "dates": dates,
            "returns_dec": rets_dec,
        }
    return out


def studentized_circular_block_bootstrap_var_pvalue(
    r_cand: np.ndarray,
    r_bench: np.ndarray,
    block_len: int = 21,
    n_boot: int = 2000,
    seed: int = 20260399,
) -> dict[str, float]:
    """Ledoit & Wolf (2011) studentized circular block-bootstrap test for H0: Var(r_cand) == Var(r_bench)."""
    T = len(r_cand)
    var_c = float(np.var(r_cand, ddof=1))
    var_b = float(np.var(r_bench, ddof=1))
    delta_hat = var_c - var_b
    if abs(delta_hat) <= 1e-18:
        return {"var_diff_ann_pct2": 0.0, "t_stat_hac": 0.0, "p_value": 1.0}

    def _bartlett_se_1d(psi: np.ndarray) -> float:
        # psi shape (T,) zero-mean influence series
        g0 = float(np.dot(psi, psi)) / T
        s_val = g0
        for lag in range(1, min(block_len, T - 1) + 1):
            w_l = 1.0 - lag / float(block_len + 1)
            gl = float(np.dot(psi[lag:], psi[:-lag])) / T
            s_val += 2.0 * w_l * gl
        return math.sqrt(max(s_val, 1e-24) / T)

    psi_obs = ((r_cand - float(np.mean(r_cand))) ** 2 - var_c) - (
        (r_bench - float(np.mean(r_bench))) ** 2 - var_b
    )
    se_obs = _bartlett_se_1d(psi_obs)
    t_obs = abs(delta_hat) / se_obs

    rng = make_pcg64_rng(seed)
    n_blocks = math.ceil(T / float(block_len))
    offsets = np.arange(block_len, dtype=np.int64)[None, :]
    max_lag = min(block_len, T - 1)
    bartlett_w = np.array(
        [1.0 - lag / float(block_len + 1) for lag in range(1, max_lag + 1)],
        dtype=np.float64,
    )
    n_fft = 1 << (2 * T - 1).bit_length()

    exceed_count = 0
    chunk_size = 250
    for start_b in range(0, n_boot, chunk_size):
        b_cur = min(chunk_size, n_boot - start_b)
        starts = rng.integers(0, T, size=(b_cur, n_blocks))
        idx_mat = ((starts[:, :, None] + offsets[None, :, :]) % T).reshape(
            b_cur, n_blocks * block_len
        )[:, :T]

        rc_s = r_cand[idx_mat]
        rb_s = r_bench[idx_mat]
        mc_s = np.mean(rc_s, axis=1, keepdims=True)
        mb_s = np.mean(rb_s, axis=1, keepdims=True)
        dc_sq = (rc_s - mc_s) ** 2
        db_sq = (rb_s - mb_s) ** 2
        vc_s = np.sum(dc_sq, axis=1) / (T - 1)
        vb_s = np.sum(db_sq, axis=1) / (T - 1)
        delta_s = vc_s - vb_s

        psi_s = (dc_sq - vc_s[:, None]) - (db_sq - vb_s[:, None])
        f_psi = np.fft.rfft(psi_s, n=n_fft, axis=1)
        acov = np.fft.irfft(f_psi * np.conj(f_psi), n=n_fft, axis=1)[:, : max_lag + 1] / T
        s_var = acov[:, 0] + 2.0 * (acov[:, 1:] @ bartlett_w)
        se_s = np.sqrt(np.maximum(s_var, 1e-24) / T)
        t_star = np.abs(delta_s - delta_hat) / se_s
        exceed_count += int(np.sum(t_star >= t_obs))

    p_val = (exceed_count + 1.0) / (n_boot + 1.0)
    # Annualized variance in (%^2): decimal variance * 252 * 100^2
    ann_factor_pct2 = 252.0 * 10000.0
    return {
        "var_diff_ann_pct2": delta_hat * ann_factor_pct2,
        "t_stat_hac": t_obs if delta_hat >= 0 else -t_obs,
        "p_value": p_val,
    }


def _compute_max_drawdown_pct(daily_ret_dec: np.ndarray) -> float:
    """Compute maximum percentage drawdown from compounded wealth path."""
    wealth = np.cumprod(np.maximum(1.0 + daily_ret_dec, 0.0))
    peaks = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    peaks = np.maximum(peaks, 1e-15)
    dd = (peaks - wealth) / peaks
    return 100.0 * float(np.max(dd))


def _apply_multiplicity_adjustments(
    p_map: dict[str, float], alpha: float = 0.05
) -> dict[str, dict[str, float | bool]]:
    """Compute exact Benjamini-Hochberg step-up (q = alpha) and Bonferroni (alpha) adjustments."""
    items = sorted(((k, float(v)) for k, v in p_map.items()), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    if m == 0:
        return {}

    q_vals = [0.0] * m
    running_min = 1.0
    for r0 in range(m - 1, -1, -1):
        rank = r0 + 1
        running_min = min(running_min, (m / float(rank)) * items[r0][1])
        q_vals[r0] = min(1.0, running_min)

    k_star = max(
        (r0 + 1 for r0, (_, pv) in enumerate(items) if pv <= ((r0 + 1) / float(m)) * alpha),
        default=0,
    )
    out: dict[str, dict[str, float | bool]] = {}
    for r0, (k, pv) in enumerate(items):
        p_bonf = min(1.0, m * pv)
        out[k] = {
            "p_bh": q_vals[r0],
            "reject_bh_005": bool((r0 + 1) <= k_star),
            "p_bonf": p_bonf,
            "reject_bonf_005": bool(pv <= alpha / float(m)),
        }
    return out


EMP_EST_KEYS = (
    "ew",
    "sample",
    "lw",
    "oas",
    "lw_nl",
    "sign_lw",
    "reg_t5",
    "rt_cwh",
    "rt_pilot",
    "rt_cv_gmv",
)


def _worker_empirical_window_chunk(task: dict[str, Any]) -> dict[str, Any]:
    """Compute leak-free rolling covariance & GMV target weights for a chunk of rebalance dates."""
    dataset_key = str(task["dataset_key"])
    n_win = int(task["n_win"])
    rel_starts = [int(x) for x in task["rel_starts"]]

    datasets = load_and_verify_public_datasets()
    ds = datasets[dataset_key]
    dates = ds["dates"]
    rets = ds["returns_dec"]
    _, p = rets.shape

    oos_start = next(i for i, d in enumerate(dates) if d >= "2001-01-01")
    n_eff = n_win - 1  # Rolling sample-mean centering consumes 1 degree of freedom
    is_sing_sample = p >= n_win  # rank(S) <= min(p, n - 1) < p whenever p >= n
    ones = np.ones(p, dtype=np.float64)

    n_chunk = len(rel_starts)
    weights_chunk: dict[str, np.ndarray] = {
        k: np.empty((n_chunk, p), dtype=np.float64) for k in EMP_EST_KEYS
    }
    alpha_series: dict[str, list[float]] = {k: [] for k in ("rt_cwh", "rt_pilot", "rt_cv_gmv")}
    max_rt_res: dict[str, float] = {k: 0.0 for k in ("rt_cwh", "rt_pilot", "rt_cv_gmv")}
    nonconv_counts: dict[str, int] = {k: 0 for k in ("rt_cwh", "rt_pilot", "rt_cv_gmv")}

    for c_idx, rel_start in enumerate(rel_starts):
        t_est_end = oos_start + rel_start  # strictly past window [t_est_end - n_win, ..., t_est_end - 1]
        W_raw = rets[t_est_end - n_win : t_est_end, :]
        mean_w = np.mean(W_raw, axis=0, keepdims=True)
        X_c = W_raw - mean_w
        S_hat = (X_c.T @ X_c) / n_eff

        LW_hat = ledoit_wolf_linear(X_c, S_hat, n_eff=n_eff)
        OAS_hat, _ = oas_linear(S_hat, n_eff=n_eff)
        LWNL_hat = ledoit_wolf_nonlinear_2020(S_hat, n_eff=n_eff)
        SignLW_hat = spatial_sign_linear_shrinkage(X_c, n_eff=n_eff, kind="lw")
        RegT5_hat, _ = regularized_student_t5_estimator(X_c, n_eff=n_eff)
        RTCWH_hat, a_cwh, _, inf_cwh = rt_cwh_estimator(X_c, n_eff=n_eff)
        RTPil_hat, a_pil, _, inf_pil = rt_pilot_estimator(X_c, n_eff=n_eff)
        # Leak-free fold-specific training centering inside 5-fold CV, followed by full-window refit
        RTCV_hat, a_cv, _, inf_cv = rt_cv_estimator(
            W_raw, n_eff=n_eff, criterion="gmv", center_within_folds=True
        )

        for rkey, aval, inf in [
            ("rt_cwh", a_cwh, inf_cwh),
            ("rt_pilot", a_pil, inf_pil),
            ("rt_cv_gmv", a_cv, inf_cv),
        ]:
            alpha_series[rkey].append(aval)
            max_rt_res[rkey] = max(max_rt_res[rkey], float(inf["rel_residual"]))
            if inf["nonconverged"]:
                nonconv_counts[rkey] += 1

        weights_chunk["ew"][c_idx] = ones / p
        weights_chunk["sample"][c_idx] = gmv_weights_sample(S_hat, is_singular=is_sing_sample)
        weights_chunk["lw"][c_idx] = gmv_weights_spd(LW_hat)
        weights_chunk["oas"][c_idx] = gmv_weights_spd(OAS_hat)
        weights_chunk["lw_nl"][c_idx] = gmv_weights_spd(LWNL_hat)
        weights_chunk["sign_lw"][c_idx] = gmv_weights_spd(SignLW_hat)
        weights_chunk["reg_t5"][c_idx] = gmv_weights_spd(RegT5_hat)
        weights_chunk["rt_cwh"][c_idx] = gmv_weights_spd(RTCWH_hat)
        weights_chunk["rt_pilot"][c_idx] = gmv_weights_spd(RTPil_hat)
        weights_chunk["rt_cv_gmv"][c_idx] = gmv_weights_spd(RTCV_hat)

    return {
        "regime_id": task["regime_id"],
        "chunk_idx": int(task["chunk_idx"]),
        "weights_chunk": weights_chunk,
        "alpha_series": alpha_series,
        "max_rt_res": max_rt_res,
        "nonconv_counts": nonconv_counts,
    }


def _worker_empirical_finalize(task: dict[str, Any]) -> dict[str, Any]:
    """Run exact daily weight drift, cost accounting, circular block bootstrap & multiplicity."""
    dataset_key = str(task["dataset_key"])
    n_win = int(task["n_win"])
    rebal_h = int(task["rebal_h"])
    boot_seed = int(task["boot_seed"])
    weights_all: dict[str, np.ndarray] = task["weights_all"]
    alpha_series: dict[str, list[float]] = task["alpha_series"]
    max_rt_res: dict[str, float] = task["max_rt_res"]
    nonconv_counts: dict[str, int] = task["nonconv_counts"]
    cost_leg_dec = 0.0010  # 10 bps per leg on |w_new - w_drifted|

    datasets = load_and_verify_public_datasets()
    ds = datasets[dataset_key]
    dates = ds["dates"]
    rets = ds["returns_dec"]
    total_days, p = rets.shape

    oos_start = next(i for i, d in enumerate(dates) if d >= "2001-01-01")
    n_oos = total_days - oos_start
    oos_dates = dates[oos_start:]

    est_keys = list(EMP_EST_KEYS)
    n_eff = n_win - 1
    is_sing_sample = p >= n_win

    gross_rets: dict[str, np.ndarray] = {k: np.zeros(n_oos, dtype=np.float64) for k in est_keys}
    net_rets: dict[str, np.ndarray] = {k: np.zeros(n_oos, dtype=np.float64) for k in est_keys}
    lev_series: dict[str, list[float]] = {k: [] for k in est_keys}
    maxw_series: dict[str, list[float]] = {k: [] for k in est_keys}
    to1w_series: dict[str, list[float]] = {k: [] for k in est_keys}
    wipeout_counts: dict[str, int] = {k: 0 for k in est_keys}
    drifted_w: dict[str, np.ndarray | None] = {k: None for k in est_keys}

    rebal_offsets = list(range(0, n_oos, rebal_h))
    for r_idx, rel_start in enumerate(rebal_offsets):
        rel_end = min(rel_start + rebal_h, n_oos)
        for ekey in est_keys:
            w_new = weights_all[ekey][r_idx]
            lev_series[ekey].append(float(np.sum(np.abs(w_new))))
            maxw_series[ekey].append(float(np.max(np.abs(w_new))))

            w_prev = drifted_w[ekey]
            if w_prev is None:
                l1_trade = 0.0  # Initial portfolio formation prior to day 1; exclude from ongoing turnover
                cost_today = 0.0
            else:
                l1_trade = float(np.sum(np.abs(w_new - w_prev)))
                to1w_series[ekey].append(0.5 * l1_trade)
                cost_today = cost_leg_dec * l1_trade

            w_cur = w_new.copy()
            for s_rel in range(rel_start, rel_end):
                r_day = rets[oos_start + s_rel, :]
                rp_gross = float(np.dot(w_cur, r_day))
                c_deduct = cost_today if s_rel == rel_start else 0.0
                rp_net = rp_gross - c_deduct

                gross_rets[ekey][s_rel] = rp_gross
                net_rets[ekey][s_rel] = rp_net

                denom_drift = 1.0 + rp_gross
                if denom_drift <= 1e-4:
                    wipeout_counts[ekey] += 1
                    w_cur = w_new.copy()
                else:
                    w_cur = (w_cur * (1.0 + r_day)) / denom_drift

            drifted_w[ekey] = w_cur

    # Subperiod masks: 2008-2009 GFC and 2020 COVID shock
    gfc_mask = np.array(["2008-01-01" <= d <= "2009-12-31" for d in oos_dates], dtype=bool)
    covid_mask = np.array(["2020-01-01" <= d <= "2020-12-31" for d in oos_dates], dtype=bool)

    lw_gross = gross_rets["lw"]
    est_summaries: dict[str, Any] = {}
    raw_p_within: dict[str, float] = {}
    for idx_e, ekey in enumerate(est_keys):
        rg = gross_rets[ekey]
        rn = net_rets[ekey]

        ann_vol_pct = float(np.std(rg, ddof=1)) * math.sqrt(252.0) * 100.0
        ann_var_pct2 = (float(np.var(rg, ddof=1))) * 252.0 * 10000.0
        ann_net_vol_pct = float(np.std(rn, ddof=1)) * math.sqrt(252.0) * 100.0
        ann_mean_gross_pct = float(np.mean(rg)) * 252.0 * 100.0
        ann_mean_net_pct = float(np.mean(rn)) * 252.0 * 100.0

        sharpe_gross = ann_mean_gross_pct / max(ann_vol_pct, 1e-12)
        sharpe_net = ann_mean_net_pct / max(ann_net_vol_pct, 1e-12)

        gfc_vol_pct = float(np.std(rg[gfc_mask], ddof=1)) * math.sqrt(252.0) * 100.0
        covid_vol_pct = float(np.std(rg[covid_mask], ddof=1)) * math.sqrt(252.0) * 100.0

        mdd_gross_pct = _compute_max_drawdown_pct(rg)
        mdd_net_pct = _compute_max_drawdown_pct(rn)

        if ekey == "lw":
            boot_res: dict[str, Any] = {"var_diff_ann_pct2": 0.0, "t_stat_hac": 0.0, "p_value": 1.0}
        else:
            boot_res = dict(
                studentized_circular_block_bootstrap_var_pvalue(
                    rg, lw_gross, block_len=21, n_boot=2000, seed=boot_seed + 97 * idx_e
                )
            )
            raw_p_within[ekey] = float(boot_res["p_value"])

        entry: dict[str, Any] = {
            "ann_vol_pct": ann_vol_pct,
            "ann_var_pct2": ann_var_pct2,
            "ann_net_vol_pct": ann_net_vol_pct,
            "ann_mean_gross_pct": ann_mean_gross_pct,
            "ann_mean_net_10bps_pct": ann_mean_net_pct,
            "sharpe_gross": sharpe_gross,
            "sharpe_net_10bps": sharpe_net,
            "mean_gross_leverage": float(np.mean(lev_series[ekey])),
            "mean_one_way_turnover_pct": 100.0 * float(np.mean(to1w_series[ekey])),
            "mean_max_abs_weight": float(np.mean(maxw_series[ekey])),
            "max_drawdown_gross_pct": mdd_gross_pct,
            "max_drawdown_net_10bps_pct": mdd_net_pct,
            "gfc_2008_2009_vol_pct": gfc_vol_pct,
            "covid_2020_vol_pct": covid_vol_pct,
            "wipeout_days_count": wipeout_counts[ekey],
            "block_bootstrap_vs_lw": boot_res,
        }
        if ekey in alpha_series:
            entry["mean_alpha"] = float(np.mean(alpha_series[ekey]))
            entry["iqr_alpha"] = float(
                np.percentile(alpha_series[ekey], 75.0) - np.percentile(alpha_series[ekey], 25.0)
            )
            entry["max_rel_residual"] = max_rt_res[ekey]
            entry["nonconverged_rebalances"] = nonconv_counts[ekey]
        est_summaries[ekey] = entry

    within_mult = _apply_multiplicity_adjustments(raw_p_within, alpha=0.05)
    bh_within_survivors: list[str] = []
    bonf_within_survivors: list[str] = []
    bh_within_lower_var: list[str] = []
    bonf_within_lower_var: list[str] = []
    for ekey, m_info in within_mult.items():
        b_dict = est_summaries[ekey]["block_bootstrap_vs_lw"]
        b_dict["p_bh_within_regime"] = float(m_info["p_bh"])
        b_dict["reject_bh_005_within_regime"] = bool(m_info["reject_bh_005"])
        b_dict["p_bonf_within_regime"] = float(m_info["p_bonf"])
        b_dict["reject_bonf_005_within_regime"] = bool(m_info["reject_bonf_005"])
        is_lower = float(b_dict["var_diff_ann_pct2"]) < 0.0
        if m_info["reject_bh_005"]:
            bh_within_survivors.append(ekey)
            if is_lower:
                bh_within_lower_var.append(ekey)
        if m_info["reject_bonf_005"]:
            bonf_within_survivors.append(ekey)
            if is_lower:
                bonf_within_lower_var.append(ekey)

    return {
        "regime_id": task["regime_id"],
        "dataset_key": dataset_key,
        "p": p,
        "n": n_win,
        "n_eff_centered": n_eff,
        "p_over_n": p / float(n_win),
        "p_over_n_eff": p / float(n_eff),
        "sample_rank_max": min(p, n_eff),
        "is_singular_sample": is_sing_sample,
        "rebalance_horizon_days": rebal_h,
        "n_rebalances": len(rebal_offsets),
        "oos_start_date": oos_dates[0],
        "oos_end_date": oos_dates[-1],
        "n_oos_days": n_oos,
        "n_gfc_days": int(np.sum(gfc_mask)),
        "n_covid_days": int(np.sum(covid_mask)),
        "one_way_cost_bps_per_leg": 10.0,
        "rt_cv_fold_training_centering": True,
        "multiplicity_within_regime_m9": {
            "m_contrasts": len(raw_p_within),
            "raw_p_le_005_count": sum(1 for pv in raw_p_within.values() if pv <= 0.05),
            "bh_q005_rejections_count": len(bh_within_survivors),
            "bh_q005_rejections": bh_within_survivors,
            "bh_q005_lower_var_survivors": bh_within_lower_var,
            "bonferroni_005_rejections_count": len(bonf_within_survivors),
            "bonferroni_005_rejections": bonf_within_survivors,
            "bonferroni_005_lower_var_survivors": bonf_within_lower_var,
        },
        "estimators": est_summaries,
    }


def _worker_empirical_regime(task: dict[str, Any]) -> dict[str, Any]:
    """Single-call wrapper executing window estimation + finalization for one regime."""
    datasets = load_and_verify_public_datasets()
    ds = datasets[str(task["dataset_key"])]
    oos_start = next(i for i, d in enumerate(ds["dates"]) if d >= "2001-01-01")
    n_oos = len(ds["dates"]) - oos_start
    rel_starts = list(range(0, n_oos, int(task["rebal_h"])))
    chunk_out = _worker_empirical_window_chunk(
        {
            "regime_id": task["regime_id"],
            "dataset_key": task["dataset_key"],
            "n_win": task["n_win"],
            "chunk_idx": 0,
            "rel_starts": rel_starts,
        }
    )
    return _worker_empirical_finalize(
        {
            "regime_id": task["regime_id"],
            "dataset_key": task["dataset_key"],
            "n_win": task["n_win"],
            "rebal_h": task["rebal_h"],
            "boot_seed": task["boot_seed"],
            "weights_all": chunk_out["weights_chunk"],
            "alpha_series": chunk_out["alpha_series"],
            "max_rt_res": chunk_out["max_rt_res"],
            "nonconv_counts": chunk_out["nonconv_counts"],
        }
    )


# =============================================================================
# 5. Sequential Diagnostic Experiments (Coercivity Separation & Figure 2)
# =============================================================================


def run_coercivity_separation_diagnostic(seed: int) -> dict[str, Any]:
    """Compare unnormalized penalized likelihood vs trace-normalized Phi_alpha at p=150, n=100."""
    p, n, m_rep = 150, 100, 100
    rng = make_pcg64_rng(seed)
    Sigma_true = build_factor_toeplitz_covariance(p)
    chol_sigma = linalg.cholesky(Sigma_true, lower=True)
    eye_p = np.eye(p, dtype=np.float64)

    alphas_test = [0.10, 0.20, 0.30, 1.0 / 3.0, 0.36, 0.45, 0.60]
    pl_conds: dict[float, list[float]] = {a: [] for a in alphas_test}
    pl_traces: dict[float, list[float]] = {a: [] for a in alphas_test}
    rt_conds: dict[float, list[float]] = {a: [] for a in alphas_test}
    rt_max_res: dict[float, float] = {a: 0.0 for a in alphas_test}
    sample_ranks: list[int] = []
    tyler1_ranks: list[int] = []

    for _ in range(m_rep):
        X = sample_single_window(rng, n=n, p=p, chol_sigma=chol_sigma, dist_name="t_3.2")
        S_hat = (X.T @ X) / n
        sample_ranks.append(int(np.linalg.matrix_rank(S_hat, tol=1e-9)))
        U, _ = normalize_unit_directions(X)
        M1 = (p / n) * (U.T @ U)
        tyler1_ranks.append(int(np.linalg.matrix_rank(M1, tol=1e-9)))

        for a_val in alphas_test:
            # 1. Unnormalized fixed-scale penalized-likelihood iteration (tau = 1, 60 steps)
            Sig_pl = eye_p.copy()
            for _ in range(60):
                eig_v, eig_u = np.linalg.eigh(Sig_pl)
                eig_v = np.maximum(eig_v, 1e-15)
                V_pl = (eig_u.T @ U.T) / np.sqrt(eig_v)[:, None]
                quad_pl = np.maximum(np.sum(V_pl * V_pl, axis=0), 1e-18)
                W_pl = U / np.sqrt(quad_pl)[:, None]
                G_pl = (p / n) * (W_pl.T @ W_pl)
                Sig_pl = 0.5 * ((1.0 - a_val) * G_pl + (1.0 - a_val) * G_pl.T) + a_val * eye_p
            e_pl = np.linalg.eigvalsh(Sig_pl)
            pl_traces[a_val].append(float(np.sum(e_pl)))
            pl_conds[a_val].append(float(e_pl[-1] / max(float(e_pl[0]), 1e-18)))

            # 2. Trace-normalized eigen-ray operator Phi_alpha (unique SPD fixed point for all alpha in (0, 1])
            Sig_rt, inf_rt = solve_rt_cholesky(U, a_val)
            e_rt = np.linalg.eigvalsh(Sig_rt)
            rt_conds[a_val].append(float(e_rt[-1] / e_rt[0]))
            rt_max_res[a_val] = max(rt_max_res[a_val], float(inf_rt["rel_residual"]))

    sweep_rows: list[dict[str, Any]] = []
    for a_val in alphas_test:
        th_rt_env = p * (1.0 + (1.0 - a_val) * (p - 1.0)) / a_val
        sweep_rows.append(
            {
                "alpha": a_val,
                "above_pl_coercivity_threshold": bool(a_val > 1.0 - n / float(p) + 1e-12),
                "penalized_likelihood_60step_mean_trace": float(np.mean(pl_traces[a_val])),
                "penalized_likelihood_60step_mean_cond": float(np.mean(pl_conds[a_val])),
                "normalized_rt_mean_cond": float(np.mean(rt_conds[a_val])),
                "normalized_rt_cond_envelope_eq13": th_rt_env,
                "normalized_rt_max_rel_residual": rt_max_res[a_val],
            }
        )

    return {
        "p": p,
        "n": n,
        "replications_M": m_rep,
        "pl_coercivity_threshold": 1.0 - n / float(p),
        "sample_cov_rank_mean": float(np.mean(sample_ranks)),
        "unregularized_tyler_step1_rank_mean": float(np.mean(tyler1_ranks)),
        "sweep": sweep_rows,
    }


def run_figure2_convergence_and_surrogate_gap(seed: int) -> dict[str, Any]:
    """Generate Figure 2(a) convergence trajectories and Figure 2(b) surrogate vs fixed-point risk."""
    rng = make_pcg64_rng(seed)

    # Figure 2(a): Fixed-point iteration convergence relative to 1e-14 Cholesky reference
    p_c, n_c, m_c, k_max = 50, 120, 100, 35
    Sigma_c = build_factor_toeplitz_covariance(p_c)
    chol_c = linalg.cholesky(Sigma_c, lower=True)
    alphas_c = [0.10, 0.25, 0.45, 0.70]
    eye_c = np.eye(p_c, dtype=np.float64)

    samples_U = [
        normalize_unit_directions(
            sample_single_window(rng, n=n_c, p=p_c, chol_sigma=chol_c, dist_name="t_3.2")
        )[0]
        for _ in range(m_c)
    ]

    trajectories: dict[str, list[dict[str, Any]]] = {}
    crossing_k_1e10: dict[str, int | None] = {}
    for a_val in alphas_c:
        refs = [
            solve_rt_cholesky(U_i, a_val, tol=1e-14, max_iter=500)[0]
            for U_i in samples_U
        ]
        sigs = [eye_c.copy() for _ in range(m_c)]
        traj_a: list[dict[str, Any]] = []
        first_cross: int | None = None
        for k_step in range(1, k_max + 1):
            errs_log10: list[float] = []
            for idx_s, U_i in enumerate(samples_U):
                L_i = linalg.cholesky(sigs[idx_s], lower=True, check_finite=False)
                V_i = linalg.solve_triangular(L_i, U_i.T, lower=True, check_finite=False)
                quad_i = np.sum(V_i * V_i, axis=0)
                W_i = U_i / np.sqrt(quad_i)[:, None]
                G_i = (p_c / n_c) * (W_i.T @ W_i)
                T_i = 0.5 * ((1.0 - a_val) * (G_i + G_i.T)) + a_val * eye_c
                sigs[idx_s] = T_i * (p_c / float(np.trace(T_i)))
                err_f = float(np.linalg.norm(sigs[idx_s] - refs[idx_s], ord="fro"))
                errs_log10.append(math.log10(max(err_f, 1e-16)))
            mean_l10 = float(np.mean(errs_log10))
            if first_cross is None and mean_l10 <= -10.0:
                first_cross = k_step
            traj_a.append({"k": k_step, "mean_log10_fro_err": mean_l10})
        key_a = f"{a_val:.2f}"
        trajectories[key_a] = traj_a
        crossing_k_1e10[key_a] = first_cross

    # Figure 2(b): Surrogate R_ora(alpha) vs actual fixed-point risk R_RT(alpha)
    p_r, n_r, m_r = 50, 120, 300
    rho_toep = 0.55
    Sigma_r = build_autoregressive_toeplitz_covariance(p_r, rho=rho_toep)
    chol_r = linalg.cholesky(Sigma_r, lower=True)
    tr_sr2 = float(np.sum(Sigma_r * Sigma_r))
    v_ora = (p_r**3 + (p_r - 2.0) * tr_sr2) / (n_r * (p_r + 2.0))
    b_sr2 = tr_sr2 - p_r
    alpha_ora_star = v_ora / (v_ora + b_sr2)

    samples_Xr = [
        sample_single_window(rng, n=n_r, p=p_r, chol_sigma=chol_r, dist_name="t_3.2")
        for _ in range(m_r)
    ]
    samples_Ur = [normalize_unit_directions(Xr)[0] for Xr in samples_Xr]

    pilot_alphas: list[float] = []
    pilot_mses: list[float] = []
    cwh_alphas: list[float] = []
    cwh_mses: list[float] = []
    ora_eval_mses: list[float] = []

    for Xr, Ur in zip(samples_Xr, samples_Ur):
        S_pil, a_pil, _, _ = rt_pilot_estimator(Xr, n_eff=n_r)
        pilot_alphas.append(a_pil)
        pilot_mses.append(float(np.sum((S_pil - Sigma_r) ** 2)))

        S_cwh, a_cwh, _, _ = rt_cwh_estimator(Xr, n_eff=n_r)
        cwh_alphas.append(a_cwh)
        cwh_mses.append(float(np.sum((S_cwh - Sigma_r) ** 2)))

        S_at_ora, _ = solve_rt_cholesky(Ur, alpha_ora_star)
        ora_eval_mses.append(float(np.sum((S_at_ora - Sigma_r) ** 2)))

    alpha_grid = [round(0.05 * i, 2) for i in range(1, 20)]
    curve_pts: list[dict[str, float]] = []
    for a_g in alpha_grid:
        mses_g = [
            float(np.sum((solve_rt_cholesky(Ur, a_g)[0] - Sigma_r) ** 2))
            for Ur in samples_Ur
        ]
        s_g = _summarize_array(np.array(mses_g, dtype=np.float64))
        ora_g = ((1.0 - a_g) ** 2) * v_ora + (a_g**2) * b_sr2
        curve_pts.append(
            {
                "alpha": a_g,
                "empirical_rt_mse": s_g["mean"],
                "empirical_rt_mse_se": s_g["se"],
                "oracle_surrogate_mse": ora_g,
            }
        )

    best_grid_pt = min(curve_pts, key=lambda d: d["empirical_rt_mse"])
    pilot_mse_summ = _summarize_array(np.array(pilot_mses, dtype=np.float64))
    excess_pct = (
        100.0
        * (pilot_mse_summ["mean"] - best_grid_pt["empirical_rt_mse"])
        / best_grid_pt["empirical_rt_mse"]
    )

    return {
        "figure2a_convergence": {
            "p": p_c,
            "n": n_c,
            "replications_M": m_c,
            "reference_tol": 1e-14,
            "alphas": alphas_c,
            "first_iteration_below_1e_minus_10": crossing_k_1e10,
            "trajectories": trajectories,
        },
        "figure2b_surrogate_vs_fixed_point": {
            "p": p_r,
            "n": n_r,
            "toeplitz_rho": rho_toep,
            "replications_M": m_r,
            "alpha_ora_star": alpha_ora_star,
            "rt_mse_at_alpha_ora_star": _summarize_array(np.array(ora_eval_mses, dtype=np.float64)),
            "best_grid_alpha_rt_star": best_grid_pt["alpha"],
            "best_grid_rt_mse": best_grid_pt["empirical_rt_mse"],
            "pilot_alpha_mean": float(np.mean(pilot_alphas)),
            "pilot_rt_mse": pilot_mse_summ,
            "pilot_excess_over_best_grid_pct": excess_pct,
            "cwh_alpha_mean": float(np.mean(cwh_alphas)),
            "cwh_rt_mse": _summarize_array(np.array(cwh_mses, dtype=np.float64)),
            "curve": curve_pts,
        },
    }


# =============================================================================
# 6. Auto-Generation of LaTeX Tables (`tables_wp03.tex`) & Figures (`figures_wp03.tex`)
# =============================================================================


def _fmt_ms(stat: dict[str, Any], d_mean: int = 3, d_se: int = 3) -> str:
    """Format mean (SE) compactly for booktabs tables."""
    return f"{stat['mean']:.{d_mean}f} ({stat['se']:.{d_se}f})"


def _fmt_cond(cond_stat: dict[str, Any] | None) -> str:
    if cond_stat is None:
        return "$\\infty$"
    m = cond_stat["mean"]
    if m >= 1000.0:
        return f"{m:.0f}"
    return f"{m:.1f}"


def build_latex_tables(res: dict[str, Any]) -> str:
    """Build macro-organized LaTeX booktabs tables with 100% parity to results_wp03.json."""
    lines: list[str] = [
        "% Auto-generated by simulate_wp03.py from results_wp03.json -- DO NOT EDIT MANUALLY",
        "",
    ]

    # -------------------------------------------------------------------------
    # Macro 1: \WPThreeRenderMCTables (Tables 2, 3, 4, 5 placed in Section 5)
    # -------------------------------------------------------------------------
    lines.append("\\newcommand{\\WPThreeRenderMCTables}{%")

    # --- Table 2: Proposition 2.1 Tail-Index Sweep & Exogenous-GARCH Lag Verification ---
    p1 = res["exp1_kurtosis_and_garch"]
    lines.extend(
        [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Verification of Proposition~\\ref{prop:breakdown}: Sample Frobenius Risk Breakdown Across Tail Index $\\nu$ and Finite-Fourth-Moment Exogenous-GARCH(1,1) Lag Amplification ($p = 20$, $n = 250$, $M = 1{,}000$ Replications)}",
            "\\label{tab:wp03_prop1}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{2.6pt}",
            "\\begin{tabular}{lcccccc}",
            "\\toprule",
            "\\multicolumn{7}{l}{\\textbf{Panel A: i.i.d.\\ Multivariate Student-$t_\\nu$ Tail-Index Sweep ($\\sigma_t \\equiv 1$; Finite MC Variance Requires $\\nu > 8$)}}\\\\",
            "\\midrule",
            "Tail Index $\\nu$ & $\\kappa_\\nu$ & Theory MSE & Sample Mean (SE) & Sample Med.\\ [IQR] & Gap & RT-Pilot (SE) \\\\",
            "\\midrule",
        ]
    )
    for row in p1["tail_table_rows"]:
        nu_disp = "$\\infty$ (Gaussian)" if row["label"] == "inf" else f"{row['nu_val']:.1f}"
        kap_disp = "$\\infty$" if row["theory_infinite"] else f"{row['kappa_nu']:.2f}"
        th_disp = "$\\infty$" if row["theory_infinite"] else f"{row['theory_sample_mse']:.2f}"
        gap_disp = "---" if row["theory_infinite"] else f"{row['rel_diff_pct']:+.1f}\\%"
        sm = row["sample_mse"]
        rtm = row["rt_pilot_mse"]
        se_disp = f"{sm['mean']:.2f} ({sm['se']:.2f})"
        med_iqr = f"{sm['median']:.2f} [{sm['iqr']:.2f}]"
        rt_disp = f"{rtm['mean']:.2f} ({rtm['se']:.2f})"
        lines.append(
            f"{nu_disp} & {kap_disp} & {th_disp} & {se_disp} & {med_iqr} & {gap_disp} & {rt_disp} \\\\"
        )

    lines.extend(
        [
            "\\midrule",
            "\\multicolumn{7}{l}{\\textbf{Panel B: Exogenous-GARCH(1,1) Common Volatility Scale ($\\omega=0.08, a=0.22, b=0.70;\\ \\gamma_\\sigma = 192/71 \\approx 2.704$)}}\\\\",
            "\\midrule",
            "Innovation Regime & i.i.d.\\ MSE & No-Lag $\\gamma_\\sigma\\kappa_\\nu$ & Full Eq.~\\eqref{eq:garch_fro_risk} & Sample Mean (SE) & Eq.~\\eqref{eq:garch_fro_risk} Gap & RT-Pilot (SE) \\\\",
            "\\midrule",
        ]
    )
    for grow in p1["garch_lag_validation_rows"]:
        sm = grow["sample_mse"]
        rtm = grow["rt_pilot_mse"]
        lines.append(
            f"{grow['display_name']} & {grow['theory_iid_mse']:.2f} & {grow['theory_diag_only_mse']:.2f} & "
            f"{grow['theory_full_eq7_mse']:.2f} & {sm['mean']:.2f} ({sm['se']:.2f}) & "
            f"{grow['rel_diff_vs_full_pct']:+.1f}\\% & {rtm['mean']:.2f} ({rtm['se']:.2f}) \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\multicolumn{7}{p{0.94\\textwidth}}{\\scriptsize \\emph{Notes:} For $\\nu \\in (4, 8]$, population Frobenius MSE $\\mathbb{E}[\\|\\hat{S}_n - \\Sigma\\|_F^2]$ is finite while $\\Var(\\|\\hat{S}_n - \\Sigma\\|_F^2) = \\infty$, producing strong right-skewness and downward finite-$M$ sample-mean discrepancy at $\\nu = 4.2$ ($-50\\%$ class effect). For $\\nu \\le 4$, population MSE is $+\\infty$ and finite-$M$ means represent sample realizations only. Panel~B uses a $500$-step volatility burn-in ($0.9432^{500} < 2\\times 10^{-13}$); at $(a, b) = (0.22, 0.70)$, $\\mathbb{E}[(a\\eta^2 + b)^2] = 0.9432 < 1$ yields finite fourth moment $\\gamma_\\sigma = 192/71$, whereas $\\mathbb{E}[(a\\eta^2 + b)^4] = 1.6620 > 1$ yields $\\mathbb{E}[\\sigma_t^8] = \\infty$ and heavy-tailed finite-$M$ sample-MSE dispersion.}\\\\",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )

    # --- Table 3: Comprehensive 11-Estimator Benchmark Across Nonsingular & Singular Panels ---
    est_order_mc = [
        ("ew", "Equal Weight ($1/p$)"),
        ("sample", "Sample / $\\hat{S}_n^+$"),
        ("lw", "Linear LW (2004)"),
        ("oas", "OAS (2010)"),
        ("lw_nl", "LW-NL (2020)"),
        ("sign_lw", "Spatial-Sign LW"),
        ("sign_oas", "Spatial-Sign OAS"),
        ("reg_t5", "Reg.\\ Student-$t_5$"),
        ("rt_cwh", "RT-CWH (2011)"),
        ("rt_pilot", "RT-Pilot (Unclipped)"),
        ("rt_cv_gmv", "RT-CV-GMV (5-Fold)"),
    ]
    mc_cells = res["exp2_mc_cells_by_key"]
    selected_t3 = [
        ("t_3.2", 20, 250, "$t_{3.2}$ $(20,250)$"),
        ("t_3.2", 50, 120, "$t_{3.2}$ $(50,120)$"),
        ("t_3.2", 100, 120, "$t_{3.2}$ $(100,120)$"),
        ("t_3.2", 120, 100, "$t_{3.2}$ $(120,100)$"),
        ("t_3.2", 150, 100, "$t_{3.2}$ $(150,100)$"),
        ("exo_garch_t4", 120, 100, "GARCH-$t_4$ $(120,100)$"),
        ("exo_garch_t4", 150, 100, "GARCH-$t_4$ $(150,100)$"),
    ]

    lines.extend(
        [
            "\\begin{table}[p]",
            "\\centering",
            "\\caption{Monte Carlo Scatter Accuracy, Conditioning, GMV Variance Ratio, and Gross Leverage Across Nonsingular ($p < n$) and Singular ($p > n$) Regimes ($M = 300$ Replications; Monte Carlo SEs in Parentheses)}",
            "\\label{tab:wp03_grid}",
            "\\fontsize{6.6pt}{7.7pt}\\selectfont",
            "\\setlength{\\tabcolsep}{3.4pt}",
            "\\renewcommand{\\arraystretch}{0.86}",
            "\\begin{tabular}{llccccc}",
            "\\toprule",
            "Regime $(p, n)$ & Estimator & Rel.\\ Fro.\\ Error & Cond.\\ $\\kappa(\\hat{\\Sigma})$ & OOS GMV VR & Gross Lev.\\ $\\|\\hat{w}\\|_1$ & Mean $\\hat{\\alpha}$ \\\\",
            "\\midrule",
        ]
    )
    for c_idx, (dname, p_v, n_v, disp_reg) in enumerate(selected_t3):
        cell = mc_cells[f"{dname}_p{p_v}_n{n_v}"]
        for e_idx, (ekey, elabel) in enumerate(est_order_mc):
            em = cell["estimators"][ekey]
            reg_col = disp_reg if e_idx == 0 else ""
            a_col = (
                f"{em['shrinkage_and_solver']['alpha']['mean']:.3f}"
                if "shrinkage_and_solver" in em
                else "---"
            )
            lines.append(
                f"{reg_col} & {elabel} & {_fmt_ms(em['rfe'], 3, 3)} & {_fmt_cond(em['cond'])} & "
                f"{_fmt_ms(em['gmv_vr'], 3, 3)} & {_fmt_ms(em['gross_leverage'], 2, 2)} & {a_col} \\\\"
            )
        if c_idx < len(selected_t3) - 1:
            lines.append("\\midrule")
    lines.extend(
        [
            "\\bottomrule",
            "\\multicolumn{7}{p{0.94\\textwidth}}{\\scriptsize \\emph{Notes:} Ground-truth $\\Sigma \\in \\mathcal{M}_p$ uses Gram--Schmidt orthonormalized three-factor loadings plus heteroskedastic Toeplitz residuals. For $p > n$, $\\hat{S}_n$ has rank $n < p$ ($\\kappa = \\infty$) and $\\hat{S}_n^+$ denotes the range-restricted Moore--Penrose allocation ($10^{-8}\\lambda_{\\max}$ spectral cutoff). All SPD GMV weights are solved by exact Cholesky factorization with zero artificial ridge.}\\\\",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )

    # --- Table 4: Distributional Invariance Sweep at p = 50, n = 120 ---
    dist_rows = [
        ("gaussian", "Gaussian ($\\nu=\\infty$)"),
        ("t_5.0", "Student-$t_5$ ($\\kappa_5=9$)"),
        ("t_3.2", "Student-$t_{3.2}$ ($\\kappa=\\infty$)"),
        ("exo_garch_t4", "Exo-GARCH-$t_4$"),
    ]
    est_sub_dist = [
        ("sample", "Sample Covariance"),
        ("lw", "Linear LW (2004)"),
        ("oas", "OAS (2010)"),
        ("lw_nl", "LW-NL (2020)"),
        ("sign_lw", "Spatial-Sign LW"),
        ("reg_t5", "Reg.\\ Student-$t_5$"),
        ("rt_cwh", "RT-CWH (2011)"),
        ("rt_pilot", "RT-Pilot (Unclipped)"),
        ("rt_cv_gmv", "RT-CV-GMV (5-Fold)"),
    ]
    lines.extend(
        [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Distributional Robustness Across Innovation Regimes at $(p = 50, n = 120)$ ($p/n = 0.417$, $M = 300$ Replications; Monte Carlo SEs in Parentheses)}",
            "\\label{tab:wp03_distributions}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{4.2pt}",
            "\\renewcommand{\\arraystretch}{0.94}",
            "\\begin{tabular}{llcccc}",
            "\\toprule",
            "Innovation Process & Estimator & Rel.\\ Fro.\\ Error & Cond.\\ $\\kappa(\\hat{\\Sigma})$ & OOS GMV VR & Gross Lev.\\ $\\|\\hat{w}\\|_1$ \\\\",
            "\\midrule",
        ]
    )
    for d_idx, (dkey, ddisp) in enumerate(dist_rows):
        cell = mc_cells[f"{dkey}_p50_n120"]
        for e_idx, (ekey, elabel) in enumerate(est_sub_dist):
            em = cell["estimators"][ekey]
            c1 = ddisp if e_idx == 0 else ""
            lines.append(
                f"{c1} & {elabel} & {_fmt_ms(em['rfe'], 3, 3)} & {_fmt_cond(em['cond'])} & "
                f"{_fmt_ms(em['gmv_vr'], 3, 3)} & {_fmt_ms(em['gross_leverage'], 2, 2)} \\\\"
            )
        if d_idx < len(dist_rows) - 1:
            lines.append("\\midrule")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )

    # --- Table 5: Matched-Sample Singular Floor Ablation & Fixed-Alpha O(1/n) Concentration Scaling ---
    abl_list = res["exp3_singular_ablation"]
    conc_list = res["exp4_concentration_scaling"]["rows"]
    abl_labels = [
        ("rt_unclipped_pilot", "RT-Pilot (Vanishing Floor $\\alpha_{\\min}(n)$)"),
        ("rt_legacy_clamped_pilot", "RT-Pilot + Legacy Floor $(1{-}n/p){+}0.02$"),
        ("rt_floor_only", "Deterministic Legacy Floor Only"),
        ("rt_cwh", "RT-CWH (2011) Spatial-Sign Plug-In"),
        ("rt_cv_frob", "RT-CV-Tyler (5-Fold Geodesic Likelihood)"),
        ("rt_cv_gmv", "RT-CV-GMV (5-Fold OOF Portfolio Var.)"),
        ("rt_best_fixed_frob", "Indep.-Sample Best Fixed $\\alpha$ (Frob.)"),
        ("rt_best_fixed_gmv", "Indep.-Sample Best Fixed $\\alpha$ (GMV)"),
    ]
    a_ora_min = min(float(a["true_alpha_ora_star"]) for a in abl_list)
    a_ora_max = max(float(a["true_alpha_ora_star"]) for a in abl_list)
    lines.extend(
        [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Matched-Sample Singular Shrinkage-Floor Ablation ($t_{3.2}$, $M = 300$) and Fixed-$\\alpha$ Finite-Sample $\\mathcal{O}(1/n)$ Concentration Scaling ($p = 20, \\kappa(\\Sigma_S) = 4.0, t_{3.2}, M = 400$)}",
            "\\label{tab:wp03_singular_ablation}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{3.0pt}",
            "\\renewcommand{\\arraystretch}{0.93}",
            "\\begin{tabular}{llccccc}",
            "\\toprule",
            f"\\multicolumn{{7}}{{l}}{{\\textbf{{Panel A: Matched-Sample Singular Calibration \\& Floor Ablation ($n = 100$; True $\\alpha_{{\\mathrm{{ora}}}}^\\star = {a_ora_min:.3f}$--${a_ora_max:.3f}$) }}}}\\\\",
            "\\midrule",
            "Panel & Calibration Rule & Mean $\\hat{\\alpha}$ [IQR] & Floor Hit & Rel.\\ Fro.\\ Error & OOS GMV VR & $\\|\\hat{w}\\|_1$ \\\\",
            "\\midrule",
        ]
    )
    for a_idx, abl in enumerate(abl_list):
        p_lbl = f"$({abl['p']}, {abl['n']})$"
        for v_idx, (vkey, vdisp) in enumerate(abl_labels):
            vm = abl["variants"][vkey]
            c1 = p_lbl if v_idx == 0 else ""
            al = vm["alpha"]
            a_str = f"{al['mean']:.3f} [{al['iqr']:.3f}]"
            fh_str = f"{100.0 * vm['floor_hit_rate']:.0f}\\%"
            lines.append(
                f"{c1} & {vdisp} & {a_str} & {fh_str} & {_fmt_ms(vm['rfe'], 3, 3)} & "
                f"{_fmt_ms(vm['gmv_vr'], 3, 3)} & {vm['gross_leverage']['mean']:.2f} \\\\"
            )
        if a_idx < len(abl_list) - 1:
            lines.append("\\midrule")

    slopes = res["exp4_concentration_scaling"]["log_log_slopes"]
    lines.extend(
        [
            "\\midrule",
            f"\\multicolumn{{7}}{{l}}{{\\textbf{{Panel B: Fixed-$\\alpha$ Concentration Scaling (OLS Log--Log Slopes: ${slopes['0.20']:.3f}$ at $\\alpha=0.20$; ${slopes['0.40']:.3f}$ at $\\alpha=0.40$)}}}}\\\\",
            "\\midrule",
            "Sample Size $n$ & \\multicolumn{3}{c}{$\\alpha = 0.20$: $\\mathbb{E}\\|\\hat{\\Sigma} - D\\|_F^2$ (SE) \\quad [$n \\cdot \\mathrm{MSE}$]} & \\multicolumn{3}{c}{$\\alpha = 0.40$: $\\mathbb{E}\\|\\hat{\\Sigma} - D\\|_F^2$ (SE) \\quad [$n \\cdot \\mathrm{MSE}$]} \\\\",
            "\\midrule",
        ]
    )
    by_alpha_n = {(r["alpha"], r["n"]): r for r in conc_list}
    for n_val in sorted({r["n"] for r in conc_list}):
        r20 = by_alpha_n[(0.20, n_val)]
        r40 = by_alpha_n[(0.40, n_val)]
        m20 = r20["mse_to_pop_fixed_point"]
        m40 = r40["mse_to_pop_fixed_point"]
        s20 = f"{m20['mean']:.4f} ({m20['se']:.4f}) \\quad [{r20['n_times_mse']:.2f}]"
        s40 = f"{m40['mean']:.4f} ({m40['se']:.4f}) \\quad [{r40['n_times_mse']:.2f}]"
        lines.append(f"$n = {n_val}$ & \\multicolumn{{3}}{{c}}{{{s20}}} & \\multicolumn{{3}}{{c}}{{{s40}}} \\\\")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "}%",
            "",
        ]
    )

    # -------------------------------------------------------------------------
    # Macro 2: \WPThreeRenderEmpiricalTables (Tables 6 & 7 placed in Section 6)
    # -------------------------------------------------------------------------
    lines.append("\\newcommand{\\WPThreeRenderEmpiricalTables}{%")
    emp_regimes = res["exp5_empirical_gmv"]["regimes_by_id"]
    mult_acc = res["exp5_empirical_gmv"]["multiplicity_accounting"]
    m45 = mult_acc["monthly_45_contrasts"]
    w27 = mult_acc["weekly_27_contrasts"]
    emp_est_order = [
        ("ew", "Equal Weight ($1/p$)"),
        ("sample", "Sample / $\\hat{S}_n^+$"),
        ("lw", "Linear LW (2004)"),
        ("oas", "OAS (2010)"),
        ("lw_nl", "LW-NL (2020)"),
        ("sign_lw", "Spatial-Sign LW"),
        ("reg_t5", "Reg.\\ Student-$t_5$"),
        ("rt_cwh", "RT-CWH (2011)"),
        ("rt_pilot", "RT-Pilot (Unclipped)"),
        ("rt_cv_gmv", "RT-CV-GMV (5-Fold)"),
    ]
    monthly_ids = [
        ("kf49_n252_m21", "KF49 $(n{=}252)$"),
        ("kf49_n120_m21", "KF49 $(n{=}120)$"),
        ("kf49_n40_m21", "KF49 $(n{=}40)^\\star$"),
        ("kf100_n252_m21", "KF95 $(n{=}252)$"),
        ("kf100_n63_m21", "KF95 $(n{=}63)^\\star$"),
    ]

    def _fmt_pboot(ekey: str, b_info: dict[str, Any]) -> str:
        if ekey == "lw":
            return "---"
        base_s = f"{b_info['p_value']:.3f}"
        if b_info.get("reject_bonf_005_table_family", False):
            return f"{base_s}$^{{\\ddagger}}$"
        if b_info.get("reject_bh_005_table_family", False):
            return f"{base_s}$^{{\\dagger}}$"
        return base_s

    lines.extend(
        [
            "\\begin{table}[p]",
            "\\centering",
            "\\caption{Rolling Out-of-Sample GMV Portfolio Performance on Kenneth French 49 Industry ($p = 49$) and 95 Complete Size $\\times$ Book-to-Market ($p = 95$) Daily Portfolios (Monthly 21-Day Rebalancing, Jan 2001--Dec 2024, $T = 6{,}037$ Trading Days)}",
            "\\label{tab:wp03_emp_main}",
            "\\fontsize{6.6pt}{7.7pt}\\selectfont",
            "\\setlength{\\tabcolsep}{1.8pt}",
            "\\renewcommand{\\arraystretch}{0.86}",
            "\\begin{tabular}{llccccccccc}",
            "\\toprule",
            "Regime & Estimator & Vol.\\% & Var.\\ ($\\%^2$) & $p_{\\mathrm{boot}}$ vs LW & Sharpe (0/10bp) & $\\|\\hat{w}\\|_1$ & 1W TO\\% & MaxDD\\% & GFC Vol. & COVID Vol. \\\\",
            "\\midrule",
        ]
    )
    for r_idx, (rid, rdisp) in enumerate(monthly_ids):
        reg = emp_regimes[rid]
        for e_idx, (ekey, elabel) in enumerate(emp_est_order):
            em = reg["estimators"][ekey]
            c1 = rdisp if e_idx == 0 else ""
            pval_str = _fmt_pboot(ekey, em["block_bootstrap_vs_lw"])
            sh_str = f"{em['sharpe_gross']:.2f}/{em['sharpe_net_10bps']:.2f}"
            lines.append(
                f"{c1} & {elabel} & {em['ann_vol_pct']:.2f} & {em['ann_var_pct2']:.1f} & "
                f"{pval_str} & {sh_str} & {em['mean_gross_leverage']:.2f} & "
                f"{em['mean_one_way_turnover_pct']:.1f} & {em['max_drawdown_net_10bps_pct']:.1f} & "
                f"{em['gfc_2008_2009_vol_pct']:.2f} & {em['covid_2020_vol_pct']:.2f} \\\\"
            )
        if r_idx < len(monthly_ids) - 1:
            lines.append("\\midrule")
    bh_red_word = "reduction" if m45["bh_q005_lower_var_count"] == 1 else "reductions"
    lines.extend(
        [
            "\\bottomrule",
            f"\\multicolumn{{11}}{{p{{0.94\\textwidth}}}}{{\\scriptsize \\emph{{Notes:}} $^{{\\star}}$Singular centered regimes: rolling mean subtraction yields $\\rank(\\hat{{S}}) \\le n - 1$, so KF49 $(n = 40)$ has $p/n = 1.225$ ($\\rank \\le 39$) and KF95 $(n = 63)$ has $p/n = 1.508$ ($\\rank \\le 62$). $p_{{\\mathrm{{boot}}}}$ is the two-sided \\citet{{ledoit2011}} studentized circular block-bootstrap $p$-value ($B = 2{{,}}000$, block length $b = 21$ days) testing $H_0: \\sigma_{{\\mathrm{{est}}}}^2 = \\sigma_{{\\mathrm{{LW}}}}^2$. Across all $45$ monthly contrasts ($9$ per regime), $^{{\\dagger}}$ denotes Benjamini--Hochberg ($q = 0.05$) rejection (${m45['bh_q005_rejections_count']}/45$ total: ${m45['bh_q005_lower_var_count']}$ variance {bh_red_word} vs.\\ LW and ${m45['bh_q005_higher_var_count']}$ variance increases) and $^{{\\ddagger}}$ denotes Bonferroni ($\\alpha = 0.05$) rejection (${m45['bonferroni_005_rejections_count']}/45$ total: ${m45['bonferroni_005_lower_var_count']}$ lower-variance, ${m45['bonferroni_005_higher_var_count']}$ higher-variance; within-regime $m=9$ BH/Bonferroni totals: ${m45['within_regime_m9_bh_total']}/45$ and ${m45['within_regime_m9_bonf_total']}/45$). Net Sharpe and MaxDD deduct $10$~bps per leg on $\\|\\hat{{w}}_k - w_{{t_k}}^{{\\mathrm{{end}}}}\\|_1$; 1W TO\\% is mean one-way turnover $50\\% \\times \\|\\hat{{w}}_k - w_{{t_k}}^{{\\mathrm{{end}}}}\\|_1$. GFC covers 2008--2009 ($505$ days); COVID covers 2020 ($253$ days).}}\\\\",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )

    # --- Table 7: Weekly (5-Day) Rebalancing Sensitivity in Singular & High-Concentration Regimes ---
    weekly_ids = [
        ("kf49_n120_w5", "KF49 $(n{=}120, H{=}5)$"),
        ("kf49_n40_w5", "KF49 $(n{=}40, H{=}5)^\\star$"),
        ("kf100_n63_w5", "KF95 $(n{=}63, H{=}5)^\\star$"),
    ]
    lines.extend(
        [
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Weekly Rebalancing ($H = 5$ Trading Days, $1{,}208$ Rebalances) Out-of-Sample GMV Sensitivity and Transaction-Cost Impact (Jan 2001--Dec 2024)}",
            "\\label{tab:wp03_emp_weekly}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{2.1pt}",
            "\\renewcommand{\\arraystretch}{0.93}",
            "\\begin{tabular}{llcccccccc}",
            "\\toprule",
            "Regime & Estimator & Vol.\\% & $p_{\\mathrm{boot}}$ vs LW & Sharpe (0bp) & Sharpe (10bp) & $\\|\\hat{w}\\|_1$ & $\\max_i|\\hat{w}_i|$ & 1W TO\\% & Net MaxDD\\% \\\\",
            "\\midrule",
        ]
    )
    for r_idx, (rid, rdisp) in enumerate(weekly_ids):
        reg = emp_regimes[rid]
        for e_idx, (ekey, elabel) in enumerate(emp_est_order):
            em = reg["estimators"][ekey]
            c1 = rdisp if e_idx == 0 else ""
            pval_str = _fmt_pboot(ekey, em["block_bootstrap_vs_lw"])
            lines.append(
                f"{c1} & {elabel} & {em['ann_vol_pct']:.2f} & {pval_str} & "
                f"{em['sharpe_gross']:.2f} & {em['sharpe_net_10bps']:.2f} & "
                f"{em['mean_gross_leverage']:.2f} & {em['mean_max_abs_weight']:.3f} & "
                f"{em['mean_one_way_turnover_pct']:.1f} & {em['max_drawdown_net_10bps_pct']:.1f} \\\\"
            )
        if r_idx < len(weekly_ids) - 1:
            lines.append("\\midrule")
    lines.extend(
        [
            "\\bottomrule",
            f"\\multicolumn{{10}}{{p{{0.94\\textwidth}}}}{{\\scriptsize \\emph{{Notes:}} Across all $27$ weekly contrasts ($9$ per regime), $^{{\\dagger}}$ denotes Benjamini--Hochberg ($q = 0.05$) rejection (${w27['bh_q005_rejections_count']}/27$ total: ${w27['bh_q005_lower_var_count']}$ lower-variance vs.\\ LW, ${w27['bh_q005_higher_var_count']}$ higher-variance) and $^{{\\ddagger}}$ denotes Bonferroni ($\\alpha = 0.05$) rejection (${w27['bonferroni_005_rejections_count']}/27$ total: ${w27['bonferroni_005_lower_var_count']}$ lower-variance, ${w27['bonferroni_005_higher_var_count']}$ higher-variance).}}\\\\",
            "\\end{tabular}",
            "\\end{table}",
            "}%",
            "",
        ]
    )

    return "\n".join(lines)


def _coords(pairs: list[tuple[float, float]], xd: int = 3, yd: int = 4) -> str:
    return " ".join(f"({x:.{xd}f},{y:.{yd}f})" for x, y in pairs)


def build_latex_figures(res: dict[str, Any]) -> str:
    """Build Brand-Kit (#111111, #666666, #D52B1E) pgfplots vector figures from results_wp03.json."""
    p1 = res["exp1_kurtosis_and_garch"]
    conc = res["exp4_concentration_scaling"]
    f2 = res["exp4_figure2"]
    emp = res["exp5_empirical_gmv"]["regimes_by_id"]

    # Figure 1(a): Unclipped log-scale Frobenius MSE vs nu
    mc_pts_s = [(r["nu_val"], r["sample_mse"]["mean"]) for r in p1["dense_nu_mc_points"]]
    mc_pts_rt = [(r["nu_val"], r["rt_pilot_mse"]["mean"]) for r in p1["dense_nu_mc_points"]]
    th_pts = [(r["nu"], r["theory_sample_mse"]) for r in p1["dense_theory_curve"]]
    max_mc_y = max(y for _, y in mc_pts_s)
    ymax_log = max(3000.0, 10.0 ** math.ceil(math.log10(max_mc_y * 1.35)))

    # Figure 1(b): Fixed-alpha O(1/n) concentration scaling on log-log axes
    rows_a20 = sorted([r for r in conc["rows"] if abs(r["alpha"] - 0.20) < 1e-6], key=lambda d: d["n"])
    rows_a40 = sorted([r for r in conc["rows"] if abs(r["alpha"] - 0.40) < 1e-6], key=lambda d: d["n"])
    pts_a20 = [(float(r["n"]), r["mse_to_pop_fixed_point"]["mean"]) for r in rows_a20]
    pts_a40 = [(float(r["n"]), r["mse_to_pop_fixed_point"]["mean"]) for r in rows_a40]
    c_ref_20 = rows_a20[-1]["n_times_mse"]
    ref_1_over_n = [(float(r["n"]), c_ref_20 / float(r["n"])) for r in rows_a20]

    # Figure 2(a): Fixed-point convergence
    f2a = f2["figure2a_convergence"]
    tr2a = f2a["trajectories"]
    t10 = [(float(d["k"]), d["mean_log10_fro_err"]) for d in tr2a["0.10"]]
    t25 = [(float(d["k"]), d["mean_log10_fro_err"]) for d in tr2a["0.25"]]
    t45 = [(float(d["k"]), d["mean_log10_fro_err"]) for d in tr2a["0.45"]]
    t70 = [(float(d["k"]), d["mean_log10_fro_err"]) for d in tr2a["0.70"]]

    # Figure 2(b): Surrogate vs Fixed-Point Risk
    f2b = f2["figure2b_surrogate_vs_fixed_point"]
    r_ora_pts = [(d["alpha"], d["oracle_surrogate_mse"]) for d in f2b["curve"]]
    r_emp_pts = [(d["alpha"], d["empirical_rt_mse"]) for d in f2b["curve"]]
    a_ora = f2b["alpha_ora_star"]
    y_at_ora = f2b["rt_mse_at_alpha_ora_star"]["mean"]
    a_rt_best = f2b["best_grid_alpha_rt_star"]
    y_rt_best = f2b["best_grid_rt_mse"]
    a_pil_m = f2b["pilot_alpha_mean"]
    y_pil_m = f2b["pilot_rt_mse"]["mean"]

    # Figure 3: Real Empirical OOS Volatility across 5 Regimes & Singular Leverage-Volatility Frontier
    reg_order = [
        ("kf49_n252_m21", 1),
        ("kf49_n120_m21", 2),
        ("kf49_n40_m21", 3),
        ("kf100_n252_m21", 4),
        ("kf100_n63_m21", 5),
    ]
    emp_ew = [(float(x), emp[rid]["estimators"]["ew"]["ann_vol_pct"]) for rid, x in reg_order]
    emp_lw = [(float(x), emp[rid]["estimators"]["lw"]["ann_vol_pct"]) for rid, x in reg_order]
    emp_lwnl = [(float(x), emp[rid]["estimators"]["lw_nl"]["ann_vol_pct"]) for rid, x in reg_order]
    emp_sign = [(float(x), emp[rid]["estimators"]["sign_lw"]["ann_vol_pct"]) for rid, x in reg_order]
    emp_rtcv = [(float(x), emp[rid]["estimators"]["rt_cv_gmv"]["ann_vol_pct"]) for rid, x in reg_order]

    # Panel 3(b): KF49 n=40 singular leverage vs realized OOS vol
    sing_reg = emp["kf49_n40_m21"]["estimators"]
    sing_pts_other = [
        ("1/p", sing_reg["ew"]["mean_gross_leverage"], sing_reg["ew"]["ann_vol_pct"]),
        ("LW", sing_reg["lw"]["mean_gross_leverage"], sing_reg["lw"]["ann_vol_pct"]),
        ("OAS", sing_reg["oas"]["mean_gross_leverage"], sing_reg["oas"]["ann_vol_pct"]),
        ("LW-NL", sing_reg["lw_nl"]["mean_gross_leverage"], sing_reg["lw_nl"]["ann_vol_pct"]),
        ("Sign-LW", sing_reg["sign_lw"]["mean_gross_leverage"], sing_reg["sign_lw"]["ann_vol_pct"]),
        ("Reg-t5", sing_reg["reg_t5"]["mean_gross_leverage"], sing_reg["reg_t5"]["ann_vol_pct"]),
    ]
    sing_pts_rt = [
        ("RT-CWH", sing_reg["rt_cwh"]["mean_gross_leverage"], sing_reg["rt_cwh"]["ann_vol_pct"]),
        ("RT-Pilot", sing_reg["rt_pilot"]["mean_gross_leverage"], sing_reg["rt_pilot"]["ann_vol_pct"]),
        ("RT-CV-GMV", sing_reg["rt_cv_gmv"]["mean_gross_leverage"], sing_reg["rt_cv_gmv"]["ann_vol_pct"]),
    ]

    lines: list[str] = [
        "% Auto-generated by simulate_wp03.py from results_wp03.json -- DO NOT EDIT MANUALLY",
        "\\definecolor{tcblack}{HTML}{111111}",
        "\\definecolor{tcgray}{HTML}{666666}",
        "\\definecolor{tccrimson}{HTML}{D52B1E}",
        "",
        "\\newcommand{\\WPThreeRenderMCFigures}{%",
        "\\begin{figure}[htbp]",
        "\\centering",
        "\\begin{minipage}[t]{0.485\\textwidth}",
        "\\centering",
        "\\begin{tikzpicture}",
        "\\begin{axis}[",
        "  width=5.75cm, height=4.35cm, scale only axis,",
        "  ymode=log,",
        "  title={(a) Unclipped Log-Scale Frobenius MSE vs.\\ $\\nu$},",
        "  title style={font=\\footnotesize\\bfseries, yshift=1pt},",
        "  xlabel={Student-$t_\\nu$ degrees of freedom $\\nu$},",
        "  ylabel={Frobenius MSE (log scale)},",
        "  label style={font=\\footnotesize},",
        "  tick label style={font=\\scriptsize},",
        f"  xmin=2.4, xmax=16.4, ymin=1.0, ymax={ymax_log:.1f},",
        "  xtick={3, 4, 6, 8, 10, 12, 14, 16},",
        "  grid=major, major grid style={dotted, tcgray!40},",
        "  legend style={at={(0.97,0.97)}, anchor=north east, font=\\scriptsize, draw=tcgray!50, fill=white, cells={anchor=west}},",
        "  clip=true",
        "]",
        f"\\draw[tcgray, densely dashed, line width=0.8pt] (axis cs:4.0,1.0) -- (axis cs:4.0,{ymax_log:.1f});",
        "\\node[anchor=west, font=\\scriptsize, text=tcgray] at (axis cs:4.18,75.0) {$\\nu = 4$ pole};",
        f"\\addplot[tcgray, densely dashed, line width=1.05pt] coordinates {{{_coords(th_pts, 2, 3)}}};",
        "\\addlegendentry{Prop.~\\ref{prop:breakdown} Theory $\\hat{S}_n$}",
        f"\\addplot[tcblack, solid, line width=0.9pt, mark=o, mark size=1.5pt] coordinates {{{_coords(mc_pts_s, 2, 3)}}};",
        "\\addlegendentry{MC Sample $\\hat{S}_n$}",
        f"\\addplot[tccrimson, solid, line width=1.25pt, mark=*, mark size=1.4pt] coordinates {{{_coords(mc_pts_rt, 2, 3)}}};",
        "\\addlegendentry{MC RT-Pilot}",
        "\\end{axis}",
        "\\end{tikzpicture}",
        "\\end{minipage}\\hfill",
        "\\begin{minipage}[t]{0.485\\textwidth}",
        "\\centering",
        "\\begin{tikzpicture}",
        "\\begin{axis}[",
        "  width=5.75cm, height=4.35cm, scale only axis,",
        "  xmode=log, ymode=log,",
        "  title={(b) Fixed-$\\alpha$ Concentration vs.\\ $n$ ($t_{3.2}$)},",
        "  title style={font=\\footnotesize\\bfseries, yshift=1pt},",
        "  xlabel={Sample size $n$ (log scale)},",
        "  ylabel={$\\mathbb{E}[\\|\\hat{\\Sigma}_{\\mathrm{RT}}(\\alpha) - \\Sigma_{\\mathrm{RT}}^\\star(\\alpha)\\|_F^2]$},",
        "  label style={font=\\footnotesize},",
        "  tick label style={font=\\scriptsize},",
        "  xmin=42, xmax=3800,",
        "  xtick={50, 100, 200, 400, 800, 1600, 3200},",
        "  xticklabels={50, 100, 200, 400, 800, 1.6k, 3.2k},",
        "  grid=major, major grid style={dotted, tcgray!40},",
        "  legend style={at={(0.97,0.97)}, anchor=north east, font=\\scriptsize, draw=tcgray!50, fill=white, cells={anchor=west}},",
        "  clip=true",
        "]",
        f"\\addplot[tcgray, densely dashed, line width=0.95pt] coordinates {{{_coords(ref_1_over_n, 1, 5)}}};",
        "\\addlegendentry{Reference $\\propto n^{-1}$}",
        f"\\addplot[tcblack, solid, line width=1.0pt, mark=square*, mark size=1.5pt] coordinates {{{_coords(pts_a20, 1, 5)}}};",
        "\\addlegendentry{Empirical $\\alpha = 0.20$}",
        f"\\addplot[tccrimson, solid, line width=1.2pt, mark=*, mark size=1.5pt] coordinates {{{_coords(pts_a40, 1, 5)}}};",
        "\\addlegendentry{Empirical $\\alpha = 0.40$}",
        "\\end{axis}",
        "\\end{tikzpicture}",
        "\\end{minipage}",
        "\\caption{Fourth-moment sample risk divergence and fixed-$\\alpha$ finite-sample $\\mathcal{O}(1/n)$ fixed-point concentration. Panel~(a) plots all empirical Frobenius MSE realizations on an unclipped logarithmic vertical axis ($p = 20, n = 250, M = 1{,}000$) across $\\nu \\in [2.6, 16.0]$, showing hyperbolic divergence at $\\nu = 4$ and finite-sample skewness near $\\nu = 4.2$ versus radial invariance of RT-Pilot. Panel~(b) verifies Proposition~\\ref{prop:contraction}(b)'s $\\mathcal{O}(1/n)$ concentration scaling around $\\Sigma_{\\mathrm{RT}}^\\star(\\alpha)$ ($p = 20, \\kappa(\\Sigma_S) = 4.0$, Student-$t_{3.2}$, $M = 400$).}",
        "\\label{fig:wp03_risk_gmv}",
        "\\end{figure}",
        "",
        "\\begin{figure}[htbp]",
        "\\centering",
        "\\begin{minipage}[t]{0.485\\textwidth}",
        "\\centering",
        "\\begin{tikzpicture}",
        "\\begin{axis}[",
        "  width=5.75cm, height=4.35cm, scale only axis,",
        "  title={(a) Empirical Fixed-Point Convergence},",
        "  title style={font=\\footnotesize\\bfseries, yshift=1pt},",
        "  xlabel={Cholesky iteration $k$},",
        "  ylabel={Mean $\\log_{10}\\|\\Sigma^{(k)} - \\hat{\\Sigma}_{\\mathrm{RT}}(\\alpha)\\|_F$},",
        "  label style={font=\\footnotesize},",
        "  tick label style={font=\\scriptsize},",
        "  xmin=1, xmax=35, ymin=-16.0, ymax=1.2,",
        "  xtick={1, 5, 10, 15, 20, 25, 30, 35},",
        "  ytick={0, -4, -8, -12, -16},",
        "  grid=major, major grid style={dotted, tcgray!40},",
        "  legend style={at={(0.97,0.97)}, anchor=north east, font=\\scriptsize, draw=tcgray!50, fill=white, cells={anchor=west}},",
        "  clip=true",
        "]",
        f"\\addplot[tcblack, densely dotted, line width=1.05pt] coordinates {{{_coords(t10, 0, 3)}}};",
        "\\addlegendentry{$\\alpha = 0.10$}",
        f"\\addplot[tcgray, densely dashed, line width=1.05pt] coordinates {{{_coords(t25, 0, 3)}}};",
        "\\addlegendentry{$\\alpha = 0.25$}",
        f"\\addplot[tcblack, solid, line width=1.0pt] coordinates {{{_coords(t45, 0, 3)}}};",
        "\\addlegendentry{$\\alpha = 0.45$}",
        f"\\addplot[tccrimson, solid, line width=1.25pt] coordinates {{{_coords(t70, 0, 3)}}};",
        "\\addlegendentry{$\\alpha = 0.70$}",
        "\\end{axis}",
        "\\end{tikzpicture}",
        "\\end{minipage}\\hfill",
        "\\begin{minipage}[t]{0.485\\textwidth}",
        "\\centering",
        "\\begin{tikzpicture}",
        "\\begin{axis}[",
        "  width=5.75cm, height=4.35cm, scale only axis,",
        "  title={(b) Surrogate $R_{\\mathrm{ora}}(\\alpha)$ vs.\\ Fixed-Point $R_{\\mathrm{RT}}(\\alpha)$},",
        "  title style={font=\\footnotesize\\bfseries, yshift=1pt},",
        "  xlabel={Shrinkage intensity $\\alpha$},",
        "  ylabel={Frobenius MSE $\\mathbb{E}[\\|\\hat{\\Sigma} - \\Sigma_S\\|_F^2]$},",
        "  label style={font=\\footnotesize},",
        "  tick label style={font=\\scriptsize},",
        "  xmin=0.03, xmax=0.97, ymin=12, ymax=44,",
        "  xtick={0.1, 0.3, 0.5, 0.7, 0.9},",
        "  ytick={15, 20, 25, 30, 35, 40},",
        "  grid=major, major grid style={dotted, tcgray!40},",
        "  legend style={at={(0.03,0.97)}, anchor=north west, font=\\scriptsize, draw=tcgray!50, fill=white, cells={anchor=west}},",
        "  clip=true",
        "]",
        f"\\addplot[tcgray, densely dashed, line width=1.0pt] coordinates {{{_coords(r_ora_pts, 2, 3)}}};",
        "\\addlegendentry{Surrogate $R_{\\mathrm{ora}}(\\alpha)$}",
        f"\\addplot[tccrimson, solid, line width=1.25pt] coordinates {{{_coords(r_emp_pts, 2, 3)}}};",
        "\\addlegendentry{Fixed-Point $R_{\\mathrm{RT}}(\\alpha)$}",
        f"\\addplot[tcgray, only marks, mark=triangle*, mark size=2.2pt] coordinates {{({a_ora:.3f},{y_at_ora:.3f})}};",
        f"\\addlegendentry{{CWH $\\alpha_{{\\mathrm{{ora}}}}^\\star = {a_ora:.3f}$}}",
        f"\\addplot[tcblack, only marks, mark=square*, mark size=2.0pt] coordinates {{({a_rt_best:.3f},{y_rt_best:.3f})}};",
        f"\\addlegendentry{{Grid Opt.\\ $\\alpha_{{\\mathrm{{RT}}}}^\\star = {a_rt_best:.2f}$}}",
        f"\\addplot[tccrimson, only marks, mark=*, mark size=2.1pt] coordinates {{({a_pil_m:.3f},{y_pil_m:.3f})}};",
        f"\\addlegendentry{{RT-Pilot $\\bar{{\\hat{{\\alpha}}}} = {a_pil_m:.3f}$}}",
        "\\end{axis}",
        "\\end{tikzpicture}",
        "\\end{minipage}",
        "\\caption{Cholesky fixed-point convergence and distinction between surrogate and fixed-point risk minimizers. Panel~(a) plots mean $\\log_{10}\\|\\Sigma^{(k)} - \\hat{\\Sigma}_{\\mathrm{RT}}(\\alpha)\\|_F$ relative to a $10^{-14}$-converged reference fixed point ($p = 50, n = 120$, Student-$t_{3.2}$, $M = 100$, Proposition~\\ref{prop:contraction}(a)). Panel~(b) contrasts \\citet{chen2011}'s oracle surrogate risk $R_{\\mathrm{ora}}(\\alpha)$ ($\\alpha_{\\mathrm{ora}}^\\star = 0.330$) against actual fixed-point Frobenius risk $R_{\\mathrm{RT}}(\\alpha)$ (grid minimum at $\\alpha_{\\mathrm{RT}}^\\star = 0.40$, Toeplitz $\\rho = 0.55$, $M = 300$).}",
        "\\label{fig:wp03_conv_alpha}",
        "\\end{figure}",
        "}%",
        "",
        "\\newcommand{\\WPThreeRenderEmpiricalFigure}{%",
        "\\begin{figure}[htbp]",
        "\\centering",
        "\\begin{minipage}[t]{0.485\\textwidth}",
        "\\centering",
        "\\begin{tikzpicture}",
        "\\begin{axis}[",
        "  width=5.75cm, height=4.35cm, scale only axis,",
        "  title={(a) Realized OOS Volatility Across Regimes},",
        "  title style={font=\\footnotesize\\bfseries, yshift=1pt},",
        "  xlabel={Rolling empirical regime (2001--2024)},",
        "  ylabel={Annualized OOS Volatility (\\%)},",
        "  label style={font=\\footnotesize},",
        "  tick label style={font=\\scriptsize},",
        "  xmin=0.7, xmax=5.3, ymin=10.8, ymax=28.8,",
        "  xtick={1, 2, 3, 4, 5},",
        "  ytick={12, 16, 20, 24, 28},",
        "  xticklabels={{49/252}, {49/120}, {49/40$^*$}, {95/252}, {95/63$^*$}},",
        "  grid=major, major grid style={dotted, tcgray!40},",
        "  legend style={at={(0.03,0.97)}, anchor=north west, font=\\scriptsize, draw=tcgray!50, fill=white, cells={anchor=west}},",
        "  clip=true",
        "]",
        f"\\addplot[tcgray, densely dotted, line width=0.95pt, mark=o, mark size=1.6pt] coordinates {{{_coords(emp_ew, 0, 3)}}};",
        "\\addlegendentry{Equal Weight ($1/p$)}",
        f"\\addplot[tcblack, densely dashed, line width=0.95pt, mark=diamond*, mark size=1.6pt] coordinates {{{_coords(emp_lw, 0, 3)}}};",
        "\\addlegendentry{Linear LW (2004)}",
        f"\\addplot[tcgray, solid, line width=0.95pt, mark=triangle*, mark size=1.6pt] coordinates {{{_coords(emp_lwnl, 0, 3)}}};",
        "\\addlegendentry{LW-NL (2020)}",
        f"\\addplot[tcblack, solid, line width=0.95pt, mark=square*, mark size=1.5pt] coordinates {{{_coords(emp_sign, 0, 3)}}};",
        "\\addlegendentry{Spatial-Sign LW}",
        f"\\addplot[tccrimson, solid, line width=1.25pt, mark=*, mark size=1.6pt] coordinates {{{_coords(emp_rtcv, 0, 3)}}};",
        "\\addlegendentry{RT-CV-GMV}",
        "\\end{axis}",
        "\\end{tikzpicture}",
        "\\end{minipage}\\hfill",
        "\\begin{minipage}[t]{0.485\\textwidth}",
        "\\centering",
        "\\begin{tikzpicture}",
        "\\begin{axis}[",
        "  width=5.75cm, height=4.35cm, scale only axis,",
        "  title={(b) Singular KF49 ($n=40$) Leverage--Risk Trade-Off},",
        "  title style={font=\\footnotesize\\bfseries, yshift=1pt},",
        "  xlabel={Mean Gross Leverage $\\|\\hat{w}\\|_1$},",
        "  ylabel={Annualized OOS Volatility (\\%)},",
        "  label style={font=\\footnotesize},",
        "  tick label style={font=\\scriptsize},",
        "  xmin=0.75, xmax=4.38, ymin=12.1, ymax=21.2,",
        "  grid=major, major grid style={dotted, tcgray!40},",
        "  legend style={at={(0.97,0.97)}, anchor=north east, font=\\scriptsize, draw=tcgray!50, fill=white, cells={anchor=west}},",
        "  clip=true",
        "]",
        f"\\addplot[tcblack, only marks, mark=square*, mark size=1.9pt] coordinates {{{_coords([(x, y) for _, x, y in sing_pts_other], 3, 3)}}};",
        "\\addlegendentry{Benchmark Shrinkage}",
        f"\\addplot[tccrimson, only marks, mark=*, mark size=2.2pt] coordinates {{{_coords([(x, y) for _, x, y in sing_pts_rt], 3, 3)}}};",
        "\\addlegendentry{Regularized Tyler Family}",
    ]
    node_placements = {
        "1/p": ("north west", "xshift=1pt, yshift=-1pt"),
        "RT-CV-GMV": ("south east", "xshift=4pt, yshift=2.5pt"),
        "LW-NL": ("north east", "xshift=-1.5pt, yshift=-1.5pt"),
        "Sign-LW": ("south east", "xshift=-1pt, yshift=2.0pt"),
        "LW": ("north", "yshift=-3.0pt"),
        "OAS": ("south", "xshift=2pt, yshift=2.5pt"),
        "Reg-t5": ("north", "xshift=10pt, yshift=-3.5pt"),
        "RT-CWH": ("north west", "xshift=2pt, yshift=-0.5pt"),
        "RT-Pilot": ("south", "yshift=2.5pt"),
    }
    for lbl, xv, yv in sing_pts_other + sing_pts_rt:
        anc, shift_opt = node_placements.get(lbl, ("south west", ""))
        col = "tccrimson" if lbl.startswith("RT") else "tcblack"
        extra = f", {shift_opt}" if shift_opt else ""
        lines.append(
            f"\\node[anchor={anc}, font=\\tiny, text={col}{extra}] at (axis cs:{xv:.3f},{yv:.3f}) {{{lbl}}};"
        )
    lines.extend(
        [
            "\\end{axis}",
            "\\end{tikzpicture}",
            "\\end{minipage}",
            "\\caption{Out-of-sample rolling GMV empirical performance on U.S.\\ equity portfolios (Jan 2001--Dec 2024, monthly rebalancing). Panel~(a) compares annualized realized volatility across all five $(p, n)$ regimes ($^*$singular sample-centered windows). Panel~(b) maps the realized volatility versus gross leverage $\\|\\hat{w}\\|_1$ frontier in the singular 49-industry $n = 40$ regime (excluding range-restricted $\\hat{S}_n^+$ off-scale blow-up reported in Table~\\ref{tab:wp03_emp_main}).}",
            "\\label{fig:wp03_empirical_oos}",
            "\\end{figure}",
            "}%",
            "",
        ]
    )
    return "\n".join(lines)


# =============================================================================
# 7. Master Orchestrator (`max_workers = 6`)
# =============================================================================


def run_all_experiments() -> dict[str, Any]:
    t0 = time.perf_counter()

    # -------------------------------------------------------------------------
    # Prepare parallel tasks for ProcessPoolExecutor(max_workers=6)
    # -------------------------------------------------------------------------
    # 1. Kurtosis & GARCH lag validation tasks (p = 20, n = 250, M = 1000)
    p_k, n_k, m_k = 20, 250, 1000
    Sigma_k = build_factor_toeplitz_covariance(p_k)
    tr_sk = float(np.trace(Sigma_k))
    tr_s2k = float(np.sum(Sigma_k * Sigma_k))

    nu_dense_list = [2.6, 2.9, 3.2, 3.6, 4.0, 4.2, 4.5, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0]
    kurt_tasks: list[dict[str, Any]] = [
        {
            "seed": MASTER_SEED + 1000,
            "p": p_k,
            "n": n_k,
            "m_rep": m_k,
            "dist_name": "gaussian",
            "label": "inf",
            "nu_val": None,
        }
    ]
    for idx_nu, nu_v in enumerate(nu_dense_list):
        kurt_tasks.append(
            {
                "seed": MASTER_SEED + 1010 + idx_nu,
                "p": p_k,
                "n": n_k,
                "m_rep": m_k,
                "dist_name": f"t_{nu_v}",
                "label": f"{nu_v:.1f}",
                "nu_val": nu_v,
            }
        )
    # Exogenous GARCH(1,1) lag-amplification validation (Gaussian & Student-t_10)
    kurt_tasks.extend(
        [
            {
                "seed": MASTER_SEED + 1101,
                "p": p_k,
                "n": n_k,
                "m_rep": m_k,
                "dist_name": "exo_garch_gaussian",
                "label": "garch_gaussian",
                "nu_val": None,
            },
            {
                "seed": MASTER_SEED + 1102,
                "p": p_k,
                "n": n_k,
                "m_rep": m_k,
                "dist_name": "exo_garch_t10.0",
                "label": "garch_t10",
                "nu_val": 10.0,
            },
        ]
    )

    # 2. Main 11-estimator MC benchmark cells (M = 300)
    mc_specs = [
        ("t_3.2", 20, 120),
        ("t_3.2", 20, 250),
        ("t_3.2", 50, 120),
        ("t_3.2", 50, 250),
        ("t_3.2", 100, 120),
        ("t_3.2", 100, 250),
        ("t_3.2", 120, 100),
        ("t_3.2", 150, 100),
        ("gaussian", 50, 120),
        ("t_5.0", 50, 120),
        ("exo_garch_t4", 50, 120),
        ("exo_garch_t4", 100, 120),
        ("exo_garch_t4", 120, 100),
        ("exo_garch_t4", 150, 100),
    ]
    mc_tasks: list[dict[str, Any]] = []
    for idx_mc, (dname, p_v, n_v) in enumerate(mc_specs):
        mc_tasks.append(
            {
                "task_id": f"{dname}_p{p_v}_n{n_v}",
                "seed": MASTER_SEED + 2000 + 17 * idx_mc,
                "p": p_v,
                "n": n_v,
                "dist_name": dname,
                "m_rep": 300,
            }
        )

    # 3. Matched-sample singular floor ablations (p = 120, 150; n = 100; M = 300)
    ablation_tasks = [
        {"seed": MASTER_SEED + 3100, "p": 120, "n": 100, "m_rep": 300},
        {"seed": MASTER_SEED + 3200, "p": 150, "n": 100, "m_rep": 300},
    ]

    # 4. Fixed-alpha O(1/n) concentration scaling tasks
    p_conc = 20
    Sigma_conc = build_controlled_kappa_scatter(p_conc, kappa_target=4.0)
    diag_conc = np.diag(Sigma_conc)
    D_star_20 = _compute_population_rt_fixed_point_diagonal(
        diag_conc, alpha=0.20, seed=MASTER_SEED + 4001
    )
    D_star_40 = _compute_population_rt_fixed_point_diagonal(
        diag_conc, alpha=0.40, seed=MASTER_SEED + 4002
    )
    n_conc_grid = [50, 100, 200, 400, 800, 1600, 3200]
    conc_tasks: list[dict[str, Any]] = []
    for idx_a, (a_val, D_mat) in enumerate([(0.20, D_star_20), (0.40, D_star_40)]):
        for idx_n, n_val in enumerate(n_conc_grid):
            conc_tasks.append(
                {
                    "seed": MASTER_SEED + 4100 + 100 * idx_a + idx_n,
                    "p": p_conc,
                    "n": n_val,
                    "alpha": a_val,
                    "m_rep": 400,
                    "D_star": D_mat.tolist(),
                    "Sigma_S": Sigma_conc.tolist(),
                }
            )

    # 5. Section 6 Real Public Rolling GMV Empirical Regimes (5 monthly + 3 weekly)
    emp_specs = [
        ("kf49_n252_m21", "kf49", 252, 21),
        ("kf49_n120_m21", "kf49", 120, 21),
        ("kf49_n40_m21", "kf49", 40, 21),
        ("kf100_n252_m21", "kf100", 252, 21),
        ("kf100_n63_m21", "kf100", 63, 21),
        ("kf49_n120_w5", "kf49", 120, 5),
        ("kf49_n40_w5", "kf49", 40, 5),
        ("kf100_n63_w5", "kf100", 63, 5),
    ]
    emp_tasks: list[dict[str, Any]] = []
    for idx_e, (rid, dkey, n_w, reb_h) in enumerate(emp_specs):
        emp_tasks.append(
            {
                "regime_id": rid,
                "dataset_key": dkey,
                "n_win": n_w,
                "rebal_h": reb_h,
                "boot_seed": MASTER_SEED + 6000 + 1000 * idx_e,
            }
        )

    # Verify public datasets exist & match SHA-256 before spawning pool
    pub_ds = load_and_verify_public_datasets()

    # Chunk empirical rebalance window estimation so all 6 worker cores share heavy windows
    emp_chunk_tasks: list[dict[str, Any]] = []
    for et in emp_tasks:
        ds = pub_ds[str(et["dataset_key"])]
        oos_start = next(i for i, d in enumerate(ds["dates"]) if d >= "2001-01-01")
        n_oos = len(ds["dates"]) - oos_start
        rebal_offsets = list(range(0, n_oos, int(et["rebal_h"])))
        c_size = 72 if str(et["dataset_key"]) == "kf100" else 150
        for c_idx, c_start in enumerate(range(0, len(rebal_offsets), c_size)):
            emp_chunk_tasks.append(
                {
                    "regime_id": et["regime_id"],
                    "dataset_key": et["dataset_key"],
                    "n_win": et["n_win"],
                    "chunk_idx": c_idx,
                    "rel_starts": rebal_offsets[c_start : c_start + c_size],
                }
            )

    # Submit all task groups concurrently via pool.submit(...) (heaviest tasks first to prevent tail stalls)
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        abl_order = sorted(range(len(ablation_tasks)), key=lambda i: -int(ablation_tasks[i]["p"]))
        f_abl_map = {
            i: pool.submit(_worker_singular_ablation, ablation_tasks[i]) for i in abl_order
        }

        mc_order = sorted(range(len(mc_tasks)), key=lambda i: -int(mc_tasks[i]["p"]))
        f_mc_map = {i: pool.submit(_worker_mc_cell, mc_tasks[i]) for i in mc_order}

        f_emp_chunks = [pool.submit(_worker_empirical_window_chunk, ct) for ct in emp_chunk_tasks]
        f_coerc = pool.submit(run_coercivity_separation_diagnostic, MASTER_SEED + 5100)
        f_fig2 = pool.submit(run_figure2_convergence_and_surrogate_gap, MASTER_SEED + 5200)
        f_kurt = [pool.submit(_worker_kurtosis_point, kt) for kt in kurt_tasks]
        f_conc = [pool.submit(_worker_concentration_n, ct) for ct in conc_tasks]

        emp_chunk_results = [f.result() for f in f_emp_chunks]

        # Reassemble ordered weights per empirical regime and run drift + block bootstrap concurrently
        chunks_by_rid: dict[str, list[dict[str, Any]]] = {et["regime_id"]: [] for et in emp_tasks}
        for cr in emp_chunk_results:
            chunks_by_rid[str(cr["regime_id"])].append(cr)

        f_emp_final = []
        for et in emp_tasks:
            rid = str(et["regime_id"])
            ord_chunks = sorted(chunks_by_rid[rid], key=lambda d: int(d["chunk_idx"]))
            weights_all = {
                ek: np.vstack([ch["weights_chunk"][ek] for ch in ord_chunks])
                for ek in EMP_EST_KEYS
            }
            alpha_comb = {
                rk: [a for ch in ord_chunks for a in ch["alpha_series"][rk]]
                for rk in ("rt_cwh", "rt_pilot", "rt_cv_gmv")
            }
            max_res_comb = {
                rk: max(float(ch["max_rt_res"][rk]) for ch in ord_chunks)
                for rk in ("rt_cwh", "rt_pilot", "rt_cv_gmv")
            }
            nonconv_comb = {
                rk: sum(int(ch["nonconv_counts"][rk]) for ch in ord_chunks)
                for rk in ("rt_cwh", "rt_pilot", "rt_cv_gmv")
            }
            f_emp_final.append(
                pool.submit(
                    _worker_empirical_finalize,
                    {
                        "regime_id": rid,
                        "dataset_key": et["dataset_key"],
                        "n_win": et["n_win"],
                        "rebal_h": et["rebal_h"],
                        "boot_seed": et["boot_seed"],
                        "weights_all": weights_all,
                        "alpha_series": alpha_comb,
                        "max_rt_res": max_res_comb,
                        "nonconv_counts": nonconv_comb,
                    },
                )
            )

        fut_abl = [f_abl_map[i].result() for i in range(len(ablation_tasks))]
        fut_mc = [f_mc_map[i].result() for i in range(len(mc_tasks))]
        fut_kurt = [f.result() for f in f_kurt]
        fut_conc = [f.result() for f in f_conc]
        coercivity_sep = f_coerc.result()
        fig2_data = f_fig2.result()
        fut_emp = [f.result() for f in f_emp_final]

    # -------------------------------------------------------------------------
    # Post-process Proposition 2.1 kurtosis & GARCH lag validation
    # -------------------------------------------------------------------------
    kurt_by_lbl = {r["label"]: r for r in fut_kurt}
    table_nu_labels = ["inf", "10.0", "8.0", "5.0", "4.2", "3.2", "2.6"]
    tail_table_rows: list[dict[str, Any]] = []
    for lbl in table_nu_labels:
        kr = kurt_by_lbl[lbl]
        if lbl == "inf":
            kap = 3.0
            th_inf = False
            th_mse = ((kap / 3.0) * (tr_sk**2) + (2.0 * kap / 3.0 - 1.0) * tr_s2k) / n_k
            rel_diff = 100.0 * (kr["sample_mse"]["mean"] - th_mse) / th_mse
        elif kr["nu_val"] > 4.0:
            nu_v = float(kr["nu_val"])
            kap = 3.0 * (nu_v - 2.0) / (nu_v - 4.0)
            th_inf = False
            th_mse = ((kap / 3.0) * (tr_sk**2) + (2.0 * kap / 3.0 - 1.0) * tr_s2k) / n_k
            rel_diff = 100.0 * (kr["sample_mse"]["mean"] - th_mse) / th_mse
        else:
            kap = None
            th_inf = True
            th_mse = None
            rel_diff = None
        tail_table_rows.append(
            {
                "label": lbl,
                "nu_val": kr["nu_val"],
                "theory_infinite": th_inf,
                "kappa_nu": kap,
                "theory_sample_mse": th_mse,
                "rel_diff_pct": rel_diff,
                "sample_mse": kr["sample_mse"],
                "rt_pilot_mse": kr["rt_pilot_mse"],
            }
        )

    dense_nu_mc_points = [kurt_by_lbl[f"{nu_v:.1f}"] for nu_v in nu_dense_list]
    dense_theory_curve = []
    for nu_th in [
        4.08, 4.12, 4.18, 4.25, 4.35, 4.50, 4.75, 5.0, 5.5, 6.0, 7.0, 8.0, 9.5, 11.0, 13.0, 16.0
    ]:
        kap_t = 3.0 * (nu_th - 2.0) / (nu_th - 4.0)
        th_t = ((kap_t / 3.0) * (tr_sk**2) + (2.0 * kap_t / 3.0 - 1.0) * tr_s2k) / n_k
        dense_theory_curve.append({"nu": nu_th, "theory_sample_mse": th_t})

    # Exact exogenous GARCH(1,1) moments: omega=0.08, a=0.22, b=0.70 => gamma_sigma = 192/71, rho_g = 0.92
    gamma_sig_exact = 192.0 / 71.0
    rho_g = 0.92
    lag_sum = sum((n_k - h) * (gamma_sig_exact - 1.0) * (rho_g**h) for h in range(1, n_k))
    lag_addon = (2.0 * tr_s2k / (n_k**2)) * lag_sum

    garch_lag_rows: list[dict[str, Any]] = []
    for lbl_g, disp_g, kap_g in [
        ("garch_gaussian", "Exo-GARCH + Gaussian ($\\nu=\\infty$)", 3.0),
        ("garch_t10", "Exo-GARCH + Student-$t_{10}$ ($\\kappa_{10}=4$)", 4.0),
    ]:
        gr = kurt_by_lbl[lbl_g]
        th_iid = ((kap_g / 3.0) * (tr_sk**2) + (2.0 * kap_g / 3.0 - 1.0) * tr_s2k) / n_k
        th_diag = (
            (gamma_sig_exact * kap_g / 3.0) * (tr_sk**2)
            + (2.0 * gamma_sig_exact * kap_g / 3.0 - 1.0) * tr_s2k
        ) / n_k
        th_full = th_diag + lag_addon
        rel_full = 100.0 * (gr["sample_mse"]["mean"] - th_full) / th_full
        garch_lag_rows.append(
            {
                "label": lbl_g,
                "display_name": disp_g,
                "kappa_nu": kap_g,
                "gamma_sigma_exact": gamma_sig_exact,
                "lag_variance_addon": lag_addon,
                "theory_iid_mse": th_iid,
                "theory_diag_only_mse": th_diag,
                "theory_full_eq7_mse": th_full,
                "rel_diff_vs_full_pct": rel_full,
                "sample_mse": gr["sample_mse"],
                "rt_pilot_mse": gr["rt_pilot_mse"],
            }
        )

    # OLS log-log slopes for fixed-alpha concentration scaling
    slopes_conc: dict[str, float] = {}
    for a_str, a_val in [("0.20", 0.20), ("0.40", 0.40)]:
        sub = sorted([r for r in fut_conc if abs(r["alpha"] - a_val) < 1e-6], key=lambda d: d["n"])
        lx = np.log(np.array([r["n"] for r in sub], dtype=np.float64))
        ly = np.log(np.array([r["mse_to_pop_fixed_point"]["mean"] for r in sub], dtype=np.float64))
        slope = float(np.polyfit(lx, ly, 1)[0])
        slopes_conc[a_str] = slope

    mc_by_key = {c["task_id"]: c for c in fut_mc}
    emp_by_id = {e["regime_id"]: e for e in fut_emp}

    def _summarize_table_family_multiplicity(regime_ids: list[str]) -> dict[str, Any]:
        p_fam: dict[str, float] = {}
        vdiff_fam: dict[str, float] = {}
        for rid in regime_ids:
            ests = emp_by_id[rid]["estimators"]
            for ek in EMP_EST_KEYS:
                if ek == "lw":
                    continue
                ckey = f"{rid}:{ek}"
                b_dict = ests[ek]["block_bootstrap_vs_lw"]
                p_fam[ckey] = float(b_dict["p_value"])
                vdiff_fam[ckey] = float(b_dict["var_diff_ann_pct2"])

        adj = _apply_multiplicity_adjustments(p_fam, alpha=0.05)
        raw_low, raw_high = [], []
        bh_low, bh_high = [], []
        bonf_low, bonf_high = [], []
        for ckey, info in adj.items():
            rid, ek = ckey.split(":", 1)
            b_dict = emp_by_id[rid]["estimators"][ek]["block_bootstrap_vs_lw"]
            b_dict["p_bh_table_family"] = float(info["p_bh"])
            b_dict["reject_bh_005_table_family"] = bool(info["reject_bh_005"])
            b_dict["p_bonf_table_family"] = float(info["p_bonf"])
            b_dict["reject_bonf_005_table_family"] = bool(info["reject_bonf_005"])

            is_low = vdiff_fam[ckey] < 0.0
            if p_fam[ckey] <= 0.05:
                (raw_low if is_low else raw_high).append(ckey)
            if info["reject_bh_005"]:
                (bh_low if is_low else bh_high).append(ckey)
            if info["reject_bonf_005"]:
                (bonf_low if is_low else bonf_high).append(ckey)

        within_bh_tot = sum(
            int(emp_by_id[rid]["multiplicity_within_regime_m9"]["bh_q005_rejections_count"])
            for rid in regime_ids
        )
        within_bonf_tot = sum(
            int(emp_by_id[rid]["multiplicity_within_regime_m9"]["bonferroni_005_rejections_count"])
            for rid in regime_ids
        )
        within_bh_low = [
            f"{rid}:{ek}"
            for rid in regime_ids
            for ek in emp_by_id[rid]["multiplicity_within_regime_m9"]["bh_q005_lower_var_survivors"]
        ]
        within_bonf_low = [
            f"{rid}:{ek}"
            for rid in regime_ids
            for ek in emp_by_id[rid]["multiplicity_within_regime_m9"]["bonferroni_005_lower_var_survivors"]
        ]
        return {
            "n_contrasts": len(p_fam),
            "raw_p_le_005_count": len(raw_low) + len(raw_high),
            "raw_p_le_005_lower_var_count": len(raw_low),
            "raw_p_le_005_higher_var_count": len(raw_high),
            "raw_p_le_005_lower_var": raw_low,
            "raw_p_le_005_higher_var": raw_high,
            "bh_q005_rejections_count": len(bh_low) + len(bh_high),
            "bh_q005_lower_var_count": len(bh_low),
            "bh_q005_higher_var_count": len(bh_high),
            "bh_q005_lower_var_survivors": bh_low,
            "bh_q005_higher_var_rejections": bh_high,
            "bonferroni_005_rejections_count": len(bonf_low) + len(bonf_high),
            "bonferroni_005_lower_var_count": len(bonf_low),
            "bonferroni_005_higher_var_count": len(bonf_high),
            "bonferroni_005_lower_var_survivors": bonf_low,
            "bonferroni_005_higher_var_rejections": bonf_high,
            "within_regime_m9_bh_total": within_bh_tot,
            "within_regime_m9_bh_lower_var_survivors": within_bh_low,
            "within_regime_m9_bonf_total": within_bonf_tot,
            "within_regime_m9_bonf_lower_var_survivors": within_bonf_low,
        }

    monthly_mult = _summarize_table_family_multiplicity(
        ["kf49_n252_m21", "kf49_n120_m21", "kf49_n40_m21", "kf100_n252_m21", "kf100_n63_m21"]
    )
    weekly_mult = _summarize_table_family_multiplicity(
        ["kf49_n120_w5", "kf49_n40_w5", "kf100_n63_w5"]
    )

    elapsed_s = time.perf_counter() - t0
    return {
        "paper_id": "TC-WP-2026-03",
        "version": "2.1.0",
        "rng_algorithm": "PCG64",
        "master_seed": MASTER_SEED,
        "max_workers": MAX_WORKERS,
        "solver_spec": {
            "single_thread_blas_guard": True,
            "unit_direction_prenormalization": True,
            "linear_solver": "Cholesky forward triangular substitution (scipy.linalg.cholesky + solve_triangular)",
            "relative_frobenius_tolerance": RT_REL_TOL,
            "max_iterations": RT_MAX_ITER,
            "vanishing_floor_formula": "min(0.99, 1e-3 / sqrt(n_eff))",
            "spd_gmv_artificial_ridge": 0.0,
            "singular_sample_pseudoinverse_rel_cutoff": PSEUDOINV_REL_CUTOFF,
            "empirical_rt_cv_fold_training_centering": True,
        },
        "runtime_seconds": elapsed_s,
        "exp1_kurtosis_and_garch": {
            "p": p_k,
            "n": n_k,
            "replications_M": m_k,
            "tail_table_rows": tail_table_rows,
            "dense_nu_mc_points": dense_nu_mc_points,
            "dense_theory_curve": dense_theory_curve,
            "garch_lag_validation_rows": garch_lag_rows,
        },
        "exp2_mc_cells_by_key": mc_by_key,
        "exp3_singular_ablation": fut_abl,
        "exp3_coercivity_separation": coercivity_sep,
        "exp4_concentration_scaling": {
            "p": p_conc,
            "population_kappa": 4.0,
            "distribution": "t_3.2",
            "log_log_slopes": slopes_conc,
            "rows": fut_conc,
        },
        "exp4_figure2": fig2_data,
        "exp5_empirical_gmv": {
            "datasets_manifest": {
                k: {
                    "subset_csv_file": pub_ds[k]["meta"]["subset_csv_file"],
                    "subset_csv_sha256": pub_ds[k]["meta"]["subset_csv_sha256"],
                    "n_assets": pub_ds[k]["meta"]["n_assets"],
                    "n_trading_days": pub_ds[k]["meta"]["n_trading_days"],
                    "dropped_columns": pub_ds[k]["meta"]["hygiene"]["dropped_columns"],
                }
                for k in ("kf49", "kf100")
            },
            "multiplicity_accounting": {
                "monthly_45_contrasts": monthly_mult,
                "weekly_27_contrasts": weekly_mult,
            },
            "regimes_by_id": emp_by_id,
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if "--render-tables-only" in args or "--render-only" in args:
        results = json.loads(RESULTS_JSON_PATH.read_text(encoding="utf-8"))
        TABLES_TEX_PATH.write_text(build_latex_tables(results), encoding="utf-8")
        FIGURES_TEX_PATH.write_text(build_latex_figures(results), encoding="utf-8")
        print(
            f"Rendered {TABLES_TEX_PATH.name} and {FIGURES_TEX_PATH.name} "
            f"from {RESULTS_JSON_PATH.name}."
        )
        return 0

    results = run_all_experiments()
    RESULTS_JSON_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    TABLES_TEX_PATH.write_text(build_latex_tables(results), encoding="utf-8")
    FIGURES_TEX_PATH.write_text(build_latex_figures(results), encoding="utf-8")
    print(
        f"Completed simulate_wp03.py in {results['runtime_seconds']:.1f}s "
        f"(max_workers={MAX_WORKERS}). Wrote {RESULTS_JSON_PATH.name}, "
        f"{TABLES_TEX_PATH.name}, and {FIGURES_TEX_PATH.name}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
