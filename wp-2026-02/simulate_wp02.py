#!/usr/bin/env python3
r"""
Deterministic Monte Carlo & Empirical Suite for Working Paper TC-WP-2026-02 (v2.1):
"Confounded Lead-Lag Identification under Latent Markov Regime Switching:
 Minimax Risk Bounds and Regime-Invariant Projections"

Author: Transfinite Capital Research (contact@transfinitecapital.com)
Website: https://transfinitecapital.com

Generates:
  1. results_wp02.json   (full double-precision metrics + diagnostics)
  2. tables_wp02.tex     (LaTeX Tables 1-4)
  3. figures_wp02.tex    (LaTeX/PGFPlots Figures 1-2 in strict monochrome + #D52B1E)
  4. empirical_wp02.tex  (LaTeX Tables 5-7 + Figure 3 on 2000-2024 public VIX/FF49 data)
  5. macros_wp02.tex     (exact prose summary macros \input by TC-WP-2026-02.tex)
"""

from __future__ import annotations

import os

# Enforce single-threaded BLAS/OpenMP inside every process before importing numpy/scipy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy import stats

MASTER_SEED = 202602
FORENSIC_SIGN_SEED = 20260221
MAX_WORKERS_CAP = 6
Z_CRIT_975 = float(stats.norm.ppf(0.975))
CHI2_CRIT_95 = float(stats.chi2.ppf(0.95, df=1))


# =============================================================================
# 1. Exact Theoretical Formulas (Propositions 2.2, 2.4, 3.1 & Theorem 3.2)
# =============================================================================


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    """Compute unique strictly positive stationary distribution pi (pi^T P = pi^T, sum pi = 1)."""
    K = P.shape[0]
    A = P.T - np.eye(K, dtype=np.float64)
    A[-1, :] = 1.0
    rhs = np.zeros(K, dtype=np.float64)
    rhs[-1] = 1.0
    pi = np.linalg.solve(A, rhs)
    pi = np.maximum(pi, 1e-15)
    pi /= float(np.sum(pi))
    if not np.allclose(pi @ P, pi, atol=1e-10):
        raise RuntimeError(f"Stationary distribution check failed for P:\n{P}\npi={pi}")
    return pi


def reversible_spectrum(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Spectral decomposition of pi-reversible transition matrix P:
    returns (pi, eigenvalues_desc, Psi) where Psi[:, m] = psi_{m+1} satisfies
    P psi = lambda psi and psi_m^T diag(pi) psi_l = delta_{ml}.
    """
    pi = stationary_distribution(P)
    sqrt_pi = np.sqrt(pi)
    inv_sqrt_pi = 1.0 / sqrt_pi
    sym_mat = (sqrt_pi[:, None] * P) * inv_sqrt_pi[None, :]
    sym_mat = 0.5 * (sym_mat + sym_mat.T)
    evals, u_vecs = np.linalg.eigh(sym_mat)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    u_vecs = u_vecs[:, order]
    psi = inv_sqrt_pi[:, None] * u_vecs
    if float(np.sum(pi * psi[:, 0])) < 0.0:
        psi[:, 0] *= -1.0
    return pi, evals, psi


def theoretical_biases_and_bounds(
    P: np.ndarray,
    mu_x: np.ndarray,
    mu_y: np.ndarray,
    gamma_y: np.ndarray,
    sigma_u: np.ndarray,
    sigma_v: np.ndarray,
    T: int,
    contemporaneous_twostate: bool = False,
) -> dict[str, float]:
    """Compute exact Prop. 2.2 biases, Prop. 3.1 submodel LB, and Thm. 3.2 two-point LB."""
    pi, evals, psi = reversible_spectrum(P)
    K = len(pi)
    mu_x_tilde = mu_x - float(pi @ mu_x)
    mu_y_tilde = mu_y - float(pi @ mu_y)
    gamma_y_tilde = gamma_y - float(pi @ gamma_y)

    a = np.array([float(psi[:, m] @ (pi * mu_x_tilde)) for m in range(1, K)])
    b = np.array([float(psi[:, m] @ (pi * mu_y_tilde)) for m in range(1, K)])
    c = np.array([float(psi[:, m] @ (pi * gamma_y_tilde)) for m in range(1, K)])
    lam = evals[1:]

    sigma_u2_bar = float(pi @ (sigma_u**2))
    sigma_v2_bar = float(pi @ (sigma_v**2))
    d_x = float(np.sum(a**2) + sigma_u2_bar)

    bias_ols = float(np.sum(a * (lam * b + c)) / d_x)
    num_fd = float(np.sum(a * (2.0 * (1.0 - lam) * c - ((1.0 - lam) ** 2) * b)))
    den_fd = float(2.0 * np.sum((1.0 - lam) * (a**2)) + 2.0 * sigma_u2_bar)
    bias_fd = num_fd / den_fd

    submodel_rmse_lb = math.sqrt(float(np.min(sigma_v**2)) / (float(np.max(sigma_u**2)) * max(1, T - 3)))
    if np.allclose(sigma_u, sigma_u[0]) and np.allclose(sigma_v, sigma_v[0]):
        submodel_rmse_lb = math.sqrt(float(sigma_v[0] ** 2) / (float(sigma_u[0] ** 2) * max(1, T - 3)))

    if contemporaneous_twostate and K == 2 and np.allclose(gamma_y, 0.0):
        delta_mu_x = abs(float(mu_x[1] - mu_x[0]))
        lam2 = float(evals[1])
        i_eff = ((1.0 - lam2**2) * float(pi[0] * pi[1]) * (delta_mu_x**2) + sigma_u2_bar) / sigma_v2_bar
        twopoint_rmse_lb = math.sqrt(2.0 / (27.0 * T * i_eff))
        info_val = i_eff
    else:
        ratio_mat = (sigma_u**2)[:, None] / (sigma_v**2)[None, :]
        i_lag = float(np.sum((pi[:, None] * P) * ratio_mat))
        twopoint_rmse_lb = math.sqrt(2.0 / (27.0 * T * i_lag))
        info_val = i_lag

    v_rip = float(np.sum(pi * (sigma_u**2) * (sigma_v**2))) / (sigma_u2_bar**2)
    v_gls = 1.0 / float(np.sum(pi * (sigma_u**2) / (sigma_v**2)))

    return {
        "lambda_2": float(evals[1]),
        "bias_ols": bias_ols,
        "bias_fd": bias_fd,
        "submodel_rmse_lb": submodel_rmse_lb,
        "twopoint_rmse_lb": twopoint_rmse_lb,
        "info_contrast": info_val,
        "asymp_se_rip": math.sqrt(v_rip / T),
        "asymp_se_gls": math.sqrt(v_gls / T),
    }


def theoretical_lp_bias(
    P: np.ndarray,
    mu_x: np.ndarray,
    mu_y: np.ndarray,
    gamma_y: np.ndarray,
    sigma_u: np.ndarray,
    h: int,
) -> float:
    """Exact h-step local-projection bias under beta* = 0 (Proposition 2.4)."""
    pi, evals, psi = reversible_spectrum(P)
    K = len(pi)
    mu_x_tilde = mu_x - float(pi @ mu_x)
    mu_y_tilde = mu_y - float(pi @ mu_y)
    gamma_y_tilde = gamma_y - float(pi @ gamma_y)
    a = np.array([float(psi[:, m] @ (pi * mu_x_tilde)) for m in range(1, K)])
    b = np.array([float(psi[:, m] @ (pi * mu_y_tilde)) for m in range(1, K)])
    c = np.array([float(psi[:, m] @ (pi * gamma_y_tilde)) for m in range(1, K)])
    lam = evals[1:]
    sigma_u2_bar = float(pi @ (sigma_u**2))
    d_x = float(np.sum(a**2) + sigma_u2_bar)
    return float(np.sum(a * ((lam**h) * b + (lam ** (h - 1)) * c)) / d_x)


# =============================================================================
# 2. Data-Generating Process (Eq. (2a)-(2b) & GARCH Stress Extensions)
# =============================================================================


def build_threestate_generator() -> np.ndarray:
    """
    Reversible 3-state CTMC generator Q_0 with stationary distribution
    pi = (0.30, 0.40, 0.30)^T and spectrum {0, -1.2, -2.0}.
    """
    return np.array(
        [
            [-1.0, 0.8, 0.2],
            [0.6, -1.2, 0.6],
            [0.2, 0.8, -1.0],
        ],
        dtype=np.float64,
    )


def build_twostate_P(p11: float, p22: float | None = None) -> np.ndarray:
    p22_val = p11 if p22 is None else p22
    return np.array([[p11, 1.0 - p11], [1.0 - p22_val, p22_val]], dtype=np.float64)


def build_threestate_P(p11: float) -> np.ndarray:
    q = 1.0 - p11
    return np.eye(3, dtype=np.float64) + q * build_threestate_generator()


def simulate_markov_chain(rng: np.random.Generator, P: np.ndarray, T: int, pi: np.ndarray) -> np.ndarray:
    """Simulate S_{0:T} (length T+1) initialized at stationary distribution pi."""
    K = len(pi)
    cdf_P = np.cumsum(P, axis=1)
    cdf_P[:, -1] = 1.0
    S = np.empty(T + 1, dtype=np.int64)
    u_init = float(rng.random())
    S[0] = min(K - 1, int(np.searchsorted(np.cumsum(pi), u_init, side="right")))
    unifs = rng.random(T)
    cur = S[0]
    for t in range(1, T + 1):
        row_cdf = cdf_P[cur]
        u_t = unifs[t - 1]
        if K == 2:
            nxt = 0 if u_t < row_cdf[0] else 1
        elif K == 3:
            nxt = 0 if u_t < row_cdf[0] else (1 if u_t < row_cdf[1] else 2)
        else:
            nxt = min(K - 1, int(np.searchsorted(row_cdf, u_t, side="right")))
        S[t] = nxt
        cur = nxt
    return S


def simulate_garch_unit_shocks(
    rng: np.random.Generator,
    n: int,
    df: float,
    omega: float,
    alpha_g: float,
    beta_g: float,
    burn: int = 100,
) -> np.ndarray:
    """Simulate unit-scale GARCH(1,1) series with standardized Student-t_df innovations."""
    total = n + burn
    raw_t = rng.standard_t(df=df, size=total)
    scale_t = math.sqrt((df - 2.0) / df)
    eps = raw_t * scale_t
    out = np.empty(total, dtype=np.float64)
    h2 = omega / max(1e-4, 1.0 - alpha_g - beta_g)
    for i in range(total):
        val = math.sqrt(h2) * eps[i]
        out[i] = val
        h2 = omega + alpha_g * (val * val) + beta_g * h2
    return out[burn:]


def generate_trajectory(
    rng: np.random.Generator,
    P: np.ndarray,
    pi: np.ndarray,
    mu_x: np.ndarray,
    mu_y: np.ndarray,
    gamma_y: np.ndarray,
    sigma_u: np.ndarray,
    sigma_v: np.ndarray,
    T: int,
    innovation_kind: str = "gaussian",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate paired (S_{0:T}, X_{0:T}, Y_{1:T}(beta*=0)).
    For any beta*, Y_t(beta*) = Y_t(0) + beta* * X_{t-1}.
    """
    S = simulate_markov_chain(rng, P, T, pi)
    if innovation_kind == "gaussian":
        z_u = rng.standard_normal(T + 1)
        z_v = rng.standard_normal(T)
    elif innovation_kind == "t6_garch":
        z_u = simulate_garch_unit_shocks(rng, T + 1, df=6.0, omega=0.06, alpha_g=0.06, beta_g=0.88)
        z_v = simulate_garch_unit_shocks(rng, T, df=6.0, omega=0.06, alpha_g=0.06, beta_g=0.88)
    elif innovation_kind == "t4_garch":
        z_u = simulate_garch_unit_shocks(rng, T + 1, df=4.0, omega=0.10, alpha_g=0.18, beta_g=0.72)
        z_v = simulate_garch_unit_shocks(rng, T, df=4.0, omega=0.10, alpha_g=0.18, beta_g=0.72)
    else:
        raise ValueError(f"Unknown innovation_kind: {innovation_kind}")

    u = sigma_u[S] * z_u
    v = sigma_v[S[1:]] * z_v
    X = mu_x[S] + u
    Y0 = mu_y[S[1:]] + gamma_y[S[:-1]] + v
    return S, X, Y0


# =============================================================================
# 3. Definition 4.1: Unified Single-Window Signed-MOSUM, RIP-WLS & Split Wald
# =============================================================================


def block_median_sigma_u(X: np.ndarray) -> float:
    """
    Definition 4.1 Step 1: Block-median first-difference variance scale estimator
    with m_T = max(6, floor(T^{2/5})) and B_T = max(1, floor(T / m_T)).
    """
    dx = np.diff(X)
    T = len(dx)
    if T < 6:
        return float("nan")
    m_T = max(6, int(math.floor(T ** 0.4)))
    m_T = min(m_T, T)
    B_T = max(1, T // m_T)
    blocks = dx[: B_T * m_T].reshape(B_T, m_T)
    s2 = np.sum(blocks * blocks, axis=1) / (2.0 * m_T)
    med_s2 = float(np.median(s2))
    if not math.isfinite(med_s2) or med_s2 <= 0.0:
        return float("nan")
    return math.sqrt(med_s2)


def mosum_detect_breaks(
    X: np.ndarray,
    w_T: int | None = None,
    tau_T: float | None = None,
) -> tuple[float, int, float, list[int]]:
    """
    Definition 4.1 Steps 1-2: Signed single-window MOSUM detector with same-sign
    radius-w_T local-maximum peak selection and smallest-index tie-breaking.
    Section 5.1 constants: w_T = max(4, ceil(0.90 log T)), tau_T = sqrt(2.20 log T).
    """
    T = len(X) - 1
    sigma_u_hat = block_median_sigma_u(X)
    if w_T is None:
        w_T = max(4, int(math.ceil(0.90 * math.log(max(4, T)))))
    if tau_T is None:
        tau_T = math.sqrt(2.20 * math.log(max(4, T)))

    if not math.isfinite(sigma_u_hat) or sigma_u_hat <= 0.0 or 2 * w_T > T + 1:
        return sigma_u_hat, w_T, tau_T, []

    csum = np.empty(T + 2, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(X, out=csum[1:])

    s_grid = np.arange(w_T, T + 2 - w_T, dtype=np.int64)
    right_mean = (csum[s_grid + w_T] - csum[s_grid]) / float(w_T)
    left_mean = (csum[s_grid] - csum[s_grid - w_T]) / float(w_T)
    G_vals = math.sqrt(0.5 * w_T) * (right_mean - left_mean) / sigma_u_hat
    D_vals = np.abs(G_vals)
    Sgn_vals = np.where(G_vals >= 0.0, 1, -1)

    exceed = np.flatnonzero(D_vals > tau_T)
    if len(exceed) == 0:
        return sigma_u_hat, w_T, tau_T, []

    selected: list[int] = []
    n_grid = len(s_grid)
    for idx in exceed:
        d_cur = float(D_vals[idx])
        sgn_cur = int(Sgn_vals[idx])
        lo = max(0, int(idx) - w_T)
        hi = min(n_grid, int(idx) + w_T + 1)
        is_peak = True
        for j in range(lo, hi):
            if j == idx or int(Sgn_vals[j]) != sgn_cur:
                continue
            d_other = float(D_vals[j])
            if d_other > d_cur or (d_other == d_cur and j < idx):
                is_peak = False
                break
        if is_peak:
            selected.append(int(s_grid[idx]))

    return sigma_u_hat, w_T, tau_T, selected


def half_open_trimmed_segments(
    T: int,
    interior_breaks: list[int],
    h: int = 1,
    h_T: int = 2,
    min_seg_len: int = 3,
) -> list[tuple[int, int]]:
    """
    Definition 4.1 Step 3 (Eq. (21)): Half-open transition-boundary excision
    uniform across all h_T >= 0.
    """
    N_h = T - h + 1
    if N_h < min_seg_len:
        return []
    taus = [0] + sorted(int(b) for b in interior_breaks if 1 <= int(b) <= T) + [T + 1]
    M_hat = len(taus) - 1
    active: list[tuple[int, int]] = []
    for m in range(1, M_hat + 1):
        t_lo = taus[m - 1] + (h_T if m > 1 else 0) + 1
        t_hi = min(N_h, taus[m] - h - (h_T if m < M_hat else 0))
        seg_len = t_hi - t_lo + 1
        if seg_len >= min_seg_len:
            active.append((t_lo - 1, t_hi))
    return active


def rip_project_from_segments(
    x_reg: np.ndarray,
    y_reg: np.ndarray,
    active_segments: list[tuple[int, int]],
    T_total: int,
    compute_wls: bool = True,
    compute_split_wald: bool = True,
    eta_split: float = 0.10,
    hac_lags: int = 0,
    controls: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Definition 4.1 Steps 4-5: Within-segment orthogonal projection (RIP-MOSUM),
    feasible segment-weighted GLS (RIP-WLS), and conditional split-environment Wald test.
    Zero undocumented fallbacks.
    """
    out: dict[str, Any] = {
        "valid": False,
        "beta": float("nan"),
        "se": float("nan"),
        "t_stat": float("nan"),
        "n_ret": 0,
        "n_seg": len(active_segments),
        "wls_valid": False,
        "wls_beta": float("nan"),
        "wls_se": float("nan"),
        "wls_t_stat": float("nan"),
        "valid_split": False,
        "w_inv": float("nan"),
        "w_inv_pval": float("nan"),
    }
    if len(active_segments) == 0:
        return out

    n_ret = sum(hi - lo for lo, hi in active_segments)
    k_ctrl = 0 if controls is None else int(controls.shape[1])
    dof = n_ret - len(active_segments) - 1 - k_ctrl
    out["n_ret"] = n_ret
    if dof <= 1:
        return out

    x_tilde_parts: list[np.ndarray] = []
    y_tilde_parts: list[np.ndarray] = []
    c_tilde_parts: list[np.ndarray] = []
    seg_means_x: list[float] = []
    seg_lengths: list[int] = []

    for lo, hi in active_segments:
        xs = x_reg[lo:hi]
        ys = y_reg[lo:hi]
        mx = float(np.mean(xs))
        my = float(np.mean(ys))
        x_tilde_parts.append(xs - mx)
        y_tilde_parts.append(ys - my)
        seg_means_x.append(mx)
        seg_lengths.append(hi - lo)
        if controls is not None:
            cs = controls[lo:hi]
            c_tilde_parts.append(cs - np.mean(cs, axis=0, keepdims=True))

    xt_all = np.concatenate(x_tilde_parts)
    yt_all = np.concatenate(y_tilde_parts)

    if controls is not None and k_ctrl > 0:
        ct_all = np.concatenate(c_tilde_parts, axis=0)
        ctc = ct_all.T @ ct_all
        if np.linalg.matrix_rank(ctc) < k_ctrl:
            return out
        proj_x = np.linalg.solve(ctc, ct_all.T @ xt_all)
        proj_y = np.linalg.solve(ctc, ct_all.T @ yt_all)
        xt_eff = xt_all - ct_all @ proj_x
        yt_eff = yt_all - ct_all @ proj_y
    else:
        xt_eff = xt_all
        yt_eff = yt_all

    q_t = float(np.dot(xt_eff, xt_eff))
    if not math.isfinite(q_t) or q_t <= 0.0:
        return out

    beta_hat = float(np.dot(xt_eff, yt_eff)) / q_t
    resid = yt_eff - beta_hat * xt_eff
    scores = xt_eff * resid

    if hac_lags <= 0:
        meat = float(np.dot(scores, scores)) * (float(n_ret) / float(dof))
    else:
        omega0 = float(np.dot(scores, scores))
        meat_raw = omega0
        max_l = min(hac_lags, n_ret - 1)
        for lag in range(1, max_l + 1):
            w_l = 1.0 - float(lag) / float(max_l + 1)
            meat_raw += 2.0 * w_l * float(np.dot(scores[lag:], scores[:-lag]))
        if meat_raw <= 0.0:
            meat_raw = omega0
        meat = meat_raw * (float(n_ret) / float(dof))

    se2 = meat / (q_t * q_t)
    if not math.isfinite(se2) or se2 <= 0.0:
        return out

    se_hat = math.sqrt(se2)
    out["valid"] = True
    out["beta"] = beta_hat
    out["se"] = se_hat
    out["t_stat"] = beta_hat / se_hat

    if compute_wls:
        wls_indices: list[int] = []
        wls_weights: list[float] = []
        offset = 0
        seg_slices_in_concat: list[tuple[int, int]] = []
        for idx_s, slen in enumerate(seg_lengths):
            seg_slices_in_concat.append((offset, offset + slen))
            if slen >= 6:
                e_seg = resid[offset : offset + slen]
                s2_m = float(np.dot(e_seg, e_seg)) / float(slen - 2)
                if math.isfinite(s2_m) and s2_m > 1e-12:
                    wls_indices.append(idx_s)
                    wls_weights.append(1.0 / s2_m)
            offset += slen

        n_wls_seg = len(wls_indices)
        if n_wls_seg >= 1:
            n_wls_obs = sum(seg_lengths[i] for i in wls_indices)
            dof_wls = n_wls_obs - n_wls_seg - 1 - k_ctrl
            if dof_wls > 1:
                num_w = 0.0
                den_w = 0.0
                for idx_s, wm in zip(wls_indices, wls_weights):
                    a0, b0 = seg_slices_in_concat[idx_s]
                    xs_e = xt_eff[a0:b0]
                    ys_e = yt_eff[a0:b0]
                    den_w += wm * float(np.dot(xs_e, xs_e))
                    num_w += wm * float(np.dot(xs_e, ys_e))
                if den_w > 0.0:
                    beta_wls = num_w / den_w
                    meat_w = 0.0
                    for idx_s, wm in zip(wls_indices, wls_weights):
                        a0, b0 = seg_slices_in_concat[idx_s]
                        xs_e = xt_eff[a0:b0]
                        ys_e = yt_eff[a0:b0]
                        es_w = ys_e - beta_wls * xs_e
                        sc_w = wm * xs_e * es_w
                        meat_w += float(np.dot(sc_w, sc_w))
                    se2_wls = (float(n_wls_obs) / float(dof_wls)) * meat_w / (den_w * den_w)
                    if math.isfinite(se2_wls) and se2_wls > 0.0:
                        se_wls = math.sqrt(se2_wls)
                        out["wls_valid"] = True
                        out["wls_beta"] = beta_wls
                        out["wls_se"] = se_wls
                        out["wls_t_stat"] = beta_wls / se_wls

    if compute_split_wald and len(active_segments) >= 2 and controls is None:
        means_arr = np.array(seg_means_x, dtype=np.float64)
        med_x = float(np.median(means_arr))
        e1 = [i for i, mv in enumerate(seg_means_x) if mv <= med_x]
        e2 = [i for i, mv in enumerate(seg_means_x) if mv > med_x]
        if len(e2) == 0:
            sorted_idx = sorted(range(len(active_segments)), key=lambda i: (seg_means_x[i], i))
            half = len(sorted_idx) // 2
            e1 = sorted_idx[:half]
            e2 = sorted_idx[half:]

        if len(e1) >= 1 and len(e2) >= 1:
            r1_n = sum(seg_lengths[i] for i in e1)
            r2_n = sum(seg_lengths[i] for i in e2)
            dof1 = r1_n - len(e1) - 1
            dof2 = r2_n - len(e2) - 1
            if (
                r1_n >= eta_split * T_total
                and r2_n >= eta_split * T_total
                and dof1 >= 2
                and dof2 >= 2
            ):
                x1 = np.concatenate([x_tilde_parts[i] for i in e1])
                y1 = np.concatenate([y_tilde_parts[i] for i in e1])
                x2 = np.concatenate([x_tilde_parts[i] for i in e2])
                y2 = np.concatenate([y_tilde_parts[i] for i in e2])
                q1 = float(np.dot(x1, x1))
                q2 = float(np.dot(x2, x2))
                if q1 > 0.0 and q2 > 0.0:
                    b1 = float(np.dot(x1, y1)) / q1
                    b2 = float(np.dot(x2, y2)) / q2
                    e1_res = y1 - b1 * x1
                    e2_res = y2 - b2 * x2
                    v1 = (float(r1_n) / float(dof1)) * float(np.dot(x1 * e1_res, x1 * e1_res)) / (q1 * q1)
                    v2 = (float(r2_n) / float(dof2)) * float(np.dot(x2 * e2_res, x2 * e2_res)) / (q2 * q2)
                    if v1 > 0.0 and v2 > 0.0 and math.isfinite(v1 + v2):
                        w_inv = ((b1 - b2) ** 2) / (v1 + v2)
                        out["valid_split"] = True
                        out["w_inv"] = w_inv
                        out["w_inv_pval"] = float(1.0 - stats.chi2.cdf(w_inv, df=1))

    return out


# =============================================================================
# 4. Competitor Suite (HAC, Andrews, FD, Block-Within, PELT, Joint-Seg, MS-EM, Oracles)
# =============================================================================


def ols_bartlett_hac(
    x: np.ndarray,
    y: np.ndarray,
    bandwidth: int | None = None,
    andrews_auto: bool = False,
    controls: np.ndarray | None = None,
) -> dict[str, Any]:
    """OLS slope on x (with intercept and optional controls) + Bartlett HAC standard error."""
    n = len(x)
    k_ctrl = 0 if controls is None else int(controls.shape[1])
    dof = n - 2 - k_ctrl
    if dof <= 1:
        return {"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan")}

    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    if controls is not None and k_ctrl > 0:
        cc = controls - np.mean(controls, axis=0, keepdims=True)
        ctc = cc.T @ cc
        if np.linalg.matrix_rank(ctc) < k_ctrl:
            return {"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan")}
        xc = xc - cc @ np.linalg.solve(ctc, cc.T @ xc)
        yc = yc - cc @ np.linalg.solve(ctc, cc.T @ yc)

    sxx = float(np.dot(xc, xc))
    if sxx <= 0.0:
        return {"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan")}

    beta = float(np.dot(xc, yc)) / sxx
    resid = yc - beta * xc
    g = xc * resid

    if andrews_auto:
        denom_ar = float(np.dot(g[:-1], g[:-1]))
        if denom_ar > 1e-16:
            rho = max(-0.995, min(0.995, float(np.dot(g[1:], g[:-1])) / denom_ar))
        else:
            rho = 0.0
        alpha1 = (4.0 * rho * rho) / (((1.0 - rho) ** 2) * ((1.0 + rho) ** 2))
        L = min(n // 4, max(1, int(math.floor(1.1447 * ((alpha1 * n) ** (1.0 / 3.0))))))
    else:
        L = int(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))) if bandwidth is None else int(bandwidth)

    omega0 = float(np.dot(g, g))
    meat_raw = omega0
    max_l = min(max(0, L), n - 1)
    for lag in range(1, max_l + 1):
        w_l = 1.0 - float(lag) / float(max_l + 1)
        meat_raw += 2.0 * w_l * float(np.dot(g[lag:], g[:-lag]))
    if meat_raw <= 0.0:
        meat_raw = omega0

    se2 = (float(n) / float(dof)) * meat_raw / (sxx * sxx)
    if not math.isfinite(se2) or se2 <= 0.0:
        return {"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan")}
    se = math.sqrt(se2)
    return {"valid": True, "beta": beta, "se": se, "t_stat": beta / se, "bandwidth": L}


def fd_hac_estimator(X: np.ndarray, Y: np.ndarray) -> dict[str, Any]:
    """First-differenced OLS (Eq. (4)) with Bartlett HAC bandwidth max(2, L_NW // 2)."""
    T = len(Y)
    dx = X[1:T] - X[0 : T - 1]
    dy = Y[1:T] - Y[0 : T - 1]
    l_nw = int(math.floor(4.0 * ((T / 100.0) ** (2.0 / 9.0))))
    l_fd = max(2, l_nw // 2)
    return ols_bartlett_hac(dx, dy, bandwidth=l_fd, andrews_auto=False)


def block_within_estimator(
    x_reg: np.ndarray,
    y_reg: np.ndarray,
    controls: np.ndarray | None = None,
    hac_lags: int = 0,
) -> dict[str, Any]:
    """Deterministic growing-block within-group OLS with block length L_T = ceil(2.5 log T)."""
    n = len(x_reg)
    L_T = max(4, int(math.ceil(2.5 * math.log(max(4, n)))))
    segs: list[tuple[int, int]] = []
    pos = 0
    while pos < n:
        end = min(n, pos + L_T)
        if end - pos >= 3:
            segs.append((pos, end))
        pos = end
    return rip_project_from_segments(
        x_reg,
        y_reg,
        segs,
        T_total=n,
        compute_wls=False,
        compute_split_wald=False,
        hac_lags=hac_lags,
        controls=controls,
    )


def pelt_l2_changepoints(series_2d: np.ndarray, penalty: float) -> list[int]:
    """
    Exact pruned dynamic programming (PELT, Killick et al. 2012, Theorem 3.1)
    for d-dimensional piecewise-constant L2 mean cost with min_len = 1.
    """
    N, d = series_2d.shape
    if N <= 2 or not math.isfinite(penalty) or penalty <= 0.0:
        return []

    cs1 = np.zeros((N + 1, d), dtype=np.float64)
    cs2 = np.zeros(N + 1, dtype=np.float64)
    np.cumsum(series_2d, axis=0, out=cs1[1:])
    np.cumsum(np.sum(series_2d * series_2d, axis=1), out=cs2[1:])

    F = np.empty(N + 1, dtype=np.float64)
    F[0] = -penalty
    prev_cp = np.zeros(N + 1, dtype=np.int64)
    R = np.array([0], dtype=np.int64)

    for t in range(1, N + 1):
        lengths = (t - R).astype(np.float64)
        diff1 = cs1[t] - cs1[R]
        seg_costs = np.maximum(0.0, (cs2[t] - cs2[R]) - np.sum(diff1 * diff1, axis=1) / lengths)
        totals = F[R] + seg_costs
        cand_vals = totals + penalty
        best_i = int(np.argmin(cand_vals))
        f_t = float(cand_vals[best_i])
        F[t] = f_t
        prev_cp[t] = R[best_i]
        keep_mask = totals <= (f_t + 1e-11)
        R = np.append(R[keep_mask], t)

    splits: list[int] = []
    cur = int(prev_cp[N])
    while cur > 0:
        splits.append(cur)
        cur = int(prev_cp[cur])
    splits.reverse()
    return splits


def verify_pelt_exactness_unit_test() -> None:
    """Self-test at startup: verify pruned PELT matches unpruned O(N^2) DP."""
    rng = np.random.default_rng(12345)
    z = rng.standard_normal((90, 2))
    z[30:60, 0] += 3.0
    z[60:, 1] -= 2.5
    pen = 8.5
    cp_pruned = pelt_l2_changepoints(z, pen)

    N = z.shape[0]
    cs1 = np.vstack([np.zeros((1, 2)), np.cumsum(z, axis=0)])
    cs2 = np.concatenate([[0.0], np.cumsum(np.sum(z * z, axis=1))])
    F_exact = np.full(N + 1, np.inf)
    F_exact[0] = -pen
    prev_exact = np.zeros(N + 1, dtype=np.int64)
    for t in range(1, N + 1):
        for s in range(t):
            d1 = cs1[t] - cs1[s]
            c_st = max(0.0, float((cs2[t] - cs2[s]) - np.dot(d1, d1) / (t - s)))
            val = F_exact[s] + c_st + pen
            if val < F_exact[t] - 1e-13:
                F_exact[t] = val
                prev_exact[t] = s
    cp_exact: list[int] = []
    cur = int(prev_exact[N])
    while cur > 0:
        cp_exact.append(cur)
        cur = int(prev_exact[cur])
    cp_exact.reverse()
    if cp_pruned != cp_exact:
        raise RuntimeError(f"PELT pruning unit check failed: {cp_pruned} vs {cp_exact}")


def rip_pelt_breaks(X: np.ndarray) -> tuple[float, list[int]]:
    """Regressor-only PELT on X_{0:T} with penalty 2.10 * sigma_u_hat^2 * log(T + 1)."""
    T = len(X) - 1
    sigma_u_hat = block_median_sigma_u(X)
    if not math.isfinite(sigma_u_hat) or sigma_u_hat <= 0.0:
        return sigma_u_hat, []
    pen = 2.10 * (sigma_u_hat**2) * math.log(float(T + 1))
    breaks = pelt_l2_changepoints(X[:, None], pen)
    return sigma_u_hat, breaks


def joint_seg_estimator(X: np.ndarray, Y: np.ndarray) -> dict[str, Any]:
    """Joint penalized dynamic-programming segmentation on standardized (X_{t-1}, Y_t)."""
    T = len(Y)
    x_reg = X[:-1]
    sx = block_median_sigma_u(X)
    sy = block_median_sigma_u(np.concatenate([[Y[0]], Y]))
    if not (math.isfinite(sx) and sx > 0.0):
        sx = float(np.std(x_reg))
    if not (math.isfinite(sy) and sy > 0.0):
        sy = float(np.std(Y))
    if sx <= 0.0 or sy <= 0.0:
        return {"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan")}

    z_joint = np.column_stack([x_reg / sx, Y / sy])
    pen_joint = 2.0 * 2.10 * math.log(float(T + 1))
    splits = pelt_l2_changepoints(z_joint, pen_joint)
    bounds = [0] + splits + [T]
    segs = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i + 1] - bounds[i] >= 3]
    return rip_project_from_segments(
        x_reg,
        Y,
        segs,
        T_total=T,
        compute_wls=False,
        compute_split_wald=False,
    )


def _hamilton_batch_loglik(
    x_reg: np.ndarray,
    y_reg: np.ndarray,
    psi_batch: np.ndarray,
    sigmas2: np.ndarray,
    P_mat: np.ndarray,
    pi0: np.ndarray,
) -> np.ndarray:
    """
    Vectorized batch Hamilton forward filter evaluating M_pert parameter vectors
    psi_batch of shape (M_pert, K + 1) simultaneously in ONE single time-loop!
    Returns ell_mat of shape (T, M_pert).
    """
    T = len(y_reg)
    M_pert, p_dim = psi_batch.shape
    K = p_dim - 1
    alphas_b = psi_batch[:, :K]  # (M_pert, K)
    betas_b = psi_batch[:, K]    # (M_pert,)

    # resid shape: (T, M_pert, K)
    resid = y_reg[:, None, None] - alphas_b[None, :, :] - (x_reg[:, None] * betas_b[None, :])[:, :, None]
    inv_s2 = (1.0 / sigmas2)[None, None, :]
    log_c = -0.5 * np.log(2.0 * math.pi * sigmas2)[None, None, :]
    log_f = log_c - 0.5 * (resid * resid) * inv_s2  # (T, M_pert, K)

    ell_mat = np.empty((T, M_pert), dtype=np.float64)
    pred = np.broadcast_to(pi0[None, :], (M_pert, K)).copy()

    for t in range(T):
        lf_t = log_f[t]  # (M_pert, K)
        m_val = np.max(lf_t, axis=1)  # (M_pert,)
        w = pred * np.exp(lf_t - m_val[:, None])
        s_w = np.sum(w, axis=1)
        good = s_w > 1e-300
        if np.all(good):
            ell_mat[t] = m_val + np.log(s_w)
            filt = w / s_w[:, None]
        else:
            ell_mat[t] = np.where(good, m_val + np.log(np.maximum(s_w, 1e-300)), m_val - 700.0)
            filt = np.where(good[:, None], w / np.maximum(s_w[:, None], 1e-300), 1.0 / K)
        pred = filt @ P_mat

    return ell_mat


def ms_em_estimator(
    x_reg: np.ndarray,
    y_reg: np.ndarray,
    K: int,
    n_iter: int = 25,
) -> dict[str, Any]:
    """
    K-state Gaussian Hamilton filter + Kim smoother EM Markov-switching regression:
      Y_t = alpha(S_t) + beta * X_{t-1} + eps_t,
    with batched observed-data Hamilton-filter QML sandwich standard error for beta.
    """
    T = len(y_reg)
    if T < 4 * K + 4:
        return {"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan")}

    xc = x_reg - float(np.mean(x_reg))
    yc = y_reg - float(np.mean(y_reg))
    sxx = float(np.dot(xc, xc))
    if sxx <= 0.0:
        return {"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan")}
    beta = float(np.dot(xc, yc)) / sxx
    r0 = y_reg - beta * x_reg
    edges = np.quantile(r0, np.linspace(0.0, 1.0, K + 1))
    alphas = np.empty(K, dtype=np.float64)
    sigmas2 = np.empty(K, dtype=np.float64)
    base_var = max(0.05, float(np.var(r0)) / float(K))
    for k in range(K):
        mask = ((r0 >= edges[k]) & (r0 <= edges[k + 1])) if k < K - 1 else (r0 >= edges[k])
        if int(np.sum(mask)) >= 3:
            alphas[k] = float(np.mean(r0[mask]))
            sigmas2[k] = max(0.05, float(np.var(r0[mask])))
        else:
            alphas[k] = float(np.mean(r0)) + (k - 0.5 * (K - 1)) * math.sqrt(base_var)
            sigmas2[k] = base_var

    P_mat = np.full((K, K), 0.08 / max(1, K - 1), dtype=np.float64)
    np.fill_diagonal(P_mat, 0.92)
    pi0 = np.full(K, 1.0 / K, dtype=np.float64)

    filt_hist = np.empty((T, K), dtype=np.float64)
    pred_hist = np.empty((T, K), dtype=np.float64)
    gamma = np.empty((T, K), dtype=np.float64)

    for it in range(n_iter):
        beta_prev = beta
        alphas_prev = alphas.copy()

        resid = y_reg[:, None] - alphas[None, :] - beta * x_reg[:, None]
        log_f = -0.5 * (np.log(2.0 * math.pi * sigmas2)[None, :] + (resid * resid) / sigmas2[None, :])

        pred = pi0.copy()
        for t in range(T):
            pred_hist[t] = pred
            lf_t = log_f[t]
            m_val = float(lf_t[0] if (K == 2 and lf_t[0] >= lf_t[1]) else np.max(lf_t))
            w = pred * np.exp(lf_t - m_val)
            s_w = float(np.sum(w))
            filt = (w / s_w) if s_w > 1e-300 else np.full(K, 1.0 / K)
            filt_hist[t] = filt
            pred = filt @ P_mat

        gamma[T - 1] = filt_hist[T - 1]
        xi_sum = np.zeros((K, K), dtype=np.float64)
        for t in range(T - 2, -1, -1):
            denom = np.maximum(1e-300, pred_hist[t + 1])
            ratio = gamma[t + 1] / denom
            xi_t = (filt_hist[t][:, None] * P_mat) * ratio[None, :]
            s_xi = float(np.sum(xi_t))
            if s_xi > 1e-300:
                xi_t /= s_xi
            gamma[t] = np.sum(xi_t, axis=1)
            xi_sum += xi_t

        pi0 = np.clip(gamma[0], 1e-4, 1.0)
        pi0 /= float(np.sum(pi0))

        row_sums = np.maximum(1e-12, np.sum(xi_sum, axis=1, keepdims=True))
        P_mat = np.clip(xi_sum / row_sums, 1e-4, 1.0 - 1e-4)
        P_mat /= np.sum(P_mat, axis=1, keepdims=True)

        g_sums = np.maximum(1e-10, np.sum(gamma, axis=0))
        x_bars = (x_reg @ gamma) / g_sums
        y_bars = (y_reg @ gamma) / g_sums

        inv_s2 = 1.0 / sigmas2
        w_mat = gamma * inv_s2[None, :]
        dx_mat = x_reg[:, None] - x_bars[None, :]
        dy_mat = y_reg[:, None] - y_bars[None, :]
        den_b = float(np.sum(w_mat * dx_mat * dx_mat))
        num_b = float(np.sum(w_mat * dx_mat * dy_mat))
        if den_b > 1e-12:
            beta = num_b / den_b
        alphas = y_bars - beta * x_bars

        resid_new = y_reg[:, None] - alphas[None, :] - beta * x_reg[:, None]
        sigmas2 = np.maximum(1e-3, np.sum(gamma * (resid_new * resid_new), axis=0) / g_sums)

        if it >= 8 and abs(beta - beta_prev) < 1e-5 and float(np.max(np.abs(alphas - alphas_prev))) < 1e-4:
            break

    # Batched observed-data Hamilton filter numerical score & Hessian in ONE pass
    p_dim = K + 1
    psi_hat = np.concatenate([alphas, [beta]])
    eps_step = 1e-4
    pert_list = [psi_hat]
    for j in range(p_dim):
        ej = np.zeros(p_dim, dtype=np.float64)
        ej[j] = eps_step
        pert_list.append(psi_hat + ej)
        pert_list.append(psi_hat - ej)
    cross_pairs: list[tuple[int, int]] = []
    for j in range(p_dim):
        for l in range(j + 1, p_dim):
            ejl = np.zeros(p_dim, dtype=np.float64)
            ejl[j] = eps_step
            ejl[l] = eps_step
            pert_list.append(psi_hat + ejl)
            cross_pairs.append((j, l))

    psi_batch = np.vstack(pert_list)
    ell_all = _hamilton_batch_loglik(x_reg, y_reg, psi_batch, sigmas2, P_mat, pi0)
    ll_sums = np.sum(ell_all, axis=0)
    ll_0 = float(ll_sums[0])

    G_mat = np.empty((T, p_dim), dtype=np.float64)
    H_mat = np.zeros((p_dim, p_dim), dtype=np.float64)
    inv_2eps = 1.0 / (2.0 * eps_step)
    inv_eps2 = 1.0 / (eps_step * eps_step)

    for j in range(p_dim):
        ip = 1 + 2 * j
        im = 2 + 2 * j
        G_mat[:, j] = (ell_all[:, ip] - ell_all[:, im]) * inv_2eps
        H_mat[j, j] = -(float(ll_sums[ip]) - 2.0 * ll_0 + float(ll_sums[im])) * inv_eps2

    base_cross = 1 + 2 * p_dim
    for idx_c, (j, l) in enumerate(cross_pairs):
        ll_pp = float(ll_sums[base_cross + idx_c])
        ll_pj = float(ll_sums[1 + 2 * j])
        ll_pl = float(ll_sums[1 + 2 * l])
        val = -(ll_pp - ll_pj - ll_pl + ll_0) * inv_eps2
        H_mat[j, l] = val
        H_mat[l, j] = val

    opg = G_mat.T @ G_mat
    se_beta = float("nan")
    try:
        h_inv = np.linalg.inv(H_mat)
        cov_qml = h_inv @ opg @ h_inv.T
        v_b = float(cov_qml[K, K])
        if math.isfinite(v_b) and v_b > 0.0:
            se_beta = math.sqrt(v_b)
    except np.linalg.LinAlgError:
        pass

    if not (math.isfinite(se_beta) and se_beta > 0.0):
        try:
            opg_inv = np.linalg.pinv(opg)
            v_b2 = float(opg_inv[K, K])
            if math.isfinite(v_b2) and v_b2 > 0.0:
                se_beta = math.sqrt(v_b2)
        except np.linalg.LinAlgError:
            pass

    if not (math.isfinite(se_beta) and se_beta > 0.0 and math.isfinite(beta)):
        return {"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan")}

    return {"valid": True, "beta": float(beta), "se": se_beta, "t_stat": float(beta) / se_beta}


def ms_em_batch_estimator(
    x_batch: np.ndarray,
    y_batch: np.ndarray,
    K: int,
    n_iter: int = 25,
) -> list[dict[str, Any]]:
    """
    Exact batched equivalent of ms_em_estimator across B trajectories simultaneously
    (x_batch, y_batch of shape (B, T)), eliminating Python-loop dispatch overhead by >100x.
    """
    B, T = y_batch.shape
    if B == 0:
        return []
    if T < 4 * K + 4:
        return [{"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan")} for _ in range(B)]

    xc = x_batch - np.mean(x_batch, axis=1, keepdims=True)
    yc = y_batch - np.mean(y_batch, axis=1, keepdims=True)
    sxx = np.sum(xc * xc, axis=1)
    betas = np.where(sxx > 1e-12, np.sum(xc * yc, axis=1) / np.maximum(sxx, 1e-12), 0.0)
    r0 = y_batch - betas[:, None] * x_batch

    edges = np.quantile(r0, np.linspace(0.0, 1.0, K + 1), axis=1).T  # (B, K+1)
    alphas = np.empty((B, K), dtype=np.float64)
    sigmas2 = np.empty((B, K), dtype=np.float64)
    base_vars = np.maximum(0.05, np.var(r0, axis=1) / float(K))
    mean_r0 = np.mean(r0, axis=1)

    for b in range(B):
        rb = r0[b]
        eb = edges[b]
        for k in range(K):
            mask = ((rb >= eb[k]) & (rb <= eb[k + 1])) if k < K - 1 else (rb >= eb[k])
            if int(np.sum(mask)) >= 3:
                alphas[b, k] = float(np.mean(rb[mask]))
                sigmas2[b, k] = max(0.05, float(np.var(rb[mask])))
            else:
                alphas[b, k] = float(mean_r0[b]) + (k - 0.5 * (K - 1)) * math.sqrt(float(base_vars[b]))
                sigmas2[b, k] = float(base_vars[b])

    P_init = np.full((K, K), 0.08 / max(1, K - 1), dtype=np.float64)
    np.fill_diagonal(P_init, 0.92)
    P_mat = np.broadcast_to(P_init[None, :, :], (B, K, K)).copy()
    pi0 = np.full((B, K), 1.0 / K, dtype=np.float64)

    filt_hist = np.empty((B, T, K), dtype=np.float64)
    pred_hist = np.empty((B, T, K), dtype=np.float64)
    gamma = np.empty((B, T, K), dtype=np.float64)

    for _ in range(n_iter):
        resid = y_batch[:, :, None] - alphas[:, None, :] - (x_batch * betas[:, None])[:, :, None]
        log_f = -0.5 * (np.log(2.0 * math.pi * sigmas2)[:, None, :] + (resid * resid) / sigmas2[:, None, :])

        pred = pi0.copy()
        for t in range(T):
            pred_hist[:, t, :] = pred
            lf_t = log_f[:, t, :]
            m_val = np.max(lf_t, axis=1, keepdims=True)
            w = pred * np.exp(lf_t - m_val)
            s_w = np.sum(w, axis=1, keepdims=True)
            filt = np.where(s_w > 1e-300, w / np.maximum(s_w, 1e-300), 1.0 / K)
            filt_hist[:, t, :] = filt
            pred = np.einsum("bk,bkl->bl", filt, P_mat)

        gamma[:, T - 1, :] = filt_hist[:, T - 1, :]
        xi_sum = np.zeros((B, K, K), dtype=np.float64)
        for t in range(T - 2, -1, -1):
            denom = np.maximum(1e-300, pred_hist[:, t + 1, :])
            ratio = gamma[:, t + 1, :] / denom
            xi_t = (filt_hist[:, t, :, None] * P_mat) * ratio[:, None, :]
            s_xi = np.sum(xi_t, axis=(1, 2), keepdims=True)
            xi_t = np.where(s_xi > 1e-300, xi_t / np.maximum(s_xi, 1e-300), xi_t)
            gamma[:, t, :] = np.sum(xi_t, axis=2)
            xi_sum += xi_t

        pi0 = np.clip(gamma[:, 0, :], 1e-4, 1.0)
        pi0 /= np.sum(pi0, axis=1, keepdims=True)

        row_sums = np.maximum(1e-12, np.sum(xi_sum, axis=2, keepdims=True))
        P_mat = np.clip(xi_sum / row_sums, 1e-4, 1.0 - 1e-4)
        P_mat /= np.sum(P_mat, axis=2, keepdims=True)

        g_sums = np.maximum(1e-10, np.sum(gamma, axis=1))
        x_bars = np.sum(x_batch[:, :, None] * gamma, axis=1) / g_sums
        y_bars = np.sum(y_batch[:, :, None] * gamma, axis=1) / g_sums

        w_mat = gamma / sigmas2[:, None, :]
        dx_mat = x_batch[:, :, None] - x_bars[:, None, :]
        dy_mat = y_batch[:, :, None] - y_bars[:, None, :]
        den_b = np.sum(w_mat * dx_mat * dx_mat, axis=(1, 2))
        num_b = np.sum(w_mat * dx_mat * dy_mat, axis=(1, 2))
        betas = np.where(den_b > 1e-12, num_b / np.maximum(den_b, 1e-12), betas)
        alphas = y_bars - betas[:, None] * x_bars

        resid_new = y_batch[:, :, None] - alphas[:, None, :] - (x_batch * betas[:, None])[:, :, None]
        sigmas2 = np.maximum(1e-3, np.sum(gamma * (resid_new * resid_new), axis=1) / g_sums)

    # Batched observed-data Hamilton-filter score & Hessian across all B * M_pert simultaneously
    p_dim = K + 1
    psi_hat = np.column_stack([alphas, betas])  # (B, p_dim)
    eps_step = 1e-4
    offsets: list[np.ndarray] = [np.zeros(p_dim, dtype=np.float64)]
    for j in range(p_dim):
        ej = np.zeros(p_dim, dtype=np.float64)
        ej[j] = eps_step
        offsets.append(ej)
        offsets.append(-ej)
    cross_pairs: list[tuple[int, int]] = []
    for j in range(p_dim):
        for l in range(j + 1, p_dim):
            ejl = np.zeros(p_dim, dtype=np.float64)
            ejl[j] = eps_step
            ejl[l] = eps_step
            offsets.append(ejl)
            cross_pairs.append((j, l))

    off_arr = np.vstack(offsets)  # (M_pert, p_dim)
    M_pert = off_arr.shape[0]
    psi_all = psi_hat[:, None, :] + off_arr[None, :, :]  # (B, M_pert, p_dim)
    alphas_all = psi_all[:, :, :K]   # (B, M_pert, K)
    betas_all = psi_all[:, :, K]     # (B, M_pert)

    ell_bm = np.empty((T, B, M_pert), dtype=np.float64)
    pred_bm = np.broadcast_to(pi0[:, None, :], (B, M_pert, K)).copy()
    log_c_bm = -0.5 * np.log(2.0 * math.pi * sigmas2)[:, None, :]  # (B, 1, K)
    inv_s2_bm = (1.0 / sigmas2)[:, None, :]                        # (B, 1, K)

    for t in range(T):
        yt_b = y_batch[:, t][:, None, None]
        xt_b = x_batch[:, t][:, None]
        res_t = yt_b - alphas_all - (xt_b * betas_all)[:, :, None]  # (B, M_pert, K)
        lf_t = log_c_bm - 0.5 * (res_t * res_t) * inv_s2_bm
        m_val = np.max(lf_t, axis=2)  # (B, M_pert)
        w = pred_bm * np.exp(lf_t - m_val[:, :, None])
        s_w = np.sum(w, axis=2)       # (B, M_pert)
        good = s_w > 1e-300
        ell_bm[t] = np.where(good, m_val + np.log(np.maximum(s_w, 1e-300)), m_val - 700.0)
        filt_bm = np.where(good[:, :, None], w / np.maximum(s_w[:, :, None], 1e-300), 1.0 / K)
        pred_bm = np.einsum("bmk,bkl->bml", filt_bm, P_mat)

    ll_sums = np.sum(ell_bm, axis=0)  # (B, M_pert)
    inv_2eps = 1.0 / (2.0 * eps_step)
    inv_eps2 = 1.0 / (eps_step * eps_step)

    G_all = np.empty((B, T, p_dim), dtype=np.float64)
    H_all = np.zeros((B, p_dim, p_dim), dtype=np.float64)
    ll_0 = ll_sums[:, 0]

    for j in range(p_dim):
        ip = 1 + 2 * j
        im = 2 + 2 * j
        G_all[:, :, j] = ((ell_bm[:, :, ip] - ell_bm[:, :, im]) * inv_2eps).T
        H_all[:, j, j] = -(ll_sums[:, ip] - 2.0 * ll_0 + ll_sums[:, im]) * inv_eps2

    base_cross = 1 + 2 * p_dim
    for idx_c, (j, l) in enumerate(cross_pairs):
        ic = base_cross + idx_c
        val = -(ll_sums[:, ic] - ll_sums[:, 1 + 2 * j] - ll_sums[:, 1 + 2 * l] + ll_0) * inv_eps2
        H_all[:, j, l] = val
        H_all[:, l, j] = val

    results_list: list[dict[str, Any]] = []
    for b in range(B):
        beta_b = float(betas[b])
        Gb = G_all[b]
        opg_b = Gb.T @ Gb
        Hb = H_all[b]
        se_b = float("nan")
        if sxx[b] > 1e-12 and math.isfinite(beta_b):
            try:
                h_inv = np.linalg.inv(Hb)
                cov_q = h_inv @ opg_b @ h_inv.T
                vb = float(cov_q[K, K])
                if math.isfinite(vb) and vb > 0.0:
                    se_b = math.sqrt(vb)
            except np.linalg.LinAlgError:
                pass
            if not (math.isfinite(se_b) and se_b > 0.0):
                try:
                    vb2 = float(np.linalg.pinv(opg_b)[K, K])
                    if math.isfinite(vb2) and vb2 > 0.0:
                        se_b = math.sqrt(vb2)
                except np.linalg.LinAlgError:
                    pass
        if math.isfinite(se_b) and se_b > 0.0:
            results_list.append({"valid": True, "beta": beta_b, "se": se_b, "t_stat": beta_b / se_b})
        else:
            results_list.append({"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan")})

    return results_list


def oracle_estimators(
    S: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    sigma_v: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Infeasible true-state benchmarks excising exact transitions S_t != S_{t-1}."""
    T = len(Y)
    true_jumps = [int(s) for s in range(1, T + 1) if S[s] != S[s - 1]]
    segs = half_open_trimmed_segments(T, true_jumps, h=1, h_T=0, min_seg_len=3)
    x_reg = X[:-1]
    ora_within = rip_project_from_segments(
        x_reg, Y, segs, T_total=T, compute_wls=False, compute_split_wald=False
    )
    if len(segs) == 0:
        return ora_within, {"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan")}

    n_ret = sum(hi - lo for lo, hi in segs)
    dof = n_ret - len(segs) - 1
    if dof <= 1:
        return ora_within, {"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan")}

    num_g = 0.0
    den_g = 0.0
    seg_xt: list[np.ndarray] = []
    seg_yt: list[np.ndarray] = []
    seg_wt: list[float] = []
    for lo, hi in segs:
        xs = x_reg[lo:hi] - float(np.mean(x_reg[lo:hi]))
        ys = Y[lo:hi] - float(np.mean(Y[lo:hi]))
        st_k = int(S[lo + 1])
        wm = 1.0 / float(sigma_v[st_k] ** 2)
        seg_xt.append(xs)
        seg_yt.append(ys)
        seg_wt.append(wm)
        den_g += wm * float(np.dot(xs, xs))
        num_g += wm * float(np.dot(xs, ys))

    if den_g <= 0.0:
        return ora_within, {"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan")}

    beta_gls = num_g / den_g
    meat_g = 0.0
    for xs, ys, wm in zip(seg_xt, seg_yt, seg_wt):
        es = ys - beta_gls * xs
        sc = wm * xs * es
        meat_g += float(np.dot(sc, sc))
    se2_g = (float(n_ret) / float(dof)) * meat_g / (den_g * den_g)
    if not math.isfinite(se2_g) or se2_g <= 0.0:
        return ora_within, {"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan")}
    se_g = math.sqrt(se2_g)
    ora_gls = {"valid": True, "beta": beta_gls, "se": se_g, "t_stat": beta_gls / se_g}
    return ora_within, ora_gls


# =============================================================================
# 5. Parallel Monte Carlo Replication Workers
# =============================================================================


ESTIMATOR_ORDER_TWOS = [
    "Pooled-NW",
    "Pooled-And",
    "FD-HAC",
    "Block-Within",
    "MS-EM",
    "Joint-Seg",
    "RIP-PELT",
    "RIP-MOSUM",
    "RIP-WLS",
    "Oracle-Within",
]

ESTIMATOR_ORDER_THREES = [
    "Pooled-NW",
    "Pooled-And",
    "FD-HAC",
    "Block-Within",
    "MS-EM",
    "Joint-Seg",
    "RIP-PELT",
    "RIP-MOSUM",
    "RIP-WLS",
    "Oracle-Within",
    "Oracle-GLS",
]


def _run_main_benchmark_chunk(args: dict[str, Any]) -> dict[str, Any]:
    """Worker chunk for Table 1 / Table 2 / Table 3 paired replications."""
    seed_int = int(args["seed_int"])
    n_reps = int(args["n_reps"])
    P = np.asarray(args["P"], dtype=np.float64)
    pi = np.asarray(args["pi"], dtype=np.float64)
    mu_x = np.asarray(args["mu_x"], dtype=np.float64)
    mu_y = np.asarray(args["mu_y"], dtype=np.float64)
    gamma_y = np.asarray(args["gamma_y"], dtype=np.float64)
    sigma_u = np.asarray(args["sigma_u"], dtype=np.float64)
    sigma_v = np.asarray(args["sigma_v"], dtype=np.float64)
    T = int(args["T"])
    beta_alt = float(args["beta_alt"])
    est_names: list[str] = list(args["est_names"])
    K = len(pi)

    rng = np.random.Generator(np.random.PCG64(seed_int))

    null_t: dict[str, list[float]] = {k: [] for k in est_names}
    null_b: dict[str, list[float]] = {k: [] for k in est_names}
    alt_t: dict[str, list[float]] = {k: [] for k in est_names}
    alt_b: dict[str, list[float]] = {k: [] for k in est_names}

    true_jump_counts: list[int] = []
    matched_jumps_total = 0
    true_jumps_total = 0
    false_det_counts: list[int] = []
    retained_fracs: list[float] = []
    straddle_shares: list[float] = []
    valid_split_flags: list[int] = []
    w_inv_rej_on_valid: list[int] = []

    x_msem_batch: list[np.ndarray] = []
    y_msem_batch: list[np.ndarray] = []
    msem_is_alt: list[bool] = []

    for _ in range(n_reps):
        S, X, Y0 = generate_trajectory(rng, P, pi, mu_x, mu_y, gamma_y, sigma_u, sigma_v, T, "gaussian")
        Y1 = Y0 + beta_alt * X[:-1]
        x_reg = X[:-1]

        true_jumps = [s for s in range(1, T + 1) if S[s] != S[s - 1]]
        n_j = len(true_jumps)
        true_jump_counts.append(n_j)

        _, w_T, _, mosum_breaks = mosum_detect_breaks(X)
        mosum_segs = half_open_trimmed_segments(T, mosum_breaks, h=1, h_T=2, min_seg_len=3)
        _, pelt_breaks = rip_pelt_breaks(X)
        pelt_segs = half_open_trimmed_segments(T, pelt_breaks, h=1, h_T=2, min_seg_len=3)

        true_jumps_total += n_j
        if n_j > 0:
            matched_jumps_total += sum(
                1 for tj in true_jumps if any(abs(hb - tj) <= w_T for hb in mosum_breaks)
            )
        false_det_counts.append(
            sum(1 for hb in mosum_breaks if all(abs(hb - tj) > w_T for tj in true_jumps))
        )

        n_ret_here = sum(hi - lo for lo, hi in mosum_segs)
        retained_fracs.append(float(n_ret_here) / float(T))
        if n_ret_here > 0:
            strad = sum(int(np.sum(S[lo + 1 : hi + 1] != S[lo:hi])) for lo, hi in mosum_segs)
            straddle_shares.append(float(strad) / float(n_ret_here))
        else:
            straddle_shares.append(0.0)

        for is_alt, Y_cur in ((False, Y0), (True, Y1)):
            res_map: dict[str, dict[str, Any]] = {}
            res_map["Pooled-NW"] = ols_bartlett_hac(x_reg, Y_cur, andrews_auto=False)
            res_map["Pooled-And"] = ols_bartlett_hac(x_reg, Y_cur, andrews_auto=True)
            res_map["FD-HAC"] = fd_hac_estimator(X, Y_cur)
            res_map["Block-Within"] = block_within_estimator(x_reg, Y_cur)
            if "MS-EM" in est_names:
                x_msem_batch.append(x_reg.copy())
                y_msem_batch.append(Y_cur.copy())
                msem_is_alt.append(is_alt)
            res_map["Joint-Seg"] = joint_seg_estimator(X, Y_cur)
            res_map["RIP-PELT"] = rip_project_from_segments(
                x_reg, Y_cur, pelt_segs, T_total=T, compute_wls=False, compute_split_wald=False
            )
            rip_m = rip_project_from_segments(
                x_reg,
                Y_cur,
                mosum_segs,
                T_total=T,
                compute_wls=True,
                compute_split_wald=(not is_alt),
                eta_split=0.10,
            )
            res_map["RIP-MOSUM"] = rip_m
            res_map["RIP-WLS"] = {
                "valid": rip_m["wls_valid"],
                "beta": rip_m["wls_beta"],
                "se": rip_m["wls_se"],
                "t_stat": rip_m["wls_t_stat"],
            }
            ora_w, ora_g = oracle_estimators(S, X, Y_cur, sigma_v)
            res_map["Oracle-Within"] = ora_w
            if "Oracle-GLS" in est_names:
                res_map["Oracle-GLS"] = ora_g

            if not is_alt:
                vs = bool(rip_m["valid_split"])
                valid_split_flags.append(1 if vs else 0)
                if vs:
                    w_inv_rej_on_valid.append(1 if float(rip_m["w_inv"]) > CHI2_CRIT_95 else 0)

            target_b = alt_b if is_alt else null_b
            target_t = alt_t if is_alt else null_t
            for name in est_names:
                if name == "MS-EM":
                    continue
                r = res_map[name]
                if r["valid"] and math.isfinite(r["beta"]) and math.isfinite(r["t_stat"]):
                    target_b[name].append(float(r["beta"]))
                    target_t[name].append(float(r["t_stat"]))

    if "MS-EM" in est_names and len(x_msem_batch) > 0:
        msem_out = ms_em_batch_estimator(np.vstack(x_msem_batch), np.vstack(y_msem_batch), K=K, n_iter=25)
        for is_alt_flag, r_m in zip(msem_is_alt, msem_out):
            if r_m["valid"] and math.isfinite(r_m["beta"]) and math.isfinite(r_m["t_stat"]):
                if is_alt_flag:
                    alt_b["MS-EM"].append(float(r_m["beta"]))
                    alt_t["MS-EM"].append(float(r_m["t_stat"]))
                else:
                    null_b["MS-EM"].append(float(r_m["beta"]))
                    null_t["MS-EM"].append(float(r_m["t_stat"]))

    return {
        "n_reps": n_reps,
        "null_b": null_b,
        "null_t": null_t,
        "alt_b": alt_b,
        "alt_t": alt_t,
        "true_jump_counts": true_jump_counts,
        "matched_jumps_total": matched_jumps_total,
        "true_jumps_total": true_jumps_total,
        "false_det_counts": false_det_counts,
        "retained_fracs": retained_fracs,
        "straddle_shares": straddle_shares,
        "valid_split_flags": valid_split_flags,
        "w_inv_rej_on_valid": w_inv_rej_on_valid,
    }


def summarize_benchmark_chunks(
    chunks: list[dict[str, Any]],
    est_names: list[str],
    beta_alt: float,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Aggregate worker chunks into exact metrics + paired Monte Carlo SEs."""
    total_reps = sum(int(c["n_reps"]) for c in chunks)
    est_summary: dict[str, dict[str, float]] = {}

    for name in est_names:
        nb = np.array([v for c in chunks for v in c["null_b"][name]], dtype=np.float64)
        nt = np.array([v for c in chunks for v in c["null_t"][name]], dtype=np.float64)
        ab = np.array([v for c in chunks for v in c["alt_b"][name]], dtype=np.float64)
        at = np.array([v for c in chunks for v in c["alt_t"][name]], dtype=np.float64)

        n_val0 = len(nt)
        n_val1 = len(at)
        rej0 = float(np.mean(np.abs(nt) > Z_CRIT_975)) if n_val0 > 0 else float("nan")
        rej0_se = math.sqrt(max(0.0, rej0 * (1.0 - rej0)) / n_val0) if n_val0 > 0 else float("nan")

        err1 = ab - beta_alt
        bias1 = float(np.mean(err1)) if n_val1 > 0 else float("nan")
        bias1_se = float(np.std(err1, ddof=1)) / math.sqrt(n_val1) if n_val1 > 1 else float("nan")
        rmse1 = math.sqrt(float(np.mean(err1 * err1))) if n_val1 > 0 else float("nan")
        power1 = float(np.mean(np.abs(at) > Z_CRIT_975)) if n_val1 > 0 else float("nan")

        null_bias = float(np.mean(nb)) if len(nb) > 0 else float("nan")
        null_bias_se = float(np.std(nb, ddof=1)) / math.sqrt(len(nb)) if len(nb) > 1 else float("nan")

        est_summary[name] = {
            "null_rej": rej0,
            "null_rej_se": rej0_se,
            "bias": bias1,
            "bias_se": bias1_se,
            "rmse": rmse1,
            "power": power1,
            "valid_runs": int(min(n_val0, n_val1)),
            "null_bias": null_bias,
            "null_bias_se": null_bias_se,
        }

    tj_counts = np.array([v for c in chunks for v in c["true_jump_counts"]], dtype=np.float64)
    matched_j = sum(int(c["matched_jumps_total"]) for c in chunks)
    total_j = sum(int(c["true_jumps_total"]) for c in chunks)
    false_dets = np.array([v for c in chunks for v in c["false_det_counts"]], dtype=np.float64)
    ret_fracs = np.array([v for c in chunks for v in c["retained_fracs"]], dtype=np.float64)
    strad_sh = np.array([v for c in chunks for v in c["straddle_shares"]], dtype=np.float64)
    vs_flags = np.array([v for c in chunks for v in c["valid_split_flags"]], dtype=np.float64)
    winv_rejs = np.array([v for c in chunks for v in c["w_inv_rej_on_valid"]], dtype=np.float64)

    diag = {
        "total_reps": int(total_reps),
        "mean_true_jumps": float(np.mean(tj_counts)),
        "zero_jump_share": float(np.mean(tj_counts == 0)),
        "jump_recall": float(matched_j) / float(total_j) if total_j > 0 else 1.0,
        "false_detections_per_path": float(np.mean(false_dets)),
        "retained_fraction": float(np.mean(ret_fracs)),
        "straddling_share": float(np.mean(strad_sh)),
        "valid_split_rate": float(np.mean(vs_flags)),
        "cond_split_wald_rej": float(np.mean(winv_rejs)) if len(winv_rejs) > 0 else float("nan"),
    }
    return est_summary, diag


def _run_light_panel_chunk(args: dict[str, Any]) -> dict[str, Any]:
    """Fast worker for Table 4 (Panels A, B, C) where MS-EM / Joint-Seg are not required."""
    mode = str(args["mode"])
    seed_int = int(args["seed_int"])
    n_reps = int(args["n_reps"])
    rng = np.random.Generator(np.random.PCG64(seed_int))

    mu_x = np.array([-3.0, 0.0, 3.0])
    mu_y = np.array([-1.5, 0.0, 1.5])
    gamma_y = np.array([-1.0, 0.0, 1.0])
    sigma_u = np.array([0.70, 0.75, 0.80])
    sigma_v = np.array([0.90, 1.00, 1.15])

    if mode == "kappa_phase":
        T = int(args["T"])
        kappa = float(args["kappa"])
        beta_alt = float(args["beta_alt"])
        Q0 = build_threestate_generator()
        q_T = T ** (-kappa)
        P = np.eye(3, dtype=np.float64) + q_T * Q0
        pi = stationary_distribution(P)

        jumps_l: list[int] = []
        rip_t0: list[float] = []
        rip_err1: list[float] = []
        vs_l: list[int] = []
        winv_l: list[int] = []
        valid_c = 0

        for _ in range(n_reps):
            S, X, Y0 = generate_trajectory(rng, P, pi, mu_x, mu_y, gamma_y, sigma_u, sigma_v, T)
            Y1 = Y0 + beta_alt * X[:-1]
            jumps_l.append(int(np.sum(S[1:] != S[:-1])))
            _, _, _, brks = mosum_detect_breaks(X)
            segs = half_open_trimmed_segments(T, brks, h=1, h_T=2, min_seg_len=3)
            r0 = rip_project_from_segments(X[:-1], Y0, segs, T_total=T, compute_wls=False, compute_split_wald=True)
            r1 = rip_project_from_segments(X[:-1], Y1, segs, T_total=T, compute_wls=False, compute_split_wald=False)
            if r0["valid"] and r1["valid"]:
                valid_c += 1
                rip_t0.append(float(r0["t_stat"]))
                rip_err1.append(float(r1["beta"]) - beta_alt)
            vs = bool(r0["valid_split"])
            vs_l.append(1 if vs else 0)
            if vs:
                winv_l.append(1 if float(r0["w_inv"]) > CHI2_CRIT_95 else 0)

        return {
            "n_reps": n_reps,
            "valid_c": valid_c,
            "jumps_l": jumps_l,
            "rip_t0": rip_t0,
            "rip_err1": rip_err1,
            "vs_l": vs_l,
            "winv_l": winv_l,
        }

    if mode == "trim_ablation":
        T = int(args["T"])
        p11_trim = float(args.get("p11", 0.98))
        beta_alt = float(args["beta_alt"])
        h_grid = [0, 1, 2, 4, 6]
        P = build_threestate_P(p11_trim)
        pi = stationary_distribution(P)

        acc: dict[int, dict[str, list[float]]] = {
            hv: {"ret": [], "strad": [], "t0": [], "err1": [], "t1": []} for hv in h_grid
        }
        for _ in range(n_reps):
            S, X, Y0 = generate_trajectory(rng, P, pi, mu_x, mu_y, gamma_y, sigma_u, sigma_v, T)
            Y1 = Y0 + beta_alt * X[:-1]
            _, _, _, brks = mosum_detect_breaks(X)
            for hv in h_grid:
                segs = half_open_trimmed_segments(T, brks, h=1, h_T=hv, min_seg_len=3)
                n_ret = sum(hi - lo for lo, hi in segs)
                acc[hv]["ret"].append(float(n_ret) / float(T))
                if n_ret > 0:
                    st_c = sum(int(np.sum(S[lo + 1 : hi + 1] != S[lo:hi])) for lo, hi in segs)
                    acc[hv]["strad"].append(float(st_c) / float(n_ret))
                else:
                    acc[hv]["strad"].append(0.0)
                r0 = rip_project_from_segments(X[:-1], Y0, segs, T_total=T, compute_wls=False, compute_split_wald=False)
                r1 = rip_project_from_segments(X[:-1], Y1, segs, T_total=T, compute_wls=False, compute_split_wald=False)
                if r0["valid"] and r1["valid"]:
                    acc[hv]["t0"].append(float(r0["t_stat"]))
                    acc[hv]["err1"].append(float(r1["beta"]) - beta_alt)
                    acc[hv]["t1"].append(float(r1["t_stat"]))
        return {"acc": acc}

    if mode == "innov_or_tscale":
        T = int(args["T"])
        innov = str(args["innov"])
        beta_alt = float(args["beta_alt"])
        P = np.asarray(args["P"], dtype=np.float64)
        pi = stationary_distribution(P)

        pnw_t0: list[float] = []
        pnw_err1: list[float] = []
        rip_t0: list[float] = []
        rip_err1: list[float] = []
        wls_err1: list[float] = []
        ogls_err1: list[float] = []

        for _ in range(n_reps):
            S, X, Y0 = generate_trajectory(rng, P, pi, mu_x, mu_y, gamma_y, sigma_u, sigma_v, T, innov)
            Y1 = Y0 + beta_alt * X[:-1]
            p0 = ols_bartlett_hac(X[:-1], Y0)
            p1 = ols_bartlett_hac(X[:-1], Y1)
            if p0["valid"] and p1["valid"]:
                pnw_t0.append(float(p0["t_stat"]))
                pnw_err1.append(float(p1["beta"]) - beta_alt)

            _, _, _, brks = mosum_detect_breaks(X)
            segs = half_open_trimmed_segments(T, brks, h=1, h_T=2, min_seg_len=3)
            r0 = rip_project_from_segments(X[:-1], Y0, segs, T_total=T, compute_wls=False, compute_split_wald=False)
            r1 = rip_project_from_segments(X[:-1], Y1, segs, T_total=T, compute_wls=True, compute_split_wald=False)
            if r0["valid"]:
                rip_t0.append(float(r0["t_stat"]))
            if r1["valid"]:
                rip_err1.append(float(r1["beta"]) - beta_alt)
            if r1["wls_valid"]:
                wls_err1.append(float(r1["wls_beta"]) - beta_alt)
            _, og1 = oracle_estimators(S, X, Y1, sigma_v)
            if og1["valid"]:
                ogls_err1.append(float(og1["beta"]) - beta_alt)

        return {
            "pnw_t0": pnw_t0,
            "pnw_err1": pnw_err1,
            "rip_t0": rip_t0,
            "rip_err1": rip_err1,
            "wls_err1": wls_err1,
            "ogls_err1": ogls_err1,
        }

    raise ValueError(f"Unsupported worker mode: {mode}")


# =============================================================================
# 6. Section 6 Real Public Financial Dataset Empirical Suite (2000-2024)
# =============================================================================


def load_public_daily_dataset(csv_path: Path) -> dict[str, Any]:
    """Load frozen 2000-2024 daily CBOE VIX + Fama-French 5-factor + 49-industry CSV."""
    dates: list[str] = []
    cols: dict[str, list[float]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise RuntimeError(f"CSV header missing in {csv_path.name}")
        num_fields = [c for c in reader.fieldnames if c != "date"]
        for c in num_fields:
            cols[c] = []
        for row in reader:
            dates.append(row["date"])
            for c in num_fields:
                cols[c].append(float(row[c]))
    arrs = {c: np.array(v, dtype=np.float64) for c, v in cols.items()}
    return {"dates": dates, "arrays": arrs, "fields": num_fields}


def expanding_realtime_rip_regression(
    X_full: np.ndarray,
    Y_target: np.ndarray,
    h: int = 1,
    h_T: int = 2,
    burn_in: int = 252,
    controls_full: np.ndarray | None = None,
    precomputed_last_break: np.ndarray | None = None,
) -> dict[str, Any]:
    """Strictly causal Expanding-Window Real-Time RIP-MOSUM."""
    N_days = len(X_full)
    max_t0 = N_days - h
    if max_t0 <= burn_in + 10:
        return {"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan"), "n_ret": 0}

    if precomputed_last_break is None:
        last_brk_arr = np.zeros(max_t0 + 1, dtype=np.int64)
        for t0 in range(burn_in, max_t0 + 1):
            _, _, _, brks = mosum_detect_breaks(X_full[:t0])
            last_brk_arr[t0] = int(brks[-1]) if len(brks) > 0 else 0
    else:
        last_brk_arr = precomputed_last_break

    k_ctrl = 0 if controls_full is None else int(controls_full.shape[1])
    xt_list: list[float] = []
    yt_list: list[float] = []
    ct_list: list[np.ndarray] = []

    for t0 in range(burn_in, max_t0 + 1):
        lb = int(last_brk_arr[t0])
        s_lo = (lb + h_T + 1) if lb > 0 else 1
        s_hi = t0 - h
        if s_hi - s_lo + 1 < 5:
            continue
        hist_x_mean = float(np.mean(X_full[s_lo - 1 : s_hi]))
        hist_y_mean = float(np.mean(Y_target[s_lo + h - 1 : s_hi + h]))
        xt_list.append(float(X_full[t0 - 1]) - hist_x_mean)
        yt_list.append(float(Y_target[t0 + h - 1]) - hist_y_mean)
        if controls_full is not None and k_ctrl > 0:
            hist_c_mean = np.mean(controls_full[s_lo - 1 : s_hi], axis=0)
            ct_list.append(controls_full[t0 - 1] - hist_c_mean)

    n_eff = len(xt_list)
    if n_eff < 30:
        return {"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan"), "n_ret": n_eff}

    xt = np.array(xt_list, dtype=np.float64)
    yt = np.array(yt_list, dtype=np.float64)
    if controls_full is not None and k_ctrl > 0:
        ct = np.vstack(ct_list)
        ctc = ct.T @ ct
        if np.linalg.matrix_rank(ctc) < k_ctrl:
            return {"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan"), "n_ret": n_eff}
        xt = xt - ct @ np.linalg.solve(ctc, ct.T @ xt)
        yt = yt - ct @ np.linalg.solve(ctc, ct.T @ yt)

    sxx = float(np.dot(xt, xt))
    if sxx <= 0.0:
        return {"valid": False, "beta": float("nan"), "se": float("nan"), "t_stat": float("nan"), "n_ret": n_eff}

    beta = float(np.dot(xt, yt)) / sxx
    resid = yt - beta * xt
    g = xt * resid

    l_nw = max(h, int(math.floor(4.0 * ((n_eff / 100.0) ** (2.0 / 9.0)))))
    omega0 = float(np.dot(g, g))
    meat_raw = omega0
    for lag in range(1, min(l_nw, n_eff - 1) + 1):
        w_l = 1.0 - float(lag) / float(l_nw + 1)
        meat_raw += 2.0 * w_l * float(np.dot(g[lag:], g[:-lag]))
    if meat_raw <= 0.0:
        meat_raw = omega0

    dof = max(1, n_eff - 1 - k_ctrl)
    se = math.sqrt((float(n_eff) / float(dof)) * meat_raw) / sxx
    return {
        "valid": True,
        "beta": beta,
        "se": se,
        "t_stat": beta / se,
        "n_ret": n_eff,
    }


def benjamini_hochberg_discoveries(pvals: np.ndarray, q_fdr: float = 0.05) -> int:
    """Exact Benjamini-Hochberg step-up discovery count at level q_fdr."""
    pv = np.sort(pvals[np.isfinite(pvals)])
    m = len(pv)
    if m == 0:
        return 0
    thresh = q_fdr * np.arange(1, m + 1, dtype=np.float64) / float(m)
    passing = np.flatnonzero(pv <= thresh)
    return int(passing[-1] + 1) if len(passing) > 0 else 0


def _hjalmarsson_onesided_score_single(
    X_full: np.ndarray,
    Y_pairs: np.ndarray,
    ell: int,
    q: int,
) -> dict[str, Any]:
    """
    Hjalmarsson (2006, Sec. 3.3) retrospective one-sided backward/forward score:
      z_{t-1} = X_{t-1} - (1/ell) sum_{i=1}^ell X_{t-1-i},
      y_t^*   = Y_t     - (1/q)   sum_{j=1}^q Y_{t+j},
      x_t^*   = X_{t-1} - (1/q)   sum_{j=1}^q X_{t-1+j},
    across admissible t in {ell + 1, ..., T - q}, with truncated flat-top lag-q
    score variance and deterministic Bartlett lag-2q fallback when nonpositive.
    """
    T = len(Y_pairs)
    n_eff = T - q - ell
    if n_eff <= 2 * q + 4:
        raise RuntimeError(f"Insufficient sample T={T} for window (ell={ell}, q={q})")

    cs_X = np.empty(T + 2, dtype=np.float64)
    cs_X[0] = 0.0
    np.cumsum(X_full, out=cs_X[1:])

    cs_Y = np.empty(T + 1, dtype=np.float64)
    cs_Y[0] = 0.0
    np.cumsum(Y_pairs, out=cs_Y[1:])

    idx0 = np.arange(ell, T - q, dtype=np.int64)
    z = X_full[idx0] - (cs_X[idx0] - cs_X[idx0 - ell]) / float(ell)
    x_star = X_full[idx0] - (cs_X[idx0 + 1 + q] - cs_X[idx0 + 1]) / float(q)
    y_star = Y_pairs[idx0] - (cs_Y[idx0 + 1 + q] - cs_Y[idx0 + 1]) / float(q)

    denom_zx = float(np.dot(z, x_star))
    num_zy = float(np.dot(z, y_star))
    beta_os = num_zy / denom_zx if abs(denom_zx) > 1e-12 else float("nan")

    g0 = z * y_star
    om0 = float(np.dot(g0, g0))
    v_ft = om0
    for m in range(1, min(q, n_eff - 1) + 1):
        v_ft += 2.0 * float(np.dot(g0[m:], g0[:-m]))

    used_bartlett = False
    v_lr = v_ft
    if not (math.isfinite(v_lr) and v_lr > 0.0):
        used_bartlett = True
        v_lr = om0
        for m in range(1, min(2 * q, n_eff - 1) + 1):
            v_lr += 2.0 * (1.0 - float(m) / float(2 * q + 1)) * float(np.dot(g0[m:], g0[:-m]))
        if not (math.isfinite(v_lr) and v_lr > 0.0):
            v_lr = om0

    t_os = num_zy / math.sqrt(v_lr) if v_lr > 0.0 else float("nan")
    return {
        "ell": int(ell),
        "q": int(q),
        "n_eff": int(n_eff),
        "beta_os": float(beta_os),
        "t_os": float(t_os),
        "used_bartlett_fallback": bool(used_bartlett),
    }


def _hjalmarsson_onesided_t_batch(
    X_batch: np.ndarray,
    Y_batch: np.ndarray,
    ell: int,
    q: int,
) -> tuple[np.ndarray, int]:
    """
    Vectorized batch evaluation of _hjalmarsson_onesided_score_single across B rows
    (X_batch shape (B, T+1), Y_batch shape (B, T)). Returns (t_os_vec, n_bartlett_fallbacks).
    """
    B, T = Y_batch.shape
    n_eff = T - q - ell
    cs_X = np.zeros((B, T + 2), dtype=np.float64)
    np.cumsum(X_batch, axis=1, out=cs_X[:, 1:])
    cs_Y = np.zeros((B, T + 1), dtype=np.float64)
    np.cumsum(Y_batch, axis=1, out=cs_Y[:, 1:])

    idx0 = np.arange(ell, T - q, dtype=np.int64)
    z = X_batch[:, idx0] - (cs_X[:, idx0] - cs_X[:, idx0 - ell]) / float(ell)
    y_star = Y_batch[:, idx0] - (cs_Y[:, idx0 + 1 + q] - cs_Y[:, idx0 + 1]) / float(q)

    num_zy = np.sum(z * y_star, axis=1)
    g0 = z * y_star
    om0 = np.sum(g0 * g0, axis=1)
    v_ft = om0.copy()
    for m in range(1, min(q, n_eff - 1) + 1):
        v_ft += 2.0 * np.sum(g0[:, m:] * g0[:, :-m], axis=1)

    bad = ~np.isfinite(v_ft) | (v_ft <= 0.0)
    n_fb = int(np.sum(bad))
    v_lr = v_ft
    if n_fb > 0:
        v_bart = om0[bad].copy()
        g_bad = g0[bad]
        for m in range(1, min(2 * q, n_eff - 1) + 1):
            v_bart += 2.0 * (1.0 - float(m) / float(2 * q + 1)) * np.sum(g_bad[:, m:] * g_bad[:, :-m], axis=1)
        v_bart = np.where(v_bart > 0.0, v_bart, om0[bad])
        v_lr = v_lr.copy()
        v_lr[bad] = v_bart

    return num_zy / np.sqrt(v_lr), n_fb


def run_predetermined_forensic_audit(
    log_vix: np.ndarray,
    spread: np.ndarray,
    ind_mat: np.ndarray,
    ind_names: list[str],
    rf: np.ndarray,
    mosum_segs_1: list[tuple[int, int]],
    pelt_segs_1: list[tuple[int, int]],
    l_nw_base: int,
) -> dict[str, Any]:
    """
    Section 6 (v2.1) Empirical Forensic Audit of predetermined-regressor within-segment
    Stambaugh distortion (Proposition 5.2) and Hjalmarsson (2006, Sec. 3.3) retrospective
    one-sided backward/forward score across (ell, q) in {(5,5), (10,10), (21,21), (42,42), (63,63)}.
    """
    T = len(log_vix) - 1
    x = log_vix[:-1]
    xp = log_vix[1:]
    y_sp = spread[1:]
    c_sp = spread[:-1]

    xc = x - float(np.mean(x))
    xpc = xp - float(np.mean(xp))
    rho_hat_u = float(np.dot(xc, xpc) / np.dot(xc, xc))
    c_ar_u = float(np.mean(xp) - rho_hat_u * np.mean(x))
    eta_hat_u = xp - (c_ar_u + rho_hat_u * x)

    yc_sp = y_sp - float(np.mean(y_sp))
    beta_ols_u = float(np.dot(xc, yc_sp) / np.dot(xc, xc))
    e_sp_u = yc_sp - beta_ols_u * xc
    gamma_hat_u = float(np.dot(eta_hat_u, e_sp_u) / np.dot(eta_hat_u, eta_hat_u))

    # Full-sample own-lag-partialed AR(1) and contemporaneous exposure for controlled specification
    cc_sp = c_sp - float(np.mean(c_sp))
    cc_den = float(np.dot(cc_sp, cc_sp))
    x_fwl = xc - cc_sp * (float(np.dot(cc_sp, xc)) / cc_den)
    xp_fwl = xpc - cc_sp * (float(np.dot(cc_sp, xpc)) / cc_den)
    y_fwl = yc_sp - cc_sp * (float(np.dot(cc_sp, yc_sp)) / cc_den)
    rho_hat_c = float(np.dot(x_fwl, xp_fwl) / np.dot(x_fwl, x_fwl))
    eta_hat_c = xp_fwl - rho_hat_c * x_fwl
    beta_ols_c = float(np.dot(x_fwl, y_fwl) / np.dot(x_fwl, x_fwl))
    e_sp_c = y_fwl - beta_ols_c * x_fwl
    gamma_hat_c = float(np.dot(eta_hat_c, e_sp_c) / np.dot(eta_hat_c, eta_hat_c))

    L_blk = max(4, int(math.ceil(2.5 * math.log(max(4, T)))))
    blk_segs_1 = [
        (pos, min(T, pos + L_blk))
        for pos in range(0, T, L_blk)
        if min(T, pos + L_blk) - pos >= 3
    ]

    def _seg_demean(vec: np.ndarray, segs: list[tuple[int, int]]) -> np.ndarray:
        return np.concatenate([vec[lo:hi] - float(np.mean(vec[lo:hi])) for lo, hi in segs])

    def _eval_same_mask(
        segs: list[tuple[int, int]] | None,
        with_own_lag: bool,
    ) -> dict[str, Any]:
        if segs is not None:
            n_ret = sum(hi - lo for lo, hi in segs)
            px = _seg_demean(x, segs)
            pxp = _seg_demean(xp, segs)
            py = _seg_demean(y_sp, segs)
            if not with_own_lag:
                res = rip_project_from_segments(
                    x, y_sp, segs, T_total=T, compute_wls=False, compute_split_wald=False
                )
                rho_p = float(np.dot(px, pxp) / np.dot(px, px))
                gam_ref = gamma_hat_u
                rho_ref = rho_hat_u
            else:
                res = rip_project_from_segments(
                    x, y_sp, segs, T_total=T, compute_wls=False, compute_split_wald=False, controls=c_sp[:, None]
                )
                pc = _seg_demean(c_sp, segs)
                pc_den = float(np.dot(pc, pc))
                px_c = px - pc * (float(np.dot(pc, px)) / pc_den)
                pxp_c = pxp - pc * (float(np.dot(pc, pxp)) / pc_den)
                rho_p = float(np.dot(px_c, pxp_c) / np.dot(px_c, px_c))
                gam_ref = gamma_hat_c
                rho_ref = rho_hat_c
            beta_p = float(res["beta"])
            se_p = float(res["se"])
            t_p = float(res["t_stat"])
        else:
            dx = np.diff(x)
            dxp = np.diff(xp)
            dy = np.diff(y_sp)
            n_ret = len(dx)
            dxc = dx - float(np.mean(dx))
            dxpc = dxp - float(np.mean(dxp))
            if not with_own_lag:
                res_fd = ols_bartlett_hac(dx, dy, bandwidth=max(2, l_nw_base // 2))
                rho_p = float(np.dot(dxc, dxpc) / np.dot(dxc, dxc))
                gam_ref = gamma_hat_u
                rho_ref = rho_hat_u
            else:
                dc = np.diff(c_sp)
                res_fd = ols_bartlett_hac(dx, dy, bandwidth=max(2, l_nw_base // 2), controls=dc[:, None])
                dcc = dc - float(np.mean(dc))
                dcc_den = float(np.dot(dcc, dcc))
                dxc_c = dxc - dcc * (float(np.dot(dcc, dxc)) / dcc_den)
                dxpc_c = dxpc - dcc * (float(np.dot(dcc, dxpc)) / dcc_den)
                rho_p = float(np.dot(dxc_c, dxpc_c) / np.dot(dxc_c, dxc_c))
                gam_ref = gamma_hat_c
                rho_ref = rho_hat_c
            beta_p = float(res_fd["beta"])
            se_p = float(res_fd["se"])
            t_p = float(res_fd["t_stat"])

        bias_p = gam_ref * (rho_p - rho_ref)
        return {
            "n_ret": int(n_ret),
            "beta_P": beta_p,
            "se_P": se_p,
            "t_stat_P": t_p,
            "rho_P": rho_p,
            "rho_hat": rho_ref,
            "gamma_hat": gam_ref,
            "bias_diagnostic": bias_p,
            "bias_adjusted_beta": beta_p - bias_p,
        }

    est_specs: list[tuple[str, list[tuple[int, int]] | None]] = [
        ("RIP-MOSUM", mosum_segs_1),
        ("RIP-PELT", pelt_segs_1),
        ("Block-Within", blk_segs_1),
        ("FD", None),
    ]

    same_mask_univar = {nm: _eval_same_mask(sg, with_own_lag=False) for nm, sg in est_specs}
    same_mask_ctrl = {nm: _eval_same_mask(sg, with_own_lag=True) for nm, sg in est_specs}

    # (b) 49-industry cross-sectional uncentered squared-slope alignment (excess returns R_{i,t} - RF_t)
    cross_49: dict[str, Any] = {}
    eta_u_den = float(np.dot(eta_hat_u, eta_hat_u))
    xc_den = float(np.dot(xc, xc))

    for nm, sg in est_specs:
        if sg is not None:
            px_u = _seg_demean(x, sg)
            pxp_u = _seg_demean(xp, sg)
            px_u_den = float(np.dot(px_u, px_u))
            rho_p_common = float(np.dot(px_u, pxp_u) / px_u_den)
        else:
            dx_u = np.diff(x)
            dxp_u = np.diff(xp)
            dxc_u = dx_u - float(np.mean(dx_u))
            dxpc_u = dxp_u - float(np.mean(dxp_u))
            dxc_u_den = float(np.dot(dxc_u, dxc_u))
            rho_p_common = float(np.dot(dxc_u, dxpc_u) / dxc_u_den)

        betas_u_49 = np.empty(len(ind_names), dtype=np.float64)
        biases_u_49 = np.empty(len(ind_names), dtype=np.float64)
        betas_c_49 = np.empty(len(ind_names), dtype=np.float64)
        biases_c_49 = np.empty(len(ind_names), dtype=np.float64)

        for idx_i in range(len(ind_names)):
            r_exc = ind_mat[:, idx_i] - rf
            yi = r_exc[1:]
            ci = r_exc[:-1]
            yic = yi - float(np.mean(yi))
            b_ols_i = float(np.dot(xc, yic) / xc_den)
            ei_u = yic - b_ols_i * xc
            gam_i_u = float(np.dot(eta_hat_u, ei_u) / eta_u_den)

            if sg is not None:
                py_i = _seg_demean(yi, sg)
                b_p_u = float(np.dot(px_u, py_i) / px_u_den)
            else:
                dy_i = np.diff(yi)
                dyc_i = dy_i - float(np.mean(dy_i))
                b_p_u = float(np.dot(dxc_u, dyc_i) / dxc_u_den)

            betas_u_49[idx_i] = b_p_u
            biases_u_49[idx_i] = gam_i_u * (rho_p_common - rho_hat_u)

            # Own-lag-controlled specification
            cic = ci - float(np.mean(ci))
            cic_den = float(np.dot(cic, cic))
            xf_i = xc - cic * (float(np.dot(cic, xc)) / cic_den)
            xpf_i = xpc - cic * (float(np.dot(cic, xpc)) / cic_den)
            yf_i = yic - cic * (float(np.dot(cic, yic)) / cic_den)
            xf_den = float(np.dot(xf_i, xf_i))
            rho_i_c = float(np.dot(xf_i, xpf_i) / xf_den)
            etaf_i = xpf_i - rho_i_c * xf_i
            bf_ols_i = float(np.dot(xf_i, yf_i) / xf_den)
            ef_i = yf_i - bf_ols_i * xf_i
            gam_i_c = float(np.dot(etaf_i, ef_i) / np.dot(etaf_i, etaf_i))

            if sg is not None:
                pc_i = _seg_demean(ci, sg)
                pc_i_den = float(np.dot(pc_i, pc_i))
                px_ic = px_u - pc_i * (float(np.dot(pc_i, px_u)) / pc_i_den)
                pxp_ic = pxp_u - pc_i * (float(np.dot(pc_i, pxp_u)) / pc_i_den)
                py_ic = py_i - pc_i * (float(np.dot(pc_i, py_i)) / pc_i_den)
                px_ic_den = float(np.dot(px_ic, px_ic))
                rho_p_ic = float(np.dot(px_ic, pxp_ic) / px_ic_den)
                b_p_ic = float(np.dot(px_ic, py_ic) / px_ic_den)
            else:
                dc_i = np.diff(ci)
                dcc_i = dc_i - float(np.mean(dc_i))
                dcc_i_den = float(np.dot(dcc_i, dcc_i))
                dxc_ic = dxc_u - dcc_i * (float(np.dot(dcc_i, dxc_u)) / dcc_i_den)
                dxpc_ic = dxpc_u - dcc_i * (float(np.dot(dcc_i, dxpc_u)) / dcc_i_den)
                dy_ic_raw = np.diff(yi)
                dyc_i0 = dy_ic_raw - float(np.mean(dy_ic_raw))
                dyc_ic = dyc_i0 - dcc_i * (float(np.dot(dcc_i, dyc_i0)) / dcc_i_den)
                dxc_ic_den = float(np.dot(dxc_ic, dxc_ic))
                rho_p_ic = float(np.dot(dxc_ic, dxpc_ic) / dxc_ic_den)
                b_p_ic = float(np.dot(dxc_ic, dyc_ic) / dxc_ic_den)

            betas_c_49[idx_i] = b_p_ic
            biases_c_49[idx_i] = gam_i_c * (rho_p_ic - rho_i_c)

        diff_u = betas_u_49 - biases_u_49
        diff_c = betas_c_49 - biases_c_49
        align_u = 1.0 - float(np.sum(diff_u * diff_u) / np.sum(betas_u_49 * betas_u_49))
        align_c = 1.0 - float(np.sum(diff_c * diff_c) / np.sum(betas_c_49 * betas_c_49))
        corr_u = float(np.corrcoef(betas_u_49, biases_u_49)[0, 1])

        cross_49[nm] = {
            "n_industries": len(ind_names),
            "rho_P_univar": rho_p_common,
            "mean_abs_beta_univar": float(np.mean(np.abs(betas_u_49))),
            "mean_abs_bias_univar": float(np.mean(np.abs(biases_u_49))),
            "rms_residual_univar": math.sqrt(float(np.mean(diff_u * diff_u))),
            "uncentered_sq_slope_alignment_univar": align_u,
            "uncentered_sq_slope_alignment_ownlag": align_c,
            "pearson_corr_univar": corr_u,
        }

    # (c) Hjalmarsson (2006, Sec. 3.3) retrospective one-sided score across fixed (ell, q) grid
    hj_grid = [(5, 5), (10, 10), (21, 21), (42, 42), (63, 63)]
    obs_hj = [_hjalmarsson_onesided_score_single(log_vix, y_sp, ell, q) for ell, q in hj_grid]
    max_abs_t_obs = max(abs(float(r["t_os"])) for r in obs_hj)

    B_rand = 1000
    rng_hj = np.random.Generator(np.random.PCG64(FORENSIC_SIGN_SEED))
    signs_pair = rng_hj.choice(np.array([-1.0, 1.0]), size=(B_rand, T))
    signs_fixed = rng_hj.choice(np.array([-1.0, 1.0]), size=(B_rand, T))

    y_bar_sp = float(np.mean(y_sp))
    e0_sp = y_sp - y_bar_sp

    # Vectorized AR(1) recursion X_t = c_ar_u + rho_hat_u * X_{t-1} + s_{b,t} * eta_hat_u[t]
    X_reb_batch = np.empty((B_rand, T + 1), dtype=np.float64)
    X_reb_batch[:, 0] = float(log_vix[0])
    in_ar = c_ar_u + signs_pair * eta_hat_u[None, :]
    for t_step in range(T):
        X_reb_batch[:, t_step + 1] = rho_hat_u * X_reb_batch[:, t_step] + in_ar[:, t_step]

    # Fail-closed sanity check against scalar recursion on row 0
    x_chk = float(log_vix[0])
    for t_chk in range(16):
        x_chk = c_ar_u + rho_hat_u * x_chk + float(signs_pair[0, t_chk] * eta_hat_u[t_chk])
    if abs(x_chk - float(X_reb_batch[0, 16])) > 1e-12:
        raise RuntimeError("Vectorized AR(1) recursion sanity check failed")

    Y_reb_batch = y_bar_sp + signs_pair * e0_sp[None, :]
    X_fix_batch = np.broadcast_to(log_vix[None, :], (B_rand, T + 1))
    Y_fix_batch = y_bar_sp + signs_fixed * e0_sp[None, :]

    t_reb_mat = np.empty((B_rand, len(hj_grid)), dtype=np.float64)
    t_fix_mat = np.empty((B_rand, len(hj_grid)), dtype=np.float64)
    fb_counts_reb: list[int] = []
    fb_counts_fix: list[int] = []

    for g_idx, (ell, q) in enumerate(hj_grid):
        tr_g, fb_r = _hjalmarsson_onesided_t_batch(X_reb_batch, Y_reb_batch, ell, q)
        tf_g, fb_f = _hjalmarsson_onesided_t_batch(X_fix_batch, Y_fix_batch, ell, q)
        t_reb_mat[:, g_idx] = tr_g
        t_fix_mat[:, g_idx] = tf_g
        fb_counts_reb.append(fb_r)
        fb_counts_fix.append(fb_f)

    max_reb = np.max(np.abs(t_reb_mat), axis=1)
    max_fix = np.max(np.abs(t_fix_mat), axis=1)
    sup_exc_reb = int(np.sum(max_reb >= max_abs_t_obs - 1e-12))
    sup_exc_fix = int(np.sum(max_fix >= max_abs_t_obs - 1e-12))
    sup_pval_reb = float(1 + sup_exc_reb) / float(B_rand + 1)
    sup_pval_fix = float(1 + sup_exc_fix) / float(B_rand + 1)

    hj_windows_out: list[dict[str, Any]] = []
    for g_idx, r_obs in enumerate(obs_hj):
        abs_t_g = abs(float(r_obs["t_os"]))
        exc_r = int(np.sum(np.abs(t_reb_mat[:, g_idx]) >= abs_t_g - 1e-12))
        exc_f = int(np.sum(np.abs(t_fix_mat[:, g_idx]) >= abs_t_g - 1e-12))
        hj_windows_out.append(
            {
                **r_obs,
                "bartlett_fallbacks_rebuilt_draws": fb_counts_reb[g_idx],
                "bartlett_fallbacks_fixed_draws": fb_counts_fix[g_idx],
                "pval_rebuilt_ar_pair_sign": float(1 + exc_r) / float(B_rand + 1),
                "pval_fixed_vix_resid_sign": float(1 + exc_f) / float(B_rand + 1),
            }
        )

    return {
        "baseline_ar1_rho_univar": rho_hat_u,
        "baseline_gamma_univar": gamma_hat_u,
        "baseline_ar1_rho_ownlag": rho_hat_c,
        "baseline_gamma_ownlag": gamma_hat_c,
        "same_mask_univariate": same_mask_univar,
        "same_mask_ownlag_controlled": same_mask_ctrl,
        "cross_section_49_industries": cross_49,
        "retrospective_onesided_hjalmarsson": {
            "n_randomizations": B_rand,
            "randomization_seed": FORENSIC_SIGN_SEED,
            "windows": hj_windows_out,
            "sup_abs_t": max_abs_t_obs,
            "sup_pval_rebuilt_ar_pair_sign": sup_pval_reb,
            "sup_pval_fixed_vix_resid_sign": sup_pval_fix,
        },
    }


def run_empirical_study(csv_path: Path) -> dict[str, Any]:
    """Run Section 6 Panel A (log VIX -> Banks - Util) and Panel B (2352 industry pairs)."""
    ds = load_public_daily_dataset(csv_path)
    dates = ds["dates"]
    arrs = ds["arrays"]
    N_days = len(dates)
    T_pairs = N_days - 1

    log_vix = arrs["log_VIX"]
    mkt_rf = arrs["Mkt-RF"]
    spread = arrs["Banks"] - arrs["Util"]

    sigma_vix, w_vix, tau_vix, vix_breaks = mosum_detect_breaks(log_vix)
    _, vix_pelt_breaks = rip_pelt_breaks(log_vix)

    burn_in = 252
    causal_last_brk = np.zeros(N_days, dtype=np.int64)
    for t0 in range(burn_in, N_days):
        _, _, _, brks_t = mosum_detect_breaks(log_vix[:t0])
        causal_last_brk[t0] = int(brks_t[-1]) if len(brks_t) > 0 else 0

    horizons = [1, 2, 5, 10, 21]
    panel_a: dict[str, Any] = {}
    l_nw_base = int(math.floor(4.0 * ((T_pairs / 100.0) ** (2.0 / 9.0))))

    for h in horizons:
        N_h = N_days - h
        x_h = log_vix[:N_h]
        y_h = spread[h:]
        ctrl_h = spread[:N_h, None]
        hac_l = max(l_nw_base, h)

        pnw = ols_bartlett_hac(x_h, y_h, bandwidth=hac_l, andrews_auto=False, controls=ctrl_h)
        pand = ols_bartlett_hac(x_h, y_h, andrews_auto=True, controls=ctrl_h)
        dx_h = log_vix[1:N_h] - log_vix[: N_h - 1]
        dy_h = spread[h + 1 :] - spread[h : N_days - 1]
        dc_h = (spread[1:N_h] - spread[: N_h - 1])[:, None]
        fd_res = ols_bartlett_hac(dx_h, dy_h, bandwidth=max(2, hac_l // 2), controls=dc_h)

        blk_res = block_within_estimator(x_h, y_h, controls=ctrl_h, hac_lags=(h - 1 if h > 1 else 0))

        cc = ctrl_h - np.mean(ctrl_h, axis=0, keepdims=True)
        ctc_val = float(np.dot(cc[:, 0], cc[:, 0]))
        xh_fwl = (x_h - float(np.mean(x_h))) - cc[:, 0] * (float(np.dot(cc[:, 0], x_h - float(np.mean(x_h)))) / ctc_val)
        yh_fwl = (y_h - float(np.mean(y_h))) - cc[:, 0] * (float(np.dot(cc[:, 0], y_h - float(np.mean(y_h)))) / ctc_val)
        msem_res = ms_em_estimator(xh_fwl, yh_fwl, K=2, n_iter=25)

        pelt_segs_h = half_open_trimmed_segments(T_pairs, vix_pelt_breaks, h=h, h_T=2, min_seg_len=4)
        pelt_res = rip_project_from_segments(
            x_h, y_h, pelt_segs_h, T_total=T_pairs, compute_wls=False, compute_split_wald=False,
            hac_lags=(h - 1 if h > 1 else 0), controls=ctrl_h
        )

        mosum_segs_h = half_open_trimmed_segments(T_pairs, vix_breaks, h=h, h_T=2, min_seg_len=4)
        rip_res = rip_project_from_segments(
            x_h, y_h, mosum_segs_h, T_total=T_pairs, compute_wls=False, compute_split_wald=False,
            hac_lags=(h - 1 if h > 1 else 0), controls=ctrl_h
        )
        split_info: dict[str, Any] = {}
        if h == 1:
            rip_split_1 = rip_project_from_segments(
                x_h, yh_fwl, mosum_segs_h, T_total=T_pairs, compute_wls=False, compute_split_wald=True
            )
            split_info = {
                "valid_split": bool(rip_split_1["valid_split"]),
                "w_inv": float(rip_split_1["w_inv"]) if rip_split_1["valid_split"] else None,
                "w_inv_pval": float(rip_split_1["w_inv_pval"]) if rip_split_1["valid_split"] else None,
            }

        rt_res = expanding_realtime_rip_regression(
            log_vix,
            spread,
            h=h,
            h_T=2,
            burn_in=burn_in,
            controls_full=spread[:, None],
            precomputed_last_break=causal_last_brk,
        )

        panel_a[f"h_{h}"] = {
            "Pooled-NW": {"beta": pnw["beta"], "se": pnw["se"], "t_stat": pnw["t_stat"]},
            "Pooled-And": {"beta": pand["beta"], "se": pand["se"], "t_stat": pand["t_stat"]},
            "FD-HAC": {"beta": fd_res["beta"], "se": fd_res["se"], "t_stat": fd_res["t_stat"]},
            "Block-Within": {"beta": blk_res["beta"], "se": blk_res["se"], "t_stat": blk_res["t_stat"]},
            "MS-EM": {"beta": msem_res["beta"], "se": msem_res["se"], "t_stat": msem_res["t_stat"]},
            "RIP-PELT": {"beta": pelt_res["beta"], "se": pelt_res["se"], "t_stat": pelt_res["t_stat"]},
            "RIP-MOSUM": {
                "beta": rip_res["beta"],
                "se": rip_res["se"],
                "t_stat": rip_res["t_stat"],
                "retained_frac": float(rip_res["n_ret"]) / float(N_h),
            },
            "RT-RIP-MOSUM": {
                "beta": rt_res["beta"],
                "se": rt_res["se"],
                "t_stat": rt_res["t_stat"],
                "n_ret": int(rt_res["n_ret"]),
            },
            **split_info,
        }

    d_spread = np.diff(spread)
    d_lvix = np.diff(log_vix)
    placebo_res = ols_bartlett_hac(d_lvix[5:], d_spread[:-5], bandwidth=l_nw_base)

    non_ind = {"VIX", "log_VIX", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"}
    ind_names = [c for c in ds["fields"] if c not in non_ind]
    if len(ind_names) != 49:
        raise RuntimeError(f"Expected 49 industries, got {len(ind_names)}")

    vix_segs_1 = half_open_trimmed_segments(T_pairs, vix_breaks, h=1, h_T=2, min_seg_len=4)
    vix_pelt_segs_1 = half_open_trimmed_segments(T_pairs, vix_pelt_breaks, h=1, h_T=2, min_seg_len=4)

    methods_net = ["Pooled-NW", "Direct-RIP", "VIX-RIP", "RT-VIX-RIP"]
    net_betas: dict[str, list[float]] = {m: [] for m in methods_net}
    net_tstats: dict[str, list[float]] = {m: [] for m in methods_net}
    net_pvals: dict[str, list[float]] = {m: [] for m in methods_net}
    raw_ind_break_counts: list[int] = []

    prespec_pairs = [
        ("Chips", "Softw"),
        ("Banks", "RlEst"),
        ("Oil", "Trans"),
        ("Rtail", "Whlsl"),
    ]
    prespec_set = set(prespec_pairs)
    prespec_results: dict[str, dict[str, dict[str, float]]] = {}

    rt_valid_t0: list[int] = []
    rt_slices: list[tuple[int, int]] = []
    for t0 in range(burn_in, T_pairs + 1):
        lb = int(causal_last_brk[t0])
        s_lo = (lb + 2 + 1) if lb > 0 else 1
        s_hi = t0 - 1
        if s_hi - s_lo + 1 >= 5:
            rt_valid_t0.append(t0)
            rt_slices.append((s_lo - 1, s_hi))
    rt_t0_arr = np.array(rt_valid_t0, dtype=np.int64)

    def causal_vix_demean_matrix(mat_2d: np.ndarray, shift_plus1: bool = False) -> np.ndarray:
        cs = np.zeros((mat_2d.shape[0] + 1, mat_2d.shape[1]), dtype=np.float64)
        np.cumsum(mat_2d, axis=0, out=cs[1:])
        lo_idx = np.array([a + (1 if shift_plus1 else 0) for a, _ in rt_slices], dtype=np.int64)
        hi_idx = np.array([b + (1 if shift_plus1 else 0) for _, b in rt_slices], dtype=np.int64)
        lens = (hi_idx - lo_idx)[:, None].astype(np.float64)
        means = (cs[hi_idx] - cs[lo_idx]) / lens
        cur_idx = rt_t0_arr if shift_plus1 else (rt_t0_arr - 1)
        return mat_2d[cur_idx] - means

    ind_mat = np.column_stack([arrs[name] for name in ind_names])
    mkt_col = mkt_rf[:, None]

    rt_X_ind = causal_vix_demean_matrix(ind_mat, shift_plus1=False)
    rt_Y_ind = causal_vix_demean_matrix(ind_mat, shift_plus1=True)
    rt_mkt = causal_vix_demean_matrix(mkt_col, shift_plus1=False)[:, 0]

    direct_segs_by_j: list[list[tuple[int, int]]] = []
    for j in range(49):
        _, _, _, brks_j = mosum_detect_breaks(ind_mat[:, j])
        raw_ind_break_counts.append(len(brks_j))
        direct_segs_by_j.append(half_open_trimmed_segments(T_pairs, brks_j, h=1, h_T=2, min_seg_len=4))

    def fast_pair_ols_hc_or_hac(
        xj: np.ndarray,
        yi: np.ndarray,
        ri_lag: np.ndarray,
        mkt_lag: np.ndarray,
        segments: list[tuple[int, int]] | None,
        hac_L: int,
        already_demeaned: bool = False,
    ) -> tuple[float, float, float]:
        if segments is not None:
            n_ret_p = sum(hi - lo for lo, hi in segments)
            dof_p = n_ret_p - len(segments) - 3
            xj_p = np.concatenate([xj[lo:hi] - float(np.mean(xj[lo:hi])) for lo, hi in segments])
            yi_p = np.concatenate([yi[lo:hi] - float(np.mean(yi[lo:hi])) for lo, hi in segments])
            ri_p = np.concatenate([ri_lag[lo:hi] - float(np.mean(ri_lag[lo:hi])) for lo, hi in segments])
            mk_p = np.concatenate([mkt_lag[lo:hi] - float(np.mean(mkt_lag[lo:hi])) for lo, hi in segments])
        elif already_demeaned:
            n_ret_p = len(xj)
            dof_p = n_ret_p - 3
            xj_p, yi_p, ri_p, mk_p = xj, yi, ri_lag, mkt_lag
        else:
            n_ret_p = len(xj)
            dof_p = n_ret_p - 4
            xj_p = xj - float(np.mean(xj))
            yi_p = yi - float(np.mean(yi))
            ri_p = ri_lag - float(np.mean(ri_lag))
            mk_p = mkt_lag - float(np.mean(mkt_lag))

        c11 = float(np.dot(ri_p, ri_p))
        c12 = float(np.dot(ri_p, mk_p))
        c22 = float(np.dot(mk_p, mk_p))
        det = c11 * c22 - c12 * c12
        if det <= 1e-14 or dof_p <= 2:
            return float("nan"), float("nan"), float("nan")
        inv11, inv12, inv22 = c22 / det, -c12 / det, c11 / det

        cx1 = float(np.dot(ri_p, xj_p))
        cx2 = float(np.dot(mk_p, xj_p))
        gx1 = inv11 * cx1 + inv12 * cx2
        gx2 = inv12 * cx1 + inv22 * cx2
        xt = xj_p - gx1 * ri_p - gx2 * mk_p

        cy1 = float(np.dot(ri_p, yi_p))
        cy2 = float(np.dot(mk_p, yi_p))
        gy1 = inv11 * cy1 + inv12 * cy2
        gy2 = inv12 * cy1 + inv22 * cy2
        yt = yi_p - gy1 * ri_p - gy2 * mk_p

        sxx = float(np.dot(xt, xt))
        if sxx <= 1e-14:
            return float("nan"), float("nan"), float("nan")
        beta_p = float(np.dot(xt, yt)) / sxx
        res_p = yt - beta_p * xt
        g_p = xt * res_p
        om0 = float(np.dot(g_p, g_p))
        meat = om0
        if hac_L > 0:
            for lag in range(1, min(hac_L, n_ret_p - 1) + 1):
                meat += 2.0 * (1.0 - float(lag) / float(hac_L + 1)) * float(np.dot(g_p[lag:], g_p[:-lag]))
            if meat <= 0.0:
                meat = om0
        se_p = math.sqrt((float(n_ret_p) / float(dof_p)) * meat) / sxx
        t_p = beta_p / se_p
        pval_p = float(2.0 * (1.0 - stats.norm.cdf(abs(t_p))))
        return beta_p, t_p, pval_p

    mkt_lag_full = mkt_rf[:-1]
    for j, src_name in enumerate(ind_names):
        xj_full = ind_mat[:-1, j]
        segs_dir_j = direct_segs_by_j[j]
        for i, dst_name in enumerate(ind_names):
            if i == j:
                continue
            yi_full = ind_mat[1:, i]
            ri_lag_full = ind_mat[:-1, i]

            b_pnw, t_pnw, p_pnw = fast_pair_ols_hc_or_hac(
                xj_full, yi_full, ri_lag_full, mkt_lag_full, segments=None, hac_L=l_nw_base
            )
            b_dir, t_dir, p_dir = fast_pair_ols_hc_or_hac(
                xj_full, yi_full, ri_lag_full, mkt_lag_full, segments=segs_dir_j, hac_L=0
            )
            b_vix, t_vix, p_vix = fast_pair_ols_hc_or_hac(
                xj_full, yi_full, ri_lag_full, mkt_lag_full, segments=vix_segs_1, hac_L=0
            )
            b_rt, t_rt, p_rt = fast_pair_ols_hc_or_hac(
                rt_X_ind[:, j],
                rt_Y_ind[:, i],
                rt_X_ind[:, i],
                rt_mkt,
                segments=None,
                hac_L=l_nw_base,
                already_demeaned=True,
            )

            for m_key, bv, tv, pv in (
                ("Pooled-NW", b_pnw, t_pnw, p_pnw),
                ("Direct-RIP", b_dir, t_dir, p_dir),
                ("VIX-RIP", b_vix, t_vix, p_vix),
                ("RT-VIX-RIP", b_rt, t_rt, p_rt),
            ):
                net_betas[m_key].append(bv)
                net_tstats[m_key].append(tv)
                net_pvals[m_key].append(pv)

            if (src_name, dst_name) in prespec_set:
                pair_label = f"{src_name}_to_{dst_name}"
                prespec_results[pair_label] = {
                    "Pooled-NW": {"beta": b_pnw, "t_stat": t_pnw, "pval": p_pnw},
                    "Direct-RIP": {"beta": b_dir, "t_stat": t_dir, "pval": p_dir},
                    "VIX-RIP": {"beta": b_vix, "t_stat": t_vix, "pval": p_vix},
                    "RT-VIX-RIP": {"beta": b_rt, "t_stat": t_rt, "pval": p_rt},
                }

    network_summary: dict[str, dict[str, Any]] = {}
    n_pairs = 49 * 48
    for m_key in methods_net:
        pv_arr = np.array(net_pvals[m_key], dtype=np.float64)
        bt_arr = np.array(net_betas[m_key], dtype=np.float64)
        ts_arr = np.array(net_tstats[m_key], dtype=np.float64)
        unadj = int(np.sum(pv_arr < 0.05))
        bh_cnt = benjamini_hochberg_discoveries(pv_arr, q_fdr=0.05)
        bonf_cnt = int(np.sum(pv_arr < (0.05 / float(n_pairs))))
        network_summary[m_key] = {
            "total_pairs": n_pairs,
            "unadj_005_count": unadj,
            "unadj_005_share": float(unadj) / float(n_pairs),
            "bh_005_count": bh_cnt,
            "bonf_005_count": bonf_cnt,
            "median_abs_beta": float(np.nanmedian(np.abs(bt_arr))),
            "median_abs_t": float(np.nanmedian(np.abs(ts_arr))),
        }

    taus_vix = [0] + vix_breaks + [N_days]
    seg_mean_curve = np.empty(N_days, dtype=np.float64)
    for idx_m in range(len(taus_vix) - 1):
        a0, b0 = taus_vix[idx_m], taus_vix[idx_m + 1]
        if b0 > a0:
            seg_mean_curve[a0:b0] = float(np.mean(log_vix[a0:b0]))

    def date_to_year_frac(d_str: str) -> float:
        yr, mo, dy = (int(x) for x in d_str.split("-"))
        return float(yr) + (float(mo - 1) * 30.4375 + float(dy - 1)) / 365.25

    step_ds = 21
    ds_indices = list(range(0, N_days, step_ds))
    if ds_indices[-1] != N_days - 1:
        ds_indices.append(N_days - 1)

    vix_plot_series = [
        {
            "year": round(date_to_year_frac(dates[idx]), 4),
            "log_vix": float(log_vix[idx]),
            "seg_mean": float(seg_mean_curve[idx]),
        }
        for idx in ds_indices
    ]
    vix_break_years = [round(date_to_year_frac(dates[min(N_days - 1, b)]), 4) for b in vix_breaks]

    forensic_audit = run_predetermined_forensic_audit(
        log_vix=log_vix,
        spread=spread,
        ind_mat=ind_mat,
        ind_names=ind_names,
        rf=arrs["RF"],
        mosum_segs_1=vix_segs_1,
        pelt_segs_1=vix_pelt_segs_1,
        l_nw_base=l_nw_base,
    )

    return {
        "n_trading_days": N_days,
        "start_date": dates[0],
        "end_date": dates[-1],
        "vix_mosum": {
            "sigma_u_hat": sigma_vix,
            "w_T": w_vix,
            "tau_T": tau_vix,
            "n_breaks": len(vix_breaks),
            "break_dates": [dates[min(N_days - 1, b)] for b in vix_breaks],
            "break_years": vix_break_years,
        },
        "panel_a_vix_spread": panel_a,
        "panel_a_forensic_audit": forensic_audit,
        "placebo_future_lead": {
            "beta": placebo_res["beta"],
            "se": placebo_res["se"],
            "t_stat": placebo_res["t_stat"],
        },
        "panel_b_industry_network": {
            "raw_return_median_breaks": float(np.median(raw_ind_break_counts)),
            "raw_return_max_breaks": int(np.max(raw_ind_break_counts)),
            "summary_2352": network_summary,
            "prespecified_pairs": prespec_results,
        },
        "vix_plot_series": vix_plot_series,
    }


# =============================================================================
# 7. LaTeX Formatting & Generation (Tables 1-6, Figures 1-3, Prose Macros)
# =============================================================================


def fmt_num(val: float | None, dp: int = 3, signed: bool = False) -> str:
    if val is None or not math.isfinite(val):
        return "NA"
    if abs(val) < 0.5 * (10 ** (-dp)):
        val = 0.0
    s = f"{val:+.{dp}f}" if signed else f"{val:.{dp}f}"
    if s.startswith("-"):
        return "$-$" + s[1:]
    if s.startswith("+"):
        return "+" + s[1:]
    return s


def build_tables_tex(
    t1_data: dict[str, Any],
    t2_data: dict[str, Any],
    t3_data: dict[str, Any],
    t4_data: dict[str, Any],
) -> str:
    """Generate publication-grade tables_wp02.tex (Tables 1-4) matching results_wp02.json 100%."""
    lines: list[str] = [
        "% Auto-generated by simulate_wp02.py (v2.1) -- DO NOT EDIT MANUALLY",
        "",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Two-State Contemporaneous Markov-Switching Predictive System ($K = 2$, $T = 600$, $M = 1500$ Paired Replications): Null Rejection Rate ($\\beta^\\star = 0$, Nominal $\\alpha = 0.05$), Bias, RMSE, Power ($\\beta^\\star = 0.25$), and Valid Runs.}",
        "\\label{tab:wp02_twostate}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4.2pt}",
        "\\renewcommand{\\arraystretch}{0.94}",
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "Persistence & Estimator & Null Rej. & (MC SE) & Bias & (MC SE) & RMSE & Power (Valid) \\\\",
        "\\midrule",
    ]

    for idx_p, p_key in enumerate(["p11_0.90", "p11_0.96", "p11_0.99"]):
        block = t1_data[p_key]
        p_val = block["p11"]
        lam2 = block["lambda_2"]
        p_label = f"$p_{{11}}={p_val:.2f}$ ($\\lambda_2={lam2:.2f}$)"
        for idx_e, ename in enumerate(ESTIMATOR_ORDER_TWOS):
            row = block["estimators"][ename]
            lead = p_label if idx_e == 0 else ""
            lines.append(
                f"{lead} & \\texttt{{{ename}}} & {fmt_num(row['null_rej'], 3)} & ({fmt_num(row['null_rej_se'], 3)}) "
                f"& {fmt_num(row['bias'], 4)} & ({fmt_num(row['bias_se'], 4)}) & {fmt_num(row['rmse'], 4)} "
                f"& {fmt_num(row['power'], 3)} ({int(row['valid_runs'])}) \\\\"
            )
        if idx_p < 2:
            lines.append("\\midrule")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\vspace{2pt}",
            "\\par\\raggedright\\scriptsize \\emph{Notes:} Symmetrically persistent chain $p_{11} = p_{22} \\in \\{0.90, 0.96, 0.99\\}$ with $\\mu_X = (-2.2, 2.2)^\\top$, $\\mu_Y = (-1.6, 1.6)^\\top$, $\\gamma_Y = (0, 0)^\\top$, $\\sigma_u = 0.75$, and $\\sigma_v = 1.00$. At $T = 600$, $T^{-1/2} \\approx 0.041$, so $p_{11} = 0.99$ ($1 - p_{11} = 0.010$) lies strictly inside the $\\kappa > 1/2$ domain, $p_{11} = 0.96$ ($1 - p_{11} = 0.040$) sits on the critical $\\kappa \\approx 1/2$ boundary, and $p_{11} = 0.90$ lies below it. Power denotes nominal-$5\\%$ rejection frequency $|t| > 1.960$ under $\\beta^\\star = 0.25$ (size-uncorrected); Valid reports non-NA runs out of $M = 1500$.",
            "\\end{table}",
            "",
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Three-State Asymmetric-Lag Heteroskedastic Markov-Switching Predictive System ($K = 3$, $T = 600$, $M = 1500$ Paired Replications): Null Rejection Rate ($\\beta^\\star = 0$), Bias, RMSE, Power ($\\beta^\\star = 0.25$), and Valid Runs.}",
            "\\label{tab:wp02_threestate}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{4.0pt}",
            "\\renewcommand{\\arraystretch}{0.92}",
            "\\begin{tabular}{llcccccc}",
            "\\toprule",
            "Persistence & Estimator & Null Rej. & (MC SE) & Bias & (MC SE) & RMSE & Power (Valid) \\\\",
            "\\midrule",
        ]
    )

    for idx_p, p_key in enumerate(["p11_0.90", "p11_0.96", "p11_0.99"]):
        block = t2_data[p_key]
        p_val = block["p11"]
        lam2 = block["lambda_2"]
        p_label = f"$p_{{11}}={p_val:.2f}$ ($\\lambda_2={lam2:.3f}$)"
        for idx_e, ename in enumerate(ESTIMATOR_ORDER_THREES):
            row = block["estimators"][ename]
            lead = p_label if idx_e == 0 else ""
            lines.append(
                f"{lead} & \\texttt{{{ename}}} & {fmt_num(row['null_rej'], 3)} & ({fmt_num(row['null_rej_se'], 3)}) "
                f"& {fmt_num(row['bias'], 4)} & ({fmt_num(row['bias_se'], 4)}) & {fmt_num(row['rmse'], 4)} "
                f"& {fmt_num(row['power'], 3)} ({int(row['valid_runs'])}) \\\\"
            )
        if idx_p < 2:
            lines.append("\\midrule")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\vspace{2pt}",
            "\\par\\raggedright\\scriptsize \\emph{Notes:} Reversible $3$-state generator $P(p_{11}) = I_3 + (1 - p_{11})Q_0$ with stationary distribution $\\pi = (0.30, 0.40, 0.30)^\\top$, $\\mu_X = (-3.0, 0, 3.0)^\\top$, $\\mu_Y = (-1.5, 0, 1.5)^\\top$, asymmetric lagged loading $\\gamma_Y = (-1.0, 0, 1.0)^\\top$, $\\sigma_u = (0.70, 0.75, 0.80)^\\top$, and $\\sigma_v = (0.90, 1.00, 1.15)^\\top$.",
            "\\end{table}",
            "",
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Analytical Confounding Bias, Minimax/Two-Point Risk Lower Bounds, and \\texttt{RIP-MOSUM} Localization Diagnostics ($T = 600$, $M = 1500$).}",
            "\\label{tab:wp02_theory}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{3.5pt}",
            "\\renewcommand{\\arraystretch}{0.96}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lcccccccc}",
            "\\toprule",
            "\\multicolumn{9}{l}{\\textbf{Panel A: Analytical Spectral Bias (Prop.~\\ref{prop:bias}) and Risk Lower Bounds (Prop.~\\ref{prop:submodel_minimax}, Thm.~\\ref{thm:minimax}) vs.\\ Monte Carlo}} \\\\",
            "\\midrule",
            "Design ($p_{11}$) & $\\mathcal{B}_{\\mathrm{OLS}}$ & MC OLS Bias (SE) & $\\mathcal{B}_{\\mathrm{FD}}$ & MC FD Bias & Submodel LB & Two-Point LB & \\texttt{RIP-MOSUM} RMSE & Oracle RMSE \\\\",
            "\\midrule",
        ]
    )

    for _, row in t3_data["panel_a"].items():
        d_lbl = f"$K={int(row['K'])},\\; p_{{11}}={row['p11']:.2f}$"
        lines.append(
            f"{d_lbl} & {fmt_num(row['theo_bias_ols'], 4)} & {fmt_num(row['mc_bias_ols'], 4)} ({fmt_num(row['mc_bias_ols_se'], 4)}) "
            f"& {fmt_num(row['theo_bias_fd'], 4)} & {fmt_num(row['mc_bias_fd'], 4)} & {fmt_num(row['submodel_rmse_lb'], 4)} "
            f"& {fmt_num(row['twopoint_rmse_lb'], 4)} & {fmt_num(row['rip_mosum_rmse'], 4)} & {fmt_num(row['oracle_rmse'], 4)} \\\\"
        )

    lines.extend(
        [
            "\\midrule",
            "\\multicolumn{9}{l}{\\textbf{Panel B: Single-Window \\texttt{RIP-MOSUM} Localization, Sample Retention, and Conditional Split-Invariance Diagnostics}} \\\\",
            "\\midrule",
            "Design ($p_{11}$) & Mean Jumps & Jump Recall & False Det./Path & Retained $N_{\\mathrm{ret}}/T$ & Straddling Share & Valid Split Rate & Rej.\\ $\\mid$ Valid Split & Asymp.\\ SE ($\\hat{\\beta}_{\\mathrm{RIP}}$) \\\\",
            "\\midrule",
        ]
    )

    for _, row in t3_data["panel_b"].items():
        d_lbl = f"$K={int(row['K'])},\\; p_{{11}}={row['p11']:.2f}$"
        lines.append(
            f"{d_lbl} & {fmt_num(row['mean_true_jumps'], 2)} & {fmt_num(row['jump_recall'], 3)} "
            f"& {fmt_num(row['false_detections_per_path'], 3)} & {fmt_num(row['retained_fraction'], 3)} "
            f"& {fmt_num(row['straddling_share'], 4)} & {fmt_num(row['valid_split_rate'], 3)} "
            f"& {fmt_num(row['cond_split_wald_rej'], 3)} & {fmt_num(row['asymp_se_rip'], 4)} \\\\"
        )

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\vspace{2pt}",
            "\\par\\raggedright\\scriptsize \\emph{Notes:} Jump Recall measures the proportion of true regime transitions $\\tau_j^\\star$ matched by a selected MOSUM peak within $|\\hat{\\tau}_m - \\tau_j^\\star| \\le w_T$ ($w_{600} = 6$); Straddling Share records the fraction of retained regression pairs $t \\in \\hat{\\mathcal{R}}$ with $S_t \\neq S_{t-1}$; Rej.\\ $\\mid$ Valid Split evaluates $\\mathbb{P}(W_{\\mathrm{inv}} > \\chi_{1,0.95}^2 \\mid \\mathcal{S}_{\\mathrm{split},T}(0.10))$ under $\\beta^\\star = 0$.",
            "\\end{table}",
            "",
            "\\begin{table}[htbp]",
            "\\centering",
            "\\caption{Triangular-Array Persistence Phase Transition, Half-Open Excision Ablation, and Innovation/Scaling Stress Tests ($M = 600$ Replications).}",
            "\\label{tab:wp02_ablation}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{4.0pt}",
            "\\renewcommand{\\arraystretch}{0.95}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lccccccc}",
            "\\toprule",
            "\\multicolumn{8}{l}{\\textbf{Panel A: Triangular-Array Persistence Scaling $P_T = I_3 + T^{-\\kappa}Q_0$ ($T = 1000$, $K = 3$ Asymmetric-Lag Design)}} \\\\",
            "\\midrule",
            "Exponent $\\kappa$ & Mean Jumps & Zero-Jump Share & Valid Run Rate & Full-Sample $t_{\\mathrm{RIP}}$ Rej. & \\texttt{RIP-MOSUM} RMSE & Valid Split Rate & Rej.\\ $\\mid$ Valid Split \\\\",
            "\\midrule",
        ]
    )

    for _, row in t4_data["panel_a_kappa"].items():
        lines.append(
            f"$\\kappa = {row['kappa']:.2f}$ & {fmt_num(row['mean_jumps'], 2)} & {fmt_num(row['zero_jump_share'], 3)} "
            f"& {fmt_num(row['valid_run_rate'], 3)} & {fmt_num(row['rip_null_rej'], 3)} & {fmt_num(row['rip_rmse'], 4)} "
            f"& {fmt_num(row['valid_split_rate'], 3)} & {fmt_num(row['cond_split_wald_rej'], 3)} \\\\"
        )

    lines.extend(
        [
            "\\midrule",
            "\\multicolumn{8}{l}{\\textbf{Panel B: Literal Definition~\\ref{def:rip} Half-Open Boundary Excision Ablation $h_T \\in \\{0, 1, 2, 4, 6\\}$ ($K = 3$, $p_{11} = 0.98$, $T = 600$)}} \\\\",
            "\\midrule",
            "Excision Radius & Retained $N_{\\mathrm{ret}}/T$ & Straddling Share & Null Rej.\\ ($\\beta^\\star=0$) & Bias ($\\beta^\\star=0.25$) & RMSE ($\\beta^\\star=0.25$) & Power ($\\beta^\\star=0.25$) & --- \\\\",
            "\\midrule",
        ]
    )

    for _, row in t4_data["panel_b_trimming"].items():
        lines.append(
            f"$h_T = {int(row['h_T'])}$ & {fmt_num(row['retained_fraction'], 3)} & {fmt_num(row['straddling_share'], 4)} "
            f"& {fmt_num(row['null_rej'], 3)} & {fmt_num(row['bias'], 4)} & {fmt_num(row['rmse'], 4)} "
            f"& {fmt_num(row['power'], 3)} & --- \\\\"
        )

    lines.extend(
        [
            "\\midrule",
            "\\multicolumn{8}{l}{\\textbf{Panel C: GARCH Martingale Stress Tests ($T = 600, p_{11} = 0.98$) and Triangular-Array Sample-Size Scaling $q_T = 1.20 T^{-0.65}$ ($K = 3$)}} \\\\",
            "\\midrule",
            "Specification & \\texttt{Pooled-NW} Rej. & \\texttt{RIP-MOSUM} Rej. & \\texttt{RIP-MOSUM} Bias & \\texttt{RIP-MOSUM} RMSE & \\texttt{RIP-WLS} RMSE & \\texttt{Oracle-GLS} RMSE & Thm.~\\ref{thm:minimax}(b) LB \\\\",
            "\\midrule",
        ]
    )

    innov_labels = {
        "gaussian": "Gaussian Baseline ($T=600$)",
        "t6_garch": "In-Assump.\\ $t_6$-GARCH(1,1) ($T=600$)",
        "t4_garch": "Stress $t_4$-GARCH(1,1) ($T=600$)",
    }
    for ikey in ("gaussian", "t6_garch", "t4_garch"):
        row = t4_data["panel_c_innovations"][ikey]
        lines.append(
            f"{innov_labels[ikey]} & {fmt_num(row['pooled_nw_null_rej'], 3)} & {fmt_num(row['rip_null_rej'], 3)} "
            f"& {fmt_num(row['rip_bias'], 4)} & {fmt_num(row['rip_rmse'], 4)} & {fmt_num(row['wls_rmse'], 4)} "
            f"& {fmt_num(row['oracle_gls_rmse'], 4)} & {fmt_num(row['twopoint_rmse_lb'], 4)} \\\\"
        )

    lines.append("\\midrule")
    for _, row in t4_data["panel_c_tscaling"].items():
        lines.append(
            f"Sample Horizon $T = {int(row['T'])}$ & {fmt_num(row['pooled_nw_null_rej'], 3)} & {fmt_num(row['rip_null_rej'], 3)} "
            f"& {fmt_num(row['rip_bias'], 4)} & {fmt_num(row['rip_rmse'], 4)} & {fmt_num(row['wls_rmse'], 4)} "
            f"& {fmt_num(row['oracle_gls_rmse'], 4)} & {fmt_num(row['twopoint_rmse_lb'], 4)} \\\\"
        )

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\vspace{2pt}",
            "\\par\\raggedright\\scriptsize \\emph{Notes:} In Panel~A, when $\\kappa = 1.50$, most sample paths experience zero jumps, so $\\mathcal{S}_{\\mathrm{split},T}(0.10)$ holds rarely while full-sample $t_{\\mathrm{RIP}}$ remains pivotal (Theorem~\\ref{thm:rip}(c)). In Panel~C, $t_6$-GARCH($0.06, 0.88$) satisfies uniform $(4+\\delta_0)$ moments (Proposition~\\ref{prop:heavy_tail}(b)), whereas $t_4$-GARCH($0.18, 0.72$) has infinite fourth moments; sample-size scaling uses $P_T = I_3 + 1.20 T^{-0.65} Q_0$.",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def build_figures_tex(fig_data: dict[str, Any]) -> str:
    """Generate Figures 1-2 in strict monochrome (#111111, #666666) + signal red (#D52B1E)."""
    f1 = fig_data["fig1_persistence_sweep"]
    f2_scale = fig_data["fig2a_t_scaling"]
    f2_lp = fig_data["fig2b_lp_horizon"]

    def coords(xs: list[float], ys: list[float], dp_x: int = 3, dp_y: int = 4) -> str:
        return " ".join(f"({x:.{dp_x}f},{y:.{dp_y}f})" for x, y in zip(xs, ys))

    lams = [float(r["lambda_2"]) for r in f1]
    c_fdr_pnw = coords(lams, [float(r["pooled_nw_rej"]) for r in f1])
    c_fdr_blk = coords(lams, [float(r["block_within_rej"]) for r in f1])
    c_fdr_fd = coords(lams, [float(r["fd_hac_rej"]) for r in f1])
    c_fdr_rip = coords(lams, [float(r["rip_mosum_rej"]) for r in f1])

    c_bias_theo_ols = coords(lams, [float(r["theo_bias_ols"]) for r in f1])
    c_bias_mc_ols = coords(lams, [float(r["mc_bias_ols"]) for r in f1])
    c_bias_blk = coords(lams, [float(r["mc_bias_block"]) for r in f1])
    c_bias_fd = coords(lams, [float(r["mc_bias_fd"]) for r in f1])
    c_bias_rip = coords(lams, [float(r["mc_bias_rip"]) for r in f1])

    ts = [float(r["T"]) for r in f2_scale]
    c_sc_ols = coords(ts, [float(r["pooled_ols_rmse"]) for r in f2_scale], dp_x=0)
    c_sc_rip = coords(ts, [float(r["rip_rmse"]) for r in f2_scale], dp_x=0)
    c_sc_wls = coords(ts, [float(r["wls_rmse"]) for r in f2_scale], dp_x=0)
    c_sc_ora = coords(ts, [float(r["oracle_gls_rmse"]) for r in f2_scale], dp_x=0)
    c_sc_lb = coords(ts, [float(r["twopoint_rmse_lb"]) for r in f2_scale], dp_x=0)

    hs = [float(r["h"]) for r in f2_lp]
    c_lp_theo = coords(hs, [float(r["theo_lp_bias"]) for r in f2_lp], dp_x=0)
    c_lp_ols = coords(hs, [float(r["mc_pooled_lp"]) for r in f2_lp], dp_x=0)
    c_lp_rip = coords(hs, [float(r["mc_rip_lp"]) for r in f2_lp], dp_x=0)

    return "\n".join(
        [
            "% Auto-generated by simulate_wp02.py (v2.1) -- DO NOT EDIT MANUALLY",
            "\\definecolor{tcblack}{HTML}{111111}",
            "\\definecolor{tcgray}{HTML}{666666}",
            "\\definecolor{tcred}{HTML}{D52B1E}",
            "",
            "\\begin{figure}[htbp]",
            "\\centering",
            "\\begin{tikzpicture}",
            "  \\begin{axis}[",
            "    name=ax1,",
            "    width=0.47\\textwidth,",
            "    height=5.2cm,",
            "    xlabel={Persistence Eigenvalue $\\lambda_2(P)$},",
            "    ylabel={Null Rejection Rate ($\\beta^\\star = 0$)},",
            "    xmin=0.48, xmax=1.01,",
            "    ymin=0.0, ymax=1.06,",
            "    xtick={0.50,0.65,0.80,0.90,0.99},",
            "    ytick={0.05,0.25,0.50,0.75,1.00},",
            "    tick label style={font=\\scriptsize},",
            "    label style={font=\\footnotesize},",
            "    title style={font=\\footnotesize\\bfseries},",
            "    title={(a) Type-I Error Across Persistence},",
            "    grid=major,",
            "    grid style={draw=tcgray!22},",
            "    legend style={font=\\tiny, at={(0.03,0.62)}, anchor=north west, draw=tcgray!50, fill=white, inner sep=1.5pt}",
            "  ]",
            f"    \\addplot[color=tcgray, dashed, line width=1.0pt, mark=square*, mark size=1.4pt] coordinates {{{c_fdr_pnw}}};",
            "    \\addlegendentry{\\texttt{Pooled-NW}}",
            f"    \\addplot[color=tcblack, dotted, line width=1.1pt, mark=triangle*, mark size=1.5pt] coordinates {{{c_fdr_blk}}};",
            "    \\addlegendentry{\\texttt{Block-Within}}",
            f"    \\addplot[color=tcgray, dashdotted, line width=1.0pt, mark=o, mark size=1.4pt] coordinates {{{c_fdr_fd}}};",
            "    \\addlegendentry{\\texttt{FD-HAC}}",
            f"    \\addplot[color=tcred, solid, line width=1.3pt, mark=*, mark size=1.5pt] coordinates {{{c_fdr_rip}}};",
            "    \\addlegendentry{\\texttt{RIP-MOSUM}}",
            "    \\addplot[color=tcblack, densely dashed, line width=0.6pt, forget plot] coordinates {(0.48,0.05) (1.01,0.05)};",
            "  \\end{axis}",
            "  \\begin{axis}[",
            "    at={(ax1.south east)}, xshift=1.25cm,",
            "    width=0.47\\textwidth,",
            "    height=5.2cm,",
            "    xlabel={Persistence Eigenvalue $\\lambda_2(P)$},",
            "    ylabel={Asymptotic / MC Slope Bias},",
            "    xmin=0.48, xmax=1.01,",
            "    ymin=-0.08, ymax=1.55,",
            "    xtick={0.50,0.65,0.80,0.90,0.99},",
            "    tick label style={font=\\scriptsize},",
            "    label style={font=\\footnotesize},",
            "    title style={font=\\footnotesize\\bfseries},",
            "    title={(b) Analytical vs.\\ Finite-Sample Bias},",
            "    grid=major,",
            "    grid style={draw=tcgray!22},",
            "    legend style={font=\\tiny, at={(0.03,0.97)}, anchor=north west, draw=tcgray!50, fill=white, inner sep=1.5pt}",
            "  ]",
            f"    \\addplot[color=tcblack, solid, line width=0.9pt] coordinates {{{c_bias_theo_ols}}};",
            "    \\addlegendentry{Prop.~\\ref{prop:bias} $\\mathcal{B}_{\\mathrm{OLS}}$}",
            f"    \\addplot[color=tcgray, only marks, mark=square, mark size=1.7pt] coordinates {{{c_bias_mc_ols}}};",
            "    \\addlegendentry{MC \\texttt{Pooled-OLS}}",
            f"    \\addplot[color=tcblack, dotted, line width=1.1pt, mark=triangle*, mark size=1.4pt] coordinates {{{c_bias_blk}}};",
            "    \\addlegendentry{MC \\texttt{Block-Within}}",
            f"    \\addplot[color=tcgray, dashdotted, line width=1.0pt, mark=o, mark size=1.4pt] coordinates {{{c_bias_fd}}};",
            "    \\addlegendentry{MC \\texttt{FD-HAC}}",
            f"    \\addplot[color=tcred, solid, line width=1.3pt, mark=*, mark size=1.5pt] coordinates {{{c_bias_rip}}};",
            "    \\addlegendentry{MC \\texttt{RIP-MOSUM}}",
            "    \\addplot[color=tcblack, densely dashed, line width=0.5pt, forget plot] coordinates {(0.48,0.0) (1.01,0.0)};",
            "  \\end{axis}",
            "\\end{tikzpicture}",
            "\\caption{Weak-to-Strong Persistence Sweep ($K = 2$ Asymmetric-Lag Design: $\\mu_X = (-2.4, 2.4)^\\top$, $\\mu_Y = (-1.4, 1.4)^\\top$, $\\gamma_Y = (-0.9, 0.9)^\\top$, $T = 600$, $M = 500$): (a)~Empirical Type-I error under $\\beta^\\star = 0$, transparently showing weak-persistence breakdown below the $\\kappa = 1/2$ spacing boundary and convergence toward $0.05$ as $\\lambda_2 \\to 0.99$; (b)~Analytical spectral bias $\\mathcal{B}_{\\mathrm{OLS}}$ vs.\\ Monte Carlo bias.}",
            "\\label{fig:wp02_bias_fdr}",
            "\\end{figure}",
            "",
            "\\begin{figure}[htbp]",
            "\\centering",
            "\\begin{tikzpicture}",
            "  \\begin{loglogaxis}[",
            "    name=ax2,",
            "    width=0.47\\textwidth,",
            "    height=5.2cm,",
            "    xlabel={Sample Horizon $T$},",
            "    ylabel={RMSE ($\\beta^\\star = 0.25$)},",
            "    xmin=175, xmax=3400,",
            "    ymin=0.004, ymax=6.50,",
            "    xtick={200,600,1500,3000},",
            "    xticklabels={200,600,1500,3000},",
            "    tick label style={font=\\scriptsize},",
            "    label style={font=\\footnotesize},",
            "    title style={font=\\footnotesize\\bfseries},",
            "    title={(a) Triangular-Array Scaling vs.\\ Bound},",
            "    grid=major,",
            "    grid style={draw=tcgray!22},",
            "    legend columns=2,",
            "    legend style={font=\\tiny, at={(0.97,0.97)}, anchor=north east, draw=tcgray!50, fill=white, inner sep=1.5pt, cells={anchor=west}}",
            "  ]",
            f"    \\addplot[color=tcgray, dashed, line width=1.0pt, mark=square*, mark size=1.4pt] coordinates {{{c_sc_ols}}};",
            "    \\addlegendentry{\\texttt{Pooled-OLS}}",
            f"    \\addplot[color=tcred, solid, line width=1.3pt, mark=*, mark size=1.5pt] coordinates {{{c_sc_rip}}};",
            "    \\addlegendentry{\\texttt{RIP-MOSUM}}",
            f"    \\addplot[color=tcblack, densely dashed, line width=1.0pt, mark=diamond*, mark size=1.5pt] coordinates {{{c_sc_wls}}};",
            "    \\addlegendentry{\\texttt{RIP-WLS}}",
            f"    \\addplot[color=tcblack, dotted, line width=1.0pt, mark=o, mark size=1.4pt] coordinates {{{c_sc_ora}}};",
            "    \\addlegendentry{\\texttt{Oracle-GLS}}",
            f"    \\addplot[color=tcgray, dashdotted, line width=0.95pt] coordinates {{{c_sc_lb}}};",
            "    \\addlegendentry{Thm.~\\ref{thm:minimax}(b) LB}",
            "  \\end{loglogaxis}",
            "  \\begin{axis}[",
            "    at={(ax2.south east)}, xshift=1.25cm,",
            "    width=0.47\\textwidth,",
            "    height=5.2cm,",
            "    xlabel={Local-Projection Horizon $h$},",
            "    ylabel={Mean Slope Estimate ($\\beta^\\star = 0$)},",
            "    xmin=0.5, xmax=20.8,",
            "    ymin=-0.06, ymax=0.72,",
            "    xtick={1,4,8,12,16,20},",
            "    tick label style={font=\\scriptsize},",
            "    label style={font=\\footnotesize},",
            "    title style={font=\\footnotesize\\bfseries},",
            "    title={(b) Multi-Horizon Local-Projection Profile},",
            "    grid=major,",
            "    grid style={draw=tcgray!22},",
            "    legend style={font=\\tiny, at={(0.97,0.97)}, anchor=north east, draw=tcgray!50, fill=white, inner sep=1.5pt}",
            "  ]",
            f"    \\addplot[color=tcblack, solid, line width=0.95pt] coordinates {{{c_lp_theo}}};",
            "    \\addlegendentry{Prop.~\\ref{prop:multihorizon} $\\mathcal{B}_{\\mathrm{OLS}}(h)$}",
            f"    \\addplot[color=tcgray, dashed, line width=1.0pt, mark=square*, mark size=1.4pt] coordinates {{{c_lp_ols}}};",
            "    \\addlegendentry{MC Pooled LP}",
            f"    \\addplot[color=tcred, solid, line width=1.3pt, mark=*, mark size=1.5pt] coordinates {{{c_lp_rip}}};",
            "    \\addlegendentry{MC \\texttt{RIP-MOSUM} LP}",
            "    \\addplot[color=tcblack, densely dashed, line width=0.5pt, forget plot] coordinates {(0.5,0.0) (20.8,0.0)};",
            "  \\end{axis}",
            "\\end{tikzpicture}",
            "\\caption{Risk Scaling and Multi-Horizon Local Projections: (a)~Log-log RMSE scaling under $P_T = I_3 + 1.20 T^{-0.65} Q_0$ ($K = 3$, $\\beta^\\star = 0.25$, $M = 600$) showing $\\mathcal{O}(T^{-1/2})$ convergence of \\texttt{RIP-MOSUM} and \\texttt{RIP-WLS} parallel to Theorem~\\ref{thm:minimax}(b); (b)~Jord\\`a local-projection slopes across $h \\in [1, 20]$ under $\\beta^\\star = 0$ ($K = 2$, $p_{11} = 0.98$, $\\lambda_2 = 0.96$, $T = 800$, $M = 500$).}",
            "\\label{fig:wp02_scaling_irf}",
            "\\end{figure}",
            "",
        ]
    )


def build_empirical_tex(emp: dict[str, Any]) -> str:
    """Generate Tables 5-7 and Figure 3 (empirical_wp02.tex) from frozen 2000-2024 daily data."""
    pa = emp["panel_a_vix_spread"]
    fa = emp["panel_a_forensic_audit"]
    pl = emp["placebo_future_lead"]
    pb = emp["panel_b_industry_network"]
    n_days = int(emp["n_trading_days"])
    n_brk = int(emp["vix_mosum"]["n_breaks"])
    split_h1 = pa["h_1"]
    split_note = (
        f"valid split satisfied ($W_{{\\mathrm{{inv}}}} = {fmt_num(split_h1['w_inv'], 2)}$, $p = {fmt_num(split_h1['w_inv_pval'], 3)}$)"
        if split_h1.get("valid_split", False)
        else "valid split not triggered"
    )

    horizons = [1, 2, 5, 10, 21]
    emp_methods = [
        ("Pooled-NW", "\\texttt{Pooled-NW}"),
        ("Pooled-And", "\\texttt{Pooled-And}"),
        ("FD-HAC", "\\texttt{FD-HAC}"),
        ("Block-Within", "\\texttt{Block-Within}"),
        ("MS-EM", "2-State \\texttt{MS-EM}"),
        ("RIP-PELT", "\\texttt{RIP-PELT}"),
        ("RIP-MOSUM", "Offline \\texttt{RIP-MOSUM}"),
        ("RT-RIP-MOSUM", "Real-Time \\texttt{RIP-MOSUM}"),
    ]

    lines: list[str] = [
        "% Auto-generated by simulate_wp02.py (v2.1) -- DO NOT EDIT MANUALLY",
        "",
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{Multi-Horizon Predictive Regressions of Daily Cyclical-Minus-Defensive Industry Spread ($\\mathrm{{Banks}}_t - \\mathrm{{Util}}_t$) on Lagged Implied Log-Volatility $\\log\\mathrm{{VIX}}_{{t-1}}$ Controlling for Own Lag ({emp['start_date']} to {emp['end_date']}, $N = {n_days}$ Trading Days).}}",
        "\\label{tab:wp02_emp_vix}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4.2pt}",
        "\\renewcommand{\\arraystretch}{0.95}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Estimator & $h = 1$ & $h = 2$ & $h = 5$ & $h = 10$ & $h = 21$ \\\\",
        "\\midrule",
    ]

    for m_key, m_lbl in emp_methods:
        b_cells = [fmt_num(pa[f"h_{h}"][m_key]["beta"], 3) for h in horizons]
        t_cells = [f"({fmt_num(pa[f'h_{h}'][m_key]['t_stat'], 2)})" for h in horizons]
        lines.append(f"{m_lbl} $\\hat{{\\beta}}_h$ & " + " & ".join(b_cells) + " \\\\")
        lines.append(f"\\quad $(t\\text{{-stat}})$ & " + " & ".join(t_cells) + " \\\\[2pt]")

    ret_cells = [fmt_num(pa[f"h_{h}"]["RIP-MOSUM"]["retained_frac"], 3) for h in horizons]
    lines.extend(
        [
            "\\midrule",
            "Offline \\texttt{RIP-MOSUM} Retained Share & " + " & ".join(ret_cells) + " \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\vspace{2pt}",
            f"\\par\\raggedright\\scriptsize \\emph{{Notes:}} Dependent variable is $(\\mathrm{{Banks}} - \\mathrm{{Util}})_{{t+h-1}}$ (percentage points/day); all specifications include $(\\mathrm{{Banks}} - \\mathrm{{Util}})_{{t-1}}$. On $\\log\\mathrm{{VIX}}_t$, Definition~\\ref{{def:rip}} ($w_T = {int(emp['vix_mosum']['w_T'])}$, $\\tau_T = {fmt_num(emp['vix_mosum']['tau_T'], 2)}$, $h_T = 2$) detects {n_brk} transitions; at $h = 1$, {split_note}. Because $\\log\\mathrm{{VIX}}_{{t-1}}$ is predetermined rather than strictly exogenous ($\\hat{{\\gamma}} < 0$), the positive $h = 1$ within-segment slopes reflect finite-sample within-segment Stambaugh distortion (diagnosed in Table~\\ref{{tab:wp02_emp_forensic}}). Time-reversed placebo ($\\Delta(\\mathrm{{Banks}}-\\mathrm{{Util}})_t$ on future $\\Delta\\log\\mathrm{{VIX}}_{{t+5}}$): $\\hat{{\\beta}} =$ {fmt_num(pl['beta'], 3)} ($t =$ {fmt_num(pl['t_stat'], 2)}).",
            "\\end{table}",
            "",
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{Forensic Predetermined-Regressor Within-Segment Stambaugh Bias Decomposition, 49-Industry Uncentered Squared-Slope Alignment, and Retrospective One-Sided Score Audit ({emp['start_date']} to {emp['end_date']}, $N = {n_days}$ Days).}}",
            "\\label{tab:wp02_emp_forensic}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{3.6pt}",
            "\\renewcommand{\\arraystretch}{0.94}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lccccccc}",
            "\\toprule",
            f"\\multicolumn{{8}}{{l}}{{\\textbf{{Panel A: Same-Mask Within-Segment Stambaugh Bias Diagnostic on $\\mathrm{{Banks}}_t - \\mathrm{{Util}}_t$ ($h = 1$, Prop.~\\ref{{prop:within_stambaugh}}; Full-Sample $\\hat{{\\rho}} = {fmt_num(fa['baseline_ar1_rho_univar'], 4)}$)}}}} \\\\",
            "\\midrule",
            "Specification / Estimator & $N_{\\mathrm{ret}}$ & Observed $\\hat{\\beta}_P$ & $(t\\text{-stat})$ & Same-Mask $\\hat{\\rho}_P$ & Exposure $\\hat{\\gamma}$ & $\\widehat{\\mathrm{Bias}}_P = \\hat{\\gamma}(\\hat{\\rho}_P - \\hat{\\rho})$ & Adjusted $\\hat{\\beta}_P - \\widehat{\\mathrm{Bias}}_P$ \\\\",
            "\\midrule",
        ]
    )

    sm_u = fa["same_mask_univariate"]
    sm_c = fa["same_mask_ownlag_controlled"]
    forensic_est_order = [
        ("RIP-MOSUM", "\\texttt{RIP-MOSUM}"),
        ("RIP-PELT", "\\texttt{RIP-PELT}"),
        ("Block-Within", "\\texttt{Block-Within}"),
        ("FD", "\\texttt{FD}"),
    ]
    for e_key, e_lbl in forensic_est_order:
        ru = sm_u[e_key]
        lines.append(
            f"Univariate {e_lbl} & {int(ru['n_ret'])} & {fmt_num(ru['beta_P'], 3, signed=True)} "
            f"& ({fmt_num(ru['t_stat_P'], 2)}) & {fmt_num(ru['rho_P'], 4)} & {fmt_num(ru['gamma_hat'], 3)} "
            f"& {fmt_num(ru['bias_diagnostic'], 3, signed=True)} & {fmt_num(ru['bias_adjusted_beta'], 3, signed=True)} \\\\"
        )
    lines.append("\\midrule")
    for e_key, e_lbl in forensic_est_order:
        rc = sm_c[e_key]
        ctrl_lbl = "\\texttt{FD-HAC}" if e_key == "FD" else e_lbl
        lines.append(
            f"Own-Lag Ctrl.\\ {ctrl_lbl} & {int(rc['n_ret'])} & {fmt_num(rc['beta_P'], 3, signed=True)} "
            f"& ({fmt_num(rc['t_stat_P'], 2)}) & {fmt_num(rc['rho_P'], 4)} & {fmt_num(rc['gamma_hat'], 3)} "
            f"& {fmt_num(rc['bias_diagnostic'], 3, signed=True)} & {fmt_num(rc['bias_adjusted_beta'], 3, signed=True)} \\\\"
        )

    lines.extend(
        [
            "\\midrule",
            "\\multicolumn{8}{l}{\\textbf{Panel B: Cross-Sectional Distortion Alignment Across All 49 Value-Weighted French Industries ($h = 1$, Excess Returns $R_{i,t} - \\mathrm{RF}_t$)}} \\\\",
            "\\midrule",
            "Estimator & Industries & Same-Mask $\\hat{\\rho}_P$ & Mean $|\\hat{\\beta}_{P,i}|$ & Mean $|\\widehat{\\mathrm{Bias}}_{P,i}|$ & RMS($\\hat{\\beta}_{P,i} - \\widehat{\\mathrm{Bias}}_{P,i}$) & Uncentered Sq.-Slope Align.\\ (Univar.) & Uncentered Sq.-Slope Align.\\ (Ctrl.) \\\\",
            "\\midrule",
        ]
    )

    cs49 = fa["cross_section_49_industries"]
    for e_key, e_lbl in forensic_est_order:
        r49 = cs49[e_key]
        lines.append(
            f"{e_lbl} & {int(r49['n_industries'])} & {fmt_num(r49['rho_P_univar'], 4)} "
            f"& {fmt_num(r49['mean_abs_beta_univar'], 3)} & {fmt_num(r49['mean_abs_bias_univar'], 3)} "
            f"& {fmt_num(r49['rms_residual_univar'], 3)} & {fmt_num(r49['uncentered_sq_slope_alignment_univar'], 4)} "
            f"& {fmt_num(r49['uncentered_sq_slope_alignment_ownlag'], 4)} \\\\"
        )

    hj = fa["retrospective_onesided_hjalmarsson"]
    lines.extend(
        [
            "\\midrule",
            f"\\multicolumn{{8}}{{l}}{{\\textbf{{Panel C: Retrospective One-Sided Backward/Forward Score on $\\mathrm{{Banks}}_t - \\mathrm{{Util}}_t$ (\\citealp{{hjalmarsson2006}}, \\S 3.3; $B = {int(hj['n_randomizations'])}$ Sign Randomizations)}}}} \\\\",
            "\\midrule",
            "Window $(\\ell, q)$ & $N_{\\ell,q}$ & IV Slope $\\hat{\\beta}_{\\ell,q}^{\\mathrm{OS}}$ & Null Score $t_{\\ell,q}^{\\mathrm{OS}}$ & Variance Kernel & Rebuilt-AR Pair-Sign $p$ & Fixed-VIX Resid.-Sign $p$ & Timing Availability \\\\",
            "\\midrule",
        ]
    )

    for wrow in hj["windows"]:
        vkern = f"Bartlett ($2q={2 * int(wrow['q'])}$)" if wrow["used_bartlett_fallback"] else f"Flat-Top ($q={int(wrow['q'])}$)"
        lines.append(
            f"$(\\ell, q) = ({int(wrow['ell'])}, {int(wrow['q'])})$ & {int(wrow['n_eff'])} "
            f"& {fmt_num(wrow['beta_os'], 3, signed=True)} & {fmt_num(wrow['t_os'], 3, signed=True)} "
            f"& {vkern} & {fmt_num(wrow['pval_rebuilt_ar_pair_sign'], 3)} "
            f"& {fmt_num(wrow['pval_fixed_vix_resid_sign'], 3)} & Retrospective ($t + {int(wrow['q'])}$) \\\\"
        )

    lines.extend(
        [
            "\\midrule",
            f"Grid Supremum $\\max_{{(\\ell,q)}} |t_{{\\ell,q}}^{{\\mathrm{{OS}}}}|$ & 5 Windows & --- "
            f"& {fmt_num(hj['sup_abs_t'], 3)} & --- & {fmt_num(hj['sup_pval_rebuilt_ar_pair_sign'], 3)} "
            f"& {fmt_num(hj['sup_pval_fixed_vix_resid_sign'], 3)} & Side-by-Side (Unpooled) \\\\",
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\vspace{2pt}",
            "\\par\\raggedright\\scriptsize \\emph{Notes:} In Panel~A, Univariate rows evaluate $Y_t = \\alpha_m + \\beta\\log\\mathrm{VIX}_{t-1} + u_t$ directly under Proposition~\\ref{prop:within_stambaugh}, while Own-Lag Ctrl.\\ rows partial out $(\\mathrm{Banks} - \\mathrm{Util})_{t-1}$ identically to Table~\\ref{tab:wp02_emp_vix} ($h = 1$). In Panel~B, Uncentered Sq.-Slope Align.\\ reports $1 - \\sum_{i=1}^{49}(\\hat{\\beta}_{P,i} - \\widehat{\\mathrm{Bias}}_{P,i})^2 / \\sum_{i=1}^{49}\\hat{\\beta}_{P,i}^2$ (an uncentered squared-slope alignment metric, not ordinary centered $R^2$ or standalone causal proof). In Panel~C, two-sided randomization $p$-values $(1 + \\#\\{|T^{(b)}| \\ge |T_{\\mathrm{obs}}|\\})/(B + 1)$ ($B = 1000$, seed $20260221$) are reported separately under (i)~rebuilt-AR innovation-pair sign flips $(s_t\\hat{\\eta}_t, s_t\\hat{e}_{0,t})$ and (ii)~fixed-VIX-path return-residual sign flips $s_t\\hat{e}_{0,t}$ without pooling.",
            "\\end{table}",
            "",
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{Cross-Industry Daily Return Lead-Lag Audit Across All $49 \\times 48 = 2352$ Directed Pairs Controlling for Own Lag and Lagged Market Excess Return ({emp['start_date']} to {emp['end_date']}).}}",
            "\\label{tab:wp02_emp_industry}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{4.0pt}",
            "\\renewcommand{\\arraystretch}{0.96}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lcccccc}",
            "\\toprule",
            "\\multicolumn{7}{l}{\\textbf{Panel A: Network-Wide Discovery Counts and Effect Sizes Across $2352$ Directed Industry Pairs}} \\\\",
            "\\midrule",
            "Method & Total Pairs & Unadjusted $p < 0.05$ & Share ($p < 0.05$) & BH FDR ($q = 0.05$) & Bonferroni ($\\alpha = 0.05$) & Median $|\\hat{\\beta}_{ij}|$ \\\\",
            "\\midrule",
        ]
    )

    net_labels = [
        ("Pooled-NW", "\\texttt{Pooled-NW} (Full Sample)"),
        ("Direct-RIP", "Direct Return-Mean \\texttt{RIP-MOSUM}"),
        ("VIX-RIP", "$\\log\\mathrm{VIX}$-Conditioned Offline \\texttt{RIP}"),
        ("RT-VIX-RIP", "$\\log\\mathrm{VIX}$-Conditioned Real-Time \\texttt{RIP}"),
    ]
    for n_key, n_lbl in net_labels:
        srow = pb["summary_2352"][n_key]
        lines.append(
            f"{n_lbl} & {int(srow['total_pairs'])} & {int(srow['unadj_005_count'])} "
            f"& {fmt_num(srow['unadj_005_share'], 3)} & {int(srow['bh_005_count'])} "
            f"& {int(srow['bonf_005_count'])} & {fmt_num(srow['median_abs_beta'], 4)} \\\\"
        )

    lines.extend(
        [
            "\\midrule",
            "\\multicolumn{7}{l}{\\textbf{Panel B: Prespecified Supply-Chain and Financial-Transmission Directed Industry Pairs ($\\hat{\\beta}_{ij}$ and $t$-statistic)}} \\\\",
            "\\midrule",
            "Directed Link ($j \\to i$) & \\texttt{Pooled-NW} $\\hat{\\beta}$ ($t$) & Direct \\texttt{RIP} $\\hat{\\beta}$ ($t$) & Offline VIX-\\texttt{RIP} $\\hat{\\beta}$ ($t$) & Real-Time VIX-\\texttt{RIP} $\\hat{\\beta}$ ($t$) & --- & --- \\\\",
            "\\midrule",
        ]
    )

    pair_titles = [
        ("Chips_to_Softw", "\\texttt{Chips} $\\to$ \\texttt{Softw}"),
        ("Banks_to_RlEst", "\\texttt{Banks} $\\to$ \\texttt{RlEst}"),
        ("Oil_to_Trans", "\\texttt{Oil} $\\to$ \\texttt{Trans}"),
        ("Rtail_to_Whlsl", "\\texttt{Rtail} $\\to$ \\texttt{Whlsl}"),
    ]
    for p_key, p_lbl in pair_titles:
        prow = pb["prespecified_pairs"][p_key]
        c_pnw = f"{fmt_num(prow['Pooled-NW']['beta'], 4)} ({fmt_num(prow['Pooled-NW']['t_stat'], 2)})"
        c_dir = f"{fmt_num(prow['Direct-RIP']['beta'], 4)} ({fmt_num(prow['Direct-RIP']['t_stat'], 2)})"
        c_vix = f"{fmt_num(prow['VIX-RIP']['beta'], 4)} ({fmt_num(prow['VIX-RIP']['t_stat'], 2)})"
        c_rt = f"{fmt_num(prow['RT-VIX-RIP']['beta'], 4)} ({fmt_num(prow['RT-VIX-RIP']['t_stat'], 2)})"
        lines.append(f"{p_lbl} & {c_pnw} & {c_dir} & {c_vix} & {c_rt} & --- & --- \\\\")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\vspace{2pt}",
            f"\\par\\raggedright\\scriptsize \\emph{{Notes:}} Each cell estimates $R_{{i,t}} = \\alpha_{{ij}} + \\beta_{{ij}} R_{{j,t-1}} + \\rho_{{ij}} R_{{i,t-1}} + \\theta_{{ij}}\\mathrm{{Mkt\\text{{-}}RF}}_{{t-1}} + \\varepsilon_{{ij,t}}$. Direct Return-Mean \\texttt{{RIP-MOSUM}} detects a median of {fmt_num(pb['raw_return_median_breaks'], 1)} (maximum {int(pb['raw_return_max_breaks'])}) localized crash-cluster breaks across the 49 raw daily return series over 25 years (versus {n_brk} persistent transitions on $\\log\\mathrm{{VIX}}_t$), reflecting near-zero conditional mean separation outside extreme market crashes.",
            "\\end{table}",
            "",
        ]
    )

    vix_pts = emp["vix_plot_series"]
    c_lvix = " ".join(f"({p['year']:.3f},{p['log_vix']:.3f})" for p in vix_pts)
    c_smean = " ".join(f"({p['year']:.3f},{p['seg_mean']:.3f})" for p in vix_pts)

    c_emp_t_pnw = " ".join(f"({h},{pa[f'h_{h}']['Pooled-NW']['t_stat']:.3f})" for h in horizons)
    c_emp_t_rip = " ".join(f"({h},{pa[f'h_{h}']['RIP-MOSUM']['t_stat']:.3f})" for h in horizons)
    c_emp_t_rt = " ".join(f"({h},{pa[f'h_{h}']['RT-RIP-MOSUM']['t_stat']:.3f})" for h in horizons)

    lines.extend(
        [
            "\\begin{figure}[htbp]",
            "\\centering",
            "\\begin{tikzpicture}",
            "  \\begin{axis}[",
            "    name=emp1,",
            "    width=0.47\\textwidth,",
            "    height=5.0cm,",
            "    xlabel={Calendar Year},",
            "    ylabel={$\\log\\mathrm{VIX}_t$},",
            "    xmin=1999.7, xmax=2025.3,",
            "    ymin=2.10, ymax=4.85,",
            "    xtick={2000,2005,2010,2015,2020,2025},",
            "    xticklabels={2000,2005,2010,2015,2020,2025},",
            "    tick label style={font=\\scriptsize},",
            "    label style={font=\\footnotesize},",
            "    title style={font=\\footnotesize\\bfseries},",
            "    title={(a) Daily $\\log\\mathrm{VIX}_t$ and \\texttt{RIP-MOSUM} Regimes},",
            "    grid=major,",
            "    grid style={draw=tcgray!22},",
            "    legend style={font=\\tiny, at={(0.03,0.97)}, anchor=north west, draw=tcgray!50, fill=white, inner sep=1.5pt}",
            "  ]",
            f"    \\addplot[color=tcgray, solid, line width=0.65pt] coordinates {{{c_lvix}}};",
            "    \\addlegendentry{Observed $\\log\\mathrm{VIX}_t$}",
            f"    \\addplot[color=tcred, solid, line width=1.15pt] coordinates {{{c_smean}}};",
            "    \\addlegendentry{\\texttt{RIP-MOSUM} Segment Mean}",
            "  \\end{axis}",
            "  \\begin{axis}[",
            "    at={(emp1.south east)}, xshift=1.25cm,",
            "    width=0.47\\textwidth,",
            "    height=5.0cm,",
            "    xlabel={Forecast Horizon $h$ (Trading Days)},",
            "    ylabel={Regression $t$-Statistic ($\\mathrm{Banks}-\\mathrm{Util}$)},",
            "    xmin=0.5, xmax=22.0,",
            "    xtick={1,2,5,10,21},",
            "    tick label style={font=\\scriptsize},",
            "    label style={font=\\footnotesize},",
            "    title style={font=\\footnotesize\\bfseries},",
            "    title={(b) Spread Regression $t$-Profile Across $h$},",
            "    grid=major,",
            "    grid style={draw=tcgray!22},",
            "    legend style={font=\\tiny, at={(0.97,0.97)}, anchor=north east, draw=tcgray!50, fill=white, inner sep=1.5pt}",
            "  ]",
            f"    \\addplot[color=tcgray, dashed, line width=1.05pt, mark=square*, mark size=1.5pt] coordinates {{{c_emp_t_pnw}}};",
            "    \\addlegendentry{\\texttt{Pooled-NW}}",
            f"    \\addplot[color=tcred, solid, line width=1.3pt, mark=*, mark size=1.5pt] coordinates {{{c_emp_t_rip}}};",
            "    \\addlegendentry{Offline \\texttt{RIP-MOSUM}}",
            f"    \\addplot[color=tcblack, dotted, line width=1.15pt, mark=triangle*, mark size=1.6pt] coordinates {{{c_emp_t_rt}}};",
            "    \\addlegendentry{Real-Time \\texttt{RIP-MOSUM}}",
            "    \\addplot[color=tcblack, densely dashed, line width=0.5pt, forget plot] coordinates {(0.5,1.96) (22.0,1.96)};",
            "    \\addplot[color=tcblack, densely dashed, line width=0.5pt, forget plot] coordinates {(0.5,-1.96) (22.0,-1.96)};",
            "  \\end{axis}",
            "\\end{tikzpicture}",
            f"\\caption{{Empirical Volatility Regimes and Multi-Horizon Spread Regression $t$-Profile (2000--2024): (a)~Monthly-sampled $\\log\\mathrm{{VIX}}_t$ trajectory overlaid with piecewise-constant \\texttt{{RIP-MOSUM}} segment means across {n_brk} detected transitions; (b)~Multi-horizon $t$-statistics for $(\\mathrm{{Banks}} - \\mathrm{{Util}})_{{t+h-1}}$ on $\\log\\mathrm{{VIX}}_{{t-1}}$ with $\\pm 1.96$ reference bands, where the elevated $h = 1$ within-segment $t$-statistics reflect predetermined-regressor within-segment Stambaugh distortion (Table~\\ref{{tab:wp02_emp_forensic}}).}}",
            "\\label{fig:wp02_empirical}",
            "\\end{figure}",
            "",
        ]
    )
    return "\n".join(lines)


def build_macros_tex(
    t1_data: dict[str, Any],
    t2_data: dict[str, Any],
    t3_data: dict[str, Any],
    t4_data: dict[str, Any],
    fig_data: dict[str, Any],
    emp_data: dict[str, Any],
) -> str:
    """Write all prose macros referenced in TC-WP-2026-02.tex directly from computed results."""
    t1_96 = t1_data["p11_0.96"]["estimators"]
    t1_99 = t1_data["p11_0.99"]["estimators"]
    t2_96 = t2_data["p11_0.96"]["estimators"]
    t2_99 = t2_data["p11_0.99"]["estimators"]
    sub_lb = t3_data["panel_a"]["K2_p11_0.90"]["submodel_rmse_lb"]
    tr0 = t4_data["panel_b_trimming"]["hT_0"]
    tr2 = t4_data["panel_b_trimming"]["hT_2"]
    g6 = t4_data["panel_c_innovations"]["t6_garch"]
    g4 = t4_data["panel_c_innovations"]["t4_garch"]
    f1_lam50 = fig_data["fig1_persistence_sweep"][0]
    pa = emp_data["panel_a_vix_spread"]
    pb_sum = emp_data["panel_b_industry_network"]["summary_2352"]

    fa = emp_data["panel_a_forensic_audit"]
    sm_u = fa["same_mask_univariate"]
    sm_c = fa["same_mask_ownlag_controlled"]
    cs49 = fa["cross_section_49_industries"]
    hj = fa["retrospective_onesided_hjalmarsson"]
    hj_21 = next(w for w in hj["windows"] if w["ell"] == 21 and w["q"] == 21)

    macros = {
        "valSubmodelLB": fmt_num(sub_lb, 4),
        "valTwoStateRipRejNinetyNine": fmt_num(t1_99["RIP-MOSUM"]["null_rej"], 3),
        "valThreeStateRipRejNinetyNine": fmt_num(t2_99["RIP-MOSUM"]["null_rej"], 3),
        "valTwoStatePeltRejNinetySix": fmt_num(t1_96["RIP-PELT"]["null_rej"], 3),
        "valThreeStatePeltRejNinetySix": fmt_num(t2_96["RIP-PELT"]["null_rej"], 3),
        "valTwoStateRipRejNinetySix": fmt_num(t1_96["RIP-MOSUM"]["null_rej"], 3),
        "valThreeStateRipRejNinetySix": fmt_num(t2_96["RIP-MOSUM"]["null_rej"], 3),
        "valThreeStateBlockRejNinetySix": fmt_num(t2_96["Block-Within"]["null_rej"], 3),
        "valThreeStateMsEmRejNinetySix": fmt_num(t2_96["MS-EM"]["null_rej"], 3),
        "valThreeStateJointRejNinetySix": fmt_num(t2_96["Joint-Seg"]["null_rej"], 3),
        "valTrimZeroBias": fmt_num(tr0["bias"], 4),
        "valTrimZeroRej": fmt_num(tr0["null_rej"], 3),
        "valTrimTwoBias": fmt_num(tr2["bias"], 4),
        "valTrimTwoRej": fmt_num(tr2["null_rej"], 3),
        "valGarchSixRipRej": fmt_num(g6["rip_null_rej"], 3),
        "valGarchFourRipRej": fmt_num(g4["rip_null_rej"], 3),
        "valWeakLamFiftyBias": fmt_num(f1_lam50["mc_bias_rip"], 4),
        "valWeakLamFiftyRej": fmt_num(f1_lam50["rip_mosum_rej"], 3),
        "valEmpDays": f"{int(emp_data['n_trading_days']):,}",
        "valEmpVixBreaks": f"{int(emp_data['vix_mosum']['n_breaks'])}",
        "valEmpPooledHOne": fmt_num(pa["h_1"]["Pooled-NW"]["t_stat"], 2),
        "valEmpPooledHTwentyOne": fmt_num(pa["h_21"]["Pooled-NW"]["t_stat"], 2),
        "valEmpRipBetaHOne": fmt_num(pa["h_1"]["RIP-MOSUM"]["beta"], 3),
        "valEmpPeltBetaHOne": fmt_num(pa["h_1"]["RIP-PELT"]["beta"], 3),
        "valEmpRipHOne": fmt_num(pa["h_1"]["RIP-MOSUM"]["t_stat"], 2),
        "valEmpRipHTwentyOne": fmt_num(pa["h_21"]["RIP-MOSUM"]["t_stat"], 2),
        "valEmpRtRipHOne": fmt_num(pa["h_1"]["RT-RIP-MOSUM"]["t_stat"], 2),
        "valEmpRtRipHTwentyOne": fmt_num(pa["h_21"]["RT-RIP-MOSUM"]["t_stat"], 2),
        "valEmpPlaceboT": fmt_num(emp_data["placebo_future_lead"]["t_stat"], 2),
        "valEmpSplitW": fmt_num(pa["h_1"].get("w_inv"), 2),
        "valEmpVixRho": fmt_num(fa["baseline_ar1_rho_univar"], 4),
        "valEmpGammaUnivar": fmt_num(fa["baseline_gamma_univar"], 3),
        "valEmpGammaCtrl": fmt_num(fa["baseline_gamma_ownlag"], 3),
        "valEmpRipRhoPUnivar": fmt_num(sm_u["RIP-MOSUM"]["rho_P"], 4),
        "valEmpRipBetaUnivar": fmt_num(sm_u["RIP-MOSUM"]["beta_P"], 3),
        "valEmpRipBiasUnivar": fmt_num(sm_u["RIP-MOSUM"]["bias_diagnostic"], 3),
        "valEmpRipAdjBetaUnivar": fmt_num(sm_u["RIP-MOSUM"]["bias_adjusted_beta"], 3),
        "valEmpRipBiasCtrl": fmt_num(sm_c["RIP-MOSUM"]["bias_diagnostic"], 3),
        "valEmpRipAdjBetaCtrl": fmt_num(sm_c["RIP-MOSUM"]["bias_adjusted_beta"], 3),
        "valEmpPeltRhoPCtrl": fmt_num(sm_c["RIP-PELT"]["rho_P"], 4),
        "valEmpPeltBiasCtrl": fmt_num(sm_c["RIP-PELT"]["bias_diagnostic"], 3),
        "valEmpFdBetaUnivar": fmt_num(sm_u["FD"]["beta_P"], 3),
        "valEmpFdBiasUnivar": fmt_num(sm_u["FD"]["bias_diagnostic"], 3),
        "valEmpAlignRipUnivar": fmt_num(cs49["RIP-MOSUM"]["uncentered_sq_slope_alignment_univar"], 4),
        "valEmpAlignRipCtrl": fmt_num(cs49["RIP-MOSUM"]["uncentered_sq_slope_alignment_ownlag"], 4),
        "valEmpAlignPeltUnivar": fmt_num(cs49["RIP-PELT"]["uncentered_sq_slope_alignment_univar"], 4),
        "valEmpAlignBlockUnivar": fmt_num(cs49["Block-Within"]["uncentered_sq_slope_alignment_univar"], 4),
        "valEmpAlignFdUnivar": fmt_num(cs49["FD"]["uncentered_sq_slope_alignment_univar"], 4),
        "valEmpHjBetaTwentyOne": fmt_num(hj_21["beta_os"], 3),
        "valEmpHjSupT": fmt_num(hj["sup_abs_t"], 3),
        "valEmpHjSupPRebuilt": fmt_num(hj["sup_pval_rebuilt_ar_pair_sign"], 3),
        "valEmpHjSupPFixed": fmt_num(hj["sup_pval_fixed_vix_resid_sign"], 3),
        "valEmpNetworkPooledBh": f"{int(pb_sum['Pooled-NW']['bh_005_count'])}",
        "valEmpNetworkVixRipBh": f"{int(pb_sum['VIX-RIP']['bh_005_count'])}",
        "valEmpNetworkRtVixRipBh": f"{int(pb_sum['RT-VIX-RIP']['bh_005_count'])}",
    }

    out_lines = ["% Auto-generated by simulate_wp02.py (v2.1) -- DO NOT EDIT MANUALLY"]
    for k, v in macros.items():
        v_safe = v.replace("$-$", "\\ensuremath{-}") if v.startswith("$-$") else v
        out_lines.append(f"\\newcommand{{\\{k}}}{{{v_safe}}}")
    out_lines.append("")
    return "\n".join(out_lines)


# =============================================================================
# 8. Main Orchestrator (Strict max_workers = 6 Cap)
# =============================================================================


def spawn_chunk_seeds(ss: np.random.SeedSequence, total_reps: int, n_chunks: int) -> list[tuple[int, int]]:
    child_seqs = ss.spawn(n_chunks)
    base = total_reps // n_chunks
    rem = total_reps % n_chunks
    out: list[tuple[int, int]] = []
    for i in range(n_chunks):
        reps_i = base + (1 if i < rem else 0)
        if reps_i > 0:
            seed_i = int(child_seqs[i].generate_state(1, dtype=np.uint64)[0])
            out.append((seed_i, reps_i))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic Monte Carlo & Empirical Suite for TC-WP-2026-02 (v2.1).")
    parser.add_argument(
        "--render-tables-only",
        action="store_true",
        help="Regenerate tables_wp02.tex, figures_wp02.tex, empirical_wp02.tex, and macros_wp02.tex directly from results_wp02.json.",
    )
    args = parser.parse_args()

    t0_wall = time.perf_counter()
    here = Path(__file__).resolve().parent

    if args.render_tables_only:
        payload = json.loads((here / "results_wp02.json").read_text(encoding="utf-8"))
        t1_r = payload["table_1_twostate"]
        t2_r = payload["table_2_threestate"]
        t3_r = payload["table_3_theory_diagnostics"]
        t4_r = payload["table_4_ablation"]
        fig_r = payload["figure_index_series"]
        emp_r = payload["empirical_index_study"]
        (here / "tables_wp02.tex").write_text(build_tables_tex(t1_r, t2_r, t3_r, t4_r), encoding="utf-8", newline="\n")
        (here / "figures_wp02.tex").write_text(build_figures_tex(fig_r), encoding="utf-8", newline="\n")
        (here / "empirical_wp02.tex").write_text(build_empirical_tex(emp_r), encoding="utf-8", newline="\n")
        (here / "macros_wp02.tex").write_text(
            build_macros_tex(t1_r, t2_r, t3_r, t4_r, fig_r, emp_r), encoding="utf-8", newline="\n"
        )
        print("[TC-WP-2026-02 v2.1] Rendered all 4 TeX files from results_wp02.json.", flush=True)
        return

    verify_pelt_exactness_unit_test()

    max_workers = MAX_WORKERS_CAP
    print(
        f"[TC-WP-2026-02 v2.1] Starting deterministic suite (seed={MASTER_SEED}, workers={max_workers})...",
        flush=True,
    )

    root_ss = np.random.SeedSequence(MASTER_SEED)
    ss_t1, ss_t2, ss_t4a, ss_t4b, ss_t4c_i, ss_t4c_t, ss_f1, ss_f2 = root_ss.spawn(8)

    M_MAIN = 1500
    M_ABL = 600
    M_FIG = 500
    T_MAIN = 600
    BETA_ALT = 0.25

    t1_data: dict[str, Any] = {}
    t2_data: dict[str, Any] = {}
    t3_panel_a: dict[str, Any] = {}
    t3_panel_b: dict[str, Any] = {}

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        # --- Table 1: K = 2 Contemporaneous Design ---
        mu_x_2 = np.array([-2.2, 2.2])
        mu_y_2 = np.array([-1.6, 1.6])
        gam_y_2 = np.array([0.0, 0.0])
        sig_u_2 = np.array([0.75, 0.75])
        sig_v_2 = np.array([1.00, 1.00])

        for p_ss, p11 in zip(ss_t1.spawn(3), (0.90, 0.96, 0.99)):
            P2 = build_twostate_P(p11)
            pi2 = stationary_distribution(P2)
            theo2 = theoretical_biases_and_bounds(
                P2, mu_x_2, mu_y_2, gam_y_2, sig_u_2, sig_v_2, T_MAIN, contemporaneous_twostate=True
            )
            chunks_spec = [
                {
                    "seed_int": s_i,
                    "n_reps": r_i,
                    "P": P2,
                    "pi": pi2,
                    "mu_x": mu_x_2,
                    "mu_y": mu_y_2,
                    "gamma_y": gam_y_2,
                    "sigma_u": sig_u_2,
                    "sigma_v": sig_v_2,
                    "T": T_MAIN,
                    "beta_alt": BETA_ALT,
                    "est_names": ESTIMATOR_ORDER_TWOS,
                }
                for s_i, r_i in spawn_chunk_seeds(p_ss, M_MAIN, 12)
            ]
            chunks_out = list(pool.map(_run_main_benchmark_chunk, chunks_spec))
            est_sum, diag = summarize_benchmark_chunks(chunks_out, ESTIMATOR_ORDER_TWOS, BETA_ALT)

            t1_est_clean = {
                en: {
                    "null_rej": est_sum[en]["null_rej"],
                    "null_rej_se": est_sum[en]["null_rej_se"],
                    "bias": est_sum[en]["bias"],
                    "bias_se": est_sum[en]["bias_se"],
                    "rmse": est_sum[en]["rmse"],
                    "power": est_sum[en]["power"],
                    "valid_runs": est_sum[en]["valid_runs"],
                }
                for en in ESTIMATOR_ORDER_TWOS
            }
            t1_data[f"p11_{p11:.2f}"] = {
                "p11": p11,
                "lambda_2": theo2["lambda_2"],
                "estimators": t1_est_clean,
            }
            ckey = f"K2_p11_{p11:.2f}"
            t3_panel_a[ckey] = {
                "K": 2,
                "p11": p11,
                "theo_bias_ols": theo2["bias_ols"],
                "mc_bias_ols": est_sum["Pooled-NW"]["null_bias"],
                "mc_bias_ols_se": est_sum["Pooled-NW"]["null_bias_se"],
                "theo_bias_fd": theo2["bias_fd"],
                "mc_bias_fd": est_sum["FD-HAC"]["null_bias"],
                "submodel_rmse_lb": theo2["submodel_rmse_lb"],
                "twopoint_rmse_lb": theo2["twopoint_rmse_lb"],
                "rip_mosum_rmse": est_sum["RIP-MOSUM"]["rmse"],
                "oracle_rmse": est_sum["Oracle-Within"]["rmse"],
            }
            t3_panel_b[ckey] = {
                "K": 2,
                "p11": p11,
                "mean_true_jumps": diag["mean_true_jumps"],
                "jump_recall": diag["jump_recall"],
                "false_detections_per_path": diag["false_detections_per_path"],
                "retained_fraction": diag["retained_fraction"],
                "straddling_share": diag["straddling_share"],
                "valid_split_rate": diag["valid_split_rate"],
                "cond_split_wald_rej": diag["cond_split_wald_rej"],
                "asymp_se_rip": theo2["asymp_se_rip"],
            }
            print(
                f"  [Table 1] K=2, p11={p11:.2f} done "
                f"(RIP-MOSUM Rej={est_sum['RIP-MOSUM']['null_rej']:.3f}, "
                f"RIP-PELT Rej={est_sum['RIP-PELT']['null_rej']:.3f}, "
                f"elapsed={time.perf_counter()-t0_wall:.1f}s).",
                flush=True,
            )

        # --- Table 2: K = 3 Asymmetric-Lag Heteroskedastic Design ---
        mu_x_3 = np.array([-3.0, 0.0, 3.0])
        mu_y_3 = np.array([-1.5, 0.0, 1.5])
        gam_y_3 = np.array([-1.0, 0.0, 1.0])
        sig_u_3 = np.array([0.70, 0.75, 0.80])
        sig_v_3 = np.array([0.90, 1.00, 1.15])

        for p_ss, p11 in zip(ss_t2.spawn(3), (0.90, 0.96, 0.99)):
            P3 = build_threestate_P(p11)
            pi3 = stationary_distribution(P3)
            theo3 = theoretical_biases_and_bounds(
                P3, mu_x_3, mu_y_3, gam_y_3, sig_u_3, sig_v_3, T_MAIN, contemporaneous_twostate=False
            )
            chunks_spec = [
                {
                    "seed_int": s_i,
                    "n_reps": r_i,
                    "P": P3,
                    "pi": pi3,
                    "mu_x": mu_x_3,
                    "mu_y": mu_y_3,
                    "gamma_y": gam_y_3,
                    "sigma_u": sig_u_3,
                    "sigma_v": sig_v_3,
                    "T": T_MAIN,
                    "beta_alt": BETA_ALT,
                    "est_names": ESTIMATOR_ORDER_THREES,
                }
                for s_i, r_i in spawn_chunk_seeds(p_ss, M_MAIN, 12)
            ]
            chunks_out = list(pool.map(_run_main_benchmark_chunk, chunks_spec))
            est_sum, diag = summarize_benchmark_chunks(chunks_out, ESTIMATOR_ORDER_THREES, BETA_ALT)

            t2_est_clean = {
                en: {
                    "null_rej": est_sum[en]["null_rej"],
                    "null_rej_se": est_sum[en]["null_rej_se"],
                    "bias": est_sum[en]["bias"],
                    "bias_se": est_sum[en]["bias_se"],
                    "rmse": est_sum[en]["rmse"],
                    "power": est_sum[en]["power"],
                    "valid_runs": est_sum[en]["valid_runs"],
                }
                for en in ESTIMATOR_ORDER_THREES
            }
            t2_data[f"p11_{p11:.2f}"] = {
                "p11": p11,
                "lambda_2": theo3["lambda_2"],
                "estimators": t2_est_clean,
            }
            ckey = f"K3_p11_{p11:.2f}"
            t3_panel_a[ckey] = {
                "K": 3,
                "p11": p11,
                "theo_bias_ols": theo3["bias_ols"],
                "mc_bias_ols": est_sum["Pooled-NW"]["null_bias"],
                "mc_bias_ols_se": est_sum["Pooled-NW"]["null_bias_se"],
                "theo_bias_fd": theo3["bias_fd"],
                "mc_bias_fd": est_sum["FD-HAC"]["null_bias"],
                "submodel_rmse_lb": theo3["submodel_rmse_lb"],
                "twopoint_rmse_lb": theo3["twopoint_rmse_lb"],
                "rip_mosum_rmse": est_sum["RIP-MOSUM"]["rmse"],
                "oracle_rmse": est_sum["Oracle-GLS"]["rmse"],
            }
            t3_panel_b[ckey] = {
                "K": 3,
                "p11": p11,
                "mean_true_jumps": diag["mean_true_jumps"],
                "jump_recall": diag["jump_recall"],
                "false_detections_per_path": diag["false_detections_per_path"],
                "retained_fraction": diag["retained_fraction"],
                "straddling_share": diag["straddling_share"],
                "valid_split_rate": diag["valid_split_rate"],
                "cond_split_wald_rej": diag["cond_split_wald_rej"],
                "asymp_se_rip": theo3["asymp_se_rip"],
            }
            print(
                f"  [Table 2] K=3, p11={p11:.2f} done "
                f"(RIP-MOSUM Rej={est_sum['RIP-MOSUM']['null_rej']:.3f}, "
                f"RIP-PELT Rej={est_sum['RIP-PELT']['null_rej']:.3f}, "
                f"elapsed={time.perf_counter()-t0_wall:.1f}s).",
                flush=True,
            )

        # --- Table 4 Panel A: Triangular-array persistence q_T = T^{-kappa} (T = 1000) ---
        panel_a_kappa: dict[str, Any] = {}
        for k_ss, kap in zip(ss_t4a.spawn(3), (0.65, 1.00, 1.50)):
            cspec = [
                {"mode": "kappa_phase", "seed_int": s_i, "n_reps": r_i, "T": 1000, "kappa": kap, "beta_alt": BETA_ALT}
                for s_i, r_i in spawn_chunk_seeds(k_ss, M_ABL, 6)
            ]
            cout = list(pool.map(_run_light_panel_chunk, cspec))
            j_all = np.array([v for c in cout for v in c["jumps_l"]], dtype=np.float64)
            t0_all = np.array([v for c in cout for v in c["rip_t0"]], dtype=np.float64)
            e1_all = np.array([v for c in cout for v in c["rip_err1"]], dtype=np.float64)
            vs_all = np.array([v for c in cout for v in c["vs_l"]], dtype=np.float64)
            wi_all = np.array([v for c in cout for v in c["winv_l"]], dtype=np.float64)
            val_tot = sum(int(c["valid_c"]) for c in cout)
            panel_a_kappa[f"kappa_{kap:.2f}"] = {
                "kappa": kap,
                "mean_jumps": float(np.mean(j_all)),
                "zero_jump_share": float(np.mean(j_all == 0)),
                "valid_run_rate": float(val_tot) / float(M_ABL),
                "rip_null_rej": float(np.mean(np.abs(t0_all) > Z_CRIT_975)),
                "rip_rmse": math.sqrt(float(np.mean(e1_all * e1_all))),
                "valid_split_rate": float(np.mean(vs_all)),
                "cond_split_wald_rej": float(np.mean(wi_all)) if len(wi_all) > 0 else None,
            }

        # --- Table 4 Panel B: Trimming radius ablation h_T in {0, 1, 2, 4, 6} (p11 = 0.98) ---
        cspec_b = [
            {"mode": "trim_ablation", "seed_int": s_i, "n_reps": r_i, "T": T_MAIN, "p11": 0.98, "beta_alt": BETA_ALT}
            for s_i, r_i in spawn_chunk_seeds(ss_t4b, M_ABL, 6)
        ]
        cout_b = list(pool.map(_run_light_panel_chunk, cspec_b))
        panel_b_trim: dict[str, Any] = {}
        for hv in (0, 1, 2, 4, 6):
            ret_a = np.array([v for c in cout_b for v in c["acc"][hv]["ret"]], dtype=np.float64)
            str_a = np.array([v for c in cout_b for v in c["acc"][hv]["strad"]], dtype=np.float64)
            t0_a = np.array([v for c in cout_b for v in c["acc"][hv]["t0"]], dtype=np.float64)
            e1_a = np.array([v for c in cout_b for v in c["acc"][hv]["err1"]], dtype=np.float64)
            t1_a = np.array([v for c in cout_b for v in c["acc"][hv]["t1"]], dtype=np.float64)
            panel_b_trim[f"hT_{hv}"] = {
                "h_T": hv,
                "retained_fraction": float(np.mean(ret_a)),
                "straddling_share": float(np.mean(str_a)),
                "null_rej": float(np.mean(np.abs(t0_a) > Z_CRIT_975)),
                "bias": float(np.mean(e1_a)),
                "rmse": math.sqrt(float(np.mean(e1_a * e1_a))),
                "power": float(np.mean(np.abs(t1_a) > Z_CRIT_975)),
            }

        # --- Table 4 Panel C: GARCH stress tests (p11 = 0.98) & Triangular-array T-scaling ---
        P3_98 = build_threestate_P(0.98)
        panel_c_innov: dict[str, Any] = {}
        for i_ss, ikind in zip(ss_t4c_i.spawn(3), ("gaussian", "t6_garch", "t4_garch")):
            theo_c = theoretical_biases_and_bounds(P3_98, mu_x_3, mu_y_3, gam_y_3, sig_u_3, sig_v_3, T_MAIN)
            cspec_i = [
                {
                    "mode": "innov_or_tscale",
                    "seed_int": s_i,
                    "n_reps": r_i,
                    "T": T_MAIN,
                    "P": P3_98,
                    "innov": ikind,
                    "beta_alt": BETA_ALT,
                }
                for s_i, r_i in spawn_chunk_seeds(i_ss, M_ABL, 6)
            ]
            cout_i = list(pool.map(_run_light_panel_chunk, cspec_i))
            pt0 = np.array([v for c in cout_i for v in c["pnw_t0"]], dtype=np.float64)
            rt0 = np.array([v for c in cout_i for v in c["rip_t0"]], dtype=np.float64)
            re1 = np.array([v for c in cout_i for v in c["rip_err1"]], dtype=np.float64)
            we1 = np.array([v for c in cout_i for v in c["wls_err1"]], dtype=np.float64)
            oe1 = np.array([v for c in cout_i for v in c["ogls_err1"]], dtype=np.float64)
            panel_c_innov[ikind] = {
                "pooled_nw_null_rej": float(np.mean(np.abs(pt0) > Z_CRIT_975)),
                "rip_null_rej": float(np.mean(np.abs(rt0) > Z_CRIT_975)),
                "rip_bias": float(np.mean(re1)),
                "rip_rmse": math.sqrt(float(np.mean(re1 * re1))),
                "wls_rmse": math.sqrt(float(np.mean(we1 * we1))),
                "oracle_gls_rmse": math.sqrt(float(np.mean(oe1 * oe1))),
                "twopoint_rmse_lb": theo_c["twopoint_rmse_lb"],
            }

        Q0_3 = build_threestate_generator()
        panel_c_tscale: dict[str, Any] = {}
        fig2a_list: list[dict[str, float]] = []
        for t_ss, T_val in zip(ss_t4c_t.spawn(4), (200, 600, 1500, 3000)):
            q_scale = 1.20 * (T_val ** (-0.65))
            P_tval = np.eye(3, dtype=np.float64) + q_scale * Q0_3
            theo_t = theoretical_biases_and_bounds(P_tval, mu_x_3, mu_y_3, gam_y_3, sig_u_3, sig_v_3, T_val)
            cspec_t = [
                {
                    "mode": "innov_or_tscale",
                    "seed_int": s_i,
                    "n_reps": r_i,
                    "T": T_val,
                    "P": P_tval,
                    "innov": "gaussian",
                    "beta_alt": BETA_ALT,
                }
                for s_i, r_i in spawn_chunk_seeds(t_ss, M_ABL, 6)
            ]
            cout_t = list(pool.map(_run_light_panel_chunk, cspec_t))
            pt0 = np.array([v for c in cout_t for v in c["pnw_t0"]], dtype=np.float64)
            pe1 = np.array([v for c in cout_t for v in c["pnw_err1"]], dtype=np.float64)
            rt0 = np.array([v for c in cout_t for v in c["rip_t0"]], dtype=np.float64)
            re1 = np.array([v for c in cout_t for v in c["rip_err1"]], dtype=np.float64)
            we1 = np.array([v for c in cout_t for v in c["wls_err1"]], dtype=np.float64)
            oe1 = np.array([v for c in cout_t for v in c["ogls_err1"]], dtype=np.float64)
            row_t = {
                "T": T_val,
                "pooled_nw_null_rej": float(np.mean(np.abs(pt0) > Z_CRIT_975)),
                "rip_null_rej": float(np.mean(np.abs(rt0) > Z_CRIT_975)),
                "rip_bias": float(np.mean(re1)),
                "rip_rmse": math.sqrt(float(np.mean(re1 * re1))),
                "wls_rmse": math.sqrt(float(np.mean(we1 * we1))),
                "oracle_gls_rmse": math.sqrt(float(np.mean(oe1 * oe1))),
                "twopoint_rmse_lb": theo_t["twopoint_rmse_lb"],
            }
            panel_c_tscale[f"T_{T_val}"] = row_t
            fig2a_list.append(
                {
                    "T": float(T_val),
                    "pooled_ols_rmse": math.sqrt(float(np.mean(pe1 * pe1))),
                    "rip_rmse": row_t["rip_rmse"],
                    "wls_rmse": row_t["wls_rmse"],
                    "oracle_gls_rmse": row_t["oracle_gls_rmse"],
                    "twopoint_rmse_lb": row_t["twopoint_rmse_lb"],
                }
            )
        print(f"  [Table 4] Panels A, B, C done (elapsed={time.perf_counter()-t0_wall:.1f}s).", flush=True)

    # --- Figure 1: Weak-to-strong persistence sweep lambda_2 in [0.50, 0.99] (M = 500) ---
    rng_f1 = np.random.Generator(np.random.PCG64(int(ss_f1.generate_state(1, dtype=np.uint64)[0])))
    lam_grid = [0.50, 0.65, 0.80, 0.90, 0.94, 0.97, 0.99]
    mu_xf1 = np.array([-2.4, 2.4])
    mu_yf1 = np.array([-1.4, 1.4])
    gam_yf1 = np.array([-0.9, 0.9])
    su_f1 = np.array([0.75, 0.75])
    sv_f1 = np.array([1.00, 1.00])
    fig1_list: list[dict[str, float]] = []
    for lam2_v in lam_grid:
        p11_v = 0.5 * (1.0 + lam2_v)
        Pf1 = build_twostate_P(p11_v)
        pif1 = np.array([0.5, 0.5])
        th_f1 = theoretical_biases_and_bounds(Pf1, mu_xf1, mu_yf1, gam_yf1, su_f1, sv_f1, T_MAIN)
        pnw_r, blk_r, fd_r, rip_r = [], [], [], []
        pnw_b, blk_b, fd_b, rip_b = [], [], [], []
        for _ in range(M_FIG):
            _, Xf, Yf = generate_trajectory(rng_f1, Pf1, pif1, mu_xf1, mu_yf1, gam_yf1, su_f1, sv_f1, T_MAIN)
            rp = ols_bartlett_hac(Xf[:-1], Yf)
            rb = block_within_estimator(Xf[:-1], Yf)
            rf = fd_hac_estimator(Xf, Yf)
            _, _, _, br_f = mosum_detect_breaks(Xf)
            sg_f = half_open_trimmed_segments(T_MAIN, br_f, h=1, h_T=2, min_seg_len=3)
            rr = rip_project_from_segments(Xf[:-1], Yf, sg_f, T_total=T_MAIN, compute_wls=False, compute_split_wald=False)
            if rp["valid"]:
                pnw_r.append(1.0 if abs(rp["t_stat"]) > Z_CRIT_975 else 0.0)
                pnw_b.append(rp["beta"])
            if rb["valid"]:
                blk_r.append(1.0 if abs(rb["t_stat"]) > Z_CRIT_975 else 0.0)
                blk_b.append(rb["beta"])
            if rf["valid"]:
                fd_r.append(1.0 if abs(rf["t_stat"]) > Z_CRIT_975 else 0.0)
                fd_b.append(rf["beta"])
            if rr["valid"]:
                rip_r.append(1.0 if abs(rr["t_stat"]) > Z_CRIT_975 else 0.0)
                rip_b.append(rr["beta"])
        fig1_list.append(
            {
                "lambda_2": lam2_v,
                "pooled_nw_rej": float(np.mean(pnw_r)),
                "block_within_rej": float(np.mean(blk_r)),
                "fd_hac_rej": float(np.mean(fd_r)),
                "rip_mosum_rej": float(np.mean(rip_r)),
                "theo_bias_ols": th_f1["bias_ols"],
                "theo_bias_fd": th_f1["bias_fd"],
                "mc_bias_ols": float(np.mean(pnw_b)),
                "mc_bias_block": float(np.mean(blk_b)),
                "mc_bias_fd": float(np.mean(fd_b)),
                "mc_bias_rip": float(np.mean(rip_b)),
            }
        )

    # --- Figure 2(b): Multi-horizon Jorda LP profile h in {1..20} under beta* = 0 (T = 800, p11 = 0.98) ---
    rng_f2 = np.random.Generator(np.random.PCG64(int(ss_f2.generate_state(1, dtype=np.uint64)[0])))
    T_LP = 800
    h_lp_grid = [1, 2, 4, 6, 9, 12, 16, 20]
    P_lp = build_twostate_P(0.98)
    pi_lp = np.array([0.5, 0.5])
    ols_lp_acc: dict[int, list[float]] = {hv: [] for hv in h_lp_grid}
    rip_lp_acc: dict[int, list[float]] = {hv: [] for hv in h_lp_grid}
    for _ in range(M_FIG):
        _, Xl, Yl = generate_trajectory(rng_f2, P_lp, pi_lp, mu_x_2, mu_y_2, gam_y_2, sig_u_2, sig_v_2, T_LP)
        _, _, _, br_l = mosum_detect_breaks(Xl)
        for hv in h_lp_grid:
            N_hl = T_LP - hv + 1
            xl_h = Xl[:N_hl]
            yl_h = Yl[hv - 1 :]
            xc_l = xl_h - float(np.mean(xl_h))
            yc_l = yl_h - float(np.mean(yl_h))
            ols_lp_acc[hv].append(float(np.dot(xc_l, yc_l)) / float(np.dot(xc_l, xc_l)))
            sg_l = half_open_trimmed_segments(T_LP, br_l, h=hv, h_T=2, min_seg_len=3)
            rl = rip_project_from_segments(xl_h, yl_h, sg_l, T_total=T_LP, compute_wls=False, compute_split_wald=False)
            if rl["valid"]:
                rip_lp_acc[hv].append(float(rl["beta"]))

    fig2b_list = [
        {
            "h": hv,
            "theo_lp_bias": theoretical_lp_bias(P_lp, mu_x_2, mu_y_2, gam_y_2, sig_u_2, hv),
            "mc_pooled_lp": float(np.mean(ols_lp_acc[hv])),
            "mc_rip_lp": float(np.mean(rip_lp_acc[hv])),
        }
        for hv in h_lp_grid
    ]
    print(f"  [Figures 1-2] Persistence sweep & multi-horizon LP done (elapsed={time.perf_counter()-t0_wall:.1f}s).", flush=True)

    # --- Section 6 Empirical Study on data/public_daily_2000_2024.csv ---
    csv_path = here / "data" / "public_daily_2000_2024.csv"
    emp_data = run_empirical_study(csv_path)
    print(
        f"  [Section 6 Empirical] {emp_data['n_trading_days']} days, "
        f"VIX breaks={emp_data['vix_mosum']['n_breaks']}, "
        f"2352-pair BH (Pooled={emp_data['panel_b_industry_network']['summary_2352']['Pooled-NW']['bh_005_count']}, "
        f"VIX-RIP={emp_data['panel_b_industry_network']['summary_2352']['VIX-RIP']['bh_005_count']}).",
        flush=True,
    )

    t3_data = {"panel_a": t3_panel_a, "panel_b": t3_panel_b}
    t4_data = {
        "panel_a_kappa": panel_a_kappa,
        "panel_b_trimming": panel_b_trim,
        "panel_c_innovations": panel_c_innov,
        "panel_c_tscaling": panel_c_tscale,
    }
    fig_data = {
        "fig1_persistence_sweep": fig1_list,
        "fig2a_t_scaling": fig2a_list,
        "fig2b_lp_horizon": fig2b_list,
    }

    wall_elapsed = time.perf_counter() - t0_wall

    results_payload = {
        "paper_id": "TC-WP-2026-02",
        "paper_version": "2.1.0",
        "author": "Transfinite Capital Research",
        "software_versions": {
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
        },
        "master_seed": MASTER_SEED,
        "cpu_workers_used": max_workers,
        "elapsed_seconds": wall_elapsed,
        "table_1_twostate": t1_data,
        "table_2_threestate": t2_data,
        "table_3_theory_diagnostics": t3_data,
        "table_4_ablation": t4_data,
        "figure_index_series": fig_data,
        "empirical_index_study": emp_data,
    }

    (here / "results_wp02.json").write_text(
        json.dumps(results_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    (here / "tables_wp02.tex").write_text(
        build_tables_tex(t1_data, t2_data, t3_data, t4_data), encoding="utf-8", newline="\n"
    )
    (here / "figures_wp02.tex").write_text(build_figures_tex(fig_data), encoding="utf-8", newline="\n")
    (here / "empirical_wp02.tex").write_text(build_empirical_tex(emp_data), encoding="utf-8", newline="\n")
    (here / "macros_wp02.tex").write_text(
        build_macros_tex(t1_data, t2_data, t3_data, t4_data, fig_data, emp_data), encoding="utf-8", newline="\n"
    )

    print(
        f"[TC-WP-2026-02 v2.1] Completed in {wall_elapsed:.2f}s. Wrote JSON + 4 TeX files.",
        flush=True,
    )


if __name__ == "__main__":
    main()
