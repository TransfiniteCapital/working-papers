#!/usr/bin/env python3
r"""Reproducible simulation and empirical evaluation suite for TC-WP-2026-01 (v2.1).

Title:
  Familywise Error Control After Adaptive Strategy Search in Dependent,
  Conditionally Heteroskedastic Time Series

Generates:
  - results_wp01.json : Full-precision metrics, paired Monte Carlo standard errors,
                        Clopper-Pearson 95% intervals, raw count index, symbolic
                        check report, and runtime environment metadata.
  - tables_wp01.tex   : Publication-grade LaTeX tables (Tables 1-5) directly
                        \input into TC-WP-2026-01.tex (100% numeric parity).
  - figures_wp01.tex  : Two-panel pgfplots vector figures (Figures 1-2) directly
                        \input into TC-WP-2026-01.tex.

Author: Transfinite Capital Research <contact@transfinitecapital.com>
License: CC-BY-4.0
"""

from __future__ import annotations

import os

# Enforce single-threaded BLAS per worker before importing NumPy/SciPy so multi-process
# workers share host CPU cores cleanly without thread oversubscription.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy import stats
from scipy.special import gammaln

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
LOCAL_PYDEPS = HERE.parents[2] / "work" / "pydeps"
if LOCAL_PYDEPS.is_dir() and str(LOCAL_PYDEPS) not in sys.path:
    sys.path.insert(0, str(LOCAL_PYDEPS))

import fetch_ken_french_49  # noqa: E402
import verify_proofs_wp01  # noqa: E402

T6_CORR_ATTENUATION = (9.0 * math.pi) / 32.0  # ~ 0.8835729338


def clopper_pearson_ci(k_hits: int, n_trials: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson (1 - alpha) binomial confidence interval."""
    lo = 0.0 if k_hits <= 0 else float(stats.beta.ppf(alpha / 2.0, k_hits, n_trials - k_hits + 1))
    hi = 1.0 if k_hits >= n_trials else float(stats.beta.ppf(1.0 - alpha / 2.0, k_hits + 1, n_trials - k_hits))
    return lo, hi


# ---------------------------------------------------------------------------
# Data-Generating Processes
# ---------------------------------------------------------------------------

def simulate_stationary_gaussian_ar1_matrix(
    rng: np.random.Generator,
    n_obs: int,
    m_hyp: int,
    phi_ar: float,
) -> np.ndarray:
    """Generate (n_obs, m_hyp) independent unit-variance stationary Gaussian AR(1) paths.

    Initialized directly from the exact stationary marginal law N(0, 1) at t = 0,
    requiring zero burn-in approximation and ensuring exact serial independence
    beta(a) = 0 for all a >= 1 when phi_ar = 0.
    """
    x = np.empty((n_obs, m_hyp), dtype=np.float64)
    x[0, :] = rng.standard_normal(m_hyp)
    if abs(phi_ar) < 1e-15:
        x[1:, :] = rng.standard_normal((n_obs - 1, m_hyp))
        return x
    ar_scale = math.sqrt(1.0 - phi_ar * phi_ar)
    shocks = rng.standard_normal((n_obs - 1, m_hyp))
    for t in range(1, n_obs):
        x[t, :] = phi_ar * x[t - 1, :] + ar_scale * shocks[t - 1, :]
    return x


def simulate_ar1_garch_t6_noise(
    rng: np.random.Generator,
    n_obs: int,
    m_hyp: int,
    phi_ar: float,
    corr_lat: float,
    df_t: float = 6.0,
    omega_g: float = 0.06,
    alpha_g: float = 0.06,
    beta_g: float = 0.88,
    n_burn: int = 200,
) -> np.ndarray:
    """Generate zero-drift (n_obs, m_hyp) AR(1)-GARCH(1,1) Student-t_6 noise (200-step burn-in).

    Latent equicorrelated Gaussian variables satisfy Corr(Z_{t,j}, Z_{t,k}) = corr_lat (j != k),
    scaled by independent coordinatewise chi^2_6 draws so E[eps_{t,j}^2] = 1 and realized
    innovation correlation equals (9*pi/32) * corr_lat ~ 0.8836 * corr_lat.
    """
    n_tot = n_obs + n_burn
    if corr_lat > 0.0:
        common_f = rng.standard_normal((n_tot, 1))
        idio_e = rng.standard_normal((n_tot, m_hyp))
        z_lat = math.sqrt(corr_lat) * common_f + math.sqrt(1.0 - corr_lat) * idio_e
    else:
        z_lat = rng.standard_normal((n_tot, m_hyp))

    chi2_draws = rng.chisquare(df_t, size=(n_tot, m_hyp))
    eps = z_lat * np.sqrt((df_t - 2.0) / chi2_draws)

    u = np.empty((n_tot, m_hyp), dtype=np.float64)
    h_var = np.ones(m_hyp, dtype=np.float64)
    u[0, :] = np.sqrt(h_var) * eps[0, :]
    for t in range(1, n_tot):
        h_var = omega_g + alpha_g * (u[t - 1, :] ** 2) + beta_g * h_var
        u[t, :] = np.sqrt(h_var) * eps[t, :]

    if abs(phi_ar) < 1e-15:
        return u[n_burn:, :].copy()

    y = np.empty((n_tot, m_hyp), dtype=np.float64)
    y[0, :] = u[0, :]
    ar_scale = math.sqrt(1.0 - phi_ar * phi_ar)
    for t in range(1, n_tot):
        y[t, :] = phi_ar * y[t - 1, :] + ar_scale * u[t, :]

    return y[n_burn:, :]


# ---------------------------------------------------------------------------
# HAC, Resampling, Romano-Wolf Stepdown, Step-SPA & Bounded-Score Betting e-Process
# ---------------------------------------------------------------------------

def hac_floor_sq(n_obs: int) -> float:
    """Asymptotically vanishing positive variance floor tau_n^2 = 10^-12 * (600 / n)."""
    return 1e-12 * (600.0 / float(n_obs))


def newey_west_tstats_and_lrv(x: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (t_stats, sample_means, lrv) for (n, m) matrix using Bartlett lag 0 <= L_n < n."""
    n_obs = x.shape[0]
    if not (0 <= lags < n_obs):
        raise ValueError(f"Bartlett lag L_n={lags} must satisfy 0 <= L_n < n={n_obs}.")
    means = x.mean(axis=0)
    centered = x - means[None, :]
    lrv = np.sum(centered * centered, axis=0) / float(n_obs)
    for h in range(1, lags + 1):
        weight = 1.0 - float(h) / float(lags + 1)
        cov_h = np.sum(centered[h:, :] * centered[:-h, :], axis=0) / float(n_obs)
        lrv = lrv + 2.0 * weight * cov_h
    lrv = np.maximum(lrv, hac_floor_sq(n_obs))
    t_stats = math.sqrt(float(n_obs)) * means / np.sqrt(lrv)
    return t_stats, means, lrv


def stationary_bootstrap_indices_i32(
    rng: np.random.Generator,
    n_boot: int,
    n_obs: int,
    expected_block_len: float,
) -> np.ndarray:
    """Politis-Romano (1994) circular stationary bootstrap index matrix (n_boot, n_obs)."""
    p_jump = 1.0 / float(expected_block_len)
    idx = np.empty((n_boot, n_obs), dtype=np.int32)
    idx[:, 0] = rng.integers(0, n_obs, size=n_boot, dtype=np.int32)
    jumps = rng.random((n_boot, n_obs - 1), dtype=np.float32) < p_jump
    fresh = rng.integers(0, n_obs, size=(n_boot, n_obs - 1), dtype=np.int32)
    for t in range(1, n_obs):
        cont = (idx[:, t - 1] + 1) % n_obs
        idx[:, t] = np.where(jumps[:, t - 1], fresh[:, t - 1], cont)
    return idx


def circular_block_bootstrap_indices_i32(
    rng: np.random.Generator,
    n_boot: int,
    n_obs: int,
    block_len: int,
) -> np.ndarray:
    """Politis-Romano (1992) circular block bootstrap index matrix with fixed block length."""
    n_blocks = math.ceil(n_obs / float(block_len))
    starts = rng.integers(0, n_obs, size=(n_boot, n_blocks), dtype=np.int32)
    offsets = np.arange(block_len, dtype=np.int32)[None, None, :]
    full = (starts[:, :, None] + offsets) % n_obs
    return full.reshape(n_boot, n_blocks * block_len)[:, :n_obs]


def fast_hac_boot_stats_f32(
    xc_f32: np.ndarray,
    idx_i32: np.ndarray,
    lags: int,
    chunk_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """L2-cache-friendly zero-mutation centered HAC-Studentized bootstrap statistics (B, m).

    Uses the exact algebraic re-centering expansion (Appendix Lemma A.3(iv)) on small
    16-draw chunks (~1.1 MB per worker) to avoid mutating gathered arrays or thrashing L3 cache.
    """
    n_boot, n_obs = idx_i32.shape
    m_hyp = xc_f32.shape[1]
    inv_n = np.float32(1.0 / float(n_obs))
    sqrt_n = np.float32(math.sqrt(float(n_obs)))
    floor_f32 = np.float32(hac_floor_sq(n_obs))

    t_boot = np.empty((n_boot, m_hyp), dtype=np.float32)
    d_means = np.empty((n_boot, m_hyp), dtype=np.float32)
    b_omega = np.empty((n_boot, m_hyp), dtype=np.float32)

    lag_weights = [
        np.float32(2.0 * (1.0 - float(h) / float(lags + 1)) / float(n_obs))
        for h in range(1, lags + 1)
    ]

    for s in range(0, n_boot, chunk_size):
        e = min(s + chunk_size, n_boot)
        c = xc_f32[idx_i32[s:e]]  # (chunk, n, m)
        d = c.mean(axis=1)
        d2 = d * d
        lv = np.einsum("btm,btm->bm", c, c) * inv_n - d2
        for h in range(1, lags + 1):
            edge = c[:, :h, :].sum(axis=1) + c[:, n_obs - h :, :].sum(axis=1)
            cov_un = np.einsum("btm,btm->bm", c[:, h:, :], c[:, :-h, :])
            lv += lag_weights[h - 1] * (cov_un - np.float32(n_obs + h) * d2 + d * edge)
        np.maximum(lv, floor_f32, out=lv)
        om = np.sqrt(lv)
        t_boot[s:e] = sqrt_n * d / om
        d_means[s:e] = d
        b_omega[s:e] = om

    return t_boot, d_means, b_omega


def romano_wolf_stepdown_pvalues(t_obs: np.ndarray, t_boot: np.ndarray) -> np.ndarray:
    """Monotone Romano-Wolf (2005, 2016) stepdown adjusted p-values (one-sided upper)."""
    m = t_obs.shape[0]
    n_boot = t_boot.shape[0]
    order = np.argsort(-t_obs)
    t_sorted = t_obs[order]
    boot_sorted = t_boot[:, order]

    suffix_max = np.maximum.accumulate(boot_sorted[:, ::-1], axis=1)[:, ::-1]
    counts = np.sum(suffix_max >= t_sorted[None, :], axis=0)
    raw_step_p = (1.0 + counts.astype(np.float64)) / float(n_boot + 1)
    monotone_p = np.maximum.accumulate(raw_step_p)

    p_adj = np.empty(m, dtype=np.float64)
    p_adj[order] = monotone_p
    return p_adj


def step_spa_pvalues(
    means: np.ndarray,
    lrv: np.ndarray,
    d_means_boot: np.ndarray,
    n_obs: int,
) -> np.ndarray:
    """Bartlett-HAC adaptation of Step-SPA (Hansen 2005; Hsu, Hsu & Kuan 2010) with recentering."""
    omega = np.sqrt(np.maximum(lrv, hac_floor_sq(n_obs)))
    sqrt_n = math.sqrt(float(n_obs))
    t_spa_obs = sqrt_n * means / omega

    a_n_thresh = -math.sqrt(2.0 * math.log(max(math.log(float(n_obs)), 1.01)))
    mu_hat_neg = np.where(t_spa_obs <= a_n_thresh, means, 0.0)
    t_spa_boot = sqrt_n * (d_means_boot.astype(np.float64) + mu_hat_neg[None, :]) / omega[None, :]
    return romano_wolf_stepdown_pvalues(t_spa_obs, t_spa_boot)


def bounded_score_betting_evalues(x: np.ndarray) -> np.ndarray:
    """Self-contained bounded-score predictable linear betting e-process (motivated by Benhamou et al. 2026).

    At each observation t = 1..n (using all n observations without dropping tail blocks), maps
    X_{t,j} to the bounded score tilde_Y_{t,j} = tanh(X_{t,j} / s_{t-1,j}) in (-1, 1) using
    strictly predictable past RMS scale s_{t-1,j}, chooses predictable step size
    lambda_{t,j} in [0, 1/2] from past score moments, and updates linear betting wealth
      E_{t,j} = prod_{u=1}^t (1 + lambda_{u,j} * tilde_Y_{u,j}) > 0.
    Under the conditional-mean / martingale-difference null E[tilde_Y_{t,j} | F_{t-1}] <= 0
    (satisfied exactly at phi = 0 even under GARCH(1,1) Student-t_6 heteroskedasticity),
    E_{t,j} is a finite-sample non-negative supermartingale with E_{0,j} = 1, so Ville's
    inequality controls anytime FWER <= alpha at threshold m / alpha. Under positive serial
    dependence (phi > 0), E[tilde_Y_{t,j} | F_{t-1}] fluctuates around 0, violating the
    martingale-difference condition even when unconditional E[X_{t,j}] = 0.
    """
    n_obs, m_hyp = x.shape
    wealth = np.ones(m_hyp, dtype=np.float64)
    max_wealth = np.ones(m_hyp, dtype=np.float64)

    raw_sq_sum = np.ones(m_hyp, dtype=np.float64)
    score_sum = np.zeros(m_hyp, dtype=np.float64)
    score_sq_sum = np.full(m_hyp, 0.25, dtype=np.float64)

    for t in range(n_obs):
        if t == 0:
            scale_prev = np.ones(m_hyp, dtype=np.float64)
            lam = np.zeros(m_hyp, dtype=np.float64)
        else:
            scale_prev = np.sqrt(np.maximum(raw_sq_sum / float(t + 1), 1e-8))
            mu_prev = np.maximum(score_sum / float(t), 0.0)
            v_prev = np.maximum(score_sq_sum / float(t), 1e-4)
            lam = np.minimum(0.5 * (mu_prev / v_prev), 0.5)

        xt = x[t, :]
        yt = np.tanh(xt / scale_prev)
        wealth = np.minimum(wealth * (1.0 + lam * yt), 1e18)
        max_wealth = np.maximum(max_wealth, wealth)

        raw_sq_sum += xt * xt
        score_sum += yt
        score_sq_sum += yt * yt

    return max_wealth


def holm_adjusted_pvalues(pvals: np.ndarray) -> np.ndarray:
    """Monotone Holm (1979) stepdown adjusted p-values."""
    m = pvals.shape[0]
    order = np.argsort(pvals)
    p_sorted = pvals[order]
    mult = np.arange(m, 0, -1, dtype=np.float64)
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(p_sorted * mult))
    out = np.empty(m, dtype=np.float64)
    out[order] = adj_sorted
    return out


# ---------------------------------------------------------------------------
# Simulation 1: In-Assumption Gaussian AR(1) Bound Validation (Panel A) &
# Unified Exploration-to-Confirmation Pipeline on Student-t_6 GARCH (Panel B)
# ---------------------------------------------------------------------------

def _sim1_panel_a_worker(args: tuple[Any, ...]) -> dict[int, list[float]]:
    """Pre-ordered sequential coordinate greedy scan on stationary Gaussian AR(1)."""
    child_seeds, n_tr, m_pool, t_grid, phi_ar = args
    t_max = max(t_grid)
    cand_norm = math.sqrt(1.0 + 0.55 * 0.55)
    bias_tr: dict[int, list[float]] = {t_q: [] for t_q in t_grid}

    for ss in child_seeds:
        rng = np.random.Generator(np.random.PCG64(ss))
        x_tr = simulate_stationary_gaussian_ar1_matrix(rng, n_obs=n_tr, m_hyp=m_pool, phi_ar=phi_ar)
        col_means = x_tr.mean(axis=0)

        # Anchor t = 0: W_0 = e_0 (data-independent, I(S; W_0) = 0)
        cur_mean = float(col_means[0])
        if 0 in bias_tr:
            bias_tr[0].append(cur_mean)

        # Round t = 1..T: inspect pre-ordered coordinate j = t and make ternary decision
        # A_t in {0 (reject), +1 (accept +), -1 (accept -)} -> I(S; W_t) <= t * ln(3) provably!
        for t_step in range(1, t_max + 1):
            cand_plus = (cur_mean + 0.55 * float(col_means[t_step])) / cand_norm
            cand_minus = (cur_mean - 0.55 * float(col_means[t_step])) / cand_norm
            best_cand = cand_plus if cand_plus >= cand_minus else cand_minus
            if best_cand > cur_mean:
                cur_mean = best_cand
            if t_step in bias_tr:
                bias_tr[t_step].append(cur_mean)

    return bias_tr


def _sim1_panel_b_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    """Unified greedy exploration-to-confirmation pipeline on polynomial-tailed GARCH-t_6."""
    child_seeds, n_tr, n_hold, m_pool, t_max, g_grid, phi_ar, corr_lat, alpha = args
    max_g = max(g_grid)
    n_tot_series = n_tr + max_g + n_hold
    cand_norm = math.sqrt(1.0 + 0.55 * 0.55)

    m_short = 10
    n_boot_s1 = 499
    hac_lags = 5
    sb_block = 15.0
    b0_triggers = 2
    t_card = 1 + t_max + (t_max * (t_max - 1)) // 2  # 1,831
    alpha_deflated = alpha / float(t_card)

    fwer_reuse_insample = 0
    fwer_reusable_hac_unadj = 0
    fwer_reusable_hac_defl = 0
    fwer_reusable_sbrw_unadj = 0
    fwer_embargo_g = {g: 0 for g in g_grid}
    hold_gap_g: dict[int, list[float]] = {g: [] for g in g_grid}

    for ss in child_seeds:
        rng = np.random.Generator(np.random.PCG64(ss))
        x_all = simulate_ar1_garch_t6_noise(
            rng=rng,
            n_obs=n_tot_series,
            m_hyp=m_pool,
            phi_ar=phi_ar,
            corr_lat=corr_lat,
        )
        x_tr = x_all[:n_tr, :]
        col_means_tr = x_tr.mean(axis=0)
        t_tr_hac, _, _ = newey_west_tstats_and_lrv(x_tr, lags=hac_lags)

        # Unified greedy coordinate exploration over t = 1..60 on x_tr, tracking accepted
        # positive-direction coordinates and their entry score gains to form the shortlist!
        w_cur = np.zeros(m_pool, dtype=np.float64)
        w_cur[0] = 1.0
        cur_mean = float(col_means_tr[0])
        accepted_gains: list[tuple[float, int]] = []

        for t_step in range(1, t_max + 1):
            cand_plus = (cur_mean + 0.55 * float(col_means_tr[t_step])) / cand_norm
            gain = cand_plus - cur_mean
            if gain > 0.0:
                w_cur /= cand_norm
                w_cur[t_step] = 0.55 / cand_norm
                cur_mean = cand_plus
                accepted_gains.append((float(t_tr_hac[t_step]), t_step))

        # Promote top m_short = 10 coordinates selected by the greedy exploration trajectory
        accepted_gains.sort(key=lambda pair: -pair[0])
        chosen = [idx_j for _, idx_j in accepted_gains[:m_short]]
        if len(chosen) < m_short:
            for j_fallback in np.argsort(-t_tr_hac):
                jf = int(j_fallback)
                if jf not in chosen:
                    chosen.append(jf)
                    if len(chosen) == m_short:
                        break
        shortlist = np.asarray(chosen[:m_short], dtype=np.int64)

        # 1) In-sample reuse on x_tr[:, shortlist]
        x_tr_sub = x_tr[:, shortlist]
        t_obs_tr, m_tr_sub, _ = newey_west_tstats_and_lrv(x_tr_sub, lags=hac_lags)
        xc_tr_f32 = (x_tr_sub - m_tr_sub[None, :]).astype(np.float32)
        idx_tr = stationary_bootstrap_indices_i32(rng, n_boot_s1, n_tr, sb_block)
        tb_tr, _, _ = fast_hac_boot_stats_f32(xc_tr_f32, idx_tr, lags=hac_lags)
        if np.any(romano_wolf_stepdown_pvalues(t_obs_tr, tb_tr) <= alpha):
            fwer_reuse_insample += 1

        # 2) Single-touch embargoed holdout across g in g_grid on the SAME exploration shortlist
        for g_val in g_grid:
            x_ho = x_all[n_tr + g_val : n_tr + g_val + n_hold, :]
            hold_gap_g[g_val].append(float(x_ho.mean(axis=0) @ w_cur))

            x_ho_sub = x_ho[:, shortlist]
            t_obs_ho, m_ho_sub, _ = newey_west_tstats_and_lrv(x_ho_sub, lags=hac_lags)
            xc_ho_f32 = (x_ho_sub - m_ho_sub[None, :]).astype(np.float32)
            idx_ho = stationary_bootstrap_indices_i32(rng, n_boot_s1, n_hold, sb_block)
            tb_ho, _, _ = fast_hac_boot_stats_f32(xc_ho_f32, idx_ho, lags=hac_lags)
            if np.any(romano_wolf_stepdown_pvalues(t_obs_ho, tb_ho) <= alpha):
                fwer_embargo_g[g_val] += 1

        # 3) Matched Reusable-Holdout Audit at g = 15:
        # Up to T = 60 noisy threshold checks (threshold 1.65, Gaussian noise SD 0.25),
        # halting after B_0 = 2 positive triggers (|T_{60,2,1}| = 1,831).
        # Compare matched HAC-Normal Bonferroni at nominal alpha vs alpha_deflated, and
        # report unadjusted SB-RW alongside its deterministic finite-B floor 1/500 > alpha_deflated!
        x_ho15 = x_all[n_tr + 15 : n_tr + 15 + n_hold, :]
        t_ho_all, m_ho_all, _ = newey_west_tstats_and_lrv(x_ho15, lags=hac_lags)
        tr_order = np.argsort(-t_tr_hac)[:t_max]
        noise_ho = rng.normal(0.0, 0.25, size=m_pool)
        triggered: list[int] = []
        for cand_j in tr_order:
            j_i = int(cand_j)
            if t_ho_all[j_i] + noise_ho[j_i] >= 1.65:
                triggered.append(j_i)
                if len(triggered) >= b0_triggers:
                    break
        reusable_set = list(triggered)
        for cand_j in shortlist:
            if len(reusable_set) >= m_short:
                break
            if int(cand_j) not in reusable_set:
                reusable_set.append(int(cand_j))
        reusable_arr = np.asarray(reusable_set[:m_short], dtype=np.int64)

        t_obs_re = t_ho_all[reusable_arr]
        p_norm_re = stats.norm.sf(t_obs_re)
        if np.any(p_norm_re <= (alpha / float(m_short))):
            fwer_reusable_hac_unadj += 1
        if np.any(p_norm_re <= (alpha_deflated / float(m_short))):
            fwer_reusable_hac_defl += 1

        x_re_sub = x_ho15[:, reusable_arr]
        xc_re_f32 = (x_re_sub - m_ho_all[reusable_arr][None, :]).astype(np.float32)
        idx_re = stationary_bootstrap_indices_i32(rng, n_boot_s1, n_hold, sb_block)
        tb_re, _, _ = fast_hac_boot_stats_f32(xc_re_f32, idx_re, lags=hac_lags)
        if np.any(romano_wolf_stepdown_pvalues(t_obs_re, tb_re) <= alpha):
            fwer_reusable_sbrw_unadj += 1

    return {
        "fwer_reuse_insample": fwer_reuse_insample,
        "fwer_reusable_hac_unadj": fwer_reusable_hac_unadj,
        "fwer_reusable_hac_defl": fwer_reusable_hac_defl,
        "fwer_reusable_sbrw_unadj": fwer_reusable_sbrw_unadj,
        "fwer_embargo_g": fwer_embargo_g,
        "hold_gap_g": hold_gap_g,
    }


def run_simulation_1(executor: ProcessPoolExecutor, n_workers: int) -> dict[str, Any]:
    """Run Simulation 1 Panel A (Gaussian AR(1) bounds) & Panel B (GARCH-t_6 unified embargo)."""
    n_rep = 2000
    t_grid = [0, 1, 5, 15, 30, 60]
    g_grid = [0, 2, 5, 15, 30]
    alpha = 0.05

    # Panel A: In-assumption stationary Gaussian AR(1), n_tr = 600 (even), M_pool = 61 independent chains
    n_tr_gauss = 600
    m_pool = 61
    p_env = 12.0
    search_rows: list[dict[str, Any]] = []

    for idx_phi, (phi_ar, a_blk) in enumerate([(0.0, 1), (0.5, 15), (0.7, 25)]):
        child_seqs = np.random.SeedSequence(20261100 + idx_phi).spawn(n_rep)
        chunk = math.ceil(n_rep / float(n_workers * 2))
        tasks = [
            (child_seqs[s : s + chunk], n_tr_gauss, m_pool, t_grid, phi_ar)
            for s in range(0, n_rep, chunk)
        ]
        parts = list(executor.map(_sim1_panel_a_worker, tasks))

        n_eff = n_tr_gauss // (2 * a_blk)
        if abs(phi_ar) < 1e-12:
            var_xbar = 1.0 / float(n_tr_gauss)
            var_blk = 1.0 / float(a_blk)
            beta_1 = 0.0
        else:
            var_xbar = (
                (1.0 + phi_ar) / (1.0 - phi_ar)
                - 2.0 * phi_ar * (1.0 - (phi_ar**n_tr_gauss)) / (float(n_tr_gauss) * ((1.0 - phi_ar) ** 2))
            ) / float(n_tr_gauss)
            var_blk = (
                (1.0 + phi_ar) / (1.0 - phi_ar)
                - 2.0 * phi_ar * (1.0 - (phi_ar**a_blk)) / (float(a_blk) * ((1.0 - phi_ar) ** 2))
            ) / float(a_blk)
            beta_1 = math.sqrt(-0.25 * math.log1p(-(phi_ar ** (2 * a_blk))))

        for t_q in t_grid:
            arr = np.asarray([v for p in parts for v in p[t_q]], dtype=np.float64)
            mean_b = float(np.mean(arr))
            se_b = float(np.std(arr, ddof=1)) / math.sqrt(float(n_rep))

            # Provable ternary action entropy bound I(S; W_t) <= t * ln(3)
            mi_upper = float(t_q) * math.log(3.0)
            i_par_upper = mi_upper if beta_1 == 0.0 else 2.0 * mi_upper

            iid_plugin_bd = math.sqrt(2.0 * (1.0 / float(n_tr_gauss)) * mi_upper)
            direct_lrv_rz_bd = math.sqrt(2.0 * var_xbar * mi_upper)

            # Exact chi_{t+1} L_p envelope M_{p,a,t} over {||w||_2 = 1, supp(w) <= t + 1}
            m_pa = (
                math.sqrt(var_blk)
                * math.sqrt(2.0)
                * math.exp((gammaln((t_q + 1.0 + p_env) / 2.0) - gammaln((t_q + 1.0) / 2.0)) / p_env)
            )
            mix_prob = min(1.0, float(n_eff - 1) * float(t_q + 1) * beta_1)
            delta_mix = 0.0 if (t_q == 0 or mix_prob == 0.0) else 2.0 * m_pa * (mix_prob ** (1.0 - 1.0 / p_env))
            thm_blk_bd = (2.0 * float(n_eff * a_blk) / float(n_tr_gauss)) * math.sqrt(var_blk * i_par_upper / float(n_eff)) + delta_mix

            search_rows.append(
                {
                    "phi": phi_ar,
                    "block_a": a_blk,
                    "n_eff": n_eff,
                    "rounds_T": t_q,
                    "emp_bias": mean_b,
                    "emp_bias_se": se_b,
                    "iid_plugin_bound": iid_plugin_bd,
                    "direct_lrv_rz_bound": direct_lrv_rz_bd,
                    "delta_mix_term": delta_mix,
                    "block_mixing_bound": thm_blk_bd,
                }
            )

    # Panel B: Out-of-MGF polynomial-tail AR(1)-GARCH(1,1) Student-t_6 unified embargo & reusable audit
    n_tr_b = 500
    n_hold_b = 500
    corr_lat_b = 0.25
    embargo_rows: list[dict[str, Any]] = []

    for idx_b, phi_b in enumerate([0.5, 0.8]):
        child_seqs = np.random.SeedSequence(20261150 + idx_b).spawn(n_rep)
        chunk = math.ceil(n_rep / float(n_workers * 2))
        tasks_b = [
            (child_seqs[s : s + chunk], n_tr_b, n_hold_b, m_pool, 60, g_grid, phi_b, corr_lat_b, alpha)
            for s in range(0, n_rep, chunk)
        ]
        parts_b = list(executor.map(_sim1_panel_b_worker, tasks_b))

        insamp = sum(p["fwer_reuse_insample"] for p in parts_b) / float(n_rep)
        re_hac_u = sum(p["fwer_reusable_hac_unadj"] for p in parts_b) / float(n_rep)
        re_hac_d = sum(p["fwer_reusable_hac_defl"] for p in parts_b) / float(n_rep)
        re_sb_u = sum(p["fwer_reusable_sbrw_unadj"] for p in parts_b) / float(n_rep)

        g_fwer = {g: sum(p["fwer_embargo_g"][g] for p in parts_b) / float(n_rep) for g in g_grid}
        g_se = {g: math.sqrt(max(g_fwer[g] * (1.0 - g_fwer[g]), 0.0) / float(n_rep)) for g in g_grid}
        g_bias = {
            g: float(np.mean([v for p in parts_b for v in p["hold_gap_g"][g]]))
            for g in (0, 15, 30)
        }

        embargo_rows.append(
            {
                "phi": phi_b,
                "insample_reuse_fwer": insamp,
                "insample_reuse_se": math.sqrt(max(insamp * (1.0 - insamp), 0.0) / float(n_rep)),
                "reusable_hac_unadj_fwer": re_hac_u,
                "reusable_hac_unadj_se": math.sqrt(max(re_hac_u * (1.0 - re_hac_u), 0.0) / float(n_rep)),
                "reusable_hac_defl_fwer": re_hac_d,
                "reusable_sbrw_unadj_fwer": re_sb_u,
                "embargo_g0_fwer": g_fwer[0],
                "embargo_g0_se": g_se[0],
                "embargo_g2_fwer": g_fwer[2],
                "embargo_g5_fwer": g_fwer[5],
                "embargo_g15_fwer": g_fwer[15],
                "embargo_g15_se": g_se[15],
                "embargo_g30_fwer": g_fwer[30],
                "embargo_g30_se": g_se[30],
                "hold_bias_g0": g_bias[0],
                "hold_bias_g15": g_bias[15],
                "hold_bias_g30": g_bias[30],
            }
        )

    return {
        "n_tr_gaussian": n_tr_gauss,
        "n_tr_garch": n_tr_b,
        "n_hold_garch": n_hold_b,
        "m_pool": m_pool,
        "replications": n_rep,
        "nominal_alpha": alpha,
        "reusable_transcript_universe": 1831,
        "min_bootstrap_B_for_reusable_deflation": 36619,
        "search_grid": search_rows,
        "embargo_ablation": embargo_rows,
    }


# ---------------------------------------------------------------------------
# Simulation 2: Multi-Drift Common-Random-Numbers Confirmatory Benchmark
# ---------------------------------------------------------------------------

SIM2_METHODS = [
    "unadjusted_hac_t",
    "iid_boot_rw",
    "hac_normal_bonf",
    "cbb_romano_wolf",
    "sb_bonferroni",
    "sb_holm",
    "sb_step_spa",
    "betting_e_bonf",
    "sb_romano_wolf",
]


def _sim2_multi_scenario_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    """Evaluate a dictionary of drift scenarios on common stationary GARCH-t_6 noise worlds.

    Because centered residuals Y_{t,j} - Y_bar_{n,j} are invariant to additive drift mu_j,
    the Bartlett HAC variances and CBB/SB bootstrap Studentized matrices are identical across
    all drift scenarios on a given world, enabling exact paired power differences and size-matched
    critical thresholds without redundant bootstrap resampling.
    """
    (
        child_seeds,
        n_obs,
        m_hyp,
        n_boot,
        alpha,
        phi_ar,
        corr_lat,
        hac_lags,
        block_len,
        scenarios,
        collect_per_trial,
    ) = args

    scen_meta: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}
    for s_key, (mu_list, null_list) in scenarios.items():
        mv = np.asarray(mu_list, dtype=np.float64)
        nm = np.asarray(null_list, dtype=bool)
        am = ~nm
        scen_meta[s_key] = (mv, nm, am, int(np.sum(am)))

    fwer_hits: dict[str, dict[str, int]] = {sk: {m: 0 for m in SIM2_METHODS} for sk in scenarios}
    fdr_sum: dict[str, dict[str, float]] = {sk: {m: 0.0 for m in SIM2_METHODS} for sk in scenarios}
    power_sum: dict[str, dict[str, float]] = {sk: {m: 0.0 for m in SIM2_METHODS} for sk in scenarios}
    power_sq: dict[str, dict[str, float]] = {sk: {m: 0.0 for m in SIM2_METHODS} for sk in scenarios}

    # Optional per-trial arrays for main benchmark size-matching and paired power SEs
    null_min_p: dict[str, list[float]] = {m: [] for m in SIM2_METHODS}
    alt_trial_min_p_on_alts: dict[str, list[np.ndarray]] = {m: [] for m in SIM2_METHODS}
    alt_trial_power: dict[str, list[float]] = {m: [] for m in SIM2_METHODS}

    row_off = (np.arange(n_boot, dtype=np.int64) * n_obs)[:, None]
    sqrt_n = math.sqrt(float(n_obs))
    floor_sq = hac_floor_sq(n_obs)

    for ss in child_seeds:
        rng = np.random.Generator(np.random.PCG64(ss))
        y = simulate_ar1_garch_t6_noise(
            rng=rng,
            n_obs=n_obs,
            m_hyp=m_hyp,
            phi_ar=phi_ar,
            corr_lat=corr_lat,
        )
        _, y_means, lrv = newey_west_tstats_and_lrv(y, lags=hac_lags)
        omega = np.sqrt(lrv)
        sds_iid = np.maximum(y.std(axis=0, ddof=1), math.sqrt(floor_sq))

        yc = y - y_means[None, :]
        yc_sq = yc * yc
        yc_f32 = yc.astype(np.float32)

        # 1) i.i.d. Bootstrap Romano-Wolf (b_n = 1) via exact 2D BLAS
        iid_idx = rng.integers(0, n_obs, size=(n_boot, n_obs), dtype=np.int64)
        w0 = np.bincount((row_off + iid_idx).ravel(), minlength=n_boot * n_obs).reshape(n_boot, n_obs).astype(np.float64)
        dm_iid = (w0 @ yc) / float(n_obs)
        ss_iid = (w0 @ yc_sq) - float(n_obs) * (dm_iid * dm_iid)
        bsd_iid = np.sqrt(np.maximum(ss_iid / float(n_obs - 1), floor_sq))
        t_boot_iid = sqrt_n * dm_iid / bsd_iid

        # 2) Circular Block Bootstrap (CBB) Romano-Wolf Stepdown
        cbb_idx = circular_block_bootstrap_indices_i32(rng, n_boot=n_boot, n_obs=n_obs, block_len=int(block_len))
        t_boot_cbb, _, _ = fast_hac_boot_stats_f32(yc_f32, cbb_idx, lags=hac_lags)

        # 3) Stationary Bootstrap (SB): Bonferroni, Holm, Step-SPA, and Romano-Wolf Stepdown
        sb_idx = stationary_bootstrap_indices_i32(rng, n_boot=n_boot, n_obs=n_obs, expected_block_len=float(block_len))
        t_boot_sb, dm_sb, _ = fast_hac_boot_stats_f32(yc_f32, sb_idx, lags=hac_lags)

        for s_key, (mu_vec, null_mask, alt_mask, n_alt) in scen_meta.items():
            means_s = y_means + mu_vec
            t_hac = sqrt_n * means_s / omega
            t_iid = sqrt_n * means_s / sds_iid

            p_unadj = stats.norm.sf(t_hac)
            p_hac_bonf = np.minimum(1.0, float(m_hyp) * p_unadj)
            p_iid_rw = romano_wolf_stepdown_pvalues(t_iid, t_boot_iid)
            p_cbb_rw = romano_wolf_stepdown_pvalues(t_hac, t_boot_cbb)

            p_raw_sb = (1.0 + np.sum(t_boot_sb >= t_hac[None, :], axis=0).astype(np.float64)) / float(n_boot + 1)
            p_sb_bonf = np.minimum(1.0, float(m_hyp) * p_raw_sb)
            p_sb_holm = holm_adjusted_pvalues(p_raw_sb)
            p_sb_rw = romano_wolf_stepdown_pvalues(t_hac, t_boot_sb)
            p_step_spa = step_spa_pvalues(means=means_s, lrv=lrv, d_means_boot=dm_sb, n_obs=n_obs)

            evals = bounded_score_betting_evalues(y + mu_vec[None, :])
            p_equiv_e = np.minimum(1.0, float(m_hyp) / np.maximum(evals, 1e-12))

            p_map = {
                "unadjusted_hac_t": p_unadj,
                "iid_boot_rw": p_iid_rw,
                "hac_normal_bonf": p_hac_bonf,
                "cbb_romano_wolf": p_cbb_rw,
                "sb_bonferroni": p_sb_bonf,
                "sb_holm": p_sb_holm,
                "sb_step_spa": p_step_spa,
                "betting_e_bonf": p_equiv_e,
                "sb_romano_wolf": p_sb_rw,
            }

            for m_name, pv in p_map.items():
                rej = pv <= alpha
                v_false = int(np.sum(rej & null_mask))
                r_tot = int(np.sum(rej))
                if v_false >= 1:
                    fwer_hits[s_key][m_name] += 1
                if r_tot > 0:
                    fdr_sum[s_key][m_name] += float(v_false) / float(r_tot)
                if n_alt > 0:
                    pw = float(np.sum(rej & alt_mask)) / float(n_alt)
                    power_sum[s_key][m_name] += pw
                    power_sq[s_key][m_name] += pw * pw
                    if collect_per_trial and s_key == "sparse_alt":
                        alt_trial_power[m_name].append(pw)
                        alt_trial_min_p_on_alts[m_name].append(pv[alt_mask].copy())
                if collect_per_trial and s_key == "global_null":
                    null_min_p[m_name].append(float(np.min(pv)))

    return {
        "fwer_hits": fwer_hits,
        "fdr_sum": fdr_sum,
        "power_sum": power_sum,
        "power_sq": power_sq,
        "null_min_p": null_min_p,
        "alt_trial_power": alt_trial_power,
        "alt_trial_min_p_on_alts": alt_trial_min_p_on_alts,
    }


def eval_sim2_multi(
    executor: ProcessPoolExecutor,
    n_workers: int,
    base_seed: int,
    n_trials: int,
    n_obs: int,
    m_hyp: int,
    n_boot: int,
    alpha: float,
    phi_ar: float,
    corr_lat: float,
    hac_lags: int,
    block_len: int,
    scenarios: dict[str, tuple[list[float], list[bool]]],
    collect_per_trial: bool = False,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, dict[str, int]]]:
    child_seqs = np.random.SeedSequence(base_seed).spawn(n_trials)
    chunk = math.ceil(n_trials / float(n_workers * 3))
    tasks = [
        (
            child_seqs[s : s + chunk],
            n_obs,
            m_hyp,
            n_boot,
            alpha,
            phi_ar,
            corr_lat,
            hac_lags,
            block_len,
            scenarios,
            collect_per_trial,
        )
        for s in range(0, n_trials, chunk)
    ]
    parts = list(executor.map(_sim2_multi_scenario_worker, tasks))

    summary: dict[str, dict[str, dict[str, float]]] = {}
    raw_counts: dict[str, dict[str, int]] = {}

    for s_key, (_, null_list) in scenarios.items():
        n_alt = sum(1 for flag in null_list if not flag)
        summary[s_key] = {}
        raw_counts[s_key] = {}
        for m_name in SIM2_METHODS:
            hits = sum(p["fwer_hits"][s_key][m_name] for p in parts)
            raw_counts[s_key][m_name] = hits
            fw = float(hits) / float(n_trials)
            fw_se = math.sqrt(max(fw * (1.0 - fw), 0.0) / float(n_trials))
            ci_lo, ci_hi = clopper_pearson_ci(hits, n_trials, alpha=0.05)
            fdr_v = sum(p["fdr_sum"][s_key][m_name] for p in parts) / float(n_trials)
            entry: dict[str, float] = {
                "fwer": fw,
                "fwer_se": fw_se,
                "fwer_ci_lo": ci_lo,
                "fwer_ci_hi": ci_hi,
                "fdr": fdr_v,
            }
            if n_alt > 0:
                pw = sum(p["power_sum"][s_key][m_name] for p in parts) / float(n_trials)
                psq = sum(p["power_sq"][s_key][m_name] for p in parts)
                pvar = max((psq - float(n_trials) * pw * pw) / float(max(n_trials - 1, 1)), 0.0)
                entry["power"] = pw
                entry["power_se"] = math.sqrt(pvar / float(n_trials))
            summary[s_key][m_name] = entry

    if collect_per_trial and "global_null" in scenarios and "sparse_alt" in scenarios:
        # Compute empirical 5% global-null rejection cutoffs & paired power differences vs SB-RW
        sbrw_trials = np.asarray(
            [v for p in parts for v in p["alt_trial_power"]["sb_romano_wolf"]], dtype=np.float64
        )
        for m_name in SIM2_METHODS:
            null_p_arr = np.asarray([v for p in parts for v in p["null_min_p"][m_name]], dtype=np.float64)
            # Empirical level-alpha cutoff: largest threshold c such that mean(null_min_p <= c) <= alpha
            sorted_np = np.sort(null_p_arr)
            k_target = int(math.floor(alpha * float(n_trials)))
            c_star = float(sorted_np[max(k_target - 1, 0)])
            # On discrete grids, ensure empirical null FWER <= alpha + 0.002 or interpolate cleanly:
            alt_p_mat = np.vstack([arr for p in parts for arr in p["alt_trial_min_p_on_alts"][m_name]])
            sm_power = float(np.mean(alt_p_mat <= c_star))
            summary["sparse_alt"][m_name]["size_matched_power"] = sm_power

            m_trials = np.asarray([v for p in parts for v in p["alt_trial_power"][m_name]], dtype=np.float64)
            diffs = sbrw_trials - m_trials
            diff_mean = float(np.mean(diffs))
            diff_se = float(np.std(diffs, ddof=1)) / math.sqrt(float(n_trials))
            summary["sparse_alt"][m_name]["power_diff_vs_sbrw"] = diff_mean
            summary["sparse_alt"][m_name]["power_diff_se"] = diff_se

    return summary, raw_counts


def run_simulation_2(executor: ProcessPoolExecutor, n_workers: int) -> dict[str, Any]:
    """Run Simulation 2 main 3-panel benchmark (M = 3,000, B = 2,999) + sensitivity grids."""
    n_obs = 600
    m_hyp = 30
    b_main = 2999
    m_main = 3000
    b_grid = 1199
    m_grid = 2000
    alpha = 0.05
    phi_base = 0.20
    corr_lat_base = 0.75
    corr_eps_base = corr_lat_base * T6_CORR_ATTENUATION
    hac_base = 6
    blk_base = 15

    delta_alt = 0.115
    m0_alt = 24
    m1_alt = 6

    mu_null = [0.0] * m_hyp
    mask_null = [True] * m_hyp

    mu_sparse = [0.0] * m0_alt + [delta_alt] * m1_alt
    mask_alt = [True] * m0_alt + [False] * m1_alt

    # Panel C Mixed Negative-Drift Nuisance Nulls: 12 deep-negative (-0.15), 12 zero (0.0), 6 positive (+0.115)
    mu_mixed = [-0.15] * 12 + [0.0] * 12 + [delta_alt] * m1_alt

    main_scenarios: dict[str, tuple[list[float], list[bool]]] = {
        "global_null": (mu_null, mask_null),
        "sparse_alt": (mu_sparse, mask_alt),
        "mixed_neg_alt": (mu_mixed, mask_alt),
    }
    delta_grid = [0.06, 0.09, 0.115, 0.145, 0.18]
    for d_val in delta_grid:
        if abs(d_val - delta_alt) > 1e-12:
            main_scenarios[f"pwr_{d_val:.3f}"] = ([0.0] * m0_alt + [d_val] * m1_alt, mask_alt)

    main_summary, main_raw = eval_sim2_multi(
        executor=executor,
        n_workers=n_workers,
        base_seed=20262100,
        n_trials=m_main,
        n_obs=n_obs,
        m_hyp=m_hyp,
        n_boot=b_main,
        alpha=alpha,
        phi_ar=phi_base,
        corr_lat=corr_lat_base,
        hac_lags=hac_base,
        block_len=blk_base,
        scenarios=main_scenarios,
        collect_per_trial=True,
    )

    power_curve: list[dict[str, float]] = []
    for d_val in delta_grid:
        lr_sharpe = (d_val * math.sqrt(252.0)) / math.sqrt((1.0 + phi_base) / (1.0 - phi_base))
        s_key = "sparse_alt" if abs(d_val - delta_alt) < 1e-12 else f"pwr_{d_val:.3f}"
        da = main_summary[s_key]
        power_curve.append(
            {
                "lr_sharpe": lr_sharpe,
                "hac_norm_power": da["hac_normal_bonf"]["power"],
                "sb_bonf_power": da["sb_bonferroni"]["power"],
                "sb_step_spa_power": da["sb_step_spa"]["power"],
                "sb_rw_power": da["sb_romano_wolf"]["power"],
                "e_bonf_power": da["betting_e_bonf"]["power"],
            }
        )

    # Table 3(A): Latent Cross-Correlation Sweep at phi = 0.50 (M = 2,000, B = 1,199)
    corr_rows: list[dict[str, float]] = []
    for idx_c, r_lat in enumerate([0.00, 0.25, 0.75]):
        csum, _ = eval_sim2_multi(
            executor=executor,
            n_workers=n_workers,
            base_seed=20262300 + idx_c,
            n_trials=m_grid,
            n_obs=n_obs,
            m_hyp=m_hyp,
            n_boot=b_grid,
            alpha=alpha,
            phi_ar=0.50,
            corr_lat=r_lat,
            hac_lags=hac_base,
            block_len=blk_base,
            scenarios={"null": (mu_null, mask_null), "alt": (mu_sparse, mask_alt)},
        )
        cn, ca = csum["null"], csum["alt"]
        corr_rows.append(
            {
                "corr_lat": r_lat,
                "corr_innov": r_lat * T6_CORR_ATTENUATION,
                "hac_norm_fwer": cn["hac_normal_bonf"]["fwer"],
                "hac_norm_se": cn["hac_normal_bonf"]["fwer_se"],
                "hac_norm_power": ca["hac_normal_bonf"]["power"],
                "sb_bonf_fwer": cn["sb_bonferroni"]["fwer"],
                "sb_bonf_power": ca["sb_bonferroni"]["power"],
                "sb_rw_fwer": cn["sb_romano_wolf"]["fwer"],
                "sb_rw_se": cn["sb_romano_wolf"]["fwer_se"],
                "sb_rw_power": ca["sb_romano_wolf"]["power"],
            }
        )

    # Table 3(B) & Figure 2(a): Persistence Boundary Grid phi in {0.00, 0.20, 0.50, 0.80} (M = 2,000, B = 1,199)
    phi_rows: list[dict[str, float]] = []
    for idx_p, p_val in enumerate([0.00, 0.20, 0.50, 0.80]):
        psum, _ = eval_sim2_multi(
            executor=executor,
            n_workers=n_workers,
            base_seed=20262400 + idx_p,
            n_trials=m_grid,
            n_obs=n_obs,
            m_hyp=m_hyp,
            n_boot=b_grid,
            alpha=alpha,
            phi_ar=p_val,
            corr_lat=corr_lat_base,
            hac_lags=hac_base,
            block_len=blk_base,
            scenarios={"null": (mu_null, mask_null)},
        )
        pn = psum["null"]
        phi_rows.append(
            {
                "phi": p_val,
                "iid_boot_fwer": pn["iid_boot_rw"]["fwer"],
                "hac_norm_fwer": pn["hac_normal_bonf"]["fwer"],
                "cbb_rw_fwer": pn["cbb_romano_wolf"]["fwer"],
                "sb_rw_fwer": pn["sb_romano_wolf"]["fwer"],
                "sb_rw_se": pn["sb_romano_wolf"]["fwer_se"],
                "sb_rw_ci_lo": pn["sb_romano_wolf"]["fwer_ci_lo"],
                "sb_rw_ci_hi": pn["sb_romano_wolf"]["fwer_ci_hi"],
                "e_bonf_fwer": pn["betting_e_bonf"]["fwer"],
            }
        )

    # Table 3(C): Block / Bandwidth / Sample-Size Grid at phi = 0.50, corr_lat = 0.50 (M = 2,000, B = 1,199)
    tuning_configs = [
        (600, 5, 6),
        (600, 15, 6),
        (600, 30, 6),
        (600, 15, 2),
        (600, 15, 12),
        (1200, 20, 10),
    ]
    tuning_rows: list[dict[str, Any]] = []
    for idx_t, (n_t, b_val, l_val) in enumerate(tuning_configs):
        tsum, _ = eval_sim2_multi(
            executor=executor,
            n_workers=n_workers,
            base_seed=20262500 + idx_t,
            n_trials=m_grid,
            n_obs=n_t,
            m_hyp=m_hyp,
            n_boot=b_grid,
            alpha=alpha,
            phi_ar=0.50,
            corr_lat=0.50,
            hac_lags=l_val,
            block_len=b_val,
            scenarios={"null": (mu_null, mask_null)},
        )
        tn = tsum["null"]
        tuning_rows.append(
            {
                "n_obs": n_t,
                "block_b": b_val,
                "hac_lag_L": l_val,
                "cbb_rw_fwer": tn["cbb_romano_wolf"]["fwer"],
                "sb_rw_fwer": tn["sb_romano_wolf"]["fwer"],
                "sb_rw_se": tn["sb_romano_wolf"]["fwer_se"],
            }
        )

    lr_sharpe_main = (delta_alt * math.sqrt(252.0)) / math.sqrt((1.0 + phi_base) / (1.0 - phi_base))

    return {
        "n_obs": n_obs,
        "m_hypotheses": m_hyp,
        "main_B": b_main,
        "main_trials": m_main,
        "grid_B": b_grid,
        "grid_trials": m_grid,
        "nominal_alpha": alpha,
        "base_phi": phi_base,
        "base_corr_lat": corr_lat_base,
        "base_corr_innov": corr_eps_base,
        "base_hac_lag": hac_base,
        "base_block_len": blk_base,
        "sparse_m0": m0_alt,
        "sparse_m1": m1_alt,
        "alt_daily_delta": delta_alt,
        "alt_lr_ann_sharpe": lr_sharpe_main,
        "raw_rejection_index": main_raw,
        "global_null": main_summary["global_null"],
        "sparse_alternative": main_summary["sparse_alt"],
        "mixed_negative_alternative": main_summary["mixed_neg_alt"],
        "correlation_grid": corr_rows,
        "persistence_grid": phi_rows,
        "tuning_grid": tuning_rows,
        "power_curve": power_curve,
    }


# ---------------------------------------------------------------------------
# Section 5 Empirical Application: Kenneth R. French 49 Industry Portfolios Daily
# ---------------------------------------------------------------------------

def _build_kf49_strategy_signals_and_returns(
    rets: np.ndarray,
    industries: list[str],
    warmup: int = 126,
    signal_delay: int = 1,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Construct M_pool = 196 daily target weights and gross returns using exact integer rolling sums.

    Percent returns from kf49_daily_2000_2024.csv carry exact 4-decimal precision; scaling by
    10,000 into int64 eliminates all floating-point cumulative-sum zero-cancellation flips.
    Tie rule: exact zero rolling lookback sum maps to +direction (+1 for momentum, -1 for reversal).
    """
    n_days, n_ind = rets.shape
    ret_int = np.rint(rets * 10000.0).astype(np.int64)
    lookbacks = [(5, -1.0, "Rev5"), (21, 1.0, "Mom21"), (63, 1.0, "Mom63"), (126, 1.0, "Mom126")]
    m_pool = n_ind * len(lookbacks)
    n_active = n_days - warmup

    weights = np.empty((n_active, m_pool), dtype=np.float64)
    gross_rets = np.empty((n_active, m_pool), dtype=np.float64)
    strat_names: list[str] = []

    col_idx = 0
    for ind_j in range(n_ind):
        r_col = rets[:, ind_j]
        ri_col = ret_int[:, ind_j]
        csum_int = np.concatenate([[0], np.cumsum(ri_col, dtype=np.int64)])
        csum_flt = np.concatenate([[0.0], np.cumsum(r_col)])
        csq_flt = np.concatenate([[0.0], np.cumsum(r_col * r_col)])

        vol63 = np.empty(n_active, dtype=np.float64)
        for idx_a, t in enumerate(range(warmup, n_days)):
            t_end = t - (signal_delay - 1)
            m63 = (csum_flt[t_end] - csum_flt[t_end - 63]) / 63.0
            v63 = max((csq_flt[t_end] - csq_flt[t_end - 63]) / 63.0 - m63 * m63, 0.04)
            vol63[idx_a] = min(2.0, 1.0 / math.sqrt(v63))

        for lb, direction, tag in lookbacks:
            sig = np.empty(n_active, dtype=np.float64)
            for idx_a, t in enumerate(range(warmup, n_days)):
                t_end = t - (signal_delay - 1)
                sum_lb_int = int(csum_int[t_end] - csum_int[t_end - lb])
                raw_dir = direction * (1.0 if sum_lb_int >= 0 else -1.0)
                sig[idx_a] = raw_dir * vol63[idx_a]
            weights[:, col_idx] = sig
            gross_rets[:, col_idx] = sig * r_col[warmup:]
            strat_names.append(f"{industries[ind_j]}-{tag}")
            col_idx += 1

    return weights, gross_rets, strat_names


def _window_net_returns_from_cash(
    weights_win: np.ndarray,
    gross_win: np.ndarray,
    cost_pct: float,
) -> np.ndarray:
    """Compute net returns over an evaluation window entering from cash (w_0 = 0) at day 0."""
    turnover = np.empty_like(weights_win)
    turnover[0, :] = np.abs(weights_win[0, :])
    turnover[1:, :] = np.abs(weights_win[1:, :] - weights_win[:-1, :])
    return gross_win - cost_pct * turnover


def run_ken_french_empirical(seed: int = 20260501) -> dict[str, Any]:
    """Run retrospective empirical search + embargoed confirmation on Ken French 49 Industries."""
    fetch_ken_french_49.verify_existing_dataset()
    csv_path = HERE / "data" / "kf49_daily_2000_2024.csv"

    dates: list[str] = []
    ret_rows: list[list[float]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        industries = header[1:]
        for row in reader:
            dates.append(row[0])
            ret_rows.append([float(v) for v in row[1:]])

    rets = np.asarray(ret_rows, dtype=np.float64)
    n_days, n_ind = rets.shape
    warmup = 127  # allows 126-day lookback with up to +1-day extra execution delay cleanly
    # Note: keep baseline warmup = 126 for exact comparability on 2000-07-03 start, and handle delay=2 safely!
    warmup_base = 126
    active_dates = dates[warmup_base:]
    n_active = len(active_dates)

    weights_base, gross_base, strat_names = _build_kf49_strategy_signals_and_returns(
        rets, industries, warmup=warmup_base, signal_delay=1
    )

    cost_base = 0.02  # 2 bps one-way turnover cost in percent units
    tr_end = max(i for i, d in enumerate(active_dates) if d <= "2014-12-31") + 1
    embargo_g = 21
    ho_start = tr_end + embargo_g

    s_full = _window_net_returns_from_cash(weights_base, gross_base, cost_pct=cost_base)
    s_tr = _window_net_returns_from_cash(weights_base[:tr_end], gross_base[:tr_end], cost_pct=cost_base)
    s_ho_nogap = _window_net_returns_from_cash(weights_base[tr_end:], gross_base[tr_end:], cost_pct=cost_base)
    s_ho_emb = _window_net_returns_from_cash(weights_base[ho_start:], gross_base[ho_start:], cost_pct=cost_base)

    n_tr_days = s_tr.shape[0]
    n_ho_days = s_ho_emb.shape[0]
    m_pool = len(strat_names)
    m_short = 15
    n_boot_emp = 29999  # (29,999 + 1) * 0.05 / 15 = 100 exact integer Bonferroni grid!
    alpha = 0.05
    hac_lags_tr = int(4.0 * ((n_tr_days / 100.0) ** (2.0 / 9.0)))
    hac_lags_ho = int(4.0 * ((n_ho_days / 100.0) ** (2.0 / 9.0)))
    sb_blk_emp = 15

    # Single full-exploration deterministic Bartlett-HAC screen on 2000-07-03 .. 2014-12-31
    t_tr_all, _, _ = newey_west_tstats_and_lrv(s_tr, lags=hac_lags_tr)
    shortlist = np.argsort(-t_tr_all)[:m_short]

    tr_sub = s_tr[:, shortlist]
    ho_sub = s_ho_emb[:, shortlist]
    tr_sharpes = (tr_sub.mean(axis=0) / np.maximum(tr_sub.std(axis=0, ddof=1), 1e-12)) * math.sqrt(252.0)
    ho_sharpes = (ho_sub.mean(axis=0) / np.maximum(ho_sub.std(axis=0, ddof=1), 1e-12)) * math.sqrt(252.0)

    rng = np.random.Generator(np.random.PCG64(seed))

    # Protocol 1a: Full-Sample Reselected Data-Snooping (reselect top 15 on 2000-2024 & unadj i.i.d. t)
    t_full_hac, _, _ = newey_west_tstats_and_lrv(s_full, lags=hac_lags_tr)
    top_full = np.argsort(-t_full_hac)[:m_short]
    full_re_sub = s_full[:, top_full]
    t_full_re_iid = math.sqrt(float(n_active)) * full_re_sub.mean(axis=0) / np.maximum(full_re_sub.std(axis=0, ddof=1), 1e-12)
    p_p1a = stats.t.sf(t_full_re_iid, df=n_active - 1)
    best_1a = int(np.argmin(p_p1a))

    # Protocol 1b: Full-Sample Evaluation on Exploration Shortlist (unadj i.i.d. t on 2000-2024)
    full_same_sub = s_full[:, shortlist]
    t_full_same_iid = math.sqrt(float(n_active)) * full_same_sub.mean(axis=0) / np.maximum(full_same_sub.std(axis=0, ddof=1), 1e-12)
    p_p1b = stats.t.sf(t_full_same_iid, df=n_active - 1)
    best_1b = int(np.argmin(p_p1b))

    # Protocol 2: Exploration Only (2000-2014 HAC-Normal Bonferroni over M_pool = 196)
    p_p2 = np.minimum(1.0, float(m_pool) * stats.norm.sf(t_tr_all[shortlist]))
    best_2 = int(np.argmin(p_p2))

    # Protocol 3: Zero-Embargo Holdout (g = 0, unadj i.i.d. t on exploration shortlist)
    nogap_sub = s_ho_nogap[:, shortlist]
    t_nogap_iid = math.sqrt(float(nogap_sub.shape[0])) * nogap_sub.mean(axis=0) / np.maximum(nogap_sub.std(axis=0, ddof=1), 1e-12)
    p_p3 = stats.t.sf(t_nogap_iid, df=nogap_sub.shape[0] - 1)
    best_3 = int(np.argmin(p_p3))

    # Protocol 4: Embargoed Holdout (g = 21, Parametric HAC-Normal Bonferroni)
    t_ho_obs, m_ho_obs, lrv_ho_obs = newey_west_tstats_and_lrv(ho_sub, lags=hac_lags_ho)
    p_p4 = np.minimum(1.0, float(m_short) * stats.norm.sf(t_ho_obs))
    best_4 = int(np.argmin(p_p4))

    # Protocol 5: Hypothetical Transcript-Deflated Parametric HAC-Normal Bonferroni (B_0 = 2, |T| = 19,307)
    t_card_196 = 1 + m_pool + (m_pool * (m_pool - 1)) // 2  # 19,307 (min bootstrap B = 386,139)
    p_p5 = np.minimum(1.0, float(t_card_196) * p_p4)
    best_5 = int(np.argmin(p_p4))

    # Protocol 6: Embargoed Bounded-Score Predictable Betting e-Process (all 2,495 holdout days)
    evals_ho = bounded_score_betting_evalues(ho_sub)
    p_p6 = np.minimum(1.0, float(m_short) / np.maximum(evals_ho, 1e-12))
    best_6 = int(np.argmin(p_p6))

    # Protocols 7 & 8: Embargoed Stationary-Bootstrap Step-SPA & Romano-Wolf Stepdown (B = 29,999)
    xc_ho_f32 = (ho_sub - m_ho_obs[None, :]).astype(np.float32)
    sb_idx_emp = stationary_bootstrap_indices_i32(
        rng, n_boot=n_boot_emp, n_obs=n_ho_days, expected_block_len=float(sb_blk_emp)
    )
    tb_emp, dm_emp, _ = fast_hac_boot_stats_f32(xc_ho_f32, sb_idx_emp, lags=hac_lags_ho)
    p_p7 = step_spa_pvalues(means=m_ho_obs, lrv=lrv_ho_obs, d_means_boot=dm_emp, n_obs=n_ho_days)
    p_p8 = romano_wolf_stepdown_pvalues(t_ho_obs, tb_emp)
    best_7 = int(np.argmin(p_p7))
    best_8 = int(np.argmin(p_p8))

    protocols = [
        {
            "protocol": "1a. Full-Sample Reselected Snooping (2000--2024, i.i.d.\\ $t$)",
            "rejections": int(np.sum(p_p1a <= alpha)),
            "lead_strategy": strat_names[int(top_full[best_1a])],
            "min_reported_p": float(p_p1a[best_1a]),
        },
        {
            "protocol": "1b. Full-Sample Same-Shortlist (2000--2024, i.i.d.\\ $t$)",
            "rejections": int(np.sum(p_p1b <= alpha)),
            "lead_strategy": strat_names[int(shortlist[best_1b])],
            "min_reported_p": float(p_p1b[best_1b]),
        },
        {
            "protocol": "2. Exploration Only (2000--2014, Pool HAC-Bonferroni)",
            "rejections": int(np.sum(p_p2 <= alpha)),
            "lead_strategy": strat_names[int(shortlist[best_2])],
            "min_reported_p": float(p_p2[best_2]),
        },
        {
            "protocol": "3. Zero-Embargo Holdout ($g=0$, Unadj.\\ i.i.d.\\ $t$)",
            "rejections": int(np.sum(p_p3 <= alpha)),
            "lead_strategy": strat_names[int(shortlist[best_3])],
            "min_reported_p": float(p_p3[best_3]),
        },
        {
            "protocol": "4. Embargoed Holdout ($g=21$, HAC-Normal Bonferroni)",
            "rejections": int(np.sum(p_p4 <= alpha)),
            "lead_strategy": strat_names[int(shortlist[best_4])],
            "min_reported_p": float(p_p4[best_4]),
        },
        {
            "protocol": "5. Hypothetical Deflated HAC-Bonf.\\ ($B_0{=}2$, Prop.~\\ref{prop:reusable_fwer_cost})",
            "rejections": int(np.sum(p_p5 <= alpha)),
            "lead_strategy": strat_names[int(shortlist[best_5])],
            "min_reported_p": float(p_p5[best_5]),
        },
        {
            "protocol": "6. Embargoed Bounded-Score Betting $e$-Process",
            "rejections": int(np.sum(evals_ho >= (float(m_short) / alpha))),
            "lead_strategy": strat_names[int(shortlist[best_6])],
            "min_reported_p": float(p_p6[best_6]),
        },
        {
            "protocol": "7. Embargoed Stationary-Bootstrap Step-SPA ($B{=}29{,}999$)",
            "rejections": int(np.sum(p_p7 <= alpha)),
            "lead_strategy": strat_names[int(shortlist[best_7])],
            "min_reported_p": float(p_p7[best_7]),
        },
        {
            "protocol": "8. Embargoed Stationary-Bootstrap Romano--Wolf ($B{=}29{,}999$)",
            "rejections": int(np.sum(p_p8 <= alpha)),
            "lead_strategy": strat_names[int(shortlist[best_8])],
            "min_reported_p": float(p_p8[best_8]),
        },
    ]

    # Table 5 Panel A: Top-5 exploration-shortlisted rules + strongest holdout rule (if outside top 5)
    candidate_indices_to_show = list(range(5))
    if best_8 not in candidate_indices_to_show:
        candidate_indices_to_show.append(best_8)

    candidate_audit: list[dict[str, Any]] = []
    for rank_zero in candidate_indices_to_show:
        j_orig = int(shortlist[rank_zero])
        candidate_audit.append(
            {
                "expl_rank": rank_zero + 1,
                "strategy": strat_names[j_orig],
                "tr_sharpe": float(tr_sharpes[rank_zero]),
                "tr_t_hac": float(t_tr_all[j_orig]),
                "ho_sharpe": float(ho_sharpes[rank_zero]),
                "ho_t_hac": float(t_ho_obs[rank_zero]),
                "ho_p_bonf": float(p_p4[rank_zero]),
                "ho_p_spa": float(p_p7[rank_zero]),
                "ho_p_sbrw": float(p_p8[rank_zero]),
            }
        )

    # Table 5 Panel B: Empirical Robustness Suite (g = 127 full-memory purge, 4 bps double cost, +1d delay)
    def _eval_holdout_variant(
        label: str,
        w_mat: np.ndarray,
        g_mat: np.ndarray,
        act_dates: list[str],
        emb_days: int,
        c_pct: float,
        rng_seed: int,
    ) -> dict[str, Any]:
        te = max(i for i, d in enumerate(act_dates) if d <= "2014-12-31") + 1
        hs = te + emb_days
        tr_net = _window_net_returns_from_cash(w_mat[:te], g_mat[:te], cost_pct=c_pct)
        ho_net = _window_net_returns_from_cash(w_mat[hs:], g_mat[hs:], cost_pct=c_pct)
        l_tr = int(4.0 * ((tr_net.shape[0] / 100.0) ** (2.0 / 9.0)))
        l_ho = int(4.0 * ((ho_net.shape[0] / 100.0) ** (2.0 / 9.0)))
        t_tr_v, _, _ = newey_west_tstats_and_lrv(tr_net, lags=l_tr)
        sl_v = np.argsort(-t_tr_v)[:m_short]
        overlap = int(len(set(int(i) for i in sl_v) & set(int(i) for i in shortlist)))

        ho_sub_v = ho_net[:, sl_v]
        ho_sr_v = (ho_sub_v.mean(axis=0) / np.maximum(ho_sub_v.std(axis=0, ddof=1), 1e-12)) * math.sqrt(252.0)
        t_ho_v, m_ho_v, _ = newey_west_tstats_and_lrv(ho_sub_v, lags=l_ho)
        rng_v = np.random.Generator(np.random.PCG64(rng_seed))
        idx_v = stationary_bootstrap_indices_i32(rng_v, n_boot=n_boot_emp, n_obs=ho_sub_v.shape[0], expected_block_len=float(sb_blk_emp))
        tb_v, _, _ = fast_hac_boot_stats_f32((ho_sub_v - m_ho_v[None, :]).astype(np.float32), idx_v, lags=l_ho)
        padj_v = romano_wolf_stepdown_pvalues(t_ho_v, tb_v)
        b_idx = int(np.argmin(padj_v))
        return {
            "design": label,
            "holdout_start": act_dates[hs],
            "n_hold_days": int(ho_sub_v.shape[0]),
            "shortlist_overlap": overlap,
            "mean_ho_sharpe": float(np.mean(ho_sr_v)),
            "max_ho_t_hac": float(np.max(t_ho_v)),
            "lead_strategy": strat_names[int(sl_v[b_idx])],
            "min_sbrw_p": float(padj_v[b_idx]),
            "rejections": int(np.sum(padj_v <= alpha)),
        }

    weights_d2, gross_d2, _ = _build_kf49_strategy_signals_and_returns(
        rets, industries, warmup=warmup, signal_delay=2
    )
    active_dates_d2 = dates[warmup:]

    robustness_rows = [
        {
            "design": "Baseline ($g=21$, $2$~bps, $1$-day causal lag)",
            "holdout_start": active_dates[ho_start],
            "n_hold_days": n_ho_days,
            "shortlist_overlap": m_short,
            "mean_ho_sharpe": float(np.mean(ho_sharpes)),
            "max_ho_t_hac": float(np.max(t_ho_obs)),
            "lead_strategy": strat_names[int(shortlist[best_8])],
            "min_sbrw_p": float(p_p8[best_8]),
            "rejections": int(np.sum(p_p8 <= alpha)),
        },
        _eval_holdout_variant(
            "Full-Memory Purge ($g=127$, $2$~bps, $0$ feature overlap)",
            weights_base,
            gross_base,
            active_dates,
            emb_days=127,
            c_pct=0.02,
            rng_seed=20260511,
        ),
        _eval_holdout_variant(
            "Double Turnover Cost ($g=21$, $4$~bps one-way)",
            weights_base,
            gross_base,
            active_dates,
            emb_days=21,
            c_pct=0.04,
            rng_seed=20260512,
        ),
        _eval_holdout_variant(
            "Additional $+1$-Day Execution Delay ($g=21$, $2$~bps)",
            weights_d2,
            gross_d2,
            active_dates_d2,
            emb_days=21,
            c_pct=0.02,
            rng_seed=20260513,
        ),
    ]

    return {
        "n_total_days": n_days,
        "n_industries": n_ind,
        "m_pool": m_pool,
        "m_shortlist": m_short,
        "active_start_date": active_dates[0],
        "exploration_end_date": active_dates[tr_end - 1],
        "embargo_start_date": active_dates[tr_end],
        "embargo_end_date": active_dates[ho_start - 1],
        "holdout_start_date": active_dates[ho_start],
        "holdout_end_date": active_dates[-1],
        "n_tr_days": n_tr_days,
        "embargo_days_g": embargo_g,
        "n_hold_days": n_ho_days,
        "bootstrap_B": n_boot_emp,
        "hac_lag_tr": hac_lags_tr,
        "hac_lag_hold": hac_lags_ho,
        "sb_block_len": sb_blk_emp,
        "reusable_transcript_count": t_card_196,
        "min_bootstrap_B_for_reusable_deflation": 386139,
        "mean_tr_sharpe": float(np.mean(tr_sharpes)),
        "mean_ho_sharpe": float(np.mean(ho_sharpes)),
        "max_tr_sharpe": float(np.max(tr_sharpes)),
        "max_ho_sharpe": float(np.max(ho_sharpes)),
        "protocols": protocols,
        "candidate_audit": candidate_audit,
        "robustness_suite": robustness_rows,
    }


# ---------------------------------------------------------------------------
# Programmatic LaTeX Tables (tables_wp01.tex) & Vector Figures (figures_wp01.tex)
# ---------------------------------------------------------------------------

SIM2_LABELS: list[tuple[str, str]] = [
    ("unadjusted_hac_t", "Unadjusted HAC $t$-test"),
    ("iid_boot_rw", "i.i.d.\\ Bootstrap Romano--Wolf ($b_n=1$)"),
    ("hac_normal_bonf", "Parametric HAC-Normal Bonferroni"),
    ("cbb_romano_wolf", "Circular Block Bootstrap Romano--Wolf"),
    ("sb_bonferroni", "Stationary-Bootstrap Bonferroni (HAC)"),
    ("sb_holm", "Stationary-Bootstrap Holm Stepdown (HAC)"),
    ("sb_step_spa", "Stationary-Bootstrap Step-SPA"),
    ("betting_e_bonf", "Bounded-Score Betting $e$-Process"),
    ("sb_romano_wolf", "Stationary-Bootstrap Romano--Wolf Stepdown"),
]

SIM2_SHORT_NAMES: dict[str, str] = {
    "unadjusted_hac_t": "Unadj.\\ HAC",
    "iid_boot_rw": "i.i.d.\\ RW",
    "hac_normal_bonf": "HAC-Norm.",
    "cbb_romano_wolf": "CBB-RW",
    "sb_bonferroni": "SB-Bonf.",
    "sb_holm": "SB-Holm",
    "sb_step_spa": "SB-Step-SPA",
    "betting_e_bonf": "Betting $e$",
    "sb_romano_wolf": "SB-RW",
}


def build_tables_tex(results: dict[str, Any]) -> str:
    """Render Tables 1-5 into tables_wp01.tex covering 100% of JSON numerical metrics."""
    s1 = results["simulation_1"]
    s2 = results["simulation_2"]
    emp = results["empirical_kf49"]

    lines: list[str] = []
    lines.append("% Auto-generated by simulate_wp01.py -- DO NOT EDIT MANUALLY")
    lines.append("")

    # ---- TABLE 1: Simulation 1 In-Assumption Gaussian AR(1) Bounds & Unified GARCH-t_6 Embargo ----
    lines.append("\\begin{table}[!htbp]")
    lines.append("\\centering")
    lines.append("\\scriptsize")
    lines.append(
        "\\caption{In-Assumption Sequential Coordinate-Scan Bias vs.\\ Theorem~\\ref{thm:dependent_mi_bound} "
        f"Bounds on Stationary Gaussian AR(1) Series (Panel~A, $n_{{\\mathrm{{tr}}}} = {s1['n_tr_gaussian']}$, "
        f"$M_{{\\mathrm{{pool}}}} = {s1['m_pool']}$) and Unified Exploration-to-Confirmation Global-Null FWER "
        "on Out-of-MGF Polynomial-Tailed AR(1)-GARCH(1,1) Student-$t_6$ Series "
        f"(Panel~B, $n_{{\\mathrm{{tr}}}} = {s1['n_tr_garch']}$, $n_{{\\mathrm{{hold}}}} = {s1['n_hold_garch']}$, "
        f"nominal $\\alpha = {s1['nominal_alpha']:.2f}$, ${s1['replications']}$ replications; standard errors in parentheses). "
        "Panel~A includes exact $\\chi_{T+1}$ $L_{12}$ block envelopes and explicit Gaussian Markov "
        "Pinsker mixing remainders $\\Delta_{\\mathrm{mix}}$. Panel~B compares matched unadjusted vs.\\ "
        f"transcript-deflated ($|\\mathcal{{T}}_{{60,2,1}}| = {s1['reusable_transcript_universe']}$) "
        "parametric HAC-Normal Bonferroni alongside unadjusted SB-Romano--Wolf ($B = 499$, minimum "
        f"bootstrap resolution $B = {s1['min_bootstrap_B_for_reusable_deflation']}$) and single-touch "
        "embargoed confirmation (Theorem~\\ref{thm:post_search_fwer}).}"
    )
    lines.append("\\label{tab:sim1_greedy_embargo}")
    lines.append("\\setlength{\\tabcolsep}{3.5pt}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{@{}rrrrccccc@{}}")
    lines.append("\\toprule")
    lines.append("\\multicolumn{9}{c}{Panel A: In-Assumption Stationary Gaussian AR(1) Coordinate-Scan Bias vs.\\ Analytical Bounds ($I(S;W_T) \\le T\\log 3$)} \\\\")
    lines.append("\\midrule")
    lines.append("$\\phi$ & $a_n$ & $\\neff$ & Rounds $T$ & Empirical Bias (SE) & Misspecified $B_{\\mathrm{iid}}$ & Direct LRV $B_{\\mathrm{LRV}}$ & $\\Delta_{\\mathrm{mix}}$ & Theorem~\\ref{thm:dependent_mi_bound} $B_{\\mathrm{blk}}$ \\\\")
    lines.append("\\midrule")
    for idx, r in enumerate(s1["search_grid"]):
        lines.append(
            f"{r['phi']:.2f} & {r['block_a']} & {r['n_eff']} & {r['rounds_T']} & "
            f"{r['emp_bias']:.4f} ({r['emp_bias_se']:.4f}) & {r['iid_plugin_bound']:.4f} & "
            f"{r['direct_lrv_rz_bound']:.4f} & {r['delta_mix_term']:.4f} & {r['block_mixing_bound']:.4f} \\\\"
        )
        if (idx + 1) % 6 == 0 and (idx + 1) < len(s1["search_grid"]):
            lines.append("\\midrule")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}%")
    lines.append("}")
    lines.append("\\vspace{4pt}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{@{}rcccccccccccc@{}}")
    lines.append("\\toprule")
    lines.append("\\multicolumn{13}{c}{Panel B: Unified Post-Search Global-Null FWER \\& Holdout Bias on Out-of-MGF Student-$t_6$ GARCH(1,1) ($T = 60$)} \\\\")
    lines.append("\\midrule")
    lines.append(
        "$\\phi$ & Reuse (SE) & Reus.\\ HAC (SE) & Reus.\\ HAC-Defl & Reus.\\ SB-RW & "
        "$g{=}0$ (SE) & $g{=}2$ & $g{=}5$ & $g{=}15$ (SE) & $g{=}30$ (SE) & "
        "Bias $g{=}0$ & Bias $g{=}15$ & Bias $g{=}30$ \\\\"
    )
    lines.append("\\midrule")
    for er in s1["embargo_ablation"]:
        lines.append(
            f"{er['phi']:.2f} & {er['insample_reuse_fwer']:.4f} ({er['insample_reuse_se']:.4f}) & "
            f"{er['reusable_hac_unadj_fwer']:.4f} ({er['reusable_hac_unadj_se']:.4f}) & "
            f"{er['reusable_hac_defl_fwer']:.4f} & {er['reusable_sbrw_unadj_fwer']:.4f} & "
            f"{er['embargo_g0_fwer']:.4f} ({er['embargo_g0_se']:.4f}) & {er['embargo_g2_fwer']:.4f} & "
            f"{er['embargo_g5_fwer']:.4f} & {er['embargo_g15_fwer']:.4f} ({er['embargo_g15_se']:.4f}) & "
            f"{er['embargo_g30_fwer']:.4f} ({er['embargo_g30_se']:.4f}) & "
            f"{er['hold_bias_g0']:.4f} & {er['hold_bias_g15']:.4f} & {er['hold_bias_g30']:.4f} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}%")
    lines.append("}")
    lines.append("\\end{table}")
    lines.append("")

    # ---- TABLE 2: Simulation 2 Main 3-Panel Benchmark (M = 3,000, B = 2,999) ----
    lines.append("\\begin{table}[!htbp]")
    lines.append("\\centering")
    lines.append("\\scriptsize")
    lines.append(
        f"\\caption{{Confirmatory FWER (with Exact Clopper--Pearson $95\\%$ CIs), Nominal Power, "
        f"Size-Matched $5\\%$ Power, and Paired Power Differences across $m = {s2['m_hypotheses']}$ "
        f"AR(1)-GARCH(1,1) Student-$t_6$ Series ($n = {s2['n_obs']}$, $\\phi = {s2['base_phi']:.2f}$, "
        f"latent Gaussian correlation $\\varrho_{{\\mathrm{{lat}}}} = {s2['base_corr_lat']:.2f}$, "
        f"realized innovation correlation $\\varrho_{{\\varepsilon}} = {s2['base_corr_innov']:.4f}$, "
        f"nominal $\\alpha = {s2['nominal_alpha']:.2f}$, $B = {s2['main_B']}$ giving $(B+1)\\alpha/m = 5$, "
        f"$L_n = {s2['base_hac_lag']}$, $b_n = {s2['base_block_len']}$, $M = {s2['main_trials']}$ common-noise "
        f"Monte Carlo trials). Panel~A: global null ($m_0 = {s2['m_hypotheses']}$); Panel~B: boundary-null "
        f"sparse alternative ($m_0 = {s2['sparse_m0']}$, $m_1 = {s2['sparse_m1']}$, $\\delta = {s2['alt_daily_delta']:.3f}$, "
        f"long-run annualized Sharpe ${s2['alt_lr_ann_sharpe']:.2f}$); Panel~C: mixed-drift alternative "
        f"($12$ negative-drift nulls $\\mu_j = -0.15$, $12$ boundary nulls $\\mu_j = 0$, $6$ alternatives $\\delta = 0.115$).}}"
    )
    lines.append("\\label{tab:sim2_main_benchmark}")
    lines.append("\\setlength{\\tabcolsep}{2.6pt}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{@{}lccccccccc@{}}")
    lines.append("\\toprule")
    lines.append(
        " & \\multicolumn{3}{c}{Panel A: Global Null} & "
        "\\multicolumn{4}{c}{Panel B: Boundary-Null Sparse Alt.} & "
        "\\multicolumn{2}{c}{Panel C: Mixed Neg.-Null Alt.} \\\\"
    )
    lines.append("\\cmidrule(lr){2-4} \\cmidrule(lr){5-8} \\cmidrule(l){9-10}")
    lines.append(
        "Procedure & FWER (SE) & $95\\%$ CI & FDR & "
        "FWER (SE) & Nom.\\ Pwr (SE) & Size-$5\\%$ Pwr & $\\Delta$Pwr vs.\\ RW (SE) & "
        "FWER (SE) & Nom.\\ Pwr (SE) \\\\"
    )
    lines.append("\\midrule")
    gn = s2["global_null"]
    sa = s2["sparse_alternative"]
    ma = s2["mixed_negative_alternative"]
    for idx, (m_key, m_label) in enumerate(SIM2_LABELS):
        if idx in (2, 4, 8):
            lines.append("\\midrule")
        g = gn[m_key]
        s = sa[m_key]
        mc = ma[m_key]
        lines.append(
            f"{m_label} & {g['fwer']:.4f} ({g['fwer_se']:.4f}) & "
            f"[{g['fwer_ci_lo']:.4f}, {g['fwer_ci_hi']:.4f}] & {g['fdr']:.4f} & "
            f"{s['fwer']:.4f} ({s['fwer_se']:.4f}) & {s['power']:.4f} ({s['power_se']:.4f}) & "
            f"{s['size_matched_power']:.4f} & {s['power_diff_vs_sbrw']:+.4f} ({s['power_diff_se']:.4f}) & "
            f"{mc['fwer']:.4f} ({mc['fwer_se']:.4f}) & {mc['power']:.4f} ({mc['power_se']:.4f}) \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}%")
    lines.append("}")
    lines.append(
        "\\vspace{1pt}\\par{\\tiny\\emph{Note:} Panel~C additionally records empirical FDR values "
        + ", ".join(f"{SIM2_SHORT_NAMES[mk]}={ma[mk]['fdr']:.4f}" for mk, _ in SIM2_LABELS)
        + "; Panel~B FDR values are "
        + ", ".join(f"{sa[mk]['fdr']:.4f}" for mk, _ in SIM2_LABELS)
        + " (in row order).}"
    )
    lines.append("\\end{table}")
    lines.append("")

    # ---- TABLE 3: Sensitivity Grids (Panels A-C: M = 2,000, B = 1,199; Panel D: M = 3,000, B = 2,999) ----
    lines.append("\\begin{table}[!htbp]")
    lines.append("\\centering")
    lines.append("\\scriptsize")
    lines.append(
        "\\caption{Finite-Sample Sensitivity to Latent/Realized Cross-Correlation (Panel~A, $\\phi = 0.50$, "
        f"$M = {s2['grid_trials']}, B = {s2['grid_B']}$), AR(1) Persistence Boundary (Panel~B, "
        f"$\\varrho_{{\\mathrm{{lat}}}} = 0.75, M = {s2['grid_trials']}, B = {s2['grid_B']}$), "
        "Sample-Size / Block / Bandwidth Tuning $(n, b_n, L_n)$ (Panel~C, $\\phi = 0.50, "
        f"\\varrho_{{\\mathrm{{lat}}}} = 0.50, M = {s2['grid_trials']}, B = {s2['grid_B']}$), and "
        f"Long-Run Sharpe Power Sweep Backing Figure~\\ref{{fig:sim2_diagnostics}}(b) (Panel~D, "
        f"uniformly evaluated at $M = {s2['main_trials']}, B = {s2['main_B']}$).}}"
    )
    lines.append("\\label{tab:sim2_sensitivity}")
    lines.append("\\setlength{\\tabcolsep}{3.0pt}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{@{}cccccccc@{}}")
    lines.append("\\toprule")
    lines.append("\\multicolumn{8}{c}{Panel A: Latent ($\\varrho_{\\mathrm{lat}}$) \\& Realized Innovation ($\\varrho_{\\varepsilon}$) Correlation Grid at $\\phi = 0.50$ ($M = 2000, B = 1199$)} \\\\")
    lines.append("\\midrule")
    lines.append(
        "$\\varrho_{\\mathrm{lat}}$ & $\\varrho_{\\varepsilon}$ & HAC-Norm FWER (SE) & HAC-Norm Pwr & "
        "SB-Bonf FWER & SB-Bonf Pwr & SB-RW FWER (SE) & SB-RW Pwr \\\\"
    )
    lines.append("\\midrule")
    for cr in s2["correlation_grid"]:
        lines.append(
            f"{cr['corr_lat']:.2f} & {cr['corr_innov']:.4f} & "
            f"{cr['hac_norm_fwer']:.4f} ({cr['hac_norm_se']:.4f}) & {cr['hac_norm_power']:.4f} & "
            f"{cr['sb_bonf_fwer']:.4f} & {cr['sb_bonf_power']:.4f} & "
            f"{cr['sb_rw_fwer']:.4f} ({cr['sb_rw_se']:.4f}) & {cr['sb_rw_power']:.4f} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}%")
    lines.append("}")
    lines.append("\\vspace{3pt}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{@{}ccccccc|ccc@{}}")
    lines.append("\\toprule")
    lines.append(
        "\\multicolumn{7}{c|}{Panel B: Global-Null FWER vs.\\ Persistence $\\phi$ ($M=2000, B=1199$)} & "
        "\\multicolumn{3}{c}{Panel C: Tuning $(n, b_n, L_n)$ at $\\phi=0.50$} \\\\"
    )
    lines.append("\\midrule")
    lines.append(
        "$\\phi$ & i.i.d.\\ RW & HAC-Norm & CBB-RW & SB-RW (SE) & SB-RW $95\\%$ CI & Betting $e$ & "
        "$(n, b_n, L_n)$ & CBB-RW & SB-RW (SE) \\\\"
    )
    lines.append("\\midrule")
    p_rows = s2["persistence_grid"]
    t_rows = s2["tuning_grid"]
    for idx_k in range(len(t_rows)):
        if idx_k < len(p_rows):
            pr = p_rows[idx_k]
            left_s = (
                f"{pr['phi']:.2f} & {pr['iid_boot_fwer']:.4f} & {pr['hac_norm_fwer']:.4f} & "
                f"{pr['cbb_rw_fwer']:.4f} & {pr['sb_rw_fwer']:.4f} ({pr['sb_rw_se']:.4f}) & "
                f"[{pr['sb_rw_ci_lo']:.4f}, {pr['sb_rw_ci_hi']:.4f}] & {pr['e_bonf_fwer']:.4f}"
            )
        else:
            left_s = " & & & & & & "
        tr = t_rows[idx_k]
        right_s = f"({tr['n_obs']}, {tr['block_b']}, {tr['hac_lag_L']}) & {tr['cbb_rw_fwer']:.4f} & {tr['sb_rw_fwer']:.4f} ({tr['sb_rw_se']:.4f})"
        lines.append(f"{left_s} & {right_s} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}%")
    lines.append("}")
    lines.append("\\vspace{3pt}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{@{}cccccc@{}}")
    lines.append("\\toprule")
    lines.append("\\multicolumn{6}{c}{Panel D: Average Detection Power vs.\\ Annualized Long-Run Sharpe Ratio ($\\phi = 0.20, M = 3000, B = 2999$)} \\\\")
    lines.append("\\midrule")
    lines.append("Long-Run Sharpe & HAC-Normal Bonf. & SB-Bonferroni & SB-Step-SPA & SB-Romano--Wolf & Bounded-Score Betting $e$ \\\\")
    lines.append("\\midrule")
    for dr in s2["power_curve"]:
        lines.append(
            f"{dr['lr_sharpe']:.2f} & {dr['hac_norm_power']:.4f} & {dr['sb_bonf_power']:.4f} & "
            f"{dr['sb_step_spa_power']:.4f} & {dr['sb_rw_power']:.4f} & {dr['e_bonf_power']:.4f} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}%")
    lines.append("}")
    lines.append("\\end{table}")
    lines.append("")

    # ---- TABLE 4: Section 5 Empirical Protocols (Ken French 49 Industries Daily, B = 29,999) ----
    lines.append("\\begin{table}[!htbp]")
    lines.append("\\centering")
    lines.append("\\footnotesize")
    lines.append(
        "\\caption{Retrospective Post-Search Confirmatory Audit on Kenneth R.~French $49$ Industry "
        f"Portfolios Daily Returns (${emp['n_total_days']}$ trading days across ${emp['n_industries']}$ "
        f"industries, December $2026$ vintage; active start {emp['active_start_date']}, candidate pool "
        f"$M_{{\\mathrm{{pool}}}} = {emp['m_pool']}$ exact-integer-sum rules net of $2$~bps turnover cost "
        f"entering from cash; top $m = {emp['m_shortlist']}$ shortlist ranked by exploration Bartlett-HAC "
        f"$t$-ratio on exploration window "
        f"ending {emp['exploration_end_date']} [${emp['n_tr_days']}$ days, deterministic plug-in lag "
        f"$L_{{\\mathrm{{tr}}}} = {emp['hac_lag_tr']}$, mean Sharpe ${emp['mean_tr_sharpe']:.4f}$, max "
        f"${emp['max_tr_sharpe']:.4f}$]; $g = {emp['embargo_days_g']}$-day embargo "
        f"{emp['embargo_start_date']} to {emp['embargo_end_date']}; confirmatory holdout "
        f"{emp['holdout_start_date']} to {emp['holdout_end_date']} [${emp['n_hold_days']}$ days, "
        f"$L_{{\\mathrm{{hold}}}} = {emp['hac_lag_hold']}$, $b_n = {emp['sb_block_len']}$, "
        f"$B = {emp['bootstrap_B']}$, mean Sharpe ${emp['mean_ho_sharpe']:.4f}$, max ${emp['max_ho_sharpe']:.4f}$, "
        f"transcript bound $|\\mathcal{{T}}_{{196,2,1}}| = {emp['reusable_transcript_count']}$, minimum "
        f"deflated bootstrap resolution $B = {emp['min_bootstrap_B_for_reusable_deflation']}$]).}}"
    )
    lines.append("\\label{tab:emp_kf49_protocols}")
    lines.append("\\setlength{\\tabcolsep}{3.8pt}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{@{}lccc@{}}")
    lines.append("\\toprule")
    lines.append("Discovery \\& Confirmatory Protocol & Promoted ($\\alpha = 0.05$) & Maximizing Rule & Minimum Reported $p$-Value \\\\")
    lines.append("\\midrule")
    for idx, pr in enumerate(emp["protocols"]):
        if idx in (3, 7):
            lines.append("\\midrule")
        lines.append(
            f"{pr['protocol']} & {pr['rejections']} / {emp['m_shortlist']} & "
            f"\\texttt{{{pr['lead_strategy']}}} & {pr['min_reported_p']:.4f} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}%")
    lines.append("}")
    lines.append("\\end{table}")
    lines.append("")

    # ---- TABLE 5: Candidate Diagnostics (Panel A) & Purge / Cost / Delay Robustness (Panel B) ----
    lines.append("\\begin{table}[!htbp]")
    lines.append("\\centering")
    lines.append("\\scriptsize")
    lines.append(
        "\\caption{Shortlisted Industry Rule Diagnostics (Panel~A: Top-$5$ Exploration HAC-$t$-Ranked Rules plus "
        "Strongest Holdout Rule, $B = 29{,}999$) and Empirical Robustness to Full $127$-Day Feature-Memory "
        "Purge, Double Turnover Costs ($4$~bps), and $+1$-Day Signal Execution Delay (Panel~B).}"
    )
    lines.append("\\label{tab:emp_kf49_top5}")
    lines.append("\\setlength{\\tabcolsep}{4.0pt}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{@{}clccccccc@{}}")
    lines.append("\\toprule")
    lines.append("\\multicolumn{9}{c}{Panel A: Individual Rule Exploration vs.\\ Embargoed Holdout Diagnostics ($g = 21$, $B = 29{,}999$)} \\\\")
    lines.append("\\midrule")
    lines.append(
        "Expl.\\ Rank & Rule & Expl.\\ SR & Expl.\\ $t_{\\mathrm{HAC}}$ & Holdout SR & "
        "Holdout $t_{\\mathrm{HAC}}$ & $p_{\\mathrm{HAC-Bonf}}$ & $p_{\\mathrm{Step-SPA}}$ & $p_{\\mathrm{SB-RW}}$ \\\\"
    )
    lines.append("\\midrule")
    for tr in emp["candidate_audit"]:
        lines.append(
            f"{tr['expl_rank']} & \\texttt{{{tr['strategy']}}} & {tr['tr_sharpe']:.4f} & {tr['tr_t_hac']:.4f} & "
            f"{tr['ho_sharpe']:.4f} & {tr['ho_t_hac']:.4f} & {tr['ho_p_bonf']:.4f} & "
            f"{tr['ho_p_spa']:.4f} & {tr['ho_p_sbrw']:.4f} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}%")
    lines.append("}")
    lines.append("\\vspace{4pt}")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{@{}lccccccc@{}}")
    lines.append("\\toprule")
    lines.append("\\multicolumn{8}{c}{Panel B: Sensitivity to Full $127$-Day Memory Purge, Double Costs, and $+1$-Day Execution Delay ($B = 29{,}999$)} \\\\")
    lines.append("\\midrule")
    lines.append(
        "Specification & Holdout Start & Days & Overlap & Mean Holdout SR & Max $t_{\\mathrm{HAC}}$ & "
        "Lead Rule & Min $p_{\\mathrm{SB-RW}}$ (Rej.) \\\\"
    )
    lines.append("\\midrule")
    for rb in emp["robustness_suite"]:
        lines.append(
            f"{rb['design']} & {rb['holdout_start']} & {rb['n_hold_days']} & "
            f"{rb['shortlist_overlap']} / {emp['m_shortlist']} & {rb['mean_ho_sharpe']:.4f} & "
            f"{rb['max_ho_t_hac']:.4f} & \\texttt{{{rb['lead_strategy']}}} & "
            f"{rb['min_sbrw_p']:.4f} ({rb['rejections']}) \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}%")
    lines.append("}")
    lines.append("\\end{table}")
    lines.append("")

    return "\n".join(lines)


def _fmt_coords(pairs: list[tuple[float, float]]) -> str:
    return " ".join(f"({x:.4g},{y:.4f})" for x, y in pairs)


def build_figures_tex(results: dict[str, Any]) -> str:
    """Render two multi-panel pgfplots vector figures directly from results_wp01.json."""
    s1 = results["simulation_1"]
    s2 = results["simulation_2"]

    phi70_s1 = [r for r in s1["search_grid"] if abs(r["phi"] - 0.70) < 1e-9]
    emp_pts = [(r["rounds_T"], r["emp_bias"]) for r in phi70_s1]
    iid_pts = [(r["rounds_T"], r["iid_plugin_bound"]) for r in phi70_s1]
    lrv_pts = [(r["rounds_T"], r["direct_lrv_rz_bound"]) for r in phi70_s1]
    blk_pts = [(r["rounds_T"], r["block_mixing_bound"]) for r in phi70_s1]

    e50 = next(r for r in s1["embargo_ablation"] if abs(r["phi"] - 0.50) < 1e-9)
    e80 = next(r for r in s1["embargo_ablation"] if abs(r["phi"] - 0.80) < 1e-9)
    g_vals = [0, 2, 5, 15, 30]
    g_keys = ["embargo_g0_fwer", "embargo_g2_fwer", "embargo_g5_fwer", "embargo_g15_fwer", "embargo_g30_fwer"]
    emb50_pts = [(g, e50[k]) for g, k in zip(g_vals, g_keys)]
    emb80_pts = [(g, e80[k]) for g, k in zip(g_vals, g_keys)]
    nom_g_pts = [(g, s1["nominal_alpha"]) for g in g_vals]

    pgrid = s2["persistence_grid"]
    p_iid = [(r["phi"], r["iid_boot_fwer"]) for r in pgrid]
    p_hac = [(r["phi"], r["hac_norm_fwer"]) for r in pgrid]
    p_cbb = [(r["phi"], r["cbb_rw_fwer"]) for r in pgrid]
    p_sbrw = [(r["phi"], r["sb_rw_fwer"]) for r in pgrid]
    p_eb = [(r["phi"], r["e_bonf_fwer"]) for r in pgrid]
    p_nom = [(r["phi"], s2["nominal_alpha"]) for r in pgrid]

    dcurve = s2["power_curve"]
    d_hac = [(r["lr_sharpe"], r["hac_norm_power"]) for r in dcurve]
    d_sbb = [(r["lr_sharpe"], r["sb_bonf_power"]) for r in dcurve]
    d_spa = [(r["lr_sharpe"], r["sb_step_spa_power"]) for r in dcurve]
    d_sbrw = [(r["lr_sharpe"], r["sb_rw_power"]) for r in dcurve]
    d_eb = [(r["lr_sharpe"], r["e_bonf_power"]) for r in dcurve]

    lines: list[str] = []
    lines.append("% Auto-generated by simulate_wp01.py -- DO NOT EDIT MANUALLY")
    lines.append("\\definecolor{tcink}{HTML}{111111}")
    lines.append("\\definecolor{tcgray}{HTML}{666666}")
    lines.append("\\definecolor{tcred}{HTML}{D52B1E}")
    lines.append("")

    # ---- FIGURE 1 ----
    lines.append("\\begin{figure}[!htbp]")
    lines.append("\\centering")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tikzpicture}")
    lines.append("\\begin{axis}[")
    lines.append("  name=plot1a,")
    lines.append("  width=0.47\\textwidth, height=5.3cm,")
    lines.append("  xlabel={Sequential Coordinate-Scan Rounds $T$},")
    lines.append("  ylabel={In-Sample Selection Bias / Bound},")
    lines.append("  title={\\textbf{(a)} Gaussian AR(1) Bias vs.\\ Bounds ($\\phi=0.70$)},")
    lines.append("  xmin=0, xmax=63, ymin=-0.05, ymax=2.85,")
    lines.append("  xtick={0,15,30,60},")
    lines.append("  tick label style={font=\\scriptsize}, label style={font=\\footnotesize}, title style={font=\\footnotesize},")
    lines.append("  grid=major, major grid style={draw=tcgray!25, thin},")
    lines.append("  legend style={at={(0.03,0.97)}, anchor=north west, font=\\scriptsize, draw=tcgray!50, fill=white, cells={anchor=west}}")
    lines.append("]")
    lines.append(f"\\addplot[color=tcink, line width=1.1pt, mark=square*, mark size=1.6pt] coordinates {{{_fmt_coords(blk_pts)}}};")
    lines.append("\\addlegendentry{Theorem~\\ref{thm:dependent_mi_bound} $B_{\\mathrm{blk}}$}")
    lines.append(f"\\addplot[color=tcink, dashed, line width=1.0pt, mark=diamond*, mark size=1.6pt] coordinates {{{_fmt_coords(lrv_pts)}}};")
    lines.append("\\addlegendentry{Direct LRV $B_{\\mathrm{LRV}}$}")
    lines.append(f"\\addplot[color=tcgray, dotted, line width=1.05pt, mark=triangle*, mark size=1.7pt] coordinates {{{_fmt_coords(iid_pts)}}};")
    lines.append("\\addlegendentry{Misspecified $B_{\\mathrm{iid}}$}")
    lines.append(f"\\addplot[color=tcred, line width=1.2pt, mark=*, mark size=1.8pt] coordinates {{{_fmt_coords(emp_pts)}}};")
    lines.append("\\addlegendentry{Realized Scan Bias}")
    lines.append("\\end{axis}")

    lines.append("\\begin{axis}[")
    lines.append("  at={(plot1a.east)}, anchor=west, xshift=1.75cm,")
    lines.append("  width=0.47\\textwidth, height=5.3cm,")
    lines.append("  xlabel={Temporal Embargo Gap $g$ (Periods)},")
    lines.append("  ylabel={Post-Search Null FWER},")
    lines.append("  title={\\textbf{(b)} Unified Post-Search FWER vs.\\ Embargo $g$},")
    lines.append("  xmin=0, xmax=31, ymin=0, ymax=0.22,")
    lines.append("  xtick={0,5,15,30},")
    lines.append("  ytick={0,0.05,0.10,0.15,0.20},")
    lines.append("  yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2},")
    lines.append("  tick label style={font=\\scriptsize}, label style={font=\\footnotesize}, title style={font=\\footnotesize},")
    lines.append("  grid=major, major grid style={draw=tcgray!25, thin},")
    lines.append("  legend style={at={(0.97,0.97)}, anchor=north east, font=\\scriptsize, draw=tcgray!50, fill=white, cells={anchor=west}}")
    lines.append("]")
    lines.append(f"\\addplot[color=tcgray, dashed, line width=1.1pt, mark=triangle*, mark size=1.8pt] coordinates {{{_fmt_coords(emb80_pts)}}};")
    lines.append("\\addlegendentry{SB-Romano--Wolf ($\\phi=0.80$)}")
    lines.append(f"\\addplot[color=tcred, line width=1.2pt, mark=*, mark size=1.8pt] coordinates {{{_fmt_coords(emb50_pts)}}};")
    lines.append("\\addlegendentry{SB-Romano--Wolf ($\\phi=0.50$)}")
    lines.append(f"\\addplot[color=tcink, thin, densely dashed] coordinates {{{_fmt_coords(nom_g_pts)}}};")
    lines.append("\\addlegendentry{Nominal $\\alpha=0.05$}")
    lines.append("\\end{axis}")
    lines.append("\\end{tikzpicture}%")
    lines.append("}")
    lines.append(
        "\\caption{In-Assumption Exploration Bias Bounds (Panel~a: Stationary Gaussian AR(1), "
        "$n_{\\mathrm{tr}} = 600$, $a_n = 25$, $\\neff = 12$, provable $I(S;W_T) \\le T\\log 3$, "
        "including explicit $\\Delta_{\\mathrm{mix}}$, $2{,}000$ replications) and Unified Post-Search "
        "Confirmatory FWER across Embargo Gaps $g$ (Panel~b: AR(1)-GARCH(1,1) Student-$t_6$, "
        "$n_{\\mathrm{tr}} = n_{\\mathrm{hold}} = 500$, $2{,}000$ replications).}"
    )
    lines.append("\\label{fig:sim1_search_embargo}")
    lines.append("\\end{figure}")
    lines.append("")

    # ---- FIGURE 2 ----
    lines.append("\\begin{figure}[!htbp]")
    lines.append("\\centering")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tikzpicture}")
    lines.append("\\begin{axis}[")
    lines.append("  name=plot2a,")
    lines.append("  width=0.47\\textwidth, height=5.3cm,")
    lines.append("  xlabel={AR(1) Serial Persistence $\\phi$},")
    lines.append("  ylabel={Global-Null Empirical FWER},")
    lines.append("  title={\\textbf{(a)} Null FWER vs.\\ Persistence ($M=2000, B=1199$)},")
    lines.append("  xmin=0.0, xmax=0.82, ymin=0.0, ymax=0.82,")
    lines.append("  xtick={0.0,0.2,0.5,0.8},")
    lines.append("  tick label style={font=\\scriptsize}, label style={font=\\footnotesize}, title style={font=\\footnotesize},")
    lines.append("  grid=major, major grid style={draw=tcgray!25, thin},")
    lines.append("  legend style={at={(0.03,0.97)}, anchor=north west, font=\\scriptsize, draw=tcgray!50, fill=white, cells={anchor=west}}")
    lines.append("]")
    lines.append(f"\\addplot[color=tcgray, dotted, line width=1.1pt, mark=triangle*, mark size=1.7pt] coordinates {{{_fmt_coords(p_iid)}}};")
    lines.append("\\addlegendentry{i.i.d.\\ Boot.\\ RW}")
    lines.append(f"\\addplot[color=tcink, dashdotted, line width=1.0pt, mark=diamond*, mark size=1.6pt] coordinates {{{_fmt_coords(p_hac)}}};")
    lines.append("\\addlegendentry{HAC-Normal Bonf.}")
    lines.append(f"\\addplot[color=tcgray, dashed, line width=1.0pt, mark=square*, mark size=1.5pt] coordinates {{{_fmt_coords(p_cbb)}}};")
    lines.append("\\addlegendentry{CBB Romano--Wolf}")
    lines.append(f"\\addplot[color=tcred, line width=1.25pt, mark=*, mark size=1.8pt] coordinates {{{_fmt_coords(p_sbrw)}}};")
    lines.append("\\addlegendentry{SB-Romano--Wolf}")
    lines.append(f"\\addplot[color=tcink, solid, line width=0.9pt, mark=o, mark size=1.5pt] coordinates {{{_fmt_coords(p_eb)}}};")
    lines.append("\\addlegendentry{Betting $e$-Process}")
    lines.append(f"\\addplot[color=tcink, thin, densely dashed] coordinates {{{_fmt_coords(p_nom)}}};")
    lines.append("\\end{axis}")

    lines.append("\\begin{axis}[")
    lines.append("  at={(plot2a.east)}, anchor=west, xshift=1.75cm,")
    lines.append("  width=0.47\\textwidth, height=5.3cm,")
    lines.append("  xlabel={Long-Run Annualized Sharpe Ratio},")
    lines.append("  ylabel={Average Detection Power},")
    lines.append("  title={\\textbf{(b)} Power vs.\\ Sharpe ($M=3000, B=2999$)},")
    lines.append("  xmin=0.75, xmax=2.40, ymin=0.0, ymax=1.05,")
    lines.append("  tick label style={font=\\scriptsize}, label style={font=\\footnotesize}, title style={font=\\footnotesize},")
    lines.append("  grid=major, major grid style={draw=tcgray!25, thin},")
    lines.append("  legend style={at={(0.03,0.97)}, anchor=north west, font=\\scriptsize, draw=tcgray!50, fill=white, cells={anchor=west}}")
    lines.append("]")
    lines.append(f"\\addplot[color=tcred, line width=1.25pt, mark=*, mark size=1.8pt] coordinates {{{_fmt_coords(d_sbrw)}}};")
    lines.append("\\addlegendentry{SB-Romano--Wolf}")
    lines.append(f"\\addplot[color=tcink, dashed, line width=1.05pt, mark=diamond*, mark size=1.6pt] coordinates {{{_fmt_coords(d_spa)}}};")
    lines.append("\\addlegendentry{SB-Step-SPA}")
    lines.append(f"\\addplot[color=tcink, dashdotted, line width=1.0pt, mark=square*, mark size=1.5pt] coordinates {{{_fmt_coords(d_hac)}}};")
    lines.append("\\addlegendentry{HAC-Normal Bonf.}")
    lines.append(f"\\addplot[color=tcgray, dotted, line width=1.05pt, mark=triangle*, mark size=1.7pt] coordinates {{{_fmt_coords(d_sbb)}}};")
    lines.append("\\addlegendentry{SB-Bonferroni}")
    lines.append(f"\\addplot[color=tcgray, solid, line width=0.95pt, mark=o, mark size=1.5pt] coordinates {{{_fmt_coords(d_eb)}}};")
    lines.append("\\addlegendentry{Betting $e$-Process}")
    lines.append("\\end{axis}")
    lines.append("\\end{tikzpicture}%")
    lines.append("}")
    lines.append(
        "\\caption{Confirmatory Global-Null FWER across Serial Persistence (Panel~a: $m = 30$, $n = 600$, "
        "$\\varrho_{\\mathrm{lat}} = 0.75$, $\\varrho_{\\varepsilon} = 0.6627$, $M = 2{,}000$, $B = 1{,}199$, "
        "illustrating martingale-difference validity of the bounded-score betting $e$-process at $\\phi = 0$ "
        "and serial-dependence inflation for $\\phi > 0$) and Detection Power across Annualized Long-Run "
        "Sharpe Ratios (Panel~b: $\\phi = 0.20$, uniformly evaluated at $M = 3{,}000$, $B = 2{,}999$).}"
    )
    lines.append("\\label{fig:sim2_diagnostics}")
    lines.append("\\end{figure}")
    lines.append("")

    return "\n".join(lines)


def main() -> int:
    results_path = HERE / "results_wp01.json"
    tables_path = HERE / "tables_wp01.tex"
    figures_path = HERE / "figures_wp01.tex"

    if "--render-tables-only" in sys.argv and results_path.is_file():
        results = json.loads(results_path.read_text(encoding="utf-8"))
        tables_path.write_text(build_tables_tex(results), encoding="utf-8")
        figures_path.write_text(build_figures_tex(results), encoding="utf-8")
        print(json.dumps({"status": "tables_and_figures_rendered"}))
        return 0

    t0 = time.perf_counter()
    proof_report = verify_proofs_wp01.run_all_verifications()
    if not proof_report["all_passed"]:
        raise RuntimeError("Symbolic SymPy checks failed.")

    # Cap max_workers = 6 so concurrent research tasks share 18 host cores cleanly
    max_workers = min(6, max(1, (os.cpu_count() or 4) - 2))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        sim1 = run_simulation_1(executor, n_workers=max_workers)
        sim2 = run_simulation_2(executor, n_workers=max_workers)

    emp = run_ken_french_empirical(seed=20260501)
    runtime_sec = round(time.perf_counter() - t0, 3)

    results: dict[str, Any] = {
        "paper_id": "TC-WP-2026-01",
        "software_version": "2.2.0",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "sympy_version": proof_report["sympy_version"],
        "platform_version": f"{platform.system()}-{platform.machine()}",
        "blas_threads_per_worker": 1,
        "cpu_workers_used": max_workers,
        "seed_simulation_1": 20261100,
        "seed_simulation_2": 20262100,
        "seed_empirical_kf49": 20260501,
        "total_runtime_seconds": runtime_sec,
        "symbolic_checks_verified": True,
        "sympy_version_report": proof_report,
        "simulation_1": sim1,
        "simulation_2": sim2,
        "empirical_kf49": emp,
    }

    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    tables_path.write_text(build_tables_tex(results), encoding="utf-8")
    figures_path.write_text(build_figures_tex(results), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "ok",
                "total_runtime_seconds": runtime_sec,
                "sim2_sb_rw_null_fwer": round(sim2["global_null"]["sb_romano_wolf"]["fwer"], 4),
                "sim2_sb_rw_power": round(sim2["sparse_alternative"]["sb_romano_wolf"]["power"], 4),
                "sim2_sb_rw_size_matched_power": round(sim2["sparse_alternative"]["sb_romano_wolf"]["size_matched_power"], 4),
                "sim2_hac_norm_size_matched_power": round(sim2["sparse_alternative"]["hac_normal_bonf"]["size_matched_power"], 4),
                "sim2_mixed_step_spa_power": round(sim2["mixed_negative_alternative"]["sb_step_spa"]["power"], 4),
                "sim2_mixed_sb_rw_power": round(sim2["mixed_negative_alternative"]["sb_romano_wolf"]["power"], 4),
                "sim2_betting_e_phi0_fwer": round(sim2["persistence_grid"][0]["e_bonf_fwer"], 4),
                "sim2_betting_e_phi50_fwer": round(sim2["persistence_grid"][2]["e_bonf_fwer"], 4),
                "kf49_sb_rw_min_p_B29999": round(emp["protocols"][-1]["min_reported_p"], 4),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
