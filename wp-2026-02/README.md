# TC-WP-2026-02 (v2.1): Confounded Lead-Lag Identification under Latent Markov Regime Switching: Minimax Risk Bounds and Regime-Invariant Projections

**Author:** Transfinite Capital Research (`contact@transfinitecapital.com`, `https://transfinitecapital.com`)  
**Series:** Transfinite Capital Working Paper Series, No. TC-WP-2026-02, Version 2.1 (December 2026)  
**JEL Classification:** C14, C32, C58  
**MSC 2020 Classification:** 62M10, 62C20, 60J10, 62P20  
**License:** CC-BY-4.0

## Overview

This directory contains the complete reproducible research archive for Working Paper **TC-WP-2026-02 (v2.1)**, separating:
1. **Strict-Exogeneity Regime-Switching Identification (Sections 2–4 & 6):** Analytical spectral confounding formulas, submodel vs. fixed-contrast complete-data two-point risk bounds, single-window signed-MOSUM Regressor-Conditioned Regime-Invariant Projection (`RIP-MOSUM`, `RIP-WLS`, conditional split-environment Wald invariance test), and 10-estimator seeded Monte Carlo benchmarks (`M = 1500` paired replications).
2. **Predetermined Persistent Regressors & Shared-Drift Sensitivity Polytopes (Section 5):** Exact upper-triangular score-timing characterization, pathwise within-segment Stambaugh/Nickell bias decomposition with missed shifts, sharp date-indexed shared-drift sensitivity polytopes across candidate segmentations (comparing conservative range-restricted Gaussian confidence ellipsoids against Cox and Shi 2023 active-rank calibration), and Hjalmarsson (2006) retrospective one-sided backward/forward score orthogonalization.
3. **25-Year Financial Empirical Forensic Audit (Section 7):** Daily empirical investigation (`2000-01-03` to `2024-12-31`, 6,289 aligned trading days across CBOE VIX, Fama–French 5 Factors, and all 49 value-weighted Kenneth French Industry Portfolios) demonstrating that apparent `t > 7` next-day within-segment slopes of cyclical-minus-defensive industry spreads (`Banks - Util`) on lagged `log VIX` are predominantly a finite-sample within-segment Stambaugh bias artifact (`98.59%` to `99.50%` uncentered squared-slope alignment across all 49 French industries) rather than an unmasked tradable cyclical rebound, alongside volatility-conditioned regime excision across all `49 x 48 = 2352` directed cross-industry return pairs.

### Data Licensing and Non-Redistribution Note

In accordance with source redistribution conventions, raw upstream Kenneth R. French Data Library and Cboe Exchange CSV archives are **not** redistributed in external submission bundles; execute `python fetch_public_data_wp02.py` to download and align the public series directly from their official archival endpoints and verify raw and aligned SHA-256 checksums against `data/manifest_wp02.json`.

### Contents

- `TC-WP-2026-02.tex` — Complete LaTeX manuscript (uses `\bibliography{references_wp02}` and inputs `macros_wp02.tex`, `tables_wp02.tex`, `figures_wp02.tex`, and `empirical_wp02.tex`).
- `TC-WP-2026-02.pdf` — Compiled working paper PDF (v2.1).
- `references_wp02.bib` — Canonical BibTeX bibliography (56 verified peer-reviewed and working-paper references).
- `fetch_public_data_wp02.py` — Downloads and inner-joins official CBOE VIX history, Fama–French 5 daily factors, and all 49 Kenneth French value-weighted daily industry portfolios (`2000-01-03` to `2024-12-31`), writing `data/public_daily_2000_2024.csv` and `data/manifest_wp02.json`.
- `simulate_wp02.py` — Deterministic seeded Monte Carlo and empirical forensic estimation suite (`seed = 202602`, sign-randomization `seed = 20260221`, `M = 1500` primary Monte Carlo replications, `B = 1000` sign randomizations), writing full unrounded metrics to `results_wp02.json` and generating `tables_wp02.tex`, `figures_wp02.tex`, `empirical_wp02.tex`, and `macros_wp02.tex`.
- `verify_proofs_wp02.py` — Computer-algebra (`SymPy 1.14.0`) and exact-rational (`fractions.Fraction`) consistency checks across all 5 suites documented in Appendix B Table 8 (`python -O verify_proofs_wp02.py`).
- `results_wp02.json` — Full-precision machine-readable output from `simulate_wp02.py` (v2.1.0).
- `tables_wp02.tex`, `empirical_wp02.tex`, `figures_wp02.tex`, `macros_wp02.tex` — Auto-generated LaTeX artifacts rendered directly from `results_wp02.json`.
- `submission_metadata.json` — Structured archival metadata (v2.1.0, CC-BY-4.0).

## Exact Reproduction

From this directory (`research/papers/wp-2026-02`):

```bash
# 1. Fetch and verify frozen 2000-2024 public daily dataset against data/manifest_wp02.json
python -B fetch_public_data_wp02.py

# 2. Run all 5 SymPy + exact-rational proof consistency suites (fail-closed under -O)
python -B -O verify_proofs_wp02.py

# 3. Run Monte Carlo benchmarks + empirical forensic audit -> results_wp02.json + 4 TeX files
python -B simulate_wp02.py

# 4. Compile manuscript + BibTeX bibliography to PDF via Tectonic
../../../work/tools/tectonic/tectonic.exe TC-WP-2026-02.tex
```
