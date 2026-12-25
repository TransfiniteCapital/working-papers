# TC-WP-2026-03: Finite-Sample Risk Bounds for Robust Maronna–Tyler Spectral Shrinkage under Heavy-Tailed Elliptical Innovations and Serial Dependence

**Author:** Transfinite Capital Research (`contact@transfinitecapital.com`, `https://transfinitecapital.com`)  
**Series:** Transfinite Capital Working Paper Series, No. TC-WP-2026-03 (Version 2.1.0, December 2026)  
**JEL Classification:** C13, C55, C58, G11  
**MSC 2020 Classification:** 62H12, 62F35, 62M10, 91G10  
**License:** CC-BY-4.0

## Overview

This directory contains the reproducible research monograph archive for Working Paper **TC-WP-2026-03 (v2.1.0)**. The package includes symbolic and exact-rational verification (`SymPy`), deterministic `PCG64`-seeded Monte Carlo benchmarks and singular shrinkage-floor ablations across $p/n \in [0.08, 1.50]$, a 24-year rolling out-of-sample Global Minimum-Variance (GMV) empirical study on Kenneth R. French 49 Industry Portfolios ($p = 49$) and 95 complete Size $\times$ Book-to-Market Portfolios ($p = 95$) (`2001-01` to `2024-12`, using leak-free fold-training centering inside cross-validation and multiplicity-adjusted circular block-bootstrap inference), programmatically generated `booktabs` tables and `pgfplots` vector figures, a 44-entry canonical BibTeX database, and the standalone LaTeX monograph manuscript.

### Contents

- `TC-WP-2026-03.tex` — Complete LaTeX monograph source (Unified Series `10pt, letterpaper` layout, author–year `natbib` citations compiled against `references_wp03.bib`, Proposition-by-Proposition literature novelty table, radial-ambiguity and estimated-origin theoretical qualifications, Section 6 rolling out-of-sample empirical study, Appendix A technical proofs, and Appendix B verification scope matrix; directly inputs `tables_wp03.tex` and `figures_wp03.tex`).
- `TC-WP-2026-03.pdf` — Compiled working paper monograph PDF.
- `references_wp03.bib` — Verified 44-entry canonical BibTeX database.
- `verify_proofs_wp03.py` — Symbolic (`SymPy 1.14.0`) and exact-rational/numerical verification suite (6 suites `S1`–`S6`, 104 fail-closed runtime checks active under `python -O`; documented item-by-item in Appendix B).
- `simulate_wp03.py` — Deterministic `PCG64` Monte Carlo and rolling empirical evaluation engine (`master_seed = 202603`, `max_workers = 6` with single-thread BLAS guard, real Cholesky forward-triangular solver on unit-normalized observations with $10^{-10}$ relative Frobenius residual tolerance, and leak-free fold-training centering in empirical 5-fold CV).
- `fetch_public_data_wp03.py` — Reproducible downloader and offline SHA-256 verifier for the Kenneth R. French daily public datasets referenced by `data/manifest_wp03.json`.
- `data/manifest_wp03.json` — Provenance URLs, hygiene rules, date spans, and SHA-256 digests for the public empirical panels. *(Note: Raw Kenneth R. French CSV files are not redistributed in external release archives; run `python fetch_public_data_wp03.py` to download and verify exact SHA-256 digests against `data/manifest_wp03.json`.)*
- `results_wp03.json` — Machine-readable output containing full unrounded floating-point metrics, paired Monte Carlo standard errors, solver convergence diagnostics, and raw plus Benjamini–Hochberg / Bonferroni multiplicity-adjusted block-bootstrap $p$-values backing 100% of numeric entries in `tables_wp03.tex` and `figures_wp03.tex`.
- `tables_wp03.tex` — Auto-generated LaTeX `booktabs` tables (Tables 2–7).
- `figures_wp03.tex` — Auto-generated multi-panel `pgfplots` vector figures (Figures 1–3).
- `submission_metadata.json` — Structured archival metadata (`version: "2.1.0"`, SSRN / arXiv / Zenodo ready).

## Exact Reproduction

From this directory (`research/papers/wp-2026-03`):

```bash
# 0. Fetch (or verify local staged) public Ken French datasets against SHA-256 manifest
python fetch_public_data_wp03.py

# 1. Run symbolic and exact-rational verification suite (6 suites, 104 fail-closed checks)
python -O verify_proofs_wp03.py

# 2. Run deterministic PCG64 Monte Carlo & rolling empirical suite (max_workers = 6)
python -B simulate_wp03.py

# 3. Compile monograph manuscript + BibTeX bibliography to PDF via Tectonic
../../../work/tools/tectonic/tectonic.exe TC-WP-2026-03.tex
```
