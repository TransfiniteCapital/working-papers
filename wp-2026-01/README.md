# TC-WP-2026-01: Familywise Error Control After Adaptive Strategy Search in Dependent, Conditionally Heteroskedastic Time Series

**Author:** Transfinite Capital Research (`contact@transfinitecapital.com` · <https://transfinitecapital.com>)  
**Series:** Transfinite Capital Working Paper Series · `TC-WP-2026-01` (Version 2.2.0, December 2026)  
**JEL Classification:** C12, C15, C44, C58  
**MSC 2020 Classification:** 62M10, 62G09, 62J15, 94A17  
**License:** CC-BY-4.0  
**Companion Software:** [`stationary-stepdown`](https://github.com/TransfiniteCapital/stationary-stepdown)

---

## Overview

This directory contains the complete LaTeX manuscript source, canonical BibTeX database, symbolic and finite-grid computer-algebra sanity-check suite, fail-closed public dataset fetcher, and fixed-seed Monte Carlo and empirical reproduction scripts for **TC-WP-2026-01 (v2.2)**.

The paper analyzes an explicit exploration-embargo-confirmation protocol $(S_{\mathrm{tr}}, g, S_{\mathrm{hold}})$ for strictly stationary $\beta$-mixing time series:

1. **Exploration Bounds, Prefix-Optimism Sharpness & Embargoed Holdout Generalization under $\beta$-Mixing:** Interleaved block disintegration combined with a chain-rule parity mutual-information inequality recovers the exact even-sample i.i.d. sub-Gaussian constant at serial independence ($\beta(1) = 0$) without a $\sqrt{2}$ parity gap, contrasts misspecified i.i.d.-variance plug-in bounds against justified full-sample sub-Gaussian bounds and non-Gaussian sub-Gamma block bounds, proves a constructive linear-in-$T$ sample-complexity lower bound for unregularized sign-alignment search alongside simultaneously sharp signed-weight prefix-optimism and second-moment bounds with an exact $(T - 1):1$ information-timing ratio (contrasting non-tagged high-dimensional direction constructions against scalar sign-reuse and history-erased transcripts), and separates incomplete holdout remainders before Strassen-Berbee total-variation coupling across embargo gap $g \ge 1$.
2. **Stationary-Bootstrap Stepdown, Self-Contained Bootstrap HAC Consistency & Post-Search FWER:** Finite-sample circular stationary-bootstrap centering unbiasedness versus an exact non-circular moving-block boundary-deficit identity; a self-contained four-step proof of uniform bootstrap Bartlett HAC consistency via fourth-order cumulant summability and random-geometric-run fourth moments; fixed-subset strong asymptotic FWER validity (for both fixed $B$ and $B_n \to \infty$ via conditional DKW); an end-to-end finite-library post-search FWER inequality up to $+\beta(g + 1)$; and a sufficient subset- and transcript-count FWER correction under reusable holdout selection.
3. **In-Assumption & Heavy-Tailed Monte Carlo Benchmarks + Retrospective Public Empirical Study:**
   - *Simulation 1:* Exact in-assumption validation of Theorem 3.2 (including provable $T\log 3$ sequential coordinate-scan entropy, uniform $\chi_{t+1}$ $L_p$ block envelopes, and explicit Gaussian Markov $\beta$-mixing remainders $\Delta_{\mathrm{mix}}$) on stationary Gaussian AR(1) series (Panel A), paired with an unified exploration-to-confirmation embargo and matched reusable-holdout evaluation on polynomial-tailed AR(1)-GARCH(1,1) Student-$t_6$ series (Panel B).
   - *Simulation 2:* Multi-panel confirmatory benchmark ($B = 2{,}999$, $M = 3{,}000$ outer trials) evaluating global-null FWER with exact Clopper-Pearson 95% confidence intervals, boundary-null and mixed negative-drift nuisance-null alternatives, nominal and size-matched 5% detection power with paired Monte Carlo standard errors, bounded-score predictable linear betting $e$-processes (contrasting martingale-difference validity at $\phi = 0$ against positive-persistence breakdown), latent vs. realized Student-$t_6$ correlations ($\frac{9\pi}{32}\varrho_{\mathrm{lat}}$), and persistence/tuning breakdown grids.
   - *Section 5 Empirical Study:* Retrospective post-search audit of $M_{\mathrm{pool}} = 196$ strictly causal daily industry timing rules (exact integer basis-point rolling sums, cash entry at holdout start, $B = 29{,}999$ confirmatory resamples) on the Kenneth R. French 49 Industry Portfolios Daily dataset (`2000-01-03` to `2024-12-31`, `6,289` trading days, December 2026 vintage), including $g = 127$-day full-memory purge, $4$ bps double turnover cost, and $+1$-day execution-delay sensitivity checks.

---

## Directory Contents

- `TC-WP-2026-01.tex` — Manuscript LaTeX source (`natbib` author-year citations via `\bibliography{references_wp01}`).
- `references_wp01.bib` — Canonical BibTeX bibliography database (50 verified references).
- `verify_proofs_wp01.py` — Ten symbolic and finite-grid computer-algebra sanity checks in `SymPy` (fail-closed under `python -O`).
- `fetch_ken_french_49.py` — Downloader and fail-closed schema/SHA-256 validator for `49_Industry_Portfolios_Daily_CSV.zip`, writing `data/kf49_daily_2000_2024.csv` and verifying against `data/kf49_manifest.json`.
- `data/kf49_manifest.json` — Pinned SHA-256 lineage manifest for the Kenneth R. French 49 Industry Portfolios Daily dataset (raw Kenneth French CSV data is not redistributed in public replication archives; run `python fetch_ken_french_49.py` to fetch and verify the SHA-256 digest against `data/kf49_manifest.json`).
- `simulate_wp01.py` — Fixed-seed multi-core (`max_workers=6`, single-threaded BLAS) driver generating `results_wp01.json`, `tables_wp01.tex`, and `figures_wp01.tex`.
- `results_wp01.json` — Machine-readable output metrics, raw counts, paired standard errors, verification report, and runtime environment metadata.
- `tables_wp01.tex` — Auto-generated LaTeX tables input directly into `TC-WP-2026-01.tex`.
- `figures_wp01.tex` — Auto-generated two-panel `pgfplots` vector figures input directly into `TC-WP-2026-01.tex`.
- `TC-WP-2026-01.pdf` — Compiled working paper PDF.
- `submission_metadata.json` — Machine-readable publication metadata (Version 2.2.0).

---

## Public Data Policy & Exact Reproduction Instructions

Raw third-party Kenneth R. French Data Library CSV files are **not** redistributed in public replication packages. Run `python fetch_ken_french_49.py` first to download `49_Industry_Portfolios_Daily_CSV.zip` directly from the official Kenneth R. French Data Library, write `data/kf49_daily_2000_2024.csv`, and verify its fail-closed schema and SHA-256 digest (`7af4f39292f87a483da5a6ab4f0ec8570e03452a93c1aa0ffbb0a0a3d5558909`) against `data/kf49_manifest.json`.

```bash
# 1. Fetch and verify the Kenneth R. French 49 Industry Portfolios Daily dataset against data/kf49_manifest.json
python fetch_ken_french_49.py
python fetch_ken_french_49.py --verify-existing

# 2. Execute all ten symbolic & finite-grid computer-algebra sanity checks (fail-closed under -O)
python -O verify_proofs_wp01.py

# 3. Run Monte Carlo simulations and empirical evaluation (writes results_wp01.json, tables_wp01.tex, figures_wp01.tex)
python simulate_wp01.py

# 4. Compile TC-WP-2026-01.pdf (runs BibTeX automatically under tectonic)
tectonic TC-WP-2026-01.tex
```
