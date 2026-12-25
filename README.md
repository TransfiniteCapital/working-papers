# Transfinite Capital Research — Working Papers & Replication Archives

Institutional working paper series published by **Transfinite Capital Research** ([https://transfinitecapital.com/research](https://transfinitecapital.com/research), `contact@transfinitecapital.com`).

## Working Papers

| Report ID | Title | Directory | Landing Page, PDF & Zenodo DOI |
|---|---|---|---|
| **TC-WP-2026-01** (v2.2) | *Familywise Error Control After Adaptive Strategy Search in Dependent, Conditionally Heteroskedastic Time Series* | [`wp-2026-01/`](wp-2026-01/) | [Abstract](https://transfinitecapital.com/papers/tc-wp-2026-01) · [PDF](https://transfinitecapital.com/papers/TC-WP-2026-01.pdf) · [DOI](https://doi.org/10.5281/zenodo.25636227) |
| **TC-WP-2026-02** (v2.1) | *Confounded Lead-Lag Identification under Latent Markov Regime Switching: Minimax Risk Bounds and Regime-Invariant Projections* | [`wp-2026-02/`](wp-2026-02/) | [Abstract](https://transfinitecapital.com/papers/tc-wp-2026-02) · [PDF](https://transfinitecapital.com/papers/TC-WP-2026-02.pdf) · [DOI](https://doi.org/10.5281/zenodo.25636233) |
| **TC-WP-2026-03** (v2.1) | *Finite-Sample Risk Bounds for Robust Maronna-Tyler Spectral Shrinkage under Heavy-Tailed Elliptical Innovations and Serial Dependence* | [`wp-2026-03/`](wp-2026-03/) | [Abstract](https://transfinitecapital.com/papers/tc-wp-2026-03) · [PDF](https://transfinitecapital.com/papers/TC-WP-2026-03.pdf) · [DOI](https://doi.org/10.5281/zenodo.25636242) |

## Reproducibility & Verification

Each working paper folder contains:
- Complete LaTeX source (`TC-WP-2026-0X.tex`), auto-generated LaTeX tables/figures, canonical BibTeX database (`references_wp0X.bib`), and compiled PDF;
- Fail-closed symbolic and exact-rational verification suite (`verify_proofs_wp0X.py`, executable under `python -O`);
- Deterministic seeded Monte Carlo and public empirical data replication scripts (`simulate_wp0X.py`, public Kenneth R. French / Cboe VIX fetchers, SHA-256 data manifests, and archived `results_wp0X.json`).

## Public Empirical Data Acquisition

To comply with Kenneth R. French Data Library and Cboe Global Markets non-redistribution terms, raw third-party `.csv` and `.zip` dataset files are intentionally excluded from this repository and from all site replication archives. Each paper ships a deterministic fetcher script and SHA-256 manifest under `wp-2026-0X/data/*manifest*.json` so researchers can fetch and cryptographically verify the exact empirical datasets locally:

```bash
python wp-2026-01/fetch_ken_french_49.py
python wp-2026-02/fetch_public_data_wp02.py
python wp-2026-03/fetch_public_data_wp03.py
```

Run all fail-closed symbolic verification suites locally:

```bash
python -O wp-2026-01/verify_proofs_wp01.py
python -O wp-2026-02/verify_proofs_wp02.py
python -O wp-2026-03/verify_proofs_wp03.py
```

## Research & Verification Disclosure

Working papers and companion software released by **Transfinite Capital Research** are institutional technical reports produced with AI-assisted mathematical drafting, symbolic verification, and code synthesis. Every theorem, proof, Monte Carlo experiment, and empirical replication is verified through deterministic simulation scripts, computer-algebra and numerical checks, and independent technical review; complete source code and replication archives are published alongside each manuscript.

## License

Manuscripts and documentation are licensed under **CC-BY-4.0**; replication scripts are dual-licensed under **MIT OR Apache-2.0**.
