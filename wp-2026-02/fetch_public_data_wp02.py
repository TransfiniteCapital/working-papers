#!/usr/bin/env python3
"""Fetch and align public daily financial datasets (2000-01-03 to 2024-12-31) for TC-WP-2026-02.

Sources (100% public archival endpoints):
  1. CBOE Daily VIX Index History:
     https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv
  2. Fama-French Daily 5 Factors (2x3):
     https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip
  3. Kenneth R. French 49 Industry Portfolios (Daily Value-Weighted Returns, all 49 industries):
     https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip

Writes:
  - data/public_daily_2000_2024.csv
  - data/manifest_wp02.json (with raw & processed SHA-256 hashes and frozen sample specification)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
CSV_OUT = DATA_DIR / "public_daily_2000_2024.csv"
MANIFEST_OUT = DATA_DIR / "manifest_wp02.json"

URL_VIX = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
URL_FF5 = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
URL_KF49 = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip"

START_DATE = "2000-01-03"
END_DATE = "2024-12-31"


def fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "TransfiniteCapitalResearch-Reproducibility/2.0"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        return resp.read()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def parse_vix_csv(raw: bytes) -> dict[str, float]:
    """Return mapping YYYY-MM-DD -> VIX close."""
    text = raw.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    out: dict[str, float] = {}
    for row in reader:
        dt_raw = (row.get("DATE") or "").strip()
        close_raw = (row.get("CLOSE") or "").strip()
        if not dt_raw or not close_raw:
            continue
        try:
            dt = datetime.strptime(dt_raw, "%m/%d/%Y").strftime("%Y-%m-%d")
            val = float(close_raw)
        except ValueError:
            continue
        if START_DATE <= dt <= END_DATE and val > 0.0 and math.isfinite(val):
            out[dt] = val
    return out


def extract_first_csv_from_zip(raw_zip: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            csv_names = zf.namelist()
        return zf.read(csv_names[0]).decode("latin-1", errors="replace")


def parse_ff5_daily(raw_zip: bytes) -> dict[str, dict[str, float]]:
    """Parse Fama-French 5-factor daily file (in percent returns)."""
    text = extract_first_csv_from_zip(raw_zip)
    lines = text.splitlines()
    header_cols: list[str] = []
    out: dict[str, dict[str, float]] = {}
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 7 and parts[1] == "Mkt-RF":
            header_cols = parts[1:7]
            continue
        if not header_cols or len(parts) < 7:
            continue
        d_tok = parts[0]
        if len(d_tok) == 8 and d_tok.isdigit():
            dt = f"{d_tok[:4]}-{d_tok[4:6]}-{d_tok[6:8]}"
            if START_DATE <= dt <= END_DATE:
                try:
                    vals = {col: float(parts[i + 1]) for i, col in enumerate(header_cols)}
                except ValueError:
                    continue
                if all(math.isfinite(v) and v > -90.0 for v in vals.values()):
                    out[dt] = vals
    return out


def parse_kf49_value_weighted(raw_zip: bytes) -> tuple[list[str], dict[str, dict[str, float]]]:
    """Parse ONLY the first (Average Value Weighted Returns -- Daily) table of 49_Industry_Portfolios_Daily."""
    text = extract_first_csv_from_zip(raw_zip)
    lines = text.splitlines()
    ind_cols: list[str] = []
    in_first_table = False
    out: dict[str, dict[str, float]] = {}

    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if not in_first_table:
            if len(parts) == 50 and parts[1] == "Agric":
                ind_cols = parts[1:]
                in_first_table = True
            continue

        d_tok = parts[0] if parts else ""
        if not (len(d_tok) == 8 and d_tok.isdigit()):
            if out:
                break
            continue

        if len(parts) < len(ind_cols) + 1:
            continue
        dt = f"{d_tok[:4]}-{d_tok[4:6]}-{d_tok[6:8]}"
        if START_DATE <= dt <= END_DATE:
            row_map: dict[str, float] = {}
            valid = True
            for i, col in enumerate(ind_cols):
                try:
                    val = float(parts[i + 1])
                except ValueError:
                    valid = False
                    break
                if not math.isfinite(val) or val <= -99.0:
                    valid = False
                    break
                row_map[col] = val
            if valid and len(row_map) == len(ind_cols):
                out[dt] = row_map
    return ind_cols, out


def verify_existing_dataset() -> int:
    """Verify existing data/public_daily_2000_2024.csv against data/manifest_wp02.json offline."""
    if not MANIFEST_OUT.is_file():
        raise RuntimeError(f"Missing manifest: {MANIFEST_OUT.name}")
    if not CSV_OUT.is_file():
        raise RuntimeError(f"Missing aligned CSV: {CSV_OUT.name}")
    manifest = json.loads(MANIFEST_OUT.read_text(encoding="utf-8"))
    expected = manifest.get("aligned_output", {})
    raw_bytes = CSV_OUT.read_bytes()
    actual_sha = sha256_bytes(raw_bytes)
    actual_len = len(raw_bytes)
    if actual_sha != expected.get("sha256") or actual_len != int(expected.get("bytes", -1)):
        raise RuntimeError(
            f"SHA-256/byte mismatch on {CSV_OUT.name}: actual=({actual_len}, {actual_sha}) "
            f"vs manifest=({expected.get('bytes')}, {expected.get('sha256')})"
        )
    print(
        f"Verified {CSV_OUT.name} against {MANIFEST_OUT.name}: "
        f"{manifest.get('aligned_trading_days')} days, {actual_len} bytes, sha256={actual_sha}."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch or verify public daily dataset for TC-WP-2026-02.")
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="Verify existing data/public_daily_2000_2024.csv against data/manifest_wp02.json without downloading.",
    )
    args = parser.parse_args()
    if args.verify_existing:
        return verify_existing_dataset()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    raw_vix = fetch_bytes(URL_VIX)
    raw_ff5 = fetch_bytes(URL_FF5)
    raw_kf49 = fetch_bytes(URL_KF49)

    vix_map = parse_vix_csv(raw_vix)
    ff5_map = parse_ff5_daily(raw_ff5)
    ind_cols, kf49_map = parse_kf49_value_weighted(raw_kf49)

    common_dates = sorted(set(vix_map.keys()) & set(ff5_map.keys()) & set(kf49_map.keys()))
    if len(common_dates) < 6000 or len(ind_cols) != 49:
        raise RuntimeError(f"Unexpected alignment: days={len(common_dates)}, industries={len(ind_cols)}")

    ff_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    out_cols = ["date", "VIX", "log_VIX"] + ff_cols + ind_cols

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(out_cols)
    for dt in common_dates:
        vix_val = vix_map[dt]
        ff_row = ff5_map[dt]
        kf_row = kf49_map[dt]
        row_out = (
            [dt, f"{vix_val:.4f}", f"{math.log(vix_val):.6f}"]
            + [f"{ff_row[c]:.4f}" for c in ff_cols]
            + [f"{kf_row[c]:.4f}" for c in ind_cols]
        )
        writer.writerow(row_out)

    csv_bytes = buf.getvalue().encode("utf-8")
    CSV_OUT.write_bytes(csv_bytes)

    manifest = {
        "paper_id": "TC-WP-2026-02",
        "dataset_version": "2.0.0",
        "retrieved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sample_window": {"start_date": common_dates[0], "end_date": common_dates[-1]},
        "aligned_trading_days": len(common_dates),
        "industry_count": len(ind_cols),
        "directed_industry_pairs": len(ind_cols) * (len(ind_cols) - 1),
        "missing_value_policy": "Strict inner join on trading dates with finite VIX > 0 and all 49 value-weighted daily industry returns > -99.0.",
        "weighting_convention": "Value-weighted daily portfolio returns (first table of 49_Industry_Portfolios_Daily.csv).",
        "return_units": "Percent daily return; log_VIX is natural logarithm of CBOE VIX daily closing index.",
        "industries": ind_cols,
        "sources": {
            "cboe_vix_daily": {
                "url": URL_VIX,
                "raw_bytes": len(raw_vix),
                "raw_sha256": sha256_bytes(raw_vix),
                "parsed_days_in_window": len(vix_map),
            },
            "fama_french_5_factors_daily": {
                "url": URL_FF5,
                "raw_bytes": len(raw_ff5),
                "raw_sha256": sha256_bytes(raw_ff5),
                "parsed_days_in_window": len(ff5_map),
            },
            "ken_french_49_industries_daily_vw": {
                "url": URL_KF49,
                "raw_bytes": len(raw_kf49),
                "raw_sha256": sha256_bytes(raw_kf49),
                "parsed_days_in_window": len(kf49_map),
            },
        },
        "aligned_output": {
            "relative_path": "data/public_daily_2000_2024.csv",
            "bytes": len(csv_bytes),
            "sha256": sha256_bytes(csv_bytes),
            "columns": out_cols,
        },
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Aligned {len(common_dates)} trading days across all {len(ind_cols)} industries ({common_dates[0]} to {common_dates[-1]}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
