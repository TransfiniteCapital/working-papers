#!/usr/bin/env python3
"""Download and validate Kenneth R. French daily public datasets for TC-WP-2026-03.

Sources:
  1. https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip
  2. https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/100_Portfolios_10x10_Daily_CSV.zip

Outputs (under ./data/):
  - kf49_daily_2000_2024.csv  : Value-weighted daily returns (percent) for 49 industries.
  - kf100_daily_2000_2024.csv : Value-weighted daily returns (percent) for 100 Size x B/M
                                portfolios (retaining the complete fixed non-missing panel).
  - manifest_wp03.json        : Provenance metadata, SHA-256 digests, date spans, and asset lists.

Idempotent: if --verify-only is passed (or existing manifest + CSVs match SHA-256 offline),
verifies local integrity without requiring network access.

Author: Transfinite Capital Research <contact@transfinitecapital.com>
License: CC-BY-4.0
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
MANIFEST_PATH = DATA_DIR / "manifest_wp03.json"

KF49_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "49_Industry_Portfolios_Daily_CSV.zip"
)
KF100_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "100_Portfolios_10x10_Daily_CSV.zip"
)

START_DATE = 20000101
END_DATE = 20241231


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest().lower()


def download_zip(url: str) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "TransfiniteCapitalResearch-Repro/2.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def parse_first_vw_daily_table(
    zip_bytes: bytes,
    expected_cols: int,
) -> tuple[list[str], list[list[str]], dict[str, Any]]:
    """Parse the first table (Average Value Weighted Returns -- Daily) from a Ken French CSV zip."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise RuntimeError("No CSV file inside downloaded archive.")
        raw_text = zf.read(csv_names[0]).decode("latin-1", errors="replace")

    header_cols: list[str] | None = None
    raw_rows: list[tuple[str, list[float]]] = []

    reader = csv.reader(io.StringIO(raw_text))
    for row in reader:
        if not row:
            if header_cols is not None and raw_rows:
                break
            continue

        first = row[0].strip()
        if header_cols is None:
            stripped = [c.strip() for c in row]
            if len(stripped) >= expected_cols + 1 and stripped[0] == "" and stripped[1] != "":
                header_cols = stripped[1 : expected_cols + 1]
            continue

        if len(first) == 8 and first.isdigit():
            dt_int = int(first)
            if START_DATE <= dt_int <= END_DATE:
                vals = [c.strip() for c in row[1 : expected_cols + 1]]
                if len(vals) != expected_cols:
                    continue
                iso_dt = f"{first[0:4]}-{first[4:6]}-{first[6:8]}"
                raw_rows.append((iso_dt, [float(v) for v in vals]))
        elif raw_rows:
            break

    if header_cols is None or not raw_rows:
        raise RuntimeError(f"Failed to parse {expected_cols}-column Value-Weighted Daily table.")

    # Inspect missingness (-99.99 / -999 sentinel values <= -99.0)
    col_missing = [0] * expected_cols
    for _, vals in raw_rows:
        for j, v in enumerate(vals):
            if v <= -99.0:
                col_missing[j] += 1

    # Keep columns with zero missing observations over 2000-2024; if a tiny number of
    # dates have missing data across surviving columns, drop those dates explicitly.
    keep_col_idx = [j for j, m in enumerate(col_missing) if m == 0]
    dropped_cols = [header_cols[j] for j, m in enumerate(col_missing) if m > 0]

    # If dropping sparse columns would leave fewer than 90% of expected_cols, instead drop missing dates
    if len(keep_col_idx) < int(0.90 * expected_cols):
        keep_col_idx = list(range(expected_cols))
        dropped_cols = []

    final_header = ["date"] + [header_cols[j] for j in keep_col_idx]
    rows_out: list[list[str]] = []
    dropped_dates: list[str] = []

    for iso_dt, vals in raw_rows:
        sel = [vals[j] for j in keep_col_idx]
        if any(v <= -99.0 for v in sel):
            dropped_dates.append(iso_dt)
            continue
        rows_out.append([iso_dt] + [f"{v:.4f}" for v in sel])

    stats_meta = {
        "expected_columns": expected_cols,
        "retained_columns": len(keep_col_idx),
        "dropped_columns": dropped_cols,
        "raw_date_rows_in_window": len(raw_rows),
        "dropped_missing_dates_count": len(dropped_dates),
        "retained_trading_days": len(rows_out),
    }
    return final_header, rows_out, stats_meta


def verify_existing() -> bool:
    if not MANIFEST_PATH.is_file():
        return False
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for key in ("kf49", "kf100"):
        entry = manifest.get("datasets", {}).get(key)
        if not entry:
            return False
        csv_path = DATA_DIR / entry["subset_csv_file"]
        if not csv_path.is_file():
            return False
        if sha256_bytes(csv_path.read_bytes()) != entry["subset_csv_sha256"]:
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch or verify public Ken French datasets for WP-03.")
    parser.add_argument("--verify-only", action="store_true", help="Verify local staged CSVs against manifest SHA-256.")
    parser.add_argument("--force", action="store_true", help="Force fresh download even if verified files exist.")
    args = parser.parse_args()

    if args.verify_only:
        ok = verify_existing()
        print(json.dumps({"status": "verified" if ok else "mismatch"}))
        return 0 if ok else 1

    if not args.force and verify_existing():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        print(json.dumps({"status": "cached_verified", "datasets": {k: {
            "n_trading_days": v["n_trading_days"],
            "n_assets": v["n_assets"],
            "subset_csv_sha256": v["subset_csv_sha256"],
        } for k, v in manifest["datasets"].items()}}, indent=2))
        return 0

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    datasets_meta: dict[str, Any] = {}

    for key, url, exp_cols, out_name, desc in [
        (
            "kf49",
            KF49_URL,
            49,
            "kf49_daily_2000_2024.csv",
            "Kenneth R. French 49 Industry Portfolios (Average Value-Weighted Daily Returns, Percent)",
        ),
        (
            "kf100",
            KF100_URL,
            100,
            "kf100_daily_2000_2024.csv",
            "Kenneth R. French 100 Portfolios Formed on Size and Book-to-Market (Average Value-Weighted Daily Returns, Percent)",
        ),
    ]:
        zip_bytes = download_zip(url)
        zip_sha = sha256_bytes(zip_bytes)
        header, rows, clean_stats = parse_first_vw_daily_table(zip_bytes, expected_cols=exp_cols)

        csv_path = DATA_DIR / out_name
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
        csv_bytes = buf.getvalue().encode("utf-8")
        csv_path.write_bytes(csv_bytes)
        csv_sha = sha256_bytes(csv_bytes)

        datasets_meta[key] = {
            "description": desc,
            "source_url": url,
            "raw_zip_bytes": len(zip_bytes),
            "raw_zip_sha256": zip_sha,
            "subset_csv_file": out_name,
            "subset_csv_bytes": len(csv_bytes),
            "subset_csv_sha256": csv_sha,
            "start_date": rows[0][0],
            "end_date": rows[-1][0],
            "n_trading_days": len(rows),
            "n_assets": len(header) - 1,
            "assets": header[1:],
            "hygiene": clean_stats,
        }

    manifest = {
        "paper_id": "TC-WP-2026-03",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "missing_sentinel_rule": "Values <= -99.0 (-99.99 / -999) treated as missing; complete fixed-universe columns/dates retained.",
        "datasets": datasets_meta,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "ok",
                "datasets": {
                    k: {
                        "start_date": v["start_date"],
                        "end_date": v["end_date"],
                        "n_trading_days": v["n_trading_days"],
                        "n_assets": v["n_assets"],
                        "hygiene": v["hygiene"],
                        "subset_csv_sha256": v["subset_csv_sha256"],
                    }
                    for k, v in datasets_meta.items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
