#!/usr/bin/env python3
"""Download, validate, and extract the Kenneth R. French 49 Industry Portfolios Daily dataset.

Source:
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip

Outputs (under ./data/):
  - kf49_daily_2000_2024.csv : Value-weighted daily returns (in percent) for all
                               49 industries over 2000-01-03 through 2024-12-31.
  - kf49_manifest.json       : Provenance metadata, vintage & missing-value policy,
                               trading-day count, date span, column inventory, and
                               SHA-256 digests of raw archive and processed CSV.

Pass --verify-existing to validate data/kf49_daily_2000_2024.csv fail-closed
against data/kf49_manifest.json without re-downloading.

Author: Transfinite Capital Research <contact@transfinitecapital.com>
License: CC-BY-4.0
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
SOURCE_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "49_Industry_Portfolios_Daily_CSV.zip"
)
START_DATE = 20000101
END_DATE = 20241231

EXPECTED_INDUSTRIES = [
    "Agric", "Food", "Soda", "Beer", "Smoke", "Toys", "Fun", "Books", "Hshld", "Clths",
    "Hlth", "MedEq", "Drugs", "Chems", "Rubbr", "Txtls", "BldMt", "Cnstr", "Steel", "FabPr",
    "Mach", "ElcEq", "Autos", "Aero", "Ships", "Guns", "Gold", "Mines", "Coal", "Oil",
    "Util", "Telcm", "PerSv", "BusSv", "Hardw", "Softw", "Chips", "LabEq", "Paper", "Boxes",
    "Trans", "Whlsl", "Rtail", "Meals", "Banks", "Insur", "RlEst", "Fin", "Other",
]


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest().lower()


def download_zip(url: str) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "TransfiniteCapitalResearch-Repro/2.1"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def validate_rows_schema(
    header_cols: list[str],
    rows_out: list[list[str]],
) -> None:
    """Fail-closed validation of column names, finite values, calendar dates, and monotonicity."""
    expected_header = ["date"] + EXPECTED_INDUSTRIES
    if header_cols != expected_header:
        raise RuntimeError(
            f"Unexpected industry schema: got {header_cols}, expected {expected_header}"
        )
    if not rows_out:
        raise RuntimeError("Parsed zero rows in requested 2000-2024 window.")

    prev_dt: datetime | None = None
    seen_dates: set[str] = set()
    for row_idx, row in enumerate(rows_out):
        if len(row) != 50:
            raise RuntimeError(f"Row {row_idx} has width {len(row)}, expected 50.")
        iso_dt = row[0]
        if iso_dt in seen_dates:
            raise RuntimeError(f"Duplicate trading date encountered: {iso_dt}")
        seen_dates.add(iso_dt)
        parsed_dt = datetime.strptime(iso_dt, "%Y-%m-%d")
        if prev_dt is not None and parsed_dt <= prev_dt:
            raise RuntimeError(
                f"Non-monotonic trading date order at {iso_dt} after {prev_dt.strftime('%Y-%m-%d')}"
            )
        prev_dt = parsed_dt
        for col_j, cell in enumerate(row[1:], start=1):
            fval = float(cell)
            if not math.isfinite(fval) or fval <= -99.0 or abs(fval) > 100.0:
                raise RuntimeError(
                    f"Invalid or sentinel return {cell!r} on {iso_dt} col {header_cols[col_j]}"
                )


def parse_value_weighted_daily(zip_bytes: bytes) -> tuple[list[str], list[list[str]], int]:
    """Parse and validate Average Value Weighted Returns -- Daily from Ken French archive."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise RuntimeError("No CSV member found inside downloaded archive.")
        raw_text = zf.read(csv_names[0]).decode("latin-1", errors="replace")

    saw_vw_title = False
    header_cols: list[str] | None = None
    rows_out: list[list[str]] = []
    dropped_sentinel_dates = 0

    reader = csv.reader(io.StringIO(raw_text))
    for line_no, row in enumerate(reader, start=1):
        if not row or all(c.strip() == "" for c in row):
            if header_cols is not None and rows_out:
                break
            continue

        joined_line = " ".join(c.strip() for c in row if c.strip()).lower()
        if header_cols is None and "average value weighted returns" in joined_line and "daily" in joined_line:
            saw_vw_title = True
            continue

        first = row[0].strip()
        if header_cols is None:
            stripped = [c.strip() for c in row]
            if len(stripped) >= 50 and stripped[0] == "" and stripped[1] == "Agric":
                if not saw_vw_title:
                    raise RuntimeError(
                        f"Found 49-industry header at line {line_no} before Value-Weighted Daily title."
                    )
                header_cols = ["date"] + stripped[1:50]
            continue

        if len(first) == 8 and first.isdigit():
            dt_int = int(first)
            if START_DATE <= dt_int <= END_DATE:
                if len(row) < 50:
                    raise RuntimeError(
                        f"Malformed row width {len(row)} on date {first} at line {line_no}."
                    )
                vals = [c.strip() for c in row[1:50]]
                iso_dt = f"{first[0:4]}-{first[4:6]}-{first[6:8]}"
                clean_vals: list[str] = []
                has_sentinel = False
                for v in vals:
                    fval = float(v)
                    if not math.isfinite(fval):
                        raise RuntimeError(f"Non-finite value {v!r} on date {iso_dt}.")
                    if fval <= -99.0:
                        has_sentinel = True
                        break
                    clean_vals.append(f"{fval:.4f}")
                if has_sentinel:
                    dropped_sentinel_dates += 1
                else:
                    rows_out.append([iso_dt] + clean_vals)
        elif rows_out:
            break

    if header_cols is None or not rows_out:
        raise RuntimeError("Failed to parse Value-Weighted Daily table from Ken French archive.")

    validate_rows_schema(header_cols, rows_out)
    return header_cols, rows_out, dropped_sentinel_dates


def verify_existing_dataset() -> dict[str, object]:
    csv_path = DATA_DIR / "kf49_daily_2000_2024.csv"
    manifest_path = DATA_DIR / "kf49_manifest.json"
    if not csv_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Missing data/kf49_daily_2000_2024.csv or data/kf49_manifest.json.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    csv_bytes = csv_path.read_bytes()
    actual_sha = sha256_bytes(csv_bytes)
    if actual_sha != manifest["subset_csv_sha256"]:
        raise RuntimeError(
            f"SHA-256 mismatch on {csv_path.name}: got {actual_sha}, expected {manifest['subset_csv_sha256']}"
        )
    if len(csv_bytes) != int(manifest["subset_csv_bytes"]):
        raise RuntimeError("Byte length mismatch against kf49_manifest.json.")

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    validate_rows_schema(header, rows)
    if len(rows) != int(manifest["n_trading_days"]):
        raise RuntimeError("Row count mismatch against kf49_manifest.json.")
    if rows[0][0] != manifest["start_date"] or rows[-1][0] != manifest["end_date"]:
        raise RuntimeError("Date span mismatch against kf49_manifest.json.")

    return {
        "status": "verified_existing",
        "n_trading_days": len(rows),
        "start_date": rows[0][0],
        "end_date": rows[-1][0],
        "n_industries": len(header) - 1,
        "subset_csv_sha256": actual_sha,
    }


def main() -> int:
    if "--verify-existing" in sys.argv:
        report = verify_existing_dataset()
        print(json.dumps(report, indent=2))
        return 0

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_bytes = download_zip(SOURCE_URL)
    zip_sha = sha256_bytes(zip_bytes)

    header, rows, dropped_sentinel_dates = parse_value_weighted_daily(zip_bytes)

    csv_path = DATA_DIR / "kf49_daily_2000_2024.csv"
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    csv_bytes = buf.getvalue().encode("utf-8")
    csv_path.write_bytes(csv_bytes)
    csv_sha = sha256_bytes(csv_bytes)

    manifest = {
        "dataset": "Kenneth R. French 49 Industry Portfolios (Average Value-Weighted Daily Returns, Percent)",
        "source_url": SOURCE_URL,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "vintage_note": (
            "December 2026 vintage retrieved from the Kenneth R. French Data Library; "
            "retrospective constructed industry research portfolios (not a point-in-time "
            "constituent tradability or borrow archive)."
        ),
        "missing_observation_policy": (
            "Complete-case filter across all 49 industries dropping any date with French "
            "missing sentinel <= -99.0; fail-closed rejection on NaN, Inf, malformed width, "
            "duplicate dates, or non-monotonic calendar ordering."
        ),
        "dropped_sentinel_dates_2000_2024": dropped_sentinel_dates,
        "raw_zip_bytes": len(zip_bytes),
        "raw_zip_sha256": zip_sha,
        "subset_csv_file": "kf49_daily_2000_2024.csv",
        "subset_csv_bytes": len(csv_bytes),
        "subset_csv_sha256": csv_sha,
        "start_date": rows[0][0],
        "end_date": rows[-1][0],
        "n_trading_days": len(rows),
        "n_industries": len(header) - 1,
        "industries": header[1:],
    }

    manifest_path = DATA_DIR / "kf49_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "ok",
                "n_trading_days": len(rows),
                "dropped_sentinel_dates_2000_2024": dropped_sentinel_dates,
                "start_date": rows[0][0],
                "end_date": rows[-1][0],
                "n_industries": len(header) - 1,
                "subset_csv_sha256": csv_sha,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
