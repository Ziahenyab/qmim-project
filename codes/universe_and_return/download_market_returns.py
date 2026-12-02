#!/usr/bin/env python3
"""Download daily/monthly U.S. market returns from Kenneth French's Data Library.

Usage (from the QMIM repository root):
    python3 codes/universe_and_return/download_market_returns.py
    python3 codes/universe_and_return/download_market_returns.py --offline
    python3 codes/universe_and_return/download_market_returns.py --require-through 2026-10

Creates:
    data/market_returns/monthly_market_returns.csv
    data/market_returns/daily_market_returns.csv
    data/market_returns/source/  (original ZIP archives + provenance JSON)

The market return is (Mkt-RF) + RF, converted from percent to decimal.
Dates mark the REALIZED RETURN PERIOD, not an ex-ante trading signal.
For a strategy trading in month t, use market information through t-1 only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration: official Kenneth French U.S. three-factor datasets
# ---------------------------------------------------------------------------
BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
DATASETS = {
    "monthly": "F-F_Research_Data_Factors_CSV.zip",
    "daily": "F-F_Research_Data_Factors_daily_CSV.zip",
}
SOURCE_PAGE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html"
MIN_ROWS = {"monthly": 100, "daily": 1000}
USER_AGENT = "Mozilla/5.0 (compatible; QMIM-academic-research/1.0)"


# ---------------------------------------------------------------------------
# Step 1: Download or reuse the same raw source ZIP for reproducibility
# ---------------------------------------------------------------------------
def get_archive(url: str, cache_file: Path, offline: bool) -> tuple[bytes, bool]:
    """Return ZIP bytes and whether the raw ZIP was reused from local cache."""
    if offline:
        if not cache_file.is_file():
            raise FileNotFoundError(f"Offline ZIP not found: {cache_file}")
        return cache_file.read_bytes(), True

    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=40) as response:
                archive = response.read()
            if not zipfile.is_zipfile(io.BytesIO(archive)):
                raise ValueError(f"Official response was not a ZIP archive: {url}")
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_bytes(archive)
            return archive, False
        except (OSError, urllib.error.URLError, ValueError) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(attempt + 1)

    raise RuntimeError(
        f"Unable to download {url}: {last_error}. "
        "Check internet access, or use --offline if the ZIPs were saved earlier."
    ) from last_error


# ---------------------------------------------------------------------------
# Step 2: Read the first DAILY or MONTHLY factor table from the mixed CSV
# The monthly file also contains annual values, which MUST NOT be included.
# ---------------------------------------------------------------------------
def parse_market_table(archive_bytes: bytes, frequency: str) -> list[dict[str, str | float]]:
    """Extract date, Mkt-RF, RF and total market return (as decimal fractions)."""
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"Expected one CSV in {frequency} ZIP, found {csv_names}")
        raw_text = zf.read(csv_names[0]).decode("utf-8-sig", errors="replace")

    date_length = 6 if frequency == "monthly" else 8
    date_pattern = re.compile(rf"\d{{{date_length}}}")
    data_rows: list[dict[str, str | float]] = []
    started = False
    header_seen = False

    for line in raw_text.splitlines():
        cells = [cell.strip() for cell in next(csv.reader([line]))]
        # Header is typically: ,Mkt-RF,SMB,HML,RF
        if not started and not header_seen:
            if "Mkt-RF" in cells and "RF" in cells:
                header_seen = True
            continue

        date_key = cells[0] if cells else ""
        if not date_pattern.fullmatch(date_key):
            if started:
                break  # Stops before annual summary / copyright / extra sections.
            continue

        if len(cells) < 5:
            raise ValueError(f"Malformed {frequency} factor row: {line}")

        try:
            # Percent values: e.g. Mkt-RF=2.5, RF=0.1 means total return=0.026.
            excess_pct = float(cells[1])
            rf_pct = float(cells[4])
        except ValueError as exc:
            raise ValueError(f"Invalid factor values in {frequency} row: {line}") from exc

        if any(abs(v) >= 99 for v in (excess_pct, rf_pct)):
            raise ValueError(f"Suspicious or missing factor value in {frequency}: {line}")

        if frequency == "monthly":
            period_date = datetime.strptime(date_key, "%Y%m").strftime("%Y-%m")
        else:
            period_date = datetime.strptime(date_key, "%Y%m%d").strftime("%Y-%m-%d")

        data_rows.append(
            {
                "date": period_date,
                "market_return": round((excess_pct + rf_pct) / 100.0, 12),
                "mkt_rf": round(excess_pct / 100.0, 12),
                "rf": round(rf_pct / 100.0, 12),
            }
        )
        started = True

    if len(data_rows) < MIN_ROWS[frequency]:
        raise ValueError(
            f"Only {len(data_rows)} {frequency} rows parsed. "
            "The official format may have changed; verify the ZIP content."
        )

    dates = [str(row["date"]) for row in data_rows]
    if dates != sorted(set(dates)):
        raise ValueError(f"The {frequency} market return dates are not unique and ordered")
    return data_rows


# ---------------------------------------------------------------------------
# Step 3: Export cleaned returns and a source manifest
# ---------------------------------------------------------------------------
def save_csv(path: Path, records: list[dict[str, str | float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["date", "market_return", "mkt_rf", "rf"])
        writer.writeheader()
        writer.writerows(records)



def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=project_root / "data" / "market_returns",
        help="Output directory (default: project root/data/market_returns; explicit relative paths use current working directory)",
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="Re-parse saved ZIP snapshots instead of downloading (reproducible run)",
    )
    parser.add_argument(
        "--require-through", metavar="YYYY-MM", default=None,
        help="Fail if latest MONTHLY data precedes this month (e.g. 2026-10)",
    )
    args = parser.parse_args()

    if args.require_through and not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", args.require_through):
        parser.error("--require-through must use YYYY-MM")

    output_dir = args.output_dir.expanduser()
    source_dir = output_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, object] = {
        "provider": "Kenneth R. French Data Library",
        "source_page": SOURCE_PAGE,
        "processed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "return_units": "decimal (0.01 means 1%)",
        "date_convention": "date is the REALIZED trading date/month, not the formation date",
        "timing_warning": "Use month t-1 market returns as predictors for holding month t",
        "datasets": {},
    }

    for frequency, zip_name in DATASETS.items():
        url = BASE_URL + zip_name
        zip_file = source_dir / zip_name
        print(f"[{frequency}] Fetching {zip_name} ...", flush=True)
        raw_zip, from_cache = get_archive(url, zip_file, args.offline)
        records = parse_market_table(raw_zip, frequency)

        output_csv = output_dir / f"{frequency}_market_returns.csv"
        save_csv(output_csv, records)
        provenance["datasets"][frequency] = {
            "url": url,
            "raw_zip": str(zip_file),
            "sha256": hashlib.sha256(raw_zip).hexdigest(),
            "zip_from_cache": from_cache,
            "csv": str(output_csv),
            "rows": len(records),
            "first_date": records[0]["date"],
            "last_date": records[-1]["date"],
        }
        print(
            f"  {len(records):,} observations | {records[0]['date']} to "
            f"{records[-1]['date']} | saved: {output_csv}"
        )

    manifest_file = source_dir / "source_manifest.json"
    manifest_file.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Source manifest: {manifest_file}")
    if args.require_through:
        # Record provenance even if the source has not released all desired months.
        last_month = str(provenance["datasets"]["monthly"]["last_date"])
        if last_month < args.require_through:
            print(
                f"WARNING: latest published market month is {last_month}; "
                f"required: {args.require_through}. No future data were filled.",
                file=sys.stderr,
            )
            raise SystemExit(2)
    print("Done. For holding month t, lag market information through t-1.")


if __name__ == "__main__":
    main()
