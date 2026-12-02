#!/usr/bin/env python3
"""Check whether a monthly factor return was observable when next weights were chosen.

Run from the cloned qmim-project root:
    python3 audit_augmented_timing.py --data-dir .

Reads the existing diagnostic CSVs produced by run_augmented_pipeline.py.
Does not edit source data or models. Saves a detailed timing report under output/.

Assumption being tested: the next month's position is chosen using information
available at the next formation date (the last formation date of that month).
If the previous sleeve's holding_end falls AFTER that date, the corresponding
full-period factor return could not have been known at the decision time.
This is an availability audit, NOT an automatic fix to the modeling pipeline.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

FACTORS = ("size", "value", "momentum")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("."))
    ap.add_argument("--pipeline-dir", type=Path, default=Path("output/augmented_pipeline"))
    args = ap.parse_args()
    root = args.data_dir.expanduser().resolve()
    pipeline = args.pipeline_dir if args.pipeline_dir.is_absolute() else root / args.pipeline_dir
    input_dir = pipeline / "engine_monthly_factor_returns"
    all_rows = []

    for factor in FACTORS:
        path = input_dir / f"{factor}_engine_diagnostics.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. First run: python3 run_augmented_pipeline.py --data-dir .")
        df = pd.read_csv(path)
        needed = {"date", "holding_begin", "holding_end", "gross_return"}
        if missing := needed - set(df.columns):
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        for col in ("date", "holding_begin", "holding_end"):
            df[col] = pd.to_datetime(df[col], errors="raise").dt.normalize()
        df = df.sort_values("date").reset_index(drop=True)
        if df["date"].duplicated().any():
            raise ValueError(f"Duplicate formation dates for {factor}")
        df["factor"] = factor
        df["attributed_holding_month"] = (df["date"].dt.to_period("M") + 1).astype(str)
        df["next_formation_date"] = df["date"].shift(-1)
        df["next_holding_begin"] = df["holding_begin"].shift(-1)
        df["holding_end_after_attributed_month"] = (
            df["holding_end"].dt.to_period("M")
            > df["date"].dt.to_period("M") + 1
        )
        df["prior_factor_return_unavailable_at_next_formation"] = (
            df["holding_end"] > df["next_formation_date"]
        )
        df["holding_end_after_next_holding_begins"] = (
            df["holding_end"] > df["next_holding_begin"]
        )
        valid = df["next_formation_date"].notna()
        risk_count = int(df.loc[valid, "prior_factor_return_unavailable_at_next_formation"].sum())
        spill_count = int(df["holding_end_after_attributed_month"].sum())
        print(f"\n{factor.upper()}: {len(df)} holding periods; {len(df)-1} next-decision comparisons")
        print(f"  Holding ends after assigned month: {spill_count}/{len(df)}")
        print(f"  Prior factor return unavailable at next formation: {risk_count}/{int(valid.sum())}")
        print("  First 3 intervals and next formation dates:")
        cols = ["date", "holding_begin", "holding_end", "next_formation_date"]
        print(df.loc[valid, cols].head(3).to_string(index=False))
        all_rows.append(df)

    result = pd.concat(all_rows, ignore_index=True)
    output_path = pipeline / "monthly_factor_timing_audit.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, date_format="%Y-%m-%d")
    print(f"\nSaved complete timing audit: {output_path}")
    n_bad = int(result["prior_factor_return_unavailable_at_next_formation"].sum())
    if n_bad:
        print("CONCLUSION: Existing monthly factor-history features may look ahead.")
        print("Do not claim timing-safe performance before fixing feature availability and model training cutoffs.")
    else:
        print("No later-than-next-formation holding ends were found under this decision-time assumption.")


if __name__ == "__main__":
    main()
