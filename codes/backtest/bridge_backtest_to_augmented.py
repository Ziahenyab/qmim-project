#!/usr/bin/env python3
"""Rebuild *monthly* Size/Value/Momentum L/S sleeves using the team's engine.

Run from cloned qmim-project root, after placing the teammate's engine at
    codes/backtest/backtest_engine.py

    python3 bridge_backtest_to_augmented.py --data-dir .

Does NOT overwrite data/factor_returns/*.csv. It creates side-by-side CSVs in
output/backtest/engine_monthly_factor_returns/ and compares overlapping months.

The saved `date` is the FORMATION date: augmented_timing.py deliberately moves
it forward by one month to the realized HOLDING month. No double shifting.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

FACTORS = {"size": ("low", False), "value": ("high", True), "momentum": ("high", True)}


def compare_with_current(new: pd.DataFrame, old_csv: Path, name: str) -> None:
    if not old_csv.exists():
        print(f"  {name}: existing baseline not found; no comparison")
        return
    old = pd.read_csv(old_csv)
    old_cols = [c for c in old if c != "date"]
    if "date" not in old.columns or len(old_cols) != 1:
        print(f"  {name}: existing baseline schema differs; inspect {old_csv}")
        return
    new_index = pd.PeriodIndex(pd.to_datetime(new["date"]), freq="M")
    old_index = pd.PeriodIndex(pd.to_datetime(old["date"]), freq="M")
    a = pd.Series(pd.to_numeric(new["long_short_20_return"], errors="coerce").to_numpy(), index=new_index)
    b = pd.Series(pd.to_numeric(old[old_cols[0]], errors="coerce").to_numpy(), index=old_index)
    if a.index.has_duplicates or b.index.has_duplicates:
        raise ValueError(f"Duplicate formation months in {name} comparison")
    joined = pd.concat([a.rename("engine"), b.rename("existing")], axis=1, join="inner")
    finite = joined.dropna()
    diff = (finite["engine"] - finite["existing"]).abs()
    unmatched = int((joined.isna().any(axis=1)).sum())
    changed = int((diff > 1e-10).sum())
    print(f"  {name}: overlapping={len(joined)}, comparable={len(finite)}, "
          f"changed(>1e-10)={changed}, max_abs_diff={diff.max():.6g}, "
          f"one-sided-missing={unmatched}")
    if changed:
        print("    Largest discrepancies by FORMATION month:")
        for period in diff.nlargest(5).index:
            print(f"    {period}: engine={joined.at[period, 'engine']:+.6%} "
                  f"existing={joined.at[period, 'existing']:+.6%}")


def run(root: Path, output: Path, signal_age: int) -> None:
    from codes.backtest.backtest_engine import FactorBacktester
    from codes.models.factor_return import load_monthly_factor_snapshot, load_monthly_universe

    ret_path = root / "data/returns/monthly_forward_return.parquet"
    universe_path = root / "data/universe/universe_base_monthly.parquet"
    returns = pd.read_parquet(ret_path, columns=[
        "date", "ticker", "holding_begin", "holding_end", "forward_return"
    ])
    # The two helper functions align daily signals and monthly universe to the
    # EXACT formation dates of the monthly forward-return file.
    universe = load_monthly_universe(universe_path, returns)
    engine = FactorBacktester(freq="monthly", forward_return=returns,
                              universe=universe, data_dir=root / "data")
    output.mkdir(parents=True, exist_ok=True)
    for name, (_, high) in FACTORS.items():
        print(f"\nConstructing monthly {name} Long-Short 20% ...")
        snapshot = load_monthly_factor_snapshot(
            root / f"data/factors/daily_{name}.parquet", returns,
            max_signal_age_days=signal_age,
        )
        result = engine.run(factor=snapshot, higher_is_better=high,
                            top_fraction=0.20, missing_policy="strict",
                            name=f"{name.title()} monthly LS20")
        periods = result.period_returns
        # period_returns index == formation date, not holding-end date.
        out = pd.DataFrame({
            "date": periods.index.strftime("%Y-%m-%d"),
            "long_short_20_return": periods["gross_return"].to_numpy(),
        })
        dest = output / f"{name}_long_short_20_returns.csv"
        out.to_csv(dest, index=False)
        diagnostic = periods.reset_index()
        diagnostic.to_csv(output / f"{name}_engine_diagnostics.csv", index=False)
        print(f"  saved {len(out)} formation months; missing portfolio returns="
              f"{out['long_short_20_return'].isna().sum()} | {dest}")
        compare_with_current(out, root / f"data/factor_returns/{name}_long_short_20_returns.csv", name)
    print("\nFinished. Review differences BEFORE using these as Augmented inputs.")
    print("Important: original team universe may have future-availability bias.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("."))
    ap.add_argument("--output-dir", type=Path, default=Path("output/backtest/engine_monthly_factor_returns"))
    ap.add_argument("--max-signal-age-days", type=int, default=7)
    args = ap.parse_args()
    root = args.data_dir.expanduser().resolve()
    out = args.output_dir.expanduser()
    out = out.resolve() if out.is_absolute() else (root / out).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    run(root, out, args.max_signal_age_days)


if __name__ == "__main__":
    main()
