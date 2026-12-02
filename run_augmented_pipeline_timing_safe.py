#!/usr/bin/env python3
"""Timing-conservative Xinye Backtest Engine -> Augmented Timing pipeline.

Run from the qmim-project repository root:
    python3 run_augmented_pipeline_timing_safe.py --data-dir .

Default: re-create stock-level 5-sigma Winsorized returns and daily factor
returns, run the monthly backtest engine via the bridge with STRICT missing
policy, stage its three monthly CSVs, then run Augmented on staged data.

No pre-existing team data/factor_returns/*.csv is overwritten. No git commands,
network requests, or remote GitHub writes are performed by this script.

--skip-daily-rebuild is a fast check ONLY when already generated daily files
are known to correspond to the current signals and stock returns.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

FACTORS = ("size", "value", "momentum")
MONTHLY_INPUTS = (
    "data/returns/monthly_forward_return.parquet",
    "data/universe/universe_base_monthly.parquet",
    *(f"data/factors/daily_{name}.parquet" for name in FACTORS),
)
DAILY_INPUTS = (
    "data/returns/daily_forward_return.parquet",
    "data/universe/universe_base_daily.parquet",
)
DAILY_DIR = "data/factor_returns_daily_winsorized"
MARKET = "data/market_returns/monthly_market_returns.csv"


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")
    # Check for unhydrated Git LFS pointer (common on ZIP downloads).
    if path.stat().st_size < 2048:
        with path.open("rb") as f:
            sample = f.read(140)
        if sample.startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise RuntimeError(f"Git LFS pointer instead of actual data: {path}. Run 'git lfs pull'.")
    return path


def command(root: Path, args: list[str], label: str) -> None:
    print(f"\n{'=' * 68}\n{label}\n$ {' '.join(args)}\n{'=' * 68}", flush=True)
    subprocess.run(args, cwd=root, check=True)


def validate_and_stage(root: Path, bridge_dir: Path, workspace: Path,
                       fail_cross_month_end: bool) -> dict:
    """Enforce strict return coverage, formation keys, and true holding-start dates.

    A monthly holding *may* end on the first trading day of the next-next
    month. We flag, rather than silently relabel the actual holding end.
    Augmented's existing +1-month indexing uses the HOLDING START month.
    """
    factor_dir = workspace / "data" / "factor_returns"
    factor_dir.mkdir(parents=True, exist_ok=True)
    report = {}

    for name in FACTORS:
        source = require_file(bridge_dir / f"{name}_long_short_20_returns.csv")
        diagnostic = require_file(bridge_dir / f"{name}_engine_diagnostics.csv")
        values = pd.read_csv(source)
        periods = pd.read_csv(diagnostic)
        expected_return = "long_short_20_return"
        if set(values.columns) != {"date", expected_return}:
            raise ValueError(f"Unexpected factor CSV schema: {source}: {values.columns.tolist()}")
        required = {"date", "holding_begin", "holding_end", "gross_return", "excluded_stocks", "status"}
        if missing := required.difference(periods.columns):
            raise ValueError(f"Missing {sorted(missing)} in {diagnostic}")
        if values.empty or len(periods) != len(values):
            raise ValueError(f"Empty or mismatched monthly result for {name}")
        date = pd.to_datetime(values["date"], errors="raise")
        diagdate = pd.to_datetime(periods["date"], errors="raise")
        if date.duplicated().any() or not date.equals(diagdate):
            raise ValueError(f"Duplicate or out-of-order formation dates in {name}")
        formation_month = date.dt.to_period("M")
        start = pd.to_datetime(periods["holding_begin"], errors="raise")
        end = pd.to_datetime(periods["holding_end"], errors="raise")
        expected_holding_month = formation_month + 1
        if not start.dt.to_period("M").eq(expected_holding_month).all():
            bad = periods.loc[~start.dt.to_period("M").eq(expected_holding_month)]
            raise ValueError(f"{name}: holding_begin not in month after formation; examples:\n{bad.head(4)}")
        if (start.le(date) | end.le(start)).any():
            raise ValueError(f"{name}: invalid holding_begin/holding_end sequence")
        excluded = pd.to_numeric(periods["excluded_stocks"], errors="coerce")
        ret = pd.to_numeric(values[expected_return], errors="coerce")
        engine_ret = pd.to_numeric(periods["gross_return"], errors="coerce")
        if excluded.isna().any() or excluded.gt(0).any():
            raise ValueError(
                f"{name}: {int(excluded.gt(0).sum())} months contain missing selected stock returns. "
                "Under 'strict' this requires an explicit upstream correction, not exclude/reweight."
            )
        if ret.isna().any() or not np.isfinite(ret.to_numpy()).all():
            raise ValueError(f"{name}: monthly strategy return is missing/nonfinite under strict")
        if not np.allclose(ret.to_numpy(), engine_ret.to_numpy(), atol=1e-12, rtol=0):
            raise ValueError(f"{name}: factor CSV and engine diagnostics disagree")
        # Historical factor return for a holding month h may be used in the
        # Augmented model only for h+2 onward. The later formation date must
        # be STRICTLY after the actual holding_end (same-date close is ambiguous).
        # Observation indexed by formation f is known by the formation at f+2.
        second_next_formation = date.shift(-2)
        comparable = second_next_formation.notna()
        unobservable = comparable & end.ge(second_next_formation)
        if unobservable.any():
            examples = periods.loc[unobservable, ["date", "holding_end"]].head(5)
            raise ValueError(
                f"{name}: proposed two-month history lag still uses unavailable "
                f"returns at future formation. Example(s):\n{examples}"
            )
        print(f"[PIT CHECK] {name}: {int(comparable.sum())} observations "
              "settled before the second following formation date", flush=True)
        spill = end.dt.to_period("M").gt(expected_holding_month)
        spill_count = int(spill.sum())
        if spill_count:
            warning = (
                f"{name}: {spill_count}/{len(periods)} holding_end dates fall AFTER the month "
                "assigned by formation + 1. The assigned month is based on holding_begin, "
                "not holding_end. Verify when returns became observable before claiming "
                "the NEXT rebalance uses no forward information."
            )
            print("TIMING WARNING:", warning, flush=True)
            if fail_cross_month_end:
                raise ValueError(warning)
        shutil.copyfile(source, factor_dir / source.name)
        report[name] = {
            "formation_months": int(len(periods)),
            "missing_selected_returns": int(excluded.sum()),
            "holding_start_in_next_calendar_month": True,
            "holding_ends_past_attributed_month": spill_count,
            "second_following_formation_eligibility_checked": int(comparable.sum()),
            "two_month_factor_history_lag_safe_under_holding_end_dates": True,
            "source_csv": str(source.relative_to(root)),
        }
        print(f"[CHECK] {name}: {len(periods)} months, no missing selected returns, "
              f"holding_begin in formation+1 month, cross-month ends={spill_count}", flush=True)
    return report


def verify_fixed_vm50_benchmark(monthly_dir: Path, model_dir: Path) -> dict:
    """Cross-check the post-hoc benchmark against raw Engine monthly CSVs."""
    curves = []
    for factor in ("value", "momentum"):
        frame = pd.read_csv(monthly_dir / f"{factor}_long_short_20_returns.csv")
        idx = pd.PeriodIndex(pd.to_datetime(frame["date"]), freq="M") + 1
        if idx.has_duplicates:
            raise ValueError(f"Duplicate monthly {factor} formation dates")
        series = pd.Series(pd.to_numeric(frame["long_short_20_return"], errors="raise").to_numpy(),
                           index=idx, name=factor)
        curves.append(series)
    joined = pd.concat(curves, axis=1, join="inner").sort_index()
    returns = joined.mean(axis=1)
    summary = pd.read_csv(model_dir / "augmented_performance_summary.csv")
    monthly = pd.read_csv(model_dir / "augmented_oos_monthly_returns.csv")
    weights = pd.read_csv(model_dir / "augmented_oos_weights.csv")
    name = "Fixed Value/Momentum 50/50 (post-hoc)"
    results = {}
    for sample, start, finish in (("Validation", "2022-11", "2024-10"),
                                  ("Test", "2024-11", "2026-10")):
        target_months = pd.period_range(start, finish, freq="M")
        expected = returns.reindex(target_months)
        if expected.isna().any():
            raise ValueError(f"Missing raw Value/Momentum returns in {sample}")
        actual_summary = summary.loc[(summary["sample"] == sample)
                                     & (summary["strategy"] == name)
                                     & (summary["variant"] == "unscaled")]
        if len(actual_summary) != 1:
            raise AssertionError(f"50/50 post-hoc benchmark summary missing for {sample}")
        expected_cum = float((1.0 + expected).prod() - 1.0)
        actual_cum = float(actual_summary["cumulative_return"].iloc[0])
        if not np.isclose(expected_cum, actual_cum, atol=1e-10, rtol=0):
            raise AssertionError(f"{sample}: 50/50 cumulative return mismatch")
        if sample == "Test":
            m = monthly.loc[monthly["strategy"] == name].copy()
            w = weights.loc[weights["strategy"] == name].copy()
            if len(m) != len(target_months) or len(w) != len(target_months):
                raise AssertionError("50/50 Test monthly return/weight count mismatch")
            if list(m["holding_month"]) != [str(x) for x in target_months]:
                raise AssertionError("50/50 Test month ordering mismatch")
            if not np.allclose(m["return"], expected.to_numpy(), atol=1e-10, rtol=0):
                raise AssertionError("50/50 Test monthly returns differ from raw Engine CSVs")
            if not np.allclose(w[["Size", "Value", "Momentum"]].to_numpy(),
                               [0., 0.5, 0.5], atol=1e-12, rtol=0):
                raise AssertionError("50/50 Test weights are not fixed at 0/50/50")
        results[sample] = expected_cum
    print("[BENCHMARK CHECK] post-hoc Value/Momentum 50/50:",
          ", ".join(f"{k}={v:.2%}" for k, v in results.items()), flush=True)
    return {"name": name, "cumulative_return_by_sample": results,
            "post_hoc_diagnostic_only": True, "used_for_model_selection": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("."),
                        help="Cloned team repository root")
    parser.add_argument("--output-dir", type=Path, default=Path("output/augmented_pipeline_timing_safe"),
                        help="Generated output folder (relative to repository root)")
    parser.add_argument("--skip-daily-rebuild", action="store_true",
                        help="Reuse existing winsorized daily factors; verify source versions yourself")
    parser.add_argument("--fail-cross-month-end", action="store_true",
                        help="Treat holding_end beyond attributed holding month as fatal")
    parser.add_argument("--cost-bps", type=float, default=0.0,
                        help="Factor-weight rebalance fee in basis points (does not cover stock-level fees)")
    args = parser.parse_args()
    root = args.data_dir.expanduser().resolve()
    output = args.output_dir.expanduser()
    output = output.resolve() if output.is_absolute() else (root / output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.cost_bps < 0:
        parser.error("--cost-bps must be nonnegative")

    programs = (
        "codes/backtest/bridge_backtest_to_augmented.py",
        "codes/backtest/backtest_engine.py",
        "codes/models/factor_return.py",
        "codes/models/augmented_timing_timing_safe.py",
    )
    for relative in (*programs, *MONTHLY_INPUTS, MARKET):
        require_file(root / relative)
    if args.skip_daily_rebuild:
        print("WARNING: Reusing daily factor files; this does not verify signal version matches monthly data.")
    else:
        for relative in (
            "codes/preprocessing/winsorize_daily_stock_returns.py",
            "codes/preprocessing/build_daily_factor_returns_winsorized.py",
            *DAILY_INPUTS,
        ):
            require_file(root / relative)

    # A: The team's monthly engine, fixed strict policy via the existing Bridge.
    monthly_dir = output / "engine_monthly_factor_returns"
    command(root, [sys.executable, str(root / "codes/backtest/bridge_backtest_to_augmented.py"),
                   "--data-dir", str(root), "--output-dir", str(monthly_dir)],
            "1/4 Monthly Engine (strict missing returns, L/S 20%)")

    # B: Daily factor-return volatility proxy. Always rebuild from CURRENT
    # daily value/size/momentum signals by default (not an older copied CSV).
    if not args.skip_daily_rebuild:
        command(root, [sys.executable, str(root / "codes/preprocessing/winsorize_daily_stock_returns.py"),
                       "--data-dir", str(root), "--overwrite"],
                "2/4 Winsorize daily stock-level holding returns (5 sigma robust)")
        command(root, [sys.executable, str(root / "codes/preprocessing/build_daily_factor_returns_winsorized.py"),
                       "--data-dir", str(root)],
                "3/4 Build daily L/S factor returns with latest signals")
    else:
        print("[SKIP] Daily stock-return Winsorization and daily factor reconstruction")

    daily_dir = root / DAILY_DIR
    for name in FACTORS:
        require_file(daily_dir / f"{name}_daily_long_short_20_returns.csv")

    # C: Stage ONLY the monthly Engine-generated data. No manual CSV copying,
    # and no overwriting data/factor_returns/ in the team repository.
    workspace = output / "staged_model_inputs"
    checks = validate_and_stage(root, monthly_dir, workspace, args.fail_cross_month_end)

    model_output = output / "augmented_results"
    command(root, [sys.executable, str(root / "codes/models/augmented_timing_timing_safe.py"),
                   "--data-dir", str(workspace),
                   "--daily-factor-dir", str(daily_dir),
                   "--market-csv", str(root / MARKET),
                   "--output-dir", str(model_output),
                   "--cost-bps", str(args.cost_bps)],
            "4/4 TIMING-CONSERVATIVE Augmented Ridge + mu-Sigma using new Engine factor returns")

    benchmark_check = verify_fixed_vm50_benchmark(monthly_dir, model_output)

    manifest = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "team_repository": str(root),
        "missing_policy": "strict (hardcoded in bridge_backtest_to_augmented.py)",
        "monthly_factor_dates": "formation month t; Augmented maps to holding_start month t+1 exactly once",
        "monthly_market_dates": "realized holding-month (model conservatively lags two months)",
        "monthly_factor_feature_timing": "factor returns through t-2 only; labels available by formation t-1",
        "ridge_and_tuning_timing": "training labels through train_end-1; tune only through 2024-09",
        "daily_factor_dates": "realized holding_end trading date (model lags to prior month)",
        "daily_volatility_proxy": "daily rebalanced L/S; approximate risk for monthly sleeves",
        "factor_composition": "equal weight top/bottom 20%, +1/-1 gross exposure 2",
        "winsorization": "robust 5-sigma stock-level scenario, not verified split-adjusted prices",
        "market_csv": str((root / MARKET).relative_to(root)),
        "used_existing_daily_factors": bool(args.skip_daily_rebuild),
        "validation": checks,
        "caveat": "Conservative factor-label lag mitigates holding-end timing. Future-return-based universe may still cause look-ahead bias; "
                  "stock-level trade and short financing costs are excluded",
        "model_output": str(model_output.relative_to(root)),
        "diagnostic_posthoc_benchmark": benchmark_check,
    }
    (output / "pipeline_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nSUCCESS: Monthly Engine -> staging -> timing-conservative Augmented completed.")
    print("  Engine data:   ", monthly_dir)
    print("  Model results: ", model_output)
    print("  Provenance:    ", output / "pipeline_manifest.json")
    print("  Remote GitHub: untouched (no push or API call).")


if __name__ == "__main__":
    main()
