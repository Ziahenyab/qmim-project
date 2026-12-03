# QMIM — Augmented Timing integration (Timing-Safe, with post-hoc 50/50)

## Purpose

This package adds your Timing-Safe Ridge factor-allocation model to the team's
existing Long/Short Backtest Engine, plus a **fixed 0% Size / 50% Value / 50%
Momentum diagnostic benchmark**. The benchmark was proposed **after seeing
Validation/Test performance**; it is **not** an untouched out-of-sample winner
and **must not** be used to select Ridge hyperparameters.

The team's `codes/backtest/backtest_engine.py`, `codes/models/factor_return.py`,
other models, and stock-level return Parquet files are **not replaced**.

## Repository Structure

```text
qmim-project/
├── codes/
│   ├── backtest/
│   │   ├── backtest_engine.py
│   │   └── bridge_backtest_to_augmented.py
│   ├── models/
│   │   └── augmented_timing_timing_safe.py
│   ├── preprocessing/
│   │   ├── winsorize_daily_stock_returns.py
│   │   └── build_daily_factor_returns_winsorized.py
│   └── diagnostics/
│       └── audit_augmented_timing.py
│
├── data/
│   └── market_returns/
│       └── monthly_market_returns.csv
│
├── run_augmented_pipeline_timing_safe.py
├── README_AUGMENTED_TIMING.md
├── requirements.txt
└── requirements_augmented.txt
```

The Augmented Timing files are organized as shown above. Do not overwrite the team's existing backtest engine or other models.

The monthly market return data is sourced from Kenneth R. French's Data Library. Returns are stored in decimal format (market_return = Mkt-RF + RF), with available data through September 2026. The source information is documented in data/market_returns/source/source_manifest.json.

## Requirements and run instructions

From the **repository root** (after cloning and downloading any Git LFS data):

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install -r requirements_augmented.txt
python3 run_augmented_pipeline_timing_safe.py --data-dir .
```

The script calls the existing Backtest Engine via Bridge using **strict**
missing-return treatment and 20% long/short legs, reconstructs daily factor
returns from *current signals*, stages newly generated monthly inputs, and
runs the Timing-Safe model. It checks the 50/50 benchmark results by recomputing
them directly from the Engine output.

Fast rerun, **only** if daily factor returns were just rebuilt from the same
factor signals and returns:

```bash
python3 run_augmented_pipeline_timing_safe.py --data-dir . --skip-daily-rebuild
```

Outputs:

```text
output/augmented_pipeline_timing_safe/
├── engine_monthly_factor_returns/            # 3 long-short series + diagnostics
├── staged_model_inputs/                     # automatic, no manual data copying
├── augmented_results/
│   ├── augmented_performance_summary.csv     # ALL strategies, Validation+Test
│   ├── augmented_oos_monthly_returns.csv     # ALL strategies, Test monthly
│   ├── augmented_oos_weights.csv             # ALL strategies, Test weights
│   ├── augmented_validation_grid.csv
│   ├── augmented_feature_ablations.csv
│   └── run_manifest.json
└── pipeline_manifest.json                    # now includes 50/50 independent check
```

Look for the exact name `Fixed Value/Momentum 50/50 (post-hoc)` in results. It
has weights `[Size, Value, Momentum] = [0, .5, .5]` and **never changes** with
Ridge, volatility or market factors. It is compared over the same holding months
as other strategies; per-month gross return is `0.5*Value + 0.5*Momentum`.

In the current user-tested snapshot with zero factor-allocation cost, the
post-hoc benchmark had **Validation +17.47%, Test +27.49%**; recomputation on
a new data snapshot can change these numbers. The timing-safe Augmented Test
result was approximately **+0.05%**, NOT the earlier timing-unsafe +26.42%.

## Important methodology caveats

- **Formation vs holding**: formation at t-month-end → positions held beginning
  t+1. `holding_end` is often the first trading day of the following month.
  The model conservatively uses factor and French market histories through
  t-2, and Ridge training labels only once realized.
- **Strict vs exclude**: strict does not reallocate after seeing which future
  stock returns are missing; the pipeline stops on missing selected returns.
- **Still not a fully PIT tradable backtest**: the team's existing monthly/daily
  universe may condition on future return availability; 5σ Winsorization does
  not repair prices or corporate actions; stock-level turnover, borrow fees,
  execution/financing costs and publication timestamps have not been fully
  audited. Do not claim bias-free returns.
- **Post-hoc benchmark**: 50/50 was suggested after Test inspection. Report
  it as explanatory sensitivity analysis, not a pre-registered investment rule.
- All calculations happen locally. `git push` is **not** run by the pipeline.

## Git preparation (DO NOT PUSH without team review)

Generated `output/` and large temporary intermediates should **not** enter Git.
Confirm repo `.gitignore` excludes `output/`, and stage the source files
explicitly rather than `git add .`:

```bash
git status --short
# Review changes and source file sizes before staging/committing.
```

The market returns snapshot can be committed if course data-sharing policies
allow it; otherwise run `download_market_returns.py` with the documented
Kenneth French source and keep a pinned copy/manifest separately.
