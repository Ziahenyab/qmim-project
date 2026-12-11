# Dynamic Factor Timing

Group 8 final project for MATH GR5220, Quantitative Methods in Investment Management, Fall 2026.

The project compares Equal Weight, Factor Momentum, and Dynamic Factor Timing. Models combine five stock-level signals (Momentum, Size, Value, UMR, and Volatility Ratio), then evaluate equal-weight long-short stock portfolios. Factor construction, stock returns, universe construction, model estimation, and backtesting are separate modules.

## Setup and data

Use Python 3.13 (development environment: 3.13.15), Git, and Git LFS. From a terminal:

```bash
git clone https://github.com/Ziahenyab/qmim-project.git
cd qmim-project
git lfs install
git lfs pull
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name qmim-project --display-name "QMIM project"
```

Select the **QMIM project** kernel when running notebooks. On Windows, use `.venv\Scripts\activate` instead of `source`. Git LFS is a separate system tool, not a pip dependency. Large Parquet files must be downloaded as real data, not small LFS pointer text files.

The project uses supplied stock-data snapshots. A raw Polygon/SEC download pipeline is not included in the current code. Access and redistribution permissions must be confirmed with the data contributor; repository availability alone does not establish those permissions. Market source ZIPs and provenance are retained under `data/market_returns/source/`.

## Run the final analysis

With the prepared datasets in place, start Jupyter from the repository root:

```bash
jupyter lab
```

Open **`codes/final_results.ipynb`**, select the project kernel, and run all cells in order. It reads five monthly factor-value files and five monthly factor-return files, plus monthly stock forward returns, universe flags, and market returns. See [data/README.md](data/README.md) for exact paths and schemas.

If the monthly UMR/VR files are absent, first run:

```bash
python -m codes.additional_factors.additional_factors
```

This creates `monthly_umr.parquet`, `monthly_vr.parquet`, and their corresponding `*_returns.parquet` files in `data/factors/` and `data/factor_returns/`. It uses full daily history and the existing monthly return calendar, not stock-specific month-end substitutions.

Optional noninteractive execution, writing a separate executed notebook:

```bash
python -m nbconvert --to notebook --execute codes/final_results.ipynb \
  --ExecutePreprocessor.kernel_name=qmim-project \
  --ExecutePreprocessor.timeout=1800 \
  --output final_results.executed.ipynb --output-dir output/notebooks
```

The final analysis writes `output/backtest/final_results.csv` and five figures:
`cumulative_return.png`, `drawdown.png`, `net_cumulative_return_10bps.png`,
`net_drawdown_10bps.png`, and `sharpe_cost_sensitivity.png`. Rerunning replaces these outputs.

## Fixed final-analysis settings

| Setting | Value |
| --- | --- |
| Holding months | September 2024-October 2026 (26 months) |
| Formation months | August 2024-September 2026 |
| Factor orientation | Momentum +1, Size -1, Value +1, UMR +1, VR -1 |
| Factor Momentum | `M=6`, `standardization=True` |
| Dynamic Factor Timing | `M=18`, `mean_window=12`, `cov_window=36`, `lambda_=1.0` |
| Dynamic fit | Once at August 2024 formation; coefficients then fixed |
| Stock portfolios | Long best 20%, short worst 20%; equal weights; +1/-1 budgets; minimum 10 stocks |
| Costs | 0, 5, 10, 20 bps one-way; base case 10 bps |
| Annualization / risk-free rate | 12 periods per year / zero |

These settings are defined in the final notebook. `codes/models/momentum_tuning.ipynb` and `dynamic_tuning.ipynb` contain the parameter searches; running them is optional for reproducing the fixed final comparison. They use holding-month tuning windows January 2020-July 2024 and January 2023-July 2024, respectively. August 2024 is excluded before the September 2024 test.

## Repository layout

| Location | Purpose |
| --- | --- |
| `codes/original_factors/` | Daily/monthly Size, Value, and Momentum construction |
| `codes/additional_factors/additional_factors.py` | Low volatility, UMR, VR; `main()` saves monthly UMR/VR and returns |
| `codes/universe_and_return/` | Forward/lagging stock returns, base universes, market download |
| `codes/models/` | Factor-return calculation, momentum/dynamic models, tuning notebooks |
| `codes/backtest/` | Reusable engine and daily/monthly example; [usage](codes/backtest/README.md) |
| `codes/final_results.ipynb` | Main final-analysis entry point |
| `data/` | Stock inputs and prepared analysis data; [guide](data/README.md) |
| `deliverables/` | Research and presentation materials |
| `output/` | Generated analysis outputs |

## Optional data rebuilding

Prepared inputs are sufficient to run the final analysis. To rebuild the monthly pipeline from the supplied stock snapshots, run the following **from the repository root**, in order:

```bash
python -m codes.original_factors.factor_construction_monthly
python -m codes.universe_and_return.return_construction
python -m codes.universe_and_return.universe_construction
python -m codes.models.factor_return --factor monthly_momentum.parquet monthly_size.parquet monthly_value.parquet
python -m codes.additional_factors.additional_factors
```

The return script generates both daily and monthly forward/lagging files. Universe generation skips existing files: reconcile or explicitly remove stale universe files before rebuilding them after a return-data change. The other construction commands overwrite their corresponding outputs. Additional-factor generation must see the full stock panel because UMR uses a cross-sectional market mean and winsorization uses cross-sectional quantiles.

For the original daily factors, run `python -m codes.original_factors.factor_construction_daily`, followed by `python -m codes.models.factor_return --factor daily_momentum.parquet daily_size.parquet daily_value.parquet` once daily returns and universes exist.

For market data, `python -m codes.universe_and_return.download_market_returns --offline` re-parses the saved source ZIPs. Omit `--offline` to download updated source files; this can change the sample and should not silently replace frozen inputs.

## Timing, selection, and limitations

- Stock factors, stock forward returns, and universe flags match on signal `date` and `ticker`. Signal t enters on the next trading day. Daily holding ends at t+2; monthly holding ends on the first trading day two calendar months after the signal month.
- Factor-return files use **holding end as `date`**, the point at which that return is available. Model outputs use formation dates. Do not treat realized factor returns as available on their original formation date.
- Base-universe construction uses realized return availability and return bounds (daily [-90%, +100%], monthly [-90%, +200%], inclusive). This is an ex-post filter and creates potential look-ahead/selection bias. Existing universe snapshots are used as supplied unless explicitly rebuilt.
- `calculate_factor_return()` filters complete factor/universe/return pairs **before ranking**, requires at least 10 eligible stocks, and returns two columns. The reusable engine instead ranks active valid signals before excluding missing selected returns; its default minimum is 5. The final notebook explicitly prefilters return availability and uses a minimum of 10. See [factor-return conventions](data/factor_returns/README.md).
- Current additional-factor functions apply daily 1%-99% cross-sectional winsorization when at least 100 values are present, then select requested formation dates. Low volatility defaults to 21 daily returns; UMR uses prior 10-day ranges and a 20-day sum with at least 100 stocks for the market return; VR uses 20/120 daily-return volatility.
- Share-count availability, split adjustment, filing timing, identifier history, and missing/delisting returns remain known data limitations. See the original daily factor module's accepted-limitations notes.
- The final cost model uses target-weight turnover without price drift. Initial entry is charged; borrow fees, financing, and terminal liquidation are omitted. Rank IC uses the common eligible cross-section before portfolio selection.

## Version and verification

The course results freeze was December 3, 2026, 7:00 pm ET. Base source commit: `527e5a7c667d542f03cb41588a9d59c893983014`. Subsequent reproduction work adds the additional-factor `main()` and four monthly UMR/VR files; those additions are not in that base commit. Identify them with the submitted source revision and a change log, and compare regenerated performance with the frozen presentation.

The four new input files have passed schema, date-mapping, and sample-return checks; the final notebook's data-loading assertions passed. A clean-environment installation and a full rerun of the final analysis have not been verified as part of the documentation update. Saved notebook outputs alone do not establish reproducibility.
