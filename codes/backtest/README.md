# Backtest engine

- `backtest_engine.py`: reusable daily/monthly stock-level long-short engine.
- `backtest_example.ipynb`: Momentum example with DataFrame inputs; set `FREQ` to `daily` or `monthly`.

For the final five-factor strategy comparison, use `codes/final_results.ipynb` instead. See the [project README](../../README.md) for setup and data preparation.

## Inputs and example

| Input | Columns | Default location |
| --- | --- | --- |
| Factor | `date, ticker, value` | `data/factors/` for a filename |
| Stock return | `date, ticker, holding_begin, holding_end, forward_return` | `data/returns/{freq}_forward_return.parquet` |
| Universe | `date, ticker, in_universe` | `data/universe/universe_base_{freq}.parquet` |

From the repository root, or after the notebook has located it:

```python
import pandas as pd
from codes.backtest.backtest_engine import FactorBacktester

factor_df = pd.read_parquet("data/factors/daily_momentum.parquet")
return_df = pd.read_parquet("data/returns/daily_forward_return.parquet")
universe_df = pd.read_parquet("data/universe/universe_base_daily.parquet")
engine = FactorBacktester(freq="daily", factor=factor_df,
                         forward_return=return_df, universe=universe_df)
result = engine.run(top_fraction=0.20, min_stocks=10,
                    missing_policy="exclude", name="Daily Momentum LS20")
print(result.metrics)
result.plot()
```

Inputs may also be paths. Omitting returns/universe loads frequency-specific defaults. Relative engine paths resolve from the project root. Size and VR use `higher_is_better=False`; Momentum, Value, UMR use `True`. All three input dates are signal dates; supplied holding intervals are used without another shift. Start/end bounds apply to signal dates.

## Selection and missing data

The engine removes inactive/unmatched universe rows and missing signals, ranks the remaining stocks, and selects the best/worst fraction. Equal-weight long/short budgets are +1/-1. Tail counts round down, with a minimum of one; ticker order breaks ties.

Only `missing_policy="exclude"` is supported. Missing selected stock returns are excluded **after ranking**, with each observed leg reweighted. The engine's default `min_stocks` is 5 and counts valid active factor signals. Initial warmup and unfinished terminal intervals are skipped. Later insufficient signals or an entirely unobserved leg leave NaN portfolio returns; metrics/plots refuse to skip them.

The final notebook explicitly filters forward-return availability before passing its universe to this engine and uses `min_stocks=10`. Base-universe construction also uses realized-return bounds; both are ex-post filters. This differs from `calculate_factor_return()`, which requires all three DataFrames and filters complete pairs before ranking, raising on fewer than 10 eligible stocks.

## Results

- `result.period_returns`: indexed by **signal date**, with holding dates, leg returns, gross return, coverage, wealth, and drawdown.
- `result.holdings`: selected stocks, factor values, ranks, target/effective weights, and return contributions.
- `result.metrics`: cumulative return, CAGR, annualized mean/volatility, Sharpe, drawdown, and coverage statistics.
- `result.metadata`: settings and omitted dates.

Annualization uses 252/12 periods, with zero risk-free rate by default. Charts use holding-end dates. The engine itself excludes costs and financing; cost analysis is implemented separately in the final notebook.

```python
result.save("output/backtest/daily_momentum_base")
result.plot(save_path="output/backtest/daily_momentum_base/performance.png")
```

`save()` writes period returns and holdings as Parquet, metrics as CSV, and settings as JSON. It creates the directory and replaces existing files; PNG export is separate. The two-column files under `data/factor_returns/` are dated by holding end, unlike the engine's signal-date performance index.
