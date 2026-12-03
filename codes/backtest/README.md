# Backtests

- `backtest_engine.py`: daily/monthly stock-level factor backtest engine.
- `backtest_example.ipynb`: Momentum example using three DataFrame inputs.

Open the notebook with the project's Python environment and run cells in order.
Set `FREQ = "daily"` or `"monthly"`; all three input files follow this setting:

| Input | Default file | Columns |
| --- | --- | --- |
| Factor | `data/factors/{freq}_momentum.parquet` | `date, ticker, value` |
| Return | `data/returns/{freq}_forward_return.parquet` | `date, ticker, holding_begin, holding_end, forward_return` |
| Universe | `data/universe/universe_base_{freq}.parquet` | `date, ticker, in_universe` |

All inputs match by signal `date` and `ticker`. The engine also accepts file
paths; omitted return/universe inputs use the frequency-specific defaults.

```python
from codes.backtest.backtest_engine import FactorBacktester

engine = FactorBacktester(
    freq="daily",
    factor=factor_df,
    forward_return=return_df,
    universe=universe_df,
)
result = engine.run(missing_policy="exclude", name="Daily Momentum LS20")
display(result.metrics)
result.plot()
```

The engine removes inactive/unmatched universe rows and missing factor values
before ranking. It buys the best 20% and shorts the worst 20%, equal-weighted
within each leg (+1/-1 budgets). Tail counts round down, with a minimum of one;
ticker order breaks ties. Size uses `higher_is_better=False`.

Only `missing_policy="exclude"` is supported: missing selected stock returns
are removed after selection and each observed leg is reweighted. `min_stocks`
defaults to 5 and counts valid factor signals within the active universe.
Initial insufficient-history dates and unfinished holding periods are skipped;
later insufficient signals or an entirely unobserved leg leave NaN returns,
which block metrics and plots. The base universe uses future-return availability.

`result.period_returns` is indexed by signal date and includes holding dates,
leg returns, `gross_return`, coverage, wealth, and drawdown. `result.holdings`
contains selected stocks, weights, and contributions. Metrics use 252/12 periods
per year. Supplied holding intervals are used without another shift; returns
exclude trading costs and financing. Charts use holding-end dates.

Optional exports (relative paths resolve from the project root):

```python
result.save("output/backtest/daily_momentum_base")
result.plot(save_path="output/backtest/daily_momentum_base/performance.png")
```

`save()` writes period returns and holdings as Parquet, metrics as CSV, and
metadata as JSON. `codes/models/factor_return.py` separately produces two-column
factor-return series dated by holding end; its filtering rules differ from this engine.
