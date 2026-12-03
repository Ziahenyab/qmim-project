# Backtests

| File | Purpose |
| --- | --- |
| `backtest_engine.py` | Daily/monthly Long–Short 20% engine using separate factor, return, and universe files. |
| `backtest.py` | Monthly long-only, equal-weight stock backtest engine. |
| `../models/factor_return.py` | Daily/monthly long-short 20% returns, dated by holding end. |
| `run_technical_backtest.py` | Legacy four-factor runner, including low volatility. |
| `run_backtest.ipynb` | Notebook entry point for the legacy runner. |
| `backtest.ipynb`, `backtest(1).ipynb` | Earlier monthly stock backtests. |
| `direct_portfolio_optimization_readable.ipynb` | Factor-allocation optimization and evaluation. |

From the project root:

```bash
python -m codes.models.factor_return --help
python -m codes.backtest.run_technical_backtest --help
```

```python
from codes.backtest.backtest import FactorBacktester, backtest
from codes.models.factor_return import calculate_factor_return
```

Relative CLI data/output paths resolve from the project root. Notebooks locate
the root from their working directory and work from the root or this folder.
Default outputs go under `output/backtest/`.

`python -m codes.models.factor_return` reads daily/monthly factors from
`data/factors/`, matching base universes and forward returns by signal date.
It saves `data/factor_returns/{freq}_{factor_name}_returns.parquet` with
`date, factor_return`, where `date` is the holding end. The function requires
factor, forward-return, and universe DataFrames. Missing pairs are excluded
before ranking. Each leg holds floor(N/5) stocks; at least 10 eligible stocks
are required per signal date. The command skips initial insufficient-history
dates and unfinished terminal holding periods. Size defaults to `low`, other
factors to `high`; `--direction` overrides this choice.

Legacy runners/notebooks require `stock_signals_with_forward_returns*.parquet`
with their original merged schema. Place one in `data/` or set the input path;
separate signal/return/universe files are not substituted automatically.
Use `backtest_engine.py` for the existing separate files.

## Unified engine

```python
from codes.backtest.backtest_engine import FactorBacktester

engine = FactorBacktester(freq="daily", factor="daily_momentum.parquet")
result = engine.run()
print(result.metrics)
result.plot()
result.save("output/backtest/daily_momentum_base")

monthly = FactorBacktester(freq="monthly", factor="monthly_momentum.parquet").run()
```

Defaults use `data/returns/{freq}_forward_return.parquet` and
`data/universe/universe_base_{freq}.parquet`. Factor basenames resolve in
`data/factors/`. Each input may instead be a DataFrame or explicit file path.

Universe-excluded factor values become NaN before ranking. Each period buys
the best 20% and shorts the worst 20%, with equal weights within each leg
(+1/-1 budgets, gross exposure 2). Tail counts round down, with a minimum of
one stock; ticker order breaks ties. Size uses `run(higher_is_better=False)`.

`result.period_returns` is indexed by signal date and retains actual holding
dates; `short_return` is the shorted stocks' return, so portfolio return is
`long_return - short_return`. `result.holdings` records ranks and weights.
Annualization uses 252/12 periods. Returns exclude costs and financing.

Initial insufficient-history dates and incomplete terminal intervals are
reported in metadata. Internal gaps remain unknown and block metrics/plots.
Default `missing_policy="strict"` preserves unknown selected-stock returns;
`"exclude"` reweights observed stocks separately in each leg. Base-universe
membership uses future-return availability and is an ex-post sample filter.
