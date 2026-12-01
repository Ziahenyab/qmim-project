# Backtests

| File | Purpose |
| --- | --- |
| `backtest.py` | Monthly long-only, equal-weight stock backtest engine. |
| `factor_return.py` | Factor portfolios from separate signal, return, and universe files. |
| `run_technical_backtest.py` | Legacy four-factor runner, including low volatility. |
| `run_backtest.ipynb` | Notebook entry point for the legacy runner. |
| `backtest.ipynb`, `backtest(1).ipynb` | Earlier monthly stock backtests. |
| `direct_portfolio_optimization_readable.ipynb` | Factor-allocation optimization and evaluation. |

From the project root:

```bash
python -m codes.backtest.factor_return --help
python -m codes.backtest.run_technical_backtest --help
```

```python
from codes.backtest.backtest import FactorBacktester, backtest
from codes.backtest.factor_return import factor_return
```

Relative CLI data/output paths resolve from the project root. Notebooks locate
the root from their working directory and work from the root or this folder.
Default outputs go under `output/backtest/`.

Legacy runners/notebooks require `stock_signals_with_forward_returns*.parquet`
with their original merged schema. Place one in `data/` or set the input path;
separate signal/return/universe files are not substituted automatically.
Use `factor_return.py` for the existing separate files.
