"""Daily/monthly Long Short 20% backtests using separate prepared inputs.

Factor: date, ticker, value. 
Universe: date, ticker, in_universe.
Return: date, ticker, holding_begin, holding_end, forward_return.

Dates are signal dates; P&L uses the supplied holding intervals, without shifts.
Long/short budgets are +1/-1 (gross exposure 2), before costs and financing.

    engine = FactorBacktester(freq="daily", factor="daily_momentum.parquet")
    result = engine.run()
    print(result.metrics)

Basename inputs resolve within data/factors, data/returns, or data/universe.
Other relative paths resolve from the project root. Importing performs no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from codes._paths import PROJECT_ROOT, project_path

__all__ = ["FactorBacktester", "BacktestResult"]
Input = pd.DataFrame | str | Path


def _date_values(values, name: str, *, allow_missing: bool = False):
    dates = pd.to_datetime(values, errors="raise")
    if dates.dt.tz is not None or not dates.equals(dates.dt.normalize()):
        raise ValueError(f"{name} must contain timezone-naive dates without intraday times")
    if not allow_missing and dates.isna().any():
        raise ValueError(f"{name} cannot be missing")
    return dates


def _keys(frame: pd.DataFrame) -> pd.DataFrame:
    frame["date"] = _date_values(frame["date"], "date")
    identifiers = frame["ticker"].unique()
    if any(not isinstance(t, str) or not t or t != t.strip() for t in identifiers):
        raise ValueError("ticker must contain nonempty strings without surrounding whitespace")
    frame["ticker"] = pd.Categorical(frame["ticker"])
    if frame.duplicated(["date", "ticker"]).any():
        raise ValueError("Duplicate date/ticker keys")
    if frame.empty:
        raise ValueError("Input data is empty")
    return frame


@dataclass
class BacktestResult:
    """Formation-date performance, selected holdings, metrics, and metadata."""

    period_returns: pd.DataFrame
    holdings: pd.DataFrame
    metadata: dict
    periods_per_year: int
    annual_risk_free_rate: float = 0.0

    def _complete_returns(self) -> pd.Series:
        returns = self.period_returns["gross_return"]
        if returns.isna().any():
            raise ValueError(
                "Unknown portfolio returns remain. Inspect period_returns/status; "
                "metrics and plots do not skip missing periods."
            )
        if returns.le(-1).any():
            raise ValueError("Portfolio equity reaches zero or below; compounded metrics are undefined")
        return returns

    @property
    def metrics(self) -> pd.Series:
        """Annualization uses 252 daily or 12 monthly holding periods."""
        r = self._complete_returns()
        p, n = self.periods_per_year, len(r)
        vol = r.std(ddof=1) * np.sqrt(p) if n > 1 else np.nan
        rf = (1 + self.annual_risk_free_rate) ** (1 / p) - 1
        terminal = (1 + r).prod()
        return pd.Series({
            "periods": n,
            "total_return": terminal - 1,
            "cagr": terminal ** (p / n) - 1,
            "annualized_mean_return": r.mean() * p,
            "annualized_volatility": vol,
            "sharpe_ratio": (r.mean() - rf) * p / vol if np.isfinite(vol) and vol > 0 else np.nan,
            "maximum_drawdown": self.period_returns["drawdown"].min(),
            "positive_period_fraction": r.gt(0).mean(),
            "average_selected_stocks": self.period_returns["selected_stocks"].mean(),
            "average_observed_stocks": self.period_returns["observed_stocks"].mean(),
            "average_missing_target_weight": self.period_returns["missing_target_weight"].mean(),
            "periods_with_exclusions": self.period_returns["excluded_stocks"].gt(0).sum(),
        }, name=self.metadata["name"])

    def plot(self, *, save_path: str | Path | None = None):
        """Plot wealth and drawdown at actual holding-end dates."""
        self._complete_returns()
        import matplotlib.pyplot as plt

        periods = self.period_returns
        dates = pd.DatetimeIndex([periods["holding_begin"].iloc[0], *periods["holding_end"]])
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        axes[0].plot(dates, [1.0, *periods["wealth"]], label=self.metadata["name"])
        axes[0].set_ylabel("Growth of 1 (gross)")
        axes[0].legend()
        axes[1].fill_between(dates, [0.0, *periods["drawdown"]], 0, alpha=0.35)
        axes[1].set_ylabel("Drawdown")
        axes[1].set_xlabel("Holding end")
        for ax in axes:
            ax.grid(alpha=0.25)
        fig.suptitle(f"{self.metadata['freq'].title()} Long Short factor backtest")
        fig.tight_layout()
        if save_path is not None:
            path = project_path(save_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=160, bbox_inches="tight")
        return fig

    def save(self, output_dir: str | Path) -> None:
        """Save performance, holdings, metrics, and run settings."""
        metrics = self.metrics
        output = project_path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        self.period_returns.reset_index().to_parquet(output / "period_returns.parquet", index=False)
        self.holdings.to_parquet(output / "holdings.parquet", index=False)
        metrics.to_csv(output / "metrics.csv", header=True)
        (output / "metadata.json").write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")


class FactorBacktester:
    """Mask by universe, rank signals, then evaluate equal-weight long/short legs."""

    def __init__(
        self,
        freq: str = "daily",
        factor: Input | None = None,
        forward_return: Input | None = None,
        universe: Input | None = None,
        *,
        data_dir: str | Path | None = None,
    ):
        if freq not in {"daily", "monthly"}:
            raise ValueError("freq must be 'daily' or 'monthly'")
        self.freq = freq
        self.factor = factor
        self.data_dir = project_path(data_dir) if data_dir is not None else PROJECT_ROOT / "data"
        self.periods_per_year = 252 if freq == "daily" else 12
        self._default_universe = universe is None
        self._return_source = self._source(forward_return, "returns", f"{freq}_forward_return.parquet")
        self._universe_source = self._source(universe, "universe", f"universe_base_{freq}.parquet")
        self.forward_return = _keys(self._read(self._return_source, [
            "date", "ticker", "holding_begin", "holding_end", "forward_return",
        ]))
        self.universe = _keys(self._read(self._universe_source, ["date", "ticker", "in_universe"]))
        flags = self.universe["in_universe"]
        if (flags.notna() & ~flags.isin([True, False, 0, 1])).any():
            raise ValueError("in_universe must be Boolean or 0/1; missing flags are False")
        self.universe["in_universe"] = flags.astype("boolean").fillna(False).astype(bool)
        r = self.forward_return
        r["forward_return"] = pd.to_numeric(r["forward_return"], errors="raise").astype(float)
        if np.isinf(r["forward_return"]).any() or r["forward_return"].dropna().lt(-1).any():
            raise ValueError("Stock forward returns must be finite or missing, and cannot be below -100%")
        for column in ("holding_begin", "holding_end"):
            r[column] = _date_values(r[column], column, allow_missing=True)
        if (r["holding_begin"].notna() & r["holding_begin"].le(r["date"])).any():
            raise ValueError("holding_begin must be after signal date")
        if (r["holding_end"].notna() & (
            r["holding_begin"].isna() | r["holding_end"].le(r["holding_begin"])
        )).any():
            raise ValueError("holding_end must be after holding_begin")
        if r.groupby("date")[["holding_begin", "holding_end"]].nunique(dropna=False).gt(1).any().any():
            raise ValueError("All stocks on one signal date must share the same holding interval")
        self._schedule = r[["date", "holding_begin", "holding_end"]].drop_duplicates("date").set_index("date").sort_index()
        self._check_frequency()

    def _source(self, value: Input | None, folder: str, default: str | None = None):
        if isinstance(value, pd.DataFrame):
            return value
        path = Path(default if value is None else value).expanduser()
        return self.data_dir / folder / path if path.parent == Path(".") else project_path(path)

    @staticmethod
    def _read(source: pd.DataFrame | Path, columns: list[str]) -> pd.DataFrame:
        if isinstance(source, pd.DataFrame):
            absent = sorted(set(columns) - set(source.columns))
            if absent:
                raise ValueError(f"Missing columns: {absent}")
            return source[columns].copy()
        return pd.read_parquet(source, columns=columns)

    def _check_frequency(self):
        schedule = self._schedule
        dates = pd.Series(schedule.index, index=schedule.index)
        if self.freq == "monthly":
            if schedule.index.to_period("M").duplicated().any():
                raise ValueError("Monthly returns need one signal date per calendar month")
            for column, offset in (("holding_begin", 1), ("holding_end", 2)):
                known = schedule[column].notna()
                if not schedule.loc[known, column].dt.to_period("M").eq(
                    dates.loc[known].dt.to_period("M") + offset
                ).all():
                    raise ValueError("Monthly intervals must follow the next-month/next-next-month convention")
        else:
            for column, offset in (("holding_begin", 1), ("holding_end", 2)):
                expected = dates.shift(-offset)
                known = expected.notna() & schedule[column].notna()
                if not schedule.loc[known, column].eq(expected.loc[known]).all():
                    raise ValueError("Daily returns must use signal t, entry t+1, exit t+2")
        complete = schedule.dropna()
        if complete.empty:
            raise ValueError("No complete holding intervals")
        if schedule.loc[:complete.index.max(), "holding_end"].isna().any():
            raise ValueError("Unknown holding intervals inside the sample")
        if (complete["holding_begin"].shift(-1) < complete["holding_end"]).any():
            raise ValueError("Overlapping holding intervals cannot be compounded as consecutive periods")
        next_begin = complete["holding_begin"].shift(-1)
        if (next_begin.notna() & next_begin.ne(complete["holding_end"])).any():
            raise ValueError("Holding intervals must be consecutive; missing periods cannot be skipped")

    def mask_factors(self, factor: Input | None = None) -> pd.DataFrame:
        """Return date/ticker/value/in_universe, with excluded values set to NaN."""
        factor = self.factor if factor is None else factor
        if factor is None:
            raise ValueError("Provide factor in the constructor or run()")
        source = self._source(factor, "factors")
        frame = _keys(self._read(source, ["date", "ticker", "value"]))
        frame["value"] = pd.to_numeric(frame["value"], errors="raise").astype(float)
        if np.isinf(frame["value"]).any():
            raise ValueError("Factor values must be finite or missing")
        dates = pd.DatetimeIndex(frame["date"].unique())
        if self.freq == "monthly" and dates.to_period("M").duplicated().any():
            raise ValueError("Use monthly factor signals with monthly frequency")
        if not dates.isin(self._schedule.index).all():
            raise ValueError("Factor signal dates must match the return calendar exactly")
        frame = frame.merge(self.universe, on=["date", "ticker"], how="left", validate="one_to_one")
        frame["in_universe"] = frame["in_universe"].astype("boolean").fillna(False).astype(bool)
        frame["value"] = frame["value"].where(frame["in_universe"])
        return frame

    def run(
        self,
        factor: Input | None = None,
        *,
        higher_is_better: bool = True,
        top_fraction: float = 0.20,
        min_stocks: int = 5,
        missing_policy: str = "strict",
        annual_risk_free_rate: float = 0.0,
        name: str | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> BacktestResult:
        """Backtest both tails. start/end bound signal dates; internal gaps remain NaN.

        Tail count is max(1, floor(valid stocks * top_fraction)); ticker breaks ties.
        strict keeps a period unknown if any selected return is missing. exclude
        reweights observed stocks within each leg, retaining +1/-1 budgets.
        """
        if not isinstance(higher_is_better, (bool, np.bool_)):
            raise ValueError("higher_is_better must be Boolean")
        if not np.isfinite(top_fraction) or not 0 < top_fraction <= 0.5:
            raise ValueError("top_fraction must be in (0, 0.5]")
        if not isinstance(min_stocks, int) or isinstance(min_stocks, bool) or min_stocks < 2:
            raise ValueError("min_stocks must be an integer >= 2")
        if missing_policy not in {"strict", "exclude"}:
            raise ValueError("missing_policy must be 'strict' or 'exclude'")
        if not np.isfinite(annual_risk_free_rate) or annual_risk_free_rate <= -1:
            raise ValueError("annual_risk_free_rate must be finite and greater than -1")
        masked = self.mask_factors(factor)
        dates = self._schedule.index
        dates = dates[(dates >= masked["date"].min()) & (dates <= masked["date"].max())]
        if start is not None:
            dates = dates[dates >= pd.Timestamp(start)]
        if end is not None:
            upper = pd.Period(end, freq="M").end_time.normalize() if len(str(end)) == 7 else pd.Timestamp(end)
            dates = dates[dates <= upper]
        incomplete = dates[self._schedule.loc[dates, "holding_end"].isna()]
        dates = dates.difference(incomplete).sort_values()
        if dates.empty:
            raise ValueError("No complete holding periods in the requested range")
        counts = masked.groupby("date")["value"].count().reindex(dates, fill_value=0)
        ready = np.flatnonzero(counts.to_numpy() >= min_stocks)
        if not len(ready):
            raise ValueError("No dates have enough valid factors after universe masking")
        warmup, dates = dates[:ready[0]], dates[ready[0]:]
        signals = masked.loc[masked["date"].isin(dates) & masked["value"].notna()].copy()
        del masked
        signals = signals.sort_values(["ticker", "date"], kind="stable")
        groups = signals.groupby("date", sort=False)
        n = groups["value"].transform("size")
        k = np.floor(n * top_fraction).clip(lower=1)
        rank = groups["value"].rank(method="first", ascending=not higher_is_better)
        selected = (n >= min_stocks) & ((rank <= k) | (rank > n - k))
        signals["rank"] = rank
        signals["score"] = (n - rank + 1) / n
        signals["side"] = np.where(rank <= k, "long", "short")
        signals["target_weight"] = np.where(rank <= k, 1 / k, -1 / k)
        holdings = signals.loc[selected].merge(
            self.forward_return[["date", "ticker", "forward_return"]],
            on=["date", "ticker"], how="left", validate="one_to_one",
        )
        del signals
        for column in ("holding_begin", "holding_end"):
            holdings[column] = holdings["date"].map(self._schedule[column])
        holdings["observed"] = holdings["forward_return"].notna()
        holdings["effective_weight"] = holdings["target_weight"]
        if missing_policy == "exclude":
            observed = holdings.groupby(["date", "side"])["observed"].transform("sum")
            sign = np.where(holdings["side"].eq("long"), 1.0, -1.0)
            holdings["effective_weight"] = np.where(
                holdings["observed"], sign / observed.replace(0, np.nan), 0.0,
            )
            if not holdings["observed"].all():
                warnings.warn("Missing selected returns excluded and leg weights rescaled; inspect coverage.", stacklevel=2)
        holdings["contribution"] = holdings["effective_weight"] * holdings["forward_return"]
        periods = self._schedule.loc[dates].copy()
        periods["eligible_stocks"] = counts.reindex(dates)
        for side in ("long", "short"):
            leg = holdings.loc[holdings["side"].eq(side)].groupby("date")
            periods[f"{side}_selected"] = leg.size().reindex(dates, fill_value=0)
            periods[f"{side}_observed"] = leg["observed"].sum().reindex(dates, fill_value=0)
            leg_return = leg["forward_return"].mean().reindex(dates)
            if missing_policy == "strict":
                leg_return = leg_return.where(periods[f"{side}_observed"].eq(periods[f"{side}_selected"]))
            periods[f"{side}_return"] = leg_return
        periods["gross_return"] = periods["long_return"] - periods["short_return"]
        periods["selected_stocks"] = periods["long_selected"] + periods["short_selected"]
        periods["observed_stocks"] = periods["long_observed"] + periods["short_observed"]
        periods["excluded_stocks"] = periods["selected_stocks"] - periods["observed_stocks"]
        periods["coverage"] = periods["observed_stocks"] / periods["selected_stocks"].replace(0, np.nan)
        periods["missing_target_weight"] = 1 - periods["coverage"]
        periods["status"] = np.select(
            [periods["selected_stocks"].eq(0), periods["gross_return"].isna(), periods["excluded_stocks"].gt(0)],
            ["insufficient_signals", "missing_selected_returns", "reweighted"], default="ok",
        )
        periods["wealth"] = (1 + periods["gross_return"]).cumprod(skipna=False)
        peak = periods["wealth"].cummax(skipna=False).clip(lower=1.0)
        periods["drawdown"] = periods["wealth"] / peak - 1
        chosen = self.factor if factor is None else factor
        label = Path(chosen).stem if isinstance(chosen, (str, Path)) else "Factor"
        metadata = {
            "name": name or label, "freq": self.freq, "method": "long_short",
            "top_fraction": top_fraction, "higher_is_better": bool(higher_is_better),
            "min_stocks": min_stocks, "missing_policy": missing_policy,
            "annual_risk_free_rate": annual_risk_free_rate,
            "periods_per_year": self.periods_per_year, "long_budget": 1.0, "short_budget": -1.0,
            "gross_only": True, "factor_source": self._description(self._source(chosen, "factors")),
            "return_source": self._description(self._return_source),
            "universe_source": self._description(self._universe_source),
            "universe_rule": "forward-return availability (ex post)" if self._default_universe else "supplied membership",
            "excluded_warmup_dates": [str(d.date()) for d in warmup],
            "excluded_incomplete_dates": [str(d.date()) for d in incomplete],
            "execution_assumption": "Supplied holding_begin/holding_end and forward_return; no additional shift",
            "tie_break": "ticker ascending",
        }
        self.result = BacktestResult(
            periods, holdings.sort_values(["date", "ticker"]).reset_index(drop=True),
            metadata, self.periods_per_year, annual_risk_free_rate,
        )
        return self.result

    @staticmethod
    def _description(source) -> str:
        return "DataFrame" if isinstance(source, pd.DataFrame) else str(source)
