from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd

__all__ = [
    "low_volatility_factor",
    "umr_factor",
    "volatility_ratio_factor",
]

def _positive_int(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _dates(values, name):
    dates = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))
    if dates.hasnans or dates.tz is not None:
        raise ValueError(f"{name} must contain nonmissing, timezone-naive dates")
    return dates.normalize().unique().sort_values()


def _prepare(daily, price_columns, trading_calendar):
    if not isinstance(daily, pd.DataFrame):
        raise TypeError("daily must be a DataFrame")
    columns = ["date", "ticker", *price_columns]
    if not set(columns).issubset(daily.columns):
        raise ValueError(f"daily must contain {columns}")
    d = daily[columns].copy()
    if d.empty or d[["date", "ticker"]].isna().any().any():
        raise ValueError("Empty input or missing date/ticker")
    dates = pd.to_datetime(d["date"], errors="raise")
    if dates.isna().any() or dates.dt.tz is not None:
        raise ValueError("Use nonmissing, timezone-naive dates")
    d["date"] = dates.dt.normalize()
    d["ticker"] = d["ticker"].astype("string").str.strip()
    if d["ticker"].eq("").any() or d.duplicated(["date", "ticker"]).any():
        raise ValueError("Blank ticker or duplicate date/ticker")
    for column in price_columns:
        price = pd.to_numeric(d[column], errors="coerce")
        d[column] = price.where(np.isfinite(price) & price.gt(0))
    d = d.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    calendar = (_dates(d["date"], "date") if trading_calendar is None
                else _dates(trading_calendar, "trading_calendar"))
    if not d["date"].isin(calendar).all():
        raise ValueError("Observed dates outside trading_calendar")
    sessions = pd.Series(np.arange(len(calendar)), index=calendar)
    d["session_id"] = d["date"].map(sessions)
    return d, calendar


def _daily_returns(d):
    g = d.groupby("ticker", sort=False)
    returns = d["adj_close"] / g["adj_close"].shift(1) - 1
    consecutive = d["session_id"] - g["session_id"].shift(1) == 1
    return returns.where(consecutive & np.isfinite(returns))


def _output(d, value, formation_dates, calendar):
    result = d[["date", "ticker"]].copy()
    result["value"] = value.replace([np.inf, -np.inf], np.nan).astype(float)

    g = result.groupby("date")["value"]
    lower = g.transform("quantile", 0.01)
    upper = g.transform("quantile", 0.99)
    valid = g.transform("count") >= 100
    result["value"] = result["value"].where(
        ~valid, result["value"].clip(lower, upper))

    if formation_dates is not None:
        dates = _dates(formation_dates, "formation_dates")
        if not dates.isin(calendar).all():
            raise ValueError("Formation dates outside trading_calendar")
        result = result.loc[result["date"].isin(dates)]

    return result.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)

def low_volatility_factor(
    daily: pd.DataFrame, *, window=21, annualization=252,
    formation_dates=None, trading_calendar=None,
) -> pd.DataFrame:
    """Negative annualized sample volatility; input: date, ticker, adj_close.

    Requires window+1 consecutive session prices; missing history stays NaN.
    """
    _positive_int(window, "window", 2)
    if not np.isfinite(annualization) or annualization <= 0:
        raise ValueError("annualization must be positive and finite")
    d, calendar = _prepare(daily, ["adj_close"], trading_calendar)
    returns = _daily_returns(d)
    volatility = returns.groupby(d["ticker"], sort=False).transform(
        lambda x: x.rolling(window, min_periods=window).std(ddof=1))
    return _output(d, -volatility * np.sqrt(annualization), formation_dates, calendar)


def umr_factor(
    daily: pd.DataFrame, *, range_window=10, return_window=20,
    min_market_stocks=100, formation_dates=None, trading_calendar=None,
) -> pd.DataFrame:
    """Sum range-weighted excess returns; input: date, ticker, adj_close, high, low.

    Excess returns subtract the supplied panel's daily equal-weight return.
    Weight = (prior mean log(high/low) - today's range) / their sum.
    """
    for name, value in (("range_window", range_window), ("return_window", return_window),
                        ("min_market_stocks", min_market_stocks)):
        _positive_int(value, name)
    d, calendar = _prepare(daily, ["adj_close", "high", "low"], trading_calendar)
    returns = _daily_returns(d)
    returns = returns.where(returns > -1)
    market = returns.groupby(d["date"])
    excess = returns - market.transform("mean").where(
        market.transform("count") >= min_market_stocks)
    price_range = np.log(d["high"] / d["low"]).where(d["high"] >= d["low"])
    price_range = price_range.replace([np.inf, -np.inf], np.nan)
    g = d.groupby("ticker", sort=False)
    baseline = price_range.groupby(d["ticker"], sort=False).transform(
        lambda x: x.shift(1).rolling(range_window, min_periods=range_window).mean())
    baseline = baseline.where(
        d["session_id"] - g["session_id"].shift(range_window) == range_window)
    denominator = baseline + price_range
    weight = ((baseline - price_range) / denominator).mask(denominator == 0, 0)
    weighted = (weight * excess).replace([np.inf, -np.inf], np.nan)
    value = weighted.groupby(d["ticker"], sort=False).transform(
        lambda x: x.rolling(return_window, min_periods=return_window).sum())
    value = value.where(
        d["session_id"] - g["session_id"].shift(return_window - 1) == return_window - 1)
    return _output(d, value, formation_dates, calendar)


def volatility_ratio_factor(
    daily: pd.DataFrame, *, short_window=20, long_window=120,
    formation_dates=None, trading_calendar=None,
) -> pd.DataFrame:
    """Short/long sample volatility ratio; input: date, ticker, adj_close."""
    _positive_int(short_window, "short_window", 2)
    _positive_int(long_window, "long_window", 2)
    if short_window >= long_window:
        raise ValueError("Require short_window < long_window")
    d, calendar = _prepare(daily, ["adj_close"], trading_calendar)
    returns = _daily_returns(d).groupby(d["ticker"], sort=False)
    short_vol = returns.transform(
        lambda x: x.rolling(short_window, min_periods=short_window).std(ddof=1))
    long_vol = returns.transform(
        lambda x: x.rolling(long_window, min_periods=long_window).std(ddof=1))
    value = (short_vol / long_vol).where(long_vol > 0)
    return _output(d, value, formation_dates, calendar)

def main() -> None:
    """Save monthly UMR/VR signals and holding-end-dated long-short returns."""
    from pathlib import Path
    import sys
    from tempfile import TemporaryDirectory

    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from codes.models.factor_return import calculate_factor_return

    data = root / "data"
    forward = pd.read_parquet(data / "returns/monthly_forward_return.parquet")
    universe = pd.read_parquet(data / "universe/universe_base_monthly.parquet")
    forward["date"] = pd.to_datetime(forward["date"]).dt.normalize()
    forward["holding_end"] = pd.to_datetime(forward["holding_end"]).dt.normalize()
    universe["date"] = pd.to_datetime(universe["date"]).dt.normalize()
    formation_dates = forward["date"].drop_duplicates().sort_values()
    last_complete = forward.loc[forward["holding_end"].notna(), "date"].max()
    eligible = forward.loc[np.isfinite(forward["forward_return"]), ["date", "ticker"]].merge(
        universe.loc[universe["in_universe"].eq(True), ["date", "ticker"]],
        on=["date", "ticker"], validate="one_to_one")
    daily = pd.read_parquet(data / "stock_data/stock_daily.parquet",
                            columns=["date", "ticker", "adj_close", "high", "low"])
    print(f"Loaded {len(daily):,} daily rows; calculating on full stock history.", flush=True)
    factor_dir, return_dir = data / "factors", data / "factor_returns"
    factor_dir.mkdir(parents=True, exist_ok=True)
    return_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    with TemporaryDirectory(prefix="monthly_additional_", dir=factor_dir) as temporary:
        for name, calculator, direction in (
            ("umr", umr_factor, "high"),
            ("vr", volatility_ratio_factor, "low"),
        ):
            factor = calculator(daily, formation_dates=formation_dates)
            counts = factor.loc[np.isfinite(factor["value"])].merge(
                eligible, on=["date", "ticker"], validate="one_to_one").groupby("date").size()
            ready = counts[counts >= 10]
            if ready.empty:
                raise ValueError(f"{name}: no date has at least 10 eligible stocks")
            first = ready.index.min()
            selected = factor.loc[factor["date"].between(first, last_complete)]
            returns = calculate_factor_return(selected, forward, universe,
                                               direction=direction, min_stocks=10)
            returns = returns.dropna(subset=["factor_return"])
            for filename, frame, destination in (
                (f"monthly_{name}.parquet", factor, factor_dir),
                (f"monthly_{name}_returns.parquet", returns, return_dir),
            ):
                staged = Path(temporary) / filename
                frame.to_parquet(staged, index=False, compression="zstd")
                pending.append((staged, destination / filename))
            print(f"{name}: {len(factor):,} signal rows, {len(returns)} return periods; "
                  f"direction={direction}; skipped {(formation_dates < first).sum()} warmup "
                  f"and {(formation_dates > last_complete).sum()} incomplete dates", flush=True)
        for staged, destination in pending:
            staged.replace(destination)
            print(f"Saved {destination.relative_to(root)}", flush=True)


if __name__ == "__main__":
    main()
