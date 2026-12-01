"""Calculate adjusted-close returns with entry one session after the signal.

Run this file to save daily and calendar-month returns in ``data/returns``.
"""

from numbers import Integral

import numpy as np
import pandas as pd

__all__ = ["calculate_forward_returns"]

OUTPUT_COLUMNS = ["date", "ticker", "holding_end", "holding_begin", "forward_return"]


def _dates(values, name: str) -> pd.DatetimeIndex:
    """Require nonmissing, timezone-naive daily dates."""
    dates = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))
    if dates.hasnans or dates.tz is not None:
        raise ValueError(f"{name} must contain nonmissing, timezone-naive dates")
    if not dates.equals(dates.normalize()):
        raise ValueError(f"{name} must contain dates without intraday timestamps")
    return dates


def _holding_schedule(calendar: pd.DatetimeIndex, forecast_period) -> pd.DataFrame:
    schedule = pd.DataFrame({"date": calendar})
    schedule["holding_begin"] = schedule["date"].shift(-1)
    if isinstance(forecast_period, Integral) and not isinstance(forecast_period, bool):
        if forecast_period < 1:
            raise ValueError("forecast_period must be a positive integer or '1M'")
        # Signal t -> entry t+1 -> exit t+1+N.
        schedule["holding_end"] = schedule["date"].shift(-(int(forecast_period) + 1))
    elif isinstance(forecast_period, str) and forecast_period.upper() == "1M":
        months = calendar.to_period("M")
        first_sessions = pd.Series(calendar, index=months).groupby(level=0).first()
        # Confirm month-end using the next session; omit an unconfirmed final date.
        is_month_end = schedule["holding_begin"].notna() & (
            schedule["date"].dt.to_period("M")
            != schedule["holding_begin"].dt.to_period("M")
        )
        schedule = schedule.loc[is_month_end].copy()
        exit_months = schedule["date"].dt.to_period("M") + 2
        schedule["holding_end"] = exit_months.map(first_sessions)
    else:
        raise ValueError("forecast_period must be a positive integer or '1M'")
    return schedule


def calculate_forward_returns(
    stock_daily: pd.DataFrame,
    forecast_period: int | str = 1,
    *,
    trading_calendar=None,
) -> pd.DataFrame:
    """Return date, ticker, holding_end, holding_begin, and forward_return.

    Input requires date, ticker, adj_close. Integer N uses entry t+1 and
    exit t+1+N on every signal date. "1M" uses month-end signals and holds
    from the next month's first session to the following month's first session.
    Prices match exact dates; missing/invalid endpoints yield NaN.
    Calendar defaults to all input dates; pass the full calendar for stock subsets.
    """
    required = ["date", "ticker", "adj_close"]
    absent = sorted(set(required) - set(stock_daily.columns))
    if absent:
        raise ValueError(f"Missing daily columns: {absent}")
    daily = stock_daily[required].copy()
    daily["date"] = _dates(daily["date"], "stock_daily.date")
    if daily["ticker"].isna().any() or not daily["ticker"].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise ValueError("ticker must contain nonempty strings")
    if daily.duplicated(["date", "ticker"]).any():
        raise ValueError("Duplicate daily date/ticker keys")
    daily["adj_close"] = pd.to_numeric(daily["adj_close"], errors="raise").astype(float)
    calendar = (
        pd.DatetimeIndex(daily["date"].unique()).sort_values()
        if trading_calendar is None
        else _dates(trading_calendar, "trading_calendar").unique().sort_values()
    )
    if not daily["date"].isin(calendar).all():
        raise ValueError("trading_calendar must include every stock_daily date")
    schedule = _holding_schedule(calendar, forecast_period)
    result = daily[["date", "ticker"]].merge(
        schedule, on="date", how="inner", validate="many_to_one"
    )
    prices = daily.set_index(["date", "ticker"])["adj_close"]

    def endpoint_prices(column: str) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([result[column], result["ticker"]])
        return prices.reindex(keys).to_numpy(dtype=float)

    entry = endpoint_prices("holding_begin")
    exit_price = endpoint_prices("holding_end")
    valid = np.isfinite(entry) & (entry > 0) & np.isfinite(exit_price) & (exit_price > 0)
    returns = np.full(len(result), np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        returns[valid] = exit_price[valid] / entry[valid] - 1.0
    returns[~np.isfinite(returns)] = np.nan
    result["forward_return"] = returns
    return result[OUTPUT_COLUMNS].sort_values(["date", "ticker"]).reset_index(drop=True)


def main() -> None:
    """Save daily/monthly returns in ticker batches."""
    from contextlib import ExitStack
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq

    project_root = Path(__file__).resolve().parents[1]
    source = project_root / "data" / "stock_data_new" / "stock_daily.parquet"
    output_dir = project_root / "data" / "returns"
    if not source.is_file():
        raise FileNotFoundError(f"Missing input data: {source}")

    calendar = pd.DatetimeIndex(pd.to_datetime(
        pq.read_table(source, columns=["date"])["date"].unique().to_pylist()
    )).sort_values()
    tickers = pq.read_table(source, columns=["ticker"])["ticker"].unique().to_pylist()
    if not tickers or any(ticker is None for ticker in tickers):
        raise ValueError("Daily input must contain nonmissing ticker identifiers")
    tickers = sorted(tickers)
    output_dir.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([
        ("date", pa.timestamp("ns")), ("ticker", pa.string()),
        ("holding_end", pa.timestamp("ns")), ("holding_begin", pa.timestamp("ns")),
        ("forward_return", pa.float64()),
    ])
    periods = {"daily": 1, "monthly": "1M"}
    paths = {name: output_dir / f"{name}_forward_return.parquet" for name in periods}
    # Publish files after all batches succeed.
    temporary = {name: path.with_suffix(".parquet.tmp") for name, path in paths.items()}
    counts = {name: [0, 0] for name in periods}
    batch_size = 250
    batch_count = (len(tickers) + batch_size - 1) // batch_size
    print(f"Input: {source}\nDaily horizon: 1 session; monthly horizon: 1M", flush=True)
    try:
        with ExitStack() as stack:
            writers = {
                name: stack.enter_context(pq.ParquetWriter(path, schema, compression="zstd"))
                for name, path in temporary.items()
            }
            for batch_number, start in enumerate(range(0, len(tickers), batch_size), 1):
                daily = pd.read_parquet(
                    source, columns=["date", "ticker", "adj_close"],
                    filters=[("ticker", "in", tickers[start:start + batch_size])],
                )
                for name, period in periods.items():
                    result = calculate_forward_returns(
                        daily, period, trading_calendar=calendar
                    ).sort_values(["ticker", "date"]).reset_index(drop=True)
                    counts[name][0] += len(result)
                    counts[name][1] += int(result["forward_return"].notna().sum())
                    writers[name].write_table(pa.Table.from_pandas(
                        result, schema=schema, preserve_index=False
                    ))
                print(f"Completed batch {batch_number}/{batch_count}", flush=True)
        for name, path in paths.items():
            temporary[name].replace(path)
            rows, valid = counts[name]
            print(f"Saved {path.name}: {rows:,} rows; {valid:,} valid returns", flush=True)
    finally:
        for path in temporary.values():
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
