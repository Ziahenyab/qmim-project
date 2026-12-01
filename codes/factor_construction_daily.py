"""Daily stock signals: date, ticker, value.

Run this file to read data/stock_data_new and overwrite three daily files
in data/factors. Importing the module performs no I/O.
"""

import numpy as np
import pandas as pd

__all__ = [
    "calculate_size",
    "calculate_momentum",
    "calculate_value",
    "SHARES_MAX_AGE_DAYS",
    "BOOK_MAX_AGE_DAYS",
    "BOOK_TAG",
]


SHARES_MAX_AGE_DAYS = 65
BOOK_MAX_AGE_DAYS = 450
BOOK_TAG = "StockholdersEquity"


def _prepare_daily(stock_daily: pd.DataFrame, required: list[str]) -> pd.DataFrame:
    """Copy required daily fields and validate dates and ticker-date keys."""
    absent = sorted(set(["date", "ticker", *required]) - set(stock_daily.columns))
    if absent:
        raise ValueError(f"Missing daily columns: {absent}")
    result = stock_daily[["date", "ticker", *required]].copy()
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    if result[["date", "ticker"]].isna().any().any():
        raise ValueError("Daily date/ticker cannot be null")
    if result.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate daily ticker-date rows: investigate identifiers")
    return result


def _prepare_monthly(stock_monthly: pd.DataFrame, required: list[str]) -> pd.DataFrame:
    """Copy required monthly fields and validate dates and ticker-date keys."""
    absent = sorted(set(["date", "ticker", *required]) - set(stock_monthly.columns))
    if absent:
        raise ValueError(f"Missing monthly columns: {absent}")
    result = stock_monthly[["date", "ticker", *required]].copy()
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    if result[["date", "ticker"]].isna().any().any():
        raise ValueError("Monthly date/ticker cannot be null")
    if result.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate monthly ticker-date rows: investigate identifiers")
    return result


def _asof_monthly(
    daily: pd.DataFrame,
    observations: pd.DataFrame,
    cols: list[str],
    max_age_days: int,
) -> pd.DataFrame:
    """Match the latest usable snapshot within max_age_days; allow same-day matches."""
    left = daily[["date", "ticker"]].copy()
    left["_row"] = np.arange(len(left))
    right = observations[["date", "ticker", *cols]].copy()
    right = right.rename(columns={"date": "snapshot_date"})
    # merge_asof requires global time ordering.
    left = left.sort_values(["date", "ticker"], kind="stable")
    right = right.sort_values(["snapshot_date", "ticker"], kind="stable")
    joined = pd.merge_asof(
        left, right, by="ticker", left_on="date", right_on="snapshot_date",
        direction="backward", allow_exact_matches=True,
        tolerance=pd.Timedelta(days=max_age_days),
    )
    return joined.sort_values("_row", kind="stable").reset_index(drop=True)


def _output(daily: pd.DataFrame, signal: pd.Series | np.ndarray) -> pd.DataFrame:
    """Return the common output schema, assigning signals in daily row order."""
    result = daily[["date", "ticker"]].copy()
    result["value"] = np.asarray(signal, dtype=float)
    return result.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)


def _daily_market_cap(
    stock_daily: pd.DataFrame, stock_monthly: pd.DataFrame,
    shares_max_age_days: int = SHARES_MAX_AGE_DAYS,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return prepared daily rows and raw close times matched monthly shares."""
    daily = _prepare_daily(stock_daily, ["close"])
    monthly = _prepare_monthly(stock_monthly, ["shares_outstanding"])
    monthly["shares_outstanding"] = pd.to_numeric(
        monthly["shares_outstanding"], errors="coerce"
    )
    monthly = monthly.loc[monthly["shares_outstanding"] > 0]
    matched = _asof_monthly(daily, monthly, ["shares_outstanding"], shares_max_age_days)
    raw_close = pd.to_numeric(daily["close"], errors="coerce").reset_index(drop=True)
    cap = raw_close * matched["shares_outstanding"]
    cap = cap.where((raw_close > 0) & (cap > 0))
    return daily, cap


def calculate_size(
    stock_daily: pd.DataFrame,
    stock_monthly: pd.DataFrame,
    shares_max_age_days: int = SHARES_MAX_AGE_DAYS,
) -> pd.DataFrame:
    """Size = raw close times positive monthly shares, matched within the age limit."""
    daily, cap = _daily_market_cap(stock_daily, stock_monthly, shares_max_age_days)
    return _output(daily, cap)


def calculate_momentum(
    stock_daily: pd.DataFrame,
    recent_lag: int = 21,
    old_lag: int = 252,
) -> pd.DataFrame:
    """Momentum = adjusted price at lag 21 / lag 252 - 1 by default.

    Lags count stock observations; calendar-span checks remain fixed.
    """
    if not 0 < recent_lag < old_lag:
        raise ValueError("Require 0 < recent_lag < old_lag")
    daily = _prepare_daily(stock_daily, ["adj_close"])
    daily = daily.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    price = pd.to_numeric(daily["adj_close"], errors="coerce")
    by_ticker = price.groupby(daily["ticker"], sort=False)
    p_recent = by_ticker.shift(recent_lag)
    p_old = by_ticker.shift(old_lag)
    signal = (p_recent / p_old - 1).where((p_recent > 0) & (p_old > 0))
    # Reject unusually long/short calendar spans.
    date_old = daily["date"].groupby(daily["ticker"], sort=False).shift(old_lag)
    date_recent = daily["date"].groupby(daily["ticker"], sort=False).shift(recent_lag)
    old_span = (daily["date"] - date_old).dt.days
    recent_span = (daily["date"] - date_recent).dt.days
    signal = signal.where(old_span.between(300, 430) & recent_span.between(20, 45))
    return _output(daily, signal)


def calculate_value(
    stock_daily: pd.DataFrame,
    stock_monthly: pd.DataFrame,
    annual_only: bool = False,
    shares_max_age_days: int = SHARES_MAX_AGE_DAYS,
    book_max_age_days: int = BOOK_MAX_AGE_DAYS,
) -> pd.DataFrame:
    """Value = eligible monthly StockholdersEquity / daily market cap.

    Default accepts 10-K/10-Q; annual_only=True restricts to 10-K.
    Filing must precede snapshot and signal; age limits apply to snapshots.
    """
    daily, cap = _daily_market_cap(stock_daily, stock_monthly, shares_max_age_days)
    monthly = _prepare_monthly(
        stock_monthly, ["book_equity", "be_filed", "be_period_end", "be_tag", "be_form"]
    )
    monthly["be_filed"] = pd.to_datetime(monthly["be_filed"], errors="coerce")
    monthly["be_period_end"] = pd.to_datetime(monthly["be_period_end"], errors="coerce")
    monthly["book_equity"] = pd.to_numeric(monthly["book_equity"], errors="coerce")
    valid = (
        monthly["be_tag"].eq(BOOK_TAG)
        & monthly["book_equity"].gt(0)
        & monthly["be_filed"].notna()
        & monthly["be_period_end"].notna()
        & monthly["be_period_end"].le(monthly["be_filed"])
        & monthly["be_filed"].lt(monthly["date"])
    )
    valid &= (
        monthly["be_form"].eq("10-K")
        if annual_only
        else monthly["be_form"].isin(["10-K", "10-Q"])
    )
    book_observations = monthly.loc[valid, ["date", "ticker", "book_equity", "be_filed"]]
    matched = _asof_monthly(daily, book_observations, ["book_equity", "be_filed"], book_max_age_days)
    book = matched["book_equity"]
    allowed = matched["be_filed"].lt(daily["date"].reset_index(drop=True))
    signal = (book / cap.reset_index(drop=True)).where(allowed & book.gt(0) & cap.gt(0))
    return _output(daily, signal)


def main() -> None:
    """Save three daily signal files in ticker batches; overwrite existing files."""
    from contextlib import ExitStack
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq

    project_root = Path(__file__).resolve().parents[1]
    input_dir = project_root / "data" / "stock_data_new"
    output_dir = project_root / "data" / "factors"
    daily_path = input_dir / "stock_daily.parquet"
    monthly_path = input_dir / "stock_monthly.parquet"
    for path in (daily_path, monthly_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input data: {path}")

    tickers = pq.read_table(daily_path, columns=["ticker"])["ticker"].unique().to_pylist()
    if not tickers or any(ticker is None for ticker in tickers):
        raise ValueError("Daily input must contain nonmissing ticker identifiers.")
    tickers = sorted(tickers)
    monthly = pd.read_parquet(monthly_path, columns=[
        "date", "ticker", "shares_outstanding", "book_equity", "be_filed",
        "be_period_end", "be_tag", "be_form",
    ])
    output_dir.mkdir(parents=True, exist_ok=True)

    schema = pa.schema([
        ("date", pa.timestamp("ns")),
        ("ticker", pa.string()),
        ("value", pa.float64()),
    ])
    calculators = {
        "size": lambda frame, snapshots: calculate_size(frame, snapshots),
        "momentum": lambda frame, snapshots: calculate_momentum(frame),
        "value": lambda frame, snapshots: calculate_value(frame, snapshots),
    }
    paths = {name: output_dir / f"daily_{name}.parquet" for name in calculators}
    counts = {name: {"rows": 0, "valid": 0} for name in calculators}
    ticker_batch_size = 250
    batch_count = (len(tickers) + ticker_batch_size - 1) // ticker_batch_size
    print(f"Input: {input_dir}", flush=True)
    print(f"Calculating {len(tickers):,} tickers in {batch_count} batches.", flush=True)

    with ExitStack() as stack:
        writers = {
            name: stack.enter_context(pq.ParquetWriter(path, schema, compression="zstd"))
            for name, path in paths.items()
        }
        for batch_number, start in enumerate(range(0, len(tickers), ticker_batch_size), 1):
            batch_tickers = tickers[start:start + ticker_batch_size]
            daily_batch = pd.read_parquet(
                daily_path, columns=["date", "ticker", "close", "adj_close"],
                filters=[("ticker", "in", batch_tickers)],
            )
            monthly_batch = monthly.loc[monthly["ticker"].isin(batch_tickers)]
            for name, calculate in calculators.items():
                result = calculate(daily_batch, monthly_batch)
                counts[name]["rows"] += len(result)
                counts[name]["valid"] += int(result["value"].notna().sum())
                result = result.sort_values(["ticker", "date"]).reset_index(drop=True)
                table = pa.Table.from_pandas(result, schema=schema, preserve_index=False)
                writers[name].write_table(table)
                del table, result
            del daily_batch, monthly_batch
            print(f"Completed batch {batch_number}/{batch_count}.", flush=True)

    for name, path in paths.items():
        stats = counts[name]
        print(
            f"Saved {path.name}: {stats['rows']:,} rows; "
            f"{stats['valid']:,} valid signals; {path.stat().st_size / 1e6:.1f} MB",
            flush=True,
        )
    print(f"Output: {output_dir}", flush=True)


if __name__ == "__main__":
    main()


# Accepted data/calculation limits:
# - Monthly shares do not adjust for intervening splits, issuance, or repurchases.
# - Historical shares lack public-availability dates; upstream PIT is unverified.
# - Ticker reuse/static CIK mappings can connect different issuers.
# - Missing inputs affect coverage; filtered invalid snapshots can leave old values in use.
# - Age limits measure snapshot age, not filing/publication age.
# - Book equity updates at month-end, not filing day; default accepts 10-K/10-Q only.
# - Filing accession IDs, acceptance times, and full revision histories are unavailable.
# - Adjusted-price treatment of corporate actions/revisions still needs an audit.
# - Momentum uses stock observations, with fixed calendar-span checks for 21/252 lags.
# - Signals use closing data; callers define execution, universe, and terminal-return rules.
