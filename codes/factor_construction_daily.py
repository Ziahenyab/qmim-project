"""Daily stock-level size, momentum, and value signals.

Public functions accept pandas DataFrames and return ``date, ticker, value``,
sorted by date and ticker. Outputs are stock characteristics, not long-short
factor portfolio returns. Missing signals remain NaN.

Size uses raw daily close times monthly shares. Momentum uses adjusted close
at 21 and 252 prior observations. Value divides eligible monthly book equity
by the same daily market-cap proxy. Monthly matching allows same-day snapshots.

Importing this module performs no data loading, file checks, or path discovery.
The caller is responsible for reading data and deciding when signals can trade.

Example from a Python file in the same ``codes`` directory::

    from factor_construction_daily import (
        calculate_size, calculate_momentum, calculate_value,
    )

    size = calculate_size(stock_daily, stock_monthly)
    momentum = calculate_momentum(stock_daily)
    value = calculate_value(stock_daily, stock_monthly)

From the project root, use ``from codes.factor_construction_daily import ...``.

To calculate and save all three signals, run from the project root::

    python codes/factor_construction_daily.py

The script reads ``data/stock_data_new`` relative to this file's project root
and writes ``daily_size.parquet``, ``daily_momentum.parquet``, and
``daily_value.parquet`` under ``data/factors``. Each file contains all daily
stock observations, including missing signals, ordered by ticker and date.
See the notes at the end of this file for accepted data and calculation limits.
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


# Input validation and monthly-to-daily alignment.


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
    """Match each day to the latest snapshot on or before it, by ticker.

    Observations should already be filtered to usable observations. Missing
    observations are not events and therefore do not erase the previous valid
    observation until its snapshot-age tolerance expires. A temporary row number
    restores the original daily order after sorting and matching.
    """
    left = daily[["date", "ticker"]].copy()
    left["_row"] = np.arange(len(left))
    right = observations[["date", "ticker", *cols]].copy()
    right = right.rename(columns={"date": "snapshot_date"})
    # merge_asof requires sorting by the time key globally, NOT ticker first.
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


# Shared market-cap calculation for size and value.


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


# Public signal functions.


def calculate_size(
    stock_daily: pd.DataFrame,
    stock_monthly: pd.DataFrame,
    shares_max_age_days: int = SHARES_MAX_AGE_DAYS,
) -> pd.DataFrame:
    """Return daily size: raw close times positive matched monthly shares.

    Required fields: daily date/ticker/close; monthly
    date/ticker/shares_outstanding. Shares snapshots may be at most
    shares_max_age_days calendar days old. Same-day snapshots are allowed.
    """
    daily, cap = _daily_market_cap(stock_daily, stock_monthly, shares_max_age_days)
    return _output(daily, cap)


def calculate_momentum(
    stock_daily: pd.DataFrame,
    recent_lag: int = 21,
    old_lag: int = 252,
) -> pd.DataFrame:
    """Daily 12-2-style momentum using 21/252 per-ticker trading observations.

    Uses adjusted close to account for splits/dividends, assuming the source
    adjusted prices are prepared consistently. Calendar gaps may make ticker
    observation counts differ from exchange trading-day counts.

    Required daily fields: date, ticker, adj_close. Calendar-span checks remain
    fixed to the default 21/252-observation design even if the lags are changed.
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
    # Prevent suspensions / symbol-reuse gaps from silently turning the
    # 252-observation lookback into a multi-year lookback.
    date_old = daily["date"].groupby(daily["ticker"], sort=False).shift(old_lag)
    date_recent = daily["date"].groupby(daily["ticker"], sort=False).shift(recent_lag)
    old_span = (daily["date"] - date_old).dt.days
    recent_span = (daily["date"] - date_recent).dt.days
    signal = signal.where(old_span.between(300, 430) & recent_span.between(20, 45))
    return _output(daily, signal)


def calculate_value(
    stock_daily: pd.DataFrame,
    stock_monthly: pd.DataFrame,
    annual_only: bool = True,
    shares_max_age_days: int = SHARES_MAX_AGE_DAYS,
    book_max_age_days: int = BOOK_MAX_AGE_DAYS,
) -> pd.DataFrame:
    """Return daily B/M using StockholdersEquity from monthly snapshots.

    annual_only=True: use 10-K observations only. Set False for both 10-K/10-Q
    if your research design permits quarterly equity updates. Same-day monthly
    snapshots are allowed, but the filing must precede the snapshot and day.

    Required daily fields: date, ticker, close. Required monthly fields: date,
    ticker, shares_outstanding, book_equity, be_filed, be_period_end, be_tag,
    be_form. book_max_age_days limits the snapshot age, not the filing age.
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
    # Explicit second check on the daily trading date.
    allowed = matched["be_filed"].lt(daily["date"].reset_index(drop=True))
    signal = (book / cap.reset_index(drop=True)).where(allowed & book.gt(0) & cap.gt(0))
    return _output(daily, signal)


def main() -> None:
    """Calculate all signals in ticker batches and save three Parquet files.

    Each batch retains the full history of its tickers. No universe filter is
    applied, and all calculation defaults (including annual-only value) remain
    unchanged. Batching limits memory use without shortening momentum history.
    Running again replaces the three output files.
    """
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


# ---------------------------------------------------------------------------
# Known data issues and accepted calculation limitations
# ---------------------------------------------------------------------------
# These limitations are documented for research transparency. They are not
# corrected by this module, and the existing signal calculations are retained.
#
# 1. Corporate actions and share units:
#    Raw daily close is multiplied by monthly shares without adjusting the
#    intervening splits/reverse splits. A split within the month can therefore
#    create artificial changes in size and B/M. Monthly shares also do not track
#    daily issuance or repurchases. Any later split correction must verify the
#    snapshot's share-unit basis and avoid adjusting it twice.
#
# 2. Point-in-time availability of shares:
#    Polygon's historical ticker-reference queries do not establish that every
#    share-count observation was public on the requested date. Filing-derived
#    fields may be associated with a report-period date rather than the actual
#    publication date. Matching a past month-end alone does not eliminate this
#    upstream look-ahead risk; share counts have no availability timestamp here.
#
# 3. Historical security identity and universe eligibility:
#    Matching uses ticker, not a permanent security identifier with effective
#    dates. Ticker reuse and static CIK/company mappings can connect different
#    issuers or attach incorrect accounting data to historical prices. The
#    upstream security-type/exchange history and universe completeness have not
#    been certified. Including inactive stocks alone is not a PIT guarantee.
#
# 4. Missing and nonpositive inputs:
#    Shares and book equity are missing for some observations, particularly
#    early share counts. Exclusions can change the sample non-randomly. Records
#    failing the book-equity filters are removed before backward matching, so a
#    newer negative-equity filing may leave an older positive value in use.
#
# 5. Snapshot age versus accounting age:
#    BOOK_MAX_AGE_DAYS limits date minus snapshot_date, not date minus be_filed
#    or be_period_end. A recent snapshot can repeat a much older filing. The
#    65-day shares tolerance likewise measures snapshot age, not when the
#    underlying share count was measured or first disclosed.
#
# 6. Monthly accounting updates and filing provenance:
#    Book equity enters through month-end snapshots, not on its filing date.
#    The default accepts only 10-K StockholdersEquity; it excludes quarterly
#    updates and other equity definitions. These are retained design choices.
#    The source workflow attempts to retain first-reported fiscal periods, but
#    filing accession IDs, acceptance timestamps, and complete revision histories
#    are not retained here, so as-reported provenance is not fully auditable.
#
# 7. Adjusted-price history and momentum windows:
#    The source treatment of splits, cash dividends, spin-offs, symbol changes,
#    and price-history revisions still requires an audit. Back-adjusted levels
#    alone do not prove momentum look-ahead: a common scaling factor cancels in
#    a price ratio. Momentum uses per-ticker observations, not a full exchange
#    calendar. Its fixed calendar-span filters need separate review if callers
#    choose lags other than 21 and 252.
#
# 8. Signal timing, universe filtering, and holding returns:
#    Same-day snapshots and the day's close are allowed; these are after-close
#    characteristics, not permission to trade at that same close. Callers must
#    define executable trade timing, compute signals on full histories before
#    applying formation-date in_universe, and handle delisting/acquisition
#    proceeds and incomplete holding periods separately. This module constructs
#    neither portfolio weights nor factor returns and fills no terminal returns.
