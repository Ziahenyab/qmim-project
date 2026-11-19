"""Stock-level monthly signals. Each function returns date, ticker, value."""

import pandas as pd


def _prepare(df, columns):
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M")
    if df[["date", "ticker"]].isna().any().any() or df.duplicated(["ticker", "month"]).any():
        raise ValueError("Each row needs a unique ticker and month")
    return df


def _output(df, signal):
    result = df[["date", "ticker"]].copy()
    result["value"] = signal
    return result.sort_values(["date", "ticker"]).reset_index(drop=True)


def calculate_size(stock_monthly):
    """Size = positive month-end market capitalization in USD."""
    df = _prepare(stock_monthly, ["date", "ticker", "market_cap"])
    cap = pd.to_numeric(df["market_cap"], errors="coerce")
    return _output(df, cap.where(cap > 0))


def calculate_momentum(stock_monthly):
    """12-2 momentum at month t = adj_close(t-1) / adj_close(t-12) - 1."""
    df = _prepare(stock_monthly, ["date", "ticker", "adj_close"])
    prices = pd.to_numeric(df["adj_close"], errors="coerce")
    prices.index = pd.MultiIndex.from_arrays([df["ticker"], df["month"]])

    def price_at(months_back):
        keys = pd.MultiIndex.from_arrays([df["ticker"], df["month"] - months_back])
        return prices.reindex(keys).to_numpy()

    p1, p12 = price_at(1), price_at(12)
    signal = pd.Series(p1 / p12 - 1, index=df.index).where((p1 > 0) & (p12 > 0))
    return _output(df, signal)


def calculate_value(stock_monthly):
    """Value = positive book equity / positive market cap at month-end."""
    df = _prepare(stock_monthly, ["date", "ticker", "book_equity", "market_cap"])
    book = pd.to_numeric(df["book_equity"], errors="coerce")
    cap = pd.to_numeric(df["market_cap"], errors="coerce")
    valid = (book > 0) & (cap > 0)
    if "be_filed" in df:
        # A filing dated today may have arrived after the market closed.
        valid &= pd.to_datetime(df["be_filed"], errors="coerce") < df["date"]
    return _output(df, (book / cap).where(valid))
