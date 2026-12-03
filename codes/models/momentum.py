"""Monthly factor momentum for any number of factors."""

import numpy as np
import pandas as pd


def mom_model(factor_returns_list, factor_values_list, M,
              standardization=True, directions=None):
    """Return a DataFrame with columns date, ticker, value.

    Both lists contain DataFrames in the same factor order:
    returns: date, factor_return; date is the actual holding-end date.
    values: date, ticker, value.
    M: lookback in months.
    standardization: True = demeaned momentum; False = raw momentum.
    directions: +1 for high-is-good, -1 for low-is-good (default: all +1).
    """
    K = len(factor_returns_list)
    if (K < 1 or len(factor_values_list) != K or
            not all(isinstance(frames, list) for frames in
                    (factor_returns_list, factor_values_list)) or
            not all(isinstance(df, pd.DataFrame)
                    for df in factor_returns_list + factor_values_list)):
        raise ValueError("Inputs must be nonempty lists of DataFrames of equal length.")
    if isinstance(M, bool) or not isinstance(M, (int, np.integer)) or M < 1:
        raise ValueError("M must be a positive integer.")
    if standardization and K < 2:
        raise ValueError("Demeaned momentum requires at least two factors.")
    directions = np.ones(K) if directions is None else np.asarray(directions, dtype=float)
    if directions.shape != (K,) or not np.isin(directions, [-1, 1]).all():
        raise ValueError("Provide one direction (+1 or -1) per factor.")

    # 1. Align factor returns and stock signals by date and ticker.
    returns, availability, signals = [], [], []
    for i, (ret, raw) in enumerate(zip(factor_returns_list, factor_values_list)):
        if not {"date", "factor_return"}.issubset(ret.columns):
            raise ValueError(f"Expected date, factor_return for factor {i} (holding-end dated).")
        end = pd.to_datetime(ret["date"]).dt.normalize()
        month = end.dt.to_period("M")
        if month.isna().any() or month.duplicated().any():
            raise ValueError(f"Invalid or duplicate holding-end months for factor {i}.")
        r = pd.to_numeric(ret["factor_return"]).replace([np.inf, -np.inf], np.nan)
        returns.append(pd.Series(r.to_numpy(), index=month, name=i))
        availability.append(pd.Series(end.to_numpy(), index=month, name=i))

        s = raw[["date", "ticker", "value"]].copy()
        s["date"] = pd.to_datetime(s["date"]).dt.normalize()
        s["ticker"] = s["ticker"].astype("string").str.strip()
        if (s[["date", "ticker"]].isna().any().any() or s["ticker"].eq("").any()
                or s.duplicated(["date", "ticker"]).any()):
            raise ValueError(f"Invalid or duplicate stock keys for factor {i}.")
        s["value"] = pd.to_numeric(s["value"]).replace([np.inf, -np.inf], np.nan)
        signals.append(s.set_index(["date", "ticker"])["value"].rename(i))

    returns = pd.concat(returns, axis=1).sort_index()
    scores = pd.concat(signals, axis=1).sort_index()
    if returns.empty or scores.empty:
        raise ValueError("Empty factor data.")
    dates = scores.index.get_level_values("date")
    months = dates.to_period("M")
    if dates.unique().to_period("M").duplicated().any():
        raise ValueError("Use one consistent stock snapshot date per month.")

    # 2. Compute momentum weights using fully realized forward returns.
    calendar = pd.period_range(min(returns.index.min(), months.min()),
                               max(returns.index.max(), months.max()), freq="M")
    # The new series is already indexed by the month in which returns become known.
    # At formation month t, returns ending in t can be used if already realized.
    history = returns.reindex(calendar)
    ends = pd.concat(availability, axis=1).reindex(calendar)
    snapshots = pd.Series(dates.unique(), index=dates.unique().to_period("M"))
    asof = pd.Series(calendar.to_timestamp("M"), index=calendar)
    asof.update(snapshots.reindex(calendar))
    history = history.where(ends.le(asof, axis=0))
    momentum = (1 + history).rolling(M).apply(np.prod, raw=True) - 1
    momentum = momentum.replace([np.inf, -np.inf], np.nan)
    if standardization:
        momentum = momentum.sub(momentum.mean(axis=1, skipna=False), axis=0)
    gross = momentum.abs().sum(axis=1, min_count=K)
    weights = momentum.div(gross.where(gross > 1e-12), axis=0)

    # 3. Orient and standardize stock signals; require all factors.
    scores = scores.mul(directions, axis=1).dropna(how="any").reindex(scores.index)
    grouped = scores.groupby(level="date")
    std = grouped.transform("std", ddof=0)
    z = (scores - grouped.transform("mean")) / std.where(std > 1e-12)
    stock_weights = weights.reindex(months).to_numpy()
    value = np.sum(z.to_numpy() * stock_weights, axis=1)
    return pd.Series(value, index=scores.index, name="value").reset_index()


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Run both momentum models.")
    parser.add_argument("--factors", nargs="+", default=["momentum", "size", "value"])
    parser.add_argument("--directions", nargs="+", type=int, default=None)
    parser.add_argument("--M", type=int, default=12)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    directions = args.directions
    if directions is None:
        directions = [-1 if f == "size" else 1 for f in args.factors]

    factor_returns = [pd.read_parquet(root / "data/factor_returns" /
                                      f"monthly_{f}_returns.parquet")
                      for f in args.factors]
    factor_values = [pd.read_parquet(root / "data/factors" / f"monthly_{f}.parquet")
                     for f in args.factors]

    for standardization in [True, False]:
        result = mom_model(factor_returns, factor_values, args.M,
                           standardization=standardization, directions=directions)
        print(f"\nStandardization = {standardization}, M = {args.M}")
        print(result.dropna(subset=["value"]).head(10).to_string(index=False))
        print("Total rows:", len(result))
        print("Valid values:", result["value"].count())
