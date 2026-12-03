"""Monthly factor momentum model. Both input lists: [Momentum, Size, Value]."""

import numpy as np
import pandas as pd

FACTORS = ["momentum", "size", "value"]


def mom_model(factor_returns_list, factor_values_list, M, standardization=True):
    """Return a DataFrame with columns date, ticker, value.

    factor_returns_list: three DataFrames with date and return columns.
    factor_values_list: three DataFrames with date, ticker, value columns.
    M: momentum lookback in months.
    standardization: True uses demeaned momentum; False uses raw momentum.
    Both weight rules normalize by the sum of absolute scores, without std.
    Return dates must be formation dates, as in factor_return.py.
    """
    for frames in (factor_returns_list, factor_values_list):
        if not isinstance(frames, list) or len(frames) != 3 or not all(
            isinstance(df, pd.DataFrame) for df in frames
        ):
            raise ValueError("Inputs must be lists of three DataFrames.")
    if isinstance(M, bool) or not isinstance(M, (int, np.integer)) or M < 1:
        raise ValueError("M must be a positive integer.")

    # 1. Align monthly factor returns and stock factor values.
    returns = []
    signals = []
    for name, ret, raw in zip(FACTORS, factor_returns_list, factor_values_list):
        if list(ret.columns) not in (["date", "return"], ["date", "long_short_20_return"]):
            raise ValueError(f"Invalid return columns: {name}")
        month = pd.to_datetime(ret["date"]).dt.to_period("M")
        r = pd.to_numeric(ret.iloc[:, 1]).replace([np.inf, -np.inf], np.nan)
        returns.append(pd.Series(r.to_numpy(), index=month, name=name))
        if month.isna().any() or month.duplicated().any():
            raise ValueError(f"Invalid or duplicate return months: {name}")

        s = raw[["date", "ticker", "value"]].copy()
        s["date"] = pd.to_datetime(s["date"]).dt.normalize()
        s["ticker"] = s["ticker"].astype("string").str.strip()
        if s[["date", "ticker"]].isna().any().any() or s["ticker"].eq("").any():
            raise ValueError(f"Missing date or ticker: {name}")
        s["value"] = pd.to_numeric(s["value"]).replace([np.inf, -np.inf], np.nan)
        signals.append(s.rename(columns={"value": name}).set_index(["date", "ticker"]))

    returns = pd.concat(returns, axis=1).sort_index()
    panel = pd.concat(signals, axis=1).sort_index().reset_index()
    months = panel["date"].dt.to_period("M")
    if returns.empty or panel.empty:
        raise ValueError("Empty factor data.")
    if panel["date"].drop_duplicates().dt.to_period("M").duplicated().any():
        raise ValueError("Use one consistent stock snapshot date per month.")
    if panel.duplicated(["date", "ticker"]).any():
        raise ValueError("Duplicate stock factor keys.")

    # 2. Compute momentum weights using only fully realized returns.
    calendar = pd.period_range(min(returns.index.min(), months.min()),
                               max(returns.index.max(), months.max()), freq="M")
    history = returns.reindex(calendar).shift(2)
    # A return labelled month t exits at the beginning of month t+2.
    momentum = (1 + history).rolling(M).apply(np.prod, raw=True) - 1
    momentum = momentum.replace([np.inf, -np.inf], np.nan)
    if standardization:
        weight_scores = momentum.sub(momentum.mean(axis=1, skipna=False), axis=0)
    else:
        weight_scores = momentum

    gross = weight_scores.abs().sum(axis=1, min_count=3)
    weights = weight_scores.div(gross.where(gross > 1e-12), axis=0)

    # 3. Orient and standardize stock signals, then combine them.
    scores = panel[FACTORS].copy()
    scores["size"] = -scores["size"].where(scores["size"] > 0)
    scores = scores.where(scores.notna().all(axis=1), np.nan, axis=0)
    grouped = scores.groupby(panel["date"])
    std = grouped.transform("std", ddof=0)
    z = (scores - grouped.transform("mean")) / std.where(std > 1e-12)

    stock_weights = weights.reindex(months).to_numpy()
    panel["value"] = np.sum(z.to_numpy() * stock_weights, axis=1)
    return panel[["date", "ticker", "value"]]

if __name__ == "__main__":

    factor_returns_list = [
        pd.read_csv(f"data/factor_returns/{f}_long_short_20_returns.csv")
        for f in ["momentum", "size", "value"]
    ]

    factor_values_list = [
        pd.read_parquet(f"data/factors/monthly_{f}.parquet")
        for f in ["momentum", "size", "value"]
    ]

    M = 12

    for standardization in [True, False]:

        result = mom_model(
            factor_returns_list,
            factor_values_list,
            M,
            standardization=standardization
        )

        print(f"\nStandardization = {standardization}")
        print(result.dropna().head(10))
        print("Total rows:", len(result))
        print("Valid values:", result["value"].count())
