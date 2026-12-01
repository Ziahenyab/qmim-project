#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert stock-level raw factor signals into a realized factor-return Series.

Reusable API
------------
    factor_return(factors, forward_returns, method='long_short_20',
                  direction='high') -> pandas.Series

factors columns:         ticker, date, value
forward_returns columns: ticker, date, forward_return
  - `date` is the SIGNAL / FORMATION date (not the payout date).
  - `forward_return` is the simple realized stock return AFTER that formation,
    over the specified holding period (supplied by the upstream return pipeline).
  - If factors already contains `forward_return`, the second argument may be omitted.

Three portfolio-construction conventions
-----------------------------------------
  long_20:       equally weighted top 20%; total long exposure +1.
  long_short_20: equally weighted top 20% long and bottom 20% short;
                 exposure +1/-1, net 0, gross 2.
  standardization: cross-sectional z-score of oriented factor; weight positive
                 scores to total +1, negative scores to total -1 (net 0,
                 gross 2). It is a standardized signal-weighted L/S portfolio,
                 NOT just the z-scores or the normalized factor values.

`direction='high'` => high signal is attractive (Value, Momentum).
`direction='low'`  => low signal is attractive (Size, if value=market cap).

STRICT missing policy is the default: rank on SIGNALS before looking at future
returns; if any selected holding's forward return is missing, monthly factor
return is NaN. This avoids silently omitting delisted names. Even a complete
universe based on future tradability can cause look-ahead bias; verify it is ex ante.

For the TEAM's large daily Parquets, the CLI streams raw daily factor data and
selects the most recent signal ON/BEFORE each monthly formation date in the
same calendar month and at most --max-signal-age-days old.

Examples
--------
  python -m codes.backtest.factor_return --factor data/factors/daily_size.parquet \\
      --returns data/returns/monthly_forward_return.parquet \\
      --universe data/universe/universe_base_monthly.parquet \\
      --direction low --method all --name Size

  python -m codes.backtest.factor_return --factor data/factors/daily_momentum.parquet \\
      --returns data/returns/monthly_forward_return.parquet \\
      --universe data/universe/universe_base_monthly.parquet \\
      --direction high --method long_short_20 --name Momentum

Dependencies: numpy, pandas; pyarrow for Parquet inputs.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codes._paths import project_path

METHODS = ("long_20", "long_short_20", "standardization")


def _validated_dates(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any():
        raise ValueError(f"Invalid dates in {source}")
    if getattr(frame["date"].dt, "tz", None) is not None:
        raise ValueError(f"Timezone-aware dates not supported: {source}")
    frame["date"] = frame["date"].dt.normalize()
    frame["ticker"] = frame["ticker"].astype("string").str.strip()
    if frame["ticker"].isna().any() or frame["ticker"].eq("").any():
        raise ValueError(f"Empty/missing ticker in {source}")
    return frame


def _validate_returns(stock_returns: pd.DataFrame) -> pd.DataFrame:
    needed = {"date", "ticker", "forward_return"}
    if not needed.issubset(stock_returns.columns):
        raise ValueError(f"returns must contain {sorted(needed)}")
    out = _validated_dates(stock_returns[list(needed)].copy(), "returns")
    if out.duplicated(["date", "ticker"]).any():
        raise ValueError("Duplicate (date, ticker) in returns")
    out["forward_return"] = pd.to_numeric(out["forward_return"], errors="coerce")
    out["forward_return"] = out["forward_return"].replace([np.inf, -np.inf], np.nan)
    if (out["forward_return"].dropna() < -1 - 1e-10).any():
        raise ValueError("Simple forward returns below -100%; verify return convention")
    return out


def _validate_factors(factors: pd.DataFrame) -> pd.DataFrame:
    needed = {"date", "ticker", "value"}
    if not needed.issubset(factors.columns):
        raise ValueError(f"factors must contain {sorted(needed)}")
    out = _validated_dates(factors[["date", "ticker", "value"]], "factors")
    if out.duplicated(["date", "ticker"]).any():
        raise ValueError("Duplicate (date, ticker) in factor signals")
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    out["value"] = out["value"].replace([np.inf, -np.inf], np.nan)
    return out


def _universe_flags(universe: pd.DataFrame) -> pd.DataFrame:
    needed = {"date", "ticker", "in_universe"}
    if not needed.issubset(universe.columns):
        raise ValueError(f"universe must contain {sorted(needed)}")
    out = _validated_dates(universe[["date", "ticker", "in_universe"]], "universe")
    if out.duplicated(["date", "ticker"]).any():
        raise ValueError("Duplicate (date, ticker) in universe")
    mapped = out["in_universe"].astype("string").str.lower().str.strip().map({
        "true": True, "false": False, "1": True, "0": False,
        "yes": True, "no": False, "y": True, "n": False
    })
    if (out["in_universe"].notna() & mapped.isna()).any():
        raise ValueError("Unrecognized in_universe flags")
    out["in_universe"] = mapped.fillna(False).astype(bool)
    return out


def _portfolio_weights(values: pd.DataFrame, *, method: str, direction: str,
                       percentile: float) -> pd.Series:
    """A *formation-time* weight vector, independent of realized forward returns."""
    n = len(values)
    ticker_order = values.sort_values("ticker", kind="stable")
    orient = 1 if direction == "high" else -1
    scores = pd.to_numeric(ticker_order["value"]).to_numpy(dtype=float) * orient
    if method in ("long_20", "long_short_20"):
        count = max(1, int(np.floor(n * percentile)))
        if method == "long_short_20" and 2 * count > n:
            raise ValueError("Not enough stocks for disjoint long/short legs")
        order = np.argsort(-scores, kind="stable")  # highest oriented score first
        weights = np.zeros(n, dtype=float)
        weights[order[:count]] = 1.0 / count
        if method == "long_short_20":
            weights[order[-count:]] = -1.0 / count
    elif method == "standardization":
        sd = scores.std(ddof=0)
        if not np.isfinite(sd) or sd <= 1e-12:
            raise ValueError("Cross-sectional factor variance is zero")
        z = (scores - scores.mean()) / sd
        pos, neg = np.clip(z, 0, None), np.clip(-z, 0, None)
        if pos.sum() <= 1e-12 or neg.sum() <= 1e-12:
            raise ValueError("Cannot normalize positive/negative standardized scores")
        weights = pos / pos.sum() - neg / neg.sum()
    else:
        raise ValueError(f"method must be one of {METHODS}")
    return pd.Series(weights, index=ticker_order.index, dtype="float64")


def factor_return(factors: pd.DataFrame, forward_returns: pd.DataFrame | None = None,
                  *, method: str = "long_short_20", direction: str = "high",
                  percentile: float = 0.20, universe: pd.DataFrame | None = None,
                  missing: str = "strict", min_stocks: int = 5) -> pd.Series:
    """Return a Pandas Series: formation `date` -> realized factor return.

    `factors` must be already aligned to the same formation dates as returns.
    Use `load_monthly_factor_snapshot` for TEAM daily factor files.

    Parameters
    ----------
    forward_returns: stock-level future simple returns, not a factor-return series.
       May be None only if factors has `forward_return` column.
    missing: 'strict' (default) or 'observed' (exploratory only, introduces
       possible delisting/survivorship bias).
    universe: optional point-in-time membership table, date/ticker/in_universe.
    min_stocks: minimum count of finite *signals* per date (independent of P&L).
    """
    if direction not in ("high", "low"):
        raise ValueError("direction must be 'high' or 'low'")
    method = "standardization" if method == "standardized" else method
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if not (0 < percentile <= 0.5):
        raise ValueError("percentile must be in (0, 0.5]")
    if missing not in ("strict", "observed"):
        raise ValueError("missing must be strict or observed")
    if min_stocks < 2:
        raise ValueError("min_stocks must be >= 2")
    if forward_returns is None:
        if "forward_return" not in factors.columns:
            raise ValueError("Raw factor values alone cannot produce realized returns. "
                             "Pass forward_returns (date, ticker, forward_return), "
                             "or include a forward_return column in factors.")
        forward_returns = factors[["date", "ticker", "forward_return"]]

    r = _validate_returns(forward_returns)
    f = _validate_factors(factors)

    # Universe eligibility is determined BEFORE portfolio formation and BEFORE
    # looking at realized forward returns. Missing universe rows are ineligible.
    if universe is not None:
        u = _universe_flags(universe)
        f = f.merge(u, on=["date", "ticker"], how="left", validate="one_to_one")
        f = f.loc[f["in_universe"].fillna(False)].drop(columns="in_universe")

    f = f.loc[f["value"].notna()]
    if f.empty:
        raise ValueError("No valid factor signals after filtering")
    # Left join: a missing future return must not influence which stocks rank
    # into the long and short legs.
    panel = f.merge(r, on=["date", "ticker"], how="left", validate="one_to_one")

    results: dict[pd.Timestamp, float] = {}
    incomplete = 0
    for dt, group in panel.groupby("date", sort=True):
        if len(group) < min_stocks:
            results[dt] = np.nan
            continue
        try:
            weights = _portfolio_weights(group, method=method,
                                         direction=direction, percentile=percentile)
        except ValueError as exc:
            # Months with flat signals cannot construct a standardized portfolio.
            if method == "standardization" and "variance is zero" in str(exc):
                results[dt] = np.nan
                continue
            raise
        ret = group.loc[weights.index, "forward_return"].to_numpy(dtype=float)
        w = weights.to_numpy(dtype=float)
        selected = np.abs(w) > 1e-12
        missing_selected = selected & ~np.isfinite(ret)
        if missing_selected.any():
            incomplete += 1
            if missing == "strict":
                results[dt] = np.nan
                continue
            observed = selected & np.isfinite(ret)
            long_ok = observed & (w > 0)
            short_ok = observed & (w < 0)
            # Preserve original leg budgets, rather than silently reducing risk.
            if not long_ok.any() or (method != "long_20" and not short_ok.any()):
                results[dt] = np.nan
                continue
            w[~observed] = 0.0
            w[long_ok] /= w[long_ok].sum()
            if method != "long_20":
                w[short_ok] /= -w[short_ok].sum()
        results[dt] = float(np.dot(w[selected & np.isfinite(ret)], ret[selected & np.isfinite(ret)]))

    if incomplete:
        label = "NaN months (strict)" if missing == "strict" else "observed-only months"
        warnings.warn(f"{incomplete} dates with missing selected stock returns: {label}. "
                      "Do NOT treat observed-only as verified delisting-return treatment.", stacklevel=2)
    result = pd.Series(results, name=f"{method}_return", dtype=float).sort_index()
    result.index = pd.DatetimeIndex(result.index, name="date")
    return result


def _cutoffs(forward_returns: pd.DataFrame) -> dict[pd.Period, pd.Timestamp]:
    """One formation date per calendar month in a monthly return dataset."""
    dates = _validate_returns(forward_returns)["date"].drop_duplicates()
    table = pd.DataFrame({"date": dates})
    table["month"] = table["date"].dt.to_period("M")
    if table.duplicated("month").any():
        raise ValueError("Multiple formation dates in a month. Use exact-date "
                         "factor_return() for daily returns, not monthly snapshots.")
    return dict(zip(table["month"], table["date"]))


def load_monthly_factor_snapshot(path: str | Path, forward_returns: pd.DataFrame,
                                 *, max_signal_age_days: int = 7) -> pd.DataFrame:
    """Stream daily Factor (ticker,date,value) -> monthly formation-date signals.

    Last observation for the stock in the *same calendar month*, observed on or
    before its month's forward-return formation date, never from the future.
    Emits `date` equal to the formation date of `forward_returns`.
    """
    if max_signal_age_days < 0:
        raise ValueError("max_signal_age_days must be nonnegative")
    cutoff = _cutoffs(forward_returns)
    path = Path(path)
    def reduce_batch(batch: pd.DataFrame) -> pd.DataFrame:
        data = _validate_factors(batch)
        data["month"] = data["date"].dt.to_period("M")
        data["formation_date"] = data["month"].map(cutoff)
        age = (data["formation_date"] - data["date"]).dt.days
        data = data.loc[(age >= 0) & (age <= max_signal_age_days) &
                        data["formation_date"].notna() & data["value"].notna()]
        if data.empty:
            return pd.DataFrame(columns=["ticker", "date", "signal_date", "value"])
        data = data.sort_values(["formation_date", "ticker", "date"], kind="stable")
        data = data.drop_duplicates(["formation_date", "ticker"], keep="last")
        return data.rename(columns={"date": "signal_date", "formation_date": "date"})[
            ["ticker", "date", "signal_date", "value"]]

    parts: list[pd.DataFrame] = []
    if path.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError("Parquet files require pyarrow: python -m pip install pyarrow") from exc
        for batch in pq.ParquetFile(path).iter_batches(batch_size=250_000,
                                                       columns=["date", "ticker", "value"]):
            item = reduce_batch(batch.to_pandas())
            if len(item):
                parts.append(item)
    elif path.suffix.lower() == ".csv":
        for chunk in pd.read_csv(path, usecols=["date", "ticker", "value"],
                                 chunksize=250_000):
            item = reduce_batch(chunk)
            if len(item):
                parts.append(item)
    else:
        raise ValueError("Factor file must be .parquet or .csv")
    if not parts:
        raise ValueError("No timely daily factor signals match the formation dates")
    snapshot = pd.concat(parts, ignore_index=True)
    snapshot = (snapshot.sort_values(["date", "ticker", "signal_date"], kind="stable")
                .drop_duplicates(["date", "ticker"], keep="last"))
    return snapshot[["ticker", "date", "value"]].reset_index(drop=True)


def load_monthly_universe(path: str | Path, forward_returns: pd.DataFrame) -> pd.DataFrame:
    """Match universe on ticker/month and map its date to return formation date.

    Allows last-trading-day vs calendar-month-end dates within same month and
    at most 7 days' difference; DOES NOT guarantee the membership is ex ante.
    """
    p = Path(path)
    frame = (pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p))
    flags = _universe_flags(frame)
    ret_dates = _cutoffs(forward_returns)
    flags["month"] = flags["date"].dt.to_period("M")
    if flags.duplicated(["month", "ticker"]).any():
        raise ValueError("Duplicate (month,ticker) in monthly universe")
    formation = flags["month"].map(ret_dates)
    delta = (formation - flags["date"]).dt.days.abs()
    if (delta.dropna() > 7).any():
        raise ValueError("Universe and return formation dates differ by >7 days")
    flags["date"] = formation
    return flags.loc[flags["date"].notna(), ["date", "ticker", "in_universe"]]


def _read_returns_file(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path, columns=["date", "ticker", "forward_return"])
    if path.suffix == ".csv":
        return pd.read_csv(path, usecols=["date", "ticker", "forward_return"])
    raise ValueError("Returns file must be .parquet or .csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--factor", required=True, type=Path,
                        help="Daily/formation-time factor file with ticker,date,value")
    parser.add_argument("--returns", required=True, type=Path,
                        help="Stock forward returns file with ticker,date,forward_return")
    parser.add_argument("--universe", type=Path, default=None,
                        help="OPTIONAL monthly universe: ticker,date,in_universe")
    parser.add_argument("--method", choices=(*METHODS, "standardized", "all"), default="all")
    parser.add_argument("--direction", choices=("high", "low"), default="high")
    parser.add_argument("--name", default="Factor", help="Factor label for CSV outputs")
    parser.add_argument("--output-dir", type=Path, default=Path("output/backtest/factor_returns"))
    parser.add_argument("--max-signal-age-days", type=int, default=7)
    parser.add_argument("--missing", choices=("strict", "observed"), default="strict")
    args = parser.parse_args()
    args.factor = project_path(args.factor)
    args.returns = project_path(args.returns)
    args.universe = project_path(args.universe) if args.universe is not None else None
    args.output_dir = project_path(args.output_dir)
    returns = _read_returns_file(args.returns)
    factor = load_monthly_factor_snapshot(args.factor, returns,
                                          max_signal_age_days=args.max_signal_age_days)
    universe = load_monthly_universe(args.universe, returns) if args.universe else None
    if universe is None:
        warnings.warn("No universe provided: results may differ from team's eligible stock universe.")
    print(f"Factor snapshots: {len(factor):,}; return rows: {len(returns):,}; "
          f"universe: {'yes' if universe is not None else 'no'}")
    methods = METHODS if args.method == "all" else (args.method,)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for method in methods:
        series = factor_return(factor, returns, method=method, direction=args.direction,
                               universe=universe, missing=args.missing)
        path = args.output_dir / f"{args.name.lower()}_{method}_returns.csv"
        series.to_csv(path, header=True)
        print(f"{method:15s} months={len(series):3d} valid={series.notna().sum():3d} "
              f"mean={series.mean():+.4%}  saved={path}")
    print("Returns are dated by FORMATION date; P&L realizes in the forward holding period.")


if __name__ == "__main__":
    main()
