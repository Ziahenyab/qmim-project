#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QMIM | Momentum-only factor timing using the TEAM'S FIVE PARQUETS.

Three daily factor signals + monthly_forward_return are aligned to a monthly
formation date; daily_forward_return is checked but NOT used for MONTHLY P&L.
The monthly tradability universe is REQUIRED and automatically loaded from data/universe.
The DAILY universe is not applied to this MONTHLY strategy.

Common long-short sleeves: smallest-size, highest-B/M and highest-momentum
20% long; opposite 20% short. Momentum-only uses past M factor returns and
fixed rank allocations 3/6, 2/6, 1/6, selected on Validation only.

Run: python momentum.py --data-dir .
Output: results_momentum/*.csv (monthly returns, weights, grid, signals).
Requires pandas, numpy, pyarrow.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import sys
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codes._paths import PROJECT_ROOT, find_merged_input, project_path

FACTORS = ("Size", "Value", "Momentum")
RULES = {"Size": ("size_mcap", True),
         "Value": ("value_bm", False),
         "Momentum": ("momentum_12_2", False)}
TRAIN_START = pd.Period("2017-12", "M")
VAL_START = pd.Period("2022-11", "M")
VAL_END = pd.Period("2024-10", "M")
TEST_START = pd.Period("2024-11", "M")
TEST_END = pd.Period("2026-10", "M")
MOM_WINDOWS = (6, 12, 18)
FACTOR_TAIL = 0.20  # independently specified long/short percentile; NOT previous long-only 20/40/40
RANK_WEIGHTS = (3/6, 2/6, 1/6)


def find_input_file(path: str | None = None) -> Path:
    """Resolve a single input; never silently choose among ambiguous datasets."""
    if path:
        candidate = Path(path).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"No input file: {candidate}")
        return candidate
    folders = [PROJECT_ROOT / "data", PROJECT_ROOT, Path.cwd(), Path(__file__).resolve().parent,
               Path.home() / "Desktop" / "qmim project", Path.home() / "Desktop" / "QMIM PROJECT"]
    for folder in dict.fromkeys(p.resolve() for p in folders):
        if not folder.is_dir():
            continue
        matches = sorted(folder.glob("stock_signals_with_forward_returns*.parquet"))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise FileNotFoundError(f"Ambiguous Parquet inputs in {folder}: {[x.name for x in matches]}. Use --input.")
    raise FileNotFoundError("No stock_signals_with_forward_returns*.parquet found. Place next to scripts or use --input.")


def load_stock_data(path: str | Path) -> pd.DataFrame:
    """Validate the upstream stock-level panel; do not alter factor signals."""
    try:
        panel = pd.read_parquet(path)
    except ImportError as exc:
        raise RuntimeError("Parquet support missing. In the selected environment run: python -m pip install pyarrow") from exc
    return validate_stock_data(panel)


def validate_stock_data(df: pd.DataFrame) -> pd.DataFrame:
    required = {"formation_month", "holding_month", "ticker",
                "formation_eligible_three_signals", "forward_return_1m"}
    required.update(rule[0] for rule in RULES.values())
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing input columns: {missing}")
    frame = df.copy()
    for col in ("formation_month", "holding_month"):
        frame[col] = pd.PeriodIndex(pd.to_datetime(frame[col].astype(str), errors="coerce"), freq="M")
    if frame[["formation_month", "holding_month"]].isna().any().any():
        raise ValueError("Bad formation/holding month values")
    if frame.duplicated(["formation_month", "ticker"]).any():
        raise ValueError("Duplicate ticker per formation_month; do not double count holdings")
    frame = frame.loc[frame["formation_eligible_three_signals"].fillna(False).astype(bool)].copy()
    if frame.empty:
        raise ValueError("No formation-eligible rows")
    for col in ("size_mcap", "value_bm", "momentum_12_2"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame[["size_mcap", "value_bm", "momentum_12_2"]].isna().any().any():
        raise ValueError("Eligible stocks have missing formation-time factor signals")
    if not (frame["holding_month"] == frame["formation_month"] + 1).all():
        raise ValueError("Holding month must equal formation month + 1")
    frame["forward_return_1m"] = pd.to_numeric(frame["forward_return_1m"], errors="coerce")
    frame["forward_return_1m"] = frame["forward_return_1m"].replace([np.inf, -np.inf], np.nan)
    if (frame["forward_return_1m"].dropna() < -1 - 1e-10).any():
        raise ValueError("Unexpected stock simple returns < -100%; check input")
    return frame



# ------------------ Team's updated modular Parquet inputs ------------------
# This monthly strategy intentionally uses monthly_forward_return. The supplied
# daily_forward_return file is a DIFFERENT (T+1/T+2) trading target and is not
# mixed with the monthly factor signals/returns.

def find_team_data_dir(data_dir: str | None = None) -> Path:
    if data_dir:
        roots = [Path(data_dir).expanduser().resolve()]
    else:
        roots = [PROJECT_ROOT, Path.cwd(), Path(__file__).resolve().parent,
                 Path.home() / "Desktop" / "qmim project"]
    for root in dict.fromkeys(roots):
        for base in (root, root / "data"):
            if (base / "factors").is_dir() and (base / "returns").is_dir():
                return base
            if list(base.glob("daily_size*.parquet")) and list(base.glob("monthly_forward_return*.parquet")):
                return base
    raise FileNotFoundError("Team inputs not found: require factors/daily_{size,value,momentum}.parquet "
                            "and returns/monthly_forward_return.parquet. Use --data-dir.")


def _one_file(base: Path, folder: str, stem: str) -> Path:
    candidates = [base / folder / f"{stem}.parquet", base / f"{stem}.parquet"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    matches = sorted({p.resolve() for d in (base / folder, base) if d.exists()
                      for p in d.glob(f"{stem}*.parquet")})
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"Missing {stem}.parquet under {base} or {base/folder}")
    raise ValueError(f"Multiple {stem} files: {matches}; retain one canonical version")


def _daily_factor_monthly_snapshot(path: Path, cutoffs: pd.Series) -> pd.DataFrame:
    """Last factor observation on/before formation date, within that month.

    Stream ~12 million daily rows in bounded-memory batches; NEVER allow a
    daily signal published after the formation date into its stock selection.
    Returns ticker, formation_month, signal_date, value.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Install pyarrow in the selected Python interpreter") from exc
    parts = []
    reader = pq.ParquetFile(path)
    for batch in reader.iter_batches(batch_size=250_000,
                                     columns=["date", "ticker", "value"]):
        item = batch.to_pandas()
        item["date"] = pd.to_datetime(item["date"], errors="coerce")
        item["formation_month"] = item["date"].dt.to_period("M")
        item["cutoff"] = item["formation_month"].map(cutoffs)
        item = item.loc[item["date"].notna() & item["cutoff"].notna() &
                        (item["date"] <= item["cutoff"]),
                        ["ticker", "formation_month", "date", "value"]]
        if not item.empty:
            item = (item.sort_values("date", kind="stable")
                    .drop_duplicates(["formation_month", "ticker"], keep="last"))
            parts.append(item)
    if not parts:
        raise ValueError(f"No daily signals at monthly formation dates in {path}")
    out = (pd.concat(parts, ignore_index=True)
           .sort_values("date", kind="stable")
           .drop_duplicates(["formation_month", "ticker"], keep="last")
           .rename(columns={"date": "signal_date"}))
    return out


def _parse_universe_membership(values: pd.Series) -> pd.Series:
    """Parse membership flags without treating a string 'False' as True."""
    if pd.api.types.is_bool_dtype(values):
        return values.astype("boolean").fillna(False).astype(bool)
    mapped = values.astype("string").str.strip().str.lower().map({
        "true": True, "false": False, "1": True, "0": False,
        "yes": True, "no": False, "y": True, "n": False,
    })
    unknown = values.notna() & mapped.isna()
    if unknown.any():
        examples = values[unknown].astype(str).unique()[:5].tolist()
        raise ValueError(f"Unrecognized in_universe values: {examples}")
    return mapped.astype("boolean").fillna(False).astype(bool)


def _read_monthly_universe(path: Path, monthly_panel: pd.DataFrame
                           ) -> tuple[pd.DataFrame, pd.Series]:
    """Validate the monthly universe and match on (formation month, ticker).

    A missing row is INELIGIBLE; the universe must never be left-joined and
    silently ignored. A <=7-day formation-date difference is allowed for
    month-end vs last-trading-day representations and reported.
    """
    universe = pd.read_parquet(path, columns=["date", "ticker", "in_universe"])
    universe["date"] = pd.to_datetime(universe["date"], errors="coerce")
    if universe["date"].isna().any():
        raise ValueError(f"Invalid universe dates in {path}")
    universe["formation_month"] = universe["date"].dt.to_period("M")
    if universe.duplicated(["formation_month", "ticker"]).any():
        raise ValueError("Duplicate ticker/month in MONTHLY universe. Do not multiply stock returns")
    universe["in_universe"] = _parse_universe_membership(universe["in_universe"])
    universe = universe.rename(columns={"date": "universe_date"})
    merged = monthly_panel.merge(
        universe[["formation_month", "ticker", "universe_date", "in_universe"]],
        on=["formation_month", "ticker"], how="left", validate="one_to_one",
        indicator="_universe_merge")
    matched = merged["_universe_merge"].eq("both")
    if not matched.any():
        raise ValueError("No monthly universe rows match the return data. Check ticker/date conventions")
    delta = (merged.loc[matched, "date"] - merged.loc[matched, "universe_date"]).dt.days.abs()
    if delta.gt(7).any():
        sample = merged.loc[matched].loc[delta.gt(7),
                    ["date", "universe_date", "ticker"]].head(5)
        raise ValueError(f"Universe and return formation dates differ >7 days:\n{sample}")
    member = merged["in_universe"].astype("boolean").fillna(False).astype(bool)
    print("MONTHLY UNIVERSE FILTER:")
    print(f"  source: {path}")
    print(f"  rows: {len(universe):,}; in_universe=True: {universe['in_universe'].sum():,}")
    print(f"  matched with returns: {matched.sum():,}/{len(merged):,}; "
          f"unmatched excluded: {(~matched).sum():,}")
    print(f"  matched but excluded by in_universe=False: {(matched & ~member).sum():,}")
    print(f"  formation date mismatches within month: {delta.ne(0).sum():,}")
    merged = merged.drop(columns=["_universe_merge"])
    return merged, member


def load_team_monthly_data(data_dir: str | None = None,
                           universe_path: str | None = None,
                           max_signal_age_days: int = 7) -> tuple[pd.DataFrame, dict]:
    """Assemble team's DAILY signal files + MONTHLY forward returns.

    Forward-return `date` = formation date, `holding_begin`/`holding_end`
    describe future holding interval; the return is assigned to formation
    month + 1, NOT mislabeled as formation-month realized P&L.

    Requires a separate monthly universe file with date,ticker,in_universe.
    It is automatically located in data/universe/universe_base_monthly.parquet
    unless --universe is given. The daily universe is NOT substituted here.
    WARNING: the team must confirm `in_universe` is known at formation time;
    any definition requiring future tradability can introduce look-ahead bias.
    """
    base = find_team_data_dir(data_dir)
    files = {key: _one_file(base, "factors", f"daily_{key}")
             for key in ("size", "value", "momentum")}
    files["monthly_return"] = _one_file(base, "returns", "monthly_forward_return")
    # Existence is checked for clarity, but this monthly pipeline never uses
    # daily_forward_return to calculate realized monthly returns.
    files["daily_return"] = _one_file(base, "returns", "daily_forward_return")
    monthly = pd.read_parquet(files["monthly_return"],
                              columns=["date", "ticker", "holding_begin",
                                       "holding_end", "forward_return"])
    monthly["date"] = pd.to_datetime(monthly["date"], errors="coerce")
    if monthly["date"].isna().any():
        raise ValueError("monthly_forward_return has invalid formation dates")
    if monthly.duplicated(["date", "ticker"]).any():
        raise ValueError("Duplicate date/ticker in monthly_forward_return")
    monthly["formation_month"] = monthly["date"].dt.to_period("M")
    month_cutoffs = monthly.groupby("formation_month")["date"].max()
    if monthly.groupby("formation_month")["date"].nunique().max() != 1:
        raise ValueError("Multiple formation dates within one month; inspect upstream return definitions")
    panel = monthly.rename(columns={"forward_return": "forward_return_1m"})
    for factor, output in (("size", "size_mcap"),
                           ("value", "value_bm"),
                           ("momentum", "momentum_12_2")):
        daily = _daily_factor_monthly_snapshot(files[factor], month_cutoffs)
        daily = daily.rename(columns={"signal_date": f"signal_date_{factor}",
                                      "value": output})
        panel = panel.merge(daily, on=["formation_month", "ticker"],
                            how="left", validate="one_to_one")
        age = (panel["date"] - panel[f"signal_date_{factor}"]).dt.days
        stale = age.isna() | (age < 0) | (age > max_signal_age_days)
        panel.loc[stale, output] = np.nan
        print(f"{factor}: monthly signals matched "
              f"{panel[output].notna().sum():,}/{len(panel):,}; "
              f"invalid/stale (>{max_signal_age_days}d): {int(stale.sum()):,}")
    signal_good = panel[["size_mcap", "value_bm", "momentum_12_2"]].notna().all(axis=1)
    # Monthly rebalance uses MONTHLY membership at the formation date.
    # The daily universe is intended for separate daily-rebalancing experiments.
    if universe_path:
        universe_file = Path(universe_path).expanduser().resolve()
        if not universe_file.is_file():
            raise FileNotFoundError(f"Monthly universe not found: {universe_file}")
    else:
        universe_file = _one_file(base, "universe", "universe_base_monthly")
    panel, member = _read_monthly_universe(universe_file, panel)
    good = signal_good & member
    print("  usable 3-factor stock-months before universe:", f"{signal_good.sum():,}")
    print("  usable 3-factor stock-months AFTER universe:", f"{good.sum():,}")
    if not good.any():
        raise ValueError("Universe filter removed every stock-month. Check in_universe and date keys")
    print("WARNING: verify MONTHLY in_universe is ex-ante at formation date; "
          "future survival/tradability criteria create look-ahead bias.")
    try:
        daily_uni = _one_file(base, "universe", "universe_base_daily")
        print(f"Daily universe available (NOT used for monthly P&L): {daily_uni}")
    except FileNotFoundError:
        print("Daily universe not provided; fine for monthly strategy.")
    panel["formation_eligible_three_signals"] = good
    panel["holding_month"] = panel["formation_month"] + 1
    summary = {k: str(v) for k, v in files.items()}
    summary["universe_monthly"] = str(universe_file)
    print("MONTHLY rebalancing: daily_forward_return is NOT used; monthly_forward_return is used.")
    print("Rows in monthly stock-forward panel:", len(panel),
          "eligible:", int(panel["formation_eligible_three_signals"].sum()))
    return validate_stock_data(panel), summary


@dataclass
class FactorData:
    monthly: pd.DataFrame       # period-indexed monthly L/S factor returns (Size, Value, Momentum)
    positions: pd.DataFrame     # [date, ticker, factor, leg, factor_stock_weight]
    coverage: pd.DataFrame      # one record per factor-leg-month


def construct_long_short_factors(stock_daily: pd.DataFrame, tail: float = FACTOR_TAIL,
                                 missing_policy: str = "observed", min_coverage: float = 0.95
                                 ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create L/S factors from upstream *monthly* stock signals/forward returns.

    Ex-ante long/short cohorts are selected BEFORE seeing realized returns.
    Market-neutral stock sleeve weights sum to zero with gross absolute weight 2.
    In 'observed' mode, the two legs' available-return averages are used, but
    intended ex-ante holdings remain unchanged; coverage is reported separately.
    """
    if not 0 < tail < 0.5:
        raise ValueError("tail must be in (0,0.5) to avoid overlapping long/short cohorts")
    if missing_policy not in {"observed", "strict"} or not 0 < min_coverage <= 1:
        raise ValueError("missing_policy must be observed/strict and min_coverage in (0,1]")
    panel = validate_stock_data(stock_daily)
    returns_rows, position_rows, coverage_rows = [], [], []
    for formed, group in panel.groupby("formation_month", sort=True):
        target = group["holding_month"].iloc[0]
        if group["holding_month"].nunique() != 1:
            raise ValueError(f"Multiple holding months for {formed}")
        for factor, (column, ascending) in RULES.items():
            ordered = group.sort_values([column, "ticker"], ascending=[ascending, True], kind="stable")
            n = int(np.floor(len(ordered) * tail))
            if n < 2:
                raise ValueError(f"Insufficient universe to construct both {factor} legs at {formed}")
            legs = {"long": (ordered.iloc[:n], +1), "short": (ordered.iloc[-n:], -1)}
            leg_rets = {}
            for leg, (cohort, sign) in legs.items():
                realized = cohort["forward_return_1m"].dropna()
                leg_cov = len(realized) / n
                usable = (leg_cov >= min_coverage and len(realized) > 0 and
                          (missing_policy == "observed" or len(realized) == n))
                leg_rets[leg] = float(realized.mean()) if usable else np.nan
                coverage_rows.append({"date": str(target), "formation_month": str(formed),
                                      "factor": factor, "leg": leg, "n_selected": n,
                                      "n_observed": len(realized), "n_missing": n-len(realized),
                                      "coverage": leg_cov, "valid_return": usable})
                for ticker in cohort["ticker"].astype(str):
                    position_rows.append({"date": str(target), "formation_month": str(formed),
                                          "ticker": ticker, "factor": factor, "leg": leg,
                                          "factor_stock_weight": sign / n})
            returns_rows.append({"date": str(target), "factor": factor,
                                 "factor_return": leg_rets["long"]-leg_rets["short"]})
    long_returns = pd.DataFrame(returns_rows)
    if long_returns.empty or long_returns.duplicated(["date", "factor"]).any():
        raise ValueError("No L/S returns or duplicate monthly factor keys")
    monthly = long_returns.pivot(index="date", columns="factor", values="factor_return")
    monthly.index = pd.PeriodIndex(monthly.index, freq="M")
    monthly = monthly.reindex(columns=list(FACTORS)).sort_index()
    monthly = monthly.reindex(pd.period_range(monthly.index.min(), monthly.index.max(), freq="M"))
    monthly.index.name = "holding_month"
    positions = pd.DataFrame(position_rows)
    coverage = pd.DataFrame(coverage_rows)
    return monthly, positions, coverage


def _get_monthly(stock_daily: pd.DataFrame) -> pd.DataFrame:
    if set(FACTORS).issubset(stock_daily.columns):
        monthly = stock_daily[list(FACTORS)].copy()
        if "holding_month" in stock_daily.columns:
            monthly.index = stock_daily["holding_month"]
        monthly.index = pd.PeriodIndex(monthly.index.astype(str), freq="M")
        monthly = monthly.sort_index()
        if monthly.index.has_duplicates:
            raise ValueError("Duplicate holding month in factor returns")
        return monthly
    return construct_long_short_factors(stock_daily)[0]


def factor_momentum_weights(monthly: pd.DataFrame, look_back_period: int = 12) -> pd.DataFrame:
    """Compute rank-based momentum-only L/S factor sleeve weights known before t."""
    if look_back_period < 2:
        raise ValueError("look_back_period must be >=2 MONTHS")
    monthly = _get_monthly(monthly)
    monthly = monthly.reindex(pd.period_range(monthly.index.min(), monthly.index.max(), freq="M"))
    previous = monthly.shift(1)  # crucial: NEVER include holding-month return
    # standard compounded past M-month factor performance; require complete window
    strengths = (1.0 + previous).rolling(look_back_period, min_periods=look_back_period).apply(np.prod, raw=True) - 1.0
    if (1 + previous.dropna(how="all") < 0).any().any():
        raise ValueError("An L/S factor return < -100% makes compounded momentum invalid; inspect leverage")
    ranks = strengths.rank(axis=1, method="first", ascending=False)
    weights = ranks.replace({1.0: RANK_WEIGHTS[0], 2.0: RANK_WEIGHTS[1], 3.0: RANK_WEIGHTS[2]})
    weights.columns = list(FACTORS)
    weights.index.name = "holding_month"
    return weights


def returns_from_weights(monthly: pd.DataFrame, weights: pd.DataFrame,
                         start: pd.Period, end: pd.Period) -> pd.Series:
    monthly = _get_monthly(monthly)
    idx = pd.period_range(start, end, freq="M")
    realized = monthly.reindex(idx)[list(FACTORS)]
    applied = weights.reindex(idx)[list(FACTORS)]
    if realized.isna().any().any() or applied.isna().any().any():
        bad = idx[realized.isna().any(axis=1) | applied.isna().any(axis=1)]
        raise ValueError(f"Missing L/S factor history or realized returns in evaluation window: {list(map(str,bad[:12]))}. "
                         "Try --missing-policy observed or repair terminal returns; do not silently drop months.")
    if not np.allclose(applied.sum(axis=1).to_numpy(), 1.0):
        raise AssertionError("Factor allocation weights do not sum to 1")
    out = (applied * realized).sum(axis=1)
    out.name = "strategy_return"
    return out


def performance(r: pd.Series) -> dict:
    r = pd.Series(r, dtype=float)
    if len(r) < 2 or r.isna().any():
        raise ValueError("Need >=2 consecutive finite return months")
    std = r.std(ddof=1)
    wealth = (1 + r).cumprod()
    if (wealth <= 0).any():
        raise ValueError("Portfolio wealth nonpositive (L/S gross leverage); standard compounded metrics invalid")
    peaks = np.maximum.accumulate(np.r_[1.0, wealth.to_numpy()])[1:]
    return {"months": len(r), "mean_monthly_return": r.mean(),
            "annualized_mean_return": r.mean() * 12,
            "annualized_volatility": std * np.sqrt(12),
            "return_vol_ratio": r.mean()/std if std > 0 else np.nan,
            "cumulative_return": wealth.iloc[-1]-1,
            "max_drawdown": float((wealth.to_numpy()/peaks - 1).min())}


def equal_weight_returns(monthly: pd.DataFrame, start: pd.Period, end: pd.Period) -> pd.Series:
    idx = pd.period_range(start, end, freq="M")
    benchmark = pd.DataFrame(1/3, index=idx, columns=list(FACTORS))
    return returns_from_weights(monthly, benchmark, start, end)


def combine_stock_signals(positions: pd.DataFrame, factor_weights: pd.DataFrame,
                          start: pd.Period | None = None,
                          end: pd.Period | None = None) -> pd.DataFrame:
    """Convert factor allocations to ex-ante signed stock target weights.

    The `date` field is the HOLDING MONTH YYYY-MM, NOT an actual execution date.
    Positions represent targets, not a verified realized trade P&L.
    """
    long_weights = factor_weights.copy()
    if start is not None:
        long_weights = long_weights.loc[start:]
    if end is not None:
        long_weights = long_weights.loc[:end]
    long_weights.index = long_weights.index.astype(str)
    factor_long = (long_weights.reset_index().rename(columns={"holding_month":"date"})
                   .melt(id_vars="date", value_vars=list(FACTORS), var_name="factor", value_name="factor_weight"))
    joined = positions.merge(factor_long, on=["date", "factor"], how="inner", validate="many_to_one")
    joined = joined.dropna(subset=["factor_weight"])
    if joined.empty:
        raise ValueError("No factor weights align to stock-level positions")
    joined["signal"] = joined["factor_stock_weight"] * joined["factor_weight"]
    signals = (joined.groupby(["date", "ticker"], as_index=False, sort=True)["signal"].sum())
    # Verify gross/net at the FACTOR level, not after netting cross-factor overlaps.
    group_check = joined.groupby(["date", "factor"])["signal"].sum()
    if not np.allclose(group_check, 0, atol=1e-9):
        raise AssertionError("A stock-level factor sleeve is not dollar-neutral")
    return signals[["ticker", "date", "signal"]]


def momentum(stock_daily: pd.DataFrame, look_back_period: int = 12) -> pd.DataFrame:
    """Team-compatible standalone model: stock weights [ticker, date, signal].

    `stock_daily` follows the GitHub stub name, but must contain the project
    MONTHLY panel with signals and 1-month forward returns, NOT raw OHLCV data.
    """
    monthly, positions, _ = construct_long_short_factors(stock_daily)
    weights = factor_momentum_weights(monthly, look_back_period)
    return combine_stock_signals(positions, weights)


def hyperparameter_tuning(stock_daily: pd.DataFrame,
                          look_back_periods: Sequence[int] = MOM_WINDOWS) -> pd.DataFrame:
    """Only use 2022-11 through 2024-10 for selecting factor-momentum M."""
    monthly = _get_monthly(stock_daily)
    rows = []
    for m in look_back_periods:
        weights = factor_momentum_weights(monthly, int(m))
        val = returns_from_weights(monthly, weights, VAL_START, VAL_END)
        rows.append({"momentum_lookback": int(m), **performance(val)})
    return pd.DataFrame(rows).sort_values(["return_vol_ratio", "momentum_lookback"],
                                          ascending=[False, True]).reset_index(drop=True)


def run(input_path: Path | pd.DataFrame, output_dir: Path, tail: float = FACTOR_TAIL,
        missing_policy: str = "observed", min_coverage: float = 0.95,
        export_stock_signals: bool = True) -> None:
    panel = validate_stock_data(input_path) if isinstance(input_path, pd.DataFrame) else load_stock_data(input_path)
    monthly, positions, coverage = construct_long_short_factors(panel, tail, missing_policy, min_coverage)
    grid = hyperparameter_tuning(monthly)
    if grid.empty or grid["return_vol_ratio"].isna().any():
        raise ValueError("Could not choose Momentum window on Validation")
    chosen_m = int(grid.iloc[0]["momentum_lookback"])
    weights = factor_momentum_weights(monthly, chosen_m)
    val = returns_from_weights(monthly, weights, VAL_START, VAL_END)
    test = returns_from_weights(monthly, weights, TEST_START, TEST_END)
    rows = []
    for sample, a, b, r in [("Validation", VAL_START, VAL_END, val),
                            ("Test", TEST_START, TEST_END, test)]:
        rows.append({"sample": sample, "strategy": "Momentum-only L/S", "M": chosen_m, **performance(r)})
        rows.append({"sample": sample, "strategy": "Equal-weight L/S factor sleeves", "M": np.nan,
                     **performance(equal_weight_returns(monthly, a, b))})
    summary = pd.DataFrame(rows)
    test_returns = pd.DataFrame({"Momentum-only L/S":test,
                                 "Equal-weight L/S":equal_weight_returns(monthly, TEST_START, TEST_END)})
    test_returns.index = test_returns.index.astype(str)
    test_returns.index.name = "holding_month"
    test_weights = weights.loc[TEST_START:TEST_END].copy()
    test_weights.index = test_weights.index.astype(str)
    test_weights.index.name = "holding_month"

    print("\n=== LONG-SHORT STOCK FACTORS | MOMENTUM-ONLY ALLOCATION ===")
    print(f"Input: TEAM modular monthly-aligned panel | eligible stocks: {len(panel):,} | tail per leg: {tail:.0%}")
    print("Convention: long leg +1; short leg -1; gross stock exposure=2 per factor sleeve")
    print("Missing-return policy:", missing_policy, "; min leg coverage:", min_coverage)
    val_cover = coverage[coverage["date"].between(str(VAL_START), str(VAL_END))]
    print("Validation leg coverage (min/mean):\n",val_cover.groupby(["factor", "leg"])["coverage"].agg(["min", "mean"]).round(4).to_string())
    print("\nMOMENTUM-ONLY VALIDATION GRID:\n", grid[["momentum_lookback", "months", "return_vol_ratio"]].round(5).to_string(index=False))
    print("Chosen M using Validation only:",chosen_m)
    print("\nVALIDATION / TEST SUMMARY:\n", summary.round(5).to_string(index=False))
    print("WARNING: Observed-only missing-return averages can bias delisting/short returns; no trading/borrow costs included.")
    print("WARNING: Test dates were already viewed in the larger project: comparisons are post-hoc, not a new blind holdout.")
    output_dir.mkdir(parents=True, exist_ok=True)
    grid.to_csv(output_dir / "momentum_validation_grid.csv", index=False)
    summary.to_csv(output_dir / "momentum_summary.csv", index=False)
    test_returns.to_csv(output_dir / "momentum_oos_returns.csv")
    test_weights.to_csv(output_dir / "momentum_oos_factor_weights.csv")
    if export_stock_signals:
        signals = combine_stock_signals(positions, weights, TEST_START, TEST_END)
        signals.to_csv(output_dir / "momentum_signals.csv", index=False)
    print("\nSaved results to:",output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="TEAM DATA: monthly L/S factors + momentum-only factor timing")
    parser.add_argument("--data-dir", default=None,
                        help="Root with data/factors and data/returns, or the data/ folder itself")
    parser.add_argument("--universe", default=None,
                        help="Override required MONTHLY date,ticker,in_universe file (default: auto-find data/universe/universe_base_monthly.parquet)")
    parser.add_argument("--max-signal-age-days", type=int, default=7)
    parser.add_argument("--input", default=None, help="LEGACY premerged monthly panel, only if explicitly provided")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--tail", type=float, default=FACTOR_TAIL)
    parser.add_argument("--missing-policy", choices=["observed", "strict"], default="observed")
    parser.add_argument("--min-leg-coverage", type=float, default=0.95)
    parser.add_argument("--no-stock-signals", action="store_true")
    args = parser.parse_args()
    if args.input:
        path = Path(args.input).expanduser().resolve()
        panel = load_stock_data(path)
        data_root = path.parent
        print("WARNING: using LEGACY premerged source, not the five modular Parquet files")
    else:
        panel, sources = load_team_monthly_data(args.data_dir, args.universe,
                                                args.max_signal_age_days)
        base = find_team_data_dir(args.data_dir)
        data_root = base.parent if base.name.lower() == "data" else base
        path = Path(sources["monthly_return"])
    out = Path(args.output_dir).expanduser().resolve() if args.output_dir else data_root / "results_momentum"
    # run() accepts an in-memory panel so no redundant scans of daily Parquets.
    run(panel, out, args.tail, args.missing_policy,
        args.min_leg_coverage, not args.no_stock_signals)

if __name__ == "__main__":
    main()
