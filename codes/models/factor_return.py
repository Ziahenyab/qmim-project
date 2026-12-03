"""Equal-weight long-short 20% factor returns, dated by holding_end."""
from __future__ import annotations

import argparse
from numbers import Integral
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codes._paths import project_path


def _validate_frame(frame: pd.DataFrame, columns: list[str], source: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{source} must be a DataFrame")
    if not set(columns).issubset(frame.columns):
        raise ValueError(f"{source} must contain {columns}")
    out = frame[columns].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    if out["date"].isna().any():
        raise ValueError(f"Invalid dates in {source}")
    if out["date"].dt.tz is not None:
        raise ValueError(f"Timezone-aware dates not supported: {source}")
    out["date"] = out["date"].dt.normalize()
    out["ticker"] = out["ticker"].astype("string").str.strip()
    if out["ticker"].isna().any() or out["ticker"].eq("").any():
        raise ValueError(f"Empty/missing ticker in {source}")
    if out.duplicated(["date", "ticker"]).any():
        raise ValueError(f"Duplicate (date, ticker) in {source}")
    return out


def _finite_numbers(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _validate_factor(factor: pd.DataFrame) -> pd.DataFrame:
    out = _validate_frame(factor, ["date", "ticker", "value"], "factor")
    out["value"] = _finite_numbers(out["value"])
    return out


def _holding_end_map(returns: pd.DataFrame) -> pd.Series:
    pairs = returns[["date", "holding_end"]].drop_duplicates()
    if pairs["date"].duplicated().any():
        raise ValueError("Each signal date must map to exactly one holding_end")
    return pairs.set_index("date")["holding_end"]


def _validate_returns(forward_return: pd.DataFrame) -> pd.DataFrame:
    out = _validate_frame(forward_return,
                          ["date", "ticker", "holding_end", "forward_return"],
                          "forward_return")
    end = pd.to_datetime(out["holding_end"], errors="coerce")
    if (out["holding_end"].notna() & end.isna()).any():
        raise ValueError("Invalid holding_end dates")
    if end.dt.tz is not None:
        raise ValueError("Timezone-aware holding_end dates not supported")
    out["holding_end"] = end.dt.normalize()
    out["forward_return"] = _finite_numbers(out["forward_return"])
    if (out["forward_return"] < -1 - 1e-10).any():
        raise ValueError("Simple forward returns below -100%")
    if (out["holding_end"] <= out["date"]).any():
        raise ValueError("holding_end must be later than the signal date")
    if (out["forward_return"].notna() & out["holding_end"].isna()).any():
        raise ValueError("Valid forward_return is missing holding_end")
    _holding_end_map(out)
    return out


def _validate_universe(universe: pd.DataFrame) -> pd.DataFrame:
    out = _validate_frame(universe, ["date", "ticker", "in_universe"], "universe")
    flags = out["in_universe"].astype("string").str.lower().str.strip().map({
        "true": True, "false": False, "1": True, "0": False,
        "yes": True, "no": False, "y": True, "n": False,
    })
    if (out["in_universe"].notna() & flags.isna()).any():
        raise ValueError("Unrecognized in_universe flags")
    out["in_universe"] = flags.fillna(False).astype(bool)
    return out


def _eligible_returns(returns: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    active = universe.loc[universe["in_universe"], ["date", "ticker"]]
    return returns.loc[returns["forward_return"].notna(),
                       ["date", "ticker", "forward_return"]].merge(
        active, on=["date", "ticker"], how="inner", validate="one_to_one")


def calculate_factor_return(
    factor: pd.DataFrame,
    forward_return: pd.DataFrame,
    universe: pd.DataFrame,
    direction: str = "high",
    min_stocks: int = 10,
) -> pd.DataFrame:
    """Match all inputs before ranking; return [date, factor_return].

    Each leg holds floor(N / 5) stocks with budgets +1/-1. Ticker order
    breaks ties. Output date is holding_end, not the input signal date.
    Every signal date in factor must have at least min_stocks eligible stocks.
    """
    if direction not in ("high", "low"):
        raise ValueError("direction must be 'high' or 'low'")
    if isinstance(min_stocks, bool) or not isinstance(min_stocks, Integral) or min_stocks < 10:
        raise ValueError("min_stocks must be an integer >= 10")
    f = _validate_factor(factor)
    r = _validate_returns(forward_return)
    u = _validate_universe(universe)
    if f.empty:
        raise ValueError("factor is empty")

    panel = f.loc[f["value"].notna()].merge(
        _eligible_returns(r, u), on=["date", "ticker"], how="inner",
        validate="one_to_one")
    counts = panel.groupby("date").size().reindex(f["date"].unique(), fill_value=0).sort_index()
    insufficient = counts[counts < min_stocks]
    if not insufficient.empty:
        examples = ", ".join(f"{date:%Y-%m-%d}: {count}" for date, count in insufficient.head().items())
        raise ValueError(f"Eligible stocks below min_stocks={min_stocks} on "
                         f"{len(insufficient)} date(s) ({examples})")

    panel = panel.sort_values(["date", "value", "ticker"],
                              ascending=[True, direction == "low", True], kind="stable")
    rank = panel.groupby("date").cumcount()
    n = panel["date"].map(counts)
    leg_size = n // 5
    long_return = panel.loc[rank < leg_size].groupby("date")["forward_return"].mean()
    short_return = panel.loc[rank >= n - leg_size].groupby("date")["forward_return"].mean()
    result = (long_return - short_return).rename("factor_return").reset_index()
    result["date"] = result["date"].map(_holding_end_map(r))
    if result["date"].isna().any() or result["date"].duplicated().any():
        raise ValueError("Output holding_end dates must be nonmissing and unique")
    return result[["date", "factor_return"]].sort_values("date").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factor", nargs="+", help="Factor basenames; default: all daily/monthly factors")
    parser.add_argument("--direction", choices=("high", "low"),
                        help="Default: low for size, high for other factors")
    parser.add_argument("--min-stocks", type=int, default=10)
    args = parser.parse_args()
    if args.min_stocks < 10:
        parser.error("--min-stocks must be >= 10")
    data_dir = project_path("data")
    paths = (sorted(data_dir.joinpath("factors").glob("*.parquet")) if args.factor
             is None else [data_dir / "factors" / name for name in args.factor])
    paths = [p for p in paths if p.stem.startswith(("daily_", "monthly_"))]
    if not paths:
        raise ValueError("No daily/monthly factor files found")
    output_dir = data_dir / "factor_returns"
    output_dir.mkdir(parents=True, exist_ok=True)

    for freq in ("daily", "monthly"):
        freq_paths = [p for p in paths if p.stem.startswith(freq + "_")]
        if not freq_paths:
            continue
        returns = _validate_returns(pd.read_parquet(data_dir / "returns" / f"{freq}_forward_return.parquet"))
        universe = _validate_universe(pd.read_parquet(data_dir / "universe" / f"universe_base_{freq}.parquet"))
        eligible = _eligible_returns(returns, universe)[["date", "ticker"]]
        last_complete = _holding_end_map(returns).dropna().index.max()
        for path in freq_paths:
            factor = _validate_factor(pd.read_parquet(path))
            counts = factor.loc[factor["value"].notna()].merge(
                eligible, on=["date", "ticker"], how="inner", validate="one_to_one"
            ).groupby("date").size()
            usable = counts[counts >= args.min_stocks]
            if usable.empty:
                raise ValueError(f"{path.name}: no date has enough eligible stocks")
            start = usable.index.min()
            dates = factor["date"].drop_duplicates()
            warmup = int((dates < start).sum())
            tail = int((dates > last_complete).sum())
            factor = factor.loc[factor["date"].between(start, last_complete)]
            name = path.stem.removeprefix(freq + "_")
            direction = args.direction or ("low" if name == "size" else "high")
            result = calculate_factor_return(factor, returns, universe, direction, args.min_stocks)
            result = result.dropna(subset=["factor_return"])
            output = output_dir / f"{freq}_{name}_returns.parquet"
            result.to_parquet(output, index=False)
            print(f"{output.name}: {len(result):,} periods; direction={direction}; "
                  f"skipped {warmup} warmup and {tail} incomplete tail dates")


if __name__ == "__main__":
    main()
