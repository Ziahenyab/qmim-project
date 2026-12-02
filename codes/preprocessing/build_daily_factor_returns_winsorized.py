#!/usr/bin/env python3
"""Rebuild daily long-short factor returns using a separate Winsorized stock-return file.

Model input files (all are formation-date keyed):
    data/factors/daily_{size,value,momentum}.parquet : date,ticker,value
    data/returns/daily_forward_return_winsorized.parquet : date,ticker,holding_begin,holding_end,forward_return
    data/universe/universe_base_daily.parquet       : date,ticker,in_universe

Output (date = REALIZATION / holding_end date):
    data/factor_returns_daily_winsorized/{size,value,momentum}_daily_long_short_20_returns.csv
    data/factor_returns_daily_winsorized/daily_construction_diagnostics.csv

Every formation day: rank *eligible stock signals*, buy top 20%, short bottom
20%, equal-weight within each side (long +1, short -1). Ranking uses ONLY
formation-date signals, never future realized returns. Under strict missing
policy, any missing selected stock return makes the whole day NaN.

This portfolio is DAILY REBALANCED: its volatility is an approximation for
monthly-rebalanced factor sleeves, not the realized risk of fixed monthly
holdings. Daily universe membership must be ex ante; if membership was defined
using future tradeability, the upstream universe still has look-ahead bias.

Dependency: pip install duckdb pandas numpy
Run: python3 build_daily_factor_returns_winsorized.py --data-dir .
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

FACTOR_DIRECTIONS = {"size": "low", "value": "high", "momentum": "high"}


def file_path(root: Path, relative: str) -> Path:
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(f"Missing required input: {path}")
    return path


def daily_factor_query(factor: Path, returns: Path, universe: Path,
                       direction: str, percentile: float, min_stocks: int) -> str:
    """Generate a no-lookahead SQL portfolio construction query.

    Join on exact formation (date,ticker). A later holding_end is only used
    for realized P&L dating; it does not influence stock selection.
    """
    def parquet(path: Path) -> str:
        # DuckDB string literal quoting for paths with spaces or apostrophes.
        return "read_parquet('" + str(path).replace("'", "''") + "')"

    long_sort, short_sort = ("ASC", "DESC") if direction == "low" else ("DESC", "ASC")
    long_tie, short_tie = ("ASC", "DESC") if direction == "low" else ("ASC", "DESC")

    return f"""
    WITH eligible AS (
        SELECT CAST(f.date AS DATE) AS formation_date,
               CAST(f.ticker AS VARCHAR) AS ticker,
               TRY_CAST(f.value AS DOUBLE) AS score
        FROM {parquet(factor)} AS f
        JOIN {parquet(universe)} AS u
          ON CAST(f.date AS DATE) = CAST(u.date AS DATE)
         AND CAST(f.ticker AS VARCHAR) = CAST(u.ticker AS VARCHAR)
        WHERE LOWER(TRIM(CAST(u.in_universe AS VARCHAR))) IN ('true', '1', 'yes', 'y')
          AND TRY_CAST(f.value AS DOUBLE) IS NOT NULL
          AND isfinite(TRY_CAST(f.value AS DOUBLE))
    ),
    ranked AS (
        SELECT *,
               COUNT(*) OVER(PARTITION BY formation_date) AS n_eligible,
               ROW_NUMBER() OVER(PARTITION BY formation_date
                                 ORDER BY score {long_sort}, ticker {long_tie}) AS long_rank,
               ROW_NUMBER() OVER(PARTITION BY formation_date
                                 ORDER BY score {short_sort}, ticker {short_tie}) AS short_rank
        FROM eligible
    ),
    positions AS (
        SELECT *, CAST(FLOOR(n_eligible * {percentile}) AS INTEGER) AS n_leg
        FROM ranked
    ),
    selected AS (
        SELECT p.formation_date, p.ticker, p.n_eligible, p.n_leg,
               CASE WHEN p.long_rank <= p.n_leg THEN 1.0 / p.n_leg
                    WHEN p.short_rank <= p.n_leg THEN -1.0 / p.n_leg
                    ELSE 0.0 END AS weight
        FROM positions AS p
        WHERE p.n_eligible >= {min_stocks} AND p.n_leg >= 1
    ),
    portfolio AS (
        SELECT s.formation_date,
               MAX(s.n_eligible) AS n_eligible,
               MAX(s.n_leg) AS n_leg,
               COUNT(*) FILTER(WHERE s.weight <> 0) AS n_selected,
               SUM(CASE WHEN s.weight <> 0 AND
                         (r.forward_return IS NULL OR
                          NOT isfinite(TRY_CAST(r.forward_return AS DOUBLE)))
                        THEN 1 ELSE 0 END) AS n_missing_selected,
               SUM(CASE WHEN s.weight <> 0
                         AND isfinite(TRY_CAST(r.forward_return AS DOUBLE))
                        THEN s.weight * TRY_CAST(r.forward_return AS DOUBLE)
                        ELSE 0.0 END) AS observed_profit
        FROM selected AS s
        LEFT JOIN {parquet(returns)} AS r
          ON s.formation_date = CAST(r.date AS DATE)
         AND s.ticker = CAST(r.ticker AS VARCHAR)
        GROUP BY s.formation_date
    ),
    realized_days AS (
        SELECT CAST(date AS DATE) AS formation_date,
               MIN(CAST(holding_begin AS DATE)) AS holding_begin,
               MIN(CAST(holding_end AS DATE)) AS realized_date,
               COUNT(DISTINCT CAST(holding_end AS DATE)) AS end_date_count
        FROM {parquet(returns)}
        GROUP BY CAST(date AS DATE)
    )
    SELECT p.formation_date, d.holding_begin, d.realized_date,
           p.n_eligible, p.n_leg, p.n_selected, p.n_missing_selected,
           CASE WHEN p.n_missing_selected > 0 OR d.realized_date IS NULL
                 THEN NULL ELSE p.observed_profit END AS factor_return,
           d.end_date_count
    FROM portfolio AS p
    LEFT JOIN realized_days AS d USING (formation_date)
    ORDER BY p.formation_date
    """


def run(data_dir: Path, output_dir: Path, percentile: float = 0.20,
        min_stocks: int = 20, allow_missing: bool = False,
        stock_returns_path: Path | None = None) -> dict[str, pd.DataFrame]:
    """Build the three factor-return series with a shared stock universe."""
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError("Install DuckDB first: python3 -m pip install duckdb") from exc

    if not 0 < percentile <= 0.5:
        raise ValueError("--percentile must be within (0, 0.5]")
    if min_stocks < 2:
        raise ValueError("--min-stocks must be at least 2")

    stock_returns = stock_returns_path or (data_dir / "data/returns/daily_forward_return_winsorized.parquet")
    if not stock_returns.is_file():
        raise FileNotFoundError(f"Missing Winsorized stock returns: {stock_returns}; run winsorize_daily_stock_returns.py first")
    universe = file_path(data_dir, "data/universe/universe_base_daily.parquet")
    output_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")

    # Fail loudly on duplicate source keys, which otherwise multiply join rows
    # and invalidate portfolio weights. The five checks scan each input once.
    print("Checking formation-date/ticker keys (3 factors + returns + universe)...")
    check_files = [stock_returns, universe] + [
        file_path(data_dir, f"data/factors/daily_{factor}.parquet")
        for factor in FACTOR_DIRECTIONS
    ]
    for source in check_files:
        quoted = str(source).replace("'", "''")
        duplicates = con.execute(f"""
            SELECT 1
            FROM read_parquet('{quoted}')
            GROUP BY CAST(date AS DATE), CAST(ticker AS VARCHAR)
            HAVING COUNT(*) > 1
            LIMIT 1
        """).fetchone()
        if duplicates is not None:
            raise ValueError(f"Duplicate (date,ticker) records in {source}")

    summaries = []
    all_outputs = {}
    for factor, direction in FACTOR_DIRECTIONS.items():
        signal = file_path(data_dir, f"data/factors/daily_{factor}.parquet")
        query = daily_factor_query(signal, stock_returns, universe,
                                   direction=direction, percentile=percentile,
                                   min_stocks=min_stocks)
        result = con.execute(query).fetchdf()
        if result.empty:
            raise ValueError(f"No eligible formation days for {factor}")
        result["formation_date"] = pd.to_datetime(result["formation_date"])
        result["holding_begin"] = pd.to_datetime(result["holding_begin"])
        result["realized_date"] = pd.to_datetime(result["realized_date"])

        if result["formation_date"].duplicated().any():
            raise ValueError(f"Duplicate formation date for {factor}")
        if (result["end_date_count"].fillna(0) != 1).any():
            raise ValueError(f"Multiple/missing holding_end dates for {factor}")
        if ((result["holding_begin"] <= result["formation_date"]) |
            (result["realized_date"] < result["holding_begin"])).any():
            raise ValueError("Invalid date alignment: holding period must follow signal formation")
        if (result["n_selected"] != 2 * result["n_leg"]).any():
            raise ValueError("Long and short legs are not disjoint/equal-size")
        if result["realized_date"].duplicated().any():
            raise ValueError(f"Multiple formation dates realize on same day for {factor}")
        missing_days = int(result["n_missing_selected"].gt(0).sum())
        result["factor"] = factor
        summaries.append(result)

        out = (result.rename(columns={"realized_date": "date", "factor_return": "return"})
                [["date", "return"]].sort_values("date"))
        file = output_dir / f"{factor}_daily_long_short_20_returns.csv"
        out.to_csv(file, index=False, date_format="%Y-%m-%d")
        all_outputs[factor] = out
        print(f"{factor.capitalize():9s} | formation days: {len(out):4d} | "
              f"valid: {out['return'].notna().sum():4d} | "
              f"incomplete: {missing_days:4d} | saved: {file}")

    diag = pd.concat(summaries, ignore_index=True)
    diag.to_csv(output_dir / "daily_construction_diagnostics.csv", index=False)
    print("\nTiming: date = holding_end (realized), not signal formation date.")
    if diag["n_missing_selected"].gt(0).any():
        print("WARNING: missing selected stocks' returns => NaN days; no silent survivor-only averaging.")
        if not allow_missing:
            raise ValueError("Incomplete selected-stock daily forward returns. "
                             "Inspect daily_construction_diagnostics.csv before training; "
                             "--allow-missing only allows files to be exported for diagnostics.")
    print("WARNING: Daily universe may use future tradability. Audit its construction before claiming bias-free results.")
    return all_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--percentile", type=float, default=0.20)
    parser.add_argument("--min-stocks", type=int, default=20)
    parser.add_argument("--allow-missing", action="store_true",
                        help="Keep NaN days for diagnosing missing stock returns (default raises)")
    parser.add_argument("--returns-path", type=Path,
                        help="Override stock-return input Parquet (default: winsorized file)")
    args = parser.parse_args()
    root = args.data_dir.expanduser().resolve()
    dest = args.output_dir or (root / "data/factor_returns_daily_winsorized")
    returns_path = args.returns_path.expanduser().resolve() if args.returns_path else None
    run(root, dest, args.percentile, args.min_stocks, args.allow_missing, returns_path)


if __name__ == "__main__":
    main()
