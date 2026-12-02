#!/usr/bin/env python3
"""Auditable 5-sigma winsorization of STOCK-LEVEL daily forward returns.

Concept discussed by the team:
    upper = Q3 + k * sigma
    lower = Q1 - k * sigma
    clipped_return = clip(raw_return, lower, upper)

The default is a ROBUST sigma estimate. For each REALIZED trading day, calculate
Q1, Q3, P1 and P99 across individual stock returns. Calculate the standard
deviation after temporarily clipping that day's returns to [P1, P99] to
prevent split errors (4999, 2299, ...) from inflating the standard deviation.
Then use Q1 +/- k*sigma to clip original stock returns. '--sigma raw' reproduces
exactly the unadjusted standard deviation version, for a sensitivity check.

Important:
- The clipping is at the stock-return level, BEFORE daily factor construction.
- All thresholds are date-specific, based only on returns REALIZED that day;
  they are never calculated using subsequent days. The adjusted realized return
  may be used as a feature only on dates AFTER that holding_end date.
- This is a DATA-ROBUSTNESS SCENARIO, NOT verified price/corporate-action repair,
  and NOT a guarantee of executable or bias-free returns. The existing daily
  universe may use future trading-status information.
- The original daily_forward_return.parquet is NEVER modified.

Input:
    data/returns/daily_forward_return.parquet
Output:
    data/returns/daily_forward_return_winsorized.parquet
    data/returns/winsor_5sigma_audit.csv
    data/returns/winsor_5sigma_daily_limits.csv
    data/returns/winsor_5sigma_manifest.json

Requirements: pip install duckdb pandas
Usage:
    python3 winsorize_daily_stock_returns.py --data-dir .
    python3 winsorize_daily_stock_returns.py --data-dir . --sigma raw \
        --output-prefix daily_forward_return_rawsigma  # compare original proposal
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sql_path(path: Path) -> str:
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', type=Path, default=Path('.'))
    ap.add_argument('--sigma', choices=['robust', 'raw'], default='robust',
                    help='robust: SD of 1%%/99%%-clipped returns (default); raw: SD of unaltered returns')
    ap.add_argument('--k', type=float, default=5.0, help='Standard deviations from Q1/Q3 (default 5)')
    ap.add_argument('--min-cross-section', type=int, default=30,
                    help='Minimum finite stocks per realized day to estimate bounds')
    ap.add_argument('--output-prefix', type=str, default='daily_forward_return_winsorized',
                    help='Name (without extension) of output Parquet in data/returns')
    ap.add_argument('--overwrite', action='store_true', help='Explicitly overwrite existing output')
    args = ap.parse_args()
    if args.k <= 0 or not (args.k < 100):
        ap.error('--k must be positive and <100')
    if args.min_cross_section < 3:
        ap.error('--min-cross-section must be >=3')
    if not args.output_prefix or '/' in args.output_prefix or '\\' in args.output_prefix:
        ap.error('--output-prefix must be a plain filename stem')
    root = args.data_dir.expanduser().resolve()
    source = root / 'data/returns/daily_forward_return.parquet'
    output_dir = root / 'data/returns'
    target = output_dir / f'{args.output_prefix}.parquet'
    audit = output_dir / ('winsor_5sigma_audit.csv' if args.sigma == 'robust'
                          else 'winsor_5sigma_rawsigma_audit.csv')
    bounds_file = output_dir / ('winsor_5sigma_daily_limits.csv' if args.sigma == 'robust'
                                else 'winsor_5sigma_rawsigma_daily_limits.csv')
    manifest = output_dir / ('winsor_5sigma_manifest.json' if args.sigma == 'robust'
                             else 'winsor_5sigma_rawsigma_manifest.json')
    if not source.is_file():
        raise FileNotFoundError(f'Missing input: {source}')
    if source == target:
        raise ValueError('Output must differ from the original file')
    if target.exists() and not args.overwrite:
        raise FileExistsError(f'{target} exists. Use --overwrite only if intentional.')
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError('DuckDB is required: python3 -m pip install duckdb') from exc

    con = duckdb.connect()
    con.execute('PRAGMA threads=4')
    try:
        print(f'Input: {source}')
        print(f'Method: Q1 - {args.k:g} sigma <= stock return <= Q3 + {args.k:g} sigma')
        print(f'Sigma estimator: {args.sigma}')
        print('1/3 Calculating daily cross-sectional bounds...')
        # Every group is the realized holding_end date, NOT the signal formation date.
        # Nonfinite observations are excluded ONLY from estimation; they remain
        # missing in the output and are not magically imputed.
        con.execute(f"""
            CREATE TEMP TABLE day_limits AS
            WITH valid AS (
                SELECT CAST(holding_end AS DATE) AS realized_date,
                       TRY_CAST(forward_return AS DOUBLE) AS r
                FROM read_parquet({sql_path(source)})
                WHERE isfinite(TRY_CAST(forward_return AS DOUBLE))
                  AND CAST(holding_end AS DATE) IS NOT NULL
            ),
            quantiles AS (
                SELECT realized_date, COUNT(*) AS n_stocks,
                       quantile_cont(r, 0.01) AS p01,
                       quantile_cont(r, 0.25) AS q1,
                       quantile_cont(r, 0.75) AS q3,
                       quantile_cont(r, 0.99) AS p99,
                       stddev_samp(r) AS sigma_raw
                FROM valid GROUP BY realized_date
            ),
            sigma_robust AS (
                SELECT v.realized_date,
                       stddev_samp(LEAST(GREATEST(v.r, q.p01), q.p99)) AS sigma_robust
                FROM valid AS v JOIN quantiles AS q USING(realized_date)
                GROUP BY v.realized_date
            )
            SELECT q.realized_date, q.n_stocks, q.p01, q.q1, q.q3, q.p99,
                   q.sigma_raw, s.sigma_robust,
                   GREATEST(-1.0, q.q1 - {args.k} *
                        {'q.sigma_raw' if args.sigma == 'raw' else 's.sigma_robust'}) AS lower_bound,
                   q.q3 + {args.k} *
                        {'q.sigma_raw' if args.sigma == 'raw' else 's.sigma_robust'} AS upper_bound
            FROM quantiles AS q
            JOIN sigma_robust AS s USING(realized_date)
        """)
        bad_dates = con.execute(f"""
            SELECT realized_date, n_stocks, lower_bound, upper_bound
            FROM day_limits
            WHERE n_stocks < {args.min_cross_section}
               OR lower_bound IS NULL OR upper_bound IS NULL
               OR NOT isfinite(lower_bound) OR NOT isfinite(upper_bound)
               OR lower_bound > upper_bound
            ORDER BY realized_date LIMIT 8
        """).fetchall()
        if bad_dates:
            raise ValueError(f'Insufficient/invalid cross-section; check these dates: {bad_dates}. '
                             'Do not silently leave these dates uncorrected.')
        missing_dates = con.execute(f"""
            SELECT DISTINCT CAST(holding_end AS DATE) AS realized_date
            FROM read_parquet({sql_path(source)})
            WHERE holding_end IS NOT NULL
            EXCEPT SELECT realized_date FROM day_limits
            LIMIT 8
        """).fetchall()
        if missing_dates:
            raise ValueError(f'No finite returns to estimate bounds on dates: {missing_dates}')

        con.execute(f"""
            CREATE TEMP VIEW audited_returns AS
            WITH original AS (
                SELECT CAST(r.date AS DATE) AS date,
                       CAST(r.ticker AS VARCHAR) AS ticker,
                       CAST(r.holding_begin AS DATE) AS holding_begin,
                       CAST(r.holding_end AS DATE) AS holding_end,
                       TRY_CAST(r.forward_return AS DOUBLE) AS raw_return,
                       d.lower_bound, d.upper_bound
                FROM read_parquet({sql_path(source)}) AS r
                LEFT JOIN day_limits AS d
                       ON CAST(r.holding_end AS DATE) = d.realized_date
            )
            SELECT *,
                   CASE WHEN raw_return IS NULL OR NOT isfinite(raw_return)
                             THEN NULL
                        WHEN lower_bound IS NULL OR upper_bound IS NULL
                             THEN NULL
                        ELSE LEAST(GREATEST(raw_return, lower_bound), upper_bound)
                   END AS adjusted_return
            FROM original
        """)
        print('2/3 Exporting new daily forward-return Parquet (original preserved)...')
        if target.exists() and args.overwrite:
            target.unlink()
        con.execute(f"""
            COPY (
              SELECT date, ticker, holding_begin, holding_end,
                     adjusted_return AS forward_return
              FROM audited_returns
            ) TO {sql_path(target)} (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        print('3/3 Exporting change log and daily thresholds...')
        con.execute(f"""
            COPY (
              SELECT date AS formation_date, ticker, holding_begin, holding_end,
                     raw_return, adjusted_return, lower_bound, upper_bound,
                     CASE WHEN raw_return > upper_bound THEN 'upper'
                          WHEN raw_return < lower_bound THEN 'lower'
                          ELSE 'other' END AS clipped_side
              FROM audited_returns
              WHERE raw_return IS NOT NULL AND adjusted_return IS NOT NULL
                AND raw_return <> adjusted_return
              ORDER BY ABS(raw_return-adjusted_return) DESC
            ) TO {sql_path(audit)} (HEADER, DELIMITER ',')
        """)
        con.execute(f"""
            COPY (SELECT * FROM day_limits ORDER BY realized_date)
            TO {sql_path(bounds_file)} (HEADER, DELIMITER ',')
        """)
        summary = con.execute("""
            SELECT COUNT(*) AS rows_total,
                   COUNT(*) FILTER(WHERE raw_return IS NOT NULL AND isfinite(raw_return)) AS finite_raw,
                   COUNT(*) FILTER(WHERE adjusted_return IS NULL) AS missing_output,
                   COUNT(*) FILTER(WHERE raw_return IS NOT NULL AND adjusted_return IS NOT NULL
                                        AND raw_return <> adjusted_return) AS n_clipped,
                   MAX(raw_return) AS max_raw,
                   MAX(adjusted_return) AS max_adjusted,
                   MIN(raw_return) AS min_raw,
                   MIN(adjusted_return) AS min_adjusted
            FROM audited_returns
        """).fetchone()
        keys = ['rows_total', 'finite_raw', 'missing_output', 'n_clipped',
                'max_raw', 'max_adjusted', 'min_raw', 'min_adjusted']
        stats = dict(zip(keys, summary))
        print('\nStock-return changes:')
        print('  Total rows:', stats['rows_total'])
        print('  Clipped rows:', stats['n_clipped'])
        print('  Original max:', stats['max_raw'])
        print('  Capped max:', stats['max_adjusted'])
        print('  Missing output (including original missing):', stats['missing_output'])
        print('\nKnown problem stocks (before -> after):')
        examples = con.execute("""
            SELECT ticker, holding_end, raw_return, adjusted_return,
                   lower_bound, upper_bound
            FROM audited_returns
            WHERE (ticker = 'PMD' AND holding_end = DATE '2024-12-04')
               OR (ticker = 'PME' AND holding_end = DATE '2022-12-22')
            ORDER BY holding_end
        """).fetchall()
        for row in examples:
            print(' ', row)

        payload = {
            'purpose': 'Sensitivity/robustness experiment ONLY, not verified corporate-action corrections',
            'input': str(source), 'input_sha256': sha256(source),
            'output': str(target), 'sigma_estimator': args.sigma, 'k': args.k,
            'definition': 'upper=Q3+k*sigma; lower=max(-1,Q1-k*sigma)',
            'robust_sigma_definition': 'SD of returns temporarily clipped to day-specific P01/P99',
            'cross_section_group': 'holding_end (realization date)',
            'min_stocks_per_day': args.min_cross_section,
            'source_raw_untouched': True,
            'stock_universe_tradability_bias_not_fixed': True,
            'input_price_corporate_actions_not_verified': True,
            'summary': stats,
        }
        manifest.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                       default=str) + '\n', encoding='utf-8')
        print('\nSaved:', target)
        print('Audit:', audit)
        print('Daily bounds:', bounds_file)
        print('Manifest:', manifest)
        print('\nWARNING: Clipping returns is a robustness scenario, NOT correction of stock prices.')
        print('         Existing future-based universe and market tradability risks remain.')
    finally:
        con.close()


if __name__ == '__main__':
    main()
