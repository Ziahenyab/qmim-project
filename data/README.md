# Data

See the [project README](../README.md) for installation and execution order. Paths below are relative to the repository root. Returns are decimals (`0.01 = 1%`).

## Files and consumers

| Folder | Contents and purpose |
| --- | --- |
| `stock_data/` | Current daily prices, monthly panel, company information, shares, and SEC book-equity snapshots |
| `factors/` | Daily/monthly Size, Momentum, Value; monthly UMR and VR, all `date, ticker, value` |
| `factor_returns/` | Corresponding long-short return series; [conventions](factor_returns/README.md) |
| `returns/` | Daily/monthly stock forward and lagging returns |
| `universe/` | Daily/monthly base-universe flags |
| `market_returns/` | Daily/monthly market returns; monthly CSV used by the dynamic model |
| `additional_factors/` | Previously generated daily REV5/REV21, UMR, and VR files; not read by the current final-analysis notebook |

The final analysis requires `factors/monthly_{momentum,size,value,umr,vr}.parquet`,
`factor_returns/monthly_{momentum,size,value,umr,vr}_returns.parquet`,
`returns/monthly_forward_return.parquet`, `universe/universe_base_monthly.parquet`,
and `market_returns/monthly_market_returns.csv`.

## Stock inputs

- `stock_data/stock_daily.parquet`: `date, ticker, open, high, low, close, volume, vwap, transactions, adj_close`. Raw OHLC and adjusted close use different adjustment conventions.
- `stock_data/stock_monthly.parquet`: month-end prices, shares, market cap, book equity, filing dates, universe information, and other stock descriptors.
- `common_stocks.parquet`, `shares_outstanding.parquet`, `book_equity_facts.parquet`, `book_equity_filings.parquet`: reference/raw/intermediate inputs retained for provenance. These four files are also under `stock_data/`; current factor scripts read the assembled daily/monthly panels.

The underlying stock data were obtained from Polygon and SEC filings. The current repository has no complete raw stock-data download workflow. Confirm access, redistribution permission, and retrieval instructions with the data contributor. Git LFS is required for designated large files; run `git lfs pull` after cloning.

## Schemas and dates

| Dataset | Columns | Meaning of `date` |
| --- | --- | --- |
| Stock factors | `date, ticker, value` | Signal availability/formation date |
| Forward returns | `date, ticker, holding_end, holding_begin, forward_return` | Signal date to match a factor |
| Lagging returns | `date, ticker, holding_end, holding_begin, lagging_return` | Historical return ending on that date |
| Universe | `ticker, date, in_universe` | Membership for that signal date |
| Factor returns | `date, factor_return` | Holding end, when portfolio return becomes available |

Daily forward returns enter at t+1 and exit at t+2. Monthly forward returns use month-end signals, enter on the next month's first trading day, and exit on the following month's first trading day. Daily lagging returns end on the signal date; monthly lagging returns run from the previous month-end to the current confirmed month-end. Missing exact endpoints remain NaN.

## Construction

- `codes/original_factors/factor_construction_daily.py` and `factor_construction_monthly.py` write original factors to `data/factors/`. Size is market cap, Momentum is 12-2 momentum at the relevant frequency, and Value is book-to-market.
- `codes/universe_and_return/return_construction.py` writes four stock-return files from adjusted daily closes.
- `codes/universe_and_return/universe_construction.py` writes base universes. It requires nonmissing forward returns in [-90%, +100%] daily or [-90%, +200%] monthly, inclusive. This is an ex-post availability/outlier filter. Existing files are skipped.
- `codes/models/factor_return.py` writes holding-end-dated factor returns. Select original-factor filenames explicitly when rebuilding them; use the additional-factor entry point below for UMR/VR orientation.
- `python -m codes.additional_factors.additional_factors` computes on full daily history, retains daily 1%-99% winsorization, samples the monthly forward-return signal dates, and writes monthly UMR/VR factors and returns. UMR is long high; VR is long low. Missing warmup factor values remain in signal files; warmup and incomplete terminal holding periods are omitted from return files.

Legacy files in `data/additional_factors/` have wide schemas: `daily_reversal.parquet` contains REV5/REV21, `daily_umr.parquet` contains UMR, and `daily_volatility_ratio.parquet` contains VR. The current module does not regenerate these daily files or provide reversal functions. The monthly UMR/VR entry point recomputes from stock prices rather than reading these legacy outputs.

## Market data and limitations

`codes/universe_and_return/download_market_returns.py` produces the market CSVs from the Kenneth R. French Data Library. `market_returns/source/` retains ZIPs and provenance; `--offline` reuses those snapshots. An online refresh can change the available history.

Known stock-data issues include shares missing/stale around splits, imperfect filing availability, identifier history, and missing acquisition/delisting returns. Original daily Value uses monthly book-equity snapshots even though the signal frequency is daily. The ex-post universe is not a fully tradable point-in-time rule. Preserve frozen data and document any regeneration or correction.
