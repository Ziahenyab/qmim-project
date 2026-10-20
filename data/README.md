# Data inventory

This directory contains six return-data files from two sources. The date ranges, row counts, and column counts below describe the files currently stored here. Individual series may start later or have missing observations within those ranges.

| File (relative to this directory) | Source and contents | Geographic coverage | Frequency | Dates in file | Rows | Return columns |
| --- | --- | --- | --- | --- | ---: | ---: |
| `Betting Against Beta Equity Factors Daily.xlsx` | AQR Betting Against Beta (BAB) equity factor returns | U.S. and 23 international equity markets; global and regional aggregates | Daily | 1930-12-01 to 2026-07-31 | 25,369 | 29 |
| `Betting Against Beta Equity Factors Monthly.xlsx` | AQR BAB equity factor returns | Same as above | Monthly | 1930-12 to 2026-07 | 1,148 | 29 |
| `Quality Minus Junk Factors Daily.xlsx` | AQR Quality Minus Junk (QMJ) equity factor returns | Same as above | Daily | 1957-07-01 to 2026-07-31 | 17,769 | 29 |
| `Quality Minus Junk Factors Monthly.xlsx` | AQR QMJ equity factor returns | Same as above | Monthly | 1957-07 to 2026-07 | 829 | 29 |
| `scs/managed_portfolios_anom_50.csv` | Kozak, Nagel, and Santosh market and characteristic-managed portfolio returns | U.S. equities only | Monthly | 1963-07 to 2017-12 | 654 | 52 |
| `scs/managed_portfolios_anom_d_50.csv` | Same as above | U.S. equities only | Daily | 1963-07-02 to 2017-12-29 | 13,719 | 52 |

## AQR: BAB and QMJ

**Source.** The four Excel workbooks were downloaded from AQR's [BAB daily](https://www.aqr.com/insights/datasets/betting-against-beta-equity-factors-daily), [BAB monthly](https://www.aqr.com/insights/datasets/betting-against-beta-equity-factors-monthly), [QMJ daily](https://www.aqr.com/insights/datasets/quality-minus-junk-factors-daily), and [QMJ monthly](https://www.aqr.com/insights/datasets/quality-minus-junk-factors-monthly) dataset pages. Each workbook also includes `Definition` and `Data Sources` worksheets.

**Meaning.** The `BAB Factors` worksheet reports returns on self-financing equity factors that take long positions in low-beta stocks and short positions in high-beta stocks. The `QMJ Factors` worksheet reports returns on self-financing equity factors that take long positions in high-quality stocks and short positions in low-quality stocks. These are factor-portfolio return series, not individual-stock prices or characteristics.

**Coverage and layout.** Each main factor worksheet has a `DATE` column and 29 return columns: `USA`, 23 other country or market codes, and five aggregate portfolios (`Global`, `Global Ex USA`, `Europe`, `North America`, and `Pacific`). Thus, the AQR files have multinational and global coverage; the `Global` series is an aggregate, not the only series in the files. Column headers appear on row 19 of each Excel worksheet. Returns are stored as decimals: `0.01` denotes a 1% return for the stated period.

**Dates and availability.** Daily `DATE` values are calendar dates; monthly `DATE` values are month-end dates. Markets and aggregates begin at different times. For example, the earliest observations have a `USA` return while many other columns are blank. The first date in a file is therefore not the first available date for every series.

## Kozak, Nagel, and Santosh: characteristic-managed portfolios

**Source and geographic scope.** Both CSV files come from the authors' [SCS GitHub repository, `Data/Instruments`](https://github.com/serhiykozak/SCS/tree/master/Data/Instruments), which hosts replication data for *Shrinking the Cross-Section*. The authors describe the underlying stock universe for the 50 anomaly-characteristic portfolios as [U.S. firms in CRSP](https://bpb-us-w2.wpmucdn.com/voices.uchicago.edu/dist/f/575/files/2020/07/SCS.pdf#page=32). Unlike the AQR workbooks, these files do not contain country or global portfolio columns.

**Meaning and layout.** Each CSV contains `date` and 52 return columns: `rme` (market), `re_ew` (equal-weighted market), and 50 `r_...` characteristic-managed portfolio series. The characteristics include size, value, profitability, investment, momentum, and reversal measures. The repository's [`characteristics_names_map.m`](https://github.com/serhiykozak/SCS/blob/master/characteristics_names_map.m) gives English descriptions for the characteristic abbreviations. Its [`load_managed_portfolios.m`](https://github.com/serhiykozak/SCS/blob/master/load_managed_portfolios.m) identifies the CSV series as returns and treats `rme` separately as the market series.

**Dates and values.** In `managed_portfolios_anom_50.csv`, `date` uses `MM/YYYY` and each row represents a month. In `managed_portfolios_anom_d_50.csv`, it uses `MM/DD/YYYY` and each row represents a trading day. Returns are stored as decimals: `0.01` denotes a 1% return for that period. The two files have the same column names, but some series have missing values near the start of the sample or on particular dates.

All six files contain portfolio- or factor-level returns. They do not contain a full panel of individual-stock prices, accounting characteristics, or portfolio holdings and weights.
