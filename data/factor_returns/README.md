Daily/monthly long-short 20% factor returns from `codes/models/factor_return.py`.

Files: `{daily|monthly}_{factor_name}_returns.parquet`.

- `date`: holding-end date, when the factor return becomes available.
- `factor_return`: equal-weight long-leg return minus short-leg return.

Use these series to calculate factor momentum and other historical-return signals,
using only returns available by the signal date (`date <= signal_date`).
