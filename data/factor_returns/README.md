# Factor returns

Files use `{daily|monthly}_{factor_name}_returns.parquet` with two columns:

- `date`: **holding end**, when the realized factor return becomes available.
- `factor_return`: equal-weight long-leg return minus short-leg return (+1/-1 budgets), in decimal units.

Original Size, Momentum, and Value returns exist at daily and monthly frequencies. Monthly UMR and VR returns support the five-factor final analysis. Use only returns realized by a model's formation date when calculating factor momentum or other predictors; do not relabel them as earlier signal dates.

## Calculation

`calculate_factor_return(factor, forward_return, universe, direction="high", min_stocks=10)` in `codes/models/factor_return.py` requires three DataFrames. Match on signal `date + ticker`, retain active universe rows with finite factor values and forward returns, then rank. Each leg holds floor(N/5) stocks; ticker order breaks ties. A calculation date below `min_stocks` raises an error. Output signal dates are replaced with their unique `holding_end`.

| Factor | Long leg |
| --- | --- |
| Momentum, Value, UMR | High values |
| Size, VR | Low values |

Generate original monthly returns from the repository root:

```bash
python -m codes.models.factor_return --factor monthly_momentum.parquet monthly_size.parquet monthly_value.parquet
```

Use the corresponding `daily_` filenames for daily returns. The command skips initial insufficient-history dates and unfinished terminal periods, but raises on insufficient intermediate cross-sections. It overwrites the requested outputs.

Generate both monthly UMR/VR signals and correctly oriented returns:

```bash
python -m codes.additional_factors.additional_factors
```

The generic factor-return CLI defaults to `low` for Size and `high` for other filenames. For a separate VR-only recalculation, explicitly use:

```bash
python -m codes.models.factor_return --factor monthly_vr.parquet --direction low
```

The final-analysis notebook reads all five monthly return files. These are derived datasets; preserving the frozen construction parameters, universe snapshots, and input history is necessary to compare with the reported results. Returns include the project's ex-post universe selection and do not include trading costs; the final notebook applies its own cost scenarios.
