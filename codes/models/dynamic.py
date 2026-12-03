"""Regularized dynamic factor timing, with lagged market information.

Inputs match mom_model: ordered lists of factor returns and stock values.
Factor returns are FORWARD returns labelled by formation month, available
two months later by default. Market returns are CALENDAR-month realized
returns and use a ONE-month lag instead. Extra market information must be
dated by public availability, not the economic observation period.

R stacks diagonal blocks: constant, factor momentum, low volatility, and
each market predictor. z=R f; b=solve(cov(z)+lambda I, mean(z)+lambda b0).
Factor weights R.T b are normalized by their absolute sum, preserving signs.
Stock output uses the teammate's weighted cross-sectional z-score signals.
Default output normalizes these combined STOCK values to unit gross exposure;
output_kind='score' instead matches the teammate's unnormalized engine scores.
These stock signals are not the underlying equal-weight factor sleeves:
their realized stock P&L need not equal the factor-portfolio diagnostics.

Training ends before Validation (default 2023-01 through 2024-06). Lambda
is selected on Validation factor-portfolio return/volatility, with b frozen
at Validation start. Test starts 2024-09, b refitted using information then
available and frozen for Test. Both splits remain configurable.
Only returns fully realized before 2025 are used. Optional holding_end in
factor return inputs gives exact availability; otherwise a conservative
formation-month+2 month-END assumption applies. Test performance is not used
for selection. No transaction, financing, or borrow costs are included.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

CUTOFF = pd.Timestamp('2025-01-01')
TEST_START = pd.Period('2024-09', freq='M')


def _positive_int(x, name, minimum=1):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}.')


def _returns(factor_returns_list):
    if not isinstance(factor_returns_list, list) or not factor_returns_list:
        raise ValueError('Provide a nonempty list of factor-return DataFrames.')
    frames, ends = [], []
    for i, df in enumerate(factor_returns_list):
        if not isinstance(df, pd.DataFrame) or 'date' not in df:
            raise ValueError(f'Invalid factor return input {i}.')
        col = 'return' if 'return' in df else 'long_short_20_return'
        if col not in df:
            raise ValueError(f'Missing return column for factor {i}.')
        dates = pd.to_datetime(df['date'], errors='raise')
        # Discard prohibited years BEFORE using their return values.
        keep = dates.lt(CUTOFF)
        month = dates.loc[keep].dt.to_period('M')
        if month.isna().any() or month.duplicated().any():
            raise ValueError(f'Invalid or duplicate months for factor {i}.')
        r = pd.to_numeric(df.loc[keep, col], errors='raise').to_numpy(dtype=float, copy=True)
        end = (pd.to_datetime(df.loc[keep, 'holding_end'], errors='raise').to_numpy()
               if 'holding_end' in df else (pd.PeriodIndex(month) + 2).to_timestamp('M').to_numpy())
        end = pd.DatetimeIndex(end)
        if end.isna().any() or (end.to_period('M') <= pd.PeriodIndex(month)).any():
            raise ValueError('holding_end must be nonmissing and after formation month.')
        usable = end < CUTOFF
        # NaNs denote unavailable/prohibited outcomes; never fill with zero.
        r[~usable | ~np.isfinite(r)] = np.nan
        frames.append(pd.Series(r, index=month, name=i))
        ends.append(pd.Series(end, index=month, name=i))
    f = pd.concat(frames, axis=1).sort_index()
    availability = pd.concat(ends, axis=1).sort_index()
    if f.empty:
        raise ValueError('No pre-2025 factor data.')
    calendar = pd.period_range(f.index.min(), '2024-12', freq='M')
    return f.reindex(calendar), availability.reindex(calendar)


def _cross_z(x):
    sd = x.std(axis=1, ddof=0, skipna=False)
    z = x.sub(x.mean(axis=1, skipna=False), axis=0).div(sd.where(sd > 1e-12), axis=0)
    z.loc[sd.le(1e-12)] = 0.0
    return z


def _market_predictors(calendar, market_returns=None, market_info=None, min_history=12):
    parts = []
    for frame, kind in ((market_returns, 'returns'), (market_info, 'info')):
        if frame is None:
            continue
        date_col = 'available_date' if 'available_date' in frame else 'date'
        if date_col not in frame:
            raise ValueError('Market input requires date or available_date.')
        columns = ['market_return'] if kind == 'returns' else [
            c for c in frame.columns if c not in ('date', 'available_date')]
        if not columns or any(c not in frame for c in columns):
            raise ValueError('Market input has no predictor columns.')
        s = frame.copy()
        s['_known'] = pd.to_datetime(s[date_col], errors='raise')
        s = s.loc[s['_known'].lt(CUTOFF)].sort_values('_known')
        if s.empty:
            raise ValueError('No pre-2025 market information.')
        if s['_known'].isna().any() or s['_known'].duplicated().any():
            raise ValueError('Market availability dates must be unique and valid.')
        s['_month'] = s['_known'].dt.to_period('M')
        for col in columns:
            s[col] = pd.to_numeric(s[col], errors='raise').replace([np.inf, -np.inf], np.nan)
        if kind == 'returns' and s['_month'].duplicated().any():
            raise ValueError('Expected one calendar market return per month.')
        monthly = s.groupby('_month')[columns].last()
        full = pd.period_range(min(calendar.min(), monthly.index.min()), calendar.max(), freq='M')
        monthly = monthly.reindex(full)
        if kind == 'info':
            # Persist only already published information, never backfill.
            monthly = monthly.ffill()
        lag = monthly.shift(1)
        # Scaling uses only earlier observations, never the full sample.
        mu = lag.expanding(min_periods=min_history).mean().shift(1)
        sd = lag.expanding(min_periods=min_history).std(ddof=1).shift(1)
        z = (lag - mu) / sd.where(sd > 1e-12)
        z = z.mask((sd <= 1e-12) & lag.notna(), 0.0)
        z.columns = [f'{kind}:{col}' for col in columns]
        parts.append(z.reindex(calendar))
    if not parts:
        raise ValueError('Supply market_returns or market_info to include market information.')
    market = pd.concat(parts, axis=1)
    if market.columns.duplicated().any():
        raise ValueError('Duplicate market predictor names.')
    return market


def _design(f, availability, M, V, market_returns, market_info):
    _positive_int(M, 'M')
    _positive_int(V, 'V', 2)
    # At formation-month start use only outcomes completed in earlier months.
    # Exact holding_end can make a return available sooner than the fallback.
    lagged = pd.DataFrame(np.nan, index=f.index, columns=f.columns)
    mom = lagged.copy()
    vol = lagged.copy()
    for t, month in enumerate(f.index):
        before = month.start_time
        known = f.where(availability.lt(before) & availability.lt(CUTOFF))
        # Work backwards from the latest fully known, contiguous return month.
        ready = np.flatnonzero(known.notna().all(axis=1).to_numpy())
        if not len(ready):
            continue
        last = ready[-1]
        for length, target, operation in ((M, mom, 'momentum'), (V, vol, 'volatility')):
            window = known.iloc[max(0, last-length+1):last+1]
            if len(window) != length or window.isna().any().any():
                continue
            if operation == 'momentum':
                if window.lt(-1).any().any():
                    raise ValueError('Cumulative momentum requires factor returns >= -100%.')
                target.iloc[t] = (1 + window).prod() - 1
            else:
                target.iloc[t] = window.std(ddof=1)
    market = _market_predictors(f.index, market_returns, market_info)
    predictors = [np.ones(f.shape), _cross_z(mom).to_numpy(), -_cross_z(vol).to_numpy()]
    names = ['constant', 'momentum', 'low_volatility']
    for col in market:
        predictors.append(np.broadcast_to(market[col].to_numpy()[:, None], f.shape))
        names.append(col)
    R = np.concatenate([p[:, :, None] * np.eye(f.shape[1]) for p in predictors], axis=1)
    z = np.einsum('tmk,tk->tm', R, f.to_numpy())
    b0 = np.r_[np.ones(f.shape[1])/f.shape[1], np.zeros((len(names)-1)*f.shape[1])]
    return R, z, b0, names


def _fit(z, availability, calendar, asof, C, lambda_, b0):
    _positive_int(C, 'C', 2)
    if not np.isfinite(lambda_) or lambda_ <= 0:
        raise ValueError('lambda_ must be positive and finite.')
    known = availability.lt(asof).all(axis=1) & availability.lt(CUTOFF).all(axis=1)
    eligible = np.flatnonzero(known.to_numpy())
    if not len(eligible):
        raise ValueError(f'No realized training returns before {asof}.')
    last = eligible[-1]
    ix = np.arange(last-C+1, last+1)
    if ix[0] < 0 or not known.iloc[ix].all() or not np.isfinite(z[ix]).all():
        raise ValueError(f'Need {C} contiguous valid interaction months before {asof}.')
    history = z[ix]
    cov = np.atleast_2d(np.cov(history, rowvar=False, ddof=1))
    b = np.linalg.solve(cov + lambda_*np.eye(len(b0)), history.mean(axis=0) + lambda_*b0)
    return b, str(calendar[ix[0]]), str(calendar[ix[-1]])


def _weights(R, b):
    raw = np.einsum('tmk,m->tk', R, b)
    gross = np.abs(raw).sum(axis=1)
    weights = np.zeros_like(raw)
    valid = np.isfinite(raw).all(axis=1)
    weights[~valid] = np.nan
    active = valid & (gross > 1e-12)
    weights[active] = raw[active] / gross[active, None]
    return weights


def _stock_output(factor_values_list, weights, directions, output_kind):
    K = weights.shape[1]
    if not isinstance(factor_values_list, list) or len(factor_values_list) != K:
        raise ValueError('One stock signal DataFrame is required per factor.')
    directions = np.ones(K) if directions is None else np.asarray(directions, dtype=float)
    if directions.shape != (K,) or not np.isin(directions, [-1, 1]).all():
        raise ValueError('Provide one direction (+1 or -1) per factor.')
    if output_kind not in ('weights', 'score'):
        raise ValueError("output_kind must be 'weights' or 'score'.")
    signals = []
    for i, frame in enumerate(factor_values_list):
        s = frame[['date', 'ticker', 'value']].copy()
        s['date'] = pd.to_datetime(s['date'], errors='raise').dt.normalize()
        s = s.loc[s['date'].lt(CUTOFF) & s['date'].dt.to_period('M').isin(weights.index)]
        s['ticker'] = s['ticker'].astype('string').str.strip()
        if s[['date', 'ticker']].isna().any().any() or s['ticker'].eq('').any() or s.duplicated(['date', 'ticker']).any():
            raise ValueError('Invalid or duplicate stock keys.')
        s['value'] = pd.to_numeric(s['value'], errors='raise').replace([np.inf, -np.inf], np.nan)
        signals.append(s.set_index(['date', 'ticker'])['value'].rename(i))
    scores = pd.concat(signals, axis=1).sort_index().mul(directions, axis=1).dropna(how='any')
    if scores.empty:
        raise ValueError('No common valid stock signals in the output window.')
    dates = scores.index.get_level_values('date')
    if dates.unique().to_period('M').duplicated().any():
        raise ValueError('Use one consistent stock snapshot date per month.')
    grouped = scores.groupby(level='date')
    sd = grouped.transform('std', ddof=0)
    normalized = (scores-grouped.transform('mean'))/sd.where(sd > 1e-12)
    normalized = normalized.mask(sd <= 1e-12, 0.0)
    value = np.sum(normalized.to_numpy()*weights.reindex(dates.to_period('M')).to_numpy(), axis=1)
    out = pd.Series(value, index=scores.index, name='value').reset_index()
    if not np.isfinite(out['value']).all():
        raise ValueError('Invalid factor weights or stock values in output window.')
    missing_months = weights.index.difference(out['date'].dt.to_period('M').unique())
    if len(missing_months):
        raise ValueError(f'No stock signals for output months: {list(map(str, missing_months))}')
    if output_kind == 'weights':
        gross = out.groupby('date')['value'].transform(lambda s: s.abs().sum())
        out['value'] = out['value'].div(gross.where(gross > 1e-12)).fillna(0.0)
    return out[['date', 'ticker', 'value']].sort_values(['date', 'ticker']).reset_index(drop=True)


def dynamic_model(factor_returns_list, factor_values_list, M=12, *, V=12, C=36,
                  lambdas=(0.001, 0.01, 0.1, 1.0), market_returns=None,
                  market_info=None, directions=None, validation_start='2023-01',
                  validation_end='2024-06', test_start='2024-09', test_end=None,
                  output_kind='weights', return_details=False):
    """Return date,ticker,value; optionally return (output, diagnostics).

    Default dates are implementation choices, not user-specified train dates.
    Actual training span is reported after checking history availability.
    Market info date/available_date MUST denote when all values became known.
    No VIX/spread columns are invented: supply their published histories.
    """
    vs, ve, ts = [pd.Period(x, freq='M') for x in (validation_start, validation_end, test_start)]
    if not vs <= ve < ts or ts != TEST_START:
        raise ValueError('Validation must precede Test; Test starts 2024-09.')
    if ve >= pd.Period('2025-01', freq='M'):
        raise ValueError('2025/2026 data are prohibited.')
    f, availability = _returns(factor_returns_list)
    R, z, b0, names = _design(f, availability, M, V, market_returns, market_info)
    # Every Validation outcome must have completed before Test selection.
    vi = (f.index >= vs) & (f.index <= ve)
    if vi.sum() < 2 or not np.isfinite(f.loc[vi]).all().all():
        raise ValueError('Need at least two complete Validation months.')
    if not availability.loc[vi].lt(ts.start_time).all().all():
        raise ValueError('Validation forward returns are not fully realized before Test starts.')
    rows = []
    for lam in lambdas:
        b, train_first, train_last = _fit(z, availability, f.index, vs.start_time, C, lam, b0)
        w = _weights(R[vi], b)
        if not np.isfinite(w).all():
            raise ValueError('Validation predictors are incomplete.')
        r = np.sum(w*f.loc[vi].to_numpy(), axis=1)
        sd = r.std(ddof=1)
        ratio = r.mean()/sd if sd > 1e-12 else np.nan
        rows.append(dict(lambda_=float(lam), validation_return_vol_ratio=ratio,
                         train_first=train_first, train_last=train_last))
    grid = pd.DataFrame(rows)
    if grid.empty or not np.isfinite(grid['validation_return_vol_ratio']).all():
        raise ValueError('Empty grid or undefined Validation return/vol ratio.')
    grid = grid.sort_values(['validation_return_vol_ratio', 'lambda_'], ascending=[False, True]).reset_index(drop=True)
    lam = float(grid.iloc[0]['lambda_'])
    b, fit_first, fit_last = _fit(z, availability, f.index, ts.start_time, C, lam, b0)
    # Future holding intervals cannot cross 2025, even if formation date is 2024.
    allowed = availability.notna().all(axis=1) & availability.lt(CUTOFF).all(axis=1)
    ti = (f.index >= ts) & allowed.to_numpy()
    if test_end is not None:
        te = pd.Period(test_end, freq='M')
        if te >= pd.Period('2025-01', freq='M'):
            raise ValueError('Test cannot include 2025/2026.')
        ti &= f.index <= te
    if not ti.any() or f.index[ti][0] != ts:
        raise ValueError('No eligible Test beginning 2024-09.')
    if not pd.period_range(ts, f.index[ti][-1], freq='M').equals(f.index[ti]):
        raise ValueError('Gaps in Test holding interval metadata.')
    wt = pd.DataFrame(_weights(R[ti], b), index=f.index[ti], columns=f.columns)
    wt.index.name = 'formation_month'
    output = _stock_output(factor_values_list, wt, directions, output_kind)
    details = dict(factor_weights=wt, validation_grid=grid,
                   coefficients=pd.Series(b, index=[f'{name}:factor_{k}' for name in names for k in range(f.shape[1])]),
                   settings=dict(selected_lambda=lam, M=M, V=V, C=C,
                                 validation_start=str(vs), validation_end=str(ve),
                                 test_start=str(ts), test_end=str(wt.index.max()),
                                 test_fit_first=fit_first, test_fit_last=fit_last,
                                 market_predictors=names[3:], output_kind=output_kind,
                                 test_coefficients_frozen=True,
                                 dates_are='formation dates', prohibited_years=[2025, 2026],
                                 selection_metric='factor portfolio Validation return/vol; not stock engine performance'))
    return (output, details) if return_details else output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('results_dynamic'))
    parser.add_argument('--factors', nargs='+', default=['momentum', 'size', 'value'])
    parser.add_argument('--directions', nargs='+', type=int)
    parser.add_argument('--M', type=int, default=12)
    parser.add_argument('--V', type=int, default=12)
    parser.add_argument('--C', type=int, default=36)
    parser.add_argument('--market-returns', type=Path)
    parser.add_argument('--market-info', type=Path)
    parser.add_argument('--validation-start', default='2023-01')
    parser.add_argument('--validation-end', default='2024-06')
    parser.add_argument('--test-end', default=None)
    parser.add_argument('--output-kind', choices=['weights', 'score'], default='weights')
    args = parser.parse_args()
    returns = [pd.read_csv(args.data_dir/'factor_returns'/f'{f}_long_short_20_returns.csv') for f in args.factors]
    values = [pd.read_parquet(args.data_dir/'factors'/f'monthly_{f}.parquet') for f in args.factors]
    directions = args.directions or [-1 if f == 'size' else 1 for f in args.factors]
    result, details = dynamic_model(returns, values, args.M, V=args.V, C=args.C,
        market_returns=pd.read_csv(args.market_returns) if args.market_returns else None,
        market_info=pd.read_csv(args.market_info) if args.market_info else None,
        directions=directions, validation_start=args.validation_start,
        validation_end=args.validation_end, test_end=args.test_end,
        output_kind=args.output_kind, return_details=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_dir/'dynamic_signals.csv', index=False, date_format='%Y-%m-%d')
    for name in ('factor_weights', 'validation_grid', 'coefficients'):
        details[name].to_csv(args.output_dir/f'{name}.csv', index=name != 'validation_grid')
    (args.output_dir/'settings.json').write_text(json.dumps(details['settings'], indent=2))
    print(json.dumps(details['settings'], indent=2))
    print(result.head().to_string(index=False))
    print('Use a direct-weight engine for weights; the existing ranking engine requires --output-kind score.')
