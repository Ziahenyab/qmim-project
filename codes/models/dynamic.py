"""Regularized dynamic factor timing; model only, no hyperparameter search.

All monthly factor returns and output scores are dated by formation month.
For a holding month t, form scores at the end of t-1. Monthly forward returns
formed in month s are known by month s+2 (or their exact holding_end).
Momentum and both estimation windows use monthly factor returns.
"""
import numpy as np
import pandas as pd


def _positive_int(n, name, minimum=1):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}.')


def _return_column(df):
    for col in ('return', 'long_short_20_return'):
        if col in df:
            return col
    raise ValueError('Expected return or long_short_20_return.')


def _monthly_returns(frames, calendar, formation_dates):
    returns, ends = [], []
    for i, df in enumerate(frames):
        date = pd.to_datetime(df['date']).dt.normalize()
        month = date.dt.to_period('M')
        if month.isna().any() or month.duplicated().any():
            raise ValueError(f'Invalid or duplicate monthly dates for factor {i}.')
        r = pd.to_numeric(df[_return_column(df)]).replace([np.inf, -np.inf], np.nan)
        # The project's monthly forward return exits in formation month + 2.
        end = (pd.to_datetime(df['holding_end']).dt.normalize() if 'holding_end' in df
               else (month + 2).map(formation_dates).fillna((month + 2).dt.to_timestamp('M')))
        if (end.notna() & (end <= date)).any():
            raise ValueError('holding_end must follow formation date.')
        returns.append(pd.Series(r.to_numpy(), index=month, name=i))
        ends.append(pd.Series(end.to_numpy(), index=month, name=i))
    return (pd.concat(returns, axis=1).reindex(calendar),
            pd.concat(ends, axis=1).reindex(calendar))


def _cross_z(x):
    sd = x.std(axis=1, ddof=0, skipna=False)
    z = x.sub(x.mean(axis=1, skipna=False), axis=0).div(sd.where(sd > 1e-12), axis=0)
    return z.mask(sd.le(1e-12), 0.0, axis=0)


def _market_predictors(calendar, market_returns, market_info):
    parts = []
    for frame, kind in ((market_returns, 'returns'), (market_info, 'info')):
        if frame is None:
            continue
        date_col = 'available_date' if 'available_date' in frame else 'date'
        cols = ['market_return'] if kind == 'returns' else [
            c for c in frame if c not in ('date', 'available_date')]
        if not cols:
            raise ValueError('Market info requires predictor columns.')
        s = frame[[date_col, *cols]].copy()
        s['_known'] = pd.to_datetime(s[date_col]).dt.normalize()
        if s['_known'].isna().any() or s['_known'].duplicated().any():
            raise ValueError('Invalid or duplicate market availability dates.')
        s['_month'] = s['_known'].dt.to_period('M')
        if kind == 'returns' and s['_month'].duplicated().any():
            raise ValueError('Market returns must be monthly calendar returns.')
        s[cols] = s[cols].apply(pd.to_numeric).replace([np.inf, -np.inf], np.nan)
        monthly = s.sort_values('_known').groupby('_month')[cols].last()
        full = pd.period_range(min(calendar.min(), monthly.index.min()), calendar.max(), freq='M')
        monthly = monthly.reindex(full)
        if kind == 'info':
            monthly = monthly.ffill()
        # Keep one-month market lag for publication safety; scale using past data.
        lag = monthly.shift(1)
        mu = lag.expanding(min_periods=12).mean().shift(1)
        sd = lag.expanding(min_periods=12).std().shift(1)
        scaled = ((lag - mu) / sd.where(sd > 1e-12)).mask((sd <= 1e-12) & lag.notna(), 0.0)
        parts.append(scaled.add_prefix(kind + ':').reindex(calendar))
    if not parts:
        raise ValueError('Supply monthly market_returns or market_info.')
    return pd.concat(parts, axis=1)


def _design(f, availability, formation_dates, M, market_returns, market_info):
    # Formation month t uses returns through t-2, as in mom_model.
    mom = pd.DataFrame(np.nan, index=f.index, columns=f.columns)
    for i, month in enumerate(f.index):
        if i < M + 1:
            continue
        window = f.iloc[i-M-1:i-1]
        ends = availability.iloc[i-M-1:i-1]
        if not ends.le(formation_dates.loc[month]).all().all() or window.isna().any().any():
            continue
        if window.lt(-1).any().any():
            raise ValueError('Factor return below -100%; check compounding convention.')
        mom.loc[month] = (1 + window).prod() - 1
    market = _market_predictors(f.index, market_returns, market_info)
    predictors = [np.ones(f.shape), _cross_z(mom).to_numpy()]
    names = ['constant', 'momentum']
    for col in market:
        predictors.append(np.broadcast_to(market[col].to_numpy()[:, None], f.shape))
        names.append(col)
    K = f.shape[1]
    R = np.concatenate([p[:, :, None] * np.eye(K) for p in predictors], axis=1)
    z = np.einsum('tmk,tk->tm', R, f.to_numpy())
    b0 = np.r_[np.ones(K)/K, np.zeros((len(names)-1)*K)]
    return R, z, b0, names


def _fit(z, availability, calendar, asof, mean_window, cov_window, lambda_, b0):
    # Both windows end at the latest allowed formation month, t-2.
    last = asof.to_period('M') - 2

    def history(window, label):
        months = pd.period_range(last-window+1, last, freq='M')
        ix = calendar.get_indexer(months)
        if (ix < 0).any():
            raise ValueError(f'Need {window} {label} months ending {last}.')
        if not availability.iloc[ix].le(asof).all().all():
            raise ValueError(f'{label} returns not fully realized by fit_end.')
        if not np.isfinite(z[ix]).all():
            raise ValueError(f'Need {window} contiguous valid {label} interaction months ending {last}.')
        return z[ix], str(months[0])

    mean_history, mean_first = history(mean_window, 'mean')
    cov_history, cov_first = history(cov_window, 'covariance')
    mu = mean_history.mean(axis=0)
    cov = np.atleast_2d(np.cov(cov_history, rowvar=False, ddof=1))
    b = np.linalg.solve(cov + lambda_*np.eye(len(b0)), mu + lambda_*b0)
    return b, mean_first, cov_first, str(last)


def _weights(R, b):
    raw = np.einsum('tmk,m->tk', R, b)
    gross = np.abs(raw).sum(axis=1)
    # Undefined and zero-gross scores stay NaN, not arbitrary zero rankings.
    weights = np.full_like(raw, np.nan)
    valid = np.isfinite(raw).all(axis=1) & (gross > 1e-12)
    weights[valid] = raw[valid] / gross[valid, None]
    return weights


def _stock_scores(factor_values_list, weights, directions):
    signals = []
    for i, frame in enumerate(factor_values_list):
        s = frame[['date', 'ticker', 'value']].copy()
        s['date'] = pd.to_datetime(s['date']).dt.normalize()
        s = s.loc[s['date'].dt.to_period('M').isin(weights.index)]
        s['ticker'] = s['ticker'].astype('string').str.strip()
        if (s[['date', 'ticker']].isna().any().any() or s['ticker'].eq('').any()
                or s.duplicated(['date', 'ticker']).any()):
            raise ValueError(f'Invalid or duplicate stock keys for factor {i}.')
        s['value'] = pd.to_numeric(s['value']).replace([np.inf, -np.inf], np.nan)
        signals.append(s.set_index(['date', 'ticker'])['value'].rename(i))
    scores = pd.concat(signals, axis=1).sort_index()
    if scores.empty:
        raise ValueError('No stock signals in requested output months.')
    dates = scores.index.get_level_values('date')
    if dates.unique().to_period('M').duplicated().any():
        raise ValueError('Use one consistent stock snapshot date per month.')
    # Match mom_model: orient factors, standardize common valid stocks,
    # preserve the union of keys and return NaN when a signal is incomplete.
    scores = scores.mul(directions, axis=1).dropna(how='any').reindex(scores.index)
    grouped = scores.groupby(level='date')
    sd = grouped.transform('std', ddof=0)
    z = (scores - grouped.transform('mean')) / sd.where(sd > 1e-12)
    value = np.sum(z.to_numpy()*weights.reindex(dates.to_period('M')).to_numpy(), axis=1)
    return pd.Series(value, index=scores.index, name='value').reset_index()


def dynamic_model(factor_returns_list, factor_values_list, M=18, *,
                  mean_window=24, cov_window=12, lambda_=0.1,
                  market_returns=None, market_info=None,
                  directions=None,
                  fit_end, start, end, return_details=False):
                      
    """Return date, ticker, value (composite stock scores, not stock weights).

    All dates fit_end/start/end use FORMATION months (YYYY-MM), inclusive.
    fit_end <= start. Fit b once at fit_end and keep it fixed for all output
    months. Predictors and factor weights update monthly using available data.
    Estimate mean and covariance of interaction returns over separate windows.
    No tuning, backtesting, or file IO here.
    """
    K = len(factor_returns_list)
    if K < 1 or len(factor_values_list) != K:
        raise ValueError('Supply equal nonempty ordered lists of factor returns and values.')
    for n, name, minimum in ((M, 'M', 1), (mean_window, 'mean_window', 1), (cov_window, 'cov_window', 2)):
        _positive_int(n, name, minimum)
    if not np.isfinite(lambda_) or lambda_ <= 0:
        raise ValueError('lambda_ must be positive and finite.')
    directions = np.ones(K) if directions is None else np.asarray(directions, dtype=float)
    if directions.shape != (K,) or not np.isin(directions, [-1, 1]).all():
        raise ValueError('Provide one direction (+1 or -1) per factor.')
    fit_month, first, last = [pd.Period(x, freq='M') for x in (fit_end, start, end)]
    if not fit_month <= first <= last:
        raise ValueError('Require fit_end <= start <= end.')
    earliest = min(pd.to_datetime(df['date']).min().to_period('M') for df in factor_returns_list)
    if fit_month < earliest:
        raise ValueError('fit_end precedes factor return history.')
    calendar = pd.period_range(earliest, last, freq='M')
    # Use actual snapshot dates when present. Otherwise use the calendar end.
    dates = pd.concat([pd.to_datetime(df['date']).dt.normalize().drop_duplicates()
                       for df in factor_values_list]).drop_duplicates()
    if dates.isna().any() or dates.dt.to_period('M').duplicated().any():
        raise ValueError('Use one consistent stock snapshot date per month.')
    snapshots = dates.groupby(dates.dt.to_period('M')).max()
    ret_dates = pd.concat([pd.to_datetime(df['date']).dt.normalize()
                           for df in factor_returns_list])
    formation_dates = pd.Series(calendar.to_timestamp('M'), index=calendar)
    formation_dates.update(ret_dates.groupby(ret_dates.dt.to_period('M')).max().reindex(calendar))
    formation_dates.update(snapshots.reindex(calendar))
    f, availability = _monthly_returns(factor_returns_list, calendar, formation_dates)
    R, z, b0, names = _design(f, availability, formation_dates, M, market_returns, market_info)
    b, mean_first, cov_first, train_last = _fit(
        z, availability, calendar, formation_dates.loc[fit_month], mean_window, cov_window, lambda_, b0)
    output_months = pd.period_range(first, last, freq='M')
    ix = calendar.get_indexer(output_months)
    if (ix < 0).any():
        raise ValueError('Output dates precede available history.')
    weights = pd.DataFrame(_weights(R[ix], b), index=output_months, columns=range(K))
    weights.index.name = 'formation_month'
    output = _stock_scores(factor_values_list, weights, directions)
    if not return_details:
        return output
    details = {'factor_weights': weights,
               'coefficients': pd.Series(b, index=[f'{name}:factor_{k}' for name in names for k in range(K)]),
               'settings': dict(M=M, mean_window=mean_window, cov_window=cov_window, lambda_=lambda_,
                                fit_end=str(fit_month), mean_first=mean_first, cov_first=cov_first,
                                train_last=train_last,
                                start=str(first), end=str(last), coefficients_frozen=True)}
    return output, details


if __name__ == '__main__':
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description='Run one dynamic model, without tuning.')
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parents[2]/'data')
    parser.add_argument('--factors', nargs='+', default=['momentum', 'size', 'value'])
    parser.add_argument('--directions', nargs='+', type=int)
    parser.add_argument('--M', type=int, default=12)
    parser.add_argument('--mean-window', type=int, default=24)
    parser.add_argument('--cov-window', type=int, default=36)
    parser.add_argument('--lambda', dest='lambda_', type=float, default=0.01)
    parser.add_argument('--fit-end', default='2024-08')
    parser.add_argument('--start', default='2024-08')
    parser.add_argument('--end', default='2026-09')
    parser.add_argument('--market-returns', type=Path)
    parser.add_argument('--market-info', type=Path)
    args = parser.parse_args()
    data = args.data_dir
    returns = [pd.read_csv(data/'factor_returns'/f'{f}_long_short_20_returns.csv') for f in args.factors]
    values = [pd.read_parquet(data/'factors'/f'monthly_{f}.parquet') for f in args.factors]
    directions = args.directions if args.directions is not None else [-1 if f == 'size' else 1 for f in args.factors]
    market = pd.read_csv(args.market_returns or data/'market_returns'/'monthly_market_returns.csv')
    result, details = dynamic_model(returns, values, args.M, mean_window=args.mean_window, cov_window=args.cov_window,
        lambda_=args.lambda_, market_returns=market,
        market_info=pd.read_csv(args.market_info) if args.market_info else None,
        directions=directions,
        fit_end=args.fit_end, start=args.start, end=args.end, return_details=True)
    print(details['settings'])
    print(result.dropna(subset=['value']).head(10).to_string(index=False))
    print('Total rows:', len(result))
    print('Valid values:', result['value'].count())
    print('Valid formation months:', result.loc[result['value'].notna(), 'date'].dt.to_period('M').nunique())
