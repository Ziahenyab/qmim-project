
from pathlib import Path
import numpy as np
import pandas as pd


def reversal(d):
    g = d.groupby('ticker', sort=False)
    result = pd.DataFrame(index=d.index)
    for n in (5, 21):
        r = d.adj_close / g.adj_close.shift(n) - 1
        result[f'REV{n}'] = -r.where(
            (d.session_id - g.session_id.shift(n) == n)
            & np.isfinite(r)
        )
    return result


def umr(d):
    r = d.daily_return.where(d.daily_return > -1)
    m = r.groupby(d.date)
    e = r - m.transform('mean').where(m.transform('count') >= 100)
    q = np.log(d.high / d.low).where(d.high >= d.low).replace(
        [np.inf, -np.inf], np.nan
    )
    g = d.groupby('ticker', sort=False)
    b = q.groupby(d.ticker, sort=False).transform(
        lambda x: x.shift(1).rolling(10).mean()
    ).where(d.session_id - g.session_id.shift(10) == 10)
    w = ((b - q) / (b + q)).mask(b + q == 0, 0)
    z = (w * e).replace([np.inf, -np.inf], np.nan)
    return z.groupby(d.ticker, sort=False).transform(
        lambda x: x.rolling(20).sum()
    ).where(
        d.session_id - g.session_id.shift(19) == 19
    ).replace([np.inf, -np.inf], np.nan).rename('UMR')


def volatility_ratio(d):
    g = d.groupby('ticker', sort=False).daily_return
    v20, v120 = (
        g.transform(lambda x: x.rolling(n).std()) * np.sqrt(252)
        for n in (20, 120)
    )
    return (v20 / v120).where(
        np.isfinite(v20) & np.isfinite(v120)
        & (v20 >= 0) & (v120 > 0)
    ).replace([np.inf, -np.inf], np.nan).rename('VR')


def winsorize(d, cols, lower=0.01, upper=0.99, min_obs=100):
    for c in cols:
        g = d.groupby('date')[c]
        d[c] = d[c].clip(
            lower=g.transform('quantile', q=lower),
            upper=g.transform('quantile', q=upper)
        ).where(g.transform('count') >= min_obs, d[c])
    return d


def main(stock_path):
    d = pd.read_parquet(
        stock_path,
        columns=['date', 'ticker', 'adj_close', 'high', 'low']
    )
    d = d.assign(
        date=pd.to_datetime(d.date),
        ticker=d.ticker.astype('string')
    ).sort_values(['ticker', 'date']).reset_index(drop=True)

    assert not d[['date', 'ticker']].isna().any().any()
    assert not d.duplicated(['date', 'ticker']).any()

    for c in ['adj_close', 'high', 'low']:
        x = pd.to_numeric(d[c], errors='coerce')
        d[c] = x.where(np.isfinite(x) & (x > 0))

    d['session_id'] = pd.factorize(d.date, sort=True)[0]
    g = d.groupby('ticker', sort=False)
    r = d.adj_close / g.adj_close.shift(1) - 1
    d['daily_return'] = r.where(
        (d.session_id - g.session_id.shift(1) == 1)
        & np.isfinite(r)
    )

    factors = pd.concat([
        d[['date', 'ticker']],
        reversal(d),
        umr(d),
        volatility_ratio(d)
    ], axis=1)

    return winsorize(factors, ['REV5', 'REV21', 'UMR', 'VR'])


if __name__ == '__main__':
    base = Path(__file__).resolve().parent
    factors = main(base / 'stock_daily.parquet')

    for name, cols in {
        'reversal': ['REV5', 'REV21'],
        'umr': ['UMR'],
        'volatility_ratio': ['VR']
    }.items():
        factors[['date', 'ticker'] + cols].to_parquet(
            base / f'daily_{name}.parquet',
            index=False,
            compression='zstd'
        )
