"""Daily low-volatility technical factor for team integration.

Usage:
    from low_volatility import low_volatility_factor
    value = low_volatility_factor(daily)

Input: pandas DataFrame with ticker/date/adj_close (daily adjusted prices).
Output: date/ticker/value, one row per observed input stock/date, sorted by
stock and date. value = -std(last 21 daily simple returns, ddof=1)*sqrt(252).
Higher value means lower volatility. NaN warm-up rows are retained.
Uses only current and past prices; closing signals require execution AFTER
that close. This computes signals only, not returns or portfolio weights.

Calculate on full price history before filtering the investable universe.
The global union of dates defines trading sessions unless trading_calendar is
provided. Missing prices/sessions are not filled. Upstream split/dividend
adjustments must be correct. Dependencies: pandas and numpy; Python >=3.10.
This standalone daily interface is separate from the prior monthly runner.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def low_volatility_factor(daily: pd.DataFrame, *, formation_dates=None,
                          window: int = 21, annualization: int = 252,
                          trading_calendar=None) -> pd.DataFrame:
    """Return daily date/ticker/value scores at observed input stock dates.

    Input columns: ticker, date, adj_close. The score includes today's closing
    return, so trade only after that close (e.g. next trading session).
    Complete window requires window+1 consecutive session prices. Missing
    history remains NaN. Optional formation_dates restricts output dates.
    """
    if not isinstance(window, int) or isinstance(window, bool) or window < 2:
        raise ValueError('window must be an integer >=2')
    if not np.isfinite(annualization) or annualization <= 0:
        raise ValueError('annualization must be positive and finite')
    required = ['ticker', 'date', 'adj_close']
    if set(required) - set(daily.columns):
        raise ValueError(f'Required daily columns: {required}')
    frame = daily[required].copy()
    if frame.empty or frame[['ticker','date']].isna().any().any():
        raise ValueError('Empty data or missing ticker/date')
    frame['ticker'] = frame['ticker'].astype(str).str.strip()
    if frame['ticker'].eq('').any():
        raise ValueError('Blank ticker')
    frame['date'] = pd.to_datetime(frame['date'], errors='raise')
    if frame['date'].dt.tz is not None:
        raise ValueError('Use timezone-naive dates in the market timezone')
    frame['date'] = frame['date'].dt.normalize()
    frame['adj_close'] = pd.to_numeric(frame['adj_close'],errors='raise')
    if np.isinf(frame['adj_close']).any() or frame['adj_close'].dropna().le(0).any():
        raise ValueError('Nonmissing prices must be positive and finite')
    if frame.duplicated(['ticker','date']).any():
        raise ValueError('Duplicate ticker/date in daily input')
    prices = frame.pivot(index='date', columns='ticker', values='adj_close').sort_index()
    if trading_calendar is not None:
        calendar = pd.DatetimeIndex(pd.to_datetime(trading_calendar)).normalize().sort_values().unique()
        if not prices.index.isin(calendar).all():
            raise ValueError('Observed dates outside trading_calendar')
        prices = prices.reindex(calendar)
    returns = prices / prices.shift(1) - 1
    scores = -returns.rolling(window=window,min_periods=window).std(ddof=1)*np.sqrt(annualization)
    # Keep exactly observed stock/date pairs, including warm-up NaNs.
    scores.index.name = 'date'
    scores.columns.name = 'ticker'
    long = scores.reset_index().melt(id_vars='date', value_name='value')
    result = frame[['date', 'ticker']].merge(
        long, on=['date', 'ticker'], how='left', validate='one_to_one')
    if formation_dates is not None:
        dates = pd.DatetimeIndex(pd.to_datetime(formation_dates)).normalize().unique()
        if not dates.isin(scores.index).all():
            raise ValueError('A formation date is missing from the market calendar')
        result = result.loc[result['date'].isin(dates)]
    return result[['date', 'ticker', 'value']].sort_values(
        ['ticker', 'date']).reset_index(drop=True)
