"""Price-based technical signal; monthly, point-in-time formation.

low_volatility_factor(daily, formation_dates=...) -> ticker/date/factor_value.
Requires pandas/numpy. Daily input: ticker/date/adj_close.
Score = -sqrt(252) * sample std of the latest 21 DAILY simple returns.
Higher score means lower volatility; use higher_is_better=True in backtest.
The last daily return ending on the formation date IS included. Hold next month.
Compute on full history BEFORE restricting to the eligible monthly universe.
The supplied daily panel's union of dates is treated as the market calendar.
A missing session for a stock invalidates windows containing that gap; no fills.
For sparse panels pass an explicit authoritative trading calendar.
This is an illustrative fixed specification, not a claim of predictive power.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def low_volatility_factor(daily: pd.DataFrame, *, formation_dates=None,
                          window: int = 21, annualization: int = 252,
                          trading_calendar=None) -> pd.DataFrame:
    """Return monthly scores (NaN until sufficient complete history exists).

    If formation_dates is omitted use the last observed MARKET trading day of
    each month. The final month can be partial; callers should supply known
    completed formation dates (as the provided runner does).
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
    if formation_dates is None:
        dates = scores.index.to_series().groupby(scores.index.to_period('M')).max().to_numpy()
    else:
        dates = pd.DatetimeIndex(pd.to_datetime(formation_dates)).normalize().sort_values().unique()
        if not dates.isin(scores.index).all():
            raise ValueError('A formation date is missing from the market calendar')
    selected = scores.loc[dates].copy()
    selected.index.name = 'date'
    selected.columns.name = 'ticker'
    # melt retains NaN warm-up rows; never replace missing values with zero.
    result = selected.reset_index().melt(id_vars='date',value_name='factor_value')
    return result[['ticker','date','factor_value']].sort_values(['date','ticker']).reset_index(drop=True)
