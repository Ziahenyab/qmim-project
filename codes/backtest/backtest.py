"""Monthly long-only, equal-weight single-factor backtests.

Inputs: factors (ticker, date, factor_value) and either forward returns
(ticker, date, forward_return_1m) or monthly prices (ticker, date, adj_close).
Dates identify formation months; returns are decimals (0.01 = 1%).
Apply the eligible universe before calling.

'exclude' drops missing selected returns and reweights; this can bias results.
'strict' raises instead. Unknown portfolio months block metrics and plots.
Price mode matches adjacent calendar months. Returns are gross, with no costs
or execution delay; same-close execution is an assumption.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

__all__ = ['FactorBacktester', 'BacktestResult', 'backtest']


def _panel(data: pd.DataFrame, value: str) -> pd.DataFrame:
    required = ['ticker', 'date', value]
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    frame = data[required].copy()
    if frame.empty:
        raise ValueError('Input data is empty.')
    if frame['ticker'].isna().any():
        raise ValueError('ticker cannot be missing.')
    frame['ticker'] = frame['ticker'].astype(str).str.strip()
    if frame['ticker'].eq('').any():
        raise ValueError('ticker cannot be blank.')
    dates = pd.to_datetime(frame['date'], errors='raise')
    if dates.isna().any():
        raise ValueError('date cannot be missing.')
    if dates.dt.tz is not None:
        raise ValueError('Use timezone-naive dates in a consistent market timezone.')
    frame['month'] = dates.dt.to_period('M')
    if frame.duplicated(['ticker', 'month']).any():
        raise ValueError('Expected one row per ticker/calendar month; duplicates found.')
    frame[value] = pd.to_numeric(frame[value], errors='raise').astype(float)
    if np.isinf(frame[value]).any():
        raise ValueError(f'{value} contains infinity.')
    return frame[['ticker', 'month', value]]


@dataclass
class BacktestResult:
    """Monthly returns/coverage, stock holdings/weights, and run metadata.

    monthly uses holding months; holdings uses formation month and ticker.
    """
    monthly: pd.DataFrame
    holdings: pd.DataFrame
    metadata: dict
    periods_per_year: int = 12
    annual_risk_free_rate: float = 0.0

    @property
    def metrics(self) -> pd.Series:
        """Summary of every included month; raises if a return remains unknown."""
        r = self.monthly['gross_return']
        if r.isna().any():
            raise ValueError('Some entire portfolio returns are unknown. Inspect monthly; '
                             'resolve them or explicitly choose a complete contiguous period.')
        n = len(r)
        p = self.periods_per_year
        vol = r.std(ddof=1) * np.sqrt(p) if n > 1 else np.nan
        mean = r.mean() * p
        rf_monthly = (1 + self.annual_risk_free_rate) ** (1 / p) - 1
        sharpe = ((r.mean() - rf_monthly) * p / vol
                  if np.isfinite(vol) and vol > 0 else np.nan)
        terminal = (1 + r).prod()
        return pd.Series({
            'months': n,
            'total_return': terminal - 1,
            'cagr': terminal ** (p / n) - 1,
            'annualized_mean_return': mean,
            'annualized_volatility': vol,
            'sharpe_ratio': sharpe,
            'maximum_drawdown': self.monthly['drawdown'].min(),
            'positive_month_fraction': r.gt(0).mean(),
            'average_selected_stocks': self.monthly['selected_stocks'].mean(),
            'average_observed_stocks': self.monthly['observed_stocks'].mean(),
            'average_missing_target_weight': self.monthly['missing_target_weight'].mean(),
            'months_with_exclusions': self.monthly['excluded_stocks'].gt(0).sum(),
        }, name=self.metadata['name'])

    def plot(self, *, save_path: str | Path | None = None):
        """Plot gross wealth (initial wealth 1) and drawdown; return Figure."""
        import matplotlib.pyplot as plt
        if self.monthly['gross_return'].isna().any():
            raise ValueError('Unknown portfolio returns remain; plotting would bridge gaps.')
        dates = self.monthly.index.to_timestamp(how='end').normalize()
        initial = dates[0] - pd.offsets.MonthEnd(1)
        x = pd.DatetimeIndex([initial, *dates])
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        axes[0].plot(x, [1.0, *self.monthly['wealth']], label=self.metadata['name'])
        axes[0].set_ylabel('Growth of 1 (gross)')
        axes[0].legend()
        axes[1].fill_between(x, [0.0, *self.monthly['drawdown']], 0, alpha=0.35)
        axes[1].set_ylabel('Drawdown')
        axes[1].set_xlabel('Holding month')
        for ax in axes:
            ax.grid(alpha=0.25)
        fig.suptitle('Monthly long-only factor backtest')
        fig.tight_layout()
        if save_path is not None:
            fig.savefig(save_path, dpi=160, bbox_inches='tight')
        return fig


class FactorBacktester:
    """Reuse either forward returns or monthly adjusted prices across factors."""
    def __init__(self, *, forward_returns: pd.DataFrame | None = None,
                 prices: pd.DataFrame | None = None):
        if (forward_returns is None) == (prices is None):
            raise ValueError('Supply exactly one of forward_returns or prices.')
        if prices is not None:
            panel = _panel(prices, 'adj_close')
            if panel['adj_close'].dropna().le(0).any():
                raise ValueError('Nonmissing adjusted prices must be positive.')
            future = panel.rename(columns={'adj_close': 'next_price'}).copy()
            future['month'] = future['month'] - 1
            merged = panel.merge(future, on=['ticker', 'month'], how='left', validate='one_to_one')
            merged['forward_return_1m'] = merged['next_price'] / merged['adj_close'] - 1
            self._returns = merged[['ticker', 'month', 'forward_return_1m']]
            self._horizon = panel['month'].max() - 1
            self._source = 'monthly_adjusted_prices'
        else:
            self._returns = _panel(forward_returns, 'forward_return_1m')
            observed = self._returns.loc[self._returns['forward_return_1m'].notna(), 'month']
            if observed.empty:
                raise ValueError('No observed forward returns.')
            self._horizon = observed.max()
            self._source = 'formation_aligned_forward_returns'
        if self._returns['forward_return_1m'].dropna().lt(-1).any():
            raise ValueError('A long-only stock simple return cannot be below -100%.')

    def run(self, factors: pd.DataFrame, *, top_fraction: float = 0.2,
            higher_is_better: bool = True, missing_policy: str = 'exclude',
            annual_risk_free_rate: float = 0.0, name: str = 'Factor',
            start: str | None = None, end: str | None = None) -> BacktestResult:
        """Rank factor_value and select an equal-weight portfolio each month.

        start/end restrict holding months. Missing signals are excluded;
        empty selections raise. Ties use average percentile ranks.
        """
        if not np.isfinite(top_fraction) or not 0 < top_fraction <= 1:
            raise ValueError('top_fraction must be in (0, 1].')
        if not isinstance(higher_is_better, (bool, np.bool_)):
            raise ValueError('higher_is_better must be Boolean.')
        if missing_policy not in {'exclude', 'strict'}:
            raise ValueError("missing_policy must be 'exclude' or 'strict'.")
        if not np.isfinite(annual_risk_free_rate) or annual_risk_free_rate <= -1:
            raise ValueError('annual_risk_free_rate must be finite and greater than -1.')
        signals = _panel(factors, 'factor_value')
        excluded_tail = sorted(signals.loc[signals['month'] > self._horizon, 'month'].unique())
        signals = signals.loc[signals['month'] <= self._horizon].copy()
        if start is not None:
            signals = signals.loc[signals['month'] + 1 >= pd.Period(start, freq='M')]
        if end is not None:
            signals = signals.loc[signals['month'] + 1 <= pd.Period(end, freq='M')]
        if signals.empty:
            raise ValueError('No formation months overlap the requested return horizon.')
        months = pd.period_range(signals['month'].min(), signals['month'].max(), freq='M')
        signals = signals.loc[signals['factor_value'].notna()].copy()
        signals['score'] = signals.groupby('month')['factor_value'].rank(
            pct=True, ascending=higher_is_better, method='average')
        selected = signals.loc[signals['score'] > 1 - top_fraction].copy()
        counts = selected.groupby('month').size().reindex(months, fill_value=0)
        if counts.eq(0).any():
            raise ValueError(f'No stocks selected in: {list(counts.index[counts.eq(0)].astype(str))}')
        # Select stocks before joining future returns.
        holdings = selected.merge(self._returns, on=['ticker', 'month'], how='left', validate='one_to_one')
        holdings['observed'] = holdings['forward_return_1m'].notna()
        if missing_policy == 'strict' and not holdings['observed'].all():
            raise ValueError('Selected stocks have missing forward returns; use exclude explicitly or repair data.')
        if not holdings['observed'].all():
            warnings.warn('Missing selected returns excluded and remaining holdings reweighted: '
                          'results can have survivorship/selection bias; inspect coverage.',
                          UserWarning, stacklevel=2)
        groups = holdings.groupby('month')
        holdings['target_weight'] = 1 / groups['ticker'].transform('size')
        n_observed = groups['observed'].transform('sum')
        holdings['effective_weight'] = np.where(
            holdings['observed'], 1 / n_observed.replace(0, np.nan), 0.0)
        monthly = groups.agg(
            gross_return=('forward_return_1m', 'mean'),
            selected_stocks=('ticker', 'size'), observed_stocks=('observed', 'sum'))
        monthly = monthly.reindex(months)
        monthly['excluded_stocks'] = monthly['selected_stocks'] - monthly['observed_stocks']
        monthly['coverage'] = monthly['observed_stocks'] / monthly['selected_stocks']
        monthly['missing_target_weight'] = 1 - monthly['coverage']
        monthly.index = monthly.index + 1
        monthly.index.name = 'holding_month'
        monthly['wealth'] = (1 + monthly['gross_return']).cumprod(skipna=False)
        # Include initial wealth 1 when measuring drawdown.
        peak = monthly['wealth'].cummax(skipna=False).clip(lower=1.0)
        monthly['drawdown'] = monthly['wealth'] / peak - 1
        holdings = holdings.rename(columns={'month': 'formation_month'})
        holdings['holding_month'] = holdings['formation_month'] + 1
        holdings = holdings.set_index(['formation_month', 'ticker']).sort_index()
        return BacktestResult(monthly, holdings, {
            'name': name, 'top_fraction': top_fraction,
            'higher_is_better': higher_is_better, 'missing_policy': missing_policy,
            'return_source': self._source, 'gross_only': True,
            'excluded_trailing_formation_months': [str(x) for x in excluded_tail],
            'execution_assumption': 'Formation-month close to next-month close',
        }, annual_risk_free_rate=annual_risk_free_rate)


def backtest(factors: pd.DataFrame, *, forward_returns: pd.DataFrame | None = None,
             prices: pd.DataFrame | None = None, **kwargs) -> BacktestResult:
    """Functional wrapper: backtest(factors, forward_returns=returns, **run_options)."""
    return FactorBacktester(forward_returns=forward_returns, prices=prices).run(factors, **kwargs)
