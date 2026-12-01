"""Run from a terminal:
python -m codes.backtest.run_technical_backtest --merged data/stock_signals_with_forward_returns.parquet

Outputs four individual factor portfolios, not dynamic factor allocation.
Parameters are fixed; no training, lambda fitting, or automatic strategy selection.
"""
from pathlib import Path
import argparse
import sys
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codes._paths import PROJECT_ROOT, find_merged_input, project_path
from codes.additional_factors.technical_factors import low_volatility_factor
from codes.backtest.backtest import FactorBacktester


def run(daily_path=None, merged_path=None, output_dir='output/backtest/technical'):
    daily_path = project_path(daily_path) if daily_path is not None else (
        PROJECT_ROOT / 'data' / 'stock_data_new' / 'stock_daily.parquet'
    )
    merged_path = find_merged_input(merged_path)
    output = project_path(output_dir)
    output.mkdir(parents=True,exist_ok=True)
    daily = pd.read_parquet(daily_path, columns=['ticker','date','adj_close'])
    merged = pd.read_parquet(merged_path)
    merged['formation_date'] = pd.to_datetime(merged['formation_date'])
    signals = low_volatility_factor(daily,formation_dates=merged['formation_date'].unique())
    signals.to_csv(output/'low_volatility_factor.csv',index=False)
    if merged.duplicated(['ticker','formation_date']).any():
        raise ValueError('Duplicate stock formation dates in merged input')
    if not pd.api.types.is_bool_dtype(merged['formation_eligible_three_signals']):
        raise ValueError('Expected Boolean eligibility flag')
    data = merged.merge(signals.rename(columns={'date':'formation_date', 'factor_value':'low_volatility'}),
                        on=['ticker','formation_date'],how='left',validate='one_to_one')
    # Same point-in-time universe for all four factors. No future-return filtering.
    eligible = data.loc[data['formation_eligible_three_signals'] & data['low_volatility'].notna()].copy()
    eligible[['ticker','formation_date']].to_csv(output/'common_eligible_universe.csv',index=False)
    ret = merged[['ticker','formation_date','forward_return_1m']].rename(columns={'formation_date':'date'})
    engine = FactorBacktester(forward_returns=ret)
    settings = {'size':('size_mcap',False),'value':('value_bm',True),
                'momentum':('momentum_12_2',True),'low_volatility':('low_volatility',True)}
    results={}
    for name,(column,direction) in settings.items():
        factors=eligible[['ticker','formation_date',column]].rename(
            columns={'formation_date':'date',column:'factor_value'})
        results[name]=engine.run(factors,name=name,higher_is_better=direction,
                                 top_fraction=.20,missing_policy='exclude')
    returns=pd.DataFrame({k:v.monthly.gross_return for k,v in results.items()})
    if returns.isna().any().any():
        raise ValueError('Some portfolio-month returns remain unknown; inspect input data')
    metrics=pd.DataFrame({k:v.metrics for k,v in results.items()})
    returns.to_csv(output/'factor_returns.csv')
    metrics.to_csv(output/'metrics.csv')
    pd.concat({k:v.monthly for k,v in results.items()},names=['factor','holding_month']).to_csv(output/'coverage_and_returns.csv')
    pd.concat({k:v.holdings for k,v in results.items()},names=['factor','formation_month','ticker']).to_csv(output/'holdings.csv')
    import matplotlib.pyplot as plt
    for name,result in results.items():
        fig=result.plot(save_path=output/f'{name}.png')
        plt.close(fig)
    print(metrics.to_string())
    print('Saved to:',output.resolve())
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--daily',type=Path)
    parser.add_argument('--merged',type=Path)
    parser.add_argument('--output',default='output/backtest/technical',type=Path)
    args=parser.parse_args()
    run(args.daily,args.merged,args.output)
