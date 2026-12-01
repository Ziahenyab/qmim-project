# input: factor, return
# output: combined signal (df), [ticker, date, signal]



import pandas as pd


def momentum(stock_daily: pd.DataFrame, look_back_period: int = 20) -> pd.DataFrame:
    pass
    # return df


def hyperparameter_tuning(stock_daily: pd.DataFrame, look_back_periods: list) -> pd.DataFrame:
    for look_back_period in look_back_periods:
        df = momentum(stock_daily, look_back_period)
        pass
    pass
    # return performance metrics for each look_back_period


