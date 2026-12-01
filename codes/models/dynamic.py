# input: factor, return
# output: combined signal (df), [ticker, date, signal]



import pandas as pd


def dynamic_factor_timing(stock_daily: pd.DataFrame, look_back_period: int = 20, lambda_: float = 0.5) -> pd.DataFrame:
    pass
    # return df


def hyperparameter_tuning(stock_daily: pd.DataFrame, look_back_periods: list, lambdas: list) -> pd.DataFrame:
    for look_back_period in look_back_periods:
        for lambda_ in lambdas:
            df = dynamic_factor_timing(stock_daily, look_back_period, lambda_)
            pass
    pass
    # return performance metrics for each look_back_period


