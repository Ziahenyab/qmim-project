#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QMIM | Dynamic mean-variance factor timing on TEAM modular data.

Stocks are long-short within each of Size/Value/Momentum. Allocation across
these three sleeves solves the quadratic objective directly, constrained to
nonnegative factor-sleeve weights summing to 1. Momentum-only is separate.

Inputs (monthly backtest): three DAILY factors + MONTHLY forward returns.
`daily_forward_return.parquet` is reserved for future DAILY rebalancing work.
Monthly universe in data/universe is REQUIRED and applied before factor ranking.
Daily universe is not used in monthly P&L.

Run: python dynamic.py --data-dir .
Requires momentum.py in the same directory; pandas, numpy and pyarrow.
"""
from __future__ import annotations

import argparse
import sys
import itertools
from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codes.models.momentum import (FACTORS, FACTOR_TAIL, VAL_START, VAL_END, TEST_START,
                      TEST_END, MOM_WINDOWS, find_input_file, load_stock_data,
                      load_team_monthly_data, find_team_data_dir, validate_stock_data,
                      construct_long_short_factors, returns_from_weights,
                      equal_weight_returns, performance, combine_stock_signals)

COV_WINDOWS = (24, 36)
MU_WINDOWS = (12, 24)
LAMBDAS = (0.001, 0.01, 0.1)
BETA = 0.5  # fixed before all grids, NOT optimized on Validation
W0 = np.ones(3)/3


def solve_direct_weights(mu: np.ndarray, covariance: np.ndarray, lambda_: float,
                         reference: np.ndarray = W0) -> np.ndarray:
    """Exactly solve max w'mu - .5w'Sigma w -.5 lambda||w-w0||²,
    over w>=0, sum(w)=1 using the seven simplex faces and KKT systems.
    """
    mu = np.asarray(mu, dtype=float).reshape(-1)
    covariance = np.asarray(covariance, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if mu.shape != (3,) or covariance.shape != (3,3) or reference.shape != (3,):
        raise ValueError("Expected mu 3-vector, covariance 3x3, reference 3-vector")
    if lambda_ <= 0 or not np.isfinite(mu).all() or not np.isfinite(covariance).all():
        raise ValueError("lambda must be positive and inputs finite")
    if (reference < 0).any() or not np.isclose(reference.sum(), 1):
        raise ValueError("reference must be a probability/simplex weight vector")
    covariance = 0.5 * (covariance + covariance.T)
    A = covariance + lambda_ * np.eye(3)
    q = mu + lambda_ * reference
    candidates = []
    for n in (1,2,3):
        for support in itertools.combinations(range(3), n):
            ix = list(support)
            A_face = A[np.ix_(ix, ix)]
            kkt = np.block([[A_face, np.ones((n,1))],
                            [np.ones((1,n)), np.zeros((1,1))]])
            try:
                sol = np.linalg.solve(kkt, np.r_[q[ix], 1.0])
            except np.linalg.LinAlgError:
                continue
            if np.min(sol[:n]) < -1e-10:
                continue
            weight = np.zeros(3)
            weight[ix] = np.maximum(0.0, sol[:n])
            weight /= weight.sum()  # only remove round-off
            value = float(weight @ mu - .5 * weight @ covariance @ weight
                          - .5 * lambda_ * np.dot(weight-reference, weight-reference))
            candidates.append((value, weight))
    if not candidates:
        raise RuntimeError("No feasible simplex stationary point found")
    result = max(candidates, key=lambda pair: pair[0])[1]
    if (result < -1e-10).any() or not np.isclose(result.sum(), 1):
        raise AssertionError("Optimizer returned infeasible weights")
    return result


def moment_estimates(monthly: pd.DataFrame, momentum_windows: Sequence[int] = MOM_WINDOWS,
                     covariance_windows: Sequence[int] = COV_WINDOWS,
                     mu_windows: Sequence[int] = MU_WINDOWS) -> tuple[dict, dict, dict]:
    """As-of t: use the contiguous window t-1,t-2,... only (no look-ahead)."""
    r = monthly[list(FACTORS)].astype(float)
    r = r.reindex(pd.period_range(r.index.min(), r.index.max(), freq="M"))
    lag = r.shift(1)
    means = {int(u):lag.rolling(int(u), min_periods=int(u)).mean() for u in mu_windows}
    mom = {}
    for M in momentum_windows:
        M = int(M)
        mom[M] = (1 + lag).rolling(M, min_periods=M).apply(np.prod, raw=True).pow(1/M) - 1
    cov = {int(C):{} for C in covariance_windows}
    for C in covariance_windows:
        C=int(C)
        for j in range(C-1, len(r)):
            window = lag.iloc[j-C+1:j+1].to_numpy(dtype=float)
            if window.shape == (C,3) and np.isfinite(window).all():
                cov[C][r.index[j]] = np.cov(window, rowvar=False, ddof=1)
    return means, mom, cov


def calculate_weights(monthly: pd.DataFrame, M: int, C: int, U: int,
                      lambda_: float, start: pd.Period, end: pd.Period,
                      cached_moments: tuple | None = None) -> pd.DataFrame:
    """Return as-of monthly factor weights. All input data precede that month."""
    estimates = cached_moments or moment_estimates(monthly, [M], [C], [U])
    means, moms, covs = estimates
    records=[]
    for t in pd.period_range(start, end, freq="M"):
        if t not in covs[C] or t not in means[U].index or t not in moms[M].index:
            raise ValueError(f"Insufficient contiguous L/S history for M={M}, C={C}, U={U} at {t}")
        base = means[U].loc[t, list(FACTORS)].to_numpy(dtype=float)
        trend = moms[M].loc[t, list(FACTORS)].to_numpy(dtype=float)
        if not np.isfinite(base).all() or not np.isfinite(trend).all():
            raise ValueError(f"Incomplete historical L/S factors for {t}; check leg coverage")
        expected = base + BETA * (trend - trend.mean())
        sigma = covs[C][t]
        weights = solve_direct_weights(expected, sigma, lambda_)
        record = {"holding_month":t, **dict(zip(FACTORS, weights))}
        for f, mu in zip(FACTORS, expected):
            record[f"expected_mu_{f}"] = mu
        records.append(record)
    return pd.DataFrame(records).set_index("holding_month")


def calculate_returns(monthly: pd.DataFrame, weight_table: pd.DataFrame,
                      start: pd.Period, end: pd.Period) -> pd.Series:
    return returns_from_weights(monthly, weight_table[list(FACTORS)], start, end)


def dynamic_factor_timing(stock_daily: pd.DataFrame, look_back_period: int = 12,
                          lambda_: float = 0.1, covariance_lookback: int = 24,
                          mu_lookback: int = 24) -> pd.DataFrame:
    """Team-compatible stock-level output: columns [ticker, date, signal].

    The input named stock_daily mirrors your GitHub stub, but it must be the
    project MONTHLY signal/forward-return panel, not daily OHLCV alone.
    `date` is holding month YYYY-MM, NOT a daily trade timestamp.
    """
    monthly, positions, _ = construct_long_short_factors(stock_daily)
    min_start = monthly.index.min() + max(look_back_period, covariance_lookback, mu_lookback)
    weights = calculate_weights(monthly, int(look_back_period), int(covariance_lookback),
                                int(mu_lookback), float(lambda_), min_start, monthly.index.max())
    return combine_stock_signals(positions, weights)


def hyperparameter_tuning(stock_daily: pd.DataFrame,
                          look_back_periods: Sequence[int] = MOM_WINDOWS,
                          lambdas: Sequence[float] = LAMBDAS,
                          covariance_windows: Sequence[int] = COV_WINDOWS,
                          mu_windows: Sequence[int] = MU_WINDOWS) -> pd.DataFrame:
    """Full 4-dimensional Validation grid; NEVER uses Test for model selection."""
    if set(FACTORS).issubset(stock_daily.columns):
        monthly=stock_daily[list(FACTORS)].copy()
        monthly.index = pd.PeriodIndex(monthly.index.astype(str),freq="M")
    else:
        monthly=construct_long_short_factors(stock_daily)[0]
    estimates=moment_estimates(monthly, look_back_periods, covariance_windows, mu_windows)
    rows=[]
    for M,C,U,lam in itertools.product(look_back_periods,covariance_windows,mu_windows,lambdas):
        weights = calculate_weights(monthly, int(M), int(C), int(U), float(lam),
                                    VAL_START, VAL_END, estimates)
        r = calculate_returns(monthly, weights, VAL_START, VAL_END)
        rows.append({"momentum_lookback":int(M), "covariance_lookback":int(C),
                     "mu_lookback":int(U), "lambda":float(lam), **performance(r)})
    grid=pd.DataFrame(rows)
    expected=len(look_back_periods)*len(covariance_windows)*len(mu_windows)*len(lambdas)
    assert len(grid)==expected
    if grid["return_vol_ratio"].isna().any():
        raise ValueError("Undefined return/vol for one or more Validation combinations")
    return grid.sort_values(["return_vol_ratio", "momentum_lookback", "covariance_lookback",
                             "mu_lookback", "lambda"],
                            ascending=[False,True,True,True,True], kind="stable").reset_index(drop=True)


def run(input_path: Path | pd.DataFrame, output_dir: Path, tail: float = FACTOR_TAIL,
        missing_policy: str = "observed", min_coverage: float = 0.95,
        export_stock_signals: bool = True) -> None:
    panel=validate_stock_data(input_path) if isinstance(input_path, pd.DataFrame) else load_stock_data(input_path)
    monthly, positions, coverage = construct_long_short_factors(panel, tail, missing_policy, min_coverage)
    grid=hyperparameter_tuning(monthly)
    row=grid.iloc[0]
    M,C,U,lam=(int(row.momentum_lookback), int(row.covariance_lookback),
               int(row.mu_lookback), float(row["lambda"]))
    estimates=moment_estimates(monthly)
    val_weights=calculate_weights(monthly,M,C,U,lam,VAL_START,VAL_END,estimates)
    test_weights=calculate_weights(monthly,M,C,U,lam,TEST_START,TEST_END,estimates)
    val_opt=calculate_returns(monthly,val_weights,VAL_START,VAL_END)
    test_opt=calculate_returns(monthly,test_weights,TEST_START,TEST_END)

    # Static comparator: average of selected Validation factor weights, frozen for Test.
    frozen=val_weights[list(FACTORS)].mean(axis=0)
    if (frozen<0).any() or not np.isclose(frozen.sum(),1):
        raise AssertionError("Static Validation-derived weights invalid")

    # Momentum-only is intentionally NOT run here; see momentum.py.
    # This keeps parameter tuning and model outputs truly separated.

    summary_rows=[]
    monthly_test={}
    for label,start,end,optimal,wt in (("Validation", VAL_START, VAL_END,val_opt,val_weights),
                                       ("Test",TEST_START,TEST_END,test_opt,test_weights)):
        equal=equal_weight_returns(monthly,start,end)
        static_weights=pd.DataFrame(np.tile(frozen.to_numpy(),(len(pd.period_range(start,end,freq='M')),1)),
                                    index=pd.period_range(start,end,freq='M'),columns=list(FACTORS))
        static=calculate_returns(monthly,static_weights,start,end)
        sample={"Equal-weight L/S":equal,
                "Validation-static L/S":static, "Dynamic mu-Sigma L/S":optimal}
        for name,series in sample.items():
            summary_rows.append({"sample":label,"strategy":name,
                                 "selected_M":M,"selected_C":C,"selected_U":U,
                                 "selected_lambda":lam, **performance(series)})
        if label=="Test":
            monthly_test=sample
    summary=pd.DataFrame(summary_rows)
    returns=pd.DataFrame(monthly_test).sort_index()
    returns.index=returns.index.astype(str)
    returns.index.name="holding_month"
    test_weights_out=test_weights.copy()
    test_weights_out.index=test_weights_out.index.astype(str)
    test_weights_out.index.name="holding_month"
    # Ex-ante positions of selected factor sleeves have net stock exposure zero.
    if not np.allclose(test_weights[list(FACTORS)].sum(axis=1),1):
        raise AssertionError("Dynamic factor allocation does not sum to 1")

    print("\n=== LONG-SHORT STOCK FACTORS | DIRECT DYNAMIC mu-Sigma ===")
    print(f"Input: TEAM modular monthly-aligned panel | eligible stock-months: {len(panel):,} | each tail: {tail:.0%}")
    print("Allocation: factor weights >=0 sum=1; each factor sleeve +1 LONG/-1 SHORT")
    print("Expected returns: historical U-month mean + 0.5*(M-month geometric momentum - cross-factor mean)")
    print(f"Missing policy: {missing_policy}; min leg coverage={min_coverage:.2%}")
    val_cover=coverage[coverage["date"].between(str(VAL_START),str(VAL_END))]
    print("Validation leg coverage:\n",val_cover.groupby(["factor","leg"])["coverage"].agg(["min","mean"]).round(4).to_string())
    print("\nDYNAMIC VALIDATION GRID: 36 combinations; top 10:")
    print(grid[["momentum_lookback","covariance_lookback","mu_lookback","lambda","return_vol_ratio"]]
          .head(10).round(5).to_string(index=False))
    print("Chosen dynamic parameters using Validation:",{"M":M,"C":C,"U":U,"lambda":lam})
    print("Momentum-only is a separate independent module: run momentum.py")
    print("\nVALIDATION / TEST PERFORMANCE:\n",summary[["sample","strategy","months", "annualized_mean_return",
                                                                "annualized_volatility","return_vol_ratio",
                                                                "cumulative_return","max_drawdown"]].round(5).to_string(index=False))
    print("\nFrozen Validation-average L/S sleeve weights:",frozen.round(4).to_dict())
    print("Dynamic Test sleeve weight means:",test_weights[list(FACTORS)].mean().round(4).to_dict())
    print("WARNING: missing stock returns observed-only assumption, no transaction or borrow costs.")
    print("WARNING: old Test period had been viewed in previous experiments; these are post-hoc comparisons.")

    output_dir.mkdir(parents=True, exist_ok=True)
    grid.to_csv(output_dir/"dynamic_validation_grid.csv",index=False)
    summary.to_csv(output_dir/"dynamic_summary.csv",index=False)
    returns.to_csv(output_dir/"dynamic_oos_returns.csv")
    test_weights_out.to_csv(output_dir/"dynamic_oos_factor_weights.csv")
    if export_stock_signals:
        sig=combine_stock_signals(positions,test_weights[list(FACTORS)],TEST_START,TEST_END)
        sig.to_csv(output_dir/"dynamic_signals.csv",index=False)
    print("\nSaved results to:",output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="TEAM DATA: monthly L/S sleeves + dynamic mu-Sigma optimizer")
    parser.add_argument("--data-dir", default=None,
                        help="Root with data/factors and data/returns, or data folder itself")
    parser.add_argument("--universe", default=None,
                        help="Override required MONTHLY universe (default: data/universe/universe_base_monthly.parquet)")
    parser.add_argument("--max-signal-age-days", type=int, default=7)
    parser.add_argument("--input", default=None, help="LEGACY premerged input, only if explicitly selected")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--tail", type=float, default=FACTOR_TAIL)
    parser.add_argument("--missing-policy", choices=["observed", "strict"], default="observed")
    parser.add_argument("--min-leg-coverage", type=float, default=0.95)
    parser.add_argument("--no-stock-signals", action="store_true")
    args = parser.parse_args()
    if args.input:
        path = Path(args.input).expanduser().resolve()
        panel = load_stock_data(path)
        data_root = path.parent
        print("WARNING: using LEGACY premerged source, not the five modular Parquet files")
    else:
        panel, sources = load_team_monthly_data(args.data_dir, args.universe,
                                                args.max_signal_age_days)
        base = find_team_data_dir(args.data_dir)
        data_root = base.parent if base.name.lower() == "data" else base
        path = Path(sources["monthly_return"])
    destination = Path(args.output_dir).expanduser().resolve() if args.output_dir else data_root / "results_dynamic"
    run(panel, destination, args.tail, args.missing_policy,
        args.min_leg_coverage, not args.no_stock_signals)

if __name__ == "__main__":
    main()
