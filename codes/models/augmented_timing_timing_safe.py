#!/usr/bin/env python3
"""QMIM | Timing-audited Augmented Factor Timing with REALIZED DAILY factor volatility.

Run from repository root:
    python3 codes/models/augmented_timing_timing_safe.py --data-dir .

Expected inputs:
    data/factor_returns/{size,value,momentum}_long_short_20_returns.csv
    data/market_returns/monthly_market_returns.csv  (Kenneth French)
    data/factor_returns_daily/{size,value,momentum}_daily_long_short_20_returns.csv
        (created by build_daily_factor_returns.py; dates are REALIZATION dates)

Factor CSV dates are FORMATION months: the return is realized next month.
The code shifts these dates forward by one month to the nominal holding month.
Because source holdings often end on the FIRST trading day of the NEXT month,
monthly factor data t-1 are NOT available at the formation date for month t.
Predictors/covariances at t therefore use factor outcomes only through t-2;
Ridge labels and validation tuning use the same conservative availability cutoffs.
This does NOT resolve any upstream future-based universe or corporate-action biases.

Strategies evaluated on identical months:
    1. Equal Weight
    2. Momentum-only (fixed rank weights)
    3. Historical mean-covariance optimization
    4. Augmented Ridge + mean-covariance optimization
    5. Fixed 50% Value / 50% Momentum (POST-HOC diagnostic, NOT an OOS winner)

The augmented model predicts three factor returns using conservatively lagged market returns,
monthly factor mean/momentum, and lagged 252-trading-day DAILY factor volatility. Predictions are
converted to nonnegative allocations with an exposure cap and sum(weights)=1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


# ============================================================================
# 1. CONFIGURATION -- change defaults here, or override in the command line
# ============================================================================

FACTORS = ("Size", "Value", "Momentum")
EQUAL_WEIGHTS = np.full(len(FACTORS), 1 / len(FACTORS))
# Chosen AFTER observing the weak Size returns and test allocations.
# Research diagnostic only: do NOT describe as a pre-specified OOS strategy.
FIXED_VM50_NAME = "Fixed Value/Momentum 50/50 (post-hoc)"
FIXED_VM50_WEIGHTS = np.array([0.0, 0.5, 0.5])

TRAIN_END = pd.Period("2022-10", freq="M")
VALIDATION = pd.period_range("2022-11", "2024-10", freq="M")
TEST = pd.period_range("2024-11", "2026-10", freq="M")

# A month-t factor payoff is labelled by its holding-start month t, but in
# the team engine most holding_end dates fall in t+1. At formation t-1,
# factor returns labelled t-1 are not known. Thus use through t-2 only.
FACTOR_HISTORY_LAG = 2

# Conservative for the published Kenneth French monthly market series:
# month t-1 may not be published at formation t-1. Use through t-2 only.
MARKET_HISTORY_LAG = 2

# The last Validation payoff (2024-10) ends in November and cannot be used
# to select hyperparameters at the October-2024 formation for Test Nov-2024.
VALIDATION_FOR_TUNING = VALIDATION[:-1]



@dataclass(frozen=True)
class Config:
    data_dir: Path
    output_dir: Path
    market_csv: Path | None = None  # must be a REALIZED holding-month series

    momentum_window: int = 12
    # Daily realized factor-return volatility (annualized); no monthly-return vol.
    daily_vol_window: int = 252
    daily_vol_min_valid: int = 200
    daily_factor_dir: Path | None = None
    mean_window: int = 24
    covariance_window: int = 36

    ridge_alphas: tuple[float, ...] = (1.0, 10.0, 100.0)
    allocation_lambdas: tuple[float, ...] = (0.01, 0.1, 1.0)
    max_factor_weight: float = 0.60
    cost_bps: float = 0.0
    risk_match: bool = True
    leverage_cap: float = 1.5


# ============================================================================
# 2. DATA -- load monthly factor P&L and market return series
# ============================================================================


def to_month(values: pd.Series) -> pd.PeriodIndex:
    dates = pd.to_datetime(values.astype(str), errors="coerce")
    if dates.isna().any():
        raise ValueError(f"Invalid dates: {values[dates.isna()].head(3).tolist()}")
    return pd.PeriodIndex(dates, freq="M")


def require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing input: {path}")
    return path


def assert_unique(df: pd.DataFrame, keys: list[str], label: str) -> None:
    if df.duplicated(keys).any():
        raise ValueError(f"Duplicate {keys} in {label}")


def load_factor_returns(root: Path) -> pd.DataFrame:
    """Return nominal holding-start month labels; availability is later.

    The source returns end during the next calendar month; see the lag rules.
    """
    base = root / "data/factor_returns"
    series = []

    for factor in FACTORS:
        file = require(base / f"{factor.lower()}_long_short_20_returns.csv")
        df = pd.read_csv(file)
        return_cols = [col for col in df if col != "date"]
        if "date" not in df or len(return_cols) != 1:
            raise ValueError(f"Expected [date, return] columns in {file}")

        formation_month = to_month(df["date"])
        returns = pd.to_numeric(df[return_cols[0]], errors="coerce").to_numpy()
        if not np.isfinite(returns).all() or formation_month.has_duplicates:
            raise ValueError(f"Missing/duplicate/non-finite factor data in {file}")
        series.append(pd.Series(returns, index=formation_month + 1, name=factor))

    factors = pd.concat(series, axis=1).sort_index()
    factors = factors.reindex(pd.period_range(factors.index.min(), factors.index.max(), freq="M"))
    if (factors.to_numpy() <= -1).any():
        raise ValueError("Found a factor return <= -100%; review source or compounding")
    factors.index.name = "holding_month"
    return factors


def load_market_csv(file: Path) -> tuple[pd.Series, pd.DataFrame]:
    """Read market returns dated by holding month (already realized, not forecast)."""
    df = pd.read_csv(require(file))
    if not {"date", "market_return"}.issubset(df.columns):
        raise ValueError("Market CSV must contain date and market_return")
    month = to_month(df["date"])
    if month.has_duplicates:
        raise ValueError("Duplicate realized market holding months")
    values = pd.to_numeric(df["market_return"], errors="coerce")
    if (values.dropna() < -1).any():
        raise ValueError("Market simple return below -100%; check the return column")
    market = pd.Series(values.to_numpy(dtype=float), index=month, name="Market").sort_index()
    diagnostics = [c for c in ("cap_coverage", "stock_count", "observed_count") if c in df]
    coverage = df[diagnostics].copy()
    coverage.insert(0, "holding_month", month.astype(str))
    coverage["source"] = file.name
    return market, coverage


def load_data(cfg: Config) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    returns = load_factor_returns(cfg.data_dir)
    market_file = cfg.market_csv or (cfg.data_dir / "data/market_returns/monthly_market_returns.csv")
    market, coverage = load_market_csv(market_file)

    full_months = pd.period_range(returns.index.min(), TEST[-1], freq="M")
    returns = returns.reindex(full_months)
    market = market.reindex(full_months)

    # A monthly market series may be published after the month ends; see
    # MARKET_HISTORY_LAG and the available previous-market check below.
    for label, months in (("Validation", VALIDATION), ("Test", TEST)):
        if returns.reindex(months).isna().any().any():
            raise ValueError(f"Missing factor returns in {label}")
        if market.reindex(months - MARKET_HISTORY_LAG).isna().any():
            raise ValueError(f"Missing lagged market returns in {label}")
    return returns, market, coverage


# ============================================================================
# 3. DAILY FACTOR VOLATILITY -- computed from REALIZED daily factor returns
# ============================================================================


def load_lagged_daily_volatility(
    cfg: Config, monthly_index: pd.PeriodIndex
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Annualized 252-trading-day volatility, known BEFORE each holding month.

    Input CSV `date` must be the P&L REALIZATION DATE (`holding_end`), not
    the day the stock signals were formed. For holding month t, the volatility
    uses observations realized NO LATER than the last trading day of t-1.
    """
    directory = cfg.daily_factor_dir or (cfg.data_dir / "data/factor_returns_daily")
    series = []
    for factor in FACTORS:
        path = require(directory / f"{factor.lower()}_daily_long_short_20_returns.csv")
        frame = pd.read_csv(path)
        if not {"date", "return"}.issubset(frame.columns):
            raise ValueError(f"Expected date,return in daily factor file: {path}")
        dates = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
        if dates.isna().any() or dates.duplicated().any():
            raise ValueError(f"Invalid/duplicate daily realized dates: {path}")
        values = pd.to_numeric(frame["return"], errors="coerce")
        values = values.replace([np.inf, -np.inf], np.nan)
        series.append(pd.Series(values.to_numpy(dtype=float), index=dates, name=factor))

    daily = pd.concat(series, axis=1).sort_index()
    if daily.index.has_duplicates:
        raise ValueError("Daily realized return dates must be unique")

    rolling = daily.rolling(
        window=cfg.daily_vol_window,
        min_periods=cfg.daily_vol_min_valid,
    )
    vol_daily = rolling.std(ddof=1) * np.sqrt(252)
    obs_daily = rolling.count()

    # One snapshot per month: LAST available realized trading-day observation.
    # `.tail(1)` does not silently skip a final NaN as groupby.last() can do.
    month_key = daily.index.to_period("M")
    vol_snapshot = vol_daily.groupby(month_key).tail(1)
    count_snapshot = obs_daily.groupby(month_key).tail(1)
    vol_snapshot.index = vol_snapshot.index.to_period("M")
    count_snapshot.index = count_snapshot.index.to_period("M")

    # Shift AS-OF date by one *calendar* month, not one row of available data.
    # This prevents inadvertently using current-month realized returns.
    prior_month = monthly_index - 1
    lagged_vol = vol_snapshot.reindex(prior_month)
    lagged_vol.index = monthly_index

    counts = count_snapshot.reindex(prior_month)
    counts.index = monthly_index
    coverage = counts.add_suffix("_daily_obs")
    coverage.index.name = "holding_month"
    return lagged_vol, coverage


# ============================================================================
# 3. FEATURES -- conservatively lagged for source holding-end availability
# ============================================================================


def compound_rolling(returns: pd.DataFrame | pd.Series, window: int):
    if np.asarray(returns <= -1).any():
        raise ValueError("Cannot compound returns <= -100%")
    return (1 + returns).rolling(window, min_periods=window).apply(np.prod, raw=True) - 1


def build_features(factors: pd.DataFrame, market: pd.Series,
                   cfg: Config, daily_vol: pd.DataFrame) -> pd.DataFrame:
    """Use only factor outcomes observable by the month-t formation date.

    Factor returns labelled t-1 end in month t under the current engine's
    holding_begin/holding_end conventions, hence shift by TWO months.
    """
    history = factors.shift(FACTOR_HISTORY_LAG)
    avg = history.rolling(cfg.mean_window, min_periods=cfg.mean_window).mean()
    mom = compound_rolling(history, cfg.momentum_window)

    x = pd.DataFrame(index=factors.index)
    for factor in FACTORS:
        x[f"{factor}_mean"] = avg[factor]
        x[f"{factor}_mom"] = mom[factor]
        # Annualized daily L/S factor volatility, already lagged by one month.
        x[f"{factor}_vol"] = daily_vol.reindex(x.index)[factor]

    lagged_market = market.shift(MARKET_HISTORY_LAG)
    x["market_last_return"] = lagged_market
    x["market_momentum"] = compound_rolling(lagged_market, cfg.momentum_window)
    return x


def build_covariances(factors: pd.DataFrame, window: int) -> dict[pd.Period, np.ndarray]:
    """Covariance for month t uses factor outcomes no later than t-2."""
    past = factors.shift(FACTOR_HISTORY_LAG)
    result = {}
    for month in past.index:
        recent = past.loc[:month].iloc[-window:]
        if len(recent) == window and recent.notna().all().all():
            sigma = recent.cov().to_numpy(dtype=float)
            result[month] = (sigma + sigma.T) / 2 + 1e-12 * np.eye(3)
    return result


# ============================================================================
# 4. MODELS -- Ridge predictions and constrained factor allocation
# ============================================================================


def fit_ridge(features: pd.DataFrame, factors: pd.DataFrame,
              train_end: pd.Period, alpha: float) -> tuple[StandardScaler, Ridge]:
    # train_end is the last FORMATION month of the preceding sample.
    # At its close, the payoff labelled train_end still ends next month.
    # The most recent available training label is therefore train_end - 1.
    last_observable_label = train_end - (FACTOR_HISTORY_LAG - 1)
    usable = (features.index <= last_observable_label) & features.notna().all(axis=1)
    usable &= factors[list(FACTORS)].notna().all(axis=1)
    if usable.sum() < 24:
        raise ValueError(f"Only {usable.sum()} training months; need at least 24")

    scaler = StandardScaler()
    x_train = scaler.fit_transform(features.loc[usable])
    model = Ridge(alpha=alpha).fit(x_train, factors.loc[usable, list(FACTORS)])
    return scaler, model


def predict_returns(scaler: StandardScaler, model: Ridge,
                    features: pd.DataFrame, months: pd.PeriodIndex) -> pd.DataFrame:
    x = features.reindex(months)
    if x.isna().any().any():
        raise ValueError(f"Missing predictors: {x.index[x.isna().any(axis=1)].tolist()[:4]}")
    return pd.DataFrame(model.predict(scaler.transform(x)), index=months, columns=FACTORS)


def optimize_weights(mu: np.ndarray, sigma: np.ndarray,
                     penalty: float, max_weight: float) -> np.ndarray:
    """Maximize w'mu - 0.5*w'Sigma*w - penalty/2*||w-1/3||^2.

    Constraints: 0 <= each weight <= max_weight, sum(weights)=1.
    """
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if mu.shape != (3,) or sigma.shape != (3, 3):
        raise ValueError("Expected mu shape (3,) and covariance shape (3,3)")
    if not (np.isfinite(mu).all() and np.isfinite(sigma).all()):
        raise ValueError("mu or covariance has missing/infinite values")

    matrix = (sigma + sigma.T) / 2 + penalty * np.eye(3)
    target = mu + penalty * EQUAL_WEIGHTS

    result = minimize(
        fun=lambda w: 0.5 * w @ matrix @ w - target @ w,
        x0=EQUAL_WEIGHTS.copy(),
        jac=lambda w: matrix @ w - target,
        method="SLSQP",
        bounds=[(0, max_weight)] * 3,
        constraints=[{"type": "eq", "fun": lambda w: sum(w) - 1,
                      "jac": lambda w: np.ones(3)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = result.x
    if (not result.success or abs(w.sum() - 1) > 1e-7
            or w.min() < -1e-7 or w.max() > max_weight + 1e-7):
        raise RuntimeError(f"Portfolio optimizer failed: {result.message}")
    return w


def weights_from_predictions(predictions: pd.DataFrame, covariances: dict,
                             penalty: float, cap: float) -> pd.DataFrame:
    weights = [optimize_weights(predictions.loc[t].to_numpy(), covariances[t], penalty, cap)
               for t in predictions.index]
    return pd.DataFrame(weights, index=predictions.index, columns=FACTORS)


def momentum_only_weights(features: pd.DataFrame, months: pd.PeriodIndex) -> pd.DataFrame:
    """Deterministic 50% / 33% / 17% allocation by prior factor momentum rank."""
    momentum = features.loc[months, [f"{factor}_mom" for factor in FACTORS]]
    if momentum.isna().any().any():
        raise ValueError("Missing momentum features")
    weights = np.empty((len(months), 3))
    for i, row in enumerate(momentum.to_numpy()):
        order = np.argsort(-row, kind="stable")
        weights[i, order] = [0.5, 1/3, 1/6]
    return pd.DataFrame(weights, index=months, columns=FACTORS)


def historical_mean_weights(factors: pd.DataFrame, months: pd.PeriodIndex,
                            covariances: dict, cfg: Config, penalty: float) -> pd.DataFrame:
    """Existing baseline, with factor information available through t-2."""
    past = factors.shift(FACTOR_HISTORY_LAG)
    mean = past.rolling(cfg.mean_window, min_periods=cfg.mean_window).mean()
    mom = compound_rolling(past, cfg.momentum_window)
    estimated_mu = mean + 0.5 * mom.sub(mom.mean(axis=1), axis=0)
    return weights_from_predictions(estimated_mu.loc[months], covariances,
                                    penalty, cfg.max_factor_weight)


def strategy_weights(features: pd.DataFrame, factors: pd.DataFrame,
                     covariances: dict, months: pd.PeriodIndex,
                     scaler: StandardScaler, model: Ridge,
                     penalty: float, cfg: Config) -> dict[str, pd.DataFrame]:
    """Four prespecified strategies plus one explicitly POST-HOC 50/50 diagnostic."""
    predictions = predict_returns(scaler, model, features, months)
    return {
        "Equal Weight": pd.DataFrame(np.tile(EQUAL_WEIGHTS, (len(months), 1)),
                                     index=months, columns=FACTORS),
        FIXED_VM50_NAME: pd.DataFrame(np.tile(FIXED_VM50_WEIGHTS, (len(months), 1)),
                                       index=months, columns=FACTORS),
        "Momentum-only": momentum_only_weights(features, months),
        "Historical mu-Sigma": historical_mean_weights(
            factors, months, covariances, cfg, penalty),
        "Augmented Ridge mu-Sigma": weights_from_predictions(
            predictions, covariances, penalty, cfg.max_factor_weight),
    }


# ============================================================================
# 5. BACKTEST -- same-month realized factor returns, *not* signals
# ============================================================================


def backtest(factors: pd.DataFrame, weights: pd.DataFrame,
             cost_bps: float = 0) -> tuple[pd.Series, pd.Series]:
    """Return (monthly_net_return, factor-sleeve turnover), indexed by nominal holding month.

    Cost applies to *factor allocation* turnover only, not stock trading/borrow.
    At the first month, we assume the portfolio is already established.
    """
    if (weights.min().min() < -1e-7 or
            not np.allclose(weights.sum(axis=1).to_numpy(), 1, atol=1e-8)):
        raise ValueError("Factor allocations must be nonnegative and sum to one")
    observed = factors.reindex(weights.index)[list(FACTORS)]
    if observed.isna().any().any():
        raise ValueError("Missing realized factors in backtest months")

    gross = (observed * weights).sum(axis=1)
    turnover = weights.diff().abs().sum(axis=1).mul(0.5).fillna(0)
    turnover.iloc[0] = 0
    return gross - turnover * (cost_bps / 10_000), turnover


def performance(returns: pd.Series, turnover: pd.Series) -> dict:
    values = returns.to_numpy(dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Need at least two finite realized monthly returns")
    wealth = np.cumprod(1 + values)
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    volatility = np.std(values, ddof=1)
    return {
        "months": len(values),
        "mean_monthly_return": float(np.mean(values)),
        "annualized_mean_return": float(12 * np.mean(values)),
        "annualized_volatility": float(np.sqrt(12) * volatility),
        "return_vol_ratio": float(np.mean(values) / volatility) if volatility > 0 else np.nan,
        "cumulative_return": float(wealth[-1] - 1),
        "max_drawdown": float(np.min(wealth / peak - 1)),
        "avg_sleeve_turnover": float(turnover.mean()),
    }


def ex_ante_risk_matched(factors: pd.DataFrame, weights: pd.DataFrame,
                         covariances: dict, target_annual_vol: float,
                         cfg: Config) -> tuple[pd.Series, pd.Series]:
    """Optional leverage overlay; allocations no longer sum to 1 after scaling."""
    scaling = []
    for month, row in weights.iterrows():
        w = row.to_numpy()
        forecast_vol = np.sqrt(max(0.0, w @ covariances[month] @ w)) * np.sqrt(12)
        scaling.append(min(cfg.leverage_cap, target_annual_vol / max(forecast_vol, 1e-8)))

    scaled_weights = weights.mul(pd.Series(scaling, index=weights.index), axis=0)
    gross = (factors.loc[weights.index, list(FACTORS)] * scaled_weights).sum(axis=1)
    turnover = scaled_weights.diff().abs().sum(axis=1).mul(0.5).fillna(0)
    turnover.iloc[0] = 0
    return gross - turnover * cfg.cost_bps / 10_000, turnover


# ============================================================================
# 6. VALIDATION -- choose hyperparameters; NEVER select based on Test
# ============================================================================


def select_parameters(features: pd.DataFrame, factors: pd.DataFrame,
                      covariances: dict, cfg: Config) -> pd.DataFrame:
    """Select on Validation payoffs observable BEFORE Test's first formation.

    The final Validation payoff for October 2024 completes in November 2024,
    AFTER Test-November weights are chosen at the October formation date.
    Therefore exclude October from hyperparameter selection (23 months).
    """
    rows = []
    last_observable_label = TRAIN_END - (FACTOR_HISTORY_LAG - 1)
    n_training = int(((features.index <= last_observable_label) & features.notna().all(axis=1)
                      & factors[list(FACTORS)].notna().all(axis=1)).sum())
    for alpha in cfg.ridge_alphas:
        scaler, model = fit_ridge(features, factors, TRAIN_END, alpha)
        predictions = predict_returns(scaler, model, features, VALIDATION_FOR_TUNING)
        for penalty in cfg.allocation_lambdas:
            weights = weights_from_predictions(predictions, covariances,
                                                penalty, cfg.max_factor_weight)
            returns, turnover = backtest(factors, weights, cfg.cost_bps)
            rows.append({"ridge_alpha": alpha, "allocation_lambda": penalty,
                         "n_training_months": n_training,
                         **performance(returns, turnover)})
    grid = pd.DataFrame(rows).sort_values(
        ["return_vol_ratio", "ridge_alpha", "allocation_lambda"],
        ascending=[False, True, True], kind="stable",
    ).reset_index(drop=True)
    if grid["return_vol_ratio"].isna().any():
        raise ValueError("Some Validation strategies have undefined Return/Vol")
    return grid


def ablation_weights(features: pd.DataFrame, factors: pd.DataFrame,
                     covariances: dict, months: pd.PeriodIndex,
                     training_end: pd.Period, alpha: float, penalty: float,
                     cfg: Config) -> dict[str, pd.DataFrame]:
    """Same parameters; retrain Ridge without volatility or market predictors."""
    variants = {
        "Ridge excluding volatility": [c for c in features if not c.endswith("_vol")],
        "Ridge excluding market": [c for c in features if not c.startswith("market_")],
    }
    weights = {}
    for name, columns in variants.items():
        subset = features[columns]
        scaler, model = fit_ridge(subset, factors, training_end, alpha)
        predicted = predict_returns(scaler, model, subset, months)
        weights[name] = weights_from_predictions(
            predicted, covariances, penalty, cfg.max_factor_weight)
    return weights


# ============================================================================
# 7. RUN AND EXPORT -- one readable pipeline, one output folder
# ============================================================================


def file_hash(file: Path) -> str:
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_files(cfg: Config) -> list[Path]:
    files = [cfg.data_dir / "data/factor_returns" /
             f"{name.lower()}_long_short_20_returns.csv" for name in FACTORS]
    files.append(cfg.market_csv or cfg.data_dir / "data/market_returns/monthly_market_returns.csv")
    directory = cfg.daily_factor_dir or (cfg.data_dir / "data/factor_returns_daily")
    files.extend(directory / f"{f.lower()}_daily_long_short_20_returns.csv" for f in FACTORS)
    return files


def run(cfg: Config) -> None:
    print("\n1/5  Loading factor and market returns...")
    factors, market, market_coverage = load_data(cfg)

    print("2/5  Building daily-volatility and lagged monthly predictors...")
    daily_vol, daily_coverage = load_lagged_daily_volatility(cfg, factors.index)
    features = build_features(factors, market, cfg, daily_vol)
    print("    Validation/Test daily-vol availability:",
          int(features.reindex(VALIDATION.union(TEST))[
              [f"{f}_vol" for f in FACTORS]
          ].notna().all(axis=1).sum()), "/", len(VALIDATION) + len(TEST))
    covariances = build_covariances(factors, cfg.covariance_window)
    for month in VALIDATION.union(TEST):
        expected = market.loc[month - MARKET_HISTORY_LAG]
        actual = features.loc[month, "market_last_return"]
        if not np.isclose(expected, actual, equal_nan=True):
            raise AssertionError(f"Market look-ahead misalignment at {month}")
    months_to_score = VALIDATION.union(TEST)
    if features.reindex(months_to_score).isna().any().any():
        raise ValueError("Validation/Test contains missing predictors")
    if not all(t in covariances for t in months_to_score):
        raise ValueError("Covariance history is too short")

    print("3/5  Selecting Ridge and allocation penalties on Validation...")
    print(f"     Factor history through t-{FACTOR_HISTORY_LAG}; market through t-{MARKET_HISTORY_LAG}; "
          f"Validation tuning through {VALIDATION_FOR_TUNING[-1]}")
    grid = select_parameters(features, factors, covariances, cfg)
    best = grid.iloc[0]
    alpha, penalty = float(best["ridge_alpha"]), float(best["allocation_lambda"])

    print("4/5  Evaluating Validation and Test with fixed settings...")
    summary_rows, monthly_rows, weight_rows = [], [], []
    ablation_names = ("Ridge excluding volatility", "Ridge excluding market")
    augmented_test_weights = None
    train_target_vol = factors.loc[:TRAIN_END - (FACTOR_HISTORY_LAG - 1), list(FACTORS)].dropna().mean(axis=1).std() * np.sqrt(12)

    for sample, training_end, months in (
        ("Validation", TRAIN_END, VALIDATION),
        ("Test", VALIDATION[-1], TEST),
    ):
        scaler, model = fit_ridge(features, factors, training_end, alpha)
        strategies = strategy_weights(features, factors, covariances,
                                      months, scaler, model, penalty, cfg)
        strategies.update(ablation_weights(features, factors, covariances,
                                           months, training_end, alpha, penalty, cfg))
        if sample == "Test":
            augmented_test_weights = strategies["Augmented Ridge mu-Sigma"]

        for name, weights in strategies.items():
            returns, turnover = backtest(factors, weights, cfg.cost_bps)
            summary_rows.append({"sample": sample, "strategy": name,
                                 "variant": "unscaled", **performance(returns, turnover)})

            if cfg.risk_match and train_target_vol > 0:
                risk_returns, risk_turnover = ex_ante_risk_matched(
                    factors, weights, covariances, train_target_vol, cfg)
                summary_rows.append({"sample": sample, "strategy": name,
                                     "variant": "risk_matched",
                                     **performance(risk_returns, risk_turnover)})

            if sample == "Test":
                monthly_rows.append(pd.DataFrame({
                    "holding_month": months.astype(str), "strategy": name,
                    "return": returns.to_numpy(), "sleeve_turnover": turnover.to_numpy()}))
                weight_rows.append(pd.DataFrame({
                    "holding_month": months.astype(str), "strategy": name,
                    **{factor: weights[factor].to_numpy() for factor in FACTORS}}))

    summary = pd.DataFrame(summary_rows)
    # The 50/50 portfolio is intentionally included in every summary/return/weight
    # export, but it is NEVER used in Ridge hyperparameter selection.
    posthoc = summary.loc[(summary["strategy"] == FIXED_VM50_NAME)
                          & (summary["variant"] == "unscaled")]
    if set(posthoc["sample"]) != {"Validation", "Test"} or len(posthoc) != 2:
        raise AssertionError("Missing 50/50 diagnostic in a sample")
    ablations = summary.loc[
        summary["strategy"].isin(ablation_names) & summary["variant"].eq("unscaled")
    ].drop(columns=["variant"]).reset_index(drop=True)

    print("5/5  Saving final results...")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    grid.to_csv(cfg.output_dir / "augmented_validation_grid.csv", index=False)
    summary.to_csv(cfg.output_dir / "augmented_performance_summary.csv", index=False)
    ablations.to_csv(cfg.output_dir / "augmented_feature_ablations.csv", index=False)
    pd.concat(monthly_rows, ignore_index=True).to_csv(
        cfg.output_dir / "augmented_oos_monthly_returns.csv", index=False)
    pd.concat(weight_rows, ignore_index=True).to_csv(
        cfg.output_dir / "augmented_oos_weights.csv", index=False)
    market_coverage.to_csv(cfg.output_dir / "market_return_coverage.csv", index=False)
    daily_coverage.reset_index().to_csv(
        cfg.output_dir / "daily_factor_vol_coverage.csv", index=False)

    settings = asdict(cfg)
    settings.update({
        "selected_ridge_alpha": alpha,
        "selected_allocation_lambda": penalty,
        "training_end": str(TRAIN_END),
        "validation": f"{VALIDATION[0]} to {VALIDATION[-1]}",
        "test": f"{TEST[0]} to {TEST[-1]} (previously inspected; post-hoc)",
        "input_sha256": {str(path): file_hash(require(path)) for path in input_files(cfg)},
        "market_feature_timing": "holding t uses market months through t-2, conservative publication lag",
        "factor_feature_timing": "holding t uses factor payoffs labelled through t-2; t-1 ends too late",
        "ridge_label_cutoff": "through train_end-1, not train_end (payoff unavailable at formation)",
        "validation_tuning_months": f"{VALIDATION_FOR_TUNING[0]} to {VALIDATION_FOR_TUNING[-1]}",
        "fixed_vm50_benchmark": "Fixed 0% Size, 50% Value, 50% Momentum; identified after seeing test results; post-hoc diagnostic only",
        "fixed_vm50_used_in_tuning": False,
        "timing_caveat": "Conservative month-lag proxy; not a proof of trade-executable/backtest PIT data. Audit real holding_end and publication timestamps.",
        "daily_factor_vol_timing": "holding t uses daily factor P&L through end of t-1, assuming trades next month after prior close",
        "daily_factor_vol_scale": "annualized = std(daily factor returns) * sqrt(252)",
        "daily_factor_caveat": "daily-rebalanced long-short factor volatility proxy; underlying monthly sleeves rebalance monthly",
    })
    (cfg.output_dir / "run_manifest.json").write_text(
        json.dumps(settings, indent=2, default=str) + "\n", encoding="utf-8")

    print("\n=== SELECTED VALIDATION PARAMETERS ===")
    print(f"Ridge alpha: {alpha:g} | Allocation lambda: {penalty:g}")
    print(f"Validation Return / Vol: {best['return_vol_ratio']:.4f}")

    print("\n=== VALIDATION / TEST PERFORMANCE (UNSCALED) ===")
    readable = summary.loc[summary["variant"] == "unscaled", [
        "sample", "strategy", "annualized_mean_return",
        "annualized_volatility", "return_vol_ratio",
        "cumulative_return", "max_drawdown",
    ]].copy()
    percentage_cols = ["annualized_mean_return", "annualized_volatility",
                       "cumulative_return", "max_drawdown"]
    readable[percentage_cols] = readable[percentage_cols].map(lambda x: f"{x:.2%}")
    readable["return_vol_ratio"] = readable["return_vol_ratio"].map(lambda x: f"{x:.4f}")
    print(readable.to_string(index=False))

    print("\n=== POST-HOC DIAGNOSTIC: FIXED 50% VALUE / 50% MOMENTUM ===")
    print(posthoc[["sample", "cumulative_return", "max_drawdown"]].to_string(index=False,
          formatters={"cumulative_return": lambda x: f"{x:.2%}",
                      "max_drawdown": lambda x: f"{x:.2%}"}))
    print("WARNING: 50/50 was proposed AFTER inspecting test outcomes; not a pristine OOS baseline.")

    print("\n=== FEATURE ABLATIONS ===")
    print(ablations[["sample", "strategy", "return_vol_ratio", "cumulative_return"]]
          .round(4).to_string(index=False))
    print("\n=== TEST: AVERAGE AUGMENTED FACTOR ALLOCATION ===")
    print(augmented_test_weights.mean().map(lambda value: f"{value:.1%}").to_string())
    print(f"\nOutput directory: {cfg.output_dir}")
    print("Notes: TIMING-AUDITED CONSERVATIVE LAG: factor t-2, market t-2, Ridge label through train_end-1.")
    print("      This does not fix underlying future-based universe, stock-return artifacts, or trading fill timing.")
    print("      lagged DAILY factor volatility is used, NOT monthly return volatility.")
    print("inputs are realized-market-lagged, but source factor CSVs/universe")
    print("may still have look-ahead/delisting biases; verify at source.")
    print("factor-sleeve costs exclude stock-level turnover and short-borrow costs;")
    print("Test period has been inspected in previous analyses (post-hoc).")


# ============================================================================
# 8. COMMAND-LINE ENTRY POINT
# ============================================================================


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Readable QMIM augmented factor timing")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--market-csv", type=Path,
                        help="Optional realized holding-month CSV with date,market_return")
    parser.add_argument("--mom-window", type=int, default=12)
    parser.add_argument("--daily-vol-window", type=int, default=252,
                        help="Rolling lookback in trading-day observations")
    parser.add_argument("--daily-vol-min-valid", type=int, default=200,
                        help="Minimum observed daily factor returns within each window")
    parser.add_argument("--daily-factor-dir", type=Path,
                        help="Directory containing 3 daily long-short factor-return CSVs")
    parser.add_argument("--mu-window", type=int, default=24)
    parser.add_argument("--cov-window", type=int, default=36)
    parser.add_argument("--ridge-alphas", type=float, nargs="+", default=[1, 10, 100])
    parser.add_argument("--allocation-lambdas", type=float, nargs="+", default=[0.01, 0.1, 1])
    parser.add_argument("--max-weight", type=float, default=0.60)
    parser.add_argument("--cost-bps", type=float, default=0)
    parser.add_argument("--risk-leverage-cap", type=float, default=1.5)
    parser.add_argument("--no-risk-match", action="store_true")
    args = parser.parse_args()

    if min(args.mom_window, args.mu_window, args.cov_window) < 2:
        parser.error("Lookback windows must be at least 2 months")
    if not 2 <= args.daily_vol_min_valid <= args.daily_vol_window:
        parser.error("--daily-vol-min-valid must be between 2 and --daily-vol-window")
    if not 1/3 <= args.max_weight <= 1:
        parser.error("--max-weight must be between 1/3 and 1")
    if args.cost_bps < 0 or args.risk_leverage_cap <= 0:
        parser.error("Costs must be >=0 and leverage cap must be >0")
    if any(x <= 0 for x in args.ridge_alphas + args.allocation_lambdas):
        parser.error("All regularization parameters must be positive")

    root = args.data_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve() if args.output_dir else root / "results_augmented"
    return Config(
        data_dir=root, output_dir=output,
        market_csv=args.market_csv.expanduser().resolve() if args.market_csv else None,
        momentum_window=args.mom_window,
        mean_window=args.mu_window, covariance_window=args.cov_window,
        daily_vol_window=args.daily_vol_window,
        daily_vol_min_valid=args.daily_vol_min_valid,
        daily_factor_dir=args.daily_factor_dir.expanduser().resolve()
        if args.daily_factor_dir else None,
        ridge_alphas=tuple(args.ridge_alphas),
        allocation_lambdas=tuple(args.allocation_lambdas),
        max_factor_weight=args.max_weight,
        cost_bps=args.cost_bps,
        risk_match=not args.no_risk_match, leverage_cap=args.risk_leverage_cap,
    )


if __name__ == "__main__":
    run(parse_args())
