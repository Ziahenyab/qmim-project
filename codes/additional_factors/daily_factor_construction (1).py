#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Daily equity factor construction, converted from DailyConsturction(1).ipynb.

Run from the project root:
    python "codes/daily_factor_construction (1).py"

Dependencies: numpy, pandas, pyarrow, matplotlib, ipython.
Inputs (raw, not previously winsorized):
    data/stock_data_new/stock_daily.parquet
    data/factors/daily_size.parquet
    data/factors/daily_value.parquet
    data/factors/daily_momentum.parquet
Outputs: data/factors/processed/ (seven factor signals and summary CSV).
SIZE, VALUE and MOM are existing inputs; this notebook does not construct
those three factors from fundamentals. REV5, REV21, bounded UMR and VR are
constructed here. All seven signals receive the notebook's original filters
and 1%-99% daily cross-sectional winsorization.
"""

# %% [markdown]
# # Equity Factor Construction
#
# ## 1. Research Overview
#
# This script loads three existing stock-level factors and constructs the remaining three factor families using daily market data.
#
# The selected factors capture different dimensions of equity return behavior, including firm size, fundamental valuation, price persistence, short-term mean reversion, risk-conditioned returns, and volatility dynamics.
#
# Our factor selection is based on two primary considerations:
#
# - **Data Availability:** Factors should be constructible using our existing datasets without requiring additional high-frequency or alternative data.
# - **Economic Rationale:** Each factor should have an interpretable economic mechanism and a plausible relationship with future stock returns or risk conditions.
#
# The constructed stock-level signals will subsequently be used to form factor portfolios and investigate dynamic factor allocation strategies.
#
# ## 2. Factor Universe
#
# | ID | Factor | Abbreviation | Economic Dimension | Status |
# |:---|:---|:---|:---|:---|
# | F01 | Size | SIZE | Firm Size | Existing |
# | F02 | Value | VALUE | Fundamental Valuation | Existing |
# | F03 | Momentum | MOM | Price Persistence | Existing |
# | F04 | Short-Term Reversal | REV | Mean Reversion | New |
# | F05 | Unified Momentum and Reversal | UMR | Risk-Conditioned Returns | New |
# | F06 | Volatility Ratio | VR | Volatility Dynamics | New |
#
# ## 3. Notation
#
# Throughout this notebook:
#
# - $i$ denotes an individual stock.
# - $t$ denotes the signal formation date.
# - $P_{i,t}$ denotes the adjusted closing price.
# - $C_{i,t}$ denotes the unadjusted closing price.
# - $r_{i,t}$ denotes the daily stock return.
# - $MC_{i,t}$ denotes market capitalization.
# - $BE_{i,t}$ denotes the latest eligible book equity.
# - $\sigma_{i,t}^{(L)}$ denotes realized volatility over the past $L$ trading observations.
#
# Daily stock returns are calculated as:
#
# $$
# r_{i,t} = \frac{P_{i,t}}{P_{i,t-1}}-1
# $$
#
# ---
#
# ## 4. Factor Definitions and Economic Rationale
#
# ### 4.1 Size Factor (SIZE)
#
# #### Mathematical Definition
#
# $$
# SIZE_{i,t}
# =
# MC_{i,t}
# =
# C_{i,t}\times SharesOutstanding_{i,t}
# $$
#
# #### Economic Rationale
#
# The size factor captures differences in expected returns associated with firm size.
#
# Smaller firms may face greater financial constraints, lower liquidity, higher information uncertainty, and greater sensitivity to economic shocks. Investors may therefore require additional compensation for holding smaller firms.
#
# The conventional size premium refers to the historical tendency of small-cap stocks to outperform large-cap stocks, although this relationship may vary across market conditions and sample periods.
#
# #### Portfolio Formation
#
# - Long: Stocks with smaller market capitalization.
# - Short: Stocks with larger market capitalization.
#
# #### Required Data
#
# - Daily unadjusted closing price
# - Monthly shares outstanding
#
# ---
#
# ### 4.2 Value Factor (VALUE)
#
# #### Mathematical Definition
#
# $$
# VALUE_{i,t}
# =
# \frac{BE_{i,t}}{MC_{i,t}}
# $$
#
# where book equity is obtained from the latest eligible annual financial statement available before the signal formation date.
#
# #### Economic Rationale
#
# The value factor captures differences between a firm's accounting value and its market valuation.
#
# Stocks with high book-to-market ratios may be undervalued due to excessive investor pessimism or may offer higher expected returns as compensation for fundamental and financial risks.
#
# Conversely, stocks with low book-to-market ratios may reflect optimistic growth expectations already incorporated into market prices.
#
# #### Portfolio Formation
#
# - Long: Stocks with high book-to-market ratios.
# - Short: Stocks with low book-to-market ratios.
#
# #### Required Data
#
# - Book equity
# - Daily unadjusted closing price
# - Monthly shares outstanding
# - Financial statement filing dates
#
# ---
#
# ### 4.3 Momentum Factor (MOM)
#
# #### Mathematical Definition
#
# $$
# MOM_{i,t}
# =
# \frac{P_{i,t-21}}{P_{i,t-252}}-1
# $$
#
# The factor measures cumulative historical returns over an approximately 12-month lookback period, excluding the most recent 21 trading observations.
#
# #### Economic Rationale
#
# The momentum factor captures the tendency of historical winners to continue outperforming historical losers over intermediate investment horizons.
#
# Potential explanations include:
#
# - Investor underreaction to new information.
# - Gradual information diffusion.
# - Behavioral biases and return persistence.
# - Institutional trading and portfolio adjustment.
#
# The most recent month is excluded to reduce potential contamination from short-term reversal effects.
#
# #### Portfolio Formation
#
# - Long: Stocks with high historical momentum.
# - Short: Stocks with low historical momentum.
#
# #### Required Data
#
# - Daily adjusted closing prices
#
# ---
#
# ### 4.4 Short-Term Reversal Factor (REV)
#
# #### Mathematical Definition
#
# $$
# REV_{i,t}^{(L)}
# =
# -\left(
# \frac{P_{i,t}}{P_{i,t-L}}-1
# \right)
# $$
#
# The baseline lookback window is:
#
# $$
# L=5
# $$
#
# A 21-day lookback window will be considered as a robustness check.
#
# #### Economic Rationale
#
# The short-term reversal factor captures temporary deviations of stock prices caused by liquidity shocks, investor overreaction, temporary selling pressure, and non-information-based trading.
#
# When these temporary pressures dissipate, stock prices may partially reverse their recent movements.
#
# Unlike conventional momentum, which assumes intermediate-term trend continuation, short-term reversal investigates mean-reverting behavior over shorter investment horizons.
#
# This factor introduces a potentially complementary source of return predictability into the existing factor universe.
#
# #### Portfolio Formation
#
# - Long: Stocks with the lowest recent returns.
# - Short: Stocks with the highest recent returns.
#
# #### Required Data
#
# - Daily adjusted closing prices
#
# #### Implementation Consideration
#
# Short-term reversal strategies may generate relatively high portfolio turnover. Transaction costs, bid-ask effects, and stock liquidity must therefore be carefully considered.
#
# ---
#
# ### 4.5 Unified Momentum and Reversal (UMR)
#
# Uses the bounded relative risk weight (see the dedicated UMR section below).
# The risk benchmark uses the previous 10 sessions and the score sums 20
# risk-conditioned market-adjusted daily returns. The expected factor direction
# is positive, subject to validation.
#
# ---
#
# ### 4.6 Volatility Ratio Factor (VR)
#
# #### Mathematical Definition
#
# $$
# VR_{i,t}
# =
# \frac{\sigma_{i,t}^{(20)}}
# {\sigma_{i,t}^{(120)}}
# $$
#
# where realized volatility over a window of $L$ trading observations is defined as:
#
# $$
# \sigma_{i,t}^{(L)}
# =
# \sqrt{252}
# \cdot
# \operatorname{Std}
# \left(
# r_{i,t-L+1},
# \ldots,
# r_{i,t}
# \right)
# $$
#
# The baseline parameters are:
#
# - Short-term volatility window: 20 trading observations.
# - Long-term volatility window: 120 trading observations.
#
# #### Economic Rationale
#
# Financial market volatility exhibits persistence and clustering, meaning that periods of high volatility tend to be followed by periods of high volatility, while periods of low volatility tend to be followed by relatively stable market conditions.
#
# The volatility ratio measures changes in a stock's risk environment by comparing recent realized volatility with its longer-term historical benchmark.
#
# - $VR_{i,t}>1$: Recent volatility exceeds its historical benchmark.
# - $VR_{i,t}=1$: Recent volatility is consistent with its historical benchmark.
# - $VR_{i,t}<1$: Recent volatility is below its historical benchmark.
#
# Unlike conventional momentum or reversal, this factor primarily captures changes in risk conditions rather than the direction of historical returns.
#
# #### Portfolio Formation
#
# The relationship between the volatility ratio and future stock returns is not specified in advance.
#
# Both high-volatility-ratio and low-volatility-ratio portfolios will be examined during the development and validation stages. The final portfolio direction, if supported by the evidence, will be fixed before out-of-sample testing.
#
# The volatility ratio may also be used as a risk-conditioning variable if it demonstrates stronger predictive power for future volatility than for future returns.
#
# #### Required Data
#
# - Daily adjusted closing prices
# - Historical daily returns derived from adjusted prices
#
# ---
#
# ## 5. Summary of Factor Construction
#
# | Factor | Construction Method | Baseline Parameters | Long Exposure | Short Exposure |
# |:---|:---|:---|:---|:---|
# | SIZE | Market Capitalization | Latest eligible shares outstanding | Small firms | Large firms |
# | VALUE | Book-to-Market Ratio | Annual book equity | High B/M | Low B/M |
# | MOM | Historical Cumulative Return | 252-day lookback, 21-day skip | Winners | Losers |
# | REV | Negative Short-Term Return | 5 / 21 days | Recent losers | Recent winners |
# | UMR | Bounded risk-conditioned returns | 10-day risk / 20-day aggregation | High UMR (candidate) | Low UMR (candidate) |
# | VR | Short-Term / Long-Term Volatility | 20 / 120 days | To be determined | To be determined |

# %%
# ============================================================
# Initialize standalone script inputs (added during conversion)
# ============================================================
import numpy as np
import pandas as pd
from pathlib import Path
from IPython.display import display

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STOCK_PATH = PROJECT_ROOT / "data" / "stock_data_new" / "stock_daily.parquet"
RAW_FACTOR_DIR = PROJECT_ROOT / "data" / "factors"
EXISTING_FACTOR_FILES = {
    "SIZE": RAW_FACTOR_DIR / "daily_size.parquet",
    "VALUE": RAW_FACTOR_DIR / "daily_value.parquet",
    "MOM": RAW_FACTOR_DIR / "daily_momentum.parquet",
}

missing = [str(p) for p in [STOCK_PATH, *EXISTING_FACTOR_FILES.values()]
           if not p.is_file()]
if missing:
    raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))

daily = pd.read_parquet(STOCK_PATH, columns=["date", "ticker", "adj_close"])
daily["date"] = pd.to_datetime(daily["date"])
daily["ticker"] = daily["ticker"].astype("string")


# %% [markdown]
# ## Short-Term Reversal Factor (REV)
#
# ### Economic Intuition
#
# Short-term reversal captures the tendency of stocks with poor recent performance to subsequently outperform stocks with strong recent performance.
#
# This phenomenon may arise from temporary liquidity shocks, investor overreaction, and non-information-based trading pressure.
#
# ### Mathematical Definition
#
# $$
# REV_{i,t}^{(L)}
# =
# -\left(
# \frac{P_{i,t}}{P_{i,t-L}}-1
# \right)
# $$
#
# where:
#
# - $P_{i,t}$ is the adjusted closing price of stock $i$ at time $t$.
# - $L$ is the lookback window.
#
# We consider two economically motivated lookback windows:
#
# $$
# L \in \{5,21\}
# $$
#
# - **REV5:** Weekly short-term reversal.
# - **REV21:** Monthly short-term reversal.
#
# A higher factor value indicates weaker historical performance and therefore a stronger reversal signal.
#
# Both specifications will be evaluated using predictive power, transaction costs, portfolio turnover, and out-of-sample robustness before selecting the final lookback window.

# %%
# ============================================================
# Short-Term Reversal (REV5 & REV21) Factor Construction
# ============================================================

import numpy as np
import pandas as pd

# 1. Parameter settings
LOOKBACK_WINDOWS = [5, 21]

# 2. Prepare daily stock data
daily["date"] = pd.to_datetime(daily["date"])

daily["adj_close"] = pd.to_numeric(
    daily["adj_close"], errors="coerce"
)

daily = daily.sort_values(
    ["ticker", "date"]
).reset_index(drop=True)

assert not daily[["date", "ticker"]].isna().any().any()
assert not daily.duplicated(["ticker", "date"]).any()

# 3. Construct trading session identifiers
trading_dates = pd.DatetimeIndex(
    daily["date"].unique()
).sort_values()

daily["session_id"] = trading_dates.get_indexer(
    daily["date"]
).astype("int32")

# 4. Define short-term reversal function
def calculate_short_term_reversal(data, lookback):

    grouped = data.groupby("ticker", sort=False)

    lagged_price = grouped["adj_close"].shift(lookback)

    lagged_session = grouped["session_id"].shift(lookback)

    reversal = 1 - data["adj_close"] / lagged_price

    valid = (
        (data["adj_close"] > 0)
        & (lagged_price > 0)
        & np.isfinite(data["adj_close"])
        & np.isfinite(lagged_price)
        & np.isfinite(reversal)
        & (
            data["session_id"] - lagged_session
            == lookback
        )
    )

    return reversal.where(valid)

# 5. Construct REV5 and REV21
for L in LOOKBACK_WINDOWS:

    daily[f"REV{L}"] = calculate_short_term_reversal(
        daily, lookback=L
    )

# %% [markdown]
# ## Unified Momentum and Reversal (UMR)
#
# ### Economic Intuition
#
# The Unified Momentum and Reversal factor integrates momentum
# and reversal effects by conditioning historical returns on
# relative risk conditions.
#
# Returns observed under relatively low-risk conditions are
# assigned positive weights to capture momentum, while returns
# observed under relatively high-risk conditions are assigned
# negative weights to capture reversal.
#
# ### Mathematical Definition
#
# The daily risk proxy is defined as the logarithmic intraday
# price range:
#
# $$
# Risk_{i,t}
# =
# \ln\left(\frac{High_{i,t}}{Low_{i,t}}\right)
# $$
#
# The historical risk benchmark is calculated using the
# previous 10 trading days:
#
# $$
# \overline{Risk}_{i,t}
# =
# \frac{1}{10}
# \sum_{k=1}^{10}Risk_{i,t-k}
# $$
#
# The bounded relative risk weight is defined as:
#
# $$
# w_{i,t}
# =
# \frac{
# \overline{Risk}_{i,t}-Risk_{i,t}
# }{
# \overline{Risk}_{i,t}+Risk_{i,t}
# }
# $$
#
# When both risk measures are zero, the weight is set to zero.
#
# The weight satisfies:
#
# $$
# -1 \leq w_{i,t} \leq 1
# $$
#
# Daily market-adjusted returns are defined as:
#
# $$
# ER_{i,t}=r_{i,t}-r_{m,t}
# $$
#
# The final UMR factor is constructed by aggregating
# risk-conditioned returns over 20 trading days:
#
# $$
# UMR_{i,t}
# =
# \sum_{k=0}^{19}
# w_{i,t-k}ER_{i,t-k}
# $$
#
# ### Mathematical Properties
#
# - Boundedness: Risk weights are restricted to [-1, 1].
# - Scale invariance: Proportional changes in both risk
#   measures do not affect the risk weight.
# - Sign preservation: Low-risk conditions generate positive
#   weights, while high-risk conditions generate negative weights.
# - Saturation: Extreme risk conditions cannot generate
#   arbitrarily large risk weights.
#
# ### Parameter Settings
#
# | Parameter | Specification |
# |:---|:---|
# | Risk Proxy | Logarithmic High-Low Range |
# | Historical Risk Window | 10 Trading Days |
# | Aggregation Window | 20 Trading Days |
# | Risk Weight | Bounded Relative Risk Difference |
# | Weight Range | [-1, 1] |
# | Market Proxy | Equal-Weighted Market Return |
# | Winsorization | Daily Cross-Sectional 1%-99% |
# | Expected Direction | Positive, Subject to Validation |

# %%
# ============================================================
# Unified Momentum and Reversal (UMR)
# Bounded Relative Risk Weight
# ============================================================

import numpy as np
import pandas as pd
from pathlib import Path
from IPython.display import display

# ============================================================
# 1. Parameter Settings
# ============================================================

RISK_WINDOW = 10
UMR_WINDOW = 20
MIN_MARKET_STOCKS = 100

DATA_PATH = STOCK_PATH

# ============================================================
# 2. Load Required Stock Data
# ============================================================

umr_daily = pd.read_parquet(
    DATA_PATH,
    columns=[
        "date",
        "ticker",
        "high",
        "low",
        "adj_close"
    ]
)

umr_daily["date"] = pd.to_datetime(
    umr_daily["date"]
)

umr_daily = umr_daily.sort_values(
    ["ticker", "date"]
).reset_index(drop=True)

# Validate primary keys

assert not umr_daily[
    ["date", "ticker"]
].isna().any().any()

assert not umr_daily.duplicated(
    ["ticker", "date"]
).any()

# Validate price observations

for col in ["high", "low", "adj_close"]:

    values = pd.to_numeric(
        umr_daily[col],
        errors="coerce"
    )

    umr_daily[col] = values.where(
        np.isfinite(values) & (values > 0)
    )

# ============================================================
# 3. Construct Trading Session Identifiers
# ============================================================

trading_dates = pd.DatetimeIndex(
    umr_daily["date"].unique()
).sort_values()

umr_daily["session_id"] = (
    trading_dates.get_indexer(
        umr_daily["date"]
    ).astype("int32")
)

grouped = umr_daily.groupby(
    "ticker",
    sort=False
)

# ============================================================
# 4. Calculate Daily Adjusted Returns
# ============================================================

previous_price = grouped["adj_close"].shift(1)

previous_session = grouped["session_id"].shift(1)

daily_return = (
    umr_daily["adj_close"] / previous_price - 1
)

valid_return = (
    np.isfinite(daily_return)
    & (daily_return > -1)
    & (
        umr_daily["session_id"] - previous_session
        == 1
    )
)

umr_daily["daily_return"] = (
    daily_return.where(valid_return)
)

# ============================================================
# 5. Construct Equal-Weighted Market Return
# ============================================================

market_stats = (
    umr_daily.groupby("date")["daily_return"]
    .agg(["mean", "count"])
)

market_return = market_stats["mean"].where(
    market_stats["count"] >= MIN_MARKET_STOCKS
)

umr_daily["market_return"] = (
    umr_daily["date"].map(market_return)
)

# ============================================================
# 6. Calculate Market-Adjusted Returns
# ============================================================

umr_daily["excess_return"] = (
    umr_daily["daily_return"]
    - umr_daily["market_return"]
)

# ============================================================
# 7. Construct Daily Risk Proxy
# ============================================================

valid_range = (
    (umr_daily["high"] > 0)
    & (umr_daily["low"] > 0)
    & (umr_daily["high"] >= umr_daily["low"])
)

daily_risk = np.log(
    umr_daily["high"] / umr_daily["low"]
)

umr_daily["daily_risk"] = daily_risk.where(
    valid_range & np.isfinite(daily_risk)
)

# ============================================================
# 8. Calculate Historical Risk Benchmark
# ============================================================

# Exclude the current trading day

umr_daily["historical_risk"] = (
    umr_daily.groupby(
        "ticker",
        sort=False
    )["daily_risk"]
    .transform(
        lambda x: x.shift(1).rolling(
            window=RISK_WINDOW,
            min_periods=RISK_WINDOW
        ).mean()
    )
)

# Validate trading session continuity

risk_lag_session = (
    umr_daily.groupby(
        "ticker",
        sort=False
    )["session_id"]
    .shift(RISK_WINDOW)
)

umr_daily["historical_risk"] = (
    umr_daily["historical_risk"].where(
        umr_daily["session_id"] - risk_lag_session
        == RISK_WINDOW
    )
)

# ============================================================
# 9. Construct Bounded Relative Risk Weight
# ============================================================

risk = umr_daily["daily_risk"]

historical_risk = umr_daily["historical_risk"]

denominator = historical_risk + risk

valid_risk = (
    np.isfinite(risk)
    & np.isfinite(historical_risk)
    & (risk >= 0)
    & (historical_risk >= 0)
)

umr_daily["risk_weight"] = (
    (historical_risk - risk)
    / denominator.where(denominator > 0)
).where(valid_risk)

# Handle zero-risk observations

umr_daily.loc[
    valid_risk & (denominator == 0),
    "risk_weight"
] = 0.0

# Validate theoretical bounds

valid_weights = umr_daily["risk_weight"].dropna()

assert valid_weights.between(
    -1 - 1e-10,
    1 + 1e-10
).all()

# Positive weight: Momentum
# Negative weight: Reversal

# ============================================================
# 10. Calculate Daily UMR Contribution
# ============================================================

contribution = (
    umr_daily["risk_weight"]
    * umr_daily["excess_return"]
)

umr_daily["UMR_daily"] = contribution.where(
    np.isfinite(contribution)
)

# ============================================================
# 11. Aggregate UMR Over 20 Trading Days
# ============================================================

umr_daily["UMR"] = (
    umr_daily.groupby(
        "ticker",
        sort=False
    )["UMR_daily"]
    .transform(
        lambda x: x.rolling(
            window=UMR_WINDOW,
            min_periods=UMR_WINDOW
        ).sum()
    )
)

# Validate aggregation window continuity

umr_lag_session = (
    umr_daily.groupby(
        "ticker",
        sort=False
    )["session_id"]
    .shift(UMR_WINDOW - 1)
)

valid_umr = (
    np.isfinite(umr_daily["UMR"])
    & (
        umr_daily["session_id"] - umr_lag_session
        == UMR_WINDOW - 1
    )
)

umr_daily["UMR"] = (
    umr_daily["UMR"].where(valid_umr)
)

# ============================================================
# 12. Generate Standardized Factor Output
# ============================================================

umr = umr_daily[
    ["date", "ticker", "UMR"]
].rename(
    columns={"UMR": "value"}
).reset_index(drop=True)

assert len(umr) == len(umr_daily)

assert not umr.duplicated(
    ["date", "ticker"]
).any()

assert not np.isinf(umr["value"]).any()

# ============================================================
# 13. Construction Summary
# ============================================================

print("=" * 60)
print("UMR FACTOR CONSTRUCTION COMPLETED")
print("=" * 60)

print(f"Total observations: {len(umr):,}")

print(
    f"Number of tickers: "
    f"{umr['ticker'].nunique():,}"
)

print(
    f"Valid UMR observations: "
    f"{umr['value'].count():,}"
)

print(
    f"UMR coverage: "
    f"{umr['value'].notna().mean():.2%}"
)

print(f"Start date: {umr['date'].min()}")
print(f"End date: {umr['date'].max()}")

print("\nRISK WEIGHT STATISTICS")

display(
    umr_daily["risk_weight"].describe()
)

print("\nUMR DESCRIPTIVE STATISTICS")

display(
    umr["value"].describe(
        percentiles=[
            0.001, 0.01, 0.05,
            0.25, 0.50, 0.75,
            0.95, 0.99, 0.999
        ]
    )
)

print(
    f"UMR Skewness: "
    f"{umr['value'].skew():.6f}"
)

print(
    f"UMR Excess Kurtosis: "
    f"{umr['value'].kurt():.6f}"
)

# ============================================================
# 14. Display Final Factor
# ============================================================

display(umr)

# %% [markdown]
# ## Volatility Ratio Factor (VR)
#
# ### Economic Intuition
#
# Financial market volatility exhibits persistence and clustering:
# periods of high volatility tend to be followed by periods of high
# volatility, while periods of low volatility tend to be followed by
# relatively stable market conditions.
#
# The Volatility Ratio factor captures changes in a stock's risk
# environment by comparing its short-term realized volatility with
# its long-term historical volatility.
#
# Unlike conventional momentum and short-term reversal, this factor
# focuses on changes in risk conditions rather than the direction
# or magnitude of historical returns.
#
# ### Mathematical Definition
#
# Daily stock returns are calculated using adjusted closing prices:
#
# $$
# r_{i,t} =
# \frac{P_{i,t}}{P_{i,t-1}}-1
# $$
#
# Annualized realized volatility over a window of $L$ trading days
# is defined as:
#
# $$
# \sigma_{i,t}^{(L)}
# =
# \sqrt{252}
# \cdot
# \operatorname{Std}
# \left(
# r_{i,t-L+1},\ldots,r_{i,t}
# \right)
# $$
#
# The Volatility Ratio factor is defined as:
#
# $$
# VR_{i,t}
# =
# \frac{\sigma_{i,t}^{(20)}}
# {\sigma_{i,t}^{(120)}}
# $$
#
# Since both volatility estimates use the same annualization factor,
# the annualization terms cancel out:
#
# $$
# VR_{i,t}
# =
# \frac{
# \operatorname{Std}(r_{i,t-19},\ldots,r_{i,t})
# }{
# \operatorname{Std}(r_{i,t-119},\ldots,r_{i,t})
# }
# $$
#
# ### Factor Interpretation
#
# | Factor Value | Market Condition | Interpretation |
# |:---|:---|:---|
# | $VR > 1$ | Volatility Expansion | Recent volatility exceeds its historical benchmark. |
# | $VR = 1$ | Stable Volatility | Short-term and long-term volatility are equal. |
# | $VR < 1$ | Volatility Contraction | Recent volatility is below its historical benchmark. |
#
# A higher factor value indicates an increase in recent volatility
# relative to the stock's longer-term historical risk level.
#
# ### Baseline Parameters
#
# | Parameter | Value |
# |:---|:---|
# | Short-Term Window | 20 trading days |
# | Long-Term Window | 120 trading days |
# | Annualization Factor | 252 trading days |
# | Volatility Estimator | Sample Standard Deviation |
# | Skip Window | None |
# | Minimum Observations | Full estimation window |
# | Price Source | Adjusted Closing Price |

# %%
# ============================================================
# Volatility Ratio (VR) Factor Construction
# ============================================================

import numpy as np
import pandas as pd

# 1. Parameter settings
SHORT_WINDOW = 20
LONG_WINDOW = 120
ANNUALIZATION = 252

# 2. Prepare daily stock data
daily["date"] = pd.to_datetime(daily["date"])

daily["adj_close"] = pd.to_numeric(
    daily["adj_close"], errors="coerce"
)

daily = daily.sort_values(
    ["ticker", "date"]
).reset_index(drop=True)

assert not daily[["date", "ticker"]].isna().any().any()
assert not daily.duplicated(["ticker", "date"]).any()

# 3. Construct trading session identifiers
trading_dates = pd.DatetimeIndex(
    daily["date"].unique()
).sort_values()

daily["session_id"] = trading_dates.get_indexer(
    daily["date"]
).astype("int32")

# 4. Calculate daily stock returns
grouped = daily.groupby("ticker", sort=False)

previous_price = grouped["adj_close"].shift(1)

previous_session = grouped["session_id"].shift(1)

daily_return = daily["adj_close"] / previous_price - 1

valid_return = (
    (daily["adj_close"] > 0)
    & (previous_price > 0)
    & np.isfinite(daily["adj_close"])
    & np.isfinite(previous_price)
    & np.isfinite(daily_return)
    & (daily["session_id"] - previous_session == 1)
)

daily["daily_return"] = daily_return.where(valid_return)

# 5. Calculate short-term realized volatility
daily["VOL20"] = (
    daily.groupby("ticker", sort=False)["daily_return"]
    .rolling(
        window=SHORT_WINDOW,
        min_periods=SHORT_WINDOW
    )
    .std(ddof=1)
    .reset_index(level=0, drop=True)
    .reindex(daily.index)
    * np.sqrt(ANNUALIZATION)
)

# 6. Calculate long-term realized volatility
daily["VOL120"] = (
    daily.groupby("ticker", sort=False)["daily_return"]
    .rolling(
        window=LONG_WINDOW,
        min_periods=LONG_WINDOW
    )
    .std(ddof=1)
    .reset_index(level=0, drop=True)
    .reindex(daily.index)
    * np.sqrt(ANNUALIZATION)
)

# 7. Construct volatility ratio
volatility_ratio = daily["VOL20"] / daily["VOL120"]

valid = (
    np.isfinite(daily["VOL20"])
    & np.isfinite(daily["VOL120"])
    & (daily["VOL20"] >= 0)
    & (daily["VOL120"] > 0)
    & np.isfinite(volatility_ratio)
)

daily["VR"] = volatility_ratio.where(valid)

# %%
# ============================================================
# Assemble the existing factor panel (added during conversion)
# ============================================================
# Use the full daily stock key universe and retain missing signals.
factor_panel = daily[["date", "ticker", "REV5", "REV21", "VR"]].copy()
for name, path in EXISTING_FACTOR_FILES.items():
    existing = pd.read_parquet(path, columns=["date", "ticker", "value"])
    existing["date"] = pd.to_datetime(existing["date"])
    existing["ticker"] = existing["ticker"].astype("string")
    assert not existing[["date", "ticker"]].isna().any().any(), name
    assert not existing.duplicated(["date", "ticker"]).any(), name
    factor_panel = factor_panel.merge(
        existing.rename(columns={"value": name}),
        on=["date", "ticker"], how="left", validate="one_to_one"
    )
    del existing
assert len(factor_panel) == len(daily)
# Align identifier dtype across the two independent stock reads.
umr["ticker"] = umr["ticker"].astype("string")


# %%
# ============================================================
# Factor-Level Outlier Treatment
# Hard Filtering + Cross-Sectional Winsorization
# Updated: UMR replaces RAM
# ============================================================

import numpy as np
import pandas as pd
from IPython.display import display

# ============================================================
# 1. Parameter Settings
# ============================================================

FACTOR_COLS = [
    "SIZE", "VALUE", "MOM",
    "REV5", "REV21", "UMR", "VR"
]

LOWER_QUANTILE = 0.01
UPPER_QUANTILE = 0.99

MIN_CROSS_SECTION = 100

VR_UPPER_BOUND = np.sqrt(119 / 19)

# ============================================================
# 2. Integrate UMR into the Existing Factor Panel
# ============================================================

# Preserve the original factor panel
base_panel = factor_panel.drop(
    columns=["RAM", "UMR"],
    errors="ignore"
)

base_panel["date"] = pd.to_datetime(
    base_panel["date"]
)

# Use the raw UMR factor constructed previously
umr_factor = umr[
    ["date", "ticker", "value"]
].rename(
    columns={"value": "UMR"}
).copy()

umr_factor["date"] = pd.to_datetime(
    umr_factor["date"]
)

assert not umr_factor[["date", "ticker"]].isna().any().any()

assert not umr_factor.duplicated(
    ["date", "ticker"]
).any()

# Merge UMR with existing factors
updated_factor_panel = base_panel.merge(
    umr_factor,
    on=["date", "ticker"],
    how="left",
    validate="one_to_one"
)

assert len(updated_factor_panel) == len(factor_panel)

updated_factor_panel = updated_factor_panel[
    ["date", "ticker"] + FACTOR_COLS
]

print("Updated Factor Panel:")
print("Shape:", updated_factor_panel.shape)
print("Factors:", FACTOR_COLS)
print(
    f"Raw UMR coverage: "
    f"{updated_factor_panel['UMR'].notna().mean():.2%}"
)

display(updated_factor_panel.head(10))

del base_panel, umr_factor

# ============================================================
# 3. Preserve Original Factor Data
# ============================================================

clean_factors = updated_factor_panel.copy()

assert not clean_factors[
    ["date", "ticker"]
].isna().any().any()

assert not clean_factors.duplicated(
    ["date", "ticker"]
).any()

# Record infinite values before replacing them

infinite_counts = {}

for factor in FACTOR_COLS:

    clean_factors[factor] = pd.to_numeric(
        clean_factors[factor],
        errors="coerce"
    )

    infinite_counts[factor] = int(
        np.isinf(clean_factors[factor]).sum()
    )

    clean_factors[factor] = (
        clean_factors[factor]
        .replace([np.inf, -np.inf], np.nan)
    )

# ============================================================
# 4. Define Factor-Specific Hard Filters
# ============================================================

invalid_rules = {

    # Positive market capitalization
    "SIZE": (
        clean_factors["SIZE"] <= 0
    ),

    # Positive book-to-market ratio
    "VALUE": (
        clean_factors["VALUE"] <= 0
    ),

    # Mathematical bound + extreme return screening
    "MOM": (
        (clean_factors["MOM"] <= -1)
        | (clean_factors["MOM"] > 100)
    ),

    # Weekly short-term reversal
    "REV5": (
        (clean_factors["REV5"] >= 1)
        | (clean_factors["REV5"] < -5)
    ),

    # Monthly short-term reversal
    "REV21": (
        (clean_factors["REV21"] >= 1)
        | (clean_factors["REV21"] < -10)
    ),

    # UMR has no fixed theoretical bounds.
    # Infinite values have already been removed.
    # No arbitrary magnitude threshold is imposed.
    "UMR": (
        ~np.isfinite(clean_factors["UMR"])
    ),

    # Theoretical bounds for nested volatility windows
    "VR": (
        (clean_factors["VR"] < 0)
        | (
            clean_factors["VR"]
            > VR_UPPER_BOUND + 1e-6
        )
    )
}

# ============================================================
# 5. Apply Hard Filtering
# ============================================================

for factor in FACTOR_COLS:

    clean_factors[f"{factor}_FILTERED"] = (
        clean_factors[factor]
        .mask(invalid_rules[factor])
    )

# ============================================================
# 6. Cross-Sectional Winsorization Function
# ============================================================

def winsorize_cross_section(
    values,
    dates,
    lower=0.01,
    upper=0.99,
    min_obs=100
):

    grouped = values.groupby(dates)

    lower_bound = grouped.transform(
        "quantile", q=lower
    )

    upper_bound = grouped.transform(
        "quantile", q=upper
    )

    sample_size = grouped.transform("count")

    winsorized = values.clip(
        lower=lower_bound,
        upper=upper_bound
    )

    # Preserve original values when the daily
    # cross-sectional sample is too small

    return winsorized.where(
        sample_size >= min_obs,
        values
    )

# ============================================================
# 7. Apply Daily Cross-Sectional Winsorization
# ============================================================

for factor in FACTOR_COLS:

    clean_factors[f"{factor}_WIN"] = (
        winsorize_cross_section(
            values=clean_factors[f"{factor}_FILTERED"],
            dates=clean_factors["date"],
            lower=LOWER_QUANTILE,
            upper=UPPER_QUANTILE,
            min_obs=MIN_CROSS_SECTION
        )
    )

    print(f"{factor}: Outlier treatment completed.")

# ============================================================
# 8. Compare Before and After Treatment
# ============================================================

summary = []

for factor in FACTOR_COLS:

    raw = clean_factors[factor]
    filtered = clean_factors[f"{factor}_FILTERED"]
    winsorized = clean_factors[f"{factor}_WIN"]

    removed = raw.notna() & filtered.isna()

    modified = (
        filtered.notna()
        & winsorized.notna()
        & filtered.ne(winsorized)
    )

    summary.append({

        "Factor": factor,

        "Total Observations": len(raw),

        "Raw Count": raw.count(),

        "Infinite Values": infinite_counts[factor],

        "Filtered Count": filtered.count(),

        "Removed Observations": removed.sum(),

        "Removed (%)": (
            removed.sum()
            / max(raw.count(), 1) * 100
        ),

        "Winsorized Observations": modified.sum(),

        "Winsorized (%)": (
            modified.sum()
            / max(filtered.count(), 1) * 100
        ),

        "Raw Min": raw.min(),

        "Filtered Min": filtered.min(),

        "Winsorized Min": winsorized.min(),

        "Raw Max": raw.max(),

        "Filtered Max": filtered.max(),

        "Winsorized Max": winsorized.max(),

        "Raw Std": raw.std(),

        "Winsorized Std": winsorized.std()

    })

cleaning_summary = pd.DataFrame(
    summary
).set_index("Factor")

print("=" * 60)
print("FACTOR OUTLIER TREATMENT SUMMARY")
print("=" * 60)

display(cleaning_summary.round(6))

# ============================================================
# 9. Construct Final Factor Panel
# ============================================================

final_factors = clean_factors[
    ["date", "ticker"]
].copy()

for factor in FACTOR_COLS:

    final_factors[factor] = (
        clean_factors[f"{factor}_WIN"]
    )

final_factors = final_factors.sort_values(
    ["ticker", "date"]
).reset_index(drop=True)

assert len(final_factors) == len(factor_panel)

assert not final_factors.duplicated(
    ["date", "ticker"]
).any()

assert not np.isinf(
    final_factors[FACTOR_COLS]
).any().any()

# ============================================================
# 10. Final Descriptive Statistics
# ============================================================

print("\nFINAL FACTOR DESCRIPTIVE STATISTICS")

display(
    final_factors[FACTOR_COLS]
    .describe(
        percentiles=[
            0.001, 0.01, 0.05,
            0.25, 0.50, 0.75,
            0.95, 0.99, 0.999
        ]
    ).T.round(6)
)

# ============================================================
# 11. Final Factor Coverage
# ============================================================

coverage = pd.DataFrame({

    "Total Observations": len(final_factors),

    "Valid Observations":
        final_factors[FACTOR_COLS].count(),

    "Missing Observations":
        final_factors[FACTOR_COLS].isna().sum(),

    "Coverage (%)":
        final_factors[FACTOR_COLS].notna().mean() * 100

})

print("\nFINAL FACTOR COVERAGE")

display(coverage.round(4))

# ============================================================
# 12. Display Sample Observations
# ============================================================

print("\nFINAL FACTOR SAMPLE")

display(final_factors.head(20))

print("\nCOMPLETE FACTOR OBSERVATIONS")

display(
    final_factors.dropna(
        subset=FACTOR_COLS
    ).head(20)
)

# ============================================================
# 13. Completion Message
# ============================================================

print("\n" + "=" * 60)
print("Factor-level outlier treatment completed.")
print("UMR has replaced RAM.")
print("Original factor_panel has been preserved.")
print(f"Final factor panel shape: {final_factors.shape}")
print("=" * 60)

# %%
# ============================================================
# Export Processed Daily Factors
# Standardized Format: date, ticker, value
# Updated: UMR replaces RAM
# ============================================================

import numpy as np
import pandas as pd
from pathlib import Path
from IPython.display import display

# 1. Output directory

OUTPUT_DIR = PROJECT_ROOT / "data" / "factors" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Factor names and output filenames

factor_files = {
    "SIZE": "daily_size.parquet",
    "VALUE": "daily_value.parquet",
    "MOM": "daily_momentum.parquet",
    "REV5": "daily_reversal_5.parquet",
    "REV21": "daily_reversal_21.parquet",
    "UMR": "daily_unified_momentum_reversal.parquet",
    "VR": "daily_volatility_ratio.parquet"
}

# 3. Validate factor panel before exporting

required_cols = [
    "date", "ticker"
] + list(factor_files.keys())

missing_cols = [
    col for col in required_cols
    if col not in final_factors.columns
]

if missing_cols:
    raise ValueError(
        f"Missing required columns: {missing_cols}"
    )

export_panel = final_factors[
    required_cols
].copy()

export_panel["date"] = pd.to_datetime(
    export_panel["date"]
)

export_panel["ticker"] = (
    export_panel["ticker"].astype("string")
)

assert not export_panel[
    ["date", "ticker"]
].isna().any().any()

assert not export_panel.duplicated(
    ["date", "ticker"]
).any()

for factor in factor_files:

    export_panel[factor] = (
        export_panel[factor].astype("float64")
    )

    if np.isinf(export_panel[factor]).any():
        raise ValueError(
            f"{factor} contains infinite values."
        )

# 4. Sort factor panel

export_panel = export_panel.sort_values(
    ["ticker", "date"]
).reset_index(drop=True)

print("=" * 60)
print("FACTOR EXPORT OVERVIEW")
print("=" * 60)

print(f"Total observations: {len(export_panel):,}")
print(f"Number of tickers: {export_panel['ticker'].nunique():,}")
print(f"Start date: {export_panel['date'].min()}")
print(f"End date: {export_panel['date'].max()}")
print(f"Number of factor signals: {len(factor_files)}")

# 5. Export individual factors

summary = []

for factor, filename in factor_files.items():

    output = export_panel[
        ["date", "ticker", factor]
    ].rename(
        columns={factor: "value"}
    ).copy()

    # Standardize data types

    output["date"] = pd.to_datetime(
        output["date"]
    )

    output["value"] = output["value"].astype(
        "float64"
    )

    # Validate output format

    assert output.columns.tolist() == [
        "date", "ticker", "value"
    ]

    assert len(output) == len(final_factors)

    # Save parquet file

    output_path = OUTPUT_DIR / filename

    output.to_parquet(
        output_path,
        index=False,
        compression="zstd"
    )

    # Record summary

    summary.append({

        "Factor": factor,

        "Total Rows": len(output),

        "Valid Values": output["value"].count(),

        "Missing Values": output["value"].isna().sum(),

        "Coverage (%)": (
            output["value"].notna().mean() * 100
        ),

        "Mean": output["value"].mean(),

        "Std": output["value"].std(),

        "Min": output["value"].min(),

        "Median": output["value"].median(),

        "Max": output["value"].max(),

        "File Size (MB)": (
            output_path.stat().st_size / 1e6
        )

    })

    # Display factor output

    print(f"\n========== {factor} ==========")
    print(f"Saved to: {output_path}")
    print(f"Shape: {output.shape}")

    display(output)

    del output

# 6. Export summary

print("\n" + "=" * 60)
print("EXPORT SUMMARY")
print("=" * 60)

export_summary = pd.DataFrame(
    summary
).set_index("Factor")

display(export_summary.round(6))

# Save summary table

export_summary.to_csv(
    OUTPUT_DIR / "factor_export_summary.csv"
)

# 7. Completion message

print("\n" + "=" * 60)
print("All factor files saved successfully.")
print("UMR has replaced RAM.")
print(f"Output directory: {OUTPUT_DIR}")
print("=" * 60)

# %%
# ============================================================
# Factor Distribution Analysis
# Six Factor Categories / Seven Candidate Signals
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

FACTOR_COLS = [
    "SIZE", "VALUE", "MOM",
    "REV5", "REV21", "UMR", "VR"
]

FACTOR_NAMES = {
    "SIZE": "Size",
    "VALUE": "Value",
    "MOM": "Momentum",
    "REV5": "5-Day Reversal",
    "REV21": "21-Day Reversal",
    "UMR": "Unified Momentum and Reversal",
    "VR": "Volatility Ratio"
}

fig, axes = plt.subplots(
    len(FACTOR_COLS), 2,
    figsize=(18, 25)
)

for i, factor in enumerate(FACTOR_COLS):

    values = final_factors[factor].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if values.empty:
        continue

    # Log transformation for SIZE visualization only

    if factor == "SIZE":
        values = np.log10(values[values > 0])
        xlabel = "Log10 Market Capitalization"
    else:
        xlabel = "Factor Value"

    # Central 98% range

    lower = values.quantile(0.01)
    upper = values.quantile(0.99)

    central = values[
        values.between(lower, upper)
    ]

    # Left: Full distribution

    axes[i, 0].hist(
        values,
        bins=100,
        density=True,
        color="steelblue",
        alpha=0.8,
        edgecolor="none"
    )

    axes[i, 0].axvline(
        values.median(),
        color="red",
        linestyle="--",
        label=f"Median: {values.median():.4f}"
    )

    axes[i, 0].set_title(
        f"{FACTOR_NAMES[factor]} — Full Distribution"
    )

    # Right: Central 98% distribution

    axes[i, 1].hist(
        central,
        bins=100,
        density=True,
        color="seagreen",
        alpha=0.8,
        edgecolor="none"
    )

    axes[i, 1].axvline(
        values.median(),
        color="red",
        linestyle="--",
        label=f"Median: {values.median():.4f}"
    )

    axes[i, 1].set_title(
        f"{FACTOR_NAMES[factor]} — Central 98%"
    )

    # Reference lines

    if factor in ["MOM", "REV5", "REV21", "UMR"]:

        for ax in axes[i]:
            ax.axvline(
                0, color="black",
                linestyle=":", alpha=0.7
            )

    elif factor == "VR":

        for ax in axes[i]:
            ax.axvline(
                1, color="black",
                linestyle=":", alpha=0.7
            )

    for ax in axes[i]:

        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.2)

plt.suptitle(
    "Processed Daily Factor Distributions",
    fontsize=22,
    fontweight="bold",
    y=1.005
)

plt.tight_layout()
plt.show()

