# Scoring Dashboard Spec

## Purpose

This document defines the MVP dashboard direction for the benchmark-aware, explainable, factor-based stock scoring platform.

The dashboard is a read-only research classification interface. It helps inspect factor scores, benchmark context, data quality, and ticker-level explanations.

It is not investment advice. It does not create orders, connect to a broker, run execution, control paper/live trading, or interact with live gate systems.

Safety scope:

- No orders
- No broker connection
- No execution workflow
- No paper/live integration
- No live gate impact
- No performance guarantee

## Input Files

The MVP dashboard reads the existing scoring exports:

- `outputs/scoring/stock_scores_latest.csv`
- `outputs/scoring/stock_score_explanations_latest.json`
- `outputs/scoring/benchmark_context.json`
- `outputs/scoring/data_quality_report.json`

These files are generated outputs and should not be treated as source-of-truth code.

## Page Structure

The first dashboard version should use a simple read-only page structure:

1. Run Summary
2. Label Distribution
3. Benchmark Context
4. Data Quality
5. Stock Scores Table
6. Selected Ticker Detail

The first screen should show the run context before the user inspects individual tickers:

- Run date
- Universe display name
- Universe note
- Benchmark
- Ticker count
- Scored ticker count
- Read-only scope
- Label distribution
- Benchmark context status
- Data quality status

## Main Table Design

The main table should present `stock_scores_latest.csv` as an inspection table, not an action table.

Required columns:

- Rank
- Ticker
- Label
- Final Score
- Relative Momentum
- Trend Quality
- Risk / Volatility
- Liquidity
- Pullback / Extension
- Warning Count
- Data Quality Status

Useful filters:

- Label
- Data quality status
- Warning count
- Score range
- Rank range

Useful sorting:

- Rank
- Final Score
- Relative Momentum
- Trend Quality
- Risk / Volatility
- Liquidity

The table must not include action controls related to trading, orders, allocation, or execution.

## Ticker Detail View

The ticker detail view can be a side panel, drawer, or separate detail page.

Required sections:

### Header

- Ticker
- Label
- Rank
- Final score
- Data quality status
- Warning count

### Score Breakdown

- Relative Momentum Score
- Trend Quality Score
- Risk / Volatility Score
- Liquidity Score
- Pullback / Extension Score

### Explanation

- `human_readable_reason`
- `label_reason`

### Drivers

- Top positive drivers
- Top negative drivers
- Factor contributions

Driver names may preserve technical factor group names, but the UI should pair them with human-readable descriptions where possible.

### Data Quality

- Data warnings
- Missing data reason
- Missing factors

For `Insufficient Data`, the UI should not show positive or negative drivers. It should focus on missing data reason and missing factors.

### Benchmark Context

- Benchmark
- Latest benchmark date
- Context flags
- Context flag descriptions
- Benchmark momentum and volatility metrics

### Model Limitations

- Read-only research classification
- OHLCV plus benchmark context only
- Historical factor values do not prove future behavior
- Data quality and survivorship effects can affect scores

## Label Explanation UX

Labels are research classifications, not actions.

### Candidate

Candidate means the ticker is in the strongest bucket under the current factor model, rank rules, data quality rules, and liquidity checks.

Candidate count is intentionally selective. A small Candidate count should be explained as a design choice, not as a failure of the dashboard.

Suggested UI text:

> Candidate count is intentionally selective. Names outside Candidate may still have strong individual factors, but did not meet the combined rank, score, quality, and volatility conditions.

### Watchlist

Watchlist means the ticker has a mixed, constrained, or middle-profile factor view. Some factors may be strong while others limit the classification.

Possible Watchlist explanations:

- High-scoring watchlist profile
- Mixed factor profile
- High relative momentum with elevated volatility
- Data warning requires review

### Avoid

Avoid means the ticker has a weak factor profile, limiting risk/volatility profile, weak momentum/trend profile, low liquidity, or a quality warning in the current model.

Avoid should not be presented as an instruction. It is a model classification bucket.

### Insufficient Data

Insufficient Data means the dashboard cannot show a reliable score because required inputs are missing or incomplete.

For this label:

- Do not show positive drivers
- Do not show negative drivers
- Show missing data reason
- Show missing factors

### High Momentum And Elevated Volatility

This situation should be framed as a tradeoff.

Suggested UI text:

> This ticker has strong relative momentum, but its volatility score reduces classification confidence within the current factor model.

Avoid language that implies an action or opportunity.

## Benchmark Context Panel

The benchmark context panel should explain market context without creating an action signal.

Required fields:

- Benchmark
- Latest date
- 20-day momentum
- 60-day momentum
- 20-day realized volatility
- Context flags
- Context flag descriptions
- Data freshness status

Required framing:

> Benchmark context helps interpret scores; it does not create an action signal.

Example context flag descriptions:

- `BENCHMARK_CONTEXT_NORMAL`: Benchmark momentum and volatility do not trigger a caution flag in this read-only context model.
- `BENCHMARK_20D_MOMENTUM_NEGATIVE`: Benchmark 20-day momentum is below zero.
- `BENCHMARK_60D_MOMENTUM_NEGATIVE`: Benchmark 60-day momentum is below zero.
- `BENCHMARK_VOLATILITY_ELEVATED`: Benchmark 20-day realized volatility is elevated relative to the MVP threshold.
- `BENCHMARK_DATA_MISSING`: Benchmark OHLCV data is missing or incomplete.

## Data Quality Panel

The data quality panel should be visible on the main dashboard because the platform is data-dependent.

Required fields:

- Overall status
- Ticker count
- Scored ticker count
- Insufficient data count
- Stale ticker count
- Benchmark latest date
- Universe common latest date
- Insufficient tickers
- Stale tickers
- Missing factor by ticker

If the universe name is broader than the available data subset, the dashboard should show `universe_display_name` and `universe_note` clearly.

Example:

> Configured as sp500; scored tickers reflect the currently available local market-data subset, not the full index membership.

## Safe Language Guidelines

### Allowed

- Candidate
- Watchlist
- Avoid
- Insufficient Data
- classification
- factor score
- research view
- benchmark context
- data quality
- model limitation
- driver
- constraint

### Forbidden

- Buy
- Sell
- Recommendation
- Signal to enter
- Signal to exit
- Trade now
- Profit potential
- Guaranteed
- Edge confirmed
- Outperform expected
- Best stocks to buy
- Portfolio allocation
- Position sizing
- Order
- Execution

The dashboard must not look or read like an investment advice product.

## MVP Dashboard Scope

The MVP dashboard scope is intentionally narrow:

- Static/read-only file-based dashboard
- Reads the four scoring output files
- No backend required initially
- No trading integration
- No broker integration
- No paper/live integration
- No order or execution screen
- No threshold tuning UI

The goal is inspectability: scores, labels, explanations, benchmark context, and data quality.

## MVP+2 Ideas

Potential future improvements:

- Score history
- Label changes over time
- Watchlist changes
- Factor distributions
- Sector breakdown
- Model metadata panel
- Data freshness timeline
- Saved table filters
- More balanced human-readable reason text for low-score names
- Factor contribution visualization improvements

These are not required for the first dashboard MVP.

## Do Not Build Yet

Do not build the following in the MVP dashboard:

- Trading action buttons
- Broker connection
- Paper/live integration
- Order screen
- Execution screen
- Portfolio allocation
- Position sizing
- Threshold tuning UI
- Strategy tuning UI
- Performance or return promise panels
- Marketing-style top picks page
- Alerting language that implies an action

The dashboard should remain a read-only, explainable stock classification interface.
