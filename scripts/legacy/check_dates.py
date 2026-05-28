from src.portfolio_backtest_runner import load_strategy_data
import pandas as pd

data = load_strategy_data(
    ticker_file='data/tickers_nasdaq100.txt',
    breakout_lookback=10,
    volume_spike_multiplier=1.2
)

ticker = next(iter(data))
df = data[ticker].copy()
df.index = pd.to_datetime(df.index)
print(f'{ticker}: {df.index[0].date()} -> {df.index[-1].date()} ({len(df)} gun)')

