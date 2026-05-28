from src.portfolio_backtest_runner import load_strategy_data
from src.backtest import run_portfolio_backtest
from pathlib import Path
import pandas as pd

data = load_strategy_data(
    ticker_file='data/tickers_nasdaq100.txt',
    breakout_lookback=10,
    volume_spike_multiplier=1.2,
    period='10y'
)

qqq_df = pd.read_csv(
    Path('data/market_data/benchmarks/QQQ.csv'),
    index_col=0, parse_dates=True
)

yillar = [
    ('2017-01-01', '2017-12-31'),
    ('2018-01-01', '2018-12-31'),
    ('2019-01-01', '2019-12-31'),
    ('2020-01-01', '2020-12-31'),
    ('2021-01-01', '2021-12-31'),
    ('2022-01-01', '2022-12-31'),
    ('2023-01-01', '2023-12-31'),
    ('2024-01-01', '2024-12-31'),
]

# Trailing stop yuzdeleri backtest.py'de hardcoded 0.07
# Once kaynak kodu goster
import inspect
from src import backtest as bt
lines = inspect.getsource(bt._generate_trades_for_ticker)
for i, line in enumerate(lines.split('\n')):
    if 'trailing' in line.lower() or '0.07' in line:
        print(f'{i:3}: {line}')

