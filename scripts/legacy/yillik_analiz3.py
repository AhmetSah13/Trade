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

print(f'Yuklenen ticker: {len(data)}')
ticker = next(iter(data))
df0 = data[ticker].copy()
df0.index = pd.to_datetime(df0.index)
print(f'Tarih araligi: {df0.index[0].date()} -> {df0.index[-1].date()} ({len(df0)} gun)')
print()

qqq_df = pd.read_csv(
    Path('data/market_data/benchmarks/QQQ.csv'),
    index_col=0, parse_dates=True
)

yillar = [
    ('2015-01-01', '2015-12-31'),
    ('2016-01-01', '2016-12-31'),
    ('2017-01-01', '2017-12-31'),
    ('2018-01-01', '2018-12-31'),
    ('2019-01-01', '2019-12-31'),
    ('2020-01-01', '2020-12-31'),
    ('2021-01-01', '2021-12-31'),
    ('2022-01-01', '2022-12-31'),
    ('2023-01-01', '2023-12-31'),
    ('2024-01-01', '2024-12-31'),
    ('2025-01-01', '2025-11-26'),
]

print(f'{"Yil":<16} | {"Trades":>6} | {"WinRate":>7} | {"CumRet":>8} | {"MaxDD":>7} | {"QQQ":>7} | {"Excess":>7}')
print('-' * 78)

for start, end in yillar:
    yil_data = {}
    for ticker, df in data.items():
        df2 = df.copy()
        df2.index = pd.to_datetime(df2.index)
        filtered = df2[(df2.index >= start) & (df2.index <= end)].copy()
        if len(filtered) >= 20:
            yil_data[ticker] = filtered

    if not yil_data:
        print(f'{start[:4]:<16} | veri yok')
        continue

    s = run_portfolio_backtest(
        data_by_ticker=yil_data,
        max_positions=5,
        holding_days=20,
        stop_loss=0.06,
        volume_spike_multiplier=1.2,
    )

    qqq_p = qqq_df[(qqq_df.index >= start) & (qqq_df.index <= end)]
    qqq_ret = (qqq_p['Close'].iloc[-1] / qqq_p['Close'].iloc[0] - 1) * 100 if len(qqq_p) >= 2 else float('nan')
    excess = s.cumulative_return * 100 - qqq_ret
    label = start[:4] if start[:4] != '2025' else '2025 (Oca-Kas)'
    marker = ' <-- BEAR' if qqq_ret < -10 else (' <-- BULL' if qqq_ret > 25 else '')
    print(f'{label:<16} | {s.total_trades:>6} | {s.win_rate:>7.1%} | {s.cumulative_return*100:>+8.2f}% | {s.max_drawdown*100:>7.2f}% | {qqq_ret:>+7.2f}% | {excess:>+7.2f}%{marker}')

