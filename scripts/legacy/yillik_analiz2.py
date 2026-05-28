from src.portfolio_backtest_runner import load_strategy_data
from src.backtest import run_portfolio_backtest
from pathlib import Path
import pandas as pd

data = load_strategy_data(
    ticker_file='data/tickers_nasdaq100.txt',
    breakout_lookback=10,
    volume_spike_multiplier=1.2
)

# QQQ benchmark
qqq_df = pd.read_csv(
    Path('data/market_data/benchmarks/QQQ.csv'),
    index_col=0, parse_dates=True
)

yillar = [
    ('2021-01-01', '2021-12-31'),
    ('2022-01-01', '2022-12-31'),
    ('2023-01-01', '2023-12-31'),
    ('2024-01-01', '2024-12-31'),
    ('2025-01-01', '2025-11-26'),
]

print(f'{"Yil":<12} | {"Trades":>6} | {"WinRate":>7} | {"CumRet":>7} | {"MaxDD":>7} | {"QQQ":>7} | {"Excess":>7}')
print('-' * 70)

for start, end in yillar:
    yil_data = {}
    for ticker, df in data.items():
        df2 = df.copy()
        df2.index = pd.to_datetime(df2.index)
        filtered = df2[(df2.index >= start) & (df2.index <= end)].copy()
        if len(filtered) >= 20:
            yil_data[ticker] = filtered

    if not yil_data:
        print(f'{start[:4]:<12} | veri yok')
        continue

    s = run_portfolio_backtest(
        data_by_ticker=yil_data,
        max_positions=5,
        holding_days=20,
        stop_loss=0.06,
        volume_spike_multiplier=1.2,
    )

    # QQQ ayni donem
    qqq_period = qqq_df[(qqq_df.index >= start) & (qqq_df.index <= end)]
    if len(qqq_period) >= 2:
        qqq_ret = (qqq_period['Close'].iloc[-1] / qqq_period['Close'].iloc[0] - 1) * 100
    else:
        qqq_ret = float('nan')

    excess = s.cumulative_return * 100 - qqq_ret
    label = start[:4] if start[:4] != '2025' else '2025 (Jan-Nov)'
    print(f'{label:<12} | {s.total_trades:>6} | {s.win_rate:>7.1%} | {s.cumulative_return*100:>+7.2f}% | {s.max_drawdown*100:>7.2f}% | {qqq_ret:>+7.2f}% | {excess:>+7.2f}%')

