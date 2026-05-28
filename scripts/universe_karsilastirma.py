from src.backtest import run_portfolio_backtest
from src.indicators import enrich_with_indicators
from pathlib import Path
import pandas as pd
import logging

logging.disable(logging.CRITICAL)

def load_from_dir(data_dir, breakout_lookback=10):
    data = {}
    for csv_path in Path(data_dir).glob('*.csv'):
        try:
            df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
            if len(df) < 100:
                continue
            df = enrich_with_indicators(df, breakout_lookback=breakout_lookback)
            data[csv_path.stem] = df
        except Exception:
            pass
    return data

print('Nasdaq100 yukleniyor...')
ndx_data = load_from_dir('data/market_data/nasdaq100')
print(f'Nasdaq100: {len(ndx_data)} ticker')

print('SP500 yukleniyor...')
sp5_data = load_from_dir('data/market_data/sp500')
print(f'SP500: {len(sp5_data)} ticker')

combined = {**ndx_data, **sp5_data}
print(f'Birlesik: {len(combined)} ticker')
print()

spy_df = pd.read_csv('data/market_data/benchmarks/SPY.csv', index_col=0, parse_dates=True)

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

universes = [
    ('Nasdaq100 (50)', ndx_data),
    ('SP500 (69)',     sp5_data),
    ('Birlesik (119)', combined),
]

print(f'{"Yil":<6} | {"Universe":<18} | {"Trades":>6} | {"WinRate":>7} | {"CumRet":>8} | {"MaxDD":>7} | {"SPY":>7} | {"Excess":>7}')
print('-' * 85)

for start, end in yillar:
    spy_p = spy_df[(spy_df.index >= start) & (spy_df.index <= end)]
    spy_ret = (spy_p['Close'].iloc[-1] / spy_p['Close'].iloc[0] - 1) * 100 if len(spy_p) >= 2 else 0

    for label, source_data in universes:
        yil_data = {}
        for ticker, df in source_data.items():
            df2 = df.copy()
            df2.index = pd.to_datetime(df2.index)
            filtered = df2[(df2.index >= start) & (df2.index <= end)].copy()
            if len(filtered) >= 20:
                yil_data[ticker] = filtered
        if not yil_data:
            print(f'{start[:4]:<6} | {label:<18} | veri yok')
            continue
        s = run_portfolio_backtest(
            data_by_ticker=yil_data,
            max_positions=5,
            holding_days=20,
            stop_loss=0.06,
            volume_spike_multiplier=1.2,
        )
        excess = s.cumulative_return * 100 - spy_ret
        win_marker = ' WIN' if excess > 0 else ''
        print(f'{start[:4]:<6} | {label:<18} | {s.total_trades:>6} | {s.win_rate:>7.1%} | {s.cumulative_return*100:>+8.2f}% | {s.max_drawdown*100:>7.2f}% | {spy_ret:>+7.2f}% | {excess:>+7.2f}%{win_marker}')
    print()
