from pathlib import Path
from src.portfolio_backtest_runner import load_strategy_data
from src.backtest import run_portfolio_backtest
import pandas as pd

# Benchmark: QQQ holdout donemi performansi
qqq_path = Path('data/market_data/benchmarks/QQQ.csv')
qqq_df = pd.read_csv(qqq_path, index_col=0, parse_dates=True)
qqq_holdout = qqq_df[qqq_df.index >= '2025-11-27']
if not qqq_holdout.empty:
    qqq_start = qqq_holdout['Close'].iloc[0]
    qqq_end = qqq_holdout['Close'].iloc[-1]
    qqq_ret = (qqq_end / qqq_start - 1) * 100
    print(f'QQQ holdout donemi: {qqq_holdout.index[0].date()} -> {qqq_holdout.index[-1].date()}')
    print(f'QQQ getiri: {qqq_ret:+.2f}%')
    print()

# SPY benchmark
spy_path = Path('data/market_data/benchmarks/SPY.csv')
spy_df = pd.read_csv(spy_path, index_col=0, parse_dates=True)
spy_holdout = spy_df[spy_df.index >= '2025-11-27']
if not spy_holdout.empty:
    spy_start = spy_holdout['Close'].iloc[0]
    spy_end = spy_holdout['Close'].iloc[-1]
    spy_ret = (spy_end / spy_start - 1) * 100
    print(f'SPY getiri: {spy_ret:+.2f}%')
    print()

# Strateji holdout sonucu (zaten biliyoruz)
print(f'Strateji getiri: -10.35%')
print(f'Strateji win rate: 16.7%')
print()
print('--- SONUC ---')
if not qqq_holdout.empty:
    print(f'Strateji QQQ ye gore: {-10.35 - qqq_ret:+.2f}% excess return')

