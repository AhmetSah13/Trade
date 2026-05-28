from src.portfolio_backtest_runner import load_strategy_data
from src.backtest import run_portfolio_backtest
import pandas as pd
import tempfile, os

data = load_strategy_data(ticker_file='data/tickers_nasdaq100.txt', breakout_lookback=10, volume_spike_multiplier=1.2)

holdout_data = {}
for ticker, df in data.items():
    df2 = df.copy()
    df2.index = pd.to_datetime(df2.index)
    filtered = df2[df2.index >= '2025-11-27'].copy()
    if not filtered.empty:
        holdout_data[ticker] = filtered

tmp = tempfile.mktemp(suffix='.csv')
summary = run_portfolio_backtest(
    data_by_ticker=holdout_data,
    max_positions=5,
    holding_days=20,
    stop_loss=0.06,
    volume_spike_multiplier=1.2,
    trade_log_path=tmp,
)
print('Ozet:', summary)

if os.path.exists(tmp):
    trades = pd.read_csv(tmp)
    print('Kolonlar:', list(trades.columns))
    trades['return_pct'] = trades['return_pct'].astype(float)
    print('Toplam trade:', len(trades))
    print('Kazanan:', (trades['return_pct'] > 0).sum())
    print('Kaybeden:', (trades['return_pct'] < 0).sum())
    cols = ['ticker', 'return_pct', 'exit_reason'] if 'exit_reason' in trades.columns else ['ticker', 'return_pct']
    print('En kotu 10:')
    print(trades.nsmallest(10, 'return_pct')[cols].to_string())
    print('En iyi 10:')
    print(trades.nlargest(10, 'return_pct')[cols].to_string())

