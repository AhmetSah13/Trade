# Çıkış stratejisi çerçevesi

Bu belge modüler çıkış modlarını, parametreleri ve öncelik kurallarını açıklar.

## Kavramlar

- **Koruyucu çıkışlar:** Stop loss ve (isteğe bağlı) take profit. Backtest katmanında gün içi low / close ile önce değerlendirilir.
- **Strateji çıkışları:** exit_mode ile seçilen kural (momentum, time, atr_trailing, n_day_low, take_profit_stop_loss, hybrid). Koruyuculardan sonra değerlendirilir.

## Aynı bar’da öncelik

1. **stop_loss** — Gün içi low <= entry × (1 - stop_loss) ise aynı gün stop fiyatından çık.
2. **take_profit** — Sadece `exit_mode == "take_profit_stop_loss"` ve `take_profit_pct` verilmişse: close >= entry × (1 + take_profit_pct) ise çık.
3. **Discretionary** — `exit_rules.evaluate_discretionary_exit` ile exit_mode’a göre (momentum_sma20, time_exit, atr_trailing, n_day_low_exit, hybrid_momentum_time, take_profit_stop_loss’un time kısmı).

## Exit modları

| exit_mode | Açıklama |
|-----------|----------|
| **momentum_sma20** | close < SMA20 ise çık; yoksa max holding_days’da time_exit. (Mevcut breakout_volume_momentum_exit davranışı.) |
| **time_exit** | Sadece max holding_days’da çık; momentum yok. |
| **atr_trailing** | Trailing stop = highest_since_entry - atr_multiplier × ATR. ATR için ATR14 (veya atr_period) kullanılır. |
| **n_day_low_exit** | close < son exit_lookback günün (dün dahil) en düşük Low’u ise çık. |
| **take_profit_stop_loss** | Koruyucu take_profit_pct + stop_loss; discretionary kısmı sadece holding_days. |
| **hybrid_momentum_time** | close < SMA20 VEYA holding_days. |

## Parametreler

- **atr_period** — ATR periyodu (varsayılan 14). atr_trailing için.
- **atr_multiplier** — Trailing stop = highest - atr_multiplier × ATR (varsayılan 2.0).
- **exit_lookback** — n_day_low_exit için N gün (varsayılan 10).
- **take_profit_pct** — take_profit_stop_loss için hedef getiri oranı (örn. 0.08 = %8). Verilmezse sadece stop_loss ve time.

## Geriye dönük uyumluluk

- Senaryo/deneyde **exit_mode verilmezse** backtest, çıkışı **strategy_mode**’a göre eski dallarla (breakout_volume_trailing_stop, breakout_volume_atr_stop, breakout_volume_momentum_exit, vb.) hesaplar.
- exit_mode verildiğinde yeni `exit_rules` modülü kullanılır.

## Çalıştırma

**Tek deney (CLI ile exit_mode):**
```bash
python -m src.experiment_runner --experiment-name exit_test --ticker-files data/tickers_semiconductors.txt --periods 5y --strategy-mode breakout_volume_momentum_exit --holding-days 7 --stop-loss 0.06 --breakout-lookback 20 --volume-spike-multiplier 1.5 --output outputs/experiments/single_exit_test.csv
```
(Not: experiment_runner CLI’da exit_mode henüz yok; senaryo veya portföy runner ile kullanın.)

**Senaryo toplu çalıştırma:**
```bash
python -m src.run_scenarios --config scenarios/exit_research.yaml --output outputs/experiments/exit_research_results.csv
```

**Çıkış karşılaştırma raporu:**
```bash
python -m src.exit_strategy_report --input outputs/experiments/exit_research_results.csv --output outputs/reports/exit/exit_strategy_report.md
```

**Portföy simülasyonu (exit_mode ile):**
```bash
python -m src.portfolio_simulation_runner --ticker-file data/tickers_semiconductors.txt --periods 5y --strategy-mode breakout_volume_momentum_exit --holding-days 7 --stop-loss 0.06 --breakout-lookback 20 --volume-spike-multiplier 1.5 --max-positions 3 --exit-mode momentum_sma20 --output outputs/experiments/portfolio_exit_test.csv
```
