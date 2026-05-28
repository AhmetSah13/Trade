# Phase 8: Multi-Strategy Portfolio Layer

Birden fazla stratejinin aynı sermaye havuzunda eşzamanlı çalışması, sermaye tahsisi ve strateji bazlı attribution.

---

## 1) Amaç

- Aynı pipeline çalıştırmasında **birden fazla strateji** çalıştırmak
- Sermayeyi stratejilere **allocation_weight** ile dağıtmak
- Sinyalleri **strategy_name** ile birleştirip tek akışta işlemek
- Portföy ve execution çıktılarında **strateji attribution** takibi
- Muhasebe ve testlerin **deterministik** kalması

---

## 2) Strateji Yapılandırması

**Dosya:** `configs/strategies.yaml`

```yaml
strategies:
  breakout_volume:
    ticker_file: data/tickers_nasdaq100.txt
    strategy_mode: breakout_volume_momentum_exit
    allocation_weight: 0.4

  sector_rotation:
    ticker_file: data/tickers_sectors.txt
    strategy_mode: breakout_volume_momentum_exit
    allocation_weight: 0.3

  momentum_reversal:
    ticker_file: data/tickers_largecap.txt
    strategy_mode: breakout_volume_momentum_exit
    allocation_weight: 0.3
```

- **allocation_weight** toplamı 1.0 olmalı; yoksa `multi_strategy_runner` normalize eder.
- Tek strateji tanımlıysa ağırlık 1.0 kabul edilir (geriye uyumluluk).

---

## 3) Sinyal Şeması ve strategy_name

Tüm sinyal ve türev çıktılarda **strategy_name** kolonu taşınır:

| Modül | Girdi/Çıktı | strategy_name |
|-------|-------------|----------------|
| multi_strategy_runner | latest_signals.csv | Her satırda strateji adı |
| risk_engine | latest_risk_checks.csv | Sinyalden kopyalanır |
| execution_simulator | order_log.csv, execution_log.csv | Sinyal/risk satırından |
| portfolio_engine | position_pnl_snapshot, portfolio_state | Pozisyon/execution’dan |

Örnek **latest_signals.csv** kolonları:  
`ticker`, `signal_date`, `ranking_score`, `strategy_name`, (diğer strateji kolonları)

---

## 4) Sermaye Tahsisi

- **initial_capital** (örn. 100.000) tek havuz.
- Her strateji için: **strategy_capital = initial_capital × allocation_weight**
- Örnek: 0.4 / 0.3 / 0.3 → breakout_volume 40.000, sector_rotation 30.000, momentum_reversal 30.000.
- **Position sizing** strateji bazlı sermaye ile yapılır: `position_sizer`’a `current_equity=strategy_capital` verilir.

---

## 5) open_positions ve strategy_name

- **open_positions.csv** başlangıçta paper_trading_tracker tarafından yazılır ve varsayılan olarak `strategy_name` içermeyebilir.
- **portfolio_engine** çalışırken: open_positions’ta `strategy_name` yoksa, **execution_log.csv** içindeki FILLED kayıtlarından ticker → strategy_name eşlemesi yapılır ve açık pozisyonlara eklenir. Böylece strateji sermayesi ve attribution doğru hesaplanır.

---

## 6) Yeni Çıktılar

| Dosya | Açıklama |
|-------|----------|
| **strategy_equity_curve.csv** | Tarih bazlı strateji equity / realized / unrealized PnL. Kolonlar: `date`, `strategy_name`, `equity`, `realized_pnl`, `unrealized_pnl`. |
| **portfolio_state.csv** | İsteğe bağlı strateji kolonları: `strategy_{name}_invested`, `strategy_{name}_equity`, `strategy_{name}_unrealized_pnl`. |
| **outputs/research_results/strategy_attribution.csv** | Strateji bazlı metrikler: `strategy_name`, `total_trades`, `win_rate`, `average_return`, `cumulative_return`, `max_drawdown`, `contribution_to_portfolio_return`. |

---

## 7) Pipeline Entegrasyonu

**daily_pipeline_runner** Step 1:

- **configs/strategies.yaml** mevcutsa ve en az bir strateji tanımlıysa → **multi_strategy_signal_generation** (multi_strategy_runner.run_multi_strategy_signals) çalışır; çıktı `latest_signals.csv` (strategy_name ile) state_dir’e yazılır.
- Config yoksa veya strateji yoksa → mevcut tek strateji davranışı: `daily_signal_generator` (--ticker-file vb.) ile aynı çıktı üretilir.

Sonraki adımlar (risk, guardrail, execution, portfolio, summary) değişmez; tümü birleşik sinyaller üzerinde çalışır.

---

## 8) Diagnostics ve Strategy Attribution

- **run_full_diagnostics** artık `execution_log_path` ve `strategy_weights` (opsiyonel) alabilir.
- **strategy_attribution_analysis**:  
  - **trade_history** içinde `strategy_name` varsa: strateji bazlı total_trades, win_rate, average_return, cumulative_return, contribution_to_portfolio_return.  
  - Sadece **execution_log** varsa: FILLED sayısı ve notional payı ile basit attribution satırları.
- Sonuç **outputs/research_results/strategy_attribution.csv** olarak yazılır.

---

## 9) Geriye Uyumluluk

- Tek strateji: strategies.yaml’da tek giriş veya config hiç yok → mevcut tek strateji pipeline davranışı korunur.
- Sinyal/execution/portfolio modülleri: `strategy_name` yoksa `"default"` kullanılır; tek strateji için tek “default” havuz.

---

## 10) Örnek İş Akışı

1. `configs/strategies.yaml` ile 2–3 strateji tanımla; allocation_weight toplamı 1.0.
2. `python -m src.daily_pipeline_runner --as-of-date YYYY-MM-DD --state-dir outputs/paper_trading`
3. Çıktıları kontrol et:  
   - `latest_signals.csv` → strategy_name kolonu  
   - `execution_log.csv` → strategy_name  
   - `strategy_equity_curve.csv` → tarih/strateji equity  
   - `outputs/research_results/strategy_attribution.csv` → run_full_diagnostics sonrası

---

## 11) Testler

**tests/test_multi_strategy_layer.py** sentetik veri ile şunları kapsar:

- strategies.yaml yükleme ve allocation normalize
- Birleşik sinyal üretimi ve strategy_name eklenmesi
- strategy_name’in execution_log’a taşınması
- Strateji sermayesi ile position snapshot
- portfolio_state’te strateji kolonları ve strategy_equity_curve üretimi
- strategy_attribution_analysis (trade ve execution_log tabanlı)
- open_positions’ın execution_log’dan strategy_name ile zenginleştirilmesi

Gerçek piyasa verisi gerekmez.
