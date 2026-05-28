# Strategy v2 Validation

## Amaç

Bu modül, Canonical Strategy v2 için **standartlaştırılmış küçük bir doğrulama paketi** çalıştırır:

1. Full-sample kanonik v2 backtest (canonical_strategy_runner)
2. Aynı filtre setiyle filtered walk-forward validation (qqq_above_sma200 + rs_6m_positive)
3. Ortak bir özet CSV ve Markdown rapor

Hedef, her seferinde pipeline’ı yeniden kurmak yerine, tek komutla **“v2 şu an ne durumda?”** sorusuna cevap veren bir doğrulama çıktısı almaktır.

---

## Neyi çalıştırır?

1. **Full-sample canonical run**
   - `src.canonical_strategy_runner.run_canonical_strategy`
   - Varsayılan:
     - `ticker_file = data/tickers_nasdaq100.txt`
     - `period = 5y`
     - `strategy_mode = breakout_volume_momentum_exit`
     - `exit_mode = n_day_low_exit`
     - `breakout_lookback = 10`
     - `volume_spike_multiplier = 1.5`
     - `holding_days = 20`
     - `stop_loss = 0.06`
     - `exit_lookback = 20`
     - `max_positions = 5`
     - `position_sizing = equal_weight`
     - `ranking_mode = combined_score`
     - `market_regime_filter = qqq_above_sma200`
     - `relative_strength_filter = rs_6m_positive`
     - `trend_quality_filter = none`
   - Çıktılar: `outputs/experiments/canonical_strategy_v2/*`

2. **Filtered walk-forward (qqq_rs6m)**
   - `src.filtered_walk_forward_validation.run_filtered_walk_forward_validation`
   - `filter_names = ["qqq_rs6m"]` ile sadece v2 filtresi test edilir.
   - Varsayılan walk-forward tasarımı:
     - `train_years = 2`
     - `test_years = 1`
     - `step_years = 1`

3. **Özet ve rapor**
   - Full-sample ve OOS aggregate metrikleri tek satırlık bir satırda birleştirilir:
     - `outputs/strategy_v2_validation_summary.csv`
   - Walk-forward aggregate:
     - `outputs/strategy_v2_walk_forward_summary.csv`
   - Rapor:
     - `outputs/reports/strategy_v2_validation_report.md`

---

## Önemli metrikler

**Full-sample (kanonik v2):**

- `total_trades`, `win_rate`
- `cumulative_return`, `max_drawdown`
- `spy_return`, `excess_vs_spy`
- `dd_adjusted_score`
- `utilization_ratio`

**Walk-forward OOS (qqq_rs6m):**

- `number_of_folds`
- `mean_test_excess_vs_spy`, `median_test_excess_vs_spy`
- `positive_oos_excess_ratio`
- `mean_test_dd_adjusted_score`, `median_test_dd_adjusted_score`
- `mean_test_cumulative_return`
- `worst_test_drawdown`

---

## Örnek CLI kullanımı

```powershell
python -m src.strategy_v2_validation `
  --ticker-file data/tickers_nasdaq100.txt `
  --period 5y
```

Tarih pencerelerini özelleştirerek:

```powershell
python -m src.strategy_v2_validation `
  --ticker-file data/tickers_nasdaq100.txt `
  --period 5y `
  --train-years 2 `
  --test-years 1 `
  --step-years 1
```

---

## Sonuçların yorumu

- **Full-sample güçlü, OOS da pozitif ve makul drawdown ile uyumluysa:**
  - v2, bir sonraki faza (daha derin stres testleri, farklı evren/dönemler, belki paper/live sim) taşınabilecek **ciddi bir aday** kabul edilebilir.

- **Full-sample güçlü ama OOS zayıf/negatifse:**
  - Yapısal filtrelere rağmen edge in-sample’a aşırı bağımlı olabilir; strateji ailesi yeniden düşünülmeli veya daha sıkı koşullara bağlanmalıdır.

- **Hem full-sample hem OOS zayıfsa:**
  - v2’nin bu konfigürasyonu bir “baseline” olarak kalabilir ama yeni hipotezler/kırılımlar aranmalıdır.

---

## Sınırlamalar

- Tek evren (örn. NASDAQ100) ve tek periyot (5y) üzerinde çalıştırıldığında, sonuçlar bu dilime özeldir.
- Walk-forward tasarımı basit zaman kaydırma temellidir; rejim bazlı segmentasyon ayrıca düşünülmelidir.
- v2 doğrulaması, execution/piyasa etkisi, komisyon, slipaj gibi canlı trade detaylarını kapsamaz; bunlar ileride ayrı modüllerde ele alınmalıdır.

