# Canonical Strategy v2

## Tanım

Canonical Strategy v2, şu anda proje kapsamında en sağlam görünen **breakout + hacim + momentum + yapısal filtre** kombinasyonunu temsil eder. Amaç:

- Sürekli ad hoc modül yazmak yerine,
- Tek bir **kanonik konfigürasyon** etrafında standartlaştırılmış backtest ve doğrulama çalıştırmak.

---

## Parametreler ve filtreler

**Çekirdek strateji:**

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

**Yapısal filtreler:**

- `market_regime_filter = qqq_above_sma200`
- `relative_strength_filter = rs_6m_positive`
- `trend_quality_filter = none`

**Evren ve periyot (varsayılan):**

- `ticker_file = data/tickers_nasdaq100.txt`
- `period = 5y`

Bu kombinasyon, daha önce yapılan:

- structural_filter_research (full-sample),
- filtered_walk_forward_validation (OOS)

analizlerine göre en tutarlı performans sergileyen yapısal konfigürasyondur.

---

## Çıktı yapısı

`python -m src.canonical_strategy_runner` komutu, varsayılan olarak:

- `outputs/experiments/canonical_strategy_v2` klasörüne aşağıdakileri yazar:
  - `metadata.json`
  - `summary.csv`
  - `summary.json`
  - `trade_log.csv`
  - `equity_curve.csv`

**metadata.json** içinde özellikle:

- `canonical_strategy_version = "v2"`
- Tüm strateji ve filtre parametreleri
- `ticker_file`, `period`

**summary.csv/json** içinde:

- `total_trades`, `win_rate`, `cumulative_return`, `max_drawdown`
- `spy_return`, `excess_vs_spy`, `dd_adjusted_score`
- `average_return_per_trade`, `average_holding_duration_days`
- `average_concurrent_positions`, `utilization_ratio`

---

## Örnek CLI kullanımı

Varsayılan v2 konfigürasyonu ile:

```powershell
python -m src.canonical_strategy_runner
```

Evren / periyot veya çıktı klasörünü açıkça vererek:

```powershell
python -m src.canonical_strategy_runner `
  --ticker-file data/tickers_nasdaq100.txt `
  --period 5y `
  --output-dir outputs/experiments/canonical_strategy_v2
```

Filtre parametrelerini değiştirerek (örnek):

```powershell
python -m src.canonical_strategy_runner `
  --market-regime-filter qqq_above_sma200 `
  --relative-strength-filter rs_6m_positive `
  --trend-quality-filter none
```

---

## Neden bu versiyon?

- Yapısal filtre araştırması, **QQQ rejim filtresi + 6 aylık relative strength** kombinasyonunun:
  - Filtresiz temele göre daha iyi **dd_adjusted_score** ve **excess_vs_spy** ürettiğini,
  - OOS walk-forward testlerinde göreli olarak en istikrarlı davranışı gösterdiğini ortaya koydu.
- Bu nedenle v2:
  - Daha ileri stres testleri,
  - Farklı evren / dönem denemeleri,
  - Olası paper/live simülasyonları için **referans strateji** olarak kullanılacaktır.

