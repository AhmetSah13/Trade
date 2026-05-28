# Regime Detection / Market State Engine

## Amaç

Regime Engine, piyasa rejim etiketleri için **tek kaynak** sağlar. Tüm modüller (robustness_analysis, feature_analytics, signal_feature_store, validation_framework, diagnostics, daily pipeline) aynı rejim tanımlarını kullanır; böylece backtest filtreleme, rejim bazlı performans ve doğrulama kuralları tutarlı olur.

## Rejim tanımları

### Trend etiketleri

- **trend_up:** Kapanış > SMA200 (yükseliş rejimi).
- **trend_down:** Kapanış < SMA200 (düşüş rejimi).
- **range:** İsteğe bağlı; `|close - SMA200| / SMA200 < range_threshold` ise “range” (SMA civarında salınım).

### Volatilite etiketleri

- **high_vol:** 20 günlük rolling realized volatilite > seri medyanı.
- **low_vol:** 20 günlük rolling volatilite ≤ medyan.

Alternatif olarak yapılandırmada `vol_split_method: percentile` ve `vol_high_percentile` / `vol_low_percentile` kullanılabilir.

### Birleşik etiketler

- trend_up_high_vol, trend_up_low_vol  
- trend_down_high_vol, trend_down_low_vol  
- range_high_vol, range_low_vol  

## Trend mantığı

- Varsayılan: `close > SMA(sma_window)` → trend_up, aksi halde trend_down.
- `use_range: true` ve `range_threshold` (örn. 0.02) ile: SMA’ya göreli mesafe bu eşiğin altındaysa trend yerine range atanır.
- Benchmark serisi varsayılan olarak kullanılan fiyat serisidir (örn. SPY kapanışı).

## Volatilite mantığı

- `rolling_vol = std(günlük getiriler, window=vol_window)`.
- `vol_split_method: median` → rolling_vol > medyan ise high_vol, aksi halde low_vol.
- Deterministik ve tekrarlanabilir.

## Çıktı şeması

**outputs/research_results/market_regime_series.csv**

| Kolon           | Açıklama                          |
|-----------------|-----------------------------------|
| date            | Tarih (normalize)                 |
| close           | Kapanış fiyatı                    |
| sma200          | 200 günlük SMA                    |
| rolling_vol_20d | 20 günlük realized volatilite     |
| trend_regime    | trend_up / trend_down / range     |
| vol_regime      | high_vol / low_vol                |
| combined_regime | trend_regime_vol_regime           |

Bu dosya robustness_analysis, feature_analytics, signal_feature_store, validation_framework ve diagnostics tarafından kullanılabilir.

## Konfigürasyon

**configs/regime_rules.yaml**

```yaml
regime_rules:
  sma_window: 200
  vol_window: 20
  range_threshold: 0.02
  use_range: true
  vol_split_method: median
  vol_high_percentile: 75.0
  vol_low_percentile: 25.0
```

## Entegrasyon noktaları

- **robustness_analysis:** `run_regime_performance_analysis` önce `market_regime_series.csv` arar; varsa rejim grupları için bu dosyayı kullanır (combined_regime veya trend_regime). Yoksa SPY ile mevcut `detect_market_regimes` fallback olarak çalışır.
- **signal_feature_store:** `build_signal_feature_snapshot(..., regime_df=...)` veya `build_and_write_signal_feature_snapshot(..., regime_series_path=...)` ile her sinyal satırına `signal_date` için benchmark rejimi `regime_label` olarak eklenir.
- **daily_signal_generator:** `write_daily_signal_report(..., current_regime=...)` ile rapora günün rejimi eklenir; rejim `get_current_regime_from_file(market_regime_series.csv, as_of_date)` ile alınır.
- **daily_pipeline_runner:** Günlük özette `current_market_regime` hesaplanır; rapora “Current Market Regime” bölümü yazılır; signal feature snapshot yazılırken `regime_series_path` verilerek `latest_signal_features.csv` içinde `regime_label` doldurulur.
- **feature_analytics:** `feature_regime_analysis` zaten `regime_label` kolonunu kullanır; snapshot’larda bu kolon regime_engine ile doldurulur.

## Kullanım örnekleri

- **Rejim serisi üretip dosyaya yazma:**  
  `run_regime_engine(price_df, output_path="outputs/research_results/market_regime_series.csv")`

- **Tarih için rejim:**  
  `get_regime_for_date("2024-06-15", regime_df)` veya `get_current_regime_from_file("outputs/research_results/market_regime_series.csv", date)`  

- **Sadece etiketleme (dosya yazmadan):**  
  `label_regime_series(price_df, config_path="configs/regime_rules.yaml")`

## Araştırma kullanımları

- Backtest’leri rejime göre filtreleme (trade giriş tarihi rejimle eşleştirilir).
- Rejim bazlı performans (robustness_analysis `regime_performance_analysis`).
- Özellik performansı rejim bazında (feature_analytics `feature_regime_analysis`).
- Validation framework’te rejim tutarlılığı kontrolleri (mevcut regime_analysis.csv / regime_consistency_score ile uyumlu).
