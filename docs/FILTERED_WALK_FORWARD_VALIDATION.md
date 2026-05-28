# Filtered Walk-Forward Validation

## Neden bu modül var?

`STRUCTURAL_FILTER_RESEARCH`, yapısal filtrelerin (market regime, relative strength, trend quality) **tam örneklem (in-sample)** performansı nasıl etkilediğini gösterir. Ancak asıl soru:

- Bu filtreler **walk-forward OOS** pencerelerinde de işe yarıyor mu?

`FILTERED_WALK_FORWARD_VALIDATION`, seçilmiş birkaç filtre konfigürasyonunu **aynı walk-forward tasarımı** ile test ederek, **filtresiz baz stratejiye göre OOS performansı** karşılaştırır.

Eğer filtreler full-sample’da iyi gözüküp OOS’ta çökerse, bu “false comfort” demektir; strateji ailesi muhtemelen kurtarılmaya değmez.

---

## Test edilen filtre konfigürasyonları (varsayılan)

- **base_unfiltered**
  - `market_regime_filter = none`
  - `relative_strength_filter = none`
  - `trend_quality_filter = none`

- **qqq_rs3m**
  - `market_regime_filter = qqq_above_sma200`
  - `relative_strength_filter = rs_3m_positive`
  - `trend_quality_filter = none`

- **rs3m_only**
  - `market_regime_filter = none`
  - `relative_strength_filter = rs_3m_positive`
  - `trend_quality_filter = none`

- **qqq_rs6m**
  - `market_regime_filter = qqq_above_sma200`
  - `relative_strength_filter = rs_6m_positive`
  - `trend_quality_filter = none`

CLI ile `--filter-configs` argümanı kullanılarak alt küme seçilebilir.

---

## Walk-forward tasarımı

Varsayılan:

- `train_years = 2`
- `test_years = 1`
- `step_years = 1`

Yani:

- Fold 0: train 2y → test 1y
- Fold 1: train 2y kaydır → test 1y

Tarih bölme mantığı `walk_forward_validation` ile aynıdır; bu kez **her fold + her filtre konfigürasyonu** için sonuç üretilir.

---

## Hesaplanan metrikler

Her **fold + filtre konfigürasyonu** için:

- Train:
  - `train_total_trades`, `train_win_rate`
  - `train_cumulative_return`, `train_max_drawdown`
  - `train_spy_return`, `train_excess_vs_spy`
  - `train_dd_adjusted_score`
- Test (OOS):
  - `test_total_trades`, `test_win_rate`
  - `test_cumulative_return`, `test_max_drawdown`
  - `test_spy_return`, `test_excess_vs_spy`
  - `test_average_return_per_trade`
  - `test_average_holding_duration_days`
  - `test_average_concurrent_positions`
  - `test_utilization_ratio`
  - `test_dd_adjusted_score`

Aggregate (konfigürasyon bazında):

- `number_of_folds`
- `mean_test_excess_vs_spy`, `median_test_excess_vs_spy`
- `positive_oos_excess_ratio`
- `mean_test_dd_adjusted_score`, `median_test_dd_adjusted_score`
- `mean_test_cumulative_return`
- `worst_test_drawdown`
- `mean_test_total_trades`

---

## Çıktılar

- `outputs/filtered_walk_forward_validation_summary.csv`  
  - Her satır: **filter_config_name × fold_id**.
- `outputs/filtered_walk_forward_validation_aggregate.csv`  
  - Her satır: **filter_config_name** için OOS aggregate özet.
- `outputs/reports/filtered_walk_forward_validation_report.md`  
  - Strateji bağlamı, fold tablosu, aggregate karşılaştırma, en iyi filtreler ve verdict.

---

## Örnek CLI kullanımı

```powershell
python -m src.filtered_walk_forward_validation `
  --ticker-file data/tickers_nasdaq100.txt `
  --period 5y `
  --train-years 2 `
  --test-years 1 `
  --step-years 1 `
  --max-positions 5 `
  --position-sizing equal_weight `
  --ranking-mode combined_score `
  --breakout-lookback 10 `
  --volume-spike-multiplier 1.5 `
  --output-summary-csv outputs/filtered_walk_forward_validation_summary.csv `
  --output-aggregate-csv outputs/filtered_walk_forward_validation_aggregate.csv `
  --output-report outputs/reports/filtered_walk_forward_validation_report.md
```

---

## Yorum rehberi

- Eğer bir veya daha fazla filtre konfigürasyonu:
  - `mean_test_excess_vs_spy` ve `mean_test_dd_adjusted_score` açısından **base_unfiltered**’dan belirgin şekilde iyiyse:
    - “Yapısal filtreleme OOS robustluğunu artırıyor” yorumu yapılabilir.
- Eğer filtreler:
  - Kayıpları azaltıyor ama OOS excess hâlâ negatif kalıyorsa:
    - “Filtreler yardımı dokunuyor ama robust bir edge üretmiyor” yorumu daha doğru olur.
- Eğer **qqq_rs3m** veya benzeri bir konfigürasyon hem excess hem dd_adjusted_score’da açık ara öne çıkarsa:
  - Bu kombinasyon “en güçlü salvage adayı” olarak bir sonraki geliştirme fazına taşınabilir.
- Eğer tüm filtre konfigürasyonları OOS’ta zayıf kalıyorsa:
  - Full-sample iyileşmelerin OOS’a taşınmadığı görülür; strateji ailesini **park etme** veya tamamen **yeni hipotezlere geçme** zamanı olabilir.

