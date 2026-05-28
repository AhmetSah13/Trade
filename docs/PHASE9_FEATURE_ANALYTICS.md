# Phase 9: Feature Analytics & Drift Detection Katmanı

Sinyal özelliklerinin zaman içindeki dağılımını, sinyal kalitesini, özellik aralığına göre performansı ve rejim bazlı etkinliği izleyen analiz katmanı. **Signal Feature Store** çıktıları üzerinde çalışır; trading motorunu değiştirmez.

---

## 1) Amaç

- **Özellik dağılımı değişimi:** Zaman dilimine göre mean, median, std, min, max takibi.
- **Sinyal kalitesi:** Zaman içinde win_rate, average_return, executed_count ile bozulma tespiti.
- **Özellik aralığı performansı:** Hangi ranking_score / volume_ratio vb. aralıkları daha iyi trade üretiyor?
- **Strateji drift:** Baseline (eski) vs recent (yeni) dağılım kayması ile yapısal değişim uyarısı.
- **Rejim bazlı etkinlik:** regime_label varsa hangi rejimde sinyaller daha iyi performans gösteriyor?

---

## 2) Girdi Verileri

- **Birincil:** `signal_feature_snapshots.csv` (veya `latest_signal_features.csv`).
- **Opsiyonel:** `signal_outcome_links.csv` (realized_return ile win_rate / average_return hesaplamak için), `trade_history.csv`, `execution_log.csv`, `daily_equity_curve.csv`.

Eksik dosya veya kolonlarda analiz atlanır; hata fırlatılmaz.

---

## 3) Özellik Dağılımı Takibi

**Fonksiyon:** `compute_feature_distributions(snapshot_df, time_freq="D", ...)`

- **time_freq:** "D" (günlük), "W" (haftalık), "M" (aylık).
- Zaman etiketi: `signal_date` veya yoksa `snapshot_timestamp_utc`.
- Sayısal özellikler: `ranking_score`, `volume_ratio`, `breakout_strength`, `trend_strength`, `position_weight` ve DataFrame’deki diğer sayısal kolonlar.

**Çıktı:** `outputs/research_results/feature_distributions.csv`

| Kolon | Açıklama |
|-------|----------|
| feature_name | Özellik adı |
| time_bucket | Zaman dilimi etiketi |
| mean, median, std, min, max | Dağılım istatistikleri |
| sample_count | Gözlem sayısı |

---

## 4) Sinyal Kalitesi Metrikleri

**Fonksiyon:** `compute_signal_quality_metrics(snapshot_df, outcome_links_df=None, time_freq="D", ...)`

- **Executed:** lifecycle_stage_final ∈ {EXECUTED, OPEN_POSITION, CLOSED_TRADE_LINKED}.
- **win_rate, average_return, median_return:** `outcome_links_df` içinde `realized_return` varsa hesaplanır; yoksa executed_count ile sınırlı kalır.

**Çıktı:** `outputs/research_results/signal_quality_timeseries.csv`

| Kolon | Açıklama |
|-------|----------|
| time_bucket | Zaman dilimi |
| signal_count | Toplam sinyal sayısı |
| executed_count | Dolum alan sinyal sayısı |
| win_rate | Kazanan oranı (outcome varsa) |
| average_return, median_return | Getiri ortalaması/medyanı (outcome varsa) |

Bu tablo ile sinyal kalitesinin zaman içinde düşüp düşmediği izlenebilir.

---

## 5) Özellik Drift Tespiti

**Fonksiyon:** `detect_feature_drift(snapshot_df, baseline_ratio=0.5, recent_n=None, drift_threshold_sigma=2.0, ...)`

- Veri **tarih sırasına** göre bölünür (örn. signal_date).
- **Baseline:** İlk `baseline_ratio` oranı (örn. %50).
- **Recent:** Son `recent_n` satır veya oranla kalan kısım.
- **mean_shift = recent_mean - baseline_mean**, **std_shift** benzer.
- **drift_flag:** |mean_shift| > drift_threshold_sigma × baseline_std ise True (anlamlı kayma).

**Çıktı:** `outputs/research_results/feature_drift_report.csv`

| Kolon | Açıklama |
|-------|----------|
| feature_name | Özellik adı |
| baseline_mean, recent_mean | Eski/yeni ortalama |
| mean_shift | Fark |
| baseline_std, recent_std, std_shift | Standart sapma karşılaştırması |
| drift_flag | Eşik aşıldı mı? |

Yorum: drift_flag=True olan özelliklerde dağılım kayması var; strateji parametreleri veya piyasa rejimi gözden geçirilebilir.

---

## 6) Özellik Kova Performansı

**Fonksiyon:** `feature_performance_by_bucket(snapshot_df, outcome_links_df=None, feature_name="ranking_score", buckets=None, ...)`

- **buckets** verilmezse ranking_score için [0–0.2, 0.2–0.4, 0.4–0.6, 0.6–0.8, 0.8–1.0] kullanılır.
- Her kova için: total_signals, executed_signals, win_rate, average_return, median_return (outcome varsa).

**Çıktı:** `outputs/research_results/feature_bucket_performance.csv`

| Kolon | Açıklama |
|-------|----------|
| feature_name | Özellik adı |
| bucket_range | Aralık etiketi (örn. "0.60-0.80") |
| total_signals | Aralıktaki sinyal sayısı |
| executed_signals | Dolum alan sayısı |
| win_rate, average_return, median_return | Performans (outcome varsa) |

Hangi özellik aralıklarının daha iyi trade ürettiği bu tablodan okunabilir; eşik ve filtreler buna göre ayarlanabilir.

---

## 7) Rejim Bazlı Özellik Analizi

**Fonksiyon:** `feature_regime_analysis(snapshot_df, outcome_links_df=None, regime_col="regime_label", ...)`

- **regime_label** snapshot’ta yoksa analiz atlanır; hata verilmez.
- Her (feature_name, regime_label) için: total_signals, win_rate, average_return.

**Çıktı:** `outputs/research_results/feature_regime_analysis.csv`

| Kolon | Açıklama |
|-------|----------|
| feature_name | Özellik adı |
| regime_label | Rejim etiketi |
| total_signals | O rejimdeki sinyal sayısı |
| win_rate, average_return | Performans (outcome varsa) |

Rejimlere göre hangi özelliklerin daha etkili olduğu karşılaştırılabilir.

---

## 8) Feature Analytics Runner

**Fonksiyon:** `run_feature_analytics(snapshot_df=None, snapshot_path=None, state_dir=None, outcome_links_path=None, results_dir=..., time_freq="D", drift_baseline_ratio=0.5, drift_threshold_sigma=2.0, bucket_features=None, write_csv=True)`

- **snapshot_df** verilmezse:** snapshot_path veya state_dir altından `signal_feature_snapshots.csv` okunur.
- **outcome_links_path** veya state_dir’deki `signal_outcome_links.csv` ile win_rate/return hesaplamaları zenginleştirilir.
- Sırayla: feature distributions, signal quality, drift, bucket performance, regime analysis çalıştırılır; her biri için gerekli kolon yoksa o adım atlanır.
- **Çıktı:** Tüm CSV’ler `results_dir` (varsayılan `outputs/research_results`) altına yazılır.
- **Dönüş:** Hangi dosyaların yazıldığı ve varsa notları içeren bir özet sözlük.

---

## 9) Opsiyonel Görselleştirme

- **plot_feature_distribution_timeseries(dist_df, feature_name, output_path, value_col="mean")** — Bir özelliğin zaman serisi (örn. mean).
- **plot_feature_bucket_performance(bucket_df, feature_name, output_path, metric_col="average_return")** — Kova performansı bar chart.
- **plot_feature_drift_summary(drift_df, output_path)** — mean_shift özet grafiği.

Görseller `outputs/research_results/plots/` altına kaydedilebilir. Matplotlib yoksa fonksiyonlar sessizce False döner.

---

## 10) Kullanım Örnekleri

- **Pipeline sonrası toplu analiz:** Snapshot’lar biriktikten sonra `run_feature_analytics(state_dir=Path("outputs/paper_trading"), results_dir=Path("outputs/research_results"))` ile tüm raporlar üretilir.
- **Sadece drift:** `detect_feature_drift(snapshot_df, baseline_ratio=0.6, drift_threshold_sigma=2.5)` ile daha muhafazakâr drift uyarısı.
- **Sadece kova performansı:** `feature_performance_by_bucket(snapshot_df, outcome_links_df=links, feature_name="volume_ratio", buckets=[(0,1),(1,2),(2,5)])` ile özel aralıklar.

---

## 11) Sınırlar ve Notlar

- Drift için veri **tarih sırasında** olmalı; snapshot’lar signal_date veya snapshot_timestamp_utc ile sıralanır.
- win_rate ve return metrikleri **outcome_links / trade_history** ile eşleşebildiği sinyaller için geçerlidir; eşleşme yoksa bu kolonlar boş kalır.
- Rejim analizi yalnızca snapshot’ta **regime_label** (veya verilen regime_col) varsa çalışır.
- Bu katman sadece **araştırma ve izleme** içindir; strateji veya risk motoru davranışını değiştirmez.
