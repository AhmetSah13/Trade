# Walk-Forward Failure Analysis

## Neden bu analiz önemli?

Walk-forward doğrulama, stratejinin zaman içinde gerçekten edge üretip üretmediğini test eder. Ancak “walk-forward geçti/kaldı” demek tek başına yeterli değildir:

- OOS zayıflık **geniş tabanlı** mı, birkaç ticker’da mı yoğun?
- Sorun **parametre seçimi** mi, yoksa stratejinin yapısal zayıflığı mı?
- **Stop-loss / time-exit** davranışı OOS’ta nasıl değişti?
- Edge, belirli **holding sürelerinde** veya **piyasa rejimlerinde** mi kayboldu?

Walk-Forward Failure Analysis bu soruları cevaplamak için walk-forward çıktısını katmanlara ayırır.

---

## Girdi dosyaları

Varsayılan olarak aşağıdaki dosyaları kullanır:

- `outputs/walk_forward_validation_summary.csv`  
- `outputs/walk_forward_validation_train_grid.csv`  
- `outputs/walk_forward_validation_oos_trades.csv`

Gerekirse CLI ile özelleştirilebilir.

---

## Analiz blokları

### 1. Fold bozulma özeti

Her fold için:

- `train_excess_vs_spy`, `train_dd_adjusted_score`
- `test_excess_vs_spy`, `test_dd_adjusted_score`
- `transfer_gap_excess = test_excess_vs_spy - train_excess_vs_spy`
- `transfer_gap_dd_adjusted = test_dd_adjusted_score - train_dd_adjusted_score`

Train→test farkı edge’in ne kadar “taşındığını” gösterir.

### 2. Parametre istikrarsızlığı

Train-grid üzerinden:

- `best_train_dd_adjusted_score`
- `second_best_train_dd_adjusted_score`
- `selection_margin = best - second_best`

Margin küçük ve fold’lar arası seçilen konfig çok değişiyorsa, seçim **gürültülü** olabilir.

### 3. OOS ticker katkıları

OOS trade’ler fold × ticker bazında gruplanır:

- `total_trades`, `win_rate`, `cumulative_return`, `mean_return`, `average_holding_days`

Bu sayede kayıpların **birkaç isimde mi**, yoksa **geniş tabanda mı** yoğunlaştığı görülebilir.

### 4. OOS exit reason ayrıştırması

OOS trade’ler fold × exit_reason (örn. `stop_loss`, `time_exit`, `n_day_low_exit`) bazında:

- `total_trades`, `win_rate`, `cumulative_return`, `mean_return`, `average_holding_days`

Stop-loss davranışı baskınsa ya da time-exit getirisi OOS’ta ciddi biçimde düşmüşse, trend yakalama mekanizması zayıflamış olabilir.

### 5. OOS holding bucket’ları

Holding günleri bucket’lara ayrılır:

- 1–5, 6–10, 11–15, 16–20, 21–30, 31+

Her bucket için OOS `total_trades`, `win_rate`, `cumulative_return`, `mean_return` hesaplanır.  
Trend stratejileri için genelde **uzun hold** segmentlerinde pozitif katkı beklenir.

### 6. Winner vs loser profil kayması

Fold bazında:

- `winners_count`, `losers_count`
- `mean_winner_return`, `mean_loser_return`
- `avg_winner_holding_days`, `avg_loser_holding_days`

Winners küçülüp losers büyüyorsa veya winner’ların holding süresi dramatik biçimde kısalıyorsa, edge yapısal olarak zayıflamış olabilir.

### 7. Benchmark (SPY) rejim bağlamı

Test dönemindeki SPY getirisine göre rejim sınıflaması:

- SPY > +15% → `strong_spy`
- -5% ≤ SPY ≤ +15% → `neutral_spy`
- SPY < -5% → `weak_spy`

Bu, zayıflığın:

- Sadece **çok güçlü bull** rejimlerinde mi,
- Sadece **zayıf/panik** dönemlerinde mi,
- Yoksa **rejimden bağımsız** mı ortaya çıktığını anlamaya yardım eder.

---

## Çıktılar

- `outputs/walk_forward_failure_analysis.csv`  
  - Sütunlar: `analysis_group`, `fold_id`, `segment`, `metric_name`, `metric_value`, `notes`  
  - Örnek:
    - `fold_summary / fold_0 / transfer_gap_excess`
    - `ticker_oos / NVDA / cumulative_return`
    - `exit_reason_oos / stop_loss / cumulative_return`
- `outputs/reports/walk_forward_failure_analysis_report.md`  
  - Walk-forward bağlamı, fold bozulma tablosu, parametre notları, ticker/exit/holding/winner-loser ayrıştırmaları, SPY rejimi ve nihai failure verdict.

---

## Örnek CLI kullanımı

```powershell
# Varsayılan yollarla
python -m src.walk_forward_failure_analysis

# Dosyaları açıkça vererek
python -m src.walk_forward_failure_analysis `
  --walk-forward-summary outputs/walk_forward_validation_summary.csv `
  --walk-forward-train-grid outputs/walk_forward_validation_train_grid.csv `
  --walk-forward-oos-trades outputs/walk_forward_validation_oos_trades.csv `
  --output-csv outputs/walk_forward_failure_analysis.csv `
  --output-report outputs/reports/walk_forward_failure_analysis_report.md
```

---

## Yorum rehberi

Bu analiz, şu tip sonuçlara işaret edebilir:

- **Geniş tabanlı başarısızlık:** Çoğu fold’da negatif transfer gap ve birçok ticker’da zayıf performans → strateji yapısal olarak zayıf olabilir.
- **Yoğunlaşmış başarısızlık:** Birkaç ticker toplam kaybın büyük kısmını oluşturuyorsa → isim/segment bazlı filtreleme ile düzeltilebilir.
- **Gürültülü seçim:** Selection margin küçük ve fold’lar arası parametreler sık değişiyorsa → parametre optimizasyonu zayıf sinyalli; basitleştirme gerekebilir.
- **Exit bozulması:** OOS’ta stop-loss baskın, time-exit getirisi belirgin düşmüşse → trend yakalama yapısı OOS’ta çalışmıyor olabilir.
- **Rejim duyarlılığı:** Sadece belirli SPY rejimlerinde zayıflık varsa → rejim filtresi/kapama kuralı gerekebilir.

Bu bilgiler, stratejinin tamamen çöpe atılıp atılmayacağına veya yapısal filtre/yeniden tasarım gerekip gerekmediğine karar vermede kullanılır.

