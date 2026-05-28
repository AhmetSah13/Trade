# Signal Decay Analysis

Bu modül, stratejinin **giriş sinyallerinin ömrünü** ve farklı tutma sürelerindeki (horizon) performans profilini analiz eder. Çekirdek strateji ve exit mantığı değiştirilmez; sadece gerçek giriş sinyallerinin kapanışından itibaren ileri kapanışlar incelenir.

## Amaç

- Sinyal kaç gün boyunca edge üretiyor?
- Hangi horizon'da (örn. 1, 3, 5, 7, 10 gün) ortalama/medyan getiri en yüksek?
- Sinyal kısa ömürlü mü (front-loaded), kademeli mi, kalıcı mı yoksa gürültülü mü?
- Mevcut `holding_days` değeri, sinyalin doğal ömrüyle uyumlu mu?

## Temel tasarım

- Giriş sinyalleri, mevcut stratejinin trade listesi üzerinden alınır (`Trade.entry_date`, `Trade.score_at_entry`).
- Her giriş için, seçilen horizon günleri için:
  - `forward_return(h) = Close[t+h] / Close[t] - 1`
  - Sadece veri yeterliyse (t+h end-of-data'yi aşmıyorsa) hesaplanır.
- Exit kuralları **kullanılmaz**; bu analiz, saf forward fiyat hareketine bakar.

## Hesaplanan metrikler

Her horizon (örn. 1, 2, 3, 5, 7, 10, 15, 20, 30 gün) için:

- `sample_count` — kullanılabilir sinyal sayısı
- `mean_forward_return` — ortalama forward getiri
- `median_forward_return` — medyan forward getiri
- `std_forward_return` — standart sapma
- `win_rate` — getirisi > 0 olanların oranı
- `p25_forward_return`, `p75_forward_return` — %25 ve %75 yüzdelik
- `sharpe_like` — `mean / std` (std>0 ise, aksi halde 0)
- `downside_freq` — getirisi < 0 olanların oranı

Ayrıca, `score_at_entry` üzerinden üç bucket (`low`, `medium`, `high`) oluşturulur ve her bucket için aynı metrikler hesaplanır (opsiyonel grouped view).

## Özet metrikler

Detay CSV'ye ek olarak, her çalışma için tek satırlık bir özet üretilir:

- `strategy_name`
- `ticker_file`
- `period`
- `signal_count`
- `current_holding_days`
- `peak_mean_horizon`, `peak_mean_return`
- `peak_median_horizon`, `peak_median_return`
- `half_life_estimate`
- `decay_shape_label`
- `current_holding_mean_return`, `current_holding_median_return`
- `difference_current_vs_peak_mean`
- `difference_current_vs_peak_median`

### Peak horizon

- `peak_mean_horizon`: `mean_forward_return` değerinin en yüksek olduğu horizon.
- `peak_median_horizon`: `median_forward_return` için aynı tanım.

### Half-life tahmini

- Önce `peak_mean_horizon` ve `peak_mean_return` bulunur.
- Bu horizon'dan sonraki ufuklarda, `mean_forward_return` değeri `peak_mean_return / 2` seviyesinin altına ilk düştüğü horizon **half-life** olarak kaydedilir.
- Böyle bir horizon yoksa `half_life_estimate` boş bırakılır (raporda “net değil” şeklinde belirtilir).

### Decay shape sınıflandırması

Basit, kural tabanlı etiket:

- `front_loaded`: Peak en kısa horizonlarda; ileri horizonlarda ortalama hızlıca düşüyor ve uzun ufuklar zayıf/negatif.
- `gradual_decay`: Peak kısa/orta ufuklarda; ortalama kademeli olarak azalıyor, orta ufuklara kadar pozitif.
- `persistent`: Birçok horizon'da ortalama benzer ve pozitif; eğri oldukça düz.
- `reversal_prone`: Uzak horizonlarda ortalama belirgin negatif; sinyalin tersine dönme eğilimi var.
- `noisy_flat`: Ortalamalar küçük, std yüksek; net bir yapı yok.

Bu sınıflandırma, horizon'lar arasındaki farklara ve işaret değişimlerine göre basit eşiklerle yapılır; black-box yoktur.

## CLI kullanımı

Analiz:

```powershell
python -m src.signal_decay_analysis `
  --ticker-file data/tickers_semiconductors.txt `
  --period 5y `
  --strategy-mode breakout_volume_momentum_exit `
  --holding-days 7 `
  --horizons 1 2 3 5 7 10 15 20 30 `
  --output outputs/signal_decay/signal_decay_results.csv `
  --summary-output outputs/signal_decay/signal_decay_summary.csv
```

Rapor:

```powershell
python -m src.signal_decay_report `
  --input outputs/signal_decay/signal_decay_results.csv `
  --summary-input outputs/signal_decay/signal_decay_summary.csv `
  --output outputs/reports/signal_decay_report.md
```

Linux/macOS’ta PowerShell backtick yerine `\` kullanın.

## Çıktı dosyaları

- **Detay CSV (`signal_decay_results.csv`)**: horizon bazında satırlar
  - `strategy_mode, ticker_file, period, horizon_days, sample_count, mean_forward_return, median_forward_return, std_forward_return, win_rate, p25_forward_return, p75_forward_return, sharpe_like, downside_freq, bucket_label`
- **Özet CSV (`signal_decay_summary.csv`)**: tek satır
  - Yukarıdaki özet sütunların tamamı.

## Yorum rehberi

- **Yüksek mean, zayıf median:** Sonuçlar birkaç outlier'a bağlı olabilir; medyan ve p25–p75 aralığına bakın.
- **Peak horizon kısa:** Sinyal front-loaded; kısa tutma süreleri daha uygun olabilir.
- **Peak horizon orta/uzun:** Sinyal daha kalıcı; çok kısa exit'ler edge'in önemli kısmını kaçırabilir.
- **Half-life kısa:** Edge hızlı eriyor; sinyal kısa ömürlü.
- **Half-life uzun veya yok:** Edge uzun süre yayılmış; kalıcılık var veya eğri yeterince düz.
- **decay_shape_label:**  
  - `front_loaded`: hızlı decay; early exit önemli.  
  - `gradual_decay`: çıkış zamanlaması nispeten esnek.  
  - `persistent`: geniş bir horizon aralığı “makul”.  
  - `reversal_prone`: uzun süreli pozisyonlar riskli olabilir.  
  - `noisy_flat`: sinyal yapısı belirsiz; başka araştırmalarla desteklenmeli.

## Kısıtlamalar

- Signal decay analizi **tanımsaldır**, stratejinin kesin olarak çalıştığını ispatlamaz.
- Exit kuralları, slipaj, komisyon, portföy kısıtları bu analizde yoktur; sadece fiyat patikasına bakılır.
- Peak horizon, tek başına en iyi exit süresini belirlemez; exit research, false edge testleri ve portföy analiziyle birlikte kullanılmalıdır.
- Gruplu analiz sadece basit skor bucket'ları (low/med/high) üzerinden yapılır; daha detaylı segmentasyon ileride eklenebilir.

