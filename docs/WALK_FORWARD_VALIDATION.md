# Walk-Forward Validation

## Neden walk-forward doğrulama önemli?

Tek bir tam örneklem (full-sample) backtest, parametrelerin aynı veri üzerinde seçilip test edilmesi nedeniyle **aşırı uydurma (overfitting)** riski taşır. Walk-forward doğrulama, zamanı ardışık **eğitim** ve **test** pencerelerine bölerek:

- Her eğitim penceresinde küçük bir parametre grid’inde en iyi konfigürasyonu seçer,
- Bu konfigürasyonu **hiç görülmemiş** bir sonraki test penceresinde değerlendirir,
- Tüm test (out-of-sample, OOS) sonuçlarını toplayarak stratejinin gerçekten tutarlı bir edge’i olup olmadığını kontrol eder.

Eğer OOS sonuçları sürekli zayıf veya negatifse, full-sample’daki güçlü görüntü büyük ölçüde şans veya overfitting olabilir.

---

## Train / test fold tasarımı

- **Train penceresi:** Varsayılan 2 yıl. Bu pencerede parametre grid’i (breakout_lookback × volume_spike_multiplier) çalıştırılır ve seçim metrikine (varsayılan **dd_adjusted_score**) göre en iyi konfig seçilir.
- **Test penceresi:** Varsayılan 1 yıl. Train penceresinin hemen ardından gelir; sadece seçilen konfig ile OOS çalıştırılır.
- **Adım (step):** Varsayılan 1 yıl. Sonraki fold’da train penceresi bu kadar ileri kayar.

Örnek (5 yıllık veri, 2y train, 1y test, 1y step):

- Fold 0: train 2020–2022 → test 2022–2023  
- Fold 1: train 2021–2023 → test 2023–2024  
- Fold 2: train 2022–2024 → test 2024–2025  

Gerçek tarihler veri kapsamına göre otomatik uyarlanır.

---

## Seçim metrikleri

Varsayılan: **dd_adjusted_score** = excess_vs_spy − 0,5 × |max_drawdown|.  
Eğitim penceresinde bu metrik en yüksek olan (bl, vm) konfigürasyonu seçilir. SPY getirisi veya excess hesaplanamazsa yedek olarak **train_cumulative_return** kullanılır.

---

## OOS sonuçlarının yorumu

- **OOS pozitif excess oranı:** Test pencerelerinin kaçında excess_vs_spy > 0. Yüksekse strateji birçok dönemde benchmark’ı geçmiş demektir.
- **Ortalama / medyan OOS excess vs SPY:** Test pencerelerinde ortalama ve medyan fazla getiri.
- **Ortalama / medyan OOS dd_adjusted_score:** Drawdown’a göre düzeltilmiş skor; pozitif olması istenir.
- **Parametre seçim sıklığı:** Hangi (breakout_lookback, volume_spike_multiplier) kaç fold’da seçildi. Çok dağınıksa parametre seçimi zamanla kararsız olabilir.

---

## Sınırlamalar

- Sadece **zaman** bazlı bölme kullanılır; örneğin regime veya volatilite bazlı bölme yoktur.
- Grid küçük tutulur (bl × vm); daha büyük gridler çalışma süresini ve overfitting riskini artırır.
- Veri kapsamı kısaysa (örn. 3 yıl) en fazla 1 fold elde edilir; sonuçlar tek pencereye dayanır.

---

## Örnek CLI kullanımı

```powershell
# Varsayılanlar (2y train, 1y test, 1y step; bl=10,15,20; vm=1.2,1.5,2.0)
python -m src.walk_forward_validation --ticker-file data/tickers_nasdaq100.txt --period 5y

# Açık parametreler
python -m src.walk_forward_validation --ticker-file data/tickers_nasdaq100.txt --period 5y --train-years 2 --test-years 1 --step-years 1 --max-positions 5 --position-sizing equal_weight --ranking-mode combined_score

# Çıktı yolları
python -m src.walk_forward_validation --output-csv outputs/walk_forward_validation_summary.csv --output-report outputs/reports/walk_forward_validation_report.md --output-train-grid outputs/walk_forward_validation_train_grid.csv
```

---

## Çıktılar

- **outputs/walk_forward_validation_summary.csv:** Her fold için bir satır; fold_id, train/test tarihleri, seçilen bl/vm, eğitim ve OOS metrikleri (total_trades, win_rate, cumulative_return, max_drawdown, excess_vs_spy, dd_adjusted_score, utilization_ratio, vb.).
- **outputs/reports/walk_forward_validation_report.md:** Strateji bağlamı, fold tablosu, seçilen parametre geçmişi, OOS özeti, yorum ve verdict.
- **outputs/walk_forward_validation_train_grid.csv:** Her fold’daki tüm eğitim grid sonuçları (bl, vm, train metrikleri, is_selected). Tanı için kullanılır.
