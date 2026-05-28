# Phase 5: Robustness and Regime Analysis

Bu doküman, kantitatif araştırma platformundaki **parametre sağlamlığı**, **rejim analizi** ve **stabilite skorlama** araçlarının amacını, yöntemini ve çıktıların yorumunu açıklar.

## Amaç

Stratejinin yalnızca tek bir parametre setinde değil, **komşu parametrelerde** ve **farklı piyasa rejimlerinde** ne kadar tutarlı çalıştığını ölçmek; equity eğrisinin **ne kadar stabil** olduğunu sayısal skorlarla ifade etmek.

## Modül ve Girdiler

- **Modül:** `src/robustness_analysis.py`
- **Girdiler (mevcut çıktılar):**
  - `parameter_sweep_results.csv` → parametre sağlamlığı
  - `daily_equity_curve.csv` → rejim analizi ve stabilite
  - `trade_history.csv` (veya deney `trade_log`/trade CSV’leri) → rejim bazlı işlem metrikleri
  - İsteğe bağlı: SPY (veya benzeri) fiyat serisi → rejim etiketleme

Bu modül **yeni simülasyon çalıştırmaz**; yalnızca mevcut CSV’leri okuyup analiz eder.

---

## 1. Parametre Sağlamlığı (Parameter Robustness)

### Amaç

Parametre tarama sonuçlarında, aynı veya benzer parametre kombinasyonları için getiri ve drawdown’ın **ne kadar dağıldığını** görmek; getirisi yüksek ama çok oynak (parametreye hassas) bölgeleri tespit etmek.

### Yöntem

- `parameter_sweep_results.csv` okunur.
- Sonuçlar **parametre kombinasyonlarına** göre gruplanır (örn. `breakout_lookback`, `volume_spike_multiplier`, `holding_days`, `stop_loss`).
- Her grup için hesaplanan metrikler:
  - **mean_return**, **median_return**, **return_std**
  - **mean_drawdown**, **drawdown_std**
  - **mean_win_rate**, **win_rate_std**
  - **n_observations**
- **Robustness skoru:**
  - `robustness_score = mean_return / (1 + return_std + |drawdown_std|)`
  - Yüksek ortalama getiri, düşük getiri ve drawdown dağılımı → daha yüksek skor (daha sağlam bölge).

### Çıktı

- **Dosya:** `outputs/research_results/parameter_robustness.csv`
- **Kolonlar (özet):** experiment_id, strategy_name, parametre kolonları, parameters (özet string), mean_return, median_return, return_std, drawdown_std, win_rate_std, robustness_score, timestamp.

### Yorum

- **robustness_score** yüksek olan parametre bölgeleri, küçük parametre değişimlerine karşı daha dayanıklı kabul edilir.
- return_std veya drawdown_std çok yüksekse skor düşer; “tekil iyi sonuç” yerine “geniş parametre komşuluğunda tutarlı iyi sonuç” tercih edilir.

---

## 2. Rejim Analizi (Regime Performance Analysis)

### Amaç

Stratejinin **trend**, **range**, **yüksek/düşük volatilite** gibi farklı piyasa rejimlerinde nasıl performans gösterdiğini sayısal olarak görmek.

### Rejim Tanımları (ilk sürüm)

- **Trend:** SPY (veya verilen fiyat serisi) 200 günlük hareketli ortalamanın **üzerinde**.
- **Range:** Fiyat 200 günlük MA’nın **altında veya eşit**.
- **Volatilite:** Getiri serisinin rolling standart sapması (veya ATR benzeri) ile yüksek/düşük yüzdelik dilimler; **high_volatility** / **low_volatility** etiketleri.

Rejim etiketleri `detect_market_regimes(price_series)` ile üretilir. SPY (veya benchmark) verilmezse yalnızca **“all”** rejimi ile tek satır çıktı üretilir.

### Yöntem

- Rejim tablosu varsa her **tarih** bir rejim etiketine sahiptir.
- **Trade history** (entry_date, return_pct veya entry_price/exit_price) rejim tarihleriyle eşleştirilir.
- Her rejim (ve “all”) için:
  - **total_trades**, **win_rate**, **average_trade_return**, **cumulative_return**, **max_drawdown** hesaplanır.

Getiri sütunu: `return_pct`, `realized_return` veya (varsa) `(exit_price - entry_price) / entry_price` kullanılır.

### Çıktı

- **Dosya:** `outputs/research_results/regime_analysis.csv`
- **Kolonlar (özet):** experiment_id, strategy_name, regime, total_trades, win_rate, average_trade_return, cumulative_return, max_drawdown, timestamp.

### Yorum

- Trend rejiminde win_rate/cumulative_return yüksek, range’de düşükse strateji “trend takipçi” olarak yorumlanabilir.
- High_vol rejiminde performans düşüyorsa risk filtreleri veya pozisyon büyüklüğü gözden geçirilebilir.

---

## 3. Strateji Stabilite Metrikleri (Stability Scores)

### Amaç

Equity eğrisinin **tutarlılığını** tek bir skorla ifade etmek: getiri ne kadar yüksek, drawdown ve equity oynaklığı ne kadar düşükse skor o kadar iyi.

### Hesaplanan Metrikler

- **cumulative_return:** Equity’nin başlangıç/son oranı - 1.
- **max_drawdown:** Equity’nin zirveden en derin düşüş oranı (negatif).
- **equity_volatility:** Günlük (veya periyodik) equity getirilerinin standart sapması.
- **drawdown_volatility:** Drawdown serisinin std’si (opsiyonel bilgi).
- **stability_score:**  
  `stability_score = cumulative_return / (1 + |max_drawdown| + equity_volatility)`

### Çıktı

- **Dosya:** `outputs/research_results/stability_scores.csv`
- **Kolonlar (özet):** experiment_id, strategy_name, cumulative_return, max_drawdown, equity_volatility, drawdown_volatility, stability_score, timestamp.

### Yorum

- **stability_score** yüksek: hem getiri makul hem drawdown ve oynaklık düşük → daha “düzgün” equity.
- Düşük skor: ya getiri düşük ya drawdown/volatilite yüksek → strateji veya risk yönetimi gözden geçirilmeli.

---

## Görselleştirme (Opsiyonel)

Matplotlib ile (bağımlılık yüklüyse):

- **plot_equity_by_regime:** Equity eğrisini rejim etiketine göre renklendirir; `outputs/research_results/plots/` altına kaydedilir.
- **plot_parameter_heatmap:** İki parametreye göre robustness_score ısı haritası.
- **plot_robustness_surface:** Aynı iki parametre için contour/yüzey grafiği.

Grafikler hafif tutulur; ek ağır bağımlılık eklenmez.

---

## Testler

- **Dosya:** `tests/test_robustness_analysis.py`
- **Kapsam:** Parametre robustness hesaplaması, rejim sınıflandırma mantığı (`detect_market_regimes`), stabilite skoru formülü, CSV yazma.
- Sentetik/küçük veri setleri kullanılır; uzun simülasyon gerekmez.

---

## Özet Sorular

- **Parametreler etrafında strateji sağlam mı?** → `parameter_robustness.csv` ve `robustness_score`.
- **Bull / bear / volatil rejimlerde performans farkı var mı?** → `regime_analysis.csv`.
- **Equity eğrisi ne kadar stabil?** → `stability_scores.csv` ve `stability_score`.

Bu üç çıktı, trading motoruna dokunmadan araştırma kalitesini artırmak için kullanılır.
