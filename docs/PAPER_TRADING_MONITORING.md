# Paper Trading Monitoring v1

## Amaç

`paper_trading_monitor.py` modülü, paper trading pipeline çıktılarından:

- günlük **pipeline özeti**,
- **sinyal hunisi**,
- **portföy ve risk durumu**,
- **son dönem performans metrikleri**,
- ve **operasyonel uyarılar**

üreten bir monitoring / diagnostics katmanıdır.

Hedef:

- Paper trading sisteminin günlük olarak **izlenebilir**, **denetlenebilir** ve
  zayıf performans veya arıza durumlarında hızlıca **teşhis edilebilir** olmasıdır.

Bu sürüm:

- Sadece dosya çıktılarıyla çalışır; canlı emir göndermez.
- Dış veri kaynağı veya ML kullanmaz.

## Üretilen Dosyalar

Varsayılan olarak, paper trading state dizini (`outputs/paper_trading_pipeline`) altında:

1. **Günlük Markdown raporu**
   - `daily_monitor_report.md`
   - İnsan tarafından okunabilir, bölümlere ayrılmış günlük özet.

2. **JSON diagnostics**
   - `daily_monitor_report.json`
   - Programatik tüketim için ana metrikleri ve uyarıları içerir.

3. **Tarihçe CSV'si**
   - `monitor_history.csv`
   - Günlük özetlerden tek satırlık snapshot ekler; zaman serisi analizi için.

## Veri Kaynakları

Modül şu dosyaları (varsa) okur:

- `signals_today.csv`
  - Günlük seçilen sinyaller (paper_trading_pipeline çıktısı).
  - Opsiyonel kolonlar:
    - `selected_flag`
    - `rejected_by_capacity`
    - `rejected_by_diversification`
    - `risk_blocked`
    - `portfolio_rank`
    - `target_weight`, `target_capital`
- `portfolio_state.csv`
  - Açık pozisyonlar (ticker, entry_date, entry_price, holding_days).
- `paper_equity_tracker.csv`
  - `date`, `portfolio_value`, `spy_value`.
- `trade_history.csv`
  - Kapanan işlemler (`realized_return` veya `return_pct`).
- `daily_equity_curve.csv`
  - `equity` kolonu (portföy seviyesinde equity).
- `risk_state_history.csv`
  - (Varsa) son risk kararını ve nedenlerini içerir.

Eksik dosyalar, crash yerine **operasyonel uyarı** üretir.

## Konfigürasyon

Sınıf: `PaperMonitorConfig`

Temel alanlar:

- `enable_paper_monitoring: bool = True`
  - Monitoring katmanını aç/kapat.
- `recent_days_short: int = 5`
- `recent_days_long: int = 20`
  - Son kısa / uzun dönem performans pencereleri (trade sayısı bazında).

Dosya adları (paper_trading_pipeline ile uyumlu):

- `signals_today_csv = "signals_today.csv"`
- `portfolio_state_csv = "portfolio_state.csv"`
- `paper_equity_tracker_csv = "paper_equity_tracker.csv"`
- `trade_history_csv = "trade_history.csv"`
- `daily_equity_curve_csv = "daily_equity_curve.csv"`
- `risk_state_history_csv = "risk_state_history.csv"`

Çıktılar:

- `daily_report_md = "daily_monitor_report.md"`
- `daily_report_json = "daily_monitor_report.json"`
- `monitor_history_csv = "monitor_history.csv"`

## Ana Fonksiyonlar

Modül: `src/paper_trading_monitor.py`

### 1. `summarize_paper_trading_state(state_dir, cfg=None)`

Paper state dizininden:

- `signals_today.csv`
- `portfolio_state.csv`
- `paper_equity_tracker.csv`
- `trade_history.csv`
- `daily_equity_curve.csv`

dosyalarını okuyup tek bir `summary` dict’i üretir.

İçerdiği alt bölümler:

- `signal_funnel`
- `portfolio_state`
- `recent_metrics`
- `risk_decision` / `risk_reasons`
- `operational_warnings`
- `run_date`

### 2. `generate_daily_paper_trading_report(state_dir, cfg=None)`

Yapar:

1. `summarize_paper_trading_state` çağırır.
2. `daily_monitor_report.md` yazar.
3. `daily_monitor_report.json` yazar.
4. `monitor_history.csv` dosyasına bir satır ekler.

Fonksiyon, raporun ürettiği `summary` dict’ini de döner.

## Rapor İçeriği

### 1. Günlük pipeline özeti (Signal Funnel)

`signal_funnel` alanı şu sayıları içerir:

- `raw_signals`
- `quality_accepted`
- `quality_rejected` (v1’de 0; signals_today kalite sonrası çıktıyı temsil ediyor)
- `portfolio_selected`
- `portfolio_rejected_capacity`
- `portfolio_rejected_diversification`
- `risk_allowed`
- `risk_blocked`
- `executed_signals`

Bu sayede:

- Kalite filtresinin ne kadar sıkı olduğu,
- Portföy inşasının kaç adayı elediği,
- Risk motorunun kaç sinyali blokladığı,
- Fiilen kaç sinyalin işleme girdiği
tek bakışta görülebilir.

### 2. Portföy / exposure durumu

`portfolio_state`:

- `open_positions`: açık pozisyon sayısı (`portfolio_state.csv` üzerinden)
- `latest_equity`: son equity değeri (`daily_equity_curve.csv`’den)
- `current_drawdown`: `equity` serisinden hesaplanan güncel drawdown

### 3. Risk durumu

Son risk kararı, `risk_state_history.csv` varsa:

- `risk_decision`: `ALLOW` / `REDUCE` / `BLOCK` (veya `None`)
- `risk_reasons`: son kararın sebep listesi (noktalı virgül ayrıştırılarak)

### 4. Son performans metrikleri

`recent_metrics`:

- `short_win_rate`, `short_avg_return`, `short_trades`
  - Son `recent_days_short` trade penceresi için.
- `long_win_rate`, `long_avg_return`, `long_trades`
  - Son `recent_days_long` trade penceresi için.

Bu pencereler, trade sayısı bazında alınır (örneğin son 5 trade, son 20 trade).

### 5. Operasyonel uyarılar

`operational_warnings` listesi:

Örnek uyarılar:

- `eksik_veya_bos_dosya:signals_today.csv`
- `eksik_veya_bos_dosya:portfolio_state.csv`
- `bugun_sinyal_yok:signals_today_bos`
- `acik_pozisyon_yok:portfolio_state_bos`
- `paper_equity_tracker_guncel_degildir:5_gunden_eski`
- `son_kisa_donemde_trade_yok`

Amaç:

- Sistem bir şey üretmiyorsa bile **neden** üretmediğini (dosya eksikliği vs.) görebilmek.

### 6. Önerilen dikkat noktaları

Markdown raporunun sonunda:

- Eğer son günlerde hiç trade yoksa ve portföy boşsa:
  - Rejim filtresi, kalite filtresi veya risk motorunun
    tüm girişleri bloklayıp bloklamadığına bakılması önerilir.
- Eğer risk motoru `BLOCK` veriyorsa:
  - Drawdown ve son dönem performans metriklerinin detaylı incelenmesi önerilir.
- Aksi halde:
  - Sistemin çalıştığı ama yine de metriklerin düzenli takip edilmesi gerektiği hatırlatılır.

## Entegrasyon (Paper Trading Pipeline)

`paper_trading_pipeline.py` içinde, pipeline sonunda:

```python
monitor_cfg = PaperMonitorConfig(
    enable_paper_monitoring=True,
    recent_days_short=5,
    recent_days_long=20,
)
try:
    generate_daily_paper_trading_report(output_dir, monitor_cfg)
except Exception as exc:
    logger.warning("Paper trading monitor raporu üretilemedi: %s", exc)
```

Yani:

- Her paper trading çalıştırmasından sonra monitoring otomatik devreye girer.
- Hata durumunda pipeline’ı **çökertmez**, sadece log’a uyarı yazar.

## Limitasyonlar (v1)

- `raw_signals` vs `quality_accepted` ayrımı:
  - Şu an `signals_today.csv` kalite sonrası seçilmiş sinyalleri içerir;
    ham sinyal sayısı tam olarak bilinmez, bu yüzden v1’de `raw_signals` = `quality_accepted` kabulü yapılır.
- Risk kararı:
  - Yalnızca `risk_state_history.csv` mevcutsa son kararı gösterir.
- Benchmark karşılaştırmalı metrikler:
  - Şimdilik `paper_equity_tracker.csv` içindeki `spy_value` sadece bilgi amaçlı tutuluyor;
    detaylı benchmark-relative metrikler bu modülde hesaplanmıyor (gelecek sürümlere uygun bırakıldı).

## Özet

`paper_trading_monitor.py` sayesinde:

- Her gün paper trading sonucu **gözle görülebilir** bir rapora dönüşür.
- Sinyal → portföy → risk → trade akışının her adımında **kaç nesne** olduğunu görürsün.
- Eksik dosya / veri sorunları hızlıca ortaya çıkar.
- Kısa ve uzun dönem performans trendleri, `monitor_history.csv` üzerinden
  zaman içinde incelenebilir hale gelir.

