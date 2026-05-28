## Sinyal Frekansı Kalibrasyon Notları (v1)

### Eski varsayılanlar (fazla seyrek)

İlk kanonik yapılandırma kabaca şu parametreleri kullanıyordu:

- `breakout_lookback = 10`
- `volume_spike_multiplier = 1.5`
- `market_regime_filter = "qqq_above_sma200"`
- `relative_strength_filter = "rs_6m_positive"` (sert filtre)

Zaman içinde:

- RS sert filtresi **skorlayıcı faktöre** dönüştürüldü (`relative_strength_filter = "none"` + `rs_score`),
- Ancak yapılan frekans tanılama çalışmaları (`signal_frequency_diagnostic`) sonucunda:
  - Bu kombinasyonun hâlâ **overly_sparse** sınıfında kaldığı,
  - 20 günlük pencerelerde çok az gün sinyal ürettiği görüldü.

### Yeni kaide yapılandırma (paper trading baseline)

Son kalibrasyon turunda, sadece breakout ve hacim katmanlarını gevşeterek en dengeli ve muhafazakâr yapılandırma seçildi:

- `breakout_lookback = 10`
- `volume_spike_multiplier = 1.2`
- `market_regime_filter = "neutral_and_bullish"`
- `relative_strength_filter = "none"`  (RS yalnızca skor)
- `trend_quality_filter = "none"`

Bu kombinasyon:

- Günlük sinyal frekansını **kullanılabilir** seviyeye çıkarıyor,
- Yine de hacim şartını tamamen kaldırmadan veya breakout penceresini aşırı kısaltmadan
  göreceli disiplinini koruyor,
- `signal_frequency_diagnostic` çıktılarında:
  - `selectivity_classification` tarafında **nearly_inactive / overly_sparse** bölgesinden uzaklaşıp
    **moderately_selective** bandına yaklaşan,
  - Ortalama günlük final sinyal sayısı ~1–3 aralığında kalan
  bir davranış sergiliyor.

Bu nedenle:

- **Günlük sinyal üretimi** (`daily_signal_generator`),
- **Paper trading pipeline** (`paper_trading_pipeline`),
- **Kanonik strateji backtest’i** (`canonical_strategy_runner`),
- **Sinyal frekansı tanılama aracı** (`signal_frequency_diagnostic`)

için bu yapılandırma artık varsayılan **paper trading baseline** olarak ayarlandı.

### Daha agresif / daha muhafazakâr varyantlar

- Daha **agresif** frekans istenirse:
  - `volume_spike_multiplier` değeri CLI üzerinden `1.0`–`1.1` gibi seviyelere çekilebilir,
  - Veya `breakout_lookback` kademeli olarak `5` seviyesine indirilebilir.
- Daha **muhafazakâr** (daha az trade) davranış istenirse:
  - `volume_spike_multiplier` tekrar `1.3`–`1.5` aralığına çıkarılabilir,
  - `market_regime_filter` `"qqq_above_sma200"` gibi daha sıkı bir rejime alınabilir.

Tüm bu oynamalar:

- İlgili CLI bayrakları / fonksiyon parametreleri değiştirilerek yapılabilir,
- Varsayılanlar yalnızca **başlangıç noktası** olarak düşünülmelidir; keşif ve deneyler
  için ayrı senaryo dosyaları veya `signal_frequency_diagnostic` kullanılmaya devam edilmelidir.

