# Signal Quality Engine v1

## Amaç

`signal_quality_engine.py` modülü, mevcut strateji mantığını değiştirmeden:

- günlük / araştırma sinyallerini **kalite skoruna** göre derecelendirmek,
- gürültülü / zayıf setupları **erken aşamada eleyebilmek**,
- portföy / risk / execution katmanına giden sinyallerin daha **seçici ve tutarlı** olmasını sağlamak
amacıyla tasarlanmıştır.

Bu sürüm:

- yalnızca mevcut veri ve indikatörleri kullanır,
- deterministik ve açıklanabilir kural setlerine dayanır,
- broker / canlı trading entegrasyonu eklemez.

## Dosya ve Arayüzler

- Modül: `src/signal_quality_engine.py`
- Ana fonksiyonlar:
  - `score_signals(df, cfg=None) -> pd.DataFrame`
  - `apply_signal_quality_filter(df, cfg=None) -> (accepted_df, rejected_df, stats)`
  - `evaluate_signal_quality(df, use_filter=True, min_quality_score=0.5) -> (accepted_df, rejected_df, stats)`

Ek olarak:

- Konfigürasyon veri sınıfı: `SignalQualityConfig`

```python
from src.signal_quality_engine import (
    SignalQualityConfig,
    score_signals,
    apply_signal_quality_filter,
    evaluate_signal_quality,
)
```

## Skorlama Mantığı

V1 motoru, sinyal DataFrame'inde halihazırda bulunan kolonları kullanır:

- `breakout_strength`
- `volume_ratio`
- `trend_strength` (Close / SMA50 oranı)
- `market_regime_pass`
- `relative_strength_pass`

Her satır için aşağıdaki alt faktör skorları hesaplanır:

1. **Piyasa rejimi ve göreli güç (context)**
   - `market_regime_pass` ve `relative_strength_pass` birleşiminden **0.0 – 1.0** arası skor.
   - Her ikisi de `True` → güçlü bağlam (`1.0`).
   - Sadece biri `True` → orta bağlam (`~0.6`).
   - İkisi de `False` → zayıf bağlam (`~0.2`).
   - Sert ret ayarları:
     - `hard_reject_on_regime_fail`
     - `hard_reject_on_relative_strength_fail`

2. **Breakout kalitesi (`breakout_strength`)**
   - Negatif veya `min_breakout_strength` altı: skor `0.0`, sebep: `breakout_yok_veya_negatif`.
   - Küçük ama anlamlı kırılmalar:
     - `>= 3%` → `1.0`
     - `1.5% – 3%` → `0.7`
     - Daha küçük pozitif → `~0.4`
   - Aşırı gap:
     - `>= 8%` üstü için ceza, sebep: `asiri_gap_breakout`.

3. **Hacim kalitesi (`volume_ratio`)**
   - Beklenen anlam: bugünkü hacim / ortalama hacim (örn. 20 günlük).
   - `volume_ratio < min_volume_ratio`:
     - skor düşük,
     - sebep: `yetersiz_hacim_spike` ve `hacim_kalitesi_dusuk`.
   - `>= 3.0` → `1.0`
   - `2.0 – 3.0` → `0.8`
   - `min_volume_ratio – 2.0` → `0.5`
   - Altı → `0.1`

4. **Trend sağlığı (`trend_strength`)**
   - Beklenen anlam: Close / SMA50 oranı.
   - `< 1.0` (SMA50 altı) → skor `0.0`, sebep: `fiyat_sma50_altinda`.
   - `>= 1.08` → `1.0`
   - `1.04 – 1.08` → `0.8`
   - `1.02 – 1.04` → `0.6`
   - `1.0 – 1.02` → `0.4`

### Toplam Quality Score

Alt faktörler tek bir **quality_score**'a indirgenir:

- `quality_score = 0.35 * ctx + 0.25 * breakout + 0.25 * volume + 0.15 * trend`

ve ek alanlar üretilir:

- `quality_score`
- `quality_bucket` (`HIGH` / `MEDIUM` / `LOW`)
- `quality_ctx_score`
- `quality_breakout_score`
- `quality_volume_score`
- `quality_trend_score`
- `quality_soft_reasons` (noktalı virgülle ayrılmış string)
- `quality_raw_reject_reasons` (filtre açısından sert ret nedenleri)

Bucket kuralları:

- `>= 0.8` → `HIGH`
- `0.5 – 0.8` → `MEDIUM`
- `< 0.5` → `LOW`

## Çıktı Alanları

Sinyal satırları, orijinal kolonlara ek olarak aşağıdaki alanları alır:

- `quality_score`: 0–1 arası genel kalite skoru.
- `quality_bucket`: `HIGH`, `MEDIUM` veya `LOW`.
- `quality_ctx_score`: rejim + göreli güç alt skoru.
- `quality_breakout_score`: breakout kalitesi.
- `quality_volume_score`: hacim kalitesi.
- `quality_trend_score`: trend sağlığı.
- `quality_soft_reasons`: bilgilendirici ama tek başına ret sebebi olmayan metinler.
- `quality_raw_reject_reasons`: sert ret kurallarından gelen nedenler.
- `reject_flag`: (sadece filtre aktifken) bu sinyalin elenip elenmediği.

Ek olarak özet istatistikler:

- `total_signals`
- `accepted_signals`
- `rejected_signals`
- `avg_quality_score_all`
- `avg_quality_score_accepted`
- `reject_reasons_counts` (sebep → adet sözlüğü)

## Entegrasyon Noktası

V1 entegrasyonu **günlük sinyal üretim hattına** eklenmiştir:

- Modül: `src/daily_signal_generator.py`
- Akış:

```text
ham sinyaller (ranked_signals, Trade tabanlı)
→ signals_to_dataframe(...)
→ evaluate_signal_quality(...)
→ kabul edilen sinyaller CSV / rapor / JSON çıktısına gider
```

Kullanılan fonksiyon:

```python
accepted_df, rejected_df, stats = evaluate_signal_quality(
    df,
    use_filter=use_signal_quality_filter,
    min_quality_score=min_quality_score,
)
```

### CLI Parametreleri

`daily_signal_generator` için yeni argümanlar:

- `--use-signal-quality-filter`
  - Varsayılan: **kapalı**.
  - Aktifken düşük kaliteli sinyaller elenir.
- `--min-quality-score`
  - Varsayılan: `0.5`.
  - `quality_score` bu eşiğin altındaysa sinyal ek bir sebeple elenir (`toplam_kalite_skoru_yetersiz`).

### Çıktı Güncellemeleri

`write_signal_outputs` artık:

- CSV'de kalite kolonlarını yazar.
- Markdown raporda:
  - ham / kabul edilen / elenen sinyal sayısı,
  - ortalama kalite skorları,
  - en sık görülen ret nedenleri,
  - Top 5 sinyal tablosunda `quality_score` ve `quality_bucket` alanlarını
gösterir.
- JSON çıktısında:
  - `accepted_signals`, `rejected_signals`,
  - kalite istatistikleri ve ret nedenlerini içerir.

## Nasıl Etkinleştirilir?

### CLI ile

```bash
python -m src.daily_signal_generator ^
  --ticker-file data/tickers_nasdaq100.txt ^
  --period 5y ^
  --use-signal-quality-filter ^
  --min-quality-score 0.6
```

### Programatik Kullanım

`generate_signals_dataframe` fonksiyonuna ek parametreler:

```python
from src.daily_signal_generator import generate_signals_dataframe

df_signals = generate_signals_dataframe(
    {
        "ticker_file": "data/tickers_nasdaq100.txt",
        "market_regime_filter": "qqq_above_sma200",
        "relative_strength_filter": "rs_6m_positive",
        "use_signal_quality_filter": True,
        "min_quality_score": 0.6,
    }
)
```

Bu durumda dönen DataFrame:

- kalite filtresini **geçen** sinyalleri içerir,
- kalite kolonları (`quality_score`, `quality_bucket`, vb.) ile zenginleştirilmiştir.

## Varsayılan Ayarlar ve Geriye Dönük Uyum

- Varsayılan olarak:
  - `use_signal_quality_filter = False`
  - `min_quality_score = 0.5`
- Yani:
  - Mevcut pipeline'lar, bu ayarları değiştirmeden çalıştırıldığında **eski davranış korunur** (sadece ek kolonlar gelir).
  - Filtreyi aktif etmek bilinçli bir tercih gerektirir.

## Limitasyonlar (v1)

- Sadece **günlük sinyal hattına** entegredir; diğer araştırma / backtest raporları kalite skorunu doğrudan kullanmaz.
- Kullanılan faktörler:
  - breakout, hacim, trend, rejim ve göreli güç bayrakları ile sınırlıdır.
- Fiyat davranışı, volatilite yapısı, çok zaman dilimli teyitler gibi daha karmaşık kalite sinyalleri henüz yoktur.
- Sadece **long breakout / momentum** türü setuplar için tasarlanmıştır; farklı strateji tipleri için ayrı konfigürasyon gerekebilir.

## Sonraki Önerilen Geliştirmeler

- Göreli güç metriklerinin (örn. `rs_3m_vs_spy`, `rs_6m_vs_spy`) doğrudan sayısal skorlamaya dahil edilmesi.
- Volatilite ve ATR bazlı:
  - aşırı streç / normalizasyon metrikleri,
  - stop mesafesi uyumluluğu.
- Çoklu zaman dilimi teyidi:
  - günlük + haftalık trend uyumu.
- Varyant stratejiler için farklı `SignalQualityConfig` profilleri:
  - kısa vadeli breakout,
  - daha yavaş momentum / trend devam stratejileri.
- Paper trading ve backtest çıktılarıyla:
  - kalite bucket'larına göre performans ayrıştırması (örn. sadece `HIGH` sinyallerle backtest).

