# Daily Signal Generator (Strategy v2)

## Amaç

Canonical Strategy v2 için **günlük bazda hangi ticker'larda giriş sinyali olduğunu** üretir. Bu modül, tam backtest çalıştırmadan:

- Son (veya seçilen) işlem gününde hangi hisselerin canonical v2 koşullarını sağladığını,
- Sinyallerin göreli öncelik sırasını (ranking_score),
- Temel sinyal feature’larını (breakout_strength, volume_ratio, trend_strength)

görmeyi sağlar. Bu, ileride kurulacak daily scanner / paper trading katmanının ilk yapı taşıdır.

---

## Canonical v2 varsayılanları

- `strategy_mode = breakout_volume_momentum_exit`
- `exit_mode = n_day_low_exit`
- `breakout_lookback = 10`
- `volume_spike_multiplier = 1.5`
- `holding_days = 20`
- `stop_loss = 0.06`
- `exit_lookback = 20`
- `max_positions = 5`
- `position_sizing = equal_weight`
- `ranking_mode = combined_score`
- `market_regime_filter = qqq_above_sma200`
- `relative_strength_filter = rs_6m_positive`
- `trend_quality_filter = none`
- `ticker_file = data/tickers_nasdaq100.txt`
- `period = 5y`

---

## Ne “geçerli sinyal” sayılır?

Belirlenen efektif tarihte (as-of-date veya veri setindeki son tarih), bir ticker şu koşulları sağlıyorsa geçerli sayılır:

1. **Breakout & hacim sinyali** (strateji tarafı):
   - `breakout_lookback=10` penceresinde tanımlı kırılım şartları sağlanmıştır (breakout sinyali).
   - `volume_spike_multiplier=1.5` ile uyumlu anlamlı hacim artışı vardır (volume_spike).
   - Bu mantık, backtest motorundaki aynı giriş kuralları (`get_all_candidate_trades`) üzerinden yeniden kullanılır.

2. **Yapısal filtreler** (structural filter tarafı):
   - `market_regime_filter = qqq_above_sma200` → QQQ kapanışı SMA200'ün üzerindedir.
   - `relative_strength_filter = rs_6m_positive` → Hissenin son ~6 aylık getirisi hem pozitif hem de SPY’ın 6 aylık getirisinden yüksektir.
   - `trend_quality_filter = none` → Şu an için ek trend kalitesi koşulu yoktur.

Tüm bu koşullar aynı gün için sağlanıyorsa hisse **geçerli günlük sinyal** listesine girer.

---

## Çıktı dosyaları

- `outputs/daily_signals.csv`
  - Her satır bir sinyal:
    - `signal_date`
    - `ticker`
    - `ranking_score`
    - `breakout_strength`
    - `volume_ratio`
    - `trend_strength`
    - `market_regime_pass`
    - `relative_strength_pass`
    - `trend_quality_pass`
    - `suggested_priority_rank`
    - `strategy_version`
    - `breakout_lookback`
    - `volume_spike_multiplier`
    - `market_regime_filter`
    - `relative_strength_filter`
    - `trend_quality_filter`
- `outputs/reports/daily_signal_report.md`
  - Strateji bağlamı, piyasa rejimi, sinyal özeti, top 5 sinyal ve tam sinyal tablosu.
- `outputs/daily_signals.json` (opsiyonel)
  - JSON formatında:
    - `signal_date`, `strategy_version`, `total_signals`, `filters`, `signals: [...]`

Eğer hiç sinyal yoksa, CSV yine header ile yazılır; raporda açıkça “bugün geçerli sinyal yok” ifadesi yer alır.

---

## Ranking davranışı

- Her sinyal için `ranking_score`, `scoring.compute_ranking_score` ile hesaplanır:
  - `ranking_mode = combined_score`
  - Feature’lar: `breakout_strength`, `volume_ratio`, `trend_strength`
- Sinyaller `ranking_score` azalan sırada sıralanır.
- Sıralamaya göre `suggested_priority_rank = 1, 2, 3, ...` atanır.
  - Bu alan, ileride portföy slot seçimi / paper-trading katmanında **öncelik sırası** olarak kullanılabilir.

---

## Örnek CLI kullanımı

Varsayılan canonical v2 ile, veri setindeki **son işlem günü** için:

```powershell
python -m src.daily_signal_generator
```

Belirli bir tarih için (eğer o gün yoksa, en yakın önceki işlem günü kullanılır):

```powershell
python -m src.daily_signal_generator `
  --ticker-file data/tickers_nasdaq100.txt `
  --period 5y `
  --as-of-date 2026-03-15
```

Çıktı yollarını özelleştirerek:

```powershell
python -m src.daily_signal_generator `
  --output-csv outputs/daily_signals_2026-03-15.csv `
  --output-report outputs/reports/daily_signal_report_2026-03-15.md
```

---

## Bilinen sınırlamalar

- Modül halen **araştırma/simülasyon** amaçlıdır; gerçek zamanlı veri veya broker entegrasyonu yoktur.
- Veri dönemi (`period`) yfinance veya sağlayıcı kısıtlarına tabidir; kısa period seçilirse bazı filtreler (özellikle 6m RS) hesaplanamayabilir.
- `max_positions` ve portföy kapasitesi burada **bilgi amaçlıdır**; günlük sinyal listesi, pozisyonların gerçekten açılacağını garanti etmez.


