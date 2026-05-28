# Ranking Research

## Neden ranking önemli?

Portföy katmanında **max_positions** sınırı vardır: Aynı gün birden fazla geçerli kırılım sinyali oluştuğunda yalnızca bir kısmı slot alabilir. **Hangi sinyallerin öncelik alacağı** portföy getirisini ve drawdown’u doğrudan etkiler. Bu modül, farklı sıralama (ranking) yöntemlerini aynı strateji ve evrende test ederek hangisinin daha iyi portföy sonucu verdiğini araştırır.

---

## Test edilen ranking modları

| Mod | Açıklama |
|-----|----------|
| **alphabetical** | Deterministik baseline: tüm adaylara aynı skor (0); sıra giriş tarihi ve ticker alfabetik. |
| **breakout_strength** | Kırılım gücü: `(Close - PrevHigh20) / PrevHigh20`. Kapanış kırılım seviyesinin ne kadar üstünde? |
| **volume_spike_strength** | Hacim oranı: `Volume / PrevAvgVolume20`. Göreli hacim ne kadar yüksek? |
| **momentum_strength** | Trend gücü: `Close / SMA50`. Fiyat trend çizgisinin ne kadar üstünde? |
| **combined_score** | Eşit ağırlıklı birleşik skor: `(breakout_strength + volume_ratio + trend_strength) / 3`. |

Skorlar `scoring.compute_ranking_score` ve backtest sırasında `entry_row` üzerindeki `breakout_strength`, `volume_ratio`, `trend_strength` kolonlarından hesaplanır. Portföy katmanı adayları `(entry_date, -ranking_score, ticker)` ile sıralar; yüksek skor önce slot alır.

---

## Skor tanımları (mevcut veri yapısı)

- **breakout_strength:** `(Close - PrevHigh20) / PrevHigh20` (indicators)
- **volume_ratio / volume_spike_strength:** `Volume / PrevAvgVolume20` (indicators)
- **trend_strength / momentum_strength:** `Close / SMA50` (indicators)

Eksik veya NaN değerler sıfır kabul edilir; sıralama deterministiktir.

---

## Sınırlamalar

- Sadece mevcut indikatörler (PrevHigh20, PrevAvgVolume20, SMA50) kullanılır; ek veri veya harici API yok.
- Aynı evren ve periyot üzerinde çalışır; out-of-sample veya walk-forward bu modülde yok.
- Sonuçlar tek periyoda aittir; farklı dönemlerde ranking kalitesi değişebilir.

---

## Örnek CLI kullanımı

```powershell
# Varsayılan modlar (alphabetical, breakout_strength, volume_spike_strength, momentum_strength, combined_score)
python -m src.ranking_research --ticker-file data/tickers_nasdaq100.txt --period 5y --max-positions 5 --position-sizing equal_weight

# Belirli mod alt kümesi
python -m src.ranking_research --ticker-file data/tickers_semiconductors.txt --ranking-modes alphabetical breakout_strength volume_spike_strength combined_score

# Çıktı yolları
python -m src.ranking_research --output-csv outputs/ranking_research_summary.csv --output-report outputs/reports/ranking_research_report.md
```

---

## Çıktılar

- **outputs/ranking_research_summary.csv:** Her ranking modu için bir satır; ranking_mode, ticker_file, period, strategy_mode, max_positions, position_sizing, total_trades, skipped_trades_due_to_full_capacity, win_rate, cumulative_return, max_drawdown, spy_return, excess_vs_spy, average_return_per_trade, average_holding_duration_days, average_concurrent_positions, utilization_ratio, dd_adjusted_score.
- **outputs/reports/ranking_research_report.md:** Strateji bağlamı, karşılaştırma tablosu, en iyi modlar (excess_vs_spy, dd_adjusted_score, cumulative_return’a göre), yorum ve verdict.

---

## Verdict mantığı

- En iyi ile en kötü mod arasında **excess_vs_spy** veya **dd_adjusted_score** farkı büyükse: “Ranking portföy sonucunu belirgin etkiliyor.”
- En iyi mod **breakout_strength** ise: “Breakout strength önceliklendirmek faydalı.”
- En iyi mod **volume_spike_strength** ise: “Hacim sinyali sıralama için bilgi taşıyor.”
- En iyi mod **combined_score** ise: “Çok faktörlü sıralama portföyü iyileştiriyor.”
- **alphabetical** en iyilerden biri ise: “Sıralama katkısı sınırlı olabilir.”
