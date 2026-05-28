# Signal Frequency Research

## Neden sinyal frekansı önemli?

Strateji çok seçici olduğunda **çok az sinyal** üretilir; portföydeki slotlar çoğu gün boş kalır (düşük **utilization**). Ranking seçimi ve slot rekabeti bu durumda neredeyse devreye girmez; “hangi sinyali seçelim?” sorusu anlamını yitirir. Tersine, giriş filtreleri çok gevşetilirse sinyal sayısı artar ama **kalitesiz sinyaller** (gürültü) edge’i bozabilir. Bu modül, **sinyal sıklığını** değiştiren parametreleri (breakout_lookback, volume_spike_multiplier) grid olarak test ederek:

- Stratejinin şu an **fazla kısıtlayıcı** olup olmadığını,
- Sinyal sayısı ve portföy kullanımı artırılırken **edge’in korunup korunmadığını**

cevaplamaya çalışır.

---

## Test edilen parametreler

| Parametre | Varsayılan | Grid (varsayılan) | Etkisi |
|-----------|------------|-------------------|--------|
| **breakout_lookback** | 20 | 10, 15, 20 | Düşük → daha kısa pencerede kırılım; daha fazla sinyal. |
| **volume_spike_multiplier** | 2.0 | 1.2, 1.5, 2.0 | Düşük → daha düşük hacim eşiği; daha fazla sinyal. |

Diğer strateji ayarları (holding_days, stop_loss, exit_lookback, max_positions, position_sizing, ranking_mode) sabit tutulur; sadece sinyal frekansı sürücüleri değiştirilir.

---

## Frekans metrikleri

- **total_candidate_trades:** Slot filtrelemesi öncesi tüm aday trade sayısı.
- **accepted_trades:** Portföy simülasyonunda gerçekten slot alan trade sayısı.
- **skipped_trades_due_to_full_capacity:** Aynı gün slot doluluğu nedeniyle reddedilen trade sayısı.
- **slot_pressure_ratio:** `skipped_trades_due_to_full_capacity / total_candidate_trades`. Yüksekse slot kısıtı aktif; ranking seçimi önem kazanır.
- **same_day_competing_signal_days:** Aynı günde birden fazla aday sinyal olan gün sayısı.
- **average_signals_per_active_day:** `total_candidate_trades / (sinyal olan gün sayısı)`.

---

## Slot pressure kavramı

**Slot pressure**, portföydeki pozisyon limiti (max_positions) nedeniyle **reddedilen sinyallerin oranıdır**. Sıfıra yakınsa neredeyse tüm adaylar kabul ediliyor; ranking ve slot seçimi az etkili demektir. Oran yükseldikçe “hangi sinyale slot verelim?” sorusu öne çıkar; ranking modu ve skorlar portföy sonucunu daha çok etkiler.

---

## Yorum rehberi

- **total_candidate_trades** düşük, **slot_pressure_ratio** ve **same_day_competing_signal_days** sıfıra yakınsa: Strateji seyrek sinyal üretiyor; ranking araştırması sınırlı fayda sağlayabilir.
- **utilization_ratio** düşükse: Portföy çoğu gün boşta; sinyal sıklığını artırmak (daha gevşek lookback veya volume çarpanı) faydalı olabilir.
- Gevşek parametreler **total_candidate_trades**’ı artırıp **excess_vs_spy** veya **dd_adjusted_score**’u belirgin düşürüyorsa: Ek sinyaller gürültü ekliyor olabilir.
- Orta bir bölgede (ör. breakout_lookback=15, volume_spike_multiplier=1.5) hem utilization hem performans iyileşiyorsa: Sinyal yoğunluğunda bir **tatlı nokta** olabilir.

---

## Örnek CLI kullanımı

```powershell
# Varsayılan grid (breakout_lookbacks: 10 15 20, volume_spike_multipliers: 1.2 1.5 2.0)
python -m src.signal_frequency_research --ticker-file data/tickers_nasdaq100.txt --period 5y --max-positions 5 --position-sizing equal_weight --ranking-mode combined_score

# Özel grid
python -m src.signal_frequency_research --ticker-file data/tickers_nasdaq100.txt --period 5y --breakout-lookbacks 10 15 20 --volume-spike-multipliers 1.2 1.5 2.0

# Çıktı yolları
python -m src.signal_frequency_research --output-csv outputs/signal_frequency_research_summary.csv --output-report outputs/reports/signal_frequency_research_report.md
```

---

## Çıktılar

- **outputs/signal_frequency_research_summary.csv:** Her parametre kombinasyonu (breakout_lookback × volume_spike_multiplier) için bir satır; ticker_file, period, strategy_mode, max_positions, position_sizing, ranking_mode, breakout_lookback, volume_spike_multiplier, total_candidate_trades, accepted_trades, skipped_trades_due_to_full_capacity, slot_pressure_ratio, same_day_competing_signal_days, average_signals_per_active_day, total_trades, win_rate, cumulative_return, max_drawdown, spy_return, excess_vs_spy, average_return_per_trade, average_holding_duration_days, average_concurrent_positions, utilization_ratio, dd_adjusted_score.
- **outputs/reports/signal_frequency_research_report.md:** Strateji bağlamı, tam karşılaştırma tablosu, sinyal frekansı ve performans sıralamaları, yorum ve verdict (çok kısıtlayıcı / gürültü artışı / tatlı nokta / hâlâ seyrek).
