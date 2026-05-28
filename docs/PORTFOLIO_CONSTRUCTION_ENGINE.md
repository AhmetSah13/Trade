# Portfolio Construction Engine v1

## Amaç

`portfolio_construction_engine.py` modülü, strateji filtrelerinden ve sinyal kalite filtresinden geçen
aday sinyaller arasından:

- **hangilerinin portföye gireceğini**,
- **öncelik sırasını**,
- **hedef ağırlık / sermaye tahsisini**,
- **çeşitlendirme kısıtları altında seçim davranışını**

deterministik (kural tabanlı) şekilde belirlemek için tasarlanmıştır.

Bu katman, “çok sinyal var ama kapasite sınırlı” problemine çözüm getirir.

## Nerede Devreye Girer?

Önerilen akış (v1):

```text
ham sinyaller
→ sinyal kalite filtresi (Signal Quality Engine)
→ portföy inşası (Portfolio Construction Engine)
→ risk kontrolleri / execution
```

Bu repo içinde v1 entegrasyon:

- `daily_signal_generator.py`: günlük sinyal çıktısı için seçim / tahsis alanları üretilir (opsiyonel).
- `paper_trading_pipeline.py`: portföy state güncellemeden önce seçim yapılabilir (varsayılan kapalı).

## Modül ve Arayüzler

Dosya: `src/portfolio_construction_engine.py`

Ana fonksiyonlar:

- `rank_portfolio_candidates(candidates_df, cfg=None) -> pd.DataFrame`
  - `allocation_score` üretir, deterministik sıralar.
- `construct_portfolio(candidates_df, cfg=None) -> (out_df, summary)`
  - kapasite + diversifikasyon ile seçer, `selected_flag` ve hedef tahsis alanlarını üretir.
- `allocate_positions(selected_df, cfg=None) -> pd.DataFrame`
  - seçilenlere `target_weight` ve `target_capital` atar.

Konfigürasyon sınıfı:

- `PortfolioConstructionConfig`

## Ranking Mantığı (allocation_score)

Engine, mevcut sistemde zaten bulunan (veya sinyal kalite motorunun ürettiği) kolonlardan yararlanır:

- `quality_score` (0–1, Signal Quality Engine üretir)
- `edge_score` (0–1, varsa; Edge Discovery çıktılarıyla zenginleştirilebilir)
- `ranking_score` (mevcut strateji ranking skoru)
- `breakout_strength`
- `volume_ratio`
- `trend_strength`

`allocation_score` şu normalize edilmiş bileşenlerle hesaplanır:

- quality: doğrudan `quality_score`
- edge: doğrudan `edge_score` (yoksa 0)
- ranking_norm: `ranking_score` için min-max normalize
- breakout_norm: `breakout_strength / 0.03` (3% iyi kabul)
- volume_norm: `volume_ratio / 3.0` (3x iyi kabul)
- trend_norm: `(trend_strength - 1.0) / 0.08` (1.08 iyi kabul)

Varsayılan ağırlıklar (`PortfolioConstructionConfig`):

- `w_quality = 0.45`
- `w_edge = 0.15`
- `w_ranking = 0.20`
- `w_breakout = 0.10`
- `w_volume = 0.05`
- `w_trend = 0.05`

Toplam 1 olmak zorunda değildir; engine ağırlıkları normalize eder.

Deterministik tie-breaker:

1. `allocation_score` (azalan)
2. `quality_score` (azalan)
3. `ranking_score` (azalan)
4. `ticker` (artan)

## Kapasite Kontrolü

- `max_positions`: portföye alınabilecek maksimum aday sayısı.
- Kapasite dolunca kalan adaylar:
  - `rejected_by_capacity = True`
  - `selection_reason = "kapasite_doldu"`

Ek güvenlik:

- `min_quality_score` (opsiyonel):
  - Bu eşik altındaki adaylar kapasite düşüşü gibi işaretlenir:
    - `selection_reason = "min_quality_score_altinda"`

## Çeşitlendirme Mantığı (v1)

V1’de pratik bir çeşitlendirme kuralı eklidir:

- **Sektör başına maksimum aday** (`max_per_sector`)

Sektör bilgisi, aday DataFrame’inde varsa otomatik kullanılır.
Aranan olası kolon isimleri:

- `sector`, `Sector`, `gics_sector`, `GICS_Sector`

Sektör kolonu yoksa:

- Çeşitlendirme kuralı devre dışı kalır (fallback).

Sektör limiti aşılırsa:

- `rejected_by_diversification = True`
- `selection_reason = "sektor_limiti_<SEKTOR>"`

## Allocation (Tahsis) Mantığı

`allocation_mode` seçenekleri:

1. `equal_weight`
   - Her seçilen aday için `target_weight = 1 / max_positions`
2. `score_weighted`
   - `allocation_score` oranında ağırlıklandırma:
     - `target_weight = allocation_score / sum(allocation_score)`

`target_capital`:

- `target_capital = target_weight * available_capital`

Paper trading için `available_capital` tipik olarak `1.0` (normalize) veya `INITIAL_CAPITAL`.

## Üretilen Çıktı Alanları

Tüm adaylar için:

- `portfolio_rank`
- `allocation_score`
- `selected_flag`
- `rejected_by_capacity`
- `rejected_by_diversification`
- `target_weight`
- `target_capital`
- `selection_reason`

Ek olarak `construct_portfolio` summary döndürür:

- `total_candidates`
- `selected`
- `dropped_by_capacity`
- `dropped_by_diversification`
- `allocation_mode`
- `max_positions`
- `max_per_sector`
- `sector_column_used`
- `selected_tickers`

## Nasıl Açılır / Kapatılır?

### Günlük sinyal üretimi (`daily_signal_generator.py`)

Yeni bayraklar:

- `--use-portfolio-construction`
- `--portfolio-construction-mode` (`equal_weight` / `score_weighted`)
- `--portfolio-max-per-sector`

