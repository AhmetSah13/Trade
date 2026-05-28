## Amaç

Bu doküman, relatif güç (RS) mantığının sert filtreden **yumuşak skorlayıcı faktöre** dönüştürülmesini açıklar.

- Eski davranış: `relative_strength_filter = "rs_6m_positive"` tüm sinyalleri **geç / kal** şeklinde elerdi.
- Yeni davranış: RS, sinyalleri **sıralamak ve portföy tahsisinde ağırlıklandırmak** için kullanılan sürekli bir skor haline geldi.

Hedef: Aşırı seyrekleşmeyi azaltmak, daha fazla fırsatı görmeye devam ederken güçlü relatif güce sahip hisseleri yine de öne almak.

## RS skoru nasıl hesaplanıyor?

Yapısal filtre katmanında (`structural_filter_research._build_filter_columns`) her ticker için:

- 6 aylık getiri: `ret_6m`
- SPY 6 aylık getirisi: `spy_ret_6m`
- Relatif getiri:  
  \[
  rs\_6m\_vs\_spy = ret\_6m - spy\_ret\_6m
  \]

Bu relatif getiri \[-0.10, +0.10\] bandına kırpılır ve `0–1` aralığına lineer olarak haritalanır:

- \( rs \le -0.10 \Rightarrow rs\_score = 0.0 \)
- \( rs = 0 \Rightarrow rs\_score = 0.5 \)
- \( rs \ge +0.10 \Rightarrow rs\_score = 1.0 \)

Kod olarak:

```python
rs = d["rs_6m_vs_spy"].clip(lower=-0.10, upper=0.10)
rs = rs / 0.20 + 0.5
d["rs_score_6m"] = rs.clip(lower=0.0, upper=1.0).fillna(0.5)
d["rs_score"] = d["rs_score_6m"]
```

SPY verisi yoksa:

- `rs_6m_vs_spy = 0.0`
- `rs_score_6m = 0.5`
- `rs_score = 0.5` (nötr)

## Sert filtreden skorlamaya geçiş

### Önce

- Varsayılan: `relative_strength_filter = "rs_6m_positive"`
- `daily_signal_generator` ve `paper_trading_pipeline` içinde, `rs_6m_positive` sağlamayan ticker’lar **tamamen eleniyordu**.
- Sonuç: Birçok günde `final_signals_today = 0` → strateji **overly_sparse**.

### Şimdi

- Varsayılan: `relative_strength_filter = "none"`
- RS mantığı:
  - Sert filtre olarak **kullanılmıyor** (varsayılan).
  - Her sinyal satırında `rs_score` alanı üretiliyor.

Yapısal filtreler hâlâ isteğe bağlı:

- `relative_strength_filter` `"rs_3m_positive"` veya `"rs_6m_positive"` yapılırsa:
  - Eski sert filtre davranışı korunur.
  - Böylece, geriye dönük araştırmalar için aynı kombinasyonlar hâlâ test edilebilir.

## Sinyal DataFrame’inde RS alanı

`daily_signal_generator.filter_valid_signals_for_date` içinde:

- RS skoru satıra eklenir:

```python
rs_score = row.get("rs_score", 0.5)
...
{
    ...
    "ranking_score": ranking_score,
    "breakout_strength": breakout_strength,
    "volume_ratio": volume_ratio,
    "trend_strength": trend_strength,
    "rs_score": rs_score,
    ...
}
```

`signals_to_dataframe` şemasında da `rs_score` kolonu yer alır. Böylece:

- günlük sinyal CSV’lerinde,
- kalite motorunda,
- portföy inşa motorunda

RS skoru erişilebilir durumdadır.

## Ranking mantığında RS kullanımı

`daily_signal_generator.rank_signals` fonksiyonu, artık **iki bileşenli** bir sıralama skoru kullanır:

- `ranking_score`: mevcut breakout / hacim / trend tabanlı skor
- `rs_score`: 0–1 arası relatif güç skoru

Birleştirme:

```python
weight_rs = RS_RANKING_WEIGHT  # varsayılan 0.30
weight_rank = 1.0 - weight_rs
score = weight_rank * ranking_score + weight_rs * rs_score
```

- Varsayılan: `RS_RANKING_WEIGHT = 0.30`
  - `%70` ağırlık mevcut ranking mantığına
  - `%30` ağırlık relatif güç skoruna gider.

Bu sayede:

- Sert şekilde elenen hisseler artık **sinyal setinde kalır**,
- Ancak yüksek RS’ye sahip olanlar **ön sıralara** taşınır.

## Portföy inşa motorunda RS kullanımı

`portfolio_construction_engine.PortfolioConstructionConfig` içine yeni bir ağırlık eklendi:

- `w_rs: float = 0.05`

`rank_portfolio_candidates` içinde:

- `rs_score` kolonu 0–1 bandında beklenir.
- Yoksa nötr değer olarak `0.5` kullanılır.
- Toplam `allocation_score` içinde küçük bir payla değerlendirilir:

```python
allocation_score = (
    w_quality * quality
    + w_edge * edge
    + w_ranking * ranking_norm
    + w_breakout * breakout_norm
    + w_volume * volume_norm
    + w_trend * trend_norm
    + w_rs * rs_series
)
```

Ağırlıkların tamamı normalize edilir; dolayısıyla:

- `w_rs` artırılırsa relatif güç portföy seçiminde daha belirleyici hale gelir.

## Geriye dönük uyumluluk ve eksik RS verisi

- Eğer `rs_score` kolonu yoksa:
  - Sinyal sıralamasında `rs_score` yerine nötr `0.5` kullanılır.
  - Portföy inşasında yine nötr `0.5` alınır.
- Böylece:
  - Eski CSV’ler veya RS hesaplanmamış veri setleri **çökmeksizin çalışmaya devam eder**.

Sert filtre kullanmak hala mümkün:

- `relative_strength_filter` `"rs_3m_positive"` veya `"rs_6m_positive"` yapılırsa:
  - `_build_entry_mask_for_config` içinde RS maskesi yeniden devreye girer.

## Ağırlıkları nasıl ayarlamalı?

- **Daha seçici RS etkisi için:**
  - `RS_RANKING_WEIGHT` → 0.3–0.5 aralığı makul.
  - `w_rs` → 0.05–0.15 aralığı makul.
- **RS etkisini azaltmak için:**
  - `RS_RANKING_WEIGHT` → 0.1 veya 0.0
  - `w_rs` → 0.0 (portföy inşasında RS etkisini kapatır)

Önerilen başlangıç:

- `RS_RANKING_WEIGHT = 0.30`
- `w_rs = 0.05`

Bu ayar, RS’yi:

- sinyal ve portföy sıralamasında **önemli ama tek belirleyici olmayan** bir faktör
  yapar.

## Sinyal frekansına etkisi (niteliksel)

Bu değişiklikle:

- Daha önce `rs_6m_positive` nedeniyle sıfır sinyalli günler **büyük ölçüde azalır**.
- Zayıf relatif güce sahip ama yapısal olarak düzgün (breakout + hacim + trend) hisseler:
  - artık tamamen elenmez,
  - ancak sıralamada ve portföy tahsisinde **arkalarda** kalır.
- Güçlü RS’ye sahip hisseler ise:
  - hem ranking skoru, hem de `allocation_score` içinde ekstra puan alır,
  - bu yüzden kapasite kısıtlı günlerde portföye girme ihtimalleri artar.

Sonuç:

- Strateji **daha fazla fırsat** görür,
- Ama sermaye tahsisi yine **göreceli olarak daha güçlü** hisseleri tercih eder.

