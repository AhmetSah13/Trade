# Edge Discovery Engine v1

## Amaç

`edge_discovery_engine.py` modülü, mevcut senaryo / deney çıktılarından (özellikle
`outputs/experiments/scenario_runs_summary.csv`) yararlanarak:

- strateji + parametre kombinasyonlarını **çok boyutlu bir "edge_score"** ile puanlamak,
- sadece ham getiriye değil, **risk**, **istikrar**, **walk-forward başarısı** ve **rejim dayanıklılığı**
  gibi boyutlara bakmak,
- aşırı uyumlanmış (overfit) yapıların önüne geçip **daha sağlam** stratejileri öne çıkarmak

amacıyla tasarlanmıştır.

Bu sürüm:

- Strateji mantığını, backtest motorunu veya veri hattını değiştirmez.
- Yeni bir veri kaynağı veya ML kütüphanesi eklemez.
- Tamamen **deterministik ve açıklanabilir** kural setlerine dayanır.

## Girdi Beklentisi

Ana girdi, senaryo koşularından gelen özet CSV'dir:

- Önerilen dosya: `outputs/experiments/scenario_runs_summary.csv`

Bu CSV, `experiment_runner` ve senaryo motoru tarafından üretilen satırları içerir.
Tipik kolonlar:

- `scenario_name`
- `source_config_file`
- `experiment_name`
- `ticker_file`
- `period`
- `total_tickers`
- `successful_downloads`
- `evaluated_tickers`
- `non_zero_score_tickers`
- `total_trades`
- `win_rate`
- `average_return`
- `cumulative_return`
- `max_drawdown`
- `spy_return`
- `excess_return_vs_spy`
- `universe_label`
- `strategy_mode`
- `holding_days`
- `stop_loss`
- `breakout_lookback`
- `volume_spike_multiplier`
- `walk_forward_split_date`
- `discovery_cumulative_return`
- `validation_cumulative_return`
- `discovery_excess_vs_spy`
- `validation_excess_vs_spy`
- `discovery_total_trades`
- `validation_total_trades`

Edge Discovery Engine, bu kolonların mümkün olduğunca fazlasını kullanır; eksik olanlar varsa
ilgili skorlar nötr/konservatif değerlere düşer.

## Skorlama Bileşenleri

Edge skoru, beş alt faktör üzerinden hesaplanır:

- `return_score`
- `risk_score`
- `stability_score`
- `walk_forward_score`
- `regime_score`

ve sonunda:

- `edge_score` (0–1 arası birleşik skor)

### 1. Return Quality (`return_score`)

Fonksiyon: `_compute_return_score`

Kullanılan metrikler:

- `cumulative_return`
- `excess_return_vs_spy`
- `win_rate`

Mantık (özet):

- **Excess vs SPY**:
  - `target_excess_return` (varsayılan: `%20`) referans alınır.
  - `excess / target_excess_return` lineer ölçeklenir, `0–1` aralığına kırpılır.
- **Win rate**:
  - `%50` → ~0
  - `%65+` → ~1
  - Arası lineer normalize edilir.
- **Cumulative return**:
  - `0–0.30` arası pozitif katkı, `0.30+` iyi kabul edilir.

Bu üç parça:

- `return_score = 0.5 * excess_score + 0.3 * win_score + 0.2 * cum_score`

### 2. Risk Quality (`risk_score`)

Fonksiyon: `_compute_risk_score`

Kullanılan metrik:

- `max_drawdown` (negatif beklenir)

Mantık:

- `target_max_drawdown` (varsayılan: `-%25`) referans alınır.
- `dd_ratio = 1 - |dd| / |target_dd|`
  - `dd = -0.25` → ~0.5
  - `dd = -0.10` → ~0.9
  - `dd = -0.5` → 0 civarı
- `risk_score = clip01(dd_ratio)`

Yani:

- Daha sığ drawdown → daha yüksek skor.
- Aşırı derin drawdown → düşük skor.

### 3. Parametre İstikrarı (`stability_score`)

Fonksiyon: `_compute_stability_score`

Kümelendirme:

- Aynı **senaryo bağlamında** gruplar oluşturulur:
  - `scenario_name`
  - `ticker_file`
  - `period`
  - `strategy_mode`

Her grup içinde:

- `excess_return_vs_spy` değerlerinin medyanı ve std'i alınır.
- İlgili satırın `excess_return_vs_spy` değeri,
  - grubun medyanına uzaklığına (z-skoru) göre derecelendirilir.

Kaba kural:

- `z ≤ 0.5` → `1.0`
- `0.5 < z ≤ 1.0` → `0.8`
- `1.0 < z ≤ 1.5` → `0.6`
- `1.5 < z ≤ 2.0` → `0.4`
- `> 2.0` → `0.2`

Eğer grup tek satırdan oluşuyorsa:

- `stability_score ≈ 0.5` (nötr)

Eğer std ≈ 0 ise (tüm parametreler çok benzer sonuçlar veriyorsa):

- `stability_score = 1.0` (yüksek istikrar)

### 4. Walk-Forward Performansı (`walk_forward_score`)

Fonksiyon: `_compute_walk_forward_score`

Kullanılan metrikler:

- `discovery_cumulative_return`
- `validation_cumulative_return`
- `discovery_total_trades`
- `validation_total_trades`

Ön koşul:

- `discovery_total_trades >= min_discovery_trades`
- `validation_total_trades >= min_validation_trades`
  - Aksi halde skor otomatik olarak ~`0.3` (veri zayıf).

Mantık:

- Geri dönüşlerin **yön uyumu**:
  - İkisi de pozitif → yüksek temel skor (`~0.8`)
  - İkisi de negatif veya sıfıra yakın → orta (`~0.6`)
  - Zıt yönler → düşük (`~0.3`)
- Gap analizi:
  - `gap = |disc_ret - val_ret|`
  - `target_excess_stability_gap` (varsayılan: `0.10`) üzerinden normalize.
  - Küçük gap → yüksek `gap_score`, büyük gap → düşük.

Sonuç:

- `walk_forward_score = clip01(0.7 * base + 0.3 * gap_score)`

### 5. Rejim Dayanıklılığı (`regime_score`)

Fonksiyon: `_compute_regime_score`

Not:

- `scenario_runs_summary.csv` içinde doğrudan rejim kırılımı yok; bu nedenle v1'de
  **proxy** bir ölçü kullanılıyor.

Kullanılan metrikler:

- `discovery_excess_vs_spy`
- `validation_excess_vs_spy`

Mantık:

- Her ikisi de pozitif → `regime_score ≈ 0.9`
- Biri pozitif, diğeri hafif negatif (`>-5%`) → `≈ 0.7`
- En az biri hafif negatif → `≈ 0.5`
- İkisi de belirgin negatif → `≈ 0.3`

Bu, farklı dönemlerde / koşullarda bile **benchmark karşısında genel olarak ayakta kalıp kalmadığını**
yakalamaya çalışan kaba bir sinyal.

## Edge Score Hesabı

Konfigürasyon sınıfı:

```python
from src.edge_discovery_engine import EdgeScoringConfig

cfg = EdgeScoringConfig(
    w_return=0.30,
    w_risk=0.25,
    w_stability=0.20,
    w_walk_forward=0.15,
    w_regime=0.10,
)
```

Toplam skor:

```python
edge_score = (
    w_return * return_score
    + w_risk * risk_score
    + w_stability * stability_score
    + w_walk_forward * walk_forward_score
    + w_regime * regime_score
)
```

Tüm skorlar `0–1` aralığına kırpılır (`clip01`).

Edge Discovery Engine, DataFrame'e aşağıdaki yeni kolonları ekler:

- `return_score`
- `risk_score`
- `stability_score`
- `walk_forward_score`
- `regime_score`
- `edge_score`

## Ana Fonksiyonlar ve Kullanım

Modül: `src/edge_discovery_engine.py`

### 1. compute_edge_scores_for_scenarios

```python
from src.edge_discovery_engine import (
    EdgeScoringConfig,
    compute_edge_scores_for_scenarios,
)

df = pd.read_csv("outputs/experiments/scenario_runs_summary.csv")
cfg = EdgeScoringConfig()
scored = compute_edge_scores_for_scenarios(df, cfg)
```

Bu fonksiyon:

- Girdi DataFrame’ini kopyalar.
- Her satır için alt skorları ve `edge_score`u hesaplar.
- Aynı kolonlara ek olarak skor kolonlarını da içeren yeni bir DataFrame döner.

### 2. rank_strategies_by_edge

```python
from src.edge_discovery_engine import rank_strategies_by_edge

ranked = rank_strategies_by_edge(df)
```

Bu fonksiyon:

- Önce `compute_edge_scores_for_scenarios` çağırır.
- Ardından `edge_score` ve temel parametre kolonlarına göre DataFrame’i düzenler.
- `edge_score` azalan olarak sıralanmış (en güçlü stratejiler en üstte) bir DataFrame döner.

Çıktı şeması (tipik):

- `edge_score`
- `return_score`
- `risk_score`
- `stability_score`
- `walk_forward_score`
- `regime_score`
- `scenario_name`
- `experiment_name`
- `ticker_file`
- `universe_label`
- `period`
- `strategy_mode`
- `holding_days`
- `stop_loss`
- `breakout_lookback`
- `volume_spike_multiplier`
- (ve varsa diğer orijinal kolonlar)

### 3. CLI ile Çalıştırma

Basit varsayılan CLI:

```bash
python -m src.edge_discovery_engine
```

Beklenen:

- Girdi: `outputs/experiments/scenario_runs_summary.csv`
- Çıktı: `outputs/experiments/edge_ranking.csv`

Bu CSV, yukarıda açıklanan kolonlarla birlikte **edge_score**’a göre sıralanmış
strateji / parametre kombinasyonlarını içerir.

## Edge Score Yorumlama

Kabaca rehber:

- `edge_score >= 0.8`:
  - Hem getiri, hem risk, hem de walk-forward / rejim dayanıklılığı güçlü.
  - Overfit olasılığı görece düşük; diğer testler (false_edge_analysis, ranking_robustness, vb.)
    ile birlikte ciddi aday.
- `0.6 – 0.8`:
  - Potansiyel edge var, ancak bir veya iki boyutta zayıflık olabilir
    (örneğin drawdown biraz derin, ya da validation tarafı zayıf).
- `0.4 – 0.6`:
  - Sınırda / kararsız bölge:
    - Parametre istikrarı düşük olabilir,
    - Walk-forward gap’i yüksek olabilir,
    - Risk profili rahatsız edici olabilir.
  - Daha fazla test ve belki daha sıkı filtreler gerekir.
- `< 0.4`:
  - Edge kalitesi zayıf:
    - Excess vs SPY yetersiz,
    - Drawdown çok derin,
    - Walk-forward’da bozulma belirgin,
    - Ya da hepsinden biraz.

Bu modul:

- **ham PnL sıralamasından** ziyade, **robust strateji adaylarını** öne çıkarmak için
  kullanılır.

## Entegrasyon Noktaları

- **Senaryo motoru / `experiment_runner`**:
  - Zaten `scenario_runs_summary.csv` üretmektedir.
  - Edge Discovery Engine bu CSV’yi doğrudan okuyup edge skoru ekler.
- **Araştırma raporları**:
  - `edge_ranking.csv` çıktısı;
    - hangi senaryo / parametre setlerinin daha sağlam olduğuna dair hızlı bir rehber sağlar.
  - İleride:
    - Ranking robustness,
    - False edge analizleri,
    - Evren / rejim kırılımları ile birlikte kullanılabilir.

Bu sürüm, mevcut akışa dokunmadan **de facto bir “Edge Discovery katmanı”** eklemiş olur.

## Limitasyonlar (v1)

- Profil sadece senaryo özeti CSV’de bulunan metriklerle sınırlıdır:
  - Trade-level volatilite, işlem süresi dağılımı vb. doğrudan kullanılmıyor.
- Rejim dayanıklılığı:
  - Şimdilik Discovery / Validation excess üzerinden kaba bir proxy ile ölçülüyor;
  - İleride:
    - doğrudan rejim etiketli backtestler,
    - boğa / ayı / yatay dönem kırılımları
    ile zenginleştirilebilir.
- Parametre istikrarı:
  - Grup içinde sadece `excess_return_vs_spy` saçılması ile ölçülüyor;
  - Çok boyutlu parametre ızgaralarını daha sofistike analiz eden metrikler eklenebilir.

## Örnek Çıktı Satırı

Örneğin `edge_ranking.csv` içinde tek satır şöyle görünebilir (kolon isimleri):

- `scenario_name`
- `experiment_name`
- `ticker_file`
- `period`
- `universe_label`
- `strategy_mode`
- `holding_days`
- `stop_loss`
- `breakout_lookback`
- `volume_spike_multiplier`
- `total_trades`
- `win_rate`
- `cumulative_return`
- `max_drawdown`
- `spy_return`
- `excess_return_vs_spy`
- `discovery_cumulative_return`
- `validation_cumulative_return`
- `discovery_excess_vs_spy`
- `validation_excess_vs_spy`
- `discovery_total_trades`
- `validation_total_trades`
- `return_score`
- `risk_score`
- `stability_score`
- `walk_forward_score`
- `regime_score`
- `edge_score`

Bu satır:

- Strateji konfigürasyonunun **nerede, hangi senaryoda, hangi parametrelerle** koştuğunu,
- Performansını ve riskini,
- İstikrar, walk-forward ve rejim dayanıklılığı açısından ne kadar güvenilir olduğunu
tek bakışta görmenizi sağlar.

