## 1. Purpose

Bu doküman, bu repo içinde **deney yapma disiplinini** standardize etmek için vardır.

- Bu proje production trading sistemi değildir.
- Ana hedef: Mevcut breakout stratejisinin gerçekten **pozitif ve tekrarlanabilir bir edge** üretip üretmediğini,
  **küçük, izole ve karşılaştırmalı** deneylerle doğrulamaktır.
- Yeni feature eklemek veya büyük redesign yapmak ikincil/ertelenmiş konulardır.

Referans baseline:
- `docs/BASELINE_STRATEGY.md` (**canonical_breakout_v2_paper_baseline**)

Bu protokolün amacı:
- Aynı anda çok değişken oynamayı engellemek,
- Küçük örneklemden yanlış güven üretmeyi azaltmak,
- Hızlı tanılama → kısa replay → gerekirse geniş replay akışını netleştirmek,
- Output/metadata standardını zorunlu hale getirmek,
- Sonuçları net sınıflandırmak: **KEEP / REJECT / INCONCLUSIVE**.

---

## 2. Core principles (kurallar)

Bu repo’da deney yaparken şu kurallar **zorunludur**:

1. **Canonical baseline’a referans ver**
   - Her deney `canonical_breakout_v2_paper_baseline` üzerinden tanımlanmalı.
   - Baseline dokümanı: `docs/BASELINE_STRATEGY.md`

2. **Aynı anda yalnızca 1 parametre veya 1 filtre değiştir**
   - Birden fazla değişiklik → hangi değişikliğin etkili olduğunu anlayamazsın.

3. **Önce ucuz tanılama, sonra replay**
   - Önce sinyal seviyesinde hızlı tarama (fast scan).
   - Sonra kısa replay.
   - Sadece gerekiyorsa daha uzun replay/backtest.

4. **Küçük sample’ı agresif yorumlama**
   - `sample_quality_flag` düşükse sonuç sadece “ön bilgi” kabul edilir.

5. **Metadata’sız run kabul edilmez**
   - Output klasöründe `run_metadata.json` yoksa run “geçersiz” kabul edilir.

6. **Her deneyi sonuç etiketiyle kapat**
   - Her deney sonunda net karar: **KEEP / REJECT / INCONCLUSIVE**.
   - Karar gerekçesi kısa ve yazılı olmalı.

7. **Büyük redesign yerine küçük izole deneyler**
   - Stratejiyi bir gecede “yeniden yazmak” yerine, küçük ve ölçülebilir filtrelerle ilerle.

---

## 3. What counts as a valid experiment?

### 3.1 Geçerli (iyi) örnekler

- Sadece **tek** değişken:
  - `USE_SMA50_TREND_FILTER=True` (diğer her şey baseline)
  - `ENTRY_FILTER_MIN_RECENT_RETURN=0.02` (diğer her şey baseline)
  - `breakout_lookback=15` (diğer her şey baseline)
  - `volume_spike_multiplier=1.0` (diğer her şey baseline)
  - `market_regime_filter="qqq_above_sma200"` (diğer her şey baseline)

Bu tip deneylerde:
- `changed_parameter` idealde tek bir alanı işaret eder,
- `parameter_overrides` açıkça neyin değiştiğini gösterir,
- Sonuç baseline’a göre kıyaslanabilir olur.

### 3.2 Geçersiz (kötü) örnekler

- Aynı anda birden çok değişiklik:
  - SMA50 filtresi + RS filtresi + breakout buffer + stop loss + max positions değişimi
  - Trend filtresi + exit mantığı + ranking ağırlıkları değişimi
- Küçük sample varken “optimizasyon”:
  - 6–10 trade üzerinden “bu config çok iyi” diye karar vermek
  - Aynı pencerede defalarca parametre oynayıp noise optimize etmek

---

## 4. Recommended experiment flow (önerilen akış)

Bu akış, repo’nun mevcut araçlarıyla uyumludur ve hızlı iterasyonu hedefler.

### Step 0 — Baseline’ı belirt

- Baseline dokümanını referans al:
  - `docs/BASELINE_STRATEGY.md`
- Deney klasör adında baseline referansını koru:
  - örn. `.../baseline/...` veya `.../b15_v1.0_minret0.01/...`

### Step 1 — Tek değişkenli varyasyonu tanımla

Bir cümle ile net:
- “Baseline + sadece X değişti”.

Örnek:
- “Baseline + `USE_SMA50_TREND_FILTER=True`”

### Step 2 — Fast scan (ucuz tanılama)

Amaç: “Bu değişiklik sinyal akışını nasıl etkiliyor?” sorusunu hızlıca yanıtlamak.

Önerilen araçlar:
- `src/fast_signal_diagnostic.py` (tek gün, hızlı)
- `src/multi_day_fast_signal_scan.py` (çok gün, daha güvenilir)

Bu aşamada:
- Sinyal sayıları aşırı düşüyorsa (veya patlıyorsa) replay’e geçmeden önce geri dön.

### Step 3 — Kısa replay (hızlı doğrulama)

Amaç: Entry filtresinin “trade seviyesinde” etkisini görmek.

Önerilen:
- 6 ay – 1 yıl pencere,
- veya `historical_paper_replay` içinde `max_days` ile son N gün.

Araç:
- `src/historical_paper_replay.py`

### Step 4 — Gerekirse geniş replay / daha uzun pencere

Sadece şu koşullarda:
- Kısa replay’de `sample_quality_flag` en az `WEAK_EVIDENCE`,
- Sonuç baseline’a göre iyileşme sinyali veriyor,
- Ve “regime bağımlılığı / dönemsel şans” şüphesi var.

### Step 5 — Sonucu sınıflandır (KEEP / REJECT / INCONCLUSIVE)

Her deneyi bu üç etiketle kapat.

### Step 6 — Sonucu arşivle

Output klasöründe şu dosyalar olmalı:
- `run_metadata.json`
- Replay ise `replay_summary.json` / `replay_summary.md` + `trade_history.csv`
- Scan ise `aggregated_thresholds.csv` / `daily_breakdown.csv` (veya grid sonuçları)

---

## 5. Tool selection guide (hangi durumda hangi araç?)

### `src/fast_signal_diagnostic.py`
- **Ne zaman?**
  - Tek bir gün için entry filtre eşiklerinin sinyal sayısını nasıl etkilediğini görmek istediğinde.
- **Artı:** çok hızlı.
- **Eksi:** tek gün → sıfır sinyal günlerinde bilgi az.

### `src/multi_day_fast_signal_scan.py`
- **Ne zaman?**
  - Tarih aralığında min_recent_return gibi filtrelerin sinyal akışını nasıl etkilediğini topluca görmek.
  - `mode=grid` ile (breakout_lookback × volume_mult) karşılaştırması yapmak.
- **Artı:** replay olmadan istatistiksel olarak daha faydalı.
- **Eksi:** trade sonucuna bakmaz (sadece sinyal sayısı).

### `src/historical_paper_replay.py`
- **Ne zaman?**
  - Entry filtresinin trade sonuçlarına etkisini görmek istediğinde.
- **Artı:** entry→holding→exit lifecycle’ı test eder.
- **Eksi:** daha yavaş; örneklem küçükse sonuç yanıltıcı olabilir.

### `src/replay_experiment_runner.py`
- **Ne zaman?**
  - 3–4 sabit konfigi aynı aralıkta hızlıca kıyaslamak.
- **Artı:** tek tablo üretir (`experiment_results.*`).
- **Eksi:** her satır bir replay olduğu için maliyetli olabilir.

### `src/replay_entry_quality_experiments.py`
- **Ne zaman?**
  - Entry filtre varyasyonlarını (min_recent_return, breakout_buffer vb.) historical replay ile kıyaslamak.
- **Artı:** entry quality odaklı.
- **Eksi:** yine trade örneklemi düşükse dikkat.

---

## 6. Sample quality interpretation (trade örneklemi)

Replay tabanlı sonuçlar için standart:

- `total_closed_trades < 30`  → **TOO_SMALL**
- `30 <= total_closed_trades < 50` → **WEAK_EVIDENCE**
- `total_closed_trades >= 50` → **EVALUABLE**

Bu alanlar:
- `replay_summary.json` içinde,
- ve `run_metadata.json` içinde yer alır:
  - `sample_quality_flag`
  - `sample_quality_basis`
  - `sample_trade_count`

Not:
- Signal-only araçlarda (fast scan) trade olmadığı için trade-bazlı flag olmayabilir.
- `sample_quality_flag=TOO_SMALL` ise:
  - sonuç “ilginç olabilir” ama karar için yeterli değildir,
  - `INCONCLUSIVE` etiketi daha doğru olur.

---

## 7. Output and metadata expectations

Her deneyde minimum beklenti:

1. **Output directory**
2. **`run_metadata.json`**
   - baseline_name, experiment_type, date_range, parametre overrides vb.
3. **Özet dosyaları**
   - replay: `replay_summary.json/md`, `trade_history.csv`, `paper_equity_tracker.csv`
   - scan: `aggregated_thresholds.csv`, `daily_breakdown.csv` veya grid sonuçları
4. **Baseline referansı**
   - `baseline_doc_ref = docs/BASELINE_STRATEGY.md`
5. **Değişiklik tanımı**
   - `parameter_overrides` içinde net olmalı.

Metadata’sız run → “geçersiz” kabul edilir.

---

## 8. Decision framework (KEEP / REJECT / INCONCLUSIVE)

Her deney sonunda şu üç karardan biri verilmeli:

### KEEP
- Sinyal sayısını “tamamen öldürmeden” entry kalitesini artırıyor.
- Replay’de baseline’a göre:
  - `win_rate` ve/veya `avg_trade_return` iyileşiyor,
  - `max_drawdown` kötüleşmiyor veya kabul edilebilir.
- `sample_quality_flag` en az `WEAK_EVIDENCE` ise daha güvenli.

### REJECT
- Sinyali aşırı düşürüyor (strateji neredeyse inaktif).
- Replay’de belirgin şekilde kötüleşme var.
- Veya filtre, beklenen yönde hiçbir fayda göstermiyor.

### INCONCLUSIVE
- Sample çok küçük (`TOO_SMALL`) ve sonuçlar yanıltıcı olabilir.
- Kısa pencerede iyi görünüp başka pencerede bozulma şüphesi var.
- Fast scan ile sinyal etkisi var ama trade sonuçları belirsiz.

---

## 9. First recommended experiment queue (ilk deney kuyruğu)

Bu sıra, küçük ve izole değişikliklerle ilerlemeyi hedefler:

1. `USE_SMA50_TREND_FILTER=True` (tek değişken)
2. `ENTRY_FILTER_MIN_RECENT_RETURN` sweep (0.00/0.01/0.02/0.03/0.05) – önce scan, sonra kısa replay
3. `ENTRY_FILTER_BREAKOUT_BUFFER` (ör. 0.01) – tek değişken
4. Trend quality: `SMA50 > SMA200` (yapısal filtre olarak; tek değişken)
5. RS threshold (RS’yi tekrar sert filtre olarak denemek) – tek değişken
6. Daha sıkı regime filtresi (örn. `qqq_above_sma200`) – tek değişken

Her adımda:
- Önce `multi_day_fast_signal_scan` ile sinyal etkisini gör,
- sonra kısa replay ile trade etkisini doğrula,
- sample küçükse “INCONCLUSIVE” ile kapat ve daha uzun pencere ile teyit et.

