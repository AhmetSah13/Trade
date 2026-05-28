## Baseline name

**canonical_breakout_v2_paper_baseline**

- Bu doküman, araştırma ve kâğıt işlem akışlarında referans alınacak **tek kanonik strateji tanımını** dondurur.
- Tüm yeni deneyler (replay, fast scan, entry filter testleri) varsayılan olarak bu baseline’a göre “varyasyon” kabul edilmelidir.

---

## Purpose

- Bu repo production trading sistemi değil; **research + paper-trading odaklı bir quant araştırma platformu**.
- Bu baseline’ın amacı:
  - Basit ama makul bir **US equities breakout** stratejisini sabitlemek,
  - Edge olup olmadığını küçük, izole, karşılaştırmalı deneylerle test etmek,
  - Gelecekte yapılacak tüm değişikliklerin bu stratejiye göre açıkça tanımlanmış “deney varyasyonları” olmasını sağlamak.
- Baseline, son dönemde kullandığımız:
  - **breakout_lookback ~ 10–15**,
  - **volume_spike_multiplier ~ 1.2**,
  - **market_regime_filter = neutral_and_bullish**,
  - **relative_strength_filter = none (RS = skor faktörü)**,
  - **min_recent_return ~ 0.01**,
  - **Close > SMA20 breakout kalitesi** ,
  - ve paper pipeline’ın canonical parametreleri etrafında tanımlanmıştır.

---

## Current status

- **Fakt:** Altyapı (data pipeline, preflight, orchestrator, signal generation, signal quality, portfolio, risk, paper pipeline, monitoring, replay/diagnostic) oldukça güçlü ve modüler.
- **Fakt:** Mevcut breakout stratejisi **hala anlamlı sayıda false breakout** üretmekte; son replay’lerde çok sayıda trade’in erken stop-loss’a gittiği görülüyor.
- **Fakt:** Edge’in varlığı henüz **istatistiksel olarak güçlü bir şekilde kanıtlanmış değil**.
- **Hedef:** Bu baseline çevresinde küçük, izole deneylerle:
  - Entry kalitesini adım adım artırmak,
  - Sinyal frekansı ile strateji kalitesi arasındaki dengeyi anlamak,
  - Gereksiz komplekslik eklemeden **gerçek, tekrar edilebilir bir edge** bulmak.

---

## Universe / ticker file

- **paper_trading_pipeline.py**:
  - `TICKER_FILE = "data/tickers_nasdaq100.txt"`
  - `PERIOD = "1y"` (günlük pipeline veri penceresi; rejim için de yeterli kabul ediliyor)
- **daily_signal_generator.py**:
  - `CANONICAL_DEFAULTS["ticker_file"] = "data/tickers_nasdaq100.txt"`
  - `CANONICAL_DEFAULTS["period"] = "5y"` (research/backtest/tam örneklem için daha uzun pencere)

**Canonical assumption (paper baseline):**
- **Universe:** `nasdaq100`
- **Ticker file:** `data/tickers_nasdaq100.txt`
- Paper pipeline günlük çalışırken veri penceresi `1y`, research/backtest tarafında ise tipik olarak `5y` kullanılıyor.

---

## Strategy mode

- Tüm ana modüllerde ortak:
  - `STRATEGY_MODE = "breakout_volume_momentum_exit"`
- Anlamı:
  - Breakout (fiyatın önceki belirli bir lookback periyot yüksekliğini kırması),
  - Volume spike (ortalama hacmin belirli katı),
  - Momentum/trend bileşenleri,
  - N-gün low veya benzeri discretionary exit ile kombinasyon.

---

## Entry logic summary

Yüksek seviyede, baseline giriş mantığı:

1. **Aday trade üretimi:**
   - `daily_signal_generator.compute_candidate_trades_for_signals` → `get_all_candidate_trades` kullanan backtest motoru.
   - Şartlar (detaylar backtest motorunda):
     - Breakout: `breakout_lookback` penceresi içinde önceki yüksek seviyenin kırılması.
     - Volume spike: `volume_spike_multiplier` katı ortalama hacim üstünde.
     - Momentum/trend: `trend_strength` (Close/SMA50) vb. sinyaller, `score_at_entry` skoru üzerinden etkili.

2. **Yapısal filtreler (structural filters):**
   - `FilterConfig` ile:
     - `market_regime_filter = "neutral_and_bullish"` (paper baseline).
     - `relative_strength_filter = "none"` (RS, sert filtre değil, skorlama faktörü).
     - `trend_quality_filter = "none"`.
   - `structural_filter_research._build_entry_mask_for_config` üzerinden:
     - `spy_above_sma200`, `qqq_above_sma200`,
     - opsiyonel trend quality kombinasyonları (baseline’da kapalı).

3. **Entry filter katmanı (paper_trading_pipeline):**
   - **Her gün için:**
     - `raw_signals` → `rank_signals` (ranking_score + rs_score).
     - Açık pozisyonları çıkar (duplicate exposure).
     - Sonra:
       1. `_apply_optional_entry_filters`:
          - `ENTRY_FILTER_MIN_RECENT_RETURN` (son 20 bar getirisi eşiği) → **baseline’de aktif** (bkz. aşağıdaki parametreler).
          - `ENTRY_FILTER_BREAKOUT_BUFFER` (breakout seviyesi % buffer üstü) → **baseline’de pasif**.
       2. `_apply_sma50_trend_filter`:
          - `USE_SMA50_TREND_FILTER` True ise `Close > SMA50` şartı → **baseline’de varsayılan False (pasif)**.
       3. `_apply_breakout_quality_filter`:
          - `Close > SMA20` şartı → **v1 breakout kalite filtresi** → **baseline’de aktif**.

4. **Signal quality + portföy + risk:**
   - Entry mantığından sonra:
     - `signal_quality_engine.evaluate_signal_quality` (kalite skoru ve bucket).
     - Opsiyonel `portfolio_construction_engine.construct_portfolio` (paper pipeline’da default kapalı).
     - `risk_drawdown_engine` ile ALLOW/REDUCE/BLOCK kararları.

Bu baseline dokümanında **entry tarafı** netleştiriliyor; kalite, portföy ve risk katmanları ayrı ama değişmeden kalıyor.

---

## Baseline filters

### Paper Trading Pipeline Defaults (`src/paper_trading_pipeline.py`)

- `TICKER_FILE = "data/tickers_nasdaq100.txt"`
- `PERIOD = "1y"`
- `STRATEGY_MODE = "breakout_volume_momentum_exit"`
- `BREAKOUT_LOOKBACK = 10`
- `VOLUME_SPIKE_MULTIPLIER = 1.2`
- `RANKING_MODE = "combined_score"`
- `MARKET_REGIME_FILTER = "neutral_and_bullish"`
- `RELATIVE_STRENGTH_FILTER = "none"`
- `TREND_QUALITY_FILTER = "none"`

### Daily Signal Generator Canonical Defaults (`src/daily_signal_generator.py`)

- `CANONICAL_DEFAULTS["breakout_lookback"] = 10`
- `CANONICAL_DEFAULTS["volume_spike_multiplier"] = 1.2`
- `CANONICAL_DEFAULTS["market_regime_filter"] = "neutral_and_bullish"`
- `CANONICAL_DEFAULTS["relative_strength_filter"] = "none"`
- `CANONICAL_DEFAULTS["trend_quality_filter"] = "none"`
- `CANONICAL_DEFAULTS["ranking_mode"] = "combined_score"`

### Entry filter globals (paper pipeline)

- `ENTRY_FILTER_MIN_RECENT_RETURN = None` (global default).
- `ENTRY_FILTER_BREAKOUT_BUFFER = None` (global default).
- `USE_SMA50_TREND_FILTER = False` (global default).

**Canonical baseline assumption (research/paper deneylerinde referans):**

- **Universe / ticker_file:** `data/tickers_nasdaq100.txt` (nasdaq100).
- **Period (paper):** `1y` (pipeline içindeki default); research/replay’lerde genelde 6–24 ay pencereler, explicit belirtilmeli.
- **Strategy mode:** `"breakout_volume_momentum_exit"`.
- **Breakout lookback:** 10–15 bandında testler yapıldı; **paper_trading_pipeline default’u 10**.  
  - Bu dokümanda baseline için **10**’u “kanonik değer” kabul ediyoruz.
- **Volume spike multiplier:** 1.2 (hem daily_signal_generator hem paper_trading_pipeline default).
- **Market regime filter:** `"neutral_and_bullish"`.
- **Relative strength filter:** `"none"` (RS, sadece `rs_score` üzerinden skor faktörü).
- **Trend quality filter:** `"none"`.
- **ENTRY_FILTER_MIN_RECENT_RETURN:**
  - Global default None; **entry quality experiment’lerinde 0.01** kullanıldı ve faydalı göründü.
  - **Canonical assumption (deney baseline’ı için):** `ENTRY_FILTER_MIN_RECENT_RETURN = 0.01`.
- **ENTRY_FILTER_BREAKOUT_BUFFER:** baseline’da `None` (pasif).
- **Breakout quality filter (Close > SMA20):** `_apply_breakout_quality_filter` içinde **daima aktif**.
- **USE_SMA50_TREND_FILTER:** baseline’da `False` (trend filtresi, deneysel olarak açılıp kapatılacak).

---

## Ranking mode

- **Default ranking mode:** `"combined_score"` (hem daily_signal_generator hem structural_filter_research varsayılanı).
- **`scoring.compute_ranking_score` tanımı:**
  - `combined_score`: `(breakout_strength + volume_ratio + trend_strength) / 3.0`.
  - Diğer modlar araştırma amaçlı; baseline `"combined_score"` ile çalışır.
- **RS entegrasyonu (`daily_signal_generator.rank_signals`):**
  - `RS_RANKING_WEIGHT = 0.30`.
  - Nihai sıralama skoru:
    - `final_rank_score = 0.7 * ranking_score + 0.3 * rs_score`.

**Canonical baseline:**
- `ranking_mode = "combined_score"`.
- `RS_RANKING_WEIGHT = 0.30`.

---

## Exit logic

- **Exit mode:** `"n_day_low_exit"` (hem structural_filter_research hem paper_trading_pipeline default).
- **Holding days:** `HOLDING_DAYS = 20`.
- **Stop loss:** `STOP_LOSS = 0.06` (koruyucu %6 stop).
- Paper pipeline’da:
  - `_should_exit_position`:
    - 1) Koruyucu stop loss (`check_protective_stop_loss`).
    - 2) Discretionary exit (`evaluate_discretionary_exit` ile `n_day_low_exit` veya time_exit).
  - `_update_portfolio_state`:
    - Exit tetiklenirse pozisyon kapanır ve `trade_history.csv`’ye:
      - `entry_date`, `exit_date`, `entry_price`, `exit_price`, `holding_days`, `return_pct`, `exit_reason` yazılır.

**Canonical baseline:**
- `EXIT_MODE = "n_day_low_exit"`
- `HOLDING_DAYS = 20`
- `STOP_LOSS = 0.06`

---

## Risk and portfolio constraints

- **Max concurrent positions (paper_trading_pipeline):**
  - `MAX_POSITIONS = 5`
- Portfolio construction engine (`PortfolioConstructionConfig`):
  - `use_portfolio_construction` default True, ama paper pipeline’da `USE_PORTFOLIO_CONSTRUCTION = False` (kaide olarak pasif).
  - `max_positions`, `max_per_sector`, allocation scores vs.
- Risk engine (`risk_drawdown_engine`):
  - `RiskDrawdownConfig` ile:
    - `max_drawdown_limit`, `reduce_drawdown_threshold`, `max_positions` vs.
  - `risk_decision_for_state_dir`:
    - Günlük risk kararları: `ALLOW`, `REDUCE`, `BLOCK`.
  - Paper pipeline’da default risk ayarları:
    - `max_drawdown_limit=-0.25`, `reduce_drawdown_threshold=-0.15` vs. (kodu referans almak gerekiyor).

**Canonical baseline (paper):**
- Portföy inşası deneysel olarak açılıp kapatılabilir; baseline olarak:
  - `USE_PORTFOLIO_CONSTRUCTION = False` (paper pipeline’da).
- Risk motoru:
  - `use_risk_drawdown_engine = True` (paper pipeline entry sonrası).
- Kapasite:
  - `MAX_POSITIONS = 5`.

---

## Current rationale

- Baseline, **basit ama açıklanabilir** bir breakout stratejisi:
  - Breakout: 10-bar pencerede önceki yüksek kırılımı.
  - Volume spike: 1.2x ortalama hacim.
  - Momentum/trend: `trend_strength` + RS skoru ranking’de rol oynar.
  - Rejim: sadece `neutral_and_bullish` günlerde yeni giriş (paper tarafında).
  - RS: sert filtre değil, skor faktörü (overly_sparse sorununu çözmek için).
  - Ek kalite: `Close>SMA20` breakout kalitesi (fiyatın kısa vadeli ortalamanın üstünde olması).
  - Opsiyonel kalite: `min_recent_return=0.01` ve `Close>SMA50` trend filtresi deneysel olarak açılıp kapatılabilir.
- Amaç:
  - Önce bu çekirdek yapının **pozitif bir edge** üretip üretmediğini görmek.
  - Daha sonra, yeni fikirleri (RS tabanlı filtre, ATR stop, advanced breakout mantığı) küçük, izole deneyler olarak üzerinde koşturmak.

---

## What counts as an experiment variation

Bu baseline’a göre “deney” sayılacak değişiklikler:

- **Entry frequency/quality varyasyonları:**
  - `breakout_lookback` değerini değiştirmek (örneğin 5, 15, 20).
  - `volume_spike_multiplier`’ı değiştirmek (1.0, 1.5, 2.0).
  - `ENTRY_FILTER_MIN_RECENT_RETURN`’i farklı eşiklerle denemek (0.0, 0.01, 0.02, 0.03, 0.05).
  - `ENTRY_FILTER_BREAKOUT_BUFFER` eklemek (örneğin breakout seviyesi +1%).
  - `USE_SMA50_TREND_FILTER`’i açıp kapatmak.
- **Rejim ve yapısal filtre varyasyonları:**
  - `market_regime_filter`’ı `"qqq_above_sma200"` veya `"spy_above_sma200"` yapmak.
  - Trend quality filtresini açmak (`close_above_sma50_and_sma50_above_sma200` vs.).
  - Relatif güç için tekrar `rs_3m_positive` veya `rs_6m_positive` sert filtreyi denemek (RS nin v1’de yeniden filtre olarak kullanılması).
- **Risk / portföy varyasyonları:**
  - `USE_PORTFOLIO_CONSTRUCTION=True` ile portföy inşasını aktive etmek.
  - Risk motoru parametrelerini değiştirmek (örneğin daha sıkı DD limitleri).
- **Özellikle tek parametre değişimleri:**
  - Deney hijyeni için **aynı anda sadece bir parametre/filtre** değiştirmek en doğru yaklaşımdır.

Her deney, baseline’a göre **ne değiştiğini** açıkça söylemelidir (örneğin deney klasörü adı ve metadata dosyası ile).

---

## Known ambiguities / assumptions

1. **Breakout lookback (10 vs. 15):**
   - Baseline’de hem 10 hem 15 ile experiment’ler yapıldı.
   - Paper pipeline sabitleri 10, bazı replaylerde 15 kullanıldı.
   - **Bu doküman baseline için 10’u “resmi” kabul ediyor**, fakat 15’in de “candidate baseline” olarak test edildiği not edilmeli.

2. **ENTRY_FILTER_MIN_RECENT_RETURN default vs. canonical assumption:**
   - Global değişken default `None`, yani pipeline “out of the box” min_recent_return donanımsız.
   - Son research’de 0.01’in mantıklı olduğu görüldü; fakat bu kod içinde henüz sabit/final bir default olarak set edilmedi.
   - **Bu dokümanda 0.01’i araştırma baseline’ı için canonical assumption olarak alıyoruz.**

3. **USE_SMA50_TREND_FILTER durumu:**
   - Kodda global default `False`.
   - Yeni eklenen trend filtresi (Close>SMA50) henüz tam evaluate edilmedi; deneysel.
   - Canonical baseline’da bu **kapalı** olmalı; açıldığında “trend-filter-on” varyasyonu olarak etiketlenmelidir.

4. **Portföy inşası (USE_PORTFOLIO_CONSTRUCTION):**
   - Paper pipeline default’ta `False` (geçmiş davranışla uyum için).
   - Portföy motoru hazır; ancak baseline edge değerlendirmesinde **önce sinyal + exit + risk** tarafını anlamak daha mantıklı.

5. **Period ve tarih aralıkları:**
   - Daily pipeline `PERIOD="1y"` kullanıyor; research/replay komutları bazen 6mo, 1y, 2y gibi farklı periyotlarla çalıştırıldı.
   - Canonical baseline için “nasdaq100 + 1y” paper pipeline’da geçerli; research/replay için kullanılan periyotlar her deneyde açıkça belirtilmeli.

Bu belirsizlikler dokümanda açıkça belirtilmiştir; sonraki iterasyonlar bu konuları daha netleştirebilir.

---

## Summary

- Bu doküman, mevcut kod ve research akışına bakılarak **canonical breakout baseline**’ı resmi hale getirir.
- Stratejinin amacı:
  - **Basit, anlaşılır ve deneylenebilir** bir breakout + hacim + momentum yapısından yola çıkarak,
  - Küçük, izole filtre/parametre değişimleriyle (min_recent_return, trend filtresi, breakout kalitesi, RS vb.)
    gerçekten pozitif ve tekrarlanabilir bir edge üretip üretmediğini test etmek.
- Bundan sonraki tüm deneyler:
  - Bu dokümandaki baseline’a açıkça referans vermeli,
  - Değişiklikleri tek tek ve net metadata ile kaydetmeli,
  - Küçük örneklemli sonuçları “düşük güvenli” veya “INVALID_SAMPLE” olarak işaretlemelidir.

Bu sayede, hem mevcut güçlü altyapıyı bozmadan kullanabilir, hem de **araştırma disiplinini** güçlendirerek projeyi adım adım daha güvenilir bir sistematik stratejiye dönüştürebiliriz.

