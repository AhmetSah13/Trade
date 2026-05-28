# Risk / Drawdown Engine v1

## Amaç

`risk_drawdown_engine.py` modülü, portföy seviyesinde:

- **drawdown**,
- **exposure**,
- **loss streak / son dönem performansı**

gibi metrikleri izleyip, her gün için deterministik bir **risk kararı** üretir:

- `ALLOW`
- `REDUCE`
- `BLOCK`

Amaç:

- Kötü dönemlerde yeni pozisyon açmayı azaltmak veya durdurmak,
- Stratejinin sadece iyi koşullarda agresif davranmasını sağlamak,
- Overexposure ve kontrolsüz drawdown’ları önlemeye yardımcı olmak.

Bu sürüm:

- Yalnızca mevcut state / CSV dosyalarından beslenir (paper trading, simülasyon).
- Gerçek emir göndermez; sadece risk sinyali ve ölçek faktörü üretir.

## Kullanılan Girdiler

Varsayılan olarak aşağıdaki dosyalar (varsa) kullanılır:

- `daily_equity_curve.csv`
  - `equity` kolonu (veya benzer) üzerinden drawdown hesaplanır.
- `trade_history.csv`
  - `realized_return` veya `return_pct` kolonları üzerinden:
    - loss streak,
    - son dönem win rate,
    - son dönem ortalama getiri
    hesaplanır.
- `open_positions.csv`
  - `ticker`, `position_weight` (varsa) üzerinden:
    - açık pozisyon sayısı,
    - yaklaşık gross exposure
    hesaplanır.
- (opsiyonel) `risk_state_history.csv`
  - İleride cooldown takibi için kullanılabilir (v1’de temel iskelet hazır).

## Konfigürasyon

Sınıf: `RiskDrawdownConfig`

Temel alanlar:

- **Genel**
  - `use_risk_drawdown_engine: bool = True`

- **Drawdown**
  - `max_drawdown_limit: float = -0.25`
    - Max / current / rolling drawdown bu seviyenin altına inerse → `BLOCK`.
  - `reduce_drawdown_threshold: float = -0.15`
    - Bu seviyenin altına inerse → en azından `REDUCE`.
  - `rolling_window_days: int = 60`
    - Rolling drawdown için pencere.

- **Cooldown**
  - `cooldown_days_after_block: int = 5`
  - `cooldown_days_after_reduce: int = 3`

- **Loss streak / performans**
  - `max_loss_streak: int = 5`
  - `recent_trades_lookback: int = 50`
  - `min_recent_win_rate: float = 0.4`

- **Exposure**
  - `max_gross_exposure: float = 1.0`
  - `max_positions: int = 5`

- **Scale-down**
  - `reduced_risk_scale_factor: float = 0.5`

## Çekirdek Fonksiyonlar

Modül: `src/risk_drawdown_engine.py`

### 1. `compute_drawdown_state(equity_df, cfg)`

Girdi:

- `equity_df`: `equity` kolonu içeren DataFrame.

Çıktı:

- `current_drawdown`
- `rolling_drawdown`
- `max_drawdown`

Mantık:

- Equity’den kumulatif maksimum seri üretilir, sonra:
  - `dd = (equity - running_max) / running_max`
  - son değer → `current_drawdown`
  - minimum → `max_drawdown`
- `rolling_window_days` içinde de benzer hesapla `rolling_drawdown`.

### 2. `_compute_loss_streak_and_recent_stats(trade_history_df, cfg)`

Girdi:

- `trade_history_df` (`realized_return` veya `return_pct` kolonuyla).

Çıktı:

- `loss_streak`: sondan başlayarak art arda kaç negatif işlem var
- `recent_win_rate`: son `recent_trades_lookback` trade içindeki kazanma oranı
- `recent_avg_return`: aynı pencerenin ortalama getirisi

### 3. `_compute_exposure_state(open_positions_df, cfg)`

Girdi:

- `open_positions_df`

Çıktı:

- `open_positions`: açık pozisyon sayısı
- `gross_exposure`: yaklaşık toplam ağırlık

Eğer `position_weight` yoksa:

- Eşit ağırlık varsayımıyla basit bir approximation kullanılır.

### 4. `evaluate_risk_state(state_dir, cfg)`

Girdi:

- `state_dir`: ilgili pipeline’ın state dizini (örn. paper trading state).

Yapar:

- `daily_equity_curve.csv`, `trade_history.csv`, `open_positions.csv` dosyalarını okur.
- `compute_drawdown_state`, `_compute_loss_streak_and_recent_stats`, `_compute_exposure_state` çağırır.

Çıktı:

- `drawdown_state`
- `performance_state`
- `exposure_state`
- (ileride cooldown için) `last_decision`, `cooldown_days_remaining`

### 5. `risk_decision_for_day(risk_state, cfg)`

Girdi:

- `risk_state`: `evaluate_risk_state` çıktısı.

Çıktı:

- `risk_decision`: `ALLOW` / `REDUCE` / `BLOCK`
- `risk_reasons`: sebep listesi
- `current_drawdown`, `rolling_drawdown`, `max_drawdown`
- `loss_streak`, `recent_win_rate`
- `open_positions`, `gross_exposure`
- `allowed_new_positions`
- `risk_scale_factor`
- `block_new_entries_flag`

Karar mantığı:

1. **Aşırı drawdown** (ör. `max_dd <= max_drawdown_limit`)
   - `decision = BLOCK`
   - `risk_scale_factor = 0.0`
   - `allowed_new_positions = 0`
   - `block_new_entries_flag = True`
   - `reason += ["drawdown_limit_asti(...)" ]`

2. **Orta seviye drawdown** (ör. `current_dd` veya `rolling_dd <= reduce_drawdown_threshold`)
   - `decision = REDUCE`
   - `risk_scale_factor = reduced_risk_scale_factor` (örn. 0.5)
   - `allowed_new_positions ~ max_positions * reduced_risk_scale_factor`
   - `reason += ["drawdown_reduce_threshold_altinda(...)" ]`

3. **Loss streak yüksek** (ör. `loss_streak >= max_loss_streak`)
   - En azından `REDUCE` moduna çekilir.
   - `reason += ["loss_streak_yuksek(...)" ]`

4. **Son dönem win rate zayıf** (`recent_win_rate < min_recent_win_rate`)
   - Yine en azından `REDUCE` moduna çekilir.
   - `reason += ["recent_win_rate_zayif(...)" ]`

5. **Exposure / pozisyon sınırları**
   - `gross_exposure >= max_gross_exposure` veya `open_positions >= max_positions`:
     - `allowed_new_positions = max(0, max_positions - open_positions)`
     - Gerekirse `REDUCE` ve `block_new_entries_flag = True` (yer kalmadıysa).

Sebep yoksa:

- `reason = ["normal_durum"]`

### 6. `apply_risk_controls(signals_df, risk_decision)`

Girdi:

- `signals_df`: portföy inşası sonrası seçilmiş sinyaller (veya adaylar).
- `risk_decision`: `risk_decision_for_day` çıktısı.

Çıktı:

- Sinyal DataFrame’i, ek kolonlarla:
  - `risk_blocked: bool`
  - `risk_decision: str`
  - `risk_reasons: str` (noktalı virgülle ayrılmış)

Davranış:

- `decision == BLOCK`:
  - Tüm satırlarda `risk_blocked = True`.
- `decision == REDUCE` ve `allowed_new_positions < len(signals_df)`:
  - Önce `portfolio_rank` / `suggested_priority_rank` / `ranking_score`’a göre sırala.
  - İlk `allowed_new_positions` satır serbest,
  - Geri kalanlarda `risk_blocked = True`.
- `decision == ALLOW`:
  - Sadece açıklama kolonları doldurulur, bloklama yapılmaz.

### 7. `risk_decision_for_state_dir(state_dir, cfg)`

Tek adımda:

- `evaluate_risk_state` + `risk_decision_for_day`

Çıktı:

- `{ "risk_state": ..., "decision": ... }`

## Entegrasyon (v1)

**Paper trading pipeline** (`paper_trading_pipeline.py`) içinde:

Akış:

```text
ham sinyaller
→ yapısal filtreler
→ kalite filtresi (isteğe bağlı)
→ portföy inşası (isteğe bağlı)
→ risk_drawdown_engine (v1)
→ signals_today.csv / portfolio_state.csv
```

Kod tarafında:

- Portföy inşası sonrası:

```python
risk_cfg = RiskDrawdownConfig(
    use_risk_drawdown_engine=True,
    max_drawdown_limit=-0.25,
    reduce_drawdown_threshold=-0.15,
    max_positions=MAX_POSITIONS,
)
risk_state = risk_decision_for_state_dir(output_dir, risk_cfg)
risk_decision = risk_state["decision"]
if not selected_df.empty:
    selected_df = apply_risk_controls(selected_df, risk_decision)
    selected_df = selected_df[selected_df.get("risk_blocked", False) == False]
```

- Böylece:
  - **BLOCK** durumunda o gün sinyal işlenmez.
  - **REDUCE** durumunda sadece `allowed_new_positions` kadar sinyal trade edilir.

## Çıktı Alanları (Günlük Karar)

- `risk_decision`: `ALLOW`, `REDUCE` veya `BLOCK`
- `risk_reasons`: sebep listesi
- `current_drawdown`, `rolling_drawdown`, `max_drawdown`
- `loss_streak`, `recent_win_rate`
- `open_positions`, `gross_exposure`
- `allowed_new_positions`
- `risk_scale_factor`
- `block_new_entries_flag`

Bu yapı:

- Hem raporlama için,
- Hem de ileride position sizing / portfolio engine ile entegrasyon için temel verir.

## Limitasyonlar (v1)

- Cooldown:
  - Şu an sadece `risk_state_history.csv` iskeleti üzerinden düşünüldü; tarih bazlı kesin takip henüz yok.
- Rejim bilgisi doğrudan kullanılmıyor:
  - Ancak `recent_win_rate` ve `drawdown` zaten rejim kötüleşmesine tepki veriyor.
- Daha sofistike metrikler (örneğin:
  - rejim etiketli equity,
  - strateji bazlı weight,
  - çoklu strateji portföyü) v1’de yok.

## Nasıl Açılır / Kapatılır?

- v1’de risk/drawdown motoru:
  - `RiskDrawdownConfig(use_risk_drawdown_engine=True)` ile aktif;
  - Paper trading pipeline’da entegrasyon doğrudan çağrılıyor.
- Geriye uyum için:
  - Eğer risk motorunu tamamen kapatmak istersen, konfigürasyonda:

```python
risk_cfg = RiskDrawdownConfig(use_risk_drawdown_engine=False)
```

deyip kararları yok sayabilir (veya entegrasyon çağrısını devre dışı bırakabilirsin).

