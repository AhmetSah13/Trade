# Signal Snapshot / Feature Store Katmanı

Her sinyalin özellik bağlamı ve karar akışı (sinyal → risk → guardrail → execution → trade) tek bir snapshot’ta toplanır; sinyal bazlı analiz ve ileride özellik önemi / drift analizi için temel oluşturur.

---

## 1) Amaç

- **Sinyal başına özellik anlık görüntüsü:** Üretim anındaki skorlar ve (varsa) ham özellikler saklanır.
- **Yaşam döngüsü takibi:** Sinyalin risk, guardrail ve execution aşamalarındaki sonucu tek satırda görülür.
- **Trade ile ilişkilendirme:** İsteğe bağlı olarak açık pozisyon ve kapanmış trade ile eşleştirme yapılır.
- **Hafif ve dosya tabanlı:** Ek veritabanı yok; CSV tabanlı çıktılar kullanılır.

---

## 2) signal_id

Her sinyale deterministik bir kimlik verilir:

- **Üretim:** `hash(ticker + signal_date + strategy_name + ranking_score)` (SHA256’nın ilk 16 karakteri).
- Aynı girdi her zaman aynı `signal_id` üretir; böylece `latest_signals.csv`, `latest_risk_checks.csv`, `portfolio_guardrail_checks.csv`, `execution_log.csv` ve (varsa) trade çıktıları aynı `signal_id` ile birleştirilebilir.

---

## 3) Snapshot Şeması

Her snapshot satırında en az şu alanlar bulunur:

| Alan | Açıklama |
|------|----------|
| signal_id | Benzersiz sinyal kimliği |
| ticker | Sembol |
| signal_date | Sinyal tarihi |
| strategy_name | Strateji adı (çoklu strateji varsa) |
| ranking_score | Sıralama skoru |
| raw_signal_flag | Ham sinyal bayrağı (True) |
| signal_source | Kaynak (örn. strategy_version) |
| position_weight | Pozisyon ağırlığı (risk çıktısından, varsa) |
| risk_decision | APPROVE / REJECT |
| risk_reason | Red sebebi (örn. MAX_POSITIONS_REACHED) |
| guardrail_decision | ALLOW / BLOCK |
| guardrail_reason | Blok sebebi |
| execution_status | FILLED, PARTIAL_FILL, FAILED_* vb. |
| execution_price_source | Fiyat kaynağı |
| match_notes | Eşleştirme notları |
| lifecycle_stage_final | En ileri yaşam döngüsü aşaması |
| snapshot_timestamp_utc | Snapshot alındığı zaman (UTC) |

Sinyal tarafında mevcut olan ek özellikler (örn. `breakout_strength`, `volume_ratio`, `trend_strength`, `suggested_priority_rank`) snapshot’a aynen taşınır.

---

## 4) Yaşam Döngüsü Aşamaları

`lifecycle_stage_final` aşağıdaki değerlerden biri olur (ulaşılan en ileri aşama):

| Değer | Açıklama |
|-------|----------|
| SIGNAL_ONLY | Sadece sinyal üretildi; risk satırı yok |
| RISK_REJECTED | Risk reddetti |
| GUARDRAIL_BLOCKED | Risk onayladı, guardrail blokladı |
| GUARDRAIL_PASSED | Risk ve guardrail geçti; execution satırı yok |
| EXECUTION_FAILED | Execution kaydı var ama FILLED/PARTIAL değil |
| EXECUTED | FILLED veya PARTIAL_FILL |
| OPEN_POSITION | Açık pozisyonda (execution + open_positions eşleşmesi) |
| CLOSED_TRADE_LINKED | Trade history’de kapanmış (opsiyonel bağlantı) |

Kurallar:

- Risk satırı yoksa → SIGNAL_ONLY.
- risk_decision ≠ APPROVE → RISK_REJECTED.
- risk APPROVE, guardrail BLOCK → GUARDRAIL_BLOCKED.
- risk APPROVE, guardrail ALLOW, execution satırı yok → GUARDRAIL_PASSED.
- risk APPROVE, guardrail ALLOW, execution_status ∈ {FILLED, PARTIAL_FILL} → EXECUTED.
- Aksi execution durumları → EXECUTION_FAILED.
- Açık pozisyon / trade_history eşleşmeleri ile OPEN_POSITION ve CLOSED_TRADE_LINKED atanır.

---

## 5) Çıktı Dosyaları

Tümü `state_dir` (örn. `outputs/paper_trading`) altındadır:

| Dosya | Yazım | Açıklama |
|-------|--------|----------|
| latest_signal_features.csv | OVERWRITE | Güncel çalıştırmadaki tüm sinyallerin snapshot’ı |
| signal_feature_snapshots.csv | APPEND | Tarihsel snapshot günlüğü (her pipeline çalıştırmasında eklenir) |
| signal_outcome_links.csv | APPEND | signal_id ↔ trade açık/kapanmış bağlantıları (opsiyonel) |

`signal_outcome_links.csv` sütunları: signal_id, ticker, signal_date, strategy_name, lifecycle_stage_final, trade_open_flag, trade_closed_flag, exit_reason, realized_return, realized_pnl.

---

## 6) Veri Kaynakları ve Birleştirme

Snapshot oluşturulurken şu çıktılar kullanılır:

- **latest_signals.csv** — Taban; her satır bir sinyal.
- **latest_risk_checks.csv** — (ticker, strategy_name) ile eşleştirme; risk_decision, risk_reason, position_weight_assumed.
- **portfolio_guardrail_checks.csv** — (ticker, signal_date) ile eşleştirme; guardrail_decision, guardrail_reason.
- **execution_log.csv** — (ticker, signal_date, strategy_name) ile eşleştirme; execution_status, execution_price_source.
- **open_positions.csv** — EXECUTED sinyallerin açık pozisyonda olup olmadığı.
- **trade_history.csv** — Kapanmış trade ile ilişkilendirme (opsiyonel).

Eksik dosya veya boş DataFrame’ler hata üretmez; ilgili alanlar null/boş bırakılır.

---

## 7) Kullanım

**Pipeline içi:** `daily_pipeline_runner` çalıştığında, portfolio engine ve summary’den hemen önce `build_and_write_signal_feature_snapshot(state_dir)` çağrılır. Böylece her günlük çalıştırmada `latest_signal_features.csv` güncellenir ve `signal_feature_snapshots.csv`’e ekleme yapılır.

**Programatik:**

- `build_signal_feature_snapshot(sig_df, risk_df=..., guardrail_df=..., exec_df=..., ...)` — DataFrame’lerden tek seferlik snapshot üretir.
- `write_signal_feature_snapshot(snapshot_df, state_dir, overwrite_latest=..., append_history=...)` — Dosyalara yazar.
- `load_signal_feature_snapshot(state_dir, which="latest"|"history")` — En son veya tarihçe dosyasını okur.
- `link_snapshot_to_trade_outcomes(snapshot_df, open_df=..., trade_history_df=...)` — Trade bağlantı tablosu üretir.

**Experiment Registry:** Deney kaydı alınırken `latest_signal_features.csv`, `signal_feature_snapshots.csv` ve (varsa) `signal_outcome_links.csv` experiment çıktı klasörüne kopyalanır.

---

## 8) Araştırmacı Kullanımı

Bu katman sayesinde ileride şunlar yapılabilir:

- Kazanan / kaybeden trade’lere giden sinyallerin özellik dağılımları.
- Risk red sebeplerinin ve guardrail blok sebeplerinin sıklığı.
- Execution hata türlerine göre sinyal setleri.
- Zaman içinde özellik drift’i.
- Rejim veya strateji bazında sinyal kalitesi.

Bu dokümanda yalnızca veri yapısı ve yaşam döngüsü tanımlanır; yukarıdaki analizler ayrı modüller veya notebook’larda geliştirilir.
