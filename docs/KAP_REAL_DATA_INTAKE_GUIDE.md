# KAP Real Data Intake — BIST KAP Real Data Intake Batch v1

## Amaç

Bu rehber, BIST KAP olay araştırmasına **elle doğrulanmış gerçek veri** eklemenin güvenli yolunu açıklar. Bu katman tamamen **read-only araştırma** kapsamındadır; US scoring formülleri, production `final_score`, etiketler, shadow mantığı, daily orchestrator veya broker/paper/live yolları **değiştirilmez**.

## Hızlı başlangıç — KAP-only mod

Tam US scoring ve legacy validasyon zincirini çalıştırmadan yalnızca KAP araştırma hattını çalıştırın:

```powershell
venv\Scripts\python.exe -m src.stock_scoring.kap_runner --config configs\kap_event_research.yaml
```

Bu mod saniyeler içinde tamamlanır ve şu çıktıları üretir:

- `outputs/scoring/kap_events_normalized.csv`
- `outputs/scoring/kap_event_labels.csv`
- `outputs/scoring/kap_event_study.csv`
- `outputs/scoring/kap_event_type_summary.csv`
- `outputs/scoring/kap_event_decision_gate.json`
- `outputs/scoring/kap_real_data_readiness_report.json`

## Manuel KAP olayı toplama

1. [KAP](https://www.kap.org.tr/) üzerinden bildirimi açın.
2. Bildirim metnini, tarihini, şirket kodunu ve URL’yi kaydedin.
3. Ham metni (`raw_text`) kopyalayın veya arşivleyin.
4. `source_hash` için SHA-256 hash hesaplayın (ham metin + URL birleşimi önerilir).
5. Satırı `data/kap_events_manual_sample.csv` şablonuna ekleyin veya kendi dosyanızı `configs/kap_event_research.yaml` içinde `manual_events_file` olarak işaretleyin.

### Zorunlu CSV alanları

| Alan | Açıklama |
|------|----------|
| `notification_id` | KAP bildirim kimliği (benzersiz) |
| `ticker` | BIST ticker (ör. THYAO) |
| `company_name` | Şirket adı |
| `published_at` | Yayın tarihi (YYYY-MM-DD) |
| `disclosure_type` | Bildirim türü (ör. MATERIAL_DISCLOSURE) |
| `subject` | Bildirim konusu |
| `summary_text` | Kısa özet |
| `raw_text` | Ham bildirim metni |
| `source_url` | KAP bildirim URL’si |
| `source_hash` | SHA-256 kaynak izi |
| `collected_at` | Toplama zaman damgası (ISO-8601) |
| `ingestion_method` | `manual_verified` (gerçek veri için) |

Şablon dosya: `data/kap_events_manual_sample.csv`

## source_url ve source_hash neden zorunlu?

- **source_url**: Her olayın KAP’ta doğrulanabilir bir kaynağı olmalıdır; uydurma veya izsiz satırlar araştırma kanıtı sayılmaz.
- **source_hash**: Ham metnin değişmediğini ve sonradan düzenlenmediğini denetlemek için kullanılır. Decision gate, eksik URL veya hash olan satırlarda **BLOCKED** verir.

Otomatik hash üretimi yalnızca test/fixture senaryolarında (`require_explicit_provenance: false`) kullanılmalıdır; gerçek veri girişinde her satırda açık `source_hash` beklenir.

## BIST ticker fiyatları

Ticker fiyatları şu formatta olmalıdır:

```
data/market_data/bist/{TICKER}.csv
```

Gerekli sütunlar: `Date`, `Close`

Şablon: `data/bist_prices_sample.csv` — kopyalayıp `{TICKER}` ile doldurun.

Örnek hedef: `data/market_data/bist/THYAO.csv`

## XU100 benchmark fiyatları

Benchmark dosyası:

```
data/market_data/bist/XU100.csv
```

Şablon: `data/bist_benchmark_sample.csv`

Event study, olay tarihinden sonraki 1/5/20/60 günlük getirileri XU100’e göre hesaplar. Benchmark yoksa decision gate **MISSING_BENCHMARK_DATA** ile bloklanır.

## Decision gate bloklama koşulları

Aşağıdaki durumlarda gate **BLOCKED_BY_INSUFFICIENT_EVIDENCE** döner:

| Koşul | Blocking reason |
|-------|-----------------|
| Olay yok | `NO_EVENT_DATA` |
| source_url eksik | `MISSING_SOURCE_URL` |
| source_hash eksik | `MISSING_SOURCE_HASH` |
| Synthetic/fixture satır | `SYNTHETIC_EVENT_ROWS` |
| Benchmark dosyası yok/boş | `MISSING_BENCHMARK_DATA` |
| Forward getiri hesaplanamıyor | `FORWARD_RETURNS_NOT_COMPUTABLE` |
| Olay sayısı < min_events_for_watch (20) | `INSUFFICIENT_EVENT_COUNT` |

## Neden hâlâ research-only?

- KAP etiketleri keyword tabanlı yardımcı etiketlerdir; **karar verici değildir**.
- LLM veya otomatik etiketler **actionable** kabul edilmez.
- Aggressive scraping varsayılan yol değildir; güvenli yol manuel doğrulanmış CSV’dir.
- Synthetic fixture sonuçları araştırma kanıtı sayılmaz (`tests/fixtures/kap/` yalnızca test içindir).

## Paper / live neden kapalı?

Decision gate çıktısında her zaman:

- `paper_live_usage`: **BLOCKED**
- `production_scoring_change`: **BLOCKED**

Bu milestone broker entegrasyonu, emir, paper state veya live gate açmaz. US production scoring dosyaları değiştirilmez.

## Sonraki adım

1. En az 20 doğrulanmış KAP olayı toplayın (`source_url` + `source_hash` ile).
2. İlgili ticker’lar için `data/market_data/bist/{TICKER}.csv` fiyat dosyalarını ekleyin.
3. `data/market_data/bist/XU100.csv` benchmark dosyasını doldurun.
4. KAP-only runner’ı çalıştırın ve `kap_real_data_readiness_report.json` içindeki `blocking_reasons` listesinin boşaldığını doğrulayın.
5. Yalnızca gerçek veri ile `evidence_status` yorumlayın; fixture sonuçlarını raporlamayın.

## Smoke batch (1–5 gerçek bildirim)

Gerçek veri yolunu küçük bir operatör batch’i ile doğrulamak için: [KAP_REAL_DISCLOSURE_SMOKE_BATCH.md](KAP_REAL_DISCLOSURE_SMOKE_BATCH.md) ve checklist [KAP_REAL_DISCLOSURE_SMOKE_CHECKLIST.md](KAP_REAL_DISCLOSURE_SMOKE_CHECKLIST.md).
