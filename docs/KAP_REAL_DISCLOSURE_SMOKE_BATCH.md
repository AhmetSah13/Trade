# KAP Real Disclosure Smoke Batch

Operatör rehberi — 1 ticker, 1–5 gerçek KAP bildirimi ile read-only smoke doğrulama.

Bu doküman, `BIST KAP Real Data Intake Batch v1` sonrası **gerçek veri yolunun çalıştığını** küçük bir elle toplanmış batch ile doğrular. Amaç edge bulmak veya model genişletmek değildir; yalnızca intake → normalize → study → readiness → decision gate hattının gerçek girdilerle açıldığını görmektir.

**Kapsam dışı:** scraping, LLM API, paper/live/broker, production scoring değişikliği, edge iddiası.

Genel intake kuralları için: [KAP_REAL_DATA_INTAKE_GUIDE.md](KAP_REAL_DATA_INTAKE_GUIDE.md)

Checklist: [KAP_REAL_DISCLOSURE_SMOKE_CHECKLIST.md](KAP_REAL_DISCLOSURE_SMOKE_CHECKLIST.md)

---

## Smoke batch hedefi

| Başlangıç (boş şablon) | Smoke sonrası (1–5 gerçek satır + fiyatlar) |
|------------------------|---------------------------------------------|
| `NO_EVENT_DATA` | **kalkmalı** |
| `MISSING_BENCHMARK_DATA` | **kalkmalı** |
| `INSUFFICIENT_EVENT_COUNT` | **kalmalı** (< 20 olay) |
| `paper_live_usage` | **BLOCKED** (her zaman) |
| `production_scoring_change` | **BLOCKED** (her zaman) |

Smoke başarılı sayılır when `blocking_reasons` yalnızca `INSUFFICIENT_EVENT_COUNT` içerir (ve provenance hatası yoktur). Bu, **research pipeline açık** anlamına gelir; **edge kanıtı** anlamına gelmez.

---

## Adım 1 — Tek ticker seçin

1. BIST’te likit ve KAP bildirimi sık olan **tek** bir ticker seçin (ör. THYAO, ASELS, BIMAS — örnek; kendi seçiminizi yapın).
2. Smoke batch boyunca tüm bildirim satırları **aynı ticker** olmalıdır.
3. Seçtiğiniz ticker’ı checklist’e yazın.

**Neden tek ticker?** Fiyat dosyası, olay tarihi kapsamı ve operatör hatası riskini minimize eder.

---

## Adım 2 — 1–5 gerçek KAP bildirimi toplayın

1. [KAP](https://www.kap.org.tr/) sitesinde seçtiğiniz şirketi açın.
2. **Özel durum açıklaması** veya **material event** niteliğindeki bildirimlerden **1 ile 5** tanesini seçin.
3. Her bildirim için tarayıcıdan şunları kaydedin:

| Kaynak alan | CSV sütunu |
|-------------|------------|
| Bildirim no / referans | `notification_id` |
| BIST kodu | `ticker` |
| Şirket adı | `company_name` |
| Yayın tarihi | `published_at` (YYYY-MM-DD) |
| Bildirim türü | `disclosure_type` |
| Konu | `subject` |
| Kısa özet (1–3 cümle, elle) | `summary_text` |
| Tam metin (KAP’tan kopya) | `raw_text` |
| Bildirim URL’si | `source_url` |
| SHA-256 hash (aşağıda) | `source_hash` |
| Toplama zamanı | `collected_at` (ISO-8601) |
| Sabit değer | `ingestion_method` = `manual_verified` |

4. Satırları `data/kap_events_manual_sample.csv` dosyasına ekleyin (header satırını koruyun).

**Örnek satır yapısı (değerler sizin gerçek veriniz olmalıdır):**

```csv
notification_id,ticker,company_name,published_at,disclosure_type,subject,summary_text,raw_text,source_url,source_hash,collected_at,ingestion_method
KAP-THYAO-20250115-001,THYAO,Turk Hava Yollari,2025-01-15,MATERIAL_DISCLOSURE,<KAP konusu>,<ozet>,<ham metin>,https://www.kap.org.tr/...,<64-char-hex>,2026-05-30T12:00:00+00:00,manual_verified
```

**Yapmayın:**

- Uydurma URL veya hash
- `ingestion_method`: `synthetic_fixture`
- Test fixture dosyasını (`tests/fixtures/kap/`) smoke verisi olarak kullanmak

---

## Adım 3 — source_url ve source_hash doldurun

### source_url

- KAP bildirim sayfasının **tam URL**’si.
- Boş bırakılırsa gate: `MISSING_SOURCE_URL`.

### source_hash

Ham metin + URL birleşiminin SHA-256 özeti (küçük harf, 64 karakter).

**PowerShell:**

```powershell
$payload = "<raw_text>|<source_url>"
$bytes = [System.Text.Encoding]::UTF8.GetBytes($payload)
$hash = [System.Security.Cryptography.SHA256]::Create().ComputeHash($bytes)
[BitConverter]::ToString($hash).Replace("-", "").ToLower()
```

**Python:**

```powershell
venv\Scripts\python.exe -c "import hashlib; print(hashlib.sha256(b'RAW_TEXT|https://www.kap.org.tr/...').hexdigest())"
```

`RAW_TEXT` ve URL’yi gerçek değerlerle değiştirin. Hash’i CSV’ye yapıştırın; otomatik üretime güvenmeyin (`require_explicit_provenance: true`).

---

## Adım 4 — Ticker fiyat CSV ekleyin

1. `data/bist_prices_sample.csv` dosyasındaki **yorum satırlarını kopyalamayın** — yalnızca `Date,Close` (ve isteğe bağlı OHLCV) kullanın.
2. Seçtiğiniz ticker için dosya oluşturun:

```
data/market_data/bist/{TICKER}.csv
```

3. **Minimum kapsam:** En erken `published_at` tarihinden **en az 60 işlem günü sonrasına** kadar `Date` + `Close` satırları (config `horizons: [1, 5, 20, 60]`).
4. Veriyi güvenilir bir kaynaktan elle veya mevcut indirme aracınızla alın; scraping bu milestone’da yok.

**Minimum format:**

```csv
Date,Close
2025-01-02,285.50
2025-01-03,287.00
```

Dosya yoksa veya olay tarihi kapsam dışındaysa gate: `FORWARD_RETURNS_NOT_COMPUTABLE` kalır.

---

## Adım 5 — XU100 benchmark CSV ekleyin

1. Aynı tarih aralığını kapsayan benchmark dosyası:

```
data/market_data/bist/XU100.csv
```

2. Zorunlu sütunlar: `Date`, `Close`
3. Şablon: `data/bist_benchmark_sample.csv` (yorum satırları hariç)

Benchmark yoksa gate: `MISSING_BENCHMARK_DATA` kalır.

---

## Adım 6 — KAP-only modu çalıştırın

```powershell
venv\Scripts\python.exe -m src.stock_scoring.kap_runner --config configs\kap_event_research.yaml
```

Beklenen süre: birkaç saniye (US scoring / legacy validasyon zinciri **çalışmaz**).

---

## Adım 7 — blocking_reasons yorumlayın

### Okunacak dosyalar

1. `outputs/scoring/kap_real_data_readiness_report.json` — birincil readiness raporu
2. `outputs/scoring/kap_event_decision_gate.json` — decision gate özeti
3. `outputs/scoring/kap_events_normalized.csv` — normalize edilmiş olaylar
4. `outputs/scoring/kap_event_study.csv` — satır bazında `return_status`

### Smoke başarı kriteri

`kap_real_data_readiness_report.json` içinde:

```json
"blocking_reasons": ["INSUFFICIENT_EVENT_COUNT"]
```

ve `provenance` altında:

- `missing_source_url_count`: 0
- `missing_source_hash_count`: 0
- `synthetic_event_count`: 0
- `benchmark_available`: true
- `event_count`: 1–5
- `valid_event_return_count`: > 0 (fiyat kapsamı yeterliyse)

### Kalkması beklenen blocking reason’lar

| Reason | Ne zaman kalkar |
|--------|------------------|
| `NO_EVENT_DATA` | CSV’de en az 1 geçerli satır |
| `MISSING_BENCHMARK_DATA` | `data/market_data/bist/XU100.csv` dolu ve geçerli |

### Kalması beklenen blocking reason

| Reason | Neden |
|--------|--------|
| `INSUFFICIENT_EVENT_COUNT` | `min_events_for_watch: 20`; smoke batch 1–5 olay |

### Hâlâ BLOCKED kalırsa (smoke başarısız)

| Reason | Operatör aksiyonu |
|--------|-------------------|
| `MISSING_SOURCE_URL` | Her satırda KAP URL doldurun |
| `MISSING_SOURCE_HASH` | Her satır için SHA-256 hesaplayın |
| `SYNTHETIC_EVENT_ROWS` | `ingestion_method` = `manual_verified` yapın |
| `FORWARD_RETURNS_NOT_COMPUTABLE` | Ticker/XU100 fiyat aralığını olay tarihlerini kapsayacak şekilde uzatın |
| `NO_EVENT_DATA` | CSV path ve sütun adlarını kontrol edin |

### Decision gate — smoke sonrası beklenen durum

| Alan | Beklenen |
|------|----------|
| `decision` | `BLOCKED_BY_INSUFFICIENT_EVIDENCE` veya `COLLECT_MORE_DATA` |
| `evidence_status` | `BLOCKED_BY_DATA_READINESS` veya `INSUFFICIENT_SAMPLE` |
| `paper_live_usage` | `BLOCKED` |
| `production_scoring_change` | `BLOCKED` |

**Edge veya “promising evidence” beklemeyin** — 1–5 olay smoke için yeterli değildir.

---

## Smoke sonrası (bu milestone dışı)

20+ doğrulanmış olay birikince `INSUFFICIENT_EVENT_COUNT` kalkabilir; o aşamada yalnızca `evidence_status` research amaçlı yorumlanır. Paper/live hâlâ **BLOCKED** kalır.

---

## İlgili dosyalar

| Dosya | Rol |
|-------|-----|
| `data/kap_events_manual_sample.csv` | Manuel KAP girişi |
| `data/bist_prices_sample.csv` | Ticker fiyat format şablonu |
| `data/bist_benchmark_sample.csv` | XU100 format şablonu |
| `configs/kap_event_research.yaml` | KAP-only config |
| `docs/KAP_REAL_DISCLOSURE_SMOKE_CHECKLIST.md` | Operatör checklist |
