# KAP Real Disclosure Smoke Batch — Operatör Checklist

Smoke batch tamamlanmadan önce ve sonra işaretleyin. Bu checklist research kanıtı veya edge onayı **vermez**.

**Ticker (tek):** ___________________

**Batch tarihi:** ___________________

---

## A. Veri toplama

- [ ] KAP sitesinden **1–5 gerçek** bildirim seçildi (aynı ticker)
- [ ] Her satır için `notification_id` benzersiz
- [ ] `published_at` KAP’taki yayın tarihi ile eşleşiyor
- [ ] `ingestion_method` = `manual_verified` (synthetic/fixture değil)
- [ ] `raw_text` KAP’tan kopyalandı (özet değil, ham metin)
- [ ] `summary_text` operatör özeti (1–3 cümle)

## B. Provenance (zorunlu)

- [ ] Her satırda `source_url` dolu (KAP bildirim URL’si)
- [ ] Her satırda `source_hash` dolu (SHA-256, 64 hex karakter)
- [ ] Hash, `raw_text|source_url` (veya dokümandaki formül) ile yeniden üretildiğinde eşleşiyor

## C. Fiyat verisi

- [ ] `data/market_data/bist/{TICKER}.csv` oluşturuldu
- [ ] Dosyada `Date` ve `Close` sütunları var
- [ ] En erken olay tarihinden **≥ 60 işlem günü** sonrasına kadar kapsam var
- [ ] `data/market_data/bist/XU100.csv` oluşturuldu (aynı tarih aralığı)
- [ ] Şablon dosyalardaki `#` yorum satırları fiyat CSV’lerine **kopyalanmadı**

## D. Çalıştırma

- [ ] `venv\Scripts\python.exe -m src.stock_scoring.kap_runner --config configs\kap_event_research.yaml` çalıştırıldı
- [ ] Komut birkaç saniyede tamamlandı (timeout yok)

## E. Smoke başarı doğrulama

`outputs/scoring/kap_real_data_readiness_report.json` kontrol:

- [ ] `NO_EVENT_DATA` **yok**
- [ ] `MISSING_BENCHMARK_DATA` **yok**
- [ ] `MISSING_SOURCE_URL` **yok**
- [ ] `MISSING_SOURCE_HASH` **yok**
- [ ] `SYNTHETIC_EVENT_ROWS` **yok**
- [ ] `FORWARD_RETURNS_NOT_COMPUTABLE` **yok** (fiyat kapsamı yeterliyse)
- [ ] `INSUFFICIENT_EVENT_COUNT` **var** (1–5 olay smoke için beklenen)
- [ ] `event_count`: _____ (1–5 aralığında)
- [ ] `valid_event_return_count`: _____ (> 0 beklenir)
- [ ] `benchmark_available`: true
- [ ] `paper_live_usage`: BLOCKED
- [ ] `production_scoring_change`: BLOCKED

## F. Yapılmaması gerekenler

- [ ] Fixture dosyası (`tests/fixtures/kap/`) smoke verisi olarak kullanılmadı
- [ ] Scraping veya otomatik KAP indirme eklenmedi
- [ ] LLM API çağrısı yapılmadı
- [ ] Smoke sonuçları edge / alpha iddiası olarak raporlanmadı
- [ ] US production scoring dosyaları değiştirilmedi

---

**Smoke sonucu:** ☐ BAŞARILI (yalnızca `INSUFFICIENT_EVENT_COUNT` kaldı) · ☐ BAŞARISIZ (yukarıdaki tabloya göre düzelt)

**Operatör imzası / not:** ___________________
