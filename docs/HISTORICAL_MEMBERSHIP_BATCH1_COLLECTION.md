# Historical Membership Batch1 Collection

## 1. Batch amacı

Batch1, primary observation ticker’ları (MU, AMD, INTC, QCOM, CSCO) için **elle doğrulanmış** historical membership kanıtını toplamak üzere doldurulabilir şablonlar ve kontrol listesi sağlar. Bu adım veri üretmez; yalnızca manual collection sürecini yapılandırır.

## 2. Kapsam: MU, AMD, INTC, QCOM, CSCO

İlk batch yalnızca bu beş ticker’a odaklanır. Diğer universe ticker’ları sonraki batch’lere bırakılır.

## 3. Neden bu ticker’lar seçildi?

- Manual dry-run **primary observation basket** ile hizalıdır
- Historical membership collection queue’da **HIGH** öncelik taşırlar
- PIT replay coverage gap’lerini kapatmak için en acil gözlem setidir

## 4. Doldurulacak dosyalar

| Dosya | Amaç |
|-------|------|
| `data/historical_membership.staging.batch1.template.csv` | Staging satır şablonları (TODO alanları) |
| `data/historical_membership_sources.batch1.template.csv` | Kaynak registry şablonları |
| `data/historical_membership_verification_log.batch1.template.csv` | Verification log şablonları |
| `outputs/scoring/historical_membership_batch1_required_records.csv` | Ticker bazlı görev özeti |
| `outputs/scoring/historical_membership_batch1_verification_checklist.csv` | Doğrulama kontrol listesi |

Doğrulama sonrası birleştirme hedefi (manuel):

- `data/historical_membership.staging.csv`
- `data/historical_membership_sources.csv`
- `data/historical_membership_verification_log.csv`

## 5. Kaynak doğrulama standardı

Her membership satırı için:

1. Birincil kaynak belgesi veya resmi liste snapshot’ı
2. `source_id` registry ile eşleşme
3. `verification_log` satırı (`verification_status` yalnızca doğrulama sonrası `VERIFIED`)
4. `license_or_usage_note` doldurulmuş olmalı

## 6. Hangi alanlar boş bırakılmamalı?

Doğrulama tamamlandıktan sonra staging satırında:

- `ticker`, `universe`
- `effective_from`, `effective_to` (veya açık uçlu üyelik notu)
- `source`, `source_as_of_date`
- `notes` (kısa doğrulama özeti)

Şablondaki `TODO_*` değerleri production öncesi **tamamen** değiştirilmelidir.

## 7. Uydurma veri yasağı

- Tahmini veya kaynaksız `effective_from` / `effective_to` yazmayın
- Synthetic/test fixture kaynaklarını production staging’e kopyalamayın
- Batch şablonunu doğrulanmış veri sanmayın

## 8. Staging validation nasıl çalıştırılır?

```bash
venv\Scripts\python.exe -m src.stock_scoring.runner --config configs\stock_scoring.yaml
```

Kontrol edilecek outputlar:

- `historical_membership_curation_report.json`
- `historical_membership_staging_validation_summary.csv`
- `pit_readiness_report.json`

`production_promotion_gate` yalnızca manuel review sonrası `READY_FOR_*` olabilir; otomatik promotion yoktur.

## 9. Production import neden otomatik değil?

- Survivorship kontrolü insan onayı gerektirir
- Kaynak provenance ve verification log zorunludur
- `data/historical_membership.csv` yalnızca manuel, review edilmiş import ile oluşturulmalıdır

## 10. PIT gate nasıl tekrar değerlendirilecek?

1. Doğrulanmış staging → production `data/historical_membership.csv` (manuel kopya)
2. Runner ile PIT coverage validation yeniden çalıştır
3. `pit_readiness_report.json` ve `data_readiness_gate_report.json` incele
4. PIT gate BLOCKED → WATCH → PASS geçişi yalnızca gerçek coverage metriklerine göre olur

Batch1 şablonları hazır olması PIT gate’i **açmaz**.

## 11. Do-not-do listesi

- Batch template’leri commit edilmiş olsa bile doğrulanmış veri sayma
- `data/historical_membership.csv` otomatik oluşturma
- Paper/live/broker entegrasyonunu bu batch ile gerekçelendirme
- TODO alanlarını tahminle doldurma
- PIT gate PASS’i paper-ready sanma
