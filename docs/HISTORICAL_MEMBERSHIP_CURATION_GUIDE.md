# Historical Membership Curation Guide

## 1. Amaç

Bu rehber, production `data/historical_membership.csv` dosyasını **elle doğrulanmış kaynaklardan** hazırlamak için staging, source registry ve verification log workflow'unu tanımlar.

## 2. Neden historical membership gerekiyor?

PIT (point-in-time) replay ve survivorship kontrolü, bir ticker'ın belirli bir tarihte evrende olup olmadığını bilmeden güvenilir değerlendirme yapamaz. Historical membership, ticker bazlı `effective_from` / `effective_to` aralıklarıyla bu bilgiyi taşır.

## 3. Neden uydurma data kullanılmamalı?

Uydurulmuş membership satırları PIT gate'i sahte şekilde iyileştirir ve replay sonuçlarını yanıltır. Synthetic fixture yalnızca test ortamında kullanılır; production survivorship kontrolü sayılmaz.

## 4. Template kolonları

Production / staging şeması:

| Kolon | Açıklama |
|-------|----------|
| `ticker` | Büyük harf ticker |
| `effective_from` | Üyelik başlangıç tarihi (YYYY-MM-DD) |
| `effective_to` | Üyelik bitiş tarihi (YYYY-MM-DD) |
| `universe` | Evren adı (ör. `sp500`) |
| `source` | Source registry'deki `source_id` |
| `source_as_of_date` | Kaynağın alındığı / doğrulandığı tarih |
| `notes` | Elle doğrulama notları |

Template: `data/historical_membership.template.csv`

## 5. Staging dosyası nasıl hazırlanır?

1. Template'i kopyalayın → `data/historical_membership.staging.csv`
2. Her satır için kaynak ve tarih aralığını elle doğrulayın
3. `source` alanına registry'deki `source_id` yazın
4. Otomatik promotion yapılmaz; staging yalnızca validation için kullanılır
5. Runner: `historical_membership_curation` modülü staging'i validate eder

## 6. Source registry nasıl doldurulur?

Template: `data/historical_membership_sources.template.csv`  
Production registry: `data/historical_membership_sources.csv`

Her kaynak için:

- `source_id`: staging `source` alanıyla eşleşen benzersiz kimlik
- `source_type`: `official_index_provider`, `exchange_reference`, `vendor_dataset`, `manually_curated_public_record`, `internal_reconstruction`, `unknown`
- `verification_status`: `VERIFIED`, `PARTIALLY_VERIFIED`, `UNVERIFIED`, `REJECTED`
- `license_or_usage_note`: kullanım/lisans kısıtı

## 7. Verification log nasıl tutulur?

Template: `data/historical_membership_verification_log.template.csv`  
Production log: `data/historical_membership_verification_log.csv`

Her doğrulanmış satır veya satır grubu için:

- `verification_id`, `ticker`, `universe`, tarih aralığı
- `source_id`, `verified_by`, `verification_date`, `verification_method`
- `verification_status`: `VERIFIED`, `NEEDS_REVIEW`, `REJECTED`

## 8. Production import gate şartları

Production dosyası **otomatik oluşturulmaz**. Manuel import yalnızca şu koşullarda değerlendirilir:

- Staging schema geçerli
- HIGH severity staging issue yok
- Source registry mevcut ve kaynaklar doğrulanmış
- Verification log mevcut
- `production_promotion_gate`: `READY_FOR_MANUAL_REVIEW` veya `READY_FOR_VALIDATED_IMPORT`
- `production_file_should_be_created`: her zaman `false`

Onay sonrası: staging → `data/historical_membership.csv` **manuel kopyalanır**, ardından PIT coverage validation yeniden çalıştırılır.

## 9. PIT gate nasıl BLOCKED / WATCH / PASS olur?

| Durum | Koşul |
|-------|-------|
| **BLOCKED** | Production dosyası yok, schema geçersiz, synthetic source, coverage düşük, HIGH issue |
| **WATCH** | Production dataset var; ticker/replay coverage ≥ %70; kaynak metadata kısmen tam |
| **PASS** | Non-synthetic production dataset; source/source_as_of_date tam; ticker + replay coverage ≥ %95; overlap/invalid row oranı düşük |

Curation aşaması PIT gate'i doğrudan açmaz; yalnızca production import öncesi veri kalitesi kapısıdır.

## 10. Do-not-do listesi

- Uydurma historical membership satırı yazma
- Staging'i otomatik production'a taşıma
- Synthetic fixture'ı production sayma
- PIT gate PASS'i paper/live/broker hazır sayma
- Doğrulanmamış kaynakla production import yapma
- Otomatik internet/API download (bu milestone kapsamı dışı)
