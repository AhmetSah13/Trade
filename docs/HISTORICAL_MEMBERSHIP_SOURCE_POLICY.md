# Historical Membership Source Policy

## 1. Kabul edilebilir kaynak türleri

| source_type | Açıklama |
|-------------|----------|
| `official_index_provider` | Resmi endeks sağlayıcısı (ör. S&P, NASDAQ) |
| `exchange_reference` | Borsa referans listesi |
| `vendor_dataset` | Lisanslı üçüncü taraf dataset |
| `manually_curated_public_record` | Kamuya açık kayıtlardan elle derleme |
| `internal_reconstruction` | İç metodoloji ile reconstruction (ekstra doğrulama gerekir) |
| `unknown` | Tür belirlenmemiş — production import için yetersiz |

## 2. Kısmi kaynak nasıl işaretlenir?

Source registry'de `verification_status: PARTIALLY_VERIFIED` kullanın. Verification log'da hangi ticker/tarih aralıklarının doğrulandığını ayrıntılandırın. PARTIALLY_VERIFIED kaynaklar staging'de kullanılabilir ancak `production_promotion_gate` genelde `READY_FOR_MANUAL_REVIEW` kalır.

## 3. Unverified kaynak neden PIT gate açamaz?

PIT gate, survivorship ve membership kontrolünün güvenilir olduğunu varsayar. `UNVERIFIED` veya registry'de olmayan kaynaklar HIGH severity issue üretir ve production promotion'ı BLOCKED tutar.

## 4. Synthetic fixture neden production sayılmaz?

`synthetic_fixture`, `test_fixture`, `fixture` kaynakları test amaçlıdır. Production PIT gate bu kaynaklarla PASS olmaz; `survivorship_risk_status` `NOT_CONTROLLED` kalır.

## 5. License/usage note neden gerekli?

Veri provenance ve yasal kullanım sınırlarını belgelemek için `license_or_usage_note` zorunludur. Eksik lisans notu manuel review sırasında red flag oluşturur.

## 6. Manual verification standardı

Her production adayı satır için:

1. Kaynak belgesi / snapshot tarihi kayıt altına alınır
2. `verification_log` satırı oluşturulur (`verified_by`, `verification_date`, `verification_method`)
3. Ticker + tarih aralığı kaynakla cross-check edilir
4. `verification_status: VERIFIED` yalnızca tam eşleşmede verilir

## 7. Source metadata zorunlulukları

Staging satırı:

- `source`: registry'deki `source_id` ile eşleşmeli
- `source_as_of_date`: dolu olmalı

Source registry satırı:

- `source_id`, `source_name`, `source_type`, `verification_status` zorunlu
- `license_or_usage_note` production import review için beklenir
