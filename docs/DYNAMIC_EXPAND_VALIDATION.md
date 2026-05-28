# Dynamic Expand Validation (Rollout Hazırlığı)

Bu doküman, **dynamic expand (faz 3)** davranışını mevcut pipeline artefaktlarından doğrulamak için eklenen analiz aracını açıklar.

## Kullanılan artefaktlar

- `unified_decision.json`
- `unified_position_decisions.csv`
- `monitoring_snapshot.json` (opsiyonel; yoksa rapor kısmi olur)

Not: Bazı koşularda birleşik karar motoru çalıştırılmadıysa `unified_*` artefaktları oluşmayabilir. Script bu durumda bunu raporlar.

## Çalıştırma

Varsayılan olarak `reports/` altını okur ve aynı klasöre çıktı üretir:

```bash
python scripts/dynamic_expand_validation.py --reports-dir reports
```

Eğer artefaktlar state klasörü altında yazıldıysa:

```bash
python scripts/dynamic_expand_validation.py --reports-dir reports --state-dir <STATE_DIR>
```

## Çıktılar

- `reports/dynamic_expand_validation_summary.json`
- `reports/dynamic_expand_validation_report.md`

## Analiz kapsamı

- Expand satır sayısı
- Core vs expand trade sayıları (ALLOW/REDUCE/REJECT)
- Expand ortalama sermaye çarpanı (`capital_multiplier`)
- Expand global REDUCE / risk baskısı / drawdown baskısı durumlarında ortalama çarpan
- Expand REJECT reason dağılımı
- Core vs expand `final_capital` dağılımı (p50/p90/p99)
- Rollout önerisi (heuristic):
  - `safe_to_enable`
  - `enable_with_lower_expand_multiplier`
  - `keep_observe_only`

