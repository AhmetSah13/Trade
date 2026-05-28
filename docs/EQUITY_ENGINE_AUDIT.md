# Equity Engine Audit

## Neden bu audit var?

Portföy özsermaye evrimi, kümülatif getiri ve drawdown hesapları tüm downstream araştırmanın (ranking, sinyal frekansı, cross-universe, vb.) temelidir. Bu hesaplarda hata varsa sonuçlar güvenilir olmaz. Equity Engine Audit, motorun **iç tutarlılığını** doğrulayarak:

- Kümülatif getirinin equity curve'den doğru türetildiğini,
- Trade getirilerinin özsermayeye doğru uygulandığını,
- Ağırlık/sermaye sınırlarının aşılmadığını,
- Max drawdown'ın equity serisinden doğru hesaplandığını

kontrol eder. Monte Carlo veya walk-forward gibi ileri araştırmalara geçmeden önce bu adımın PASS ağırlıklı olması önerilir.

---

## Ne kontrol edilir?

| Kontrol | Açıklama |
|--------|-----------|
| **file_presence_*** | trade_log.csv, equity_curve.csv, summary (csv/json), metadata.json varlığı |
| **cumulative_return_sanity** | `final_equity / initial_equity - 1` ile summary'deki cumulative_return eşleşmesi |
| **drawdown_sanity** | Equity curve'den yeniden hesaplanan max drawdown ile summary max_drawdown eşleşmesi |
| **equity_reconstruction** | Trade log'dan formülle (`equity *= 1 + w * r`) yeniden kurulan son özsermaye ile equity curve son değeri |
| **weight_allocation_sanity** | position_weight ∈ [0,1], allocated_capital_at_entry ≤ portfolio_equity_at_entry |
| **trade_level_consistency** | Örnek trade'larda `equity_at_exit ≈ equity_at_entry * (1 + w * return_pct)` |
| **extreme_result_flags** | cumulative_return > 10, max_drawdown < -95%, aşırı excess_vs_spy, imkansız getiri/utilisation kombinasyonu |

---

## PASS / WARN / FAIL anlamı

- **PASS:** Kontrol kriteri sağlandı; tutarlılık var.
- **WARN:** Kesin hata değil ama inceleme önerilir (eksik dosya, aşırı sonuç bayrağı, vb.).
- **FAIL:** Kriter ihlali; özellikle cumulative_return, drawdown veya equity_reconstruction FAIL ise motor tarafında hata olasılığı yüksektir.

---

## Bilinen sınırlamalar

- **Tarih sırası:** Equity curve CSV satır sırası, trade çıkış kronolojisine göre kabul edilir; aynı günde birden fazla çıkış varsa satır sırası önemlidir.
- **Tam yeniden kurulum:** Sadece trade log'daki alanlarla yeniden kurulum yapılır; gerçek motorla bire bir aynı sıra ve aynı formül kullanılır. Farklı bir sıra veya ek etkiler (ör. vergi) varsa küçük farklar görülebilir.
- **Gross exposure:** Tarih bazında toplam açık ağırlık (gross > 1) şu an trade log'dan tam çıkarılmıyor; ileride eklenebilir.

---

## Örnek CLI kullanımı

```powershell
# Deney klasörü ile (önerilen)
python -m src.equity_engine_audit --experiment outputs/experiments/portfolio_test_nasdaq100

# Çıktı yolları
python -m src.equity_engine_audit --experiment outputs/experiments/portfolio_nasdaq100_5 --output-csv outputs/equity_engine_audit.csv --output-report outputs/reports/equity_engine_audit_report.md

# Dosya yolu override (opsiyonel)
python -m src.equity_engine_audit --experiment outputs/experiments/portfolio_test_semis_3 --trade-log path/to/trade_log.csv --equity-curve path/to/equity_curve.csv
```

---

## Çıktılar

- **outputs/equity_engine_audit.csv:** Her kontrol için bir satır; experiment_name, check_name, status, reported_value, derived_value, absolute_difference, relative_difference, notes.
- **outputs/reports/equity_engine_audit_report.md:** Deney bağlamı, özet tablo, özsermaye tutarlılığı, ağırlık kontrolleri, trade log notları, aşırı sonuç uyarıları, nihai audit kararı.
