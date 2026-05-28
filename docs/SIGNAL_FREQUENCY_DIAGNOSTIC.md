# Signal Frequency Diagnostic v1

## Amaç

`signal_frequency_diagnostic.py`, son N işlem günü için sinyal hunisini günlük bazda ölçer:

```text
candidate_trades_on_date
→ raw_signals_after_structural_filters
→ ranked_signals
→ after_quality_filter
→ after_portfolio_construction
→ after_risk_controls
→ final_signals_today
```

Bu, “bugün 0 sinyal normal mi?” sorusunu daha doğru çerçeveye taşır:

- Strateji ara sıra mı sessiz?
- Yoksa çoğu gün neredeyse hiç fırsat üretmiyor mu?

## Ne üretir?

Çıktılar:

- Markdown rapor:
  - `outputs/diagnostics/signal_frequency_report.md`
- Günlük kırılım CSV:
  - `outputs/diagnostics/signal_frequency_daily_breakdown.csv`
- JSON özet:
  - `outputs/diagnostics/signal_frequency_report.json`

## Nasıl çalıştırılır?

Varsayılan (son 20 gün, 1y data):

```bash
python -m src.signal_frequency_diagnostic
```

Son 60 gün:

```bash
python -m src.signal_frequency_diagnostic --window-days 60
```

Belirli bir as_of_date ile:

```bash
python -m src.signal_frequency_diagnostic --as-of-date 2026-03-16
```

Kalite filtresi ve portföy inşası ile:

```bash
python -m src.signal_frequency_diagnostic --use-signal-quality-filter --min-quality-score 0.6 --use-portfolio-construction --portfolio-construction-mode score_weighted
```

## Rapor nasıl yorumlanır?

### Sıfır sinyal günleri

- Eğer `candidate_trades_on_date` sık sık 0 ise:
  - breakout/volume giriş koşulları o gün tetiklenmiyor demektir.
- Eğer `candidate_trades_on_date > 0` iken `raw_signals_after_structural_filters` sık 0 ise:
  - yapısal filtreler (rejim/RS/trend) çok dar olabilir.
- Eğer `raw > 0` iken `final = 0` oluyorsa:
  - kalite/portföy/risk aşamaları aşırı kısıtlıyor olabilir.

### Plain-language sınıflandırma

Rapor, son N gün içinde `final_signals_today > 0` olan gün oranına göre:

- `healthy_selective` (>= %60)
- `moderately_selective` (>= %30)
- `overly_sparse` (>= %10)
- `nearly_inactive` (< %10)

Bu, paper trading için strateji “yeterince fırsat üretiyor mu?” sorusuna hızlı yanıt sağlar.

## Limitasyonlar (v1)

- Risk/drawdown aşaması tarihsel olarak stateful olduğu için v1’de **tarihsel risk simülasyonu yapılmaz**.
  - `after_risk_controls` ve `final_signals_today` şu an “ALLOW varsayımı” ile raporlanır.
  - Bu durum raporda `notes` alanında açıkça belirtilir.
- Amaç overengineer etmek değil; en çok “bottleneck nerede?” sorusuna yanıt vermektir.

