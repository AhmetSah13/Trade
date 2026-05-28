# Parametre Stabilite Testi (Phase 1 / Step 2)

## Amaç

Stratejinin edge'inin **tek bir parametre noktasına mı** bağlı olduğunu, yoksa **komşu parametrelerde de** korunup korunmadığını test etmek. Böylece:

- **Overfitting** var mı?
- **Parametre robustness** (parametreye göre dayanıklılık) ne düzeyde?

Net soru: *“Bu strateji gerçekten parametre açısından sağlam mı, yoksa birkaç seçilmiş sayı sayesinde mi iyi görünüyor?”*

---

## Base strategy ve sabit konfig

- **Strateji modu:** `breakout_volume_momentum_exit`
- **Çıkış modu:** `n_day_low_exit`
- **Base parametreler:**
  - `holding_days = 20`
  - `stop_loss = 0.06`
  - `breakout_lookback = 20`
  - `volume_spike_multiplier = 2.0`
  - `exit_lookback = 20`
- **Evren:** Öncelik `data/tickers_nasdaq100.txt`, opsiyonel `data/tickers_semiconductors.txt`
- **Periyot:** 5y

---

## Test tasarımı

### One-factor-at-a-time (önce bu)

- Diğer tüm parametreler **base değerde** sabit.
- Sadece ilgili parametre grid’teki değerlerle taranır.
- Yorumlanabilir ve temiz bir robustness analizi sağlar.

### Taranan parametreler ve değerler

| Parametre | Değerler |
|-----------|----------|
| `breakout_lookback` | 10, 15, 20, 25, 30, 40, 50 |
| `volume_spike_multiplier` | 1.2, 1.5, 2.0, 2.5, 3.0 |
| `holding_days` | 10, 15, 20, 25, 30 |
| `stop_loss` | 0.03, 0.04, 0.05, 0.06, 0.08 |
| `exit_lookback` | 10, 15, 20, 25 |

İstenirse sonra küçük 2D grid’ler eklenebilir (örn. `breakout_lookback × volume_spike_multiplier`, `holding_days × stop_loss`).

---

## Hesaplanan metrikler

Her kombinasyon için:

- `total_trades`, `win_rate`, `cumulative_return`, `max_drawdown`
- `spy_return`, `excess_vs_spy`, `average_return_per_trade`
- **dd_adjusted_score:** `excess_vs_spy - 0.5 * |max_drawdown|`
- **stability_flag:** Kurala dayalı sınıf: `robust` / `moderate` / `fragile`

### stability_flag mantığı

- **Robust:** Komşu parametrelerde `excess_vs_spy` ve `dd_adjusted_score` benzer; yayılım düşük.
- **Fragile:** Tek bir parametre noktasında belirgin sıçrama; edge o noktaya aşırı bağımlı.
- **Moderate:** Bu ikisi arasında.

Hesaplama (grup bazında): Parametre grubundaki tüm değerler için `excess_vs_spy` yayılımı ve tek nokta outlier kontrolü kullanılır.

---

## Çıktılar

| Çıktı | Açıklama |
|-------|----------|
| `outputs/parameter_stability_results.csv` | Tüm koşullar için satır; sütunlar: `parameter_group`, `tested_parameter`, `tested_value`, `base_config_reference`, metrikler, `dd_adjusted_score`, `stability_flag` |
| `outputs/reports/parameter_stability_report.md` | Özet rapor: base strategy, parametre tabloları, en stabil/kırılgan bölgeler, genel verdict |

---

## Kullanım

1. **Araştırma (backtest + CSV):**
   ```bash
   python -m src.parameter_stability_research --ticker-file data/tickers_nasdaq100.txt --period 5y --output outputs/parameter_stability_results.csv
   ```

2. **Rapor (CSV → Markdown):**
   ```bash
   python -m src.parameter_stability_report --input outputs/parameter_stability_results.csv --output outputs/reports/parameter_stability_report.md
   ```

---

## Raporda cevaplanan sorular

1. `breakout_lookback = 20` civarı gerçekten stabil mi?
2. `volume_spike_multiplier = 2.0` özel bir “şanslı nokta” mı?
3. `holding_days = 20` civarında plateau var mı?
4. `stop_loss` küçük değişince sonuç çöküyor mu?
5. `exit_lookback` edge’i çok hassas mı etkiliyor?
6. Genel olarak strateji **robust** mu, **moderate** mi, **fragile** mi?

---

## Teknik notlar

- Mevcut backtest, sinyal ve exit mantığı **değiştirilmez**.
- Mümkün olduğunca mevcut `experiment_runner` / backtest altyapısı kullanılır.
- Modüller: `src/parameter_stability_research.py`, `src/parameter_stability_report.py`.
