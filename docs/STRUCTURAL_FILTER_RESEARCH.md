# Structural Filter Research

## Amaç

Bu modül, mevcut **breakout + hacim + momentum** stratejisi için **yapısal filtrelerin** (market regime, relative strength, trend quality) tam örneklem performansını nasıl etkilediğini araştırır. Soru:

- Basit parametre oynaklıkları yerine,
- **rejim / güç / trend kalitesi filtreleri**

uygulandığında edge iyileşiyor mu, yoksa strateji yapısal olarak zayıf mı?

---

## Test edilen filtreler

- **Market regime filter**
  - `none`
  - `spy_above_sma200` – SPY > SMA200 ise piyasa uptrend kabul edilir.
  - `qqq_above_sma200` – QQQ > SMA200 ise piyasa uptrend kabul edilir.

- **Relative strength filter (SPY’a göre)**
  - `none`
  - `rs_3m_positive` – Hissenin son ~3 ay getirisi hem pozitif hem de SPY’ın üzerindeyse girişe izin verilir.
  - `rs_6m_positive` – Benzer mantıkla ~6 ay.

- **Trend quality filter**
  - `none`
  - `close_above_sma50`
  - `sma50_above_sma200`
  - `close_above_sma50_and_sma50_above_sma200`

Bu filtreler, giriş anında **yalnızca belirli piyasa ve trend koşullarında** pozisyon açılmasına izin verir.

---

## Metodoloji (özet)

1. `portfolio_backtest_runner.load_strategy_data` ile temel veri seti ve indikatörler yüklenir (`breakout_lookback`, `volume_spike_multiplier` sabit).
2. SPY ve QQQ için fiyat verileri alınır; SMA200 ve rolling getiriler hesaplanır.
3. Her ticker DataFrame’ine:
   - `spy_above_sma200`, `qqq_above_sma200`
   - `rs_3m_positive`, `rs_6m_positive`
   - `close_above_sma50`, `sma50_above_sma200`, `close_above_sma50_and_sma50_above_sma200`
   gibi kolonlar eklenir.
4. `backtest.get_all_candidate_trades` ile tüm aday trade’ler üretilir.
5. Her filtre konfigürasyonu için:
   - Giriş gününde (entry_date) filtre koşulu sağlanmayan trade’ler **tamamen atılır**.
   - Kalan trade’ler mevcut portföy inşa katmanıyla (slot seçimi, ağırlıklandırma, equity) simüle edilir.
6. Tüm kombinasyonlar için:
   - `total_trades`, `win_rate`, `cumulative_return`, `max_drawdown`, `spy_return`, `excess_vs_spy`, `average_return_per_trade`, `average_holding_duration_days`, `utilization_ratio`, `dd_adjusted_score` hesaplanır.

---

## Çıktılar

- `outputs/structural_filter_research_summary.csv`  
  Her filtre kombinasyonu (market_regime × relative_strength × trend_quality) için bir satır.
- `outputs/reports/structural_filter_research_report.md`  
  Strateji bağlamı, test edilen filtreler, tam tablo, en iyi filtreler ve verdict.

---

## Örnek CLI kullanımı

```powershell
# Varsayılan parametrelerle (breakout_lookback=10, volume_spike_multiplier=1.5)
python -m src.structural_filter_research `
  --ticker-file data/tickers_nasdaq100.txt `
  --period 5y `
  --max-positions 5 `
  --position-sizing equal_weight `
  --ranking-mode combined_score

# Çıktı yollarını özelleştirerek
python -m src.structural_filter_research `
  --output-csv outputs/structural_filter_research_summary.csv `
  --output-report outputs/reports/structural_filter_research_report.md
```

---

## Yorum rehberi

- Eğer bazı filtre kombinasyonları:
  - `total_trades` biraz azalsa bile
  - `dd_adjusted_score` ve `excess_vs_spy` değerlerini anlamlı biçimde iyileştiriyorsa  
  → Edge’in **rejim / güç / trend kalitesiyle koşullandığı**, yani yapısal filtrelerle “kurtarılabilir” olduğu düşünülebilir.

- Eğer filtreler:
  - Hem trade sayısını düşürüp
  - Hem de `dd_adjusted_score`’u belirgin biçimde artırmıyorsa  
  → Stratejinin çekirdek hipotezinin zayıf veya dönemsel olduğu, daha derin bir redesign gerektiği sinyalini verir.

- Çok az sayıda kombinasyon dramatik şekilde iyi görünüyorsa:
  - Bu kombinasyonların **walk-forward** veya farklı evren/dönemlerde yeniden test edilmesi,
  - Tek seferlik “lucky slice” mı, yoksa tekrarlanabilir edge mi olduğunun kontrolü gerekir.

