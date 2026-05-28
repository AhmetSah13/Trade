# Ranking Robustness Test

Bu modül, breakout_volume_momentum_exit + n_day_low_exit (holding_days=20, exit_lookback=20) stratejisinde portföy sonuçlarının gerçekten **ranking katmanı** tarafından mı üretildiğini, yoksa zayıf / rastgele ranking altında da benzer sonuçlar alınıp alınamayacağını test eder.

## Amaç

- breakou_strength ranking modu gerçekten **alpha** üretiyor mu?
- baseline (score_at_entry) yeterli mi?
- Random ranking ile benzer sonuçlar elde edilebilir mi?
- Güçlü görünen portföy sonucu, sadece sinyal/exit katmanının bir yan ürünü mü, yoksa ranking konsantrasyonu kritik mi?

## Test edilen strateji

- `ticker_file = data/tickers_semiconductors.txt`
- `period = 5y`
- `strategy_mode = breakout_volume_momentum_exit`
- `stop_loss = 0.06`
- `breakout_lookback = 20`
- `volume_spike_multiplier = 1.5`
- `exit_mode = n_day_low_exit`
- `holding_days = 20`
- `exit_lookback = 20`

Portföy grid’i:

- `max_positions = 1, 3, 5`
- `ranking_mode`:
  - `baseline` (score_at_entry)
  - `breakout_strength`
  - `random` (kontrol)

## Mimari ve implementasyon

### 1. Deterministik ranking (baseline, breakout_strength)

Modül, mevcut portföy altyapısını tekrar kullanır:

- Veri + indikatör: `_load_and_enrich_data` ( `portfolio_simulation_runner` )
- Portföy backtest: `run_portfolio_backtest` ( `backtest.py` )
- Benchmark: `compute_spy_benchmark_return`

Her (ranking_mode, max_positions) kombinasyonu için tek bir portföy backtest çalıştırılır ve şu metrikler kaydedilir:

- `strategy_name`
- `ticker_file`, `period`
- `exit_mode`, `holding_days`
- `max_positions`
- `ranking_mode`
- `total_trades`, `win_rate`
- `cumulative_return`, `max_drawdown`
- `spy_return`, `excess_vs_spy`
- `average_holding_duration_days`
- `average_concurrent_positions`
- `utilization_ratio`
- `skipped_trades_due_to_full_capacity`

### 2. Random ranking kontrolü

Çekirdek backtest motoru **değiştirilmeden**, sadece portföy seçim katmanına hafif bir ekleme yapılır:

- `run_portfolio_backtest` içinde:
  - `ranking_mode == "random"` ise:
    - Tüm üretilen `Trade` listesi için her trade’e bir adet rastgele skor atanır (`rng.random()`).
    - Sıralama anahtarı: `(entry_date, random_key, ticker)`.
  - Diğer modlarda:
    - Eski davranış korunur: `(entry_date, -ranking_score, ticker)`.
- Bu sayede:
  - **Giriş/çıkış mantığı aynı kalır**, sadece aynı gün gelen sinyaller arasındaki seçim sırası değişir.
  - Random ranking, “aynı sinyal seti + aynı exit” üzerinde saf bir **portföy seçim randomizasyonu** sağlar.

### 3. Random kontrol tasarımı

Tek seferlik bir random run gürültülü olacağından, modül:

- `ranking_mode="random"` için **N adet run** çalıştırır (varsayılan `random_runs = 50`).
- Her run, farklı bir seed ile bağımsız RNG kullanır (`np.random.default_rng(base_seed + run_idx + max_pos*1000)`).

Her (max_positions, run_index) kombinasyonu için:

- Aynı metrikler kaydedilir (`total_trades`, `cumulative_return`, `max_drawdown`, `excess_vs_spy`, kapasite metrikleri).

Daha sonra bu run’lardan dağılım istatistikleri üretilir:

- `random_mean_cumulative_return`
- `random_median_cumulative_return`
- `random_std_cumulative_return`
- `random_mean_excess_vs_spy`
- `random_median_excess_vs_spy`
- `random_p05_excess_vs_spy`, `random_p95_excess_vs_spy`
- `random_mean_max_drawdown`
- `random_median_max_drawdown`
- Kapasite metrikleri için ortalamalar: `average_holding_duration_days`, `average_concurrent_positions`, `utilization_ratio`, `skipped_trades_due_to_full_capacity`

## Çıktı dosyaları

- **Ana karşılaştırma CSV:**  
  `outputs/ranking_robustness_comparison.csv`

  İçerik:

  - Deterministik satırlar (baseline, breakout_strength):
    - Yukarıda sayılan portföy metrikleri.
  - Random satırlar (her max_positions için 1 satır):
    - Yukarıdaki random dağılım istatistikleri.

- **Random run detay CSV (opsiyonel):**  
  `outputs/ranking_robustness_random_runs.csv`

  - Her satır: tek bir random run (run_index, seed, max_positions, per-run metrikler).

## CLI kullanımı

Analiz:

```powershell
python -m src.ranking_robustness_research `
  --ticker-file data/tickers_semiconductors.txt `
  --period 5y `
  --strategy-mode breakout_volume_momentum_exit `
  --stop-loss 0.06 `
  --breakout-lookback 20 `
  --volume-spike-multiplier 1.5 `
  --exit-mode n_day_low_exit `
  --holding-days 20 `
  --exit-lookback 20 `
  --max-positions 1 3 5 `
  --random-runs 50 `
  --random-seed 42 `
  --output outputs/ranking_robustness_comparison.csv `
  --random-runs-output outputs/ranking_robustness_random_runs.csv
```

Rapor:

```powershell
python -m src.ranking_robustness_report `
  --input outputs/ranking_robustness_comparison.csv `
  --output outputs/reports/ranking_robustness_report.md
```

## Rapor içeriği ve yorumlama

`ranking_robustness_report.py` şu bölümleri üretir:

1. **İncelenen strateji**  
   - strategy_name, ticker_file, period, exit_mode, holding_days, max_positions listesi.

2. **Deterministik ranking sonuçları**  
   - baseline ve breakout_strength için, her max_positions değeri altında:
     - trades, win_rate, cumulative_return, max_drawdown, excess_vs_spy.

3. **Random ranking dağılımı**  
   - Her max_positions için:
     - mean/median/std cumulative_return
     - mean/median/p05/p95 excess_vs_spy
     - mean/median max_drawdown

4. **Ranking edge karşılaştırması**  
   - Her max_positions için breakout_strength vs random dağılım:
     - `breakout_strength_excess_vs_spy`
     - `random_median_excess_vs_spy`
     - `random_p95_excess_vs_spy`
   - Basit kural tabanlı sınıflandırma ve skor:

     ```text
     strong_ranking_edge   if det_excess > random_p95 + 0.02
     moderate_ranking_edge if det_excess > random_median + 0.01
     weak_ranking_edge     if det_excess > random_median
     no_clear_ranking_edge otherwise
     ```

     - `ranking_edge_score` (0–100): kabaca `gap_med = det_excess - random_median` üzerinden ölçeklenmiş.

5. **Sonuç**  
   - Breakout_strength gerçekten random’dan anlamlı derecede ayrışıyor mu?
   - Baseline ile random arasındaki fark ne?
   - Deterministik sonuçlar random dağılımın dışında mı kalıyor, yoksa içine mi düşüyor?

## Geriye dönük uyumluluk

- Çekirdek backtest mantığı değiştirilmemiştir; sadece `run_portfolio_backtest` içinde, `ranking_mode == "random"` durumunda sıralama anahtarı `(entry_date, random_key, ticker)` olacak şekilde hafif bir ekleme yapılmıştır.
- Mevcut çağrılar `rng=None` ile çalışır; random ranking sadece yeni araştırma modülü üzerinden kullanılmaktadır.
- Diğer ranking modları (`baseline`, `breakout_strength`, `volume_weighted`, `composite`) eski davranışı korur.

## Sınırlamalar

- Random ranking testleri, yalnızca **sinyal seti sabitken** portföy seçim sırası değiştirildiğinde ne olduğunu gösterir; giriş sinyallerinin kendisi değişmez.
- `random_runs` sayısı arttıkça değerlendirme daha istikrarlı olur, ama çalışma süresi de uzar.
- Eşikler (`+0.02`, `+0.01` vb.) yorum amaçlıdır; farklı piyasa ortamları için yeniden ayarlanabilir.

