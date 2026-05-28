# Ranking Research V2

Bu modül, breakout_volume_momentum_exit + n_day_low_exit (holding_days=20, exit_lookback=20) stratejisi için farklı ranking formüllerini portföy düzeyinde karşılaştırır ve hangi ranking şemasının en iyi sonuç verdiğini araştırır.

## Amaç

- Baseline (`score_at_entry`) hâlâ en iyi ranking mi?
- `breakout_strength` çok dar mı ve sadece tek-pozisyonluk senaryolarda mı işe yarıyor?
- Hacim (`volume_ratio`) ve trend (`trend_strength`) bilgisi eklemek, seçim kalitesini artırıyor mu?
- Eşit veya momentum-ağırlıklı kompozit ranking, hem baseline hem de random’dan anlamlı şekilde daha mı iyi?
- max_positions genişlediğinde (1 → 3 → 5) ranking kalitesi kayboluyor mu, yoksa portföy hâlâ iyi çalışıyor mu?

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

Portföy:

- `max_positions = 1, 3, 5`

## Ranking feature tanımları

Ranking skorları `scoring.compute_ranking_score` fonksiyonu üzerinden hesaplanır; fonksiyon, DataFrame’deki aşağıdaki girdileri kullanır:

- `breakout_strength`: Fiyatın önceki breakout eşiğini ne kadar aştığının normalize edilmiş bir ölçüsü (indikatör modülünden geliyor).
- `volume_ratio`: `Volume / PrevAvgVolume20` benzeri “hacim spike” oranı.
- `trend_strength`: SMA ve trend indikatörlerinden türetilmiş basit trend gücü metriği (örn. fiyatın SMA20/50’ye göre konumu, slope vb.).

Yeni ranking modları:

- **baseline**
  - Varolan ayrık `score_at_entry` (breakout, volume_spike, rsi_oversold, trend_confirmation skorları).

- **breakout_strength**
  - `score = breakout_strength`

- **volume_ratio**
  - `score = volume_ratio`  
  - Hacim “anormalliğini” doğrudan sıralama sinyali olarak kullanır.

- **trend_strength**
  - `score = trend_strength`  
  - Daha trend odaklı (örneğin SMA yapısı).

- **composite_equal**
  - `score = (breakout_strength + volume_ratio + trend_strength) / 3`
  - Üç bileşeni eşit ağırlıkla birleştirir.

- **composite_momentum_heavy**
  - `score = 0.4 * breakout_strength + 0.2 * volume_ratio + 0.4 * trend_strength`
  - Breakout ve trend bileşenlerini hacme göre daha ağır basacak şekilde ağırlıklandırır.

Random kontrol:

- `ranking_mode = "random"` case’i sadece portföy seçim sıralamasında uygulanır:
  - `run_portfolio_backtest` içinde, aynı sinyal seti için her trade’e random skor atanır ve sıralama `(entry_date, random_key, ticker)` ile yapılır.
  - Giriş/çıkış mantığı ve trade üretimi aynen korunur.

## Metodoloji

### 1. Deterministik ranking karşılaştırması

Her ranking modu ve `max_positions` kombinasyonu için:

- Portföy backtest çalıştırılır (`run_portfolio_backtest`).
- Kaydedilen metrikler:
  - `strategy_name`, `ticker_file`, `period`
  - `exit_mode`, `holding_days`, `max_positions`, `ranking_mode`
  - `total_trades`, `win_rate`
  - `cumulative_return`, `max_drawdown`
  - `spy_return`, `excess_vs_spy`
  - `average_holding_duration_days`
  - `average_concurrent_positions`
  - `utilization_ratio`
  - `skipped_trades_due_to_full_capacity`
  - `same_day_competing_signals_days`
- Ayrıca rapor tarafında:
  - `dd_adjusted_score = excess_vs_spy - 0.5 * |max_drawdown|`
  - `ranking_vs_random_gap = excess_vs_spy - random_median_excess_vs_spy`
  - `ranking_vs_baseline_gap = excess_vs_spy - baseline_excess_vs_spy`

### 2. Random ranking dağılımı

- `ranking_mode = "random"` için:
  - Her `max_positions` değeri için `random_runs` adet (varsayılan 50) portföy backtest çalıştırılır; her run farklı seed ile.
  - Run başına aynı portföy metrikleri hesaplanır.
- Dağılım istatistikleri:
  - `random_mean_cumulative_return`, `random_median_cumulative_return`, `random_std_cumulative_return`
  - `random_mean_excess_vs_spy`, `random_median_excess_vs_spy`
  - `random_p05_excess_vs_spy`, `random_p95_excess_vs_spy`
  - `random_mean_max_drawdown`, `random_median_max_drawdown`

Bu sayede deterministik ranking sonuçları, random dağılımın nerede konumlandığı ile birlikte yorumlanır.

## Çıktılar

- **Ana karşılaştırma CSV:**  
  `outputs/ranking_research_v2_comparison.csv`

  - Deterministik satırlar: tüm ranking modları + metrikler.
  - Random satırlar: her `max_positions` için 1 satır, random dağılım istatistikleri.

- **Random run detay CSV (opsiyonel):**  
  `outputs/ranking_research_v2_random_runs.csv`

## CLI kullanımı

Araştırma:

```powershell
python -m src.ranking_research_v2 `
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
  --output outputs/ranking_research_v2_comparison.csv `
  --random-runs-output outputs/ranking_research_v2_random_runs.csv
```

Rapor:

```powershell
python -m src.ranking_research_v2_report `
  --input outputs/ranking_research_v2_comparison.csv `
  --output outputs/reports/ranking_research_v2_report.md
```

## Rapor yapısı ve yorumlama

`ranking_research_v2_report.py` şu bölümleri üretir:

1. **Strateji özeti**  
   - strategy_name, ticker_file, period, exit_mode, holding_days, test edilen max_positions.

2. **Karşılaştırılan ranking modları**  
   - baseline, breakout_strength, volume_ratio, trend_strength, composite_equal, composite_momentum_heavy.

3. **Deterministik sonuç tablosu**  
   - Her (max_positions, ranking_mode) için:
     - trades, win_rate, cumulative_return, max_drawdown, excess_vs_spy, `dd_adjusted_score`.

4. **Random dağılım özeti**  
   - Her max_positions için random mean/median/p05/p95 excess_vs_spy ve max_drawdown istatistikleri.

5. **En iyi ranking modları (her max_positions için)**  
   - İki kriter:
     - En yüksek raw excess_vs_spy
     - En yüksek dd_adjusted_score
   - Her kombinasyon için:
     - `ranking_vs_random_gap = excess_vs_spy − random_median_excess_vs_spy`
     - `ranking_vs_baseline_gap = excess_vs_spy − baseline_excess_vs_spy`
     - Etiket:

       ```text
       strong_candidate       if excess > random_p95 + 0.02 and excess > baseline + 0.02
       promising              if excess > random_median and excess > baseline + 0.005
       neutral                if excess > random_median but avantajı küçük
       dominated_by_baseline  if excess < baseline_excess (ama random_med'den büyük)
       not_better_than_random if excess <= random_median
       ```

6. **Genel değerlendirme ve öneri**  
   - Hangi ranking modlarının:
     - random’dan anlamlı derecede daha iyi olduğu,
     - baseline’a göre gerçekten ekstra katkı sağladığı,
     - max_positions genişlediğinde (1 → 3 → 5) performansını koruduğu.

## Geriye dönük uyumluluk

- Yeni ranking modları (`volume_ratio`, `trend_strength`, `composite_equal`, `composite_momentum_heavy`) yalnızca `scoring.compute_ranking_score` içinde eklenmiştir; mevcut modlar değişmedi.
- Hiçbir mevcut çağrı bu yeni modları kullanmadığı sürece davranış aynı kalır.
- Random ranking desteği zaten `run_portfolio_backtest` içinde mevcuttur; eski kod random kullanmadığı için geriye dönük uyumluluk korunur.

## Sınırlamalar

- Ranking araştırması yalnızca bu spesifik strateji ve evren (semiconductors, 5y) üzerinde yapılmıştır; farklı strateji/universe kombinasyonları için tekrar çalıştırmak gerekir.
- Threshold’lar (0.02, 0.005 vb.) heuristik olup, farklı volatilite ortamları için yeniden ayarlamak gerekebilir.
- Kullanılan trend ve breakout_strength ölçüleri basit teknik indikatörlere dayanır; daha sofistike faktörler (örneğin cross-sectional momentum, sector breadth, macro) ileride eklenebilir.

