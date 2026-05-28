### Experiment output yapısı

Bu doküman, `experiment_runner.py` ile çalışan deneylerin çıktı organizasyonunu ve izlenebilirlik (traceability) modelini özetler.

Temel hedef:

- **Her deney koşusunun**:
  - trade listesi,
  - equity curve,
  - parametreleri,
  - özet metrikleri

tek ve benzersiz bir klasör altında tutulur.


### Run-specific klasör yapısı

Her deney koşusu için otomatik olarak bir klasör oluşturulur:

- `outputs/experiments/{experiment_name}/`

Örnek:

- `outputs/experiments/universe_edge_test_tickers_semiconductors_5y_breakout_volume_momentum_exit_h20_s0p06/`

Bu klasörün içinde, `--write-trade-log` bayrağına bağlı olarak şu dosyalar üretilir:

- **Her zaman:**
  - `metadata.json` — parametreler ve ortam bilgisi
  - `summary.json` — tek satırlık özet metrikler (JSON)
  - `summary.csv` — tek satırlık özet metrikler (CSV)
- **`--write-trade-log` verildiyse:**
  - `trade_log.csv` — tüm trade’ler
  - `equity_curve.csv` — tarih bazlı equity + drawdown eğrisi


### Dosya içerikleri

- **`metadata.json`**
  - `experiment_name`
  - `timestamp`
  - `ticker_file`
  - `period`
  - `strategy_mode`
  - `holding_days`
  - `stop_loss`
  - `breakout_lookback`
  - `volume_spike_multiplier`
  - `exit_mode`
  - `exit_lookback`
  - `atr_period`
  - `atr_multiplier`
  - `take_profit_pct`
  - `walk_forward`
  - `walk_forward_split_date`
  - `git_commit_hash` (varsa)
  - `python_version`
  - `run_directory`

- **`summary.json` / `summary.csv`**
  - `experiment_name`
  - `ticker_file`
  - `period`
  - `total_trades`
  - `win_rate`
  - `cumulative_return`
  - `max_drawdown`
  - `spy_return`
  - `excess_return_vs_spy`
  - `run_directory`

- **`trade_log.csv`** (sadece `--write-trade-log` ile)
  - `run_simple_strategy_backtest` tarafından üretilen standart trade log; her satır bir trade.

- **`equity_curve.csv`** (sadece `--write-trade-log` ile)
  - `date` — ilk satır ilk giriş tarihi, sonraki satırlar her trade çıkış tarihi
  - `equity` — 1.0’dan başlayan birim sermaye eğrisi
  - `drawdown` — o andaki maksimuma göre oransal çekilme


### Global özet dosyası

`experiment_runner` tüm deneylerin özetini aynı CSV’de toplamaya devam eder:

- `outputs/experiments/experiments_summary.csv`

Bu dosyaya yeni bir sütun eklenmiştir:

- `run_directory` — ilgili satırın kendi run-specific klasörünün yolu

Bu sayede, global özet satırından doğrudan ilgili deney klasörüne geçilip trade log, equity curve ve metadata incelenebilir.

