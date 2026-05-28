# Phase 4: Research Platform

Araştırma deneyleri için parametre taraması, walk-forward doğrulama ve strateji karşılaştırması çerçevesi. Mevcut simülasyon motorunu kullanır; iş mantığını çoğaltmaz.

---

## 1. Amaç

- **Parametre taramaları:** Kartezyen parametre grid’i ile tüm kombinasyonları çalıştırıp sonuçları kaydetmek.
- **Walk-forward test:** Zaman pencerelerinde eğitim → en iyi parametre seçimi → test penceresinde OOS değerlendirme.
- **Strateji karşılaştırması:** Birden fazla strateji konfigürasyonunu aynı koşullarda çalıştırıp metrikleri karşılaştırmak.
- **Deney çıktıları:** Tüm sonuçlar `outputs/research_results/` altında yapılandırılmış CSV olarak saklanır.

---

## 2. Modül: `src/research_runner.py`

### 2.1 `generate_parameter_grid(param_dict)`

- Girdi: parametre adı → değer listesi sözlüğü.
- Çıktı: Kartezyen çarpım ile üretilmiş parametre sözlükleri listesi.
- Örnek: `{"breakout_lookback": [20, 50], "volume_spike_multiplier": [1.5, 2.0]}` → 4 kombinasyon.

### 2.2 `run_single_experiment(config)`

- Girdi: `ticker_file`, `period`, strateji parametreleri (`breakout_lookback`, `volume_spike_multiplier`, `holding_days`, `stop_loss`, `max_positions`, `sizing_mode` vb.).
- Mevcut `run_canonical_strategy` çağrılır; özet metrikler toplanır.
- Dönen satır: `experiment_id`, `timestamp`, `parameter_json`, `strategy_name` + metrikler (total_trades, win_rate, cumulative_return, max_drawdown, average_trade_return, equity_final, average_holding_days, utilization_ratio, excess_vs_spy, sharpe_like_ratio).

### 2.3 `run_parameter_sweep(param_grid, base_config, output_dir)`

- `generate_parameter_grid(param_grid)` ile tüm kombinasyonları üretir.
- Her biri için `base_config` ile birleştirip `run_single_experiment` çağırır.
- Sonuçları `parameter_sweep_results.csv` olarak yazar.

### 2.4 `run_walk_forward_test(...)`

- Mevcut `run_walk_forward_validation` kullanılır.
- Parametreler: `ticker_file`, `period`, `training_window_years`, `test_window_years`, `step_years`, `breakout_lookbacks`, `volume_spike_multipliers`, `max_positions`.
- Çıktı: `walk_forward_results.csv` (train_start, train_end, test_start, test_end, best_parameters, test_metrics).

### 2.5 `run_strategy_comparison(strategies)`

- `strategies`: her biri `strategy_name` ve strateji/portföy parametreleri içeren dict listesi.
- Her biri için `run_single_experiment` çağrılır.
- Sonuçlar `strategy_comparison_results.csv` olarak yazar.

---

## 3. Çıktı dosyaları

Tümü `outputs/research_results/` altında (varsayılan):

| Dosya | İçerik |
|-------|--------|
| `parameter_sweep_results.csv` | Her parametre kombinasyonu için experiment_id, timestamp, parametreler, metrikler. |
| `walk_forward_results.csv` | Her fold için train/test tarih aralıkları, seçilen parametreler, test metrikleri. |
| `strategy_comparison_results.csv` | Her strateji için strategy_name, parametreler, metrikler. |
| `runs/exp_<id>/` | Tekil deneylerin canonical strategy çıktıları (summary, trade_log, equity_curve). |

---

## 4. Metrikler

Deney satırlarında kullanılan alanlar (mevcut backtest özetinden türetilir):

- total_trades, win_rate, cumulative_return, max_drawdown
- average_trade_return, equity_final, average_holding_days
- utilization_ratio, excess_vs_spy, sharpe_like_ratio (opsiyonel)

---

## 5. Entegrasyon

- **Parametre taraması / strateji karşılaştırması:** `canonical_strategy_runner.run_canonical_strategy` kullanılır.
- **Walk-forward:** `walk_forward_validation.run_walk_forward_validation` kullanılır.
- Günlük pipeline (daily_pipeline_runner) değiştirilmez; araştırma araçları ayrı çalışır.
