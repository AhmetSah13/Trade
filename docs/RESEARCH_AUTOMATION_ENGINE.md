# Research Automation Engine

## Amaç

Research Automation Engine, strateji keşfini otomatikleştirir: yüzlerce parametre kombinasyonunu tanımlanan arama uzayına göre üretir, her biri için backtest çalıştırır, sağlamlık ve doğrulama kurallarını değerlendirir, sonuçları kaydedip stratejileri tek bir skorla sıralar. Böylece umut vaat eden stratejileri otomatik olarak tespit edebilirsiniz.

## Mimari

Motor, mevcut modülleri kullanır; yeni simülasyon mantığı eklemez:

- **research_runner**: `generate_parameter_grid`, `run_single_experiment` ile parametre kombinasyonları ve tek deney çalıştırma
- **robustness_analysis**: `parameter_robustness_analysis` ile parametre sağlamlığı ve `robustness_score`
- **validation_framework**: `load_validation_inputs`, `build_strategy_scorecard`, `evaluate_acceptance_rules` ile skor kartı ve PASS/WATCHLIST/FAIL
- **experiment_registry**: Her deney için `register_experiment` ile `outputs/experiments/{experiment_id}/` altında kayıt

Pipeline akışı:

```
research_automation
  → parametre kombinasyonları (grid / random)
  → run_single_experiment (backtest) × N
  → parameter_sweep_results.csv
  → parameter_robustness_analysis → parameter_robustness.csv
  → her satır için scorecard + validation
  → final_score hesaplama ve normalizasyon
  → strategy_discovery_results.csv, best_strategies_report.md
  → her deney için register_experiment
```

## Arama süreci

1. **Arama uzayı**: `configs/research_search_space.yaml` içinde `strategies` altında her strateji için parametre listeleri tanımlanır.
2. **Kombinasyon üretimi**:
   - **grid_search**: Tüm Kartezyen kombinasyonlar.
   - **random_search**: En fazla `--max-experiments` kadar rastgele örnek.
3. **Deney çalıştırma**: Her kombinasyon için `run_single_experiment` (canonical backtest) çağrılır; çıktılar `output_dir/runs/exp_{id}/` altında, özet satırlar `parameter_sweep_results.csv` içinde toplanır.
4. **Robustness**: Sweep sonuçları üzerinden `parameter_robustness_analysis` çalıştırılır; parametre gruplarına göre `robustness_score` hesaplanır ve her deney satırına merge edilir.
5. **Validation**: Her satır için skor kartı oluşturulur, `configs/validation_rules.yaml` kurallarına göre PASS/WATCHLIST/FAIL atanır.
6. **Skorlama**:  
   `raw_score = 0.4 * cumulative_return + 0.3 * stability_score + 0.2 * robustness_score - 0.1 * |max_drawdown|`  
   Skorlar min-max ile normalize edilir; `strategy_discovery_results.csv` `final_score`’a göre azalan sırada yazılır.
7. **Rapor**: En iyi 10 strateji `best_strategies_report.md` içinde özetlenir.
8. **Registry**: Her deney `outputs/experiments/{experiment_id}/` altında kaydedilir.

## Çıktılar

| Dosya | Konum | Açıklama |
|-------|--------|-----------|
| parameter_sweep_results.csv | output_dir | Tüm deney satırları (experiment_id, strategy_name, parametreler, metrikler). |
| parameter_robustness.csv | output_dir | Parametre gruplarına göre robustness metrikleri. |
| strategy_discovery_results.csv | output_dir | experiment_id, strategy_name, parameters, cumulative_return, max_drawdown, stability_score, robustness_score, validation_status, final_score (final_score’a göre sıralı). |
| best_strategies_report.md | output_dir | İlk 10 strateji, parametre setleri, metrikler, validation kararı. |
| Deney çıktıları | outputs/experiments/{experiment_id}/ | Her run için manifest ve snapshot. |

## Örnek kullanım

**Grid arama (tüm kombinasyonlar):**

```bash
python -m src.research_automation_engine --search-space configs/research_search_space.yaml --mode grid
```

**Rastgele arama (en fazla 100 deney):**

```bash
python -m src.research_automation_engine --search-space configs/research_search_space.yaml --mode random --max-experiments 100
```

**Programatik:**

```python
from src.research_automation_engine import run_research_automation

config = {
    "search_space_path": "configs/research_search_space.yaml",
    "mode": "random_search",
    "max_experiments": 50,
    "output_dir": "outputs/research_results",
    "base_config": {"ticker_file": "data/tickers_nasdaq100.txt", "period": "5y"},
}
df = run_research_automation(config)
# df: strategy_discovery_results DataFrame (final_score'a göre sıralı)
```

## Arama uzayı örneği

`configs/research_search_space.yaml`:

```yaml
strategies:
  breakout_volume:
    breakout_lookback: [15, 20, 25, 30]
    volume_spike_multiplier: [1.5, 2.0, 2.5]
    holding_days: [5, 7, 10]
    stop_loss: [0.04, 0.05, 0.06]

  relative_strength_breakout:
    breakout_lookback: [20, 30, 50]
    rs_window: [20, 60]
    volume_spike_multiplier: [1.5, 2.0]
```

Grid modda `breakout_volume` için 4×3×3×3 = 108, diğer strateji için 3×2×2 = 12 kombinasyon üretilir; toplam 120 deney çalıştırılır (max_experiments verilmezse).
