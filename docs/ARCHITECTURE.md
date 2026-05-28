# TRADE Project — Mimari Diyagram

Quant Research + Paper Trading Platform

---

## 1) RESEARCH / STRATEGY LAYER

```
    Market Data / Ticker Universes
              │
              ▼
    ┌───────────────────────┐
    │   data_fetcher        │
    │   price history       │
    │   OHLCV retrieval     │
    └───────────────────────┘
              │
              ▼
    ┌───────────────────────┐
    │   strategy logic      │
    │   breakout / volume   │
    │   ranking / filters   │
    └───────────────────────┘
              │
              ▼
    ┌───────────────────────┐
    │   backtest engine     │
    │   experiment runs     │
    │   scenario analysis   │
    └───────────────────────┘
              │
              ├───────────────────────────────┐
              │                               │
              ▼                               ▼
    ┌──────────────────────────────┐   ┌──────────────────────────────┐
    │ scenario_engine /            │   │ research_runner.py           │
    │ run_scenarios                │   │ parameter sweeps             │
    │ YAML/config scenario runs    │   │ walk-forward validation      │
    │ scenario expansion           │   │ strategy comparison          │
    └──────────────────────────────┘   └──────────────────────────────┘
              │                               │
              └───────────────┬───────────────┘
                              │
                              ▼
    ┌───────────────────────────────────────────────────────────────────┐
    │            Research Automation Engine (research_automation_engine)  │
    │   Strateji keşfi: parametre arama uzayı → deney batch → robustness │
    │   → validation → skorlama → strategy_discovery_results + report   │
    │   CLI: python -m src.research_automation_engine --mode grid|random  │
    └───────────────────────────────────────────────────────────────────┘
                              │
                              ▼
                   outputs/research_results/
                   - parameter_sweep_results.csv
                   - walk_forward_results.csv
                   - strategy_comparison_results.csv
                   - strategy_discovery_results.csv   (Research Automation)
                   - best_strategies_report.md        (Research Automation)

    Pipeline: research automation → experiment runner → robustness → validation → strategy discovery report

    Regime Detection / Market State Engine (ortak analitik katman):
                   src/regime_engine.py
                   - detect_market_regime, label_regime_series, get_regime_for_date
                   - configs/regime_rules.yaml (sma_window, vol_window, range_threshold)
                   - outputs/research_results/market_regime_series.csv
                   - Tüm modüller aynı rejim tanımlarını kullanır (robustness, feature_analytics,
                     signal_feature_store, validation, daily pipeline raporları)

    Post-research diagnostics (Phase 7):
                   src/diagnostics_analysis.py
                   - trade_contribution_analysis, drawdown_episode_analysis,
                     performance_breakdown_analysis, outlier_dependency_analysis
                   - outputs/research_results/trade_contributions.csv,
                     drawdown_episodes.csv, performance_breakdowns.csv,
                     outlier_dependency.csv
```

---

## 2) DAILY OPERATIONAL PIPELINE

```
    python -m src.daily_pipeline_runner --as-of-date YYYY-MM-DD
                              │
                              ▼
    ┌───────────────────────────────────────────────────────────────────────┐
    │                    src/daily_pipeline_runner.py                      │
    │                       main orchestration layer                       │
    └───────────────────────────────────────────────────────────────────────┘
                              │
                              ▼

    Step 1  signal generation
              ├── strategies.yaml mevcut → multi_strategy_runner → latest_signals.csv (strategy_name ile)
              └── strategies.yaml yok    → daily_signal_generator → latest_signals.csv   (OVERWRITE)
              İç akış (daily_signal_generator): load_universe → fetch prices → liquidity_filter → indicators → signals
              Çıktı: outputs/signals/daily_signal_report.csv (config_hash, git_commit ile)

    Step 2  paper_trading_tracker
              ├── open_positions.csv            (OVERWRITE)
              ├── trade_history.csv             (OVERWRITE)
              ├── daily_portfolio_snapshot.csv   (APPEND)
              └── state cleanup via --reset-state
                  (latest_actions.csv is only cleared, not written)

    Step 3  risk_engine  →  latest_risk_checks.csv   (OVERWRITE)

    Step 3.5  portfolio_construction  →  portfolio_candidate_signals.csv   (OVERWRITE)
              risk APPROVE adaylarından ranking_score + sektör sınırı (max 2/sektör) ile seçim; guardrails bu dosyayı kullanır.

    Step 4  portfolio_guardrails  →  portfolio_guardrail_checks.csv   (OVERWRITE)
              Girdi: portfolio_candidate_signals.csv (varsa) veya latest_signals + risk APPROVE
              Execution requires: risk APPROVE + guardrail ALLOW

    Step 5  execution_simulator (Phase 6: commission, slippage, liquidity cap; Phase 8: strategy_name)
              ├── order_log.csv       (OVERWRITE)
              └── execution_log.csv   (OVERWRITE)
              Assumptions: next_day Open/Close; optional commission_fixed/bps, slippage_bps, max_participation_rate; FAILED_LIQUIDITY / PARTIAL_FILL.

    Step 6  portfolio_engine (Phase 8: strateji sermayesi, strategy_equity_curve)
              ├── portfolio_state.csv          (OVERWRITE; opsiyonel strategy_* kolonları)
              ├── position_pnl_snapshot.csv    (OVERWRITE)
              ├── daily_equity_curve.csv       (APPEND)
              └── strategy_equity_curve.csv    (APPEND)

    Step 6.5  signal_feature_store  →  latest_signal_features.csv (OVERWRITE), signal_feature_snapshots.csv (APPEND), signal_outcome_links.csv (APPEND)

    Step 7  build_daily_summary   (collect all outputs into summary row)

    Step 8  write_daily_pipeline_outputs
              ├── daily_pipeline_summary.csv   (APPEND)
              └── daily_pipeline_report.md    (OVERWRITE)
```

---

## 3) PORTFOLIO ENGINE INTERNAL ARCHITECTURE

```
    open_positions.csv
              │
              ▼
    position_sizer (sizing_mode: fixed_notional | equal_weight | active_slot_equal_weight)
              │
              ▼
    mark-to-market pricing (asof_close | previous_close | entry fallback)
              │
              ▼
    position snapshot (shares, cost, current_price, market_value, unrealized_pnl, price_source, sizing metadata)
              │
              ├──────────────────────────────────┐
              ▼                                  ▼
    realized pnl from trade_history.csv    exposure metrics
              │                             (gross_exposure, invested_ratio, cash_ratio,
              │                              utilization_ratio, largest_position_*, average_position_value)
              └──────────────┬───────────────────┘
                             ▼
    portfolio_state (cash, invested, open_market_value, realized_pnl, unrealized_pnl, equity, exposure metrics)
                             │
                             ▼
    daily_equity_curve.csv
```

**Phase 8:** strategy_weights verildiğinde veya configs/strategies.yaml’dan yüklendiğinde her pozisyon kendi strateji sermayesi (initial_capital × allocation_weight) ile boyutlanır; snapshot ve state’e strategy_name ve strateji bazlı kolonlar eklenir; strategy_equity_curve.csv append edilir.

---

## 4) MULTI-STRATEGY LAYER (Phase 8)

- **configs/strategies.yaml:** Her strateji için ticker_file, strategy_mode, allocation_weight (toplam 1.0).
- **src/multi_strategy_runner.py:** Config’i okuyup strateji başına sinyal üretir, strategy_name ekleyip tek DataFrame’de birleştirir → latest_signals.csv.
- **Downstream:** risk_engine, execution_simulator, portfolio_engine strategy_name kolonunu korur; execution_log ve open_positions (execution’dan zenginleştirilerek) strateji takibi için kullanılır.
- **Sermaye:** strategy_capital = initial_capital × allocation_weight; position_sizer strateji bazlı sermaye ile çalışır.
- **Attribution:** strategy_equity_curve.csv, portfolio_state strategy_* kolonları, outputs/research_results/strategy_attribution.csv (diagnostics). Ayrıntı: docs/PHASE8_MULTI_STRATEGY_PORTFOLIO.md.

---

## 4.5) EXPERIMENT REGISTRY (Cross-cutting)

- **Amaç:** Her önemli çalıştırmayı benzersiz experiment_id ile kaydetmek; tekrarlanabilirlik ve denetim.
- **Konum:** outputs/experiments/{experiment_id}/ (manifest.json, config/, outputs/, reports/, artifacts/).
- **experiment_index.csv:** outputs/experiments/experiment_index.csv — APPEND, arama indeksi.
- **Entegrasyon:** daily_pipeline_runner, research_runner (parameter_sweep, walk_forward, strategy_comparison), run_full_diagnostics, robustness_analysis yazma noktalarında register_experiment çağrılır; kayıt hatası ana akışı kesmez.
- **CLI:** python -m src.experiment_registry --list | --show <experiment_id>
- Ayrıntı: docs/EXPERIMENT_REGISTRY.md.

---

## 4.6) SIGNAL FEATURE STORE (Cross-cutting analytics)

- **Amaç:** Sinyal başına özellik anlık görüntüsü ve yaşam döngüsü (risk → guardrail → execution → trade) izlenebilirliği.
- **signal_id:** Deterministik kimlik (ticker + signal_date + strategy_name + ranking_score hash).
- **Çıktılar (state_dir):** latest_signal_features.csv (OVERWRITE), signal_feature_snapshots.csv (APPEND), signal_outcome_links.csv (APPEND, opsiyonel).
- **Pipeline:** daily_pipeline_runner içinde portfolio engine sonrası build_and_write_signal_feature_snapshot çağrılır; hata ana akışı kesmez.
- **Registry:** Experiment snapshot’larına latest_signal_features.csv, signal_feature_snapshots.csv, signal_outcome_links.csv eklenir.
- Ayrıntı: docs/SIGNAL_FEATURE_STORE.md.

---

## 4.7) FEATURE ANALYTICS & DRIFT DETECTION (Phase 9)

- **Amaç:** Sinyal özellik dağılımı, sinyal kalitesi, özellik aralığı performansı ve rejim bazlı etkinlik izleme; drift tespiti.
- **Girdi:** signal_feature_snapshots.csv (ve isteğe bağlı signal_outcome_links.csv).
- **Çıktılar (outputs/research_results):** feature_distributions.csv, signal_quality_timeseries.csv, feature_drift_report.csv, feature_bucket_performance.csv, feature_regime_analysis.csv (regime_label varsa).
- **Fonksiyonlar:** compute_feature_distributions, compute_signal_quality_metrics, detect_feature_drift, feature_performance_by_bucket, feature_regime_analysis, run_feature_analytics.
- Trading motoru değiştirilmez; sadece araştırma/izleme katmanı.
- Ayrıntı: docs/PHASE9_FEATURE_ANALYTICS.md.

---

## 4.8) VALIDATION FRAMEWORK / STRATEGY PROMOTION GATE (Phase 10)

- **Amaç:** Strateji/deney sonuçlarını nesnel kabul kurallarına göre değerlendirmek; PASS / WATCHLIST / FAIL ve promosyon durumu (CANDIDATE, WATCHLIST, REJECTED) atamak.
- **Girdi:** outputs/research_results (parameter_sweep, walk_forward, regime_analysis, stability_scores, feature_drift_report vb.) ve isteğe bağlı state_dir (trade_history, execution_log).
- **Kurallar:** configs/validation_rules.yaml (hard/soft ayrımı); eksik veri ilgili kuralı SKIP eder.
- **Çıktılar (outputs/validation):** strategy_validation_scorecard.csv, validation_rule_results.csv, promotion_registry.csv (APPEND), validation_reports/{strategy_or_experiment}.md.
- **Experiment registry:** experiment_id varsa doğrulama çıktıları outputs/experiments/{experiment_id}/validation/ altına kopyalanır.
- Ayrıntı: docs/PHASE10_VALIDATION_FRAMEWORK.md.

---

## 4.9) LIQUIDITY FILTER LAYER (90 gün roadmap)

- **Amaç:** Evren seviyesinde likidite filtresi; sinyal üretiminden önce düşük hacimli / düşük fiyatlı hisseleri elemek.
- **Modül:** src/liquidity_filter.py — filter_liquid_universe(price_df), filter_data_by_liquidity(data_by_ticker).
- **Kurallar:** avg_dollar_volume_20d = son 20 gün ortalama(Close × Volume) > 20M; son kapanış > 5 USD.
- **Entegrasyon:** daily_signal_generator içinde load_strategy_data sonrası uygulanır; backtest/araştırma da kullanabilir.

---

## 4.10) PORTFOLIO CONSTRUCTION LAYER (90 gün roadmap)

- **Amaç:** Risk APPROVE alan adaylardan portföye girecek sinyalleri seçmek (ranking + sektör tavanı).
- **Modül:** src/portfolio_construction.py — select_portfolio_signals(signals_df, max_positions, sector_map, max_per_sector).
- **Mantık:** ranking_score azalan sıra; sektör başına en fazla 2 (yapılandırılabilir); en fazla max_positions seçim.
- **Pipeline:** risk_engine sonrası run_portfolio_construction_step → portfolio_candidate_signals.csv; guardrails bu dosyayı kullanır (varsa).

---

## 4.11) EDGE VALIDATION REPORT (90 gün roadmap)

- **Amaç:** Strateji geçerlilik raporu; walk-forward, LOTO, rejim, parametre stabilitesi, maliyet etkisi özeti ve PASS/FAIL kararı.
- **Modül:** src/strategy_edge_validation_report.py — generate_edge_validation_report(...).
- **Çıktı:** outputs/research_results/edge_validation_report.md.
- **Bölümler:** Strategy Summary, Universe Size, Walk Forward Results, LOTO Dependency, Regime Performance, Parameter Stability, Transaction Cost Impact, Final Decision.
- **Kriterler (yapılandırılabilir):** OOS excess_vs_spy > 0, trade_count >= 50, max_drawdown < %30, cost_adjusted_return > 0.

---

## 5) GUARDRAIL DECISION FLOW

- **Inputs:** latest_signals.csv, latest_risk_checks.csv, portfolio_state.csv, open_positions.csv, sizing assumptions
- **Output:** portfolio_guardrail_checks.csv (ALLOW → execution_simulator; BLOCK → logged only)
- **Priority order:** 1) MAX_POSITIONS_REACHED, 2) MAX_UTILIZATION_EXCEEDED, 3) MAX_SINGLE_POSITION_WEIGHT_EXCEEDED, 4) MAX_GROSS_EXPOSURE_EXCEEDED, 5) MINIMUM_CASH_BREACH (optional)

---

## 6) FILE WRITE SEMANTICS

| OVERWRITE | APPEND |
|-----------|--------|
| latest_signals.csv | daily_pipeline_summary.csv |
| latest_risk_checks.csv | daily_portfolio_snapshot.csv |
| portfolio_guardrail_checks.csv | daily_equity_curve.csv |
| order_log.csv | |
| execution_log.csv | |
| open_positions.csv | |
| trade_history.csv | |
| portfolio_state.csv | |
| position_pnl_snapshot.csv | |
| daily_pipeline_report.md | |
| strategy_equity_curve.csv | (Phase 8) |
| outputs/research_results/strategy_attribution.csv | (Phase 8, diagnostics ile) |
| outputs/experiments/experiment_index.csv | (Experiment Registry, APPEND) |
| outputs/experiments/{experiment_id}/* | (Experiment Registry, her çalıştırma için snapshot) |
| latest_signal_features.csv | (Signal Feature Store, OVERWRITE) |
| signal_feature_snapshots.csv | (Signal Feature Store, APPEND) |
| signal_outcome_links.csv | (Signal Feature Store, APPEND) |
| feature_distributions.csv | (Feature Analytics, OVERWRITE) |
| signal_quality_timeseries.csv | (Feature Analytics, OVERWRITE) |
| feature_drift_report.csv | (Feature Analytics, OVERWRITE) |
| feature_bucket_performance.csv | (Feature Analytics, OVERWRITE) |
| feature_regime_analysis.csv | (Feature Analytics, OVERWRITE) |
| outputs/validation/strategy_validation_scorecard.csv | (Validation Framework, OVERWRITE) |
| outputs/validation/validation_rule_results.csv | (Validation Framework, OVERWRITE) |
| outputs/validation/promotion_registry.csv | (Validation Framework, APPEND) |

---

## 7) RESET-STATE SCOPE

`--reset-state` clears: open_positions.csv, trade_history.csv, latest_actions.csv (if present; cleared, not written by tracker), daily_portfolio_snapshot.csv, portfolio_state.csv, daily_equity_curve.csv, position_pnl_snapshot.csv. Goal: deterministic fresh rebuild for the requested date.

---

## 8) TEST / RELIABILITY LAYER

| Test file | Purpose |
|-----------|---------|
| test_execution_simulator.py | Execution helper logic |
| test_daily_summary_builder.py | Summary-building correctness |
| test_daily_pipeline_runner_smoke.py | Orchestration smoke tests |
| test_daily_pipeline_integration.py | signal → risk → guardrail → execution integration |
| test_paper_trading_state_integration.py | open/history/snapshot state integration |
| test_pipeline_rerun_idempotency.py | Rerun stability, duplicate safety, reset-state audit |
| test_portfolio_engine.py | Sizing, mtm, pnl, exposure portfolio logic |
| test_portfolio_summary_integration.py | Summary/report visibility of portfolio outputs |
| test_position_sizer.py | Pure sizing policy logic |
| test_portfolio_guardrails.py | Policy layer unit/integration checks |
| test_research_runner.py | Parameter grid, single experiment, sweep, walk-forward, strategy comparison |
| test_multi_strategy_layer.py | Phase 8: strategies config, combined signals, strategy_name propagation, capital allocation, strategy attribution |
| test_experiment_registry.py | Experiment ID, manifest, fingerprint, snapshot, index, list/find helpers |
| test_signal_feature_store.py | signal_id, snapshot build/merge, lifecycle, write/load, trade linkage |
| test_feature_analytics.py | feature distributions, signal quality, bucket, drift, runner, schema |
| test_validation_framework.py | scorecard, rules, PASS/WATCHLIST/FAIL, registry, report, regime score |

---

## 9) CI / REGRESSION GOVERNANCE

- **.github/workflows/pipeline-tests.yml**
  - **quick-tests:** execution simulator, summary builder, pipeline smoke
  - **full-pipeline-regression:** integration, state, rerun/idempotency, portfolio, sizing, guardrail tests
- **docs/PIPELINE_REGRESSION_CHECKLIST.md** — invariants, file semantics, manual smoke checks, release gate

---

## 10) CORE SYSTEM INVARIANTS

- risk APPROVE is necessary but not sufficient for execution; execution requires risk APPROVE + portfolio guardrail ALLOW
- Already open tickers must not create duplicate positions
- simulated_orders_count == len(order_log.csv); simulated_fills_count / simulated_failed_count match execution_log
- portfolio_state matches position snapshot aggregation; equity = cash + open_market_value + realized_pnl
- Report overwrite (not append); overwrite files must not grow on rerun; same input + same as_of_date ⇒ deterministic outputs
- reset-state must prevent stale state leakage

---

## 11) ROADMAP

| Phase | Status |
|-------|--------|
| Phase 1 — Research / Backtest framework | ✅ Complete |
| Phase 2 — Daily paper-trading pipeline | ✅ Complete |
| Phase 3 — Portfolio engine + controls | ✅ Complete |
| Phase 4 — Research platform enhancements | ✅ Complete |
| Phase 8 — Multi-Strategy Portfolio Layer | ✅ Complete |
| Experiment Registry + Reproducibility | ✅ Complete |
| Phase 9 — Feature Analytics & Drift Detection | ✅ Complete |
| Phase 10 — Validation Framework / Strategy Promotion Gate | ✅ Complete |
