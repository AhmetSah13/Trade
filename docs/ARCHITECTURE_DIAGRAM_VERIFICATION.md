# Mimari Diyagram Doğrulama Özeti

Diyagram proje kodu ile karşılaştırıldı. Aşağıda doğrulanan noktalar ve önerilen düzeltmeler yer alıyor.

---

## 1) Modül yerleşimleri

| Diyagramda | Projede | Durum |
|------------|---------|--------|
| data_fetcher | `src/data_fetcher.py` | ✅ |
| strategy logic / breakout / ranking | `src/backtest.py`, `src/scoring.py`, `src/structural_filter_research.py`, vb. | ✅ |
| backtest engine | `src/backtest.py`, `src/portfolio_construction.py` | ✅ |
| scenario runner | `src/scenario_engine.py`, `src/run_scenarios.py` | ✅ (isim: "scenario runner" = senaryo katmanı) |
| research runner | `src/research_runner.py` | ✅ |

**Öneri:** Bölüm 1’deki araştırma kutusunda netleştirme: "scenario runner" = YAML/config tabanlı senaryo genişletme ve `run_single_experiment` çağrısı (`scenario_engine`, `run_scenarios`); "research runner" = parametre taraması, walk-forward, strateji karşılaştırması (`research_runner.py`).

---

## 2) Pipeline sırası

Kod sırası (daily_pipeline_runner.main):

1. daily_signal_generator → latest_signals.csv  
2. paper_trading_tracker → open_positions, trade_history, daily_portfolio_snapshot  
3. risk_engine → latest_risk_checks.csv  
4. portfolio_guardrails → portfolio_guardrail_checks.csv  
5. execution_simulator → order_log, execution_log  
6. portfolio_engine → portfolio_state, position_pnl_snapshot, daily_equity_curve  
7. build_daily_summary + write_daily_pipeline_outputs → daily_pipeline_summary.csv, daily_pipeline_report.md  

Diyagramda Step 7 = build_daily_summary, Step 8 = write_daily_pipeline_outputs olarak iki adım var; kodda tek "Step 7" yorumu altında ikisi birlikte. **Sıra doğru.** İsterseniz diyagramda "Step 7" ve "Step 8" ayrı kalabilir (mantıksal ayrım).

---

## 3) Dosya write semantics

OVERWRITE/APPEND listesi `docs/PIPELINE_REGRESSION_CHECKLIST.md` ve kodla uyumlu.

- OVERWRITE: latest_signals, latest_risk_checks, portfolio_guardrail_checks, order_log, execution_log, open_positions, trade_history, portfolio_state, position_pnl_snapshot, daily_pipeline_report.md ✅  
- APPEND: daily_pipeline_summary.csv, daily_portfolio_snapshot.csv, daily_equity_curve.csv ✅  

**Not:** `latest_actions.csv` tracker tarafından yazılmıyor; sadece `--reset-state` ile siliniyor. Diyagramda "OVERWRITE" listesinde olmaması doğru.

---

## 4) Portfolio engine iç akışı

Akış diyagramla uyumlu:

- open_positions → position_sizer (sizing_mode) → mark-to-market (asof_close, previous_close, entry fallback) → position snapshot (shares, cost, current_price, market_value, unrealized_pnl, price_source) → realized PnL (trade_history) + exposure metrikleri → portfolio_state → daily_equity_curve ✅  

`build_position_pnl_snapshot` içinde `position_sizer.compute_position_size` kullanılıyor; `compute_realized_pnl` trade_history kullanıyor. Doğru.

---

## 5) Guardrail katmanı

Guardrail’lar risk_engine’den sonra, execution_simulator’dan önce (Step 4 → Step 5). Execution için risk APPROVE + guardrail ALLOW şartı diyagramda vurgulanmış. Öncelik sırası (MAX_POSITIONS → MAX_UTILIZATION → … → MINIMUM_CASH) projeyle uyumlu. ✅  

---

## 6) Test katmanları

Diyagramda sayılan test dosyaları projede mevcut ve isimler doğru. Eksik olanlar:

- **test_research_runner.py** – Phase 4 araştırma testleri; diyagrama eklenmesi önerilir.  
- test_thesis.py, test_exit_rules.py – Diyagramda zorunlu değil; istenirse "Diğer testler" altında belirtilebilir.

**Öneri:** Bölüm 7’ye madde ekleyin:  
`tests/test_research_runner.py` – parametre grid, run_single_experiment, parameter sweep, walk-forward, strategy comparison.

---

## 7) Eksik / güncel olmayan kısımlar

1. **CI workflow:** Diyagramda "full-pipeline-regression" altında "sizing / guardrail tests" yazıyor. Oysa `.github/workflows/pipeline-tests.yml` içinde `test_position_sizer.py` ve `test_portfolio_guardrails.py` çağrılmıyor.  
   **Öneri:** Ya CI’a bu iki testi ekleyin, ya da diyagramda "Tam liste için PIPELINE_REGRESSION_CHECKLIST.md’e bakın" notu düşün.

2. **Phase 4 roadmap:** Diyagramda "Phase 4 … 🔄 Next / In progress" yazıyor. Projede `research_runner.py` ve ilgili testler/dökümanlar mevcut.  
   **Öneri:** Phase 4’ü "✅ Complete" veya "✅ Implemented" olarak güncelleyebilirsiniz; "In progress" kalması da kabul edilebilir (ek özellik planlıysa).

3. **Reset-state kapsamı:** Diyagramda "latest_actions.csv (if present in project flow)" denmesi doğru; tracker yazmıyor, sadece reset-state sırasında unlink ediliyor. ✅  

---

## Özet düzeltme listesi

1. Bölüm 1: "scenario runner" vs "research runner" rollerini bir cümleyle netleştirin (yukarıdaki gibi).  
2. Bölüm 7: `tests/test_research_runner.py` maddesini ekleyin.  
3. Bölüm 8: CI’da `test_position_sizer.py` ve `test_portfolio_guardrails.py` çalıştırılsın; veya diyagramda tam regresyon listesinin checklist’te olduğu notunu ekleyin.  
4. Bölüm 10: Phase 4 durumunu (Complete / In progress) proje kararına göre güncelleyin.

Bu dört madde uygulandığında diyagram mevcut proje yapısı ve davranışıyla tam uyumlu olur.
