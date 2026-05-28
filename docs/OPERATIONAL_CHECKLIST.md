# Operational Checklist (v1)

## Günlük — Run öncesi (5 dk)

- [ ] `python -m src.preflight_check_engine`
  - [ ] overall **NOT_READY değil**
  - [ ] FAIL varsa: suggested_fix uygulandı
- [ ] `outputs/daily_run/data_integrity_report.md` (varsa) veya:
  - [ ] `python -m src.data_pipeline.data_integrity_guard --universe nasdaq100 --output-dir outputs/daily_run`
  - [ ] overall **BROKEN değil**
- [ ] Benchmark’lar güncel (integrity freshness OK)

## Günlük — Run (1 komut)

- [ ] `python -m src.daily_run_orchestrator`
  - (opsiyonel) veri güncelle:
    - `python -m src.daily_run_orchestrator --run-data-update`
  - (opsiyonel) promotion:
    - `python -m src.daily_run_orchestrator --run-strategy-promotion`

## Günlük — Run sonrası (10 dk)

- [ ] `outputs/daily_run/daily_run_summary.md`
  - [ ] signal_generation SUCCESS mi?
  - [ ] paper_trading SUCCESS mi?
  - [ ] monitoring SUCCESS mi?
- [ ] `outputs/paper_trading_pipeline/daily_monitor_report.md`
  - [ ] Sinyal hunisi sayıları mantıklı mı?
  - [ ] Risk kararı: ALLOW/REDUCE/BLOCK
  - [ ] Operasyonel uyarılar var mı?
- [ ] Eğer `BLOCK`:
  - [ ] drawdown / loss streak sebebi incelendi
  - [ ] aynı gün yeni giriş yapılmadı

## Haftalık — (30–60 dk)

- [ ] Full data integrity scan:
  - `python -m src.data_pipeline.data_integrity_guard --universe nasdaq100 --full-scan --output-dir outputs/daily_run`
- [ ] Promotion raporu:
  - `python -m src.strategy_promotion_engine --paper-state-dir outputs/paper_trading_pipeline`
- [ ] Monitoring history trend:
  - `outputs/paper_trading_pipeline/monitor_history.csv` (aktivite düşüşü, win rate, drawdown)

## Stop koşulları (NO-GO)

- [ ] Preflight = **NOT_READY**
- [ ] Data integrity = **BROKEN**
- [ ] Benchmark’lar stale
- [ ] Risk motoru tekrarlı **BLOCK** ve sebebi incelenmemiş

