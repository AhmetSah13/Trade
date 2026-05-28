# Pipeline Regression Checklist

> **Bu dokümanı nasıl kullanırım**
> 1. Kod değişikliği yap.
> 2. [7) Change-Specific Regression Guidance](#7-change-specific-regression-guidance) içinde ilgili alt başlığı bul.
> 3. Belirtilen testleri çalıştır; [3) Required Automated Test Runs](#3-required-automated-test-runs) komutlarını kullan.
> 4. [4) Core Invariants](#4-core-invariants) ve [6) Manual Smoke Checklist](#6-manual-smoke-checklist) maddelerini kontrol et.
> 5. [8) Release Gate](#8-release-gate) koşulları sağlanıyorsa merge et.

---

## 1) Purpose

- **Ne için:** Daily pipeline için acceptance / regression kontrolünü standartlaştırmak; her değişiklikten sonra neyin mutlaka doğrulanacağını netleştirmek.
- **Ne zaman:** Pipeline’a yeni özellik eklenirken veya mevcut davranış değiştirilirken.
- **Hangi değişikliklerde zorunlu:**

| Değişiklik türü | Checklist uygulanmalı |
|-----------------|------------------------|
| Sinyal üretimi (signal generation) | Evet |
| Risk mantığı (risk logic) | Evet |
| Execution mantığı (execution logic) | Evet |
| State yazımı (state writing) | Evet |
| Özet/raporlama (summary/reporting) | Evet |
| CSV şema değişikliği | Evet |
| Append/overwrite davranışı değişikliği | Evet |

---

## 2) Current Test Inventory

| Test dosyası | Neyi korur |
|--------------|------------|
| `tests/test_execution_simulator.py` | resolve_next_execution_date, lookup_execution_price, get_approved_signals; Open/Close fallback, FAILED_DATA; Phase 6: commission, slippage, liquidity helpers. |
| `tests/test_execution_realism_integration.py` | Slippage/komisyon ile execution alanları; FAILED_LIQUIDITY; summary commission/notional. |
| `tests/test_daily_summary_builder.py` | build_daily_summary(state_dir) çıktısı; simulated_orders/fills/failed sayıları, requested_date anahtarı, beş değer dönüşü. |
| `tests/test_daily_pipeline_runner_smoke.py` | Orchestrator akışı; dört adımın çağrılıp doğru dosyaların üretilmesi; ağ kullanılmadan pipeline’ın bitmesi. |
| `tests/test_daily_pipeline_integration.py` | APPROVE→order→FILLED akışı; açık ticker’ın execution’a girmemesi; REJECT’in execution’a sızmaması; FAILED_DATA ile summary tutarlılığı; summary–CSV tutarlılığı. |
| `tests/test_paper_trading_state_integration.py` | open_positions / trade_history / snapshot yazımı; _write_state_files ile mock Trade; reset-state unlink; snapshot şekli. |
| `tests/test_pipeline_rerun_idempotency.py` | Aynı gün iki run’da summary stabil; open/trade_history duplicate olmaması; report overwrite; order/execution tutarlı; reset-state temizliği; snapshot append; aynı input→aynı CSV. |
| `tests/test_portfolio_guardrails.py` | Guardrail kuralları (max_positions, utilization, single weight, gross exposure); ALLOW/BLOCK; öncelik sırası; run_portfolio_guardrails CSV yazımı. |

---

## 3) Required Automated Test Runs

### Quick validation (tek modül değiştiyse)

```powershell
# Execution simulator değiştiyse
python -m pytest tests/test_execution_simulator.py -v

# Summary/build_daily_summary değiştiyse
python -m pytest tests/test_daily_summary_builder.py -v

# Paper trading state değiştiyse
python -m pytest tests/test_paper_trading_state_integration.py -v

# Portfolio engine değiştiyse
python -m pytest tests/test_portfolio_engine.py -v

# Portfolio guardrails değiştiyse
python -m pytest tests/test_portfolio_guardrails.py -v
```

### Full pipeline regression (orchestrator / çok modül / davranış değişikliği)

```powershell
python -m pytest tests/test_execution_simulator.py tests/test_daily_summary_builder.py tests/test_daily_pipeline_runner_smoke.py tests/test_daily_pipeline_integration.py tests/test_paper_trading_state_integration.py tests/test_pipeline_rerun_idempotency.py tests/test_portfolio_engine.py tests/test_portfolio_guardrails.py -v
```

### Targeted rerun / idempotency

```powershell
python -m pytest tests/test_pipeline_rerun_idempotency.py -v
```

### Değişiklik → minimum zorunlu testler

| Değişen modül / alan | Zorunlu testler |
|----------------------|------------------|
| `execution_simulator` | test_execution_simulator, test_daily_pipeline_integration, test_pipeline_rerun_idempotency |
| `daily_pipeline_runner` (main, summary, report) | test_daily_summary_builder, test_daily_pipeline_runner_smoke, test_pipeline_rerun_idempotency |
| `paper_trading_tracker` | test_paper_trading_state_integration, test_pipeline_rerun_idempotency |
| `risk_engine` | test_daily_pipeline_runner_smoke, test_daily_pipeline_integration |
| `daily_signal_generator` | test_daily_pipeline_runner_smoke, test_daily_pipeline_integration |
| Report / summary / CSV şema | test_daily_summary_builder, test_daily_pipeline_runner_smoke, test_pipeline_rerun_idempotency |
| Append/overwrite semantiği | test_pipeline_rerun_idempotency, test_paper_trading_state_integration |
| `portfolio_engine` | test_portfolio_engine, test_daily_pipeline_runner_smoke |
| `portfolio_guardrails` | test_portfolio_guardrails, test_daily_pipeline_integration |

---

## 4) Core Invariants

| Invariant | Neden önemli | Nasıl doğrulanır |
|-----------|--------------|-------------------|
| APPROVE olmayan sinyal execution’a dönüşmemeli | Risk reddi bypass edilmemeli | test_daily_pipeline_integration: rejected_signal_does_not_reach_execution |
| Guardrail BLOCK aday execution'a girmemeli | Execution için risk APPROVE **ve** guardrail ALLOW gerekir | test_daily_pipeline_integration: guardrail_blocked_candidate_does_not_reach_execution |
| Zaten açık ticker duplicate pozisyon oluşturmamalı | Aynı hisse iki kez açılmamalı | test_daily_pipeline_integration: already_open_position_does_not_create_duplicate_execution; test_pipeline_rerun_idempotency: open_positions duplicate |
| FILLED sayısı execution_log ile summary’de aynı olmalı | Özet metrikleri gerçek CSV ile uyumlu | test_daily_summary_builder: counts_filled_and_failed; test_daily_pipeline_integration: summary_matches_csv_contents |
| simulated_orders_count == len(order_log.csv) | Summary order sayısı gerçek log ile eşleşmeli | test_daily_summary_builder, test_daily_pipeline_integration |
| simulated_failed_count == execution_status != FILLED sayısı | Failed sayısı tutarlı olmalı | test_daily_summary_builder, test_daily_pipeline_integration |
| Summary metrikleri state/output CSV’lerle tutarlı olmalı | build_daily_summary okuduğu dosyalarla çelişmemeli | test_integration_summary_matches_csv_contents |
| Report append ile bozulmamalı | Aynı rapor iki kez birleşmemeli | test_rerun_same_day_report_is_overwritten_consistently |
| Overwrite dosyaları rerun’da kontrolsüz büyümemeli | Duplicate satır / şişme olmamalı | test_rerun open_positions, trade_history, order/execution logs |
| Append dosyaları beklenen şekilde büyümeli | Snapshot/summary CSV tasarıma uygun append | test_rerun_same_day_portfolio_snapshot_behaviour_is_expected |
| Aynı input + aynı as_of_date → deterministik çıktı | Rerun güvenliği | test_same_inputs_same_outputs_for_key_csvs |
| reset-state eski state’i sızdırmamalı | Unlink sonrası eski dosyalar kalmamalı | test_reset_state_removes_previous_state_before_rerun |

---

## 5) File Write Semantics

| File | Yazım modu | Neden bu mod | Bozulursa görülebilecek belirti |
|------|------------|--------------|-----------------------------------|
| latest_signals.csv | OVERWRITE | Her run günün sinyalleriyle yeniden yazılır | Eski gün sinyalleri kalır; duplicate sinyal satırları |
| latest_risk_checks.csv | OVERWRITE | Günün risk kararları tek set | Eski kararlar kalır; approved/rejected sayıları şişer |
| open_positions.csv | OVERWRITE | Tracker state’i her run’da yeniden türetir | Aynı ticker iki kez; satır sayısı artar |
| trade_history.csv | OVERWRITE | Tracker kapalı trade’leri yeniden yazar | Aynı trade iki kez history’de |
| order_log.csv | OVERWRITE | Günün simüle emirleri tek set | Eski emirler kalır; simulated_orders_count artar |
| execution_log.csv | OVERWRITE | Günün simüle dolumları tek set | FILLED/FAILED sayıları şişer |
| portfolio_guardrail_checks.csv | OVERWRITE | Günün guardrail kararları tek set; execution_simulator bunu okur | Eski BLOCK/ALLOW kalır; execution yanlış adaylara açılır |
| daily_pipeline_report.md | OVERWRITE | Güncel run’ın raporu tek dosya | İki rapor üst üste; bölüm başlıkları birden fazla kez |
| daily_pipeline_summary.csv | APPEND | Günlük özet geçmişi biriktirilir | Tasarım gereği satır sayısı her run’da +1 (aynı gün tekrarında da) |
| daily_portfolio_snapshot.csv | APPEND | Tracker her run’da bir snapshot satırı ekler | Tasarım gereği satır sayısı her run’da +1 |

---

## 6) Manual Smoke Checklist

Büyük değişiklikten sonra manuel kontrol:

- [ ] `python -m src.daily_pipeline_runner --as-of-date <YYYY-MM-DD>` tek komutla hatasız bitiyor mu?
- [ ] `outputs/paper_trading/reports/daily_pipeline_report.md` oluşuyor mu ve Context, Signal Summary, Paper Trading State, Risk Summary, Execution Simulation Summary, Daily Operational Summary, Key File References bölümleri var mı?
- [ ] `order_log.csv` ve `execution_log.csv` state_dir altında üretiliyor mu?
- [ ] `daily_pipeline_summary.csv` mevcutsa yeni bir satır ekleniyor mu (append)?
- [ ] `daily_portfolio_snapshot.csv` mevcutsa yeni bir satır ekleniyor mu (append)?
- [ ] Boş sinyal gününde (hiç geçerli sinyal yok) pipeline çökmeden bitiyor mu?
- [ ] Tüm sinyaller REJECT olduğunda execution log boş / simulated_fills_count 0 mı?
- [ ] FAILED_DATA durumunda report ve summary’de failed count tutarlı mı?

---

## 7) Change-Specific Regression Guidance

### If signal generation changes

- **Zorunlu testler:** test_daily_pipeline_runner_smoke, test_daily_pipeline_integration (approved→filled akışı), test_pipeline_rerun_idempotency (same inputs same outputs).
- **Özellikle kontrol edilecek invariants:** Summary total_signals ile latest_signals satır sayısı; APPROVE olmayanın execution’a sızmaması.
- **Manuel:** latest_signals.csv kolonları ve bir gün için tek run çıktısı.

### If risk logic changes

- **Zorunlu testler:** test_daily_pipeline_runner_smoke, test_daily_pipeline_integration (rejected_signal_does_not_reach_execution, already_open_position).
- **Özellikle kontrol edilecek invariants:** APPROVE/REJECT sayıları; açık ticker’ın tekrar execution’a girmemesi.
- **Manuel:** latest_risk_checks.csv decision/reason; report’ta Risk Evaluation ve rejection reasons.

### If execution logic changes

- **Zorunlu testler:** test_execution_simulator, test_execution_realism_integration, test_daily_pipeline_integration (approved→filled, failed_data), test_pipeline_rerun_idempotency.
- **Özellikle kontrol edilecek invariants:** FILLED/FAILED/FAILED_LIQUIDITY/PARTIAL_FILL sayıları; simulated_orders_count, simulated_fills_count, simulated_failed_count, simulated_commission_total, simulated_notional_total ile CSV uyumu.
- **Manuel:** execution_log.csv execution_status, fill_price, raw_fill_price, effective_fill_price, commission_cost, execution_price_source.

### If state writing changes

- **Zorunlu testler:** test_paper_trading_state_integration, test_pipeline_rerun_idempotency (open_positions, trade_history, snapshot).
- **Özellikle kontrol edilecek invariants:** Overwrite dosyalarda duplicate olmaması; snapshot append’te satır +1.
- **Manuel:** open_positions.csv, trade_history.csv, daily_portfolio_snapshot.csv içerik ve satır sayıları.

### If reporting/summary changes

- **Zorunlu testler:** test_daily_summary_builder, test_daily_pipeline_runner_smoke, test_pipeline_rerun_idempotency (report overwrite, summary metrikleri).
- **Özellikle kontrol edilecek invariants:** Report’ta ana bölümler tek kez; summary metrikleri CSV ile tutarlı.
- **Manuel:** daily_pipeline_report.md yapısı; daily_pipeline_summary.csv kolonları ve append.

### If CSV schema changes

- **Zorunlu testler:** İlgili modülün testi + test_daily_summary_builder (summary kolonları) + test_daily_pipeline_integration (execution/summary) + test_pipeline_rerun_idempotency (same outputs).
- **Özellikle kontrol edilecek invariants:** build_daily_summary’nin okuduğu kolonlar (execution_status, decision, ticker vb.) mevcut; karşılaştırma testleri geçiyor.
- **Manuel:** Tüm referans veren CSV’lerin güncel şemayla yazılıp okunduğu.

### If append/overwrite semantics change

- **Zorunlu testler:** test_pipeline_rerun_idempotency (tamamı), test_paper_trading_state_integration (snapshot, reset).
- **Özellikle kontrol edilecek invariants:** Overwrite dosyalarda rerun’da satır sayısı sabit; append’te beklenen artış; report tek.
- **Manuel:** İki run sonrası overwrite dosyaların aynı, append dosyaların +satır; dokümandaki [5) File Write Semantics](#5-file-write-semantics) tablosunun güncellenmesi.

---

## 8) Release Gate

Değişikliğin güvenle merge edilebilir sayılması için:

- [ ] Değişen alan için [3) Required Automated Test Runs](#3-required-automated-test-runs) tablosundaki zorunlu testler geçti.
- [ ] Yüksek riskli değişiklikte (execution, state, summary, şema) full pipeline regression geçti.
- [ ] [6) Manual Smoke Checklist](#6-manual-smoke-checklist) tamamlandı.
- [ ] Output dosya semantiklerinde (overwrite/append) beklenmeyen değişiklik yok; değiştiyse bu doküman güncellendi.
- [ ] Summary/report ile CSV’ler tutarlı (build_daily_summary ve rapor bölümleri).
- [ ] Rerun idempotency bozulmadı (aynı gün iki run’da duplicate ve report append bozulması yok).

---

## 9) Known Intentional Behaviors

Bunlar hata değil, tasarım gereği davranıştır:

- **daily_pipeline_summary.csv** her run’da mevcut dosyaya **yeni bir satır ekler** (append). Aynı gün iki run’da iki satır görülmesi normaldir.
- **daily_portfolio_snapshot.csv** tracker tarafından her run’da **yeni bir satır eklenerek** yazılır (append). İki run’da iki satır beklenir.
- **Diğer ana state/output dosyaları** (latest_signals, latest_risk_checks, open_positions, trade_history, order_log, execution_log, daily_pipeline_report.md) **overwrite** edilir; aynı gün iki run’da içerik tek run ile aynı kalır.
- **requested_date / evaluation_date** build_daily_summary içinde set edilmez; main() summary_row’a sonradan atar. Testlerde summary_row["requested_date"] None olabilir.
- **latest_actions.csv** paper_trading_tracker tarafından state write adımında **üretilmez**; sadece `--reset-state` ile silinen dosyalar arasındadır.

---

## 10) Suggested Future Additions

- Gerçek piyasa takvimi edge-case testleri (hafta sonu, tatil).
- CSV şema sözleşme testleri (kolon adı ve türü).
- Performans / süre regression (pipeline süresi eşik aşımı).
- Bozuk / eksik CSV input’a karşı dayanıklılık testleri.
- Metadata / strateji versiyonu alanlarının varlık ve tutarlılık kontrolleri.

---

**Referans alınan test dosyaları:** test_execution_simulator.py, test_daily_summary_builder.py, test_daily_pipeline_runner_smoke.py, test_daily_pipeline_integration.py, test_paper_trading_state_integration.py, test_pipeline_rerun_idempotency.py.  
**Overwrite/append semantikleri:** Mevcut kod incelemesi (daily_pipeline_runner.write_daily_pipeline_outputs, paper_trading_tracker._write_state_files, execution_simulator.write_outputs) ve test_pipeline_rerun_idempotency / test_paper_trading_state_integration assertion’larına göre belgelendi.
