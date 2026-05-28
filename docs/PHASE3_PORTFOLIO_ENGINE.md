# Phase 3: Portfolio Engine — Architecture Proposal

This document proposes the architecture for the **portfolio engine** (capital layer) and how it integrates with the existing daily pipeline. It does not change Phase 2 semantics; it adds a new stage and new output files.

---

## 1. Current Pipeline (Phase 2) — Recap

```
daily_signal_generator → paper_trading_tracker → risk_engine → execution_simulator → summary + report
```

- **paper_trading_tracker:** Rebuilds state from backtest (canonical strategy). Writes `open_positions.csv`, `trade_history.csv`, `daily_portfolio_snapshot.csv` (append). No dollar amounts; only weights (e.g. `position_weight = 1/5`).
- **execution_simulator:** Reads risk checks + signals + open positions. Produces `order_log.csv`, `execution_log.csv` (OVERWRITE). Columns include `fill_price`, `target_weight`, `execution_status` (FILLED / FAILED_DATA / SKIPPED_ALREADY_OPEN).
- **build_daily_summary:** Aggregates counts from state + order + execution CSVs; no capital or equity.

**Gap:** No capital accounting. We have fill prices and weights but no initial capital, cash balance, position sizes in currency, or portfolio equity.

---

## 2. Portfolio Engine — Role and Position in Pipeline

**Role:** Consume execution and state outputs; maintain capital accounting; produce equity and PnL metrics.

**Placement:** After `execution_simulator`, before or alongside summary/report. The orchestrator will call a new step: run portfolio engine → then build_daily_summary (which may later read portfolio outputs).

```
daily_signal_generator → paper_trading_tracker → risk_engine → execution_simulator → portfolio_engine → summary + report
```

**Principles:**

- Does **not** replace or alter `paper_trading_tracker` or `execution_simulator`.
- Reads only from existing files: `execution_log.csv`, `open_positions.csv`, `trade_history.csv`, and optionally `daily_portfolio_snapshot.csv` for prior equity.
- Writes **new** files only; no change to overwrite/append semantics of existing files.
- Deterministic: same inputs (and config) → same outputs. Rerun-safe.

---

## 3. Inputs and Outputs

### 3.1 Inputs (read-only)

| Source | Use |
|--------|-----|
| `execution_log.csv` | FILLED rows → new positions (ticker, fill_price, actual_execution_date, target_weight). Non-FILLED ignored for capital. |
| `open_positions.csv` | Current open positions (ticker, entry_price, position_weight, …). Used for position count and mark-to-market. |
| `trade_history.csv` | Closed trades (entry_price, exit_price, realized_return, …). Used for realized PnL. |
| `daily_portfolio_snapshot.csv` (optional) | Last row’s equity/cash for continuation. If missing or no equity column → start from initial_capital. |

### 3.2 New Output Files (proposed)

| File | Write mode | Description |
|------|------------|-------------|
| `portfolio_state.csv` | OVERWRITE | Single-row (or one row per run): initial_capital, cash_balance, invested_capital, total_equity, realized_pnl, unrealized_pnl, as_of_date. |
| `daily_equity_curve.csv` | APPEND | One row per run: date, equity, cash, invested, realized_pnl_cumul, unrealized_pnl. |
| `position_pnl_snapshot.csv` | OVERWRITE | One row per open position: ticker, entry_price, current_price, shares, market_value, unrealized_pnl_pct, … |

**Rationale:**

- **portfolio_state.csv:** Single source of truth for “current” capital state; overwrite so rerun does not duplicate.
- **daily_equity_curve.csv:** Time series of equity; append so we keep history (same idea as `daily_pipeline_summary.csv`).
- **position_pnl_snapshot.csv:** Per-position breakdown for reporting; overwrite each run.

---

## 4. Position Sizing (Phase 3 Initial)

**First version: equal-weight per trade (or fixed capital per trade).**

- Config: `initial_capital` (e.g. 100_000), `max_open_positions` (e.g. 5).
- Equal weight: each new FILLED trade gets `allocation = initial_capital / max_open_positions` (or fixed_capital_per_trade).
- Shares: `shares = allocation / fill_price` (integer shares optional later; first version can be float).
- Cash: `cash -= shares * fill_price` on open; `cash += shares * exit_price` on close (close comes from trade_history or from open_positions when we later add “close” events from pipeline).

**Constraint:** We do not re-read trade_history to “replay” history. We only use:

- Previous `portfolio_state.csv` or `daily_equity_curve.csv` (last row) for prior equity/cash, **or**
- If missing: assume `cash = initial_capital`, no prior positions.

Then we apply **only today’s** execution_log (FILLED) and current open_positions/trade_history to compute:

- New positions opened today (from execution_log FILLED).
- Current open positions (from open_positions.csv) with current_price = entry_price for simplicity, or from a price feed if we add it later.
- Realized PnL from trade_history (we can sum `realized_return` * allocated_capital per trade if we store allocated_capital in state; otherwise first version can use position-level PnL from trade_history).

**Simplification for v1:**  
- Assume we **start from scratch** each run: `cash = initial_capital`, no prior portfolio_state.  
- Apply all FILLED rows in execution_log as “new opens” (same day).  
- Use open_positions only to know **which** tickers are open and their entry_price; we do not yet “close” positions from pipeline (paper_trading_tracker owns closes). So for v1, portfolio_engine can:  
  - Compute capital used by today’s FILLED orders (sum of allocation per fill).  
  - Update cash: `cash = initial_capital - sum(allocations for today’s fills)`.  
  - Equity = cash + sum(market_value of open positions). Market value = shares * current_price; current_price = entry_price if we don’t have a live price (so unrealized = 0 for v1).  
- Realized PnL: from trade_history we can compute total realized in currency if we have per-trade allocation; else we leave it 0 or approximate from trade_history.realized_return.

This keeps the first implementation minimal and deterministic without a full “replay” of history.

---

## 5. Module Structure

**New module:** `src/portfolio_engine.py`

**Suggested responsibilities:**

- `load_portfolio_inputs(state_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]`  
  Returns (execution_log, open_positions, trade_history, last_snapshot or None).
- `compute_allocations(execution_log: pd.DataFrame, initial_capital: float, max_positions: int) -> pd.DataFrame`  
  For each FILLED row, compute allocation (equal-weight or fixed), shares, cost. Pure function.
- `build_portfolio_state(...)`  
  Given inputs + allocations, compute cash_balance, invested_capital, total_equity, realized_pnl, unrealized_pnl (v1: unrealized can be 0 if current_price = entry_price).
- `write_portfolio_outputs(state_dir: Path, portfolio_state: dict, equity_row: dict, position_snapshot: pd.DataFrame) -> None`  
  Write portfolio_state.csv (overwrite), append to daily_equity_curve.csv, write position_pnl_snapshot.csv (overwrite).
- `main()`  
  CLI: --state-dir, --initial-capital, --max-positions; read inputs → compute → write.

**Config (CLI or env):**

- `initial_capital`: float (default e.g. 100_000).
- `max_open_positions`: int (default 5) for equal-weight allocation.

No change to `daily_pipeline_runner`’s existing stages or file semantics until we integrate the new step.

---

## 6. Integration with Orchestrator

**Step 5 (new) in `daily_pipeline_runner.main()`:**

- After `run_execution_simulator()`, call `run_portfolio_engine(state_dir, initial_capital=..., max_positions=...)`.
- Then continue with `build_daily_summary(state_dir)`. Later, `build_daily_summary` can optionally read `portfolio_state.csv` and add equity/cash to summary_row and report (Phase 3.1).

**File semantics:**

- Existing files: unchanged (overwrite/append as today).
- New files: as in table above (portfolio_state and position_pnl_snapshot OVERWRITE; daily_equity_curve APPEND).

---

## 7. Test Structure

**New tests (aligned with existing patterns):**

| Test file | Purpose |
|-----------|---------|
| `tests/test_portfolio_engine.py` | Unit tests: load inputs, compute_allocations (equal-weight), build_portfolio_state from mock execution_log + open_positions; write outputs; overwrite/append behavior. |
| `tests/test_portfolio_equity_calculation.py` | Equity and PnL: given N FILLED orders, correct cash decrease and equity; one position closed in trade_history → realized PnL. |
| `tests/test_portfolio_pipeline_integration.py` | Integration: run pipeline with fixed data → portfolio_engine produces portfolio_state.csv and daily_equity_curve.csv; no regression in existing summary counts. |

**Invariants to test:**

- FILLED count in execution_log equals number of new allocations.
- cash + sum(position market_value) = total_equity.
- portfolio_state overwrite: rerun same day → one row, no duplicate.
- daily_equity_curve append: rerun same day → one more row (or defined policy: same day = overwrite last row to keep one row per day).

**Rerun/idempotency:** For overwrite files, same input → same content. For append file, we need a clear policy (e.g. one row per calendar day; second run same day updates last row instead of appending, to avoid duplicate dates). Recommended: **one row per run** for daily_equity_curve, so rerun appends again (consistent with daily_pipeline_summary/daily_portfolio_snapshot). Then idempotency tests accept “same day two runs → two rows” for equity curve.

---

## 8. Implementation Order

1. **docs/PHASE3_PORTFOLIO_ENGINE.md** (this document) — done.
2. **src/portfolio_engine.py** — stubs: load_portfolio_inputs, compute_allocations (equal-weight), build_portfolio_state (v1: no replay; only today’s FILLED + open_positions), write_portfolio_outputs, main.
3. **tests/test_portfolio_engine.py** — tests for load, compute_allocations, build_portfolio_state, write (overwrite/append).
4. **Integration:** Add portfolio_engine step to daily_pipeline_runner; optional: extend build_daily_summary to include equity/cash from portfolio_state.csv.
5. **tests/test_portfolio_pipeline_integration.py** — pipeline run produces new files; existing tests still pass.
6. **docs/PIPELINE_REGRESSION_CHECKLIST.md** — add portfolio_engine to test inventory, invariants, and file semantics table.

---

## 9. Summary

- **What:** New stage `portfolio_engine` after execution_simulator; reads execution_log, open_positions, trade_history; writes portfolio_state.csv, daily_equity_curve.csv, position_pnl_snapshot.csv.
- **Position sizing:** Equal-weight (or fixed capital per trade) in Phase 3; no risk-per-trade or Kelly yet.
- **Design:** Pure functions where possible; no change to existing stages or file semantics; deterministic and rerun-safe.
- **Tests:** test_portfolio_engine (unit), test_portfolio_equity_calculation (PnL), test_portfolio_pipeline_integration (integration).
- **Next:** Implement portfolio_engine step-by-step as above.

---

## 10. Phase 3.2 — Mark-to-Market (Implemented)

- **Mark-to-market pricing:** Open positions are valued at `as_of_date` Close when available; fallback to previous Close, then to `entry_price`. Source is recorded per position (`asof_close`, `previous_close`, `entry_price_fallback`, `failed_data_fallback`).
- **Unrealized PnL** is now computed from market value: `unrealized_pnl = market_value - cost` per position; portfolio equity uses `cash + open_market_value` (not entry cost).
- **Realized PnL** remains a placeholder (0) in this phase; it will be wired from trade_history in a later phase.

---

## 11. Phase 3.3 — Realized PnL Accounting (Implemented)

- **trade_history-based realized PnL:** `compute_realized_pnl(trade_history_df, initial_capital)` computes per-trade realized PnL using `allocation = initial_capital * position_weight`, `shares = allocation / entry_price`, `realized_pnl_trade = shares * (exit_price - entry_price)`, and returns cumulative total (and optional per-trade series). Empty or missing columns → 0.
- **Equity formula:** `equity = cash + open_market_value + realized_pnl`. Realized PnL is now integrated; unrealized PnL remains mark-to-market (open positions only).
- **Outputs:** `portfolio_state.csv` and `daily_equity_curve.csv` include `realized_pnl` / `realized_pnl_cumul` computed from `trade_history.csv`. Summary and report continue to read these fields without change.

---

## 12. Phase 3.4 — Exposure and Utilization Metrics (Implemented)

- **Exposure metrics** are derived from mark-to-market open positions: `gross_exposure` = open_market_value; `invested_ratio` = open_market_value / equity; `cash_ratio` = cash / equity; `utilization_ratio` = positions_count / max_positions.
- **Concentration** is approximated by `largest_position_value` (max of position market_value) and `largest_position_weight` = largest_position_value / equity; `average_position_value` = mean(market_value) over open positions.
- All ratios default to 0 when equity or max_positions is 0. Empty portfolio → exposure/concentration 0. These fields are written to `portfolio_state.csv` and `daily_equity_curve.csv` and surfaced in summary/report.

---

## 13. Phase 3.5 — Position Sizing Engine (Implemented)

- **Modüler sizing:** Sizing mantığı `src/position_sizer.py` içinde; muhasebeden ayrı, saf fonksiyonlar ve test edilebilir.
- **Desteklenen modlar:**
  - **fixed_notional:** Her pozisyon sabit dolar allocation; `allocation = fixed_notional` (varsayılan 10_000).
  - **equal_weight:** `allocation = current_equity * target_weight`; `position_weight` varsa kullanılır, yoksa `target_weight = 1 / max_positions`.
  - **active_slot_equal_weight:** Basit sürüm: `allocation = current_equity / max_positions` (dinamik slot rezervi yok).
- **Varsayılanlar:** `sizing_mode = equal_weight`, `fixed_notional = 10_000.0`. CLI: `--sizing-mode`, `--fixed-notional`.
- **Allocation → shares:** `shares = allocation / entry_price`; `entry_price <= 0` veya `allocation <= 0` ise `shares = 0` (güvenli fallback).
- **Realized PnL tutarlılığı:** `compute_realized_pnl` artık aynı sizing engine’i kullanır; `sizing_mode`, `max_positions`, `fixed_notional` ile trade_history satırlarından allocation/shares hesaplanır. `position_weight` equal_weight modunda kullanılır; yoksa `1/max_positions` fallback. Kapanan trade’lerin realized PnL’i açık pozisyonlarla aynı sizing varsayımlarına uyar.
- **Çıktı şeması:** `position_pnl_snapshot.csv` alanları: `sizing_mode`, `allocation`, `target_weight_used` (mevcut alanlar korunur).
- **Entegrasyon:** `run_portfolio_engine`, `build_position_pnl_snapshot`, `compute_position_allocations`, `build_portfolio_state_from_snapshot` sizing parametrelerini alır; pipeline `daily_pipeline_runner` varsayılan `sizing_mode="equal_weight"`, `fixed_notional=10_000.0` ile çağırır.

---

## 14. Phase 3.6 — Portfolio Guardrails (Implemented)

- **Amaç:** Risk onayı almış aday işlemleri portföy kısıtlarına göre ALLOW/BLOCK eden politika katmanı. Execution'dan önce çalışır.
- **Akış:** signal → paper_trading_tracker → risk_engine → **portfolio_guardrails** → execution_simulator → portfolio_engine → summary/report.
- **Yeni invariant:** Execution için hem risk **APPROVE** hem guardrail **ALLOW** gerekir.
- **Modül:** `src/portfolio_guardrails.py` — `run_portfolio_guardrails`, `evaluate_candidate_trade_guardrails`, `evaluate_guardrails_for_candidates`, `load_guardrail_inputs`, `build_portfolio_state_from_open_positions` (state yoksa).
- **Kural önceliği (sabit sıra):** 1) MAX_POSITIONS_REACHED, 2) MAX_UTILIZATION_EXCEEDED, 3) MAX_SINGLE_POSITION_WEIGHT_EXCEEDED, 4) MAX_GROSS_EXPOSURE_EXCEEDED, 5) MINIMUM_CASH_BREACH. İlk tetiklenen döner; hepsi geçerse ALLOW/OK.
- **Varsayılan eşikler:** max_utilization_ratio=1.0, max_single_position_weight=0.25, max_gross_exposure_ratio=1.0, minimum_cash_ratio=0.0.
- **Çıktı:** `portfolio_guardrail_checks.csv` (OVERWRITE): ticker, signal_date, guardrail_decision (ALLOW/BLOCK), guardrail_reason, projected_allocation, projected_position_weight, projected_gross_exposure_ratio, projected_utilization_ratio, projected_cash_ratio.
- **Execution entegrasyonu:** `execution_simulator.load_execution_inputs` guardrail CSV okur; `get_approved_signals` sadece guardrail_decision=ALLOW olan ticker'ları execution'a bırakır. CSV yoksa filtre uygulanmaz (geriye uyumlu).
- **Summary/Report:** summary_row'da guardrail_allowed_count, guardrail_blocked_count, guardrail_reason_breakdown; rapor bölümü "Portfolio Guardrail Summary" (Risk ile Execution arasında).
