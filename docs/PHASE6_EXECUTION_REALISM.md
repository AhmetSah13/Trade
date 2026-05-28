# Phase 6: Execution Realism

Simülasyon dolumlarını komisyon, slippage ve likidite kısıtlarıyla gerçekçileştirir. Determinizm, denetlenebilirlik ve test edilebilirlik korunur.

## Amaç

- **Komisyon:** Sabit + notional üzerinden bps.
- **Slippage:** Long alımda efektif fiyat = ham fiyat × (1 + slippage_bps/10000).
- **Likidite:** Günlük hacmin `max_participation_rate`’inden fazla hisse talep edilirse BLOCK (FAILED_LIQUIDITY) veya PARTIAL_FILL.
- **Execution log:** `raw_fill_price`, `effective_fill_price`, `commission_cost`, `notional`, `filled_shares`, `liquidity_status` vb. alanlarla genişletildi.

## Komisyon modeli

- **commission_fixed:** Dolum başına sabit dolar (varsayılan 0).
- **commission_bps:** Notional’ın binde biri (bps); notional = filled_shares × effective_fill_price.
- **Formül:** `commission_cost = commission_fixed + (commission_bps / 10000) × notional`
- Dolum yoksa (FAILED_DATA, FAILED_LIQUIDITY) commission_cost = 0.

## Slippage modeli

- **slippage_bps:** Long alımda alıcı aleyhine uygulanır.
- **raw_fill_price:** Veri kaynağından gelen fiyat (örn. next_day_Open).
- **effective_fill_price:** `raw_fill_price × (1 + slippage_bps/10000)` (buy).
- Log’da hem `raw_fill_price` hem `effective_fill_price` saklanır; `fill_price` geriye uyumluluk için `effective_fill_price` ile aynıdır.

## Likidite / participation cap

- **max_participation_rate:** Günlük hacmin en fazla bu oranı kadar hisse ile dolum (örn. 0.1 = %10).
- **requested_shares:** Pozisyon büyüklüğü (sizing) ile hesaplanan talep hissesi.
- **daily_volume:** OHLCV’deki `Volume` (yoksa None; bu durumda likidite kontrolü atlanır, not: `volume_unavailable`).
- **liquidity_policy:**
  - **fail:** requested_shares > daily_volume × max_participation_rate → `execution_status = FAILED_LIQUIDITY`.
  - **partial:** Aşıyorsa `filled_shares = floor(daily_volume × max_participation_rate)`, `execution_status = PARTIAL_FILL`.

## Execution log şeması (genişletilmiş)

Mevcut alanlar korunur; eklenenler:

| Alan | Açıklama |
|------|----------|
| raw_fill_price | Slippage öncesi fiyat |
| effective_fill_price | Slippage sonrası fiyat |
| fill_price | effective_fill_price ile aynı (geriye uyumluluk) |
| commission_cost | Bu dolum için komisyon |
| slippage_bps | Uygulanan slippage (bps) |
| notional | filled_shares × effective_fill_price |
| requested_shares | Sizing ile talep edilen hisse |
| filled_shares | Gerçekten doldurulan hisse (full veya partial) |
| liquidity_status | ok / volume_unavailable / exceeds_participation_cap / partial_cap vb. |
| execution_cost_model | Kullanılan komisyon/slippage parametreleri metni |
| volume_on_execution_date | O günkü Volume (varsa) |
| max_participation_rate | Kullanılan oran |

## Order log (minimal genişletme)

- **requested_shares**, **target_allocation**, **sizing_mode**, **estimated_notional** (varsa) eklenir.

## Yapılandırma (CLI)

- `--commission-fixed` (varsayılan 0)
- `--commission-bps` (varsayılan 0)
- `--slippage-bps` (varsayılan 0)
- `--max-participation-rate` (varsayılan 0.1)
- `--liquidity-policy` (fail | partial)

Varsayılanlarla çalıştırıldığında davranış Phase 5 ile uyumludur (slippage/komisyon 0, likidite volume yoksa geçer).

## Portföy muhasebesi ile tutarlılık

- **execution_log** artık gerçekçi dolum maliyetini (effective_fill_price, commission_cost, notional) taşır.
- **fill_price** = effective_fill_price; downstream (portföy engine / trade_history güncellemesi) bu fiyatı kullanabilir.
- **Not:** Şu an `trade_history` ve realized PnL, paper_trading_tracker / backtest çıktısından türetiliyor; execution_log’daki komisyonun realized PnL’den otomatik düşülmesi bu fazda zorunlu değildir. İleride komisyonun PnL’e yansıtılması için execution_log → accounting entegrasyonu yapılabilir; dokümantasyon ve log alanları buna hazırdır.

## Yardımcı fonksiyonlar (unit test edilebilir)

- `compute_commission_cost(notional, commission_fixed, commission_bps)`
- `compute_slippage_adjusted_price(raw_fill_price, slippage_bps, side="buy")`
- `evaluate_liquidity(requested_shares, daily_volume, max_participation_rate, policy)`
- `get_volume_on_date(ticker, execution_date, data_by_ticker)`

## Özet / rapor

- **Summary:** simulated_partial_fill_count, simulated_liquidity_fail_count, simulated_commission_total, simulated_notional_total.
- **Report:** Execution Simulation Summary içinde total notional, total commission, FAILED_LIQUIDITY, PARTIAL_FILL sayıları.

## Testler

- **tests/test_execution_simulator.py:** Komisyon (fixed, bps, fixed+bps), slippage (buy), likidite (ok, fail, partial).
- **tests/test_execution_realism_integration.py:** Slippage/komisyon ile execution alanları; likidite FAILED_LIQUIDITY; summary commission/notional.
