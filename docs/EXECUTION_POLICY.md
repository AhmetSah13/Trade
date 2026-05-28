# EXECUTION POLICY — canonical_v1

Bu doküman, backtest, günlük sinyal üretimi, execution simülasyonu ve raporlar için
**tek canonical execution policy** tanımını içerir.

## 1. Zamanlama ve fiyat modeli

- **Signal bar:** Sinyalin üretildiği günün barı (günün kapanışı).
- **Execution bar:** Varsayılan olarak **ertesi işlem günü** barı.

### 1.1 Backtest (research) giriş modeli

- Varsayılan entry_model: **`next_close`**  
- Anlamı:
  - Sinyal barı = `t`
  - İşlem barı = `t+1`
  - Giriş fiyatı = `Close[t+1]`
  - Slipaj: `BACKTEST_SETTINGS.slippage_pct` kadar yukarı ayarlanmış effective fiyat.

Bu model, execution riskini hafife almamak için **konservatif** bir research varsayımıdır.

### 1.2 Günlük pipeline / execution simülasyonu

- **order_type:** `MARKET_ON_NEXT_OPEN`
- **Fiyat modeli:**
  - Birincil kaynak: ertesi işlem gününün `Open` fiyatı → `execution_price_source = "next_day_Open"`.
  - Fallback: `Open` eksikse aynı günün `Close` fiyatı → `execution_price_source = "next_day_Close"`.
  - Her iki fiyat da yoksa: `execution_status = FAILED_DATA`.
- Slipaj ve komisyon:
  - `slippage_bps` ve `commission_fixed/commission_bps` execution_simulator içinde uygulanır.

Kısa cümle (raporlarda kullanılan):

> Giriş: sinyal sonrası **ertesi işlem günü** piyasa emri; fill fiyatı varsayılan olarak ertesi gün **açılış** (Open, veri yoksa aynı günün Close değeri). Backtest tarafında giriş modeli konservatif olarak `next_close` kullanılır; çıkışlar yüzdesel stop_loss + exit_mode (ör. momentum_sma20 / n_day_low_exit) ve maksimum holding_days ile belirlenir.

## 2. Stop ve çıkış kuralları

### 2.1 Stop-loss

- Stop-loss, **yüzdesel** olarak tanımlıdır:
  - `stop_loss_pct` (örn. 0.05)  
  - Koruyucu stop: `entry_price_raw * (1 - stop_loss_pct)`
- Backtest içinde koruyucu stop, discretionary çıkışlardan **önce** değerlendirilir.

### 2.2 Discretionary exit (exit_mode)

`config.settings.EXIT_SETTINGS` ve `exit_rules.py` ile yönetilir:

- `momentum_sma20`: `Close < SMA20` olursa çıkış; aksi halde holding_days sonunda time_exit.
- `time_exit`: Sadece max `holding_days`.
- `atr_trailing`: `highest_close_since_entry - atr_multiplier * ATR` altına düşerse çıkış.
- `n_day_low_exit`: Son `exit_lookback` günün (bugün hariç) en düşük `Low` değerinin altına düşerse.
- `take_profit_stop_loss`: Sabit take-profit + stop-loss; discretionary kısmı time_exit.

Genel kural:

- **Önce:** stop_loss / take_profit (koruyucu).  
- **Sonra:** exit_mode (momentum/time/ATR/n_day_low).  
- **Son olarak:** maksimum holding_days sınırı.

## 3. Missing data fallback

### 3.1 Execution simülasyonu

- Eğer execution bar için OHLCV yoksa:
  - `lookup_execution_price` fonksiyonu:
    - `Open` varsa → kullan.
    - Yoksa `Close` varsa → kullan.
    - İkisi de yoksa → `fill_price = None`, `execution_price_source = "FAILED_DATA"`, `execution_status = FAILED_DATA`.

### 3.2 Backtest

- Backtest verisi indicator/panel seviyesinde hazırlanmış; eksik kritik kolonlarda ticker tamamen atlanır.
- Eksik ATR/SMA gibi alanlar için gerekli yerlerde `_safe_float` ve local fallback’ler kullanılır.

## 4. Daily signal report ve expected R alanları

`daily_signal_generator.write_daily_signal_report` içinde aşağıdaki kolonlar eklenmiştir:

- `planned_entry_price`: Şu anda **None** (bilinmiyor). Gerçek fiyat ertesi günün Open fiyatına bağlı olduğu için, raporda sadece konsept olarak alan açılmıştır.
- `stop_distance_pct`: Kullanılan stop-loss yüzdesi (`params["stop_loss"]`); örn. 0.05 → %5.
- `target_distance_pct`: Şu anda **None**. Hedef fiyat, exit_mode (momentum/n_day_low/ATR) ve piyasa yapısı ile belirlendiğinden deterministik tek seviye yoktur.
- `risk_reward_ratio`: Şu anda **None**. Beklenen R/R oranı, yukarıdaki nedenlerle otomatik hesaplanmamaktadır.

