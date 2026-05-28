# Portfolio Construction Layer

## Neden bu modül var?

Mevcut basit backtest aynı anda tek pozisyon kabul ediyor; gerçekçi portföy davranışını (çoklu pozisyon, sermaye dağılımı, drawdown) yansıtmıyor. Bu modül:

- **Sinyal → portföy → trade** akışını kurar
- **max_positions** ile aynı anda en fazla N pozisyon sınırı koyar
- **Pozisyon büyüklük modları** ile sermayeyi dağıtır
- **Getiriyi equity curve** üzerinden hesaplar (`final_equity / initial_equity - 1`), trade getirilerinin toplamı değil

Böylece daha güvenilir drawdown ve getiri tahmini elde edilir.

---

## Desteklenen pozisyon büyüklük modları

| Mod | Açıklama |
|-----|----------|
| **equal_weight** | Her pozisyona sabit `1 / max_positions` ağırlık (örn. max 5 ise %20). |
| **equal_weight_active** | Giriş anında açık olan pozisyon sayısına göre eşit bölüm: `1 / n_open`. Toplam %100’ü aşmaz. |
| **fixed_fraction** | Sabit oran (örn. `--fixed-position-size 0.10` ile %10). |

---

## max_positions davranışı

- Aynı gün birden fazla sinyal olduğunda **sıralama** yapılır: `ranking_score` (veya `score_at_entry`) **yüksekten düşüğe**, eşitlikte ticker alfabetik.
- Kronolojik sırada (giriş tarihi) trade’ler işlenir; aynı anda en fazla `max_positions` kadar pozisyon açık kalabilir.
- Yeni bir trade girişi için o gün boş slot yoksa trade **atlanır** (ertelenmez).

---

## Sıralama (ranking) mantığı

- Mevcut yapıda her trade’de `ranking_score` ve `score_at_entry` var (backtest tarafından doldurulur).
- Portföy katmanı sıralama için: **entry_date**, **-ranking_score**, **ticker** kullanır (deterministik).
- Ek bir sinyal alanı yoksa backtest’teki `compute_ranking_score` çıktısı kullanılır; yoksa deterministik kırılım (ticker) uygulanır.

---

## Sermaye dağılımı kuralları

- Toplam ağırlık **%100’ü geçmez** (her giriş anında atanan ağırlıkların toplamı).
- **equal_weight**: Her trade’e `1/max_positions` atanır; aynı anda N pozisyon varsa toplam %100.
- **equal_weight_active**: Giriş anındaki açık pozisyon sayısı `n_open` ise bu trade’e `1/n_open` verilir.
- Portföy getirisi: her trade için `portfolio_return = position_weight * return_pct`; özsermaye `equity *= (1 + portfolio_return)` ile güncellenir.

---

## Metrik tanımları

| Metrik | Açıklama |
|--------|----------|
| **cumulative_return** | `equity_curve[-1] / initial_equity - 1` (toplam getiri; trade getirilerinin toplamı değil). |
| **max_drawdown** | Equity curve üzerinden `(equity - cummax(equity)) / cummax(equity)` minimumu. |
| **average_return_per_trade** | Kabul edilen trade’lerin `return_pct` ortalaması. |
| **average_holding_duration_days** | (exit_date - entry_date).days ortalaması. |
| **average_concurrent_positions** | Basit modelde 1 (aynı anda tek “slot” dolu kabulü). |
| **utilization_ratio** | (Pozisyonda geçen toplam gün) / (dönem gün sayısı), en fazla 1. |

---

## Trade log zenginleştirme

Portföy backtest’inden çıkan `trade_log.csv` sütunları:

- `ticker`, `entry_date`, `exit_date`, `return_pct`, `holding_days`, `exit_reason`
- `position_weight`: Bu trade’e ayrılan portföy oranı
- `allocated_capital_at_entry`: Giriş anında bu pozisyona ayrılan sermaye
- `portfolio_equity_at_entry` / `portfolio_equity_at_exit`: Giriş ve çıkış anındaki portföy özsermayesi
- `portfolio_slot`, `score_at_entry`

---

## Örnek CLI kullanımı

**PowerShell (Windows):** Satır devamı için backtick `` ` `` kullanın veya komutu tek satırda yazın.

```powershell
# Varsayılan: 5 pozisyon, equal_weight, NASDAQ100, 5y (tek satır)
python -m src.portfolio_backtest_runner --ticker-file data/tickers_nasdaq100.txt --period 5y --max-positions 5 --position-sizing equal_weight --output-dir outputs/experiments/portfolio_test_nasdaq100

# Çok satır (PowerShell backtick ile)
python -m src.portfolio_backtest_runner `
  --ticker-file data/tickers_nasdaq100.txt `
  --period 5y `
  --max-positions 5 `
  --position-sizing equal_weight `
  --output-dir outputs/experiments/portfolio_test_nasdaq100

# 3 pozisyon, equal_weight_active
python -m src.portfolio_backtest_runner --ticker-file data/tickers_semiconductors.txt --period 5y --max-positions 3 --position-sizing equal_weight_active --output-dir outputs/experiments/portfolio_test_semis_3

# 10 pozisyon, sabit %10
python -m src.portfolio_backtest_runner --ticker-file data/tickers_nasdaq100.txt --period 5y --max-positions 10 --position-sizing fixed_fraction --fixed-position-size 0.10 --output-dir outputs/experiments/portfolio_test_fixed10
```

---

## Çıktılar

`outputs/experiments/{experiment_name}/` altında:

- **metadata.json**: Deney parametreleri (ticker_file, period, max_positions, position_sizing, strateji parametreleri).
- **summary.csv** / **summary.json**: total_trades, win_rate, cumulative_return, max_drawdown, utilization_ratio, excess_vs_spy vb.
- **trade_log.csv**: Yukarıdaki zenginleştirilmiş trade listesi.
- **equity_curve.csv**: `date`, `equity` (ilk satır: ilk giriş tarihi, 1.0; sonraki satırlar: her çıkış sonrası equity).

---

## Modül yapısı (portfolio_construction.py)

- **rank_candidates**: Aday trade’leri giriş tarihi ve skora göre sıralar.
- **select_positions_for_day**: Slot doldurma; aynı anda en fazla max_positions.
- **allocate_position_weights**: Seçilen moda göre her trade’e ağırlık atar.
- **simulate_portfolio**: Kronolojik sırada equity günceller; EnrichedTrade listesi ve equity curve üretir.
- **build_equity_curve**: EnrichedTrade listesinden equity curve (ve tarihler) çıkarır.
- **compute_portfolio_metrics**: cumulative_return, max_drawdown vb. portföy metriklerini hesaplar.
- **run_portfolio_simulation**: Veri + parametrelerle uçtan uca portföy simülasyonu.
- **write_outputs**: trade_log.csv ve equity_curve.csv yazar.

Runner tarafında **portfolio_backtest_runner.py** veri yükleme, `run_portfolio_simulation` çağrısı ve metadata/summary/trade_log/equity_curve yazımını yapar.
