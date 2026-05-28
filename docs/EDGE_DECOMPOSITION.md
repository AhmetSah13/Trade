# Edge Decomposition Framework

Bu modül, strateji getirisinin **hangi katmanlardan** geldiğini ayrıştıran bir **araştırma ve tanı** aracıdır. Çekirdek strateji veya backtest davranışı değiştirilmez; mevcut backtest, çıkış kuralları ve portföy simülasyonu kullanılır.

## Amaç

Toplam strateji performansı şu bileşenlerden oluşur:

- **Giriş sinyali** (entry timing / koşullar)
- **Çıkış mantığı** (exit rules)
- **Portföy yapısı** (tek pozisyon vs çoklu pozisyon, ağırlıklandırma)
- **Evren seçimi** (universe / ticker listesi)
- **Piyasa rejimi** (rejim filtreleri: SPY>SMA200, SMH>SMA50 vb.)

Edge decomposition, her katmanın **marjinal katkısını** tahmini olarak ölçer ve raporlar.

## Katmanlar

### 1. Giriş katkısı (Entry contribution)

- **Baseline:** Gerçek giriş sinyali ile backtest.
- **Kontroller:** Rastgele giriş (false edge pipeline’dan), `breakout_only`, `volume_and_trend`.
- **Marjinal katkı:** `baseline_return − random_entry_return` (rastgele giriş kontrolüne göre).

**Yorum:** Bu fark büyükse edge büyük ölçüde **giriş zamanlamasına** bağlıdır.

### 2. Çıkış katkısı (Exit contribution)

- **Sabit:** Giriş sinyali ve diğer parametreler aynı.
- **Karşılaştırılan çıkış modları:** `momentum_sma20`, `time_exit`, `atr_trailing`, `n_day_low_exit`, `hybrid_momentum_time`.
- **Marjinal katkı:** `en_iyi_çıkış_getirisi − baseline_çıkış_getirisi`.

**Yorum:** Fark büyükse **çıkış kuralı** ek getiri sağlıyor veya mevcut çıkış iyileştirilebilir.

### 3. Portföy katkısı (Portfolio contribution)

- **Tek pozisyon:** `run_simple_strategy_backtest` (aynı anda tek işlem).
- **Çoklu pozisyon:** `run_portfolio_backtest` ile `max_positions=3` ve `max_positions=5` (eşit ağırlık).
- **Marjinal katkı:** `max_positions_3_getirisi − tek_pozisyon_getirisi`.

**Yorum:** Portföy kısıtları ve çeşitlendirme **ek değer** katıyorsa katkı pozitif; kısıtlar getiriyi düşürüyorsa negatif olabilir.

### 4. Evren katkısı (Universe contribution)

- Aynı strateji farklı **ticker dosyaları** (evrenler) üzerinde çalıştırılır.
- **Birincil evren:** `--ticker-file` ile verilen dosya.
- **Diğer evrenler:** `--universe-files` ile verilen dosyalar (örn. `data/tickers_tech.txt`, `data/tickers.txt`).
- **Marjinal katkı:** `birincil_evren_getirisi − diğer_evrenlerden_en_yüksek_getiri`.

**Yorum:** Fark büyükse edge **seçilen evrene** (örn. yarı iletkenler) güçlü bağımlıdır.

### 5. Rejim katkısı (Regime contribution)

- **Filtresiz:** `breakout_volume_momentum_exit` (rejim filtresi yok).
- **Filtreli:** `breakout_volume_momentum_exit_spy200` (SPY > SMA200), `breakout_volume_momentum_exit_smh50` (SMH > SMA50).
- Veri, rejim moduna uygun şekilde (SPY/SMH indikatörleriyle) yeniden yüklenir.
- **Marjinal katkı:** `en_iyi_filtreli_getiri − filtresiz_getiri`.

**Yorum:** Fark büyükse performans **rejim filtrelerine** belirgin bağımlıdır.

## Marjinal katkı hesapları (özet)

| Katman    | Formül (kavramsal) |
|-----------|---------------------|
| Giriş     | baseline_return − random_entry_return |
| Çıkış     | best_exit_return − baseline_exit_return |
| Portföy   | max_positions_3_return − single_position_return |
| Evren     | primary_universe_return − max(other_universes_return) |
| Rejim     | best_filtered_return − unfiltered_return |

Bu değerler `outputs/edge_decomposition_results.csv` içinde saklanır; rapor bu CSV’den üretilir.

## Örnek komutlar

```powershell
# Analizi çalıştır (PowerShell, tek satır)
python -m src.edge_decomposition --ticker-file data/tickers_semiconductors.txt --period 5y --strategy-mode breakout_volume_momentum_exit --exit-mode momentum_sma20 --holding-days 7 --stop-loss 0.06 --output outputs/edge_decomposition_results.csv

# Birden fazla evren ile
python -m src.edge_decomposition --ticker-file data/tickers_semiconductors.txt --period 5y --strategy-mode breakout_volume_momentum_exit --exit-mode momentum_sma20 --holding-days 7 --stop-loss 0.06 --output outputs/edge_decomposition_results.csv --universe-files data/tickers_tech.txt data/tickers.txt

# Rapor üret
python -m src.edge_decomposition_report --input outputs/edge_decomposition_results.csv --output outputs/reports/edge_decomposition_report.md
```

Linux/macOS’ta satır sonu için `\` kullanın.

## Çıktı CSV sütunları (özet)

- `strategy_name`, `ticker_file`, `period`, `strategy_mode`, `exit_mode`, `holding_days`, `stop_loss`
- `baseline_return`, `baseline_excess_vs_benchmark`, `baseline_drawdown`, `baseline_trade_count`, `baseline_win_rate`
- `benchmark_return`
- `entry_contribution`, `exit_contribution`, `portfolio_contribution`, `universe_contribution`, `regime_contribution`
- `random_entry_return`, `best_exit_return`, `single_position_return`, `max_positions_3_return`

## Yorum rehberi

- **Giriş katkısı yüksek:** Edge büyük ölçüde giriş zamanlamasından geliyor.
- **Çıkış katkısı düşük:** Mevcut çıkış zaten yeterli; çıkış mantığı ek edge eklemiyor.
- **Portföy katkısı negatif:** Tek pozisyon daha iyi sonuç vermiş olabilir; portföy kısıtları getiriyi düşürüyor.
- **Evren katkısı yüksek:** Edge seçilen sektör/evrene bağımlı; taşınabilirlik sınırlı.
- **Rejim katkısı yüksek:** Performans rejim filtrelerine (SPY/SMH vb.) bağımlı.

## Kısıtlamalar ve varsayımlar

- **Nedensellik:** Katkılar tahminsel ve karşılaştırmalıdır; kesin nedensel ayrıştırma değildir.
- **Etkileşim:** Katmanlar birbirinden tam bağımsız değildir; etkileşimler modele dahil edilmemiştir.
- **Portföy:** Sadece eşit ağırlık test edilir; sıralama ağırlıklı (rank-weighted) tahsis yoktur.
- **Rejim:** Sadece SPY>SMA200 ve SMH>SMA50 filtreleri kullanılır; yüksek/düşük volatilite rejimleri ayrı modül gerektirir.
- **Rastgele giriş:** Entry katmanında kullanılan rastgele giriş getirisi, simülasyonların **medyan birikimli getirisi** ile temsil edilir.

## Entegrasyon

- **Backtest:** `run_simple_strategy_backtest`, `run_portfolio_backtest`
- **False edge:** `run_random_entry_test` (rastgele giriş kontrolü)
- **Veri:** `_load_and_enrich_data` (portföy simülasyonu ile aynı pipeline)
- **Benchmark:** `compute_spy_benchmark_return`
- **Çıkış modları:** Mevcut `exit_mode` ve `VALID_EXIT_MODES` kullanılır
