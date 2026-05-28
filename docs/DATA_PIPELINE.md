# Data Pipeline

Araştırma, backtest ve paper trading için kullanılan piyasa verisini tek kaynaktan, tekrar üretilebilir ve cache dostu şekilde yöneten altyapı.

## Amaç

- **Tek canonical veri deposu:** Tüm OHLCV verisi `data/market_data/` altında standart formatta tutulur.
- **Tekrar üretilebilirlik:** Aynı ticker listesi ve güncelleme sırası ile aynı veri seti elde edilir.
- **Günlük güncelleme:** Paper trading ve rejim için günlük çalışan updater sadece eksik günleri indirir.
- **Provider bağımsızlığı:** İndirme (downloader) ile saklama (store) ayrıdır; ileride yfinance dışında başka kaynak eklenebilir.

## Klasör yapısı

```
data/market_data/
├── nasdaq100/
│   ├── AAPL.csv
│   ├── MSFT.csv
│   └── ...
├── sp500/
│   └── ...
└── benchmarks/
    ├── SPY.csv
    └── QQQ.csv
```

Her CSV en az şu kolonlara sahiptir: **Date, Open, High, Low, Close, Volume**. Tarih sıralı, duplicate satır yok.

## Modüller

| Modül | Açıklama |
|-------|----------|
| **data_catalog** | Canonical yollar (`get_ticker_path`, `get_benchmark_path`), evren adları, benchmark listesi. |
| **market_data_downloader** | Dış kaynaktan veri çekme arayüzü. Varsayılan: `YFinanceMarketDataDownloader`. |
| **market_data_store** | CSV okuma/yazma, normalize, merge. `read_ticker_csv`, `write_ticker_csv`, `merge_and_persist`, `load_universe_from_store`. |
| **daily_data_updater** | Günlük güncelleme akışı: mevcut CSV → son tarih → eksik günleri indir → merge. |

## Nasıl çalıştırılır

### İlk veri doldurma

Ticker listesi ve evren ile ilk kez veri indirmek için önce updater’ı (veya doğrudan downloader + store) kullanın. Dosya yoksa `--initial-period` (varsayılan 2y) ile indirilir; dosya varsa sadece eksik günler (1mo) çekilir.

### Günlük güncelleme (CLI)

```bash
python -m src.data_pipeline.daily_data_updater --ticker-file data/tickers_nasdaq100.txt --universe nasdaq100
```

- `--universe`: Evren adı (varsayılan: `nasdaq100`). Veriler `data/market_data/<universe>/` altına yazılır.
- `--no-benchmarks`: SPY/QQQ güncellemesini atlar.
- `--delay`: İstekler arası gecikme (saniye; varsayılan 0.4).

Güncelleme özeti log’a yazılır: hangi ticker güncellendi, kaç satır eklendi, hangi ticker başarısız oldu.

### Store’dan veri kullanma (entegrasyon)

- **Backtest / research:** `portfolio_backtest_runner.load_strategy_data_from_store(ticker_file, universe="nasdaq100", period="5y")` ile veriyi store’dan alıp indikatörlerle zenginleştirebilirsiniz. Aynı format `load_strategy_data` ile uyumludur.
- **Benchmark (SPY/QQQ):** `data_pipeline` içinden `get_benchmark_path("SPY")` ile dosya yolu alınır; `read_ticker_csv(path)` veya `load_ticker_from_store(path)` ile okunur.
- **Paper trading:** Pipeline, ticker verisini `load_strategy_data` veya `load_strategy_data_from_store` ile alacak şekilde yapılandırılabilir; benchmark’lar da `benchmarks/` evreninden okunabilir.

Detaylı entegrasyon planı aşağıda “Entegrasyon planı” bölümündedir.

## Veri saklama kuralları

- **Kolonlar:** Date, Open, High, Low, Close, Volume (minimum). Eksik kolon loglanır.
- **Tarih:** Sıralı, tekil (duplicate Date kaldırılır).
- **Normalize:** Kaynaktan gelen DataFrame (örn. yfinance) `normalize_ohlcv_dataframe` ile canonical forma çevrilir; index’ten Date kolonu üretilebilir.

## Başka provider eklemek

1. **Downloader:** `MarketDataDownloader` arayüzünü uygulayan yeni bir sınıf yazın (örn. `PolygonMarketDataDownloader`). `download(ticker, start_date=..., end_date=..., period=...)` canonical formata yakın DataFrame döndürmeli.
2. **Store:** Aynı kalır; tüm veri yine `market_data_store` ile CSV’ye yazılır.
3. **Updater:** `run_daily_update(..., downloader=YeniDownloader())` ile yeni downloader’ı kullanın.

Veri kaynağı değişse bile dosya yapısı ve kolonlar değişmez; research/backtest/paper aynı store’u okumaya devam eder.

## Entegrasyon planı

- **Mevcut research modülleri:** `load_strategy_data` yerine isteğe bağlı olarak `load_strategy_data_from_store(ticker_file, universe=..., period=...)` kullanılabilir. Store’da veri yoksa mevcut `load_strategy_data` (yfinance) kullanılır.
- **paper_trading_pipeline:** Günlük çalıştırmada veriyi `load_strategy_data_from_store(..., universe="nasdaq100", period="1y")` ile alacak şekilde güncellenebilir; böylece aynı gün updater çalıştıktan sonra pipeline aynı canonical veriyi kullanır.
- **Benchmark modülü:** SPY/QQQ için `data_pipeline.get_benchmark_path` + `read_ticker_csv` veya `load_ticker_from_store` kullanılır; `_fetch_benchmarks` alternatif olarak store’dan okuyacak şekilde genişletilebilir.
- **Regime serisi:** `generate_regime_series` QQQ verisini şu an provider’dan alıyor; ileride `load_ticker_from_store(get_benchmark_path("QQQ"), ...)` ile store’dan beslenebilir.

Bu dokümantasyon güncellendiği tarih itibarıyla örnek entegrasyon: `portfolio_backtest_runner.load_strategy_data_from_store`.
