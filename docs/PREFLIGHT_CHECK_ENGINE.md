# Preflight Check Engine v1

## Amaç

`preflight_check_engine.py`, günlük orkestrasyon veya büyük pipeline adımlarından önce:

- Python ortamının hazır olup olmadığını,
- gerekli dosya/klasörlerin bulunup bulunmadığını,
- data store’un dolu/eksiksiz olup olmadığını,
- enable edilen adımların prerequisite’lerinin sağlanıp sağlanmadığını

deterministik şekilde kontrol eder.

Hedef:

- “Geç çalıştır, geç patla” yerine,
- daha run başlamadan “READY / NOT_READY / READY_WITH_WARNINGS” demek
ve net önerilerle sorunları hızlı çözmektir.

## PASS / WARN / FAIL anlamı

- **PASS**: hazır.
- **WARN**: run çalışabilir ama beklenmedik davranış/eksik çıktı riski var.
- **FAIL**: bu koşul altında enable edilen adımların çalışması muhtemelen başarısız.

## Overall status

- **READY**: hiç FAIL/WARN yok.
- **READY_WITH_WARNINGS**: FAIL yok, en az bir WARN var.
- **NOT_READY**: en az bir FAIL var.

## Yapılan Kontroller (v1)

### 1) Python environment readiness

- Zorunlu paketler:
  - `pandas` (**FAIL** eğer eksik)
- Opsiyonel paketler:
  - `numpy`, `yfinance` (**WARN** eğer eksik)

Not: Paket kontrolü import etmeye çalışmaz; `importlib.util.find_spec` ile crash etmeden kontrol eder.

### 2) File / directory readiness

- `ticker_file` (örn. `data/tickers_nasdaq100.txt`) var mı ve boş mu?
  - Sinyal/paper/update enable ise **FAIL**.
- `output_dir` (örn. `outputs/daily_run`) oluşturulabiliyor mu?
  - oluşturulamıyorsa **FAIL**.
- `paper_state_dir` (örn. `outputs/paper_trading_pipeline`) oluşturulabiliyor mu?
  - paper/monitor enable ise **FAIL**.
- Strategy promotion enable ise:
  - `scenario_runs_summary.csv` var mı?
    - yok/boşsa **FAIL**
  - `edge_ranking_csv` verilmişse:
    - yoksa **WARN** (fallback çalışabilir)

### 3) Data readiness

- `data/market_data` var mı?
  - yoksa **FAIL**.
- `data/market_data/<universe>` var mı?
  - signal/paper enable ise yoksa **FAIL**.
- Benchmark `SPY.csv` ve `QQQ.csv` var mı?
  - signal/paper enable ise eksikse **FAIL**.
- Universe dizininde CSV sayısı:
  - 0 ise (signal/paper enable) **FAIL**
  - çok azsa **WARN**

### 4) Pipeline dependency readiness

Adım enable durumuna göre özel kontrol:

- Signal generation enable:
  - pandas yoksa **FAIL**
- Paper trading enable:
  - pandas yoksa **FAIL**
- Monitoring enable ama paper_trading kapalıysa:
  - monitor çıktıları yoksa **WARN**
- Strategy promotion enable:
  - scenario summary yoksa **FAIL**

## Üretilen Çıktılar

`output_dir` altında:

- `preflight_report.md`
- `preflight_report.json`
- `preflight_history.csv` (append)

## CLI Kullanımı

Varsayılan (signal + paper + monitoring readiness):

```bash
python -m src.preflight_check_engine
```

Spesifik adım bağlamı ile:

```bash
python -m src.preflight_check_engine --run-data-update --ticker-file data/tickers_nasdaq100.txt --universe nasdaq100
```

## Orchestrator entegrasyonu

`daily_run_orchestrator` artık preflight’ı ilk çalıştırır ve sonuçları:

- `outputs/daily_run/preflight_report.md/json`
olarak yazar.

Preflight `NOT_READY` ise:

- `fail_fast=True`: adımları çalıştırmaz (SKIPPED) ve temizce özet üretir.
- `fail_fast=False`: adımları dener ama preflight sonucu run summary içinde görünür olur.

## Limitasyonlar (v1)

- Paket listesi, şu an minimum kritik bağımlılıkları hedefler (`pandas`). Repo genelindeki tüm import’ları dinamik olarak taramaz.
- “Stale data” gibi daha derin içerik kontrolleri (örneğin benchmark son tarihi) v1’de basit tutulmuştur.

