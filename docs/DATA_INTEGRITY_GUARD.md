# Data Integrity Guard v1

## Amaç

`data_integrity_guard.py`, market data store’un:

- **güncel (fresh)**,
- **şema olarak sağlam**,
- **temel OHLCV tutarlılığına uygun**,
- **yeterli kapsam/coverage’a sahip**

olduğunu deterministik şekilde doğrulamak için tasarlanmıştır.

Hedef:

- Stale/bozuk/boş veriyle sinyal üretimi, backtest veya paper trading çalıştırılmasını engellemek
  veya en azından açıkça raporlamak.

Bu sürüm:

- stdlib ile çalışır (pandas gerektirmez),
- tek bir bozuk CSV yüzünden crash etmez,
- dosya bazında PASS/WARN/FAIL üretir.

## Kontroller (v1)

### 1) Freshness

- Benchmark dosyaları (örn. `SPY`, `QQQ`) için `latest_date`
- Universe dosyaları için `latest_date` (fast mode: örneklem; full mode: tümü)

Staleness:

- `max_staleness_days` varsayılan 5
  - Hafta sonu ve tatil toleransı için geniş bırakılır.

Benchmark vs Universe tarih uyumu:

- `max_benchmark_universe_date_gap_days` varsayılan 3
  - Bench güncel ama universe eski (veya tersi) gibi durumlarda WARN üretir.

### 2) Structural CSV integrity

- Zorunlu kolonlar:
  - `Date, Open, High, Low, Close, Volume`
- `Date` parse edilebilir mi?
- Tarihler artan sırada mı?
- Duplicate tarih var mı?
- Dosya boş mu?
- Minimum satır:
  - `min_rows_per_file` varsayılan 50 (altında WARN)

### 3) Temel OHLCV sanity checks

- `Open/High/Low/Close` <= 0 ise (varsayılan) FAIL
- `High < Low` FAIL
- `Close` [Low, High] dışında ise WARN
- `Open` [Low, High] dışında ise WARN
- Negatif volume FAIL
- Null oranı yüksekse WARN (`max_null_ratio_warn`)

### 4) Coverage

V1’de coverage:

- Dosya satır sayısı ve universe içindeki CSV sayısı ile kaba değerlendirilir.
- Full mode’da “çok az dosya” / “çok kısa seri” gibi durumlar WARN/FAIL olarak görünür.

## Fast vs Full Scan

- **Fast mode** (varsayılan):
  - Benchmarks: tümü
  - Universe: `sample_size` kadar dosya (varsayılan 15)
  - Örnekleme önceliği:
    - ticker_file içinden seçilen adaylar, yoksa klasörden örnek
- **Full mode**:
  - Universe içindeki tüm `*.csv` dosyaları taranır

## Çıktılar

`output_dir` altında:

- `data_integrity_report.md`
- `data_integrity_report.json`
- `data_integrity_summary.csv`

## Overall status

Dosya statüleri + freshness sonucu ile:

- **HEALTHY**: FAIL yok, WARN yok (ve freshness HEALTHY)
- **WARNING**: FAIL yok ama WARN var (veya freshness WARNING)
- **BROKEN**: herhangi bir FAIL var (veya freshness FAIL üretiyor)

## CLI Kullanımı

Örnek:

```bash
python -m src.data_pipeline.data_integrity_guard --universe nasdaq100 --ticker-file data/tickers_nasdaq100.txt
```

Full scan:

```bash
python -m src.data_pipeline.data_integrity_guard --universe nasdaq100 --full-scan
```

## Entegrasyon

1) **Preflight**

`preflight_check_engine.py`, data integrity guard’ı çalıştırıp:

- `BROKEN` → preflight FAIL
- `WARNING` → preflight WARN
- `HEALTHY` → PASS

2) **Daily orchestrator**

`daily_run_orchestrator.py` içinde `data_integrity_guard` adımı opsiyonel olarak çalıştırılabilir
ve sinyal üretiminden önce rapor üretir.

## Limitasyonlar (v1)

- Tatil takvimi yok: `max_staleness_days` bu yüzden konservatif geniş seçilmiştir.
- Coverage analizi v1’de kaba; ileri sürümlerde:
  - ticker bazında beklenen bar sayısı,
  - start/end tarihlerinin tutarlılığı,
  - benchmark vs universe kapsam farkı
  daha zengin değerlendirilebilir.

