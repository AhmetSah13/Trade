# Daily Run Orchestrator v1

## Amaç

`daily_run_orchestrator.py`, projenin günlük operasyon adımlarını:

- doğru sırayla,
- deterministik şekilde,
- başarısızlıkları saklamadan,
- tek komutla

çalıştırmak için eklenmiş bir “günlük komut katmanı”dır.

Hedef:

- “Bir sürü modülü tek tek elle çalıştırma” alışkanlığını bitirmek,
- Her gün neyin çalıştığını ve neyin patladığını net raporlamak,
- `fail_fast` ile ister durup ister devam edip rapor üretmek.

## Çalıştırılan Adımlar (v1)

Orkestratör şu sırayı takip eder:

1. `data_update` (opsiyonel)
2. `signal_generation`
3. `paper_trading`
4. `monitoring`
5. `strategy_promotion` (opsiyonel)

### Neden bu sıra?

- Veri güncellenmeden sinyal üretmek istemeyebilirsin (opsiyonel).
- Sinyal üretimi, günün adaylarını üretir (quality + portfolio construction flag’leri varsa uygular).
- Paper trading, günlük state’i günceller ve risk/drawdown korumasını uygular.
- Monitoring, paper trading run’ından sonra raporların varlığını doğrular.
- Strategy promotion, research + paper kanıtına göre rapor üretir (opsiyonel).

## Konfigürasyon Alanları

`DailyRunConfig` içinde:

- **Adım bayrakları**
  - `run_data_update`
  - `run_signal_generation`
  - `run_paper_trading`
  - `run_monitoring`
  - `run_strategy_promotion`
- **Davranış**
  - `fail_fast`
- **Parametreler**
  - `output_dir` (vars: `outputs/daily_run`)
  - `ticker_file`
  - `universe`
  - `initial_period`
  - `paper_state_dir`
  - `scenario_summary_csv`
  - `edge_ranking_csv`
- **Signal quality**
  - `use_signal_quality_filter`
  - `min_quality_score`
- **Portfolio construction**
  - `use_portfolio_construction`
  - `portfolio_construction_mode`

## Çıktılar

Orkestratör aşağıdaki çıktıları üretir:

- `outputs/daily_run/daily_run_summary.md`
- `outputs/daily_run/daily_run_summary.json`
- `outputs/daily_run/run_history.csv` (append)

### Run summary içeriği

Her adım için:

- enabled mi?
- `SUCCESS / FAILED / SKIPPED`
- elapsed_ms
- exit_code (varsa)
- stdout/stderr tail (hata varsa)
- error mesajı (varsa)
- bilinen output path’leri (örnek: daily_signals.csv, monitor report path)

Genel:

- run timestamp (UTC)
- overall_status
- config snapshot

## Hata Yönetimi (fail_fast)

- `fail_fast=False`:
  - Bir adım fail olsa bile diğer adımlar denenir.
  - Bağımlılık kaynaklı sorunlar raporda açıkça görünür.
- `fail_fast=True`:
  - İlk FAIL anında orkestrasyon durur ve run summary yine üretilir.

## CLI Kullanımı

### Varsayılan günlük akış

Hiç flag vermezsen:

- signal_generation + paper_trading + monitoring çalışır
- data_update ve strategy_promotion kapalıdır

```bash
python -m src.daily_run_orchestrator
```

### Veri update dahil

```bash
python -m src.daily_run_orchestrator --run-data-update
```

### Signal quality + portfolio construction ile

```bash
python -m src.daily_run_orchestrator ^
  --use-signal-quality-filter --min-quality-score 0.6 ^
  --use-portfolio-construction --portfolio-construction-mode score_weighted
```

### Strategy promotion da çalıştır

```bash
python -m src.daily_run_orchestrator --run-strategy-promotion --run-paper-trading --run-monitoring
```

## Limitasyonlar (v1)

- Monitoring adımı v1’de “rapor üret” yerine “paper_trading sonunda üretilen raporları doğrula” yapar.
  (Çünkü paper_trading_pipeline zaten monitoring’i otomatik çağırıyor.)
- Adımlar `python -m ...` ile çağrılır; bu, bağımlılık eksiklerini (örn. pandas) gizlemez,
  adımın FAIL olarak rapora düşmesini sağlar.

