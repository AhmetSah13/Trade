# Daily Pipeline Runner

## Amaç

`daily_pipeline_runner.py`, Canonical Strategy v2 için **tüm günlük kağıt işlem hattını tek komutla** çalıştırır:

1. Günlük sinyal üretimi (`daily_signal_generator`)
2. Paper trading state güncellemesi (`paper_trading_tracker`)
3. Risk değerlendirmesi (`risk_engine`)
4. Execution simülasyonu (`execution_simulator`)
5. Günlük operasyonel özet ve rapor (`daily_pipeline_summary.csv` + `daily_pipeline_report.md`)

Bu modül **sadece kağıt / simüle işlem** içindir; gerçek broker entegrasyonu yoktur.

## Akış Sırası

Seçilen değerlendirme tarihi (örn. `--as-of-date 2026-03-15`) için:

1. **Signal step**
   - Canonical v2 stratejisi ile günlük sinyalleri üretir.
   - Sinyallerden bir CSV yazılır ve `outputs/paper_trading/latest_signals.csv` güncellenir.

2. **Paper trading step**
   - Backtest motorundan türetilen trade listesine göre:
     - `open_positions.csv`
     - `trade_history.csv`
     - `daily_portfolio_snapshot.csv`
     - `latest_actions.csv`
   - dosyalarını günceller.

3. **Risk step**
   - `latest_signals.csv` ve `open_positions.csv` üzerinden:
     - Her sinyal için `APPROVE` / `REJECT` kararı üretir.
     - `latest_risk_checks.csv` ve `risk_engine_report.md` dosyalarını yazar.

4. **Execution simulation step**
   - Risk tarafından **APPROVE** edilen sinyaller için:
     - Bir sonraki işlem gününde `MARKET_ON_NEXT_OPEN` varsayımıyla emir ve dolum simülasyonu yapar.
     - `order_log.csv`, `execution_log.csv` ve `execution_simulator_report.md` dosyalarını yazar.

5. **Daily pipeline summary**
   - Yukarıdaki tüm adımların çıktılarından tek satırlık bir özet üretir:
     - `outputs/paper_trading/daily_pipeline_summary.csv`
     - `outputs/paper_trading/reports/daily_pipeline_report.md`

## Çıktılar

### 1) daily_pipeline_summary.csv

Her çalıştırmada (effective date için) bir satır eklenir. Önemli alanlar:

- `effective_date`
- `requested_date`
- `total_signals`
- `approved_signal_count`
- `rejected_signal_count`
- `simulated_orders_count`
- `simulated_fills_count`
- `simulated_failed_count`
- `open_positions_after`
- `total_closed_trades`

### 2) daily_pipeline_report.md

Rapor bölümleri:

1. **Context** — strateji sürümü, requested date, effective date, state dir
2. **Signal Generation Summary** — toplam sinyal ve varsa top sinyaller
3. **Paper Trading State Update** — açık pozisyonlar, gün içi açılan/kapananlar, toplam kapanan trade sayısı
4. **Risk Evaluation Summary** — onaylanan/reddedilen sayıları ve reason breakdown
5. **Execution Simulation Summary** — simüle emir sayısı, FILLED / FAILED/SKIPPED sayıları, kısa execution tablosu
6. **Daily Operational Summary** — günün operasyonel özeti
7. **Key File References** — kritik CSV dosyalarına doğrudan referanslar

## CLI Kullanımı

Temel komut:

```powershell
python -m src.daily_pipeline_runner
```

Tarihle birlikte:

```powershell
python -m src.daily_pipeline_runner --as-of-date 2026-03-15
```

Tam örnek:

```powershell
python -m src.daily_pipeline_runner ^
  --as-of-date 2026-03-15 ^
  --state-dir outputs/paper_trading ^
  --ticker-file data/tickers_nasdaq100.txt ^
  --period 5y
```

## Notlar ve Sınırlamalar

- Tüm akış **günlük bar** seviyesinde çalışır; intraday simülasyon yoktur.
- Execution adımı, `execution_simulator.py` dokümantasyonunda belirtilen varsayımları kullanır (MARKET_ON_NEXT_OPEN, Open/Close fallback, komisyonsuz).
- `reset-state` parametresi, paper trading state dosyalarını (open/closed, snapshot, latest_signals, latest_actions) temizleyerek sıfırdan yeniden inşa etmeye izin verir.

