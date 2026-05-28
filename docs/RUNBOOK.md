# RUNBOOK — Trade Repo Operasyon Kılavuzu (v1)

## PART 1 — SYSTEM PURPOSE

### Bu repo ne için var?

Bu repository, **ABD hisseleri** üzerinde sistematik bir strateji geliştirme ve değerlendirme platformudur. Bugün itibarıyla hedef:

- research / backtest / robustness çalıştırmak,
- sinyal üretmek (günlük),
- sinyal kalitesi ve portföy seçimi uygulamak (opsiyonel),
- paper trading akışını çalıştırmak,
- risk/drawdown koruması ve monitoring ile günlük operasyonu şeffaf hale getirmek,
- stratejileri objektif kriterlerle paper’a/approve aşamasına “promote” etmek için deterministik rapor üretmek.

### Şu an neyi güvenilir biçimde destekliyor?

- **Market data store**: canonical OHLCV CSV standardı ile lokal store (`data/market_data/...`).
- **Daily updater**: store’u günlük güncelleme (`src.data_pipeline.daily_data_updater`).
- **Data integrity guard**: store’u tazelik/şema/sanity açısından doğrulama (`src.data_pipeline.data_integrity_guard`).
- **Daily signal generation**: günlük sinyal çıktıları (`src.daily_signal_generator`).
- **Signal quality**: quality_score + reject sebepleri (`src.signal_quality_engine`).
- **Portfolio construction (v1)**: kapasite + basit diversifikasyon + tahsis (`src.portfolio_construction_engine`).
- **Risk/drawdown (v1)**: ALLOW/REDUCE/BLOCK kararları (`src.risk_drawdown_engine`).
- **Paper trading pipeline**: günlük state update ve çıktı üretimi (`src.paper_trading_pipeline`).
- **Paper monitoring**: günlük monitor raporu + history (`src.paper_trading_monitor`).
- **Strategy promotion (v1)**: research + paper kanıtıyla lifecycle kararı (`src.strategy_promotion_engine`).
- **Daily orchestration**: adımları sırayla koşturma + run summary (`src.daily_run_orchestrator`).
- **Preflight**: ortam ve hazır olma kontrolleri (pandas vb.) (`src.preflight_check_engine`).

### Bu repo şu an neyi desteklemiyor?

- **Canlı trading** (broker entegrasyonu, gerçek emir, gerçek fill).
- ML tabanlı modelleme / otomatik öğrenme.
- Tam kapsamlı sektör/tema korelasyon azaltma (v1’de sektöre bağlı veri yoksa fallback var).
- Resmi “production” observability (metrics backend, alerting, dashboard).

---

## PART 2 — DAILY OPERATING FLOW (Günlük İşletim Akışı)

### Günlük standart sıralama

1. **Preflight çalıştır**
2. (Opsiyonel) **Data update**
3. **Data integrity guard** (fast scan)
4. **Daily orchestrator** (signal + paper + monitoring; opsiyonel promotion)
5. **Günlük run summary incele**
6. **Paper trading monitor incele**
7. **Risk/drawdown kararlarını kontrol et**
8. (Opsiyonel) **Promotion raporunu incele**

### Önerilen günlük komutlar (PowerShell)

#### A) Preflight

```powershell
python -m src.preflight_check_engine
```

Çıktı:

- `outputs/daily_run/preflight_report.md`
- `outputs/daily_run/preflight_report.json`

#### B) Orkestratör (varsayılan günlük akış)

```powershell
python -m src.daily_run_orchestrator
```

Varsayılan adımlar:

- signal_generation
- paper_trading
- monitoring

Çıktı:

- `outputs/daily_run/daily_run_summary.md`
- `outputs/daily_run/daily_run_summary.json`

#### C) Data update + (opsiyonel) promotion ile günlük akış

```powershell
python -m src.daily_run_orchestrator --run-data-update --run-strategy-promotion
```

#### D) Signal quality + portfolio construction ile sinyal üret

```powershell
python -m src.daily_run_orchestrator `
  --use-signal-quality-filter --min-quality-score 0.6 `
  --use-portfolio-construction --portfolio-construction-mode score_weighted
```

> Not: Bu adımlar `pandas` gerektirir. Preflight bunu önceden yakalar.

---

## PART 3 — WEEKLY / PERIODIC FLOW (Haftalık / Periyodik Akış)

### Haftalık yapılacaklar

1. **Full data integrity scan**

```powershell
python -m src.data_pipeline.data_integrity_guard --universe nasdaq100 --full-scan --output-dir outputs/daily_run
```

2. **Edge Discovery / Ranking güncelle**
   - V1’de `scenario_runs_summary.csv` üzerinden skor üretilebiliyor.
   - Eğer `edge_ranking.csv` üretecek akış eklenecekse haftalık rutine dahil edin.

3. **Strategy promotion review**

```powershell
python -m src.strategy_promotion_engine --paper-state-dir outputs/paper_trading_pipeline
```

4. **Monitoring history trend analizi**
   - `outputs/paper_trading_pipeline/monitor_history.csv` üzerinden:
     - sinyal aktivitesi,
     - win rate,
     - drawdown,
     - risk decision trendlerini gözden geçirin.

---

## PART 4 — KEY OUTPUT FILES (Önemli Çıktılar)

### Orkestrasyon

- `outputs/daily_run/daily_run_summary.md`
  - Hangi adımlar çalıştı, hangisi patladı, stderr tail.
- `outputs/daily_run/daily_run_summary.json`
  - Programatik tüketim için aynı bilgi.
- `outputs/daily_run/run_history.csv`
  - Günlük koşuların minimal tarihi.

### Preflight

- `outputs/daily_run/preflight_report.md`
  - NOT_READY ise **önce burayı düzelt**.
- `outputs/daily_run/preflight_report.json`
- `outputs/daily_run/preflight_history.csv`

### Data integrity guard

- `outputs/daily_run/data_integrity_report.md`
  - `HEALTHY / WARNING / BROKEN`
- `outputs/daily_run/data_integrity_report.json`
- `outputs/daily_run/data_integrity_summary.csv`

### Daily signals

- `outputs/daily_signals.csv`
  - Günlük sinyaller ve quality/portfolio alanları (aktifse).
- `outputs/reports/daily_signal_report.md`
  - İnsan okunur günlük rapor.
- `outputs/daily_signals.json`

### Paper trading

State dizini (varsayılan): `outputs/paper_trading_pipeline/`

- `signals_today.csv`
  - O gün seçilen (ve risk sonrası engellenmemiş) girişler.
- `portfolio_state.csv`
  - Açık pozisyonların state’i.
- `paper_equity_tracker.csv`
  - portfolio_value vs spy_value.
- `daily_monitor_report.md`
  - Günlük monitoring raporu.
- `daily_monitor_report.json`
- `monitor_history.csv`

### Strategy promotion

- `outputs/experiments/strategy_promotion_report.md`
- `outputs/experiments/strategy_promotion_summary.csv`
- `outputs/experiments/strategy_promotion_report.json`

---

## PART 5 — FAILURE HANDLING (Arıza Yönetimi)

### 1) Preflight = NOT_READY

- **Belirti**: `preflight_report.md` içinde FAIL’ler.
- **Muhtemel neden**: Eksik paket (örn. pandas), eksik ticker file, eksik benchmarks.
- **Aksiyon**:
  - FAIL satırındaki `suggested_fix`’i uygula.
  - Yeniden `python -m src.preflight_check_engine`.
- **Paper trading durumu**: Preflight NOT_READY iken **paper trading çalıştırma**.

### 2) Data integrity = BROKEN

- **Belirti**: `data_integrity_report.md` overall = BROKEN.
- **Muhtemel neden**: Boş CSV, eksik kolon, duplicate tarih, High<Low, stale data.
- **Aksiyon**:
  - Önce raporda listelenen dosyaları düzelt:
    - `python -m src.data_pipeline.daily_data_updater --ticker-file ... --universe ...`
  - Çok bozuk dosyaları silip yeniden üretmek gerekebilir (manuel).
- **Paper trading durumu**: BROKEN iken **dur** (NO-GO).

### 3) Signal generation failed

- **Belirti**: `daily_run_summary.md` içinde signal_generation FAIL.
- **Muhtemel neden**:
  - pandas yok,
  - store boş/eksik,
  - benchmark eksik,
  - ticker file yanlış.
- **Aksiyon**:
  - Preflight + data integrity raporlarını kontrol et.
  - Modül stderr tail’e bak.

### 4) Paper trading failed

- **Belirti**: paper_trading FAIL.
- **Muhtemel neden**:
  - pandas yok,
  - bozuk state dosyası (CSV formatı),
  - data store/benchmark sıkıntısı,
  - rejim serisi üretimi sorunu.
- **Aksiyon**:
  - `outputs/paper_trading_pipeline/` altındaki son dosyaları kontrol et.
  - Preflight + integrity raporlarını kontrol et.

### 5) Risk engine sürekli BLOCK

- **Belirti**: monitor raporunda `risk_decision=BLOCK` günlerce tekrar ediyor.
- **Muhtemel neden**:
  - Drawdown limiti aşılmış,
  - loss streak çok yüksek,
  - paper performans bozulmuş.
- **Aksiyon**:
  - Paper equity curve ve trade_history üzerinden kötü dönemi analiz et.
  - Eşiklerin yanlış set edilmediğini doğrula.
  - “BLOCK” normal olabilir; ama **incelemeden** tekrar enable etme.

### 6) Stale benchmark

- **Belirti**: integrity guard freshness FAIL/WARN.
- **Aksiyon**:
  - `daily_data_updater` çalıştır.
  - internet/yfinance erişimi veya saat/tarih sorunlarını kontrol et.

### 7) pandas eksik

- **Belirti**: ModuleNotFoundError: pandas.
- **Aksiyon**:
  - aktif venv’de: `pip install pandas`
  - sonra preflight tekrar.

---

## PART 6 — DECISION INTERPRETATION GUIDE

### Signal quality

- `quality_score`: 0–1
- `quality_bucket`: HIGH / MEDIUM / LOW
- `reject_flag`: kalite filtresi aktifse, sinyalin elendiğini gösterir

### Portfolio construction

- `allocation_score`: aday sıralama skoru
- `portfolio_rank`: sıralama
- `selected_flag`: kapasite/diversifikasyon sonrası seçildi mi?
- `target_weight`, `target_capital`: hedef tahsis
- `selection_reason`: seçildi / kapasite doldu / sektör limiti vb.

### Risk / drawdown

Kararlar:

- `ALLOW`: normal, risk_scale_factor=1.0
- `REDUCE`: daha az giriş / daha küçük risk (v1’de allowed_new_positions ile kısma)
- `BLOCK`: yeni giriş yok (NO-GO)

### Strategy promotion

Stages:

- `REJECT`: research/paper zayıf
- `HOLD`: kanıt yetersiz
- `CANDIDATE`: research iyi, paper kanıtı yok/az
- `PROMOTE_TO_PAPER`: paper’a çıkmaya uygun
- `KEEP_IN_PAPER`: paper’da kanıt topla
- `APPROVED`: research + paper + operasyonel eşiği geçti
- `DEMOTE`: (v1 altyapı) performans bozulduysa geri çek

---

## PART 7 — MINIMUM GO / NO-GO RULES (v1)

### GO (Paper trading çalıştırılabilir)

- Preflight overall: **READY** veya **READY_WITH_WARNINGS**
  - (WARN’ler bilinçli kabul edilmiş olmalı)
- Data integrity overall: **HEALTHY** veya kontrollü **WARNING**
  - WARNING varsa rapordaki uyarılar **anlaşıldı ve kabul edildi** olmalı
- Benchmarks fresh (integrity freshness OK)
- Orchestrator run summary: önceki run’da kritik FAIL yok
- Monitoring raporu üretilebiliyor

### NO-GO (Dur)

- Preflight: **NOT_READY**
- Data integrity: **BROKEN**
- Risk motoru: tekrar eden **BLOCK** ve sebebi incelenmemiş
- Store boş / benchmark eksik

---

## PART 8 — STRATEGY LIFECYCLE GOVERNANCE

### Research → Candidate

Gerekli minimumlar (v1 örnek eşikler):

- edge_score yeterli
- risk/stability/walk-forward skorları belirli eşiklerin üstünde
- trade sayısı yeterli
- drawdown aşırı derin değil

Çıktı: `CANDIDATE` veya `PROMOTE_TO_PAPER`

### Candidate → Paper

- `PROMOTE_TO_PAPER` olanlar paper trading’e alınır.
- Paper’da minimum süre/işlem sayısı toplanır (`min_paper_trades`).

### Paper → Approved

- Paper win rate, avg return, drawdown eşiklerini geçmeli
- Monitoring gün sayısı yeterli olmalı
- Risk motoru sürekli BLOCK’a düşmemeli

Çıktı: `APPROVED`

---

## PART 9 — LIMITATIONS OF THE CURRENT SYSTEM

- Live trading yok.
- Promotion v1 tamamen eşik/tabanlıdır; bazı skorlar proxy olabilir.
- Monitoring v1 sinyal hunisini tam “raw→quality rejected” kırılımıyla göremez (raw sayımı sınırlı).
- Data integrity guard v1 tatil takvimi bilmez; staleness toleransı bu yüzden konservatiftir.

---

## PART 10 — RECOMMENDED NEXT STEPS

1. **Pandas/bağımlılık yönetimi**
   - Tek bir `requirements.txt` veya benzeri ile ortamı standardize edin.
2. **Deney protokolü ve kontrollü iterasyon**
   - Yeni deneylere başlamadan önce `docs/EXPERIMENT_PROTOCOL.md` dokümanını takip edin.
2. **Monitoring hunisini tamlamak**
   - raw sinyal sayısını ve kalite/portfolio/risk eleme sayımlarını tek kaynaktan üretmek.
3. **Risk engine state history**
   - risk kararlarını her gün `risk_state_history.csv`’ye yazıp cooldown’u tarih bazlı çalıştırmak.
4. **Edge ranking üretimini standartlaştırmak**
   - `edge_ranking.csv` üretimini orchestrator’ın opsiyonel adımı yapmak.
5. **Sektör/tema metadata**
   - Diversifikasyon kurallarını gerçek sektör verisiyle güçlendirmek.

