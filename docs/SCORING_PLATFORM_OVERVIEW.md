# Scoring Platform Overview

**Checkpoint:** `scoring-analytics-v1` (`f896fb9`)  
**Package:** `src/stock_scoring/`  
**Dashboard:** `dashboard/` (Streamlit, read-only)

Bu doküman, repoya yeni gelen biri için **ana ürün yolunu** tanımlar. Trade/Monesy artık otomatik trading bot veya edge arama motoru olarak konumlanmaz; ana ürün **benchmark-aware, explainable, read-only stock scoring research platform**dır.

İlgili kapsam dokümanları:

- [`PRODUCT_DIRECTION.md`](PRODUCT_DIRECTION.md) — ürün pivot gerekçesi
- [`SCORING_PLATFORM_SPEC.md`](SCORING_PLATFORM_SPEC.md) — teknik MVP mimarisi
- [`LEGACY_TRADING_PIPELINE_SCOPE.md`](LEGACY_TRADING_PIPELINE_SCOPE.md) — legacy trading kodunun konumu
- [`SCORING_DASHBOARD_SPEC.md`](SCORING_DASHBOARD_SPEC.md) — dashboard detayları

---

## 1. One-line definition

**Benchmark-aware, explainable, read-only stock scoring research platform.**

Yerel OHLCV ve benchmark verisiyle cross-sectional teknik skor üretir; Candidate / Watchlist / Avoid / Insufficient Data sınıflandırması, açıklamalar ve şeffaflık raporlarını araştırma amaçlı sunar. Emir, broker veya yatırım tavsiyesi üretmez.

---

## 2. What this platform is

| Yetenek | Açıklama |
|---------|----------|
| **Local OHLCV + benchmark context** | `data/market_data/<universe>/` ve `data/market_data/benchmarks/` altındaki CSV’ler; ağ üzerinden otomatik indirme scoring runner’ın parçası değildir |
| **Factor-based cross-sectional scoring** | 5 faktör grubu, evren içi percentile normalizasyon, ağırlıklı `final_score` |
| **Research labels** | Candidate, Watchlist, Avoid, Insufficient Data — kural tabanlı, read-only sınıflandırma |
| **Explainability** | `stock_score_explanations_latest.json`: faktör katkıları, sürücüler, insan okunur gerekçe |
| **Data quality visibility** | Stale veri, eksik faktörler, insufficient ticker listesi |
| **Score history** | `score_history.csv` — run’lar arası append geçmiş |
| **Label change tracking** | `label_changes.csv` — etiket geçişleri ve change_type |
| **Sector breakdown** | `sector_breakdown.csv` — sektör bazlı özet (`data/ticker_categories.csv`) |
| **Forward observation tracking** | Registry + horizon outcomes (5/20/60 gün); gözlem kaydı, performans iddiası değil |
| **Label-level forward observation summary** | `label_forward_summary.csv` — label × horizon completed/pending özetleri |
| **Fundamental coverage** | Opsiyonel `data/fundamentals.csv` enrichment; **skora veya etikete bağlanmaz** |
| **Universe / PIT transparency** | `universe_snapshot.json`, `point_in_time_report.json` — local snapshot, survivorship uyarıları |

**Read-only scope (sabit):** `NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE`

---

## 3. What this platform is not

| Bu platform değildir | Not |
|----------------------|-----|
| **Yatırım tavsiyesi** | Skor ve etiketler araştırma sınıflandırmasıdır |
| **Buy/sell recommender** | Candidate “al”, Avoid “sat” anlamına gelmez |
| **Broker / execution / live / paper trading** | Emir, pozisyon veya gate üretmez |
| **Edge proof** | Backtest-validated alpha veya “kazandıran model” iddiası yok |
| **Tam point-in-time historical index membership** | Varsayılan mod: `LOCAL_SNAPSHOT_ONLY`, `survivorship_risk_status: NOT_CONTROLLED` |
| **Fundamental-driven scoring engine** | Fundamental yalnızca opsiyonel coverage paneli |
| **Otomatik günlük trading orchestrator ürünü** | Scoring runner dashboard’dan tetiklenmez |

**Legacy kod:** Repoda `src/scoring.py`, backtest, execution, paper trading, daily orchestrator ve ilgili testler **duruyor**. Bunlar geçmiş araştırma altyapısıdır; **yeni ana ürün yolu değildir**. Yeni geliştirme `src/stock_scoring/` ve scoring dashboard ile sınırlı kalmalıdır. Ayrıntı: [`LEGACY_TRADING_PIPELINE_SCOPE.md`](LEGACY_TRADING_PIPELINE_SCOPE.md).

**Kök README uyarısı:** Kök [`README.md`](../README.md) hâlâ “opportunity scanner / backtest” anlatımı içerebilir. Scoring platformu için **bu doküman** ve yukarıdaki linkler güncel ürün tanımıdır.

---

## 4. How to run

### Önkoşullar

- Python 3.10+ ve proje `venv`
- Yerel market data: `data/market_data/sp500/*.csv`, `data/market_data/benchmarks/SPY.csv` (config’e göre)
- Ticker listesi: `data/tickers_sp500.txt` (veya config’teki `ticker_file`)

### Scoring export (15 output üretir)

```powershell
cd D:\Projectzz\Trade
venv\Scripts\python.exe -m src.stock_scoring.runner --config configs\stock_scoring.yaml
```

Beklenen: `status: SUCCESS`, `output_files` altında 15 dosya yolu.

### Dashboard (read-only görüntüleme)

Önce export çalıştırılmış olmalı (`outputs/scoring/` dolu).

```powershell
venv\Scripts\python.exe -m streamlit run dashboard/app.py -- --config configs\scoring_dashboard.yaml
```

### Yapılandırma

| Dosya | Rol |
|-------|-----|
| `configs/stock_scoring.yaml` | Evren, benchmark, eşikler, export dosya adları, forward_shadow, fundamental_data, universe_tracking |
| `configs/scoring_dashboard.yaml` | `output_dir` ve opsiyonel dosya path’leri |

### Output dizini

Varsayılan: **`outputs/scoring/`**  
Bu dizin `.gitignore` içindedir; generated output’lar commit edilmez.

---

## 5. Output inventory

Her scoring run’ı aşağıdaki **15 dosyayı** üretir (core + analytics/transparency).

| # | Dosya | Amaç |
|---|--------|------|
| 1 | `stock_scores_latest.csv` | Ana tablo: ticker, `final_score`, rank, label, faktör alt skorları, benchmark flag, veri kalitesi |
| 2 | `stock_score_explanations_latest.json` | Ticker bazlı açıklama: katkılar, sürücüler, gerekçe, uyarılar |
| 3 | `benchmark_context.json` | Benchmark (ör. SPY) momentum, volatilite, context flag’leri |
| 4 | `data_quality_report.json` | Evren boyutu, stale/insufficient ticker’lar, eksik faktör haritası |
| 5 | `model_metadata.json` | Model versiyonu, ağırlıklar, eşikler, label kuralları, PIT/survivorship status |
| 6 | `score_history.csv` | Zaman içinde skor/label geçmişi (append) |
| 7 | `label_changes.csv` | Etiket değişimleri (önceki vs güncel run) |
| 8 | `sector_breakdown.csv` | Sektör bazlı label ve skor özeti |
| 9 | `forward_shadow_registry.csv` | Forward observation kayıt defteri (run anı snapshot) |
| 10 | `forward_shadow_outcomes.csv` | Horizon bazlı forward observation satırları ve status |
| 11 | `label_forward_summary.csv` | Label × horizon observation özeti (yalnızca COMPLETED’da return metrikleri) |
| 12 | `fundamental_snapshot.csv` | Opsiyonel fundamental metrikler (read-only enrichment) |
| 13 | `fundamental_coverage_report.json` | Fundamental input coverage ve eksik alan sayımları |
| 14 | `universe_snapshot.json` | Evren listesi, hash, market data availability, PIT status |
| 15 | `point_in_time_report.json` | Survivorship uyarıları, limitations, recommended next steps |

Dashboard için **zorunlu minimum** (loader): `stock_scores_latest.csv`, `stock_score_explanations_latest.json`, `benchmark_context.json`, `data_quality_report.json`, `model_metadata.json`. Diğer dosyalar opsiyonel; yoksa ilgili panel boş/uyarı gösterir, uygulama kırılmaz.

---

## 6. Dashboard panels

| Panel | Amaç |
|-------|------|
| **Run Summary** | Run tarihi, benchmark, ticker sayısı, read-only scope banner |
| **Label Distribution** | Candidate / Watchlist / Avoid / Insufficient Data dağılımı |
| **Sector Breakdown** | Sektör bazlı özet tablo ve metrikler |
| **Model Metadata** | Faktör ağırlıkları, eşikler, label kuralları, model sürümü |
| **Benchmark Context** | Benchmark metrikleri ve context flag açıklamaları |
| **Data Quality** | Eksik/stale ticker’lar, faktör uyarıları |
| **Stock Scores Table** | Ana skor tablosu; ticker seçimi |
| **Selected Ticker Detail** | Seçili ticker skor kırılımı, faktör katkıları, gerekçe |
| **Score History** | Seçili ticker için skor/label geçmişi |
| **Label Changes** | Seçili ticker için etiket geçişleri |
| **Forward Shadow Tracking** | Registry ve outcome status (pending/completed/missing) |
| **Label Forward Observations** | Label × horizon observation özeti; performans vaadi değil |
| **Fundamental Data** | Coverage, ham metrikler, eksik alanlar (input yoksa uyarı) |
| **Universe / Point-in-Time Status** | Local snapshot, survivorship risk, benchmark availability |

---

## 7. Current limitations

Dürüst sınırlar — platform bunları gizlemez; raporlarda ve UI’da açıkça belirtir.

| Sınırlama | Durum |
|-----------|--------|
| **Local snapshot universe** | Evren, `ticker_file` ∩ yerel CSV ile sınırlıdır (ör. ~70 ticker); tam S&P 500 üyeliği değildir |
| **Survivorship risk** | Varsayılan: `NOT_CONTROLLED`. Tarihsel index membership dataset yoksa sonuçlar survivorship bias içerebilir |
| **Point-in-time correctness** | `LOCAL_SNAPSHOT_ONLY` — tarihsel “o gün kim index’teydi” iddiası yok |
| **Sector mapping** | `ticker_categories.csv` kısmi; birçok ticker `Unknown` sektörde kalabilir |
| **Fundamental data** | Opsiyonel `data/fundamentals.csv`; genelde yok → `MISSING_INPUT_FILE`, coverage 0; skora dahil değil |
| **Forward observations** | Çoğu kayıt `PENDING` (horizon tamamlanana kadar); label summary’de çoğu zaman `NO_COMPLETED_OBSERVATIONS_YET` |
| **Cross-sectional MVP** | Tek gün snapshot percentile; çok faktörlü istatistiksel model veya out-of-sample validasyon yok |
| **Legacy trading code** | Repoda duruyor; yeni ürün yolu değil — karıştırılmamalı |
| **Kök README** | Eski scanner/backtest anlatımı; scoring için bu overview kullanılmalı |

---

## 8. Safety and language policy

### İzin verilen dil (örnekler)

- read-only, research, classification, observation, snapshot
- benchmark context, benchmark-relative, cross-sectional
- Candidate / Watchlist / Avoid / Insufficient Data (etiket adı olarak)
- data quality, coverage, missing data, limitations
- forward observation, pending / completed observations
- survivorship risk, point-in-time status, local snapshot
- transparency report, enrichment (fundamental için)

### Yasak / kaçınılması gereken dil

- buy, sell, recommendation, advise
- undervalued, overvalued, cheap, expensive
- alpha, edge confirmed, outperform, beat the market
- profit, guarantee, performance promise
- best label, winning label
- investment advice, place order, execute trade
- point-in-time correct (tam doğruluk iddiası)

Kod, export ve dashboard metinleri bu politikaya göre yazılmıştır. Yeni panel veya doküman eklerken aynı çizgi korunmalıdır.

---

## 9. Demo flow (≈5 dakika)

Önerilen sunum sırası — önce runner, sonra dashboard:

1. **Overview (30 sn)**  
   Run Summary + read-only banner. “Bu bir araştırma sınıflandırma platformu; emir veya tavsiye yok.”

2. **Scores table (60 sn)**  
   Cross-sectional sıralama; label dağılımına kısa bakış.

3. **Ticker detail (60 sn)**  
   Bir Candidate ve bir Avoid seç; faktör katkıları ve `label_reason` / açıklama farkını göster.

4. **Model metadata (45 sn)**  
   Ağırlıklar, eşikler, label kuralları — kuralların şeffaf olduğunu vurgula.

5. **Data quality (45 sn)**  
   Stale/insufficient ticker ve eksik faktörler — skorların veriye bağlı olduğu.

6. **PIT status (45 sn)**  
   Universe / Point-in-Time panel: local snapshot, survivorship not controlled. “Tam index membership yok.”

7. **Forward observations (45 sn)**  
   Forward Shadow + Label Forward Observations: tracking var, çoğu pending; performans iddiası yok.

*Opsiyonel kısa:* Fundamental panel — “opsiyonel enrichment, skora girmez.”

---

## 10. Suggested V2 roadmap

Ana ürün yönünü koruyarak önerilen sonraki adımlar (trading/execution **eklenmez**):

| Öncelik | Öğe | Gerekçe |
|---------|-----|---------|
| 1 | **Dashboard tabs** | 14 panel tek sayfada; demo ve günlük kullanım için IA |
| 2 | **Run manifest** | Tek JSON’da 15 output + hash + status özeti |
| 3 | **Historical membership model** | `historical_membership_file` + gerçek constituent veri tasarımı |
| 4 | **Better sector taxonomy** | Unknown oranını düşürme |
| 5 | **Explainability consistency** | `human_readable_reason` ↔ `label_reason` uyumu |
| 6 | **Multi-run comparison** | İki `run_date` yan yana: skor delta, label churn |
| 7 | **Product README hizalama** | Kök README’ye scoring platform giriş linki |
| 8 | **Forward observation maturity** | Yeterli tarihsel OHLCV ile COMPLETED örnekleri (iç gözlem, iddia değil) |

### V2’de yapılmaması gerekenler

- Broker, paper, live gate, order execution entegrasyonu  
- Fundamental’ı otomatik skor/label’a bağlama (araştırma tasarımı olmadan)  
- “Alpha confirmed” veya getiri garantisi dili  
- PIT verisi olmadan backtest sunumunu ana ürün gibi konumlandırma  

---

## Quick reference

```text
src/stock_scoring/     # Ana scoring pipeline (yeni ürün)
dashboard/             # Streamlit read-only dashboard
configs/stock_scoring.yaml
configs/scoring_dashboard.yaml
outputs/scoring/       # Generated (gitignored)
data/market_data/      # Local OHLCV (gitignored)
data/fundamentals.csv  # Opsiyonel provider data (genelde gitignored / yok)
```

**Tag zinciri (scoring):** `scoring-mvp-v1` → `dashboard-mvp-v1` → `scoring-history-v1` → `sector-breakdown-v1` → `forward-shadow-v1` → `forward-observations-v1` → `analytics-enrichment-v1` → **`scoring-analytics-v1`**

---

*Son güncelleme: roadmap 1–9 tamamlandıktan sonra (final platform review).*
