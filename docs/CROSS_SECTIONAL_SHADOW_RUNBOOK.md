# CROSS_SECTIONAL_SHADOW_RUNBOOK

## 1. Purpose

Bu akış **shadow-only research tracking** içindir.

- NO_ORDERS
- NO_BROKER
- NO_EXECUTION_SIMULATOR
- NO_LIVE_GATE_IMPACT

Bu akış üretim sinyal/risk/execution karar hattına yetki vermez.

## 2. How To Run

Komut:

`venv\Scripts\python.exe -m src.shadow.cross_sectional_shadow_runner --config configs/cross_sectional_shadow.yaml`

## 3. Expected Outputs

Runner sonrası `outputs/shadow/cross_sectional/` altında aşağıdaki dosyalar beklenir:

- `latest_candidates.csv`
- `weekly_rebalance_plan.csv`
- `shadow_positions.csv`
- `shadow_equity.csv`
- `shadow_rebalance_log.csv`
- `benchmark_comparison.json`
- `shadow_report.md`
- `run_metadata.json`

## 4. Daily/Weekly Checklist

### Günlük (veya her iş günü)

Her iş günü **bir kez** çalıştır:

`venv\Scripts\python.exe -m src.shadow.cross_sectional_shadow_runner --config configs/cross_sectional_shadow.yaml`

Her run’dan sonra **hızlı kontrol (≈1 dk)**:

| Ne | Nerede | Ne bakılır |
|----|--------|------------|
| Özet rapor | `shadow_report.md` | `status: SUCCESS` (terminal çıktısı ile uyumlu) |
| Overlay | `shadow_report.md` veya `run_metadata.json` | `overlay_active`: True/False not et |
| Aksiyon | `shadow_rebalance_log.csv` **son satır** veya rapor | `action` değeri (aşağıdaki tablo) |
| Meta | `run_metadata.json` | `signal_date` beklenen son veri gününe yakın mı? |
| Equity | `shadow_equity.csv` | **Son satır** eklendi mi, `date` güncel mi? |
| Benchmark | `benchmark_comparison.json` | `excess_cagr` / `excess_total_return` çok uç sapma yapmış mı? (baseline’a göre) |

`shadow_rebalance_log.csv` içindeki `action` değerleri (üretim kodu ile uyumlu):

- `NO_REBALANCE_DAY` — haftalık rebalance günü değil; mevcut shadow pozisyon korunur.
- `APPLY_REBALANCE` — rebalance günü, overlay kapalı; hedefe eşit ağırlık rebalance (operasyonel olarak “hedefe git” anlamında; bazı dokümanlarda REBALANCE_TO_TARGETS denilebilir).
- `HOLD_EXISTING_ONLY` — rebalance günü ama overlay aktif; yeni alım yok, mevcut pozisyon korunur.
- `PENDING_SHADOW_REBALANCE` — bir sonraki gün `open` eksik vb.; gecikmeli uygulama (bkz. shadow runner).
- `NO_CANDIDATE` — o gün için uygun aday yok.

### Haftalık (rebalance günü geldiğinde)

- `weekly_rebalance_plan.csv`: gerçekten rebalance üretiyor mu? (`SELECT_NEW_BUYS` / `HOLD_EXISTING_ONLY` / `NO_REBALANCE_DAY` ile tutarlı mı?)
- **Overlay aktifse:** `HOLD_EXISTING_ONLY` görüyor musun?
- **Overlay değilse:** `latest_candidates.csv` ile plan tutarlı mı? Adaylarda aşırı zıplama var mı?

### Basit operasyon log’u (önerilir)

Kısa bir dosya yeterli; örnek sütunlar:

`date | equity | benchmark | excess | overlay | action`

- `equity`: `shadow_equity.csv` son satırdaki `equity` (veya normalize edilmiş değer).
- `benchmark` / `excess`: `benchmark_comparison.json` içinden özet (ör. `benchmark_total_return`, `excess_total_return`) veya günlük fark için son iki equity satırından türetilebilir.
- `overlay`: `True` / `False` (`run_metadata.json` veya son log satırı).
- `action`: `shadow_rebalance_log.csv` son satır `action`.

Excel, Notion veya düz metin/CSV kabul.

### Incident — durup bak (runbook §8 ile uyumlu)

Aşağıdakilerden biri olursa çalışmayı durdurup incele:

- Runner başarısız (`status` ≠ SUCCESS)
- Veri “stale” veya benchmark eksik
- `shadow_equity.csv` güncellenmiyor (son `date` ilerlemiyor)
- Adaylar anormal değişiyor (haftalık kontekste)
- `order*` / `execution*` / `live_gate*` dosyası shadow output altında oluşuyor

### Yapmaman gerekenler

- Yeni filtre veya parametre eklemek (shadow gözlem döneminde)
- Stratejiyi “ince ayar” yapmak
- Production veya paper entegrasyonuna geçmek

### Genel kontrol listesi (her run)

1. Runner `status` değeri `SUCCESS` mı?
2. `latest signal_date` güncel mi?
3. `overlay_active` durumu beklenen rejimle uyumlu mu?
4. `shadow_rebalance_log.csv` son satır `action` anlamlı mı?
5. `selected tickers` listesi dolu ve makul mü?
6. `missing_data_counts` değerlerinde anomali var mı?
7. `shadow_equity.csv` son satırında equity/return alanları tutarlı mı?
8. `benchmark_comparison.json` metrikleri üretildi mi?
9. `order/execution/live_gate` dosyaları oluşmadığı doğrulandı mı?

## 5. Promotion Rules

Aşağıdakiler sağlanmadan promot etmeyin:

- En az 1-3 ay forward shadow veri birikimi.
- SPY karşısında excess performansın pozitif kalması.
- `nasdaq100` varyantında QQQ karşılaştırmasının materyal olarak kötü olmaması.
- Rapor üretiminde stabilite (şema bozulması olmaması).
- Turnover ve drawdown'ın beklenen band içinde kalması.
- Şema/veri drift alarmı olmaması.

## 6. Failure Conditions

Aşağıdakiler failure/inceleme tetikler:

- benchmark veri eksikliği
- stale/eksik market data
- feature NaN artışı
- overlay hesaplama başarısızlığı
- ani turnover sıçraması
- shadow drawdown eşik ihlali
- gözlem penceresinde benchmark altı performans
- herhangi bir `order/execution/live_gate` dosyası oluşması

## 7. Current Status

- SHADOW_PHASE_2_COMPLETE
- NOT_PAPER_READY
- NOT_LIVE_READY

## 8. Incident Escalation

### Incident Trigger Koşulları

Aşağıdaki durumlardan herhangi biri görüldüğünde incident notu aç:

- Runner `status` değeri `SUCCESS` değilse
- Market data stale ise veya benchmark verisi eksikse
- `missing_data_counts` beklenmedik şekilde sıçrarsa
- Overlay hesaplaması başarısız olur veya `null` dönerse
- `shadow_equity.csv` güncellenmezse
- `benchmark_comparison.json` yoksa veya geçersizse
- Shadow output dizini altında herhangi bir `order/execution/live_gate` dosyası oluşursa
- Shadow drawdown gözlem eşiğini aşarsa
- `weekly_rebalance_plan.csv` ile `latest_candidates.csv` tutarsızsa

### Incident Rapor Paketine Eklenecekler

Incident raporuna aşağıdakileri ekle:

- `run_metadata.json`
- `shadow_report.md`
- `benchmark_comparison.json`
- `latest_candidates.csv`
- `weekly_rebalance_plan.csv`
- terminal hata/çıktısı
- (kod değiştiyse) güncel `git diff`

### Escalation Priority

- **P1**
  - Herhangi bir order/execution/broker/live_gate artifact oluşması
- **P2**
  - Runner başarısızlığı, benchmark karşılaştırmasının eksikliği, stale veri, equity güncellenmemesi
- **P3**
  - Beklenmeyen aday değişimi, yüksek turnover, feature NaN artışı, benchmark altı performans

## Test Command

`venv\Scripts\python.exe -m pytest -q tests/test_cross_sectional_shadow_strategy.py tests/test_cross_sectional_shadow_runner.py`
