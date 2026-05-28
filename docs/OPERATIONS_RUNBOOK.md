## Quick Start (Özet Akış)

1. **Pipeline çalıştır**  
   ```bash
   cd "D:\Projectzz\Trade"
   python -m src.daily_pipeline_runner --state-dir "outputs\paper_trading_pipeline" --period "5y"
   ```

2. **Live readiness check çalıştır**  
   ```bash
   cd "D:\Projectzz\Trade"
   python scripts\live_readiness_check.py --reports-dir "reports" --state-dir "outputs\paper_trading_pipeline"
   ```

3. **`reports/live_readiness_report.json` veya `.md` raporunu oku**, sonucu yorumla:  
   - READY  
   - PARTIALLY_READY  
   - NOT_READY

4. **Karar ver**  
   - READY → pipeline sonuçlarını ayrıntılı incele, manuel onaydan sonra devam edilebilir.  
   - PARTIALLY_READY → düşük riskli/gözlem modunda değerlendir, mutlaka manuel inceleme yap.  
   - NOT_READY → canlıya alma / otomatik emir üretme, sorun giderilmeden yapılmaz.

---

## 1. Amaç ve kapsam

- **Amaç**: Bu runbook, günlük pipeline çalıştırmasını ve sonrasındaki temel kontrolleri standartlaştırmak için hazırlanmıştır.  
- **Kapsam**:
  - `src.daily_pipeline_runner` üzerinden çalışan **günlük trading pipeline**.
  - Aşağıdaki modüllerin ürettiği artefaktların operasyonel kontrolü:
    - `unified_decision_engine` (global + pozisyon kararı)
    - `execution_simulator` (execution_log)
    - `outcome_engine` (signal_outcomes)
    - `monitoring_snapshot` ve live readiness check katmanı
- **Kapsamaz**:
  - Yeni strateji/alpha geliştirme
  - Parametre tuning, kod değişikliği, refactor
  - Gerçek para ile emir gönderme onayı (son karar operatördedir)

## 2. Ön koşullar

- **Proje taşındıysa (C: → D: veya klasör yeniden adlandı)**  
  - Sanal ortam taşınmaz; yeniden oluşturun:  
    `powershell -ExecutionPolicy Bypass -File .\scripts\recreate_venv.ps1`  
  - Ardından doğrulayın:  
    `python -m src.preflight_check_engine`  
  - `preflight_report.md` içinde `relocation` kategorisi PASS olmalı.  
  - Task Scheduler görevi `task_scheduler_setup.xml` içindeki `D:\Projectzz\Trade` yoluna işaret etmeli (güncel değilse görevi yeniden içe aktarın).

- **Doğru repo root**  
  - Tüm komutlar şu dizinden çalıştırılmalıdır:  
    `D:\Projectzz\Trade`

- **Python environment**  
  - Proje için tanımlı virtualenv/conda environment aktif olmalı.  
  - `pip install -r requirements.txt -r requirements-dev.txt` daha önce tamamlanmış olmalı.

- **Aktif config beklentisi**  
  - Ana config: `configs/baseline.yaml`  
  - Live readiness raporunda da **“expected_active_config_path”** olarak bu yol referans alınır.

- **Gerekli klasörler / write izinleri**
  - `reports/`
  - `outputs/`
  - Örnek state-dir: `outputs/paper_trading_pipeline/`  
  - Kullanıcı hesabının bu dizinlere yazma izni olmalı.

- **Kritik artefakt yolları (özet)**
  - Repo `reports/`:
    - `reports/unified_decision.json`
    - `reports/unified_position_decisions.csv`
    - `reports/monitoring_snapshot.json`
    - `reports/outcome_engine_summary.json`
    - `reports/adaptive_expand_state.json`
    - `reports/live_readiness_report.json` / `reports/live_readiness_report.md`
  - State-dir (örn. `outputs/paper_trading_pipeline`):
    - `latest_signals.csv`
    - `latest_risk_checks.csv`
    - `execution_log.csv`
    - `order_log.csv`
    - `signal_outcomes.csv`

## 3. Günlük çalıştırma komutları

- **Golden path** (tarih belirtmeden, uzun dönem simülasyon):
  ```bash
  cd "D:\Projectzz\Trade"
  python -m src.daily_pipeline_runner --state-dir "outputs\paper_trading_pipeline" --period "5y"
  ```

- **Belirli bir gün için çalıştırma** (örnek as_of_date ile):
  ```bash
  cd "D:\Projectzz\Trade"
  python -m src.daily_pipeline_runner --state-dir "outputs\paper_trading_pipeline" --period "5y" --as-of-date "2026-03-29"
  ```

- **Live readiness check** (pipeline sonrası):
  ```bash
  cd "D:\Projectzz\Trade"
  python scripts\live_readiness_check.py --reports-dir "reports" --state-dir "outputs\paper_trading_pipeline"
  ```

- **Dynamic / adaptive expand validation** (isteğe bağlı ek analiz):
  ```bash
  cd "D:\Projectzz\Trade"
  python scripts\dynamic_expand_validation.py --reports-dir "reports" --state-dir "outputs\paper_trading_pipeline"
  ```

## 4. Run sonrası kontrol edilecek temel dosyalar

### Repo `reports/`

- **`unified_decision.json`**
  - **Neyi gösterir**: Global unified karar (BLOCK/REDUCE/ALLOW), global multiplier ve pozisyon özeti.
  - **Hızlı bakış alanları**: `final.status`, `final.capital_multiplier`, `summary.requested_positions`, `summary.allowed_positions`.

- **`unified_position_decisions.csv`**
  - **Neyi gösterir**: Her ticker için unified pozisyon kararı (`status`: ALLOW/REDUCE/REJECT), `capital_multiplier`, `final_capital`, `signal_quality_band`, adaptive/dynamic alanlar.
  - **Hızlı bakış alanları**: `status`, `final_capital`, `signal_quality_band`, `reasons`.

- **`monitoring_snapshot.json`**
  - **Neyi gösterir**: Tek JSON içinde sinyal sayıları, tier dağılımı, execution özeti, risk/adaptive/strateji özeti, uyarılar.
  - **Hızlı bakış alanları**:  
    - `execution_summary.selected_position_count`  
    - `execution_summary.pipeline_approved_signal_count`  
    - `risk_summary.throttle_multiplier`  
    - `warnings` listesi

- **`outcome_engine_summary.json`**
  - **Neyi gösterir**: `signal_outcomes.csv` için toplu outcome metrikleri.
  - **Hızlı bakış alanları**:  
    - `total_rows`  
    - `realized_count`, `pending_count`, `failed_count`, `no_execution_count`  
    - `avg_realized_return`

- **`adaptive_expand_state.json`**
  - **Neyi gösterir**: Adaptive expand base multiplier durumu (`adaptive_state`, `chosen_base_multiplier`, `previous_base_multiplier`, performans özeti).
  - **Hızlı bakış alanları**: `adaptive_state`, `chosen_base_multiplier`, `trade_count`, `avg_return`, `win_rate`.

- **`live_readiness_report.json` / `live_readiness_report.md`**
  - **Neyi gösterir**: Tüm sistem için READY / PARTIALLY_READY / NOT_READY kararı ve alt başlıklara göre PASS/WARN/FAIL kontrolleri.
  - **Hızlı bakış alanları**:  
    - `overall_status`  
    - `blocking_issues`  
    - `recommended_actions`

### State-dir (örn. `outputs/paper_trading_pipeline`)

- **`latest_signals.csv`**
  - **Neyi gösterir**: Güncel sinyaller, band, tier, temel özellikler.
  - **Hızlı bakış alanları**: `ticker`, `signal_date`, `signal_quality_band`, `tier`.

- **`latest_risk_checks.csv`**
  - **Neyi gösterir**: Risk engine admission kararları (APPROVE/REJECT vb.).
  - **Hızlı bakış alanları**: `ticker`, `status`, varsa `reject_reason` benzeri kolonlar.

- **`execution_log.csv`**
  - **Neyi gösterir**: Simüle edilmiş execution kayıtları (emir/filled/failed).
  - **Hızlı bakış alanları**: `execution_status`, `execution_date`/`actual_execution_date`, `ticker`.

- **`order_log.csv`**
  - **Neyi gösterir**: Emir logu (isteğe bağlı), execution öncesi katman.
  - **Hızlı bakış alanları**: `ticker`, `side`, `qty`, `status`.

- **`signal_outcomes.csv`**
  - **Neyi gösterir**: Her sinyal için execution + outcome birleşik tablosu (execution_status, outcome_status, realized_return, forward_returns, mfe/mae, capital_multiplier, final_capital vb.).
  - **Hızlı bakış alanları**: `outcome_status`, `realized_return`, `signal_quality_band`, `execution_status`.

## 5. Live readiness report nasıl yorumlanır?

- **READY**
  - Kritik tüm kontroller **PASS**, önemli WARN/FAIL yok.
  - Execution, outcome, monitoring ve unified katmanları beklenen şekilde çalışıyor görünüyor.
  - **Aksiyon**: Yine de operatör, monitoring/unified/outcome artefaktlarını gözle kontrol eder; manuel onay sonrası ancak canlı ortama geçmeyi düşünebilir.

- **PARTIALLY_READY**
  - Kritik FAIL yok; ancak bazı WARN veya FAIL (kritik olmayan) kontroller var.
  - Örnek: adaptive sürekli `no_data`, expand outcome coverage düşük, duplicate şüphesi, config dizinleri karışık vb.
  - **Aksiyon**: Sadece **gözlem / paper trading** modu için kabul edilebilir. Canlıya geçmeden önce WARN/FAIL maddeleri tek tek incelenmeli, gerekiyorsa run tekrarlanmalı.

- **NOT_READY**
  - En az bir kritik FAIL var (ör. execution_log yok, signal_outcomes yok, monitoring_snapshot yok, outcome_total_rows == 0, kritik stale dosya vb.).
  - **Aksiyon**:  
    - Canlıya geçme / gerçek para ile emir gönderme **KESİNLİKLE yapılmaz**.  
    - Önce blocking_issues listesi üzerinden sorunlar giderilir, pipeline yeniden çalıştırılır, readiness tekrar alınır.

## 6. Operasyonel karar ağacı

Basit karar ağacı:

- **Adım 1**: Pipeline çalıştır → artefaktlar üretildi mi?
  - Hayır → Hata loglarına bak, sorun giderilmeden devam etme.
  - Evet → Adım 2’ye geç.

- **Adım 2**: Live readiness report (`overall_status`) nedir?
  - **READY** → Adım 3.
  - **PARTIALLY_READY** → Adım 4.
  - **NOT_READY** → Adım 5.

- **Adım 3**: READY
  - Monitoring snapshot, unified ve outcome artefaktlarını **elle incele**.
  - Büyük anormalliğe rastlanmazsa, manuel onay ile **düşük riskli canlı geçiş** düşünülebilir.

- **Adım 4**: PARTIALLY_READY
  - `blocking_issues` boş olmalı, ancak `recommended_actions` ve WARN’lar tek tek ele alınmalı.
  - Tipik aksiyon: sadece **paper trading / gözlem modu**, canlı emir yok.

- **Adım 5**: NOT_READY
  - Blocking issue’lar çözülmeden **canlı geçiş yapılmaz**.
  - Sorun giderme bölümüne göre aksiyon al, ardından pipeline + readiness tekrar çalıştır.

## 7. En kritik alarm sinyalleri

- **execution_log yok veya boş** → Execution katmanı çalışmamış; sistem run’ı geçersiz sayılmalı.
- **signal_outcomes yok veya outcome_total_rows == 0** → Outcome_engine çalışmamış veya veri üretmemiş; adaptive/validation için temel veri yok.
- **monitoring_snapshot yok** → İzleme/observability katmanı yok; riskli durum.
- **unified sürekli BLOCK** (history’de çok yüksek BLOCK oranı) → Sistem pratikte hiç trade üretmiyor; konfigürasyon veya guardrail/failsafe’ler aşırı sıkı olabilir.
- **adaptive sürekli no_data** → Outcome/veri hattı adaptif katmanı beslemiyor; öğrenme pasif.
- **Stale trading_control / phase_decision / signal_quality report** → Karar alınan koşullarla kullanılan state uyuşmuyor olabilir.

Bu sinyaller live readiness raporunda genellikle **FAIL** (kritik) veya **yoğun WARN** olarak görünür.

## 8. Sorun giderme (troubleshooting)

- **Unified artefakt çıkmıyorsa (`unified_decision.json`, `unified_position_decisions.csv`)**
  - `configs/baseline.yaml` içinde `use_unified_decision_engine: true` olduğundan emin ol.
  - `daily_pipeline_runner` loglarını ve `reports/` dizinini kontrol et; step 5’e kadar gelmiş mi?

- **`signal_quality_band` görünmüyorsa / tüm satırlar core ise**
  - `configs/baseline.yaml` altında `signal_quality_bands.enabled: true` olduğundan emin ol.
  - `outputs/.../latest_signals.csv` içinde `signal_quality_band` ve `signal_band_multiplier` kolonlarını kontrol et.

- **Expand hep 0 ise**
  - `unified_position_decisions.csv` içinde `signal_quality_band == "expand"` satır sayısına bak.
  - `dynamic_expand` ve `adaptive_expand` konfiglerini gözden geçir; global BLOCK/REDUCE oranlarına bak.

- **`outcome_total_rows == 0` veya outcome yoksa**
  - `state_dir/execution_log.csv` var mı?
  - `outcome_engine` entegrasyonu için `daily_pipeline_runner` sonundaki outcome adımında hata/log var mı?

- **Readiness NOT_READY ise**
  - `reports/live_readiness_report.json` içindeki `blocking_issues` listesini sırayla incele.
  - Her bir FAIL için ilgili artefaktı/konfigi kontrol ederek sorunu gider; gerekirse aynı günü tekrar çalıştır.

- **Stale file uyarısı varsa**
  - İlgili dosyanın path’ine git (`outputs/...` altında).  
  - Tarih/saat bilgisini kontrol et; pipeline’ı tekrar çalıştırıp state’i güncelle.

## 9. Operatör onay checklist’i

### Run öncesi

- **Config doğru mu?**
  - `configs/baseline.yaml` güncel ve istenen profile uygun mu?

- **State-dir doğru mu?**
  - Kullanılacak `--state-dir` dizini doğru mu, başka run’larla karışmıyor mu?

- **Stale artefakt var mı?**
  - Eski/yanlış tarihli kritik dosyalar (özellikle `outputs/paper_trading/state/` altı) var mı?

### Run sonrası

- **Readiness sonucu alındı mı?**
  - `live_readiness_check.py` başarıyla çalıştı mı?
  - `reports/live_readiness_report.json` üretildi mi?

- **Monitoring snapshot üretildi mi?**
  - `reports/monitoring_snapshot.json` ve `.md` mevcut mu?

- **Unified artefakt üretildi mi?**
  - `reports/unified_decision.json` ve `reports/unified_position_decisions.csv` var mı?

- **Outcome üretildi mi?**
  - `state_dir/signal_outcomes.csv` ve `reports/outcome_engine_summary.json` mevcut mu?

Bu maddelerin tamamı pozitifse ve readiness sonucu **READY** veya kontrollü bir **PARTIALLY_READY** ise, operatör son kararı verebilir.

## 10. Güvenlik notu

- **READY** sonucu, **otomatik olarak gerçek para ile koşulabilir** anlamına GELMEZ.  
- Runbook ve live readiness, sadece **teknik/operasyonel sağlık sinyali** sağlar.  
- Canlıya geçiş için:
  - Operatörün artefaktları incelemesi,
  - Risk ekibinin / sorumlu mühendisin onayı,
  - Gerekirse ayrı bir change management sürecinin tamamlanması gerekir.

- **PARTIALLY_READY** ve **NOT_READY** durumlarında:
  - Gerçek para ile canlıya geçiş **yapılmaz**.  
  - Yalnızca gözlem/paper trading amaçlı kullanım veya sorun giderme aşaması için geçerli kabul edilir.  

Bu runbook, operatöre karar vermede yardımcı olur; nihai sorumluluk ve onay mekanizması her zaman insan operatördedir.

