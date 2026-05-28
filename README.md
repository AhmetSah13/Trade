# us-market-opportunity-scanner

Bu proje, ABD hisse senedi piyasasında basit ama gerçekçi bir fırsat tarayıcısı (opportunity scanner) oluşturmak için hazırlanmış, üretim mantığına yakın, modüler bir Python mimarisidir.

Amaç, seçilmiş hisseler için günlük OHLCV verilerini indirip temel teknik indikatörleri hesaplamak, belirli sinyalleri tespit etmek, puanlamak, sıralamak ve basit bir strateji üzerinde dürüst bir geriye dönük test (backtest) çalıştırmaktır.

## Proje Yapısı

Proje ana klasörü:

- `README.md`: Bu dosya.
- `requirements.txt`: Gerekli Python paketleri.
- `.gitignore`: Geçici dosyalar ve ortam dosyaları için dışlama kuralları.
- `config/settings.py`: Genel ayarlar ve varsayılan parametreler.
- `data/tickers.txt`: Tarama yapılacak ABD hisselerinin listesi.
- `outputs/`: Tüm deney çıktıları ve raporlar. Alt klasörler: `experiments/` (CSV), `reports/edge/`, `reports/rolling/`, `reports/monitor/`, `reports/analysis/`, `logs/`, `research_docs/`. Ayrıntı için `outputs/README.md`.
- `src/__init__.py`: Python paket tanımı.
- `src/main.py`: Komut satırı giriş noktası, orkestrasyon.
- `src/current_thesis_monitor.py`: Güncel en güçlü araştırma tezini izlemek için hafif monitör.
- `src/data_fetcher.py`: yfinance ile veri indirme işlemleri (data provider katmanı tarafından kullanılır).
- `src/data_provider.py`: Veri sağlayıcı soyutlaması (varsayılan: YFinanceDataProvider).
- `src/indicators.py`: SMA, RSI, hacim ortalaması ve benzeri indikatör fonksiyonları.
- `src/signals.py`: Sinyal ve giriş koşulu mantığının tek kaynak noktası.
- `src/scanner.py`: Tek bir hissenin sinyallerini değerlendirme.
- `src/scoring.py`: Sinyalleri toplu puana çevirme mantığı.
- `src/reporter.py`: Sonuçları tabloya dökme, sıralama ve CSV yazma.
- `src/backtest.py`: Basit strateji için geriye dönük test motoru.
- `src/utils.py`: Yardımcı fonksiyonlar (ör. logging, dosya okuma).
- `src/thesis_registry.py`, `src/promote_thesis.py`, `src/list_theses.py`, `src/rollback_thesis.py`: Tez kaydı, terfi, history ve rollback katmanı.
- `src/research_memory.py`, `src/research_memory_report.py`: Araştırma hafızası (research memory) ve raporlama.
- `src/promotion_decision.py`: Promotion karar raporları (Markdown).
- `src/strategy_version.py`: Strateji/sinyal/backtest versiyon etiketleri.
- `src/meta_analytics.py`, `src/meta_analytics_report.py`: Meta-level araştırma analitiği ve raporlama.
- `src/edge_stress_test.py`: Mevcut tez için basit edge stress testi (ilk sürüm).
- `src/edge_validation.py`, `src/edge_validation_report.py`: Edge robustness / tradeable strateji validasyonu katmanı.
- `src/rolling_edge_analysis.py`, `src/rolling_edge_report.py`: Rolling pencere edge analizi (zaman içinde sürdürülebilirlik).

Klasör ağacı kabaca şu şekildedir:

```text
us-market-opportunity-scanner/
  README.md
  requirements.txt
  .gitignore
  config/
    settings.py
    recommended_configs.py
  data/
    tickers.txt
  outputs/
  src/
    __init__.py
    main.py
    data_fetcher.py
    data_provider.py
    indicators.py
    signals.py
    scanner.py
    scoring.py
    reporter.py
    backtest.py
    utils.py
```

### Mimari notu (sinyal ve veri katmanı)

- **Sinyal mantığı**: Tüm sinyal (breakout, volume_spike, trend_confirmation, rsi_oversold) ve giriş koşulu (strategy_mode’a göre) hesaplaması `src/signals.py` içinde toplanmıştır. `scanner` ve `backtest` bu modülü kullanır; tek kaynak, tek tanım.
- **Veri erişimi**: Piyasa verisi artık bir **veri sağlayıcı** arayüzü (`DataProvider`) üzerinden alınır. Varsayılan uygulama `YFinanceDataProvider`, mevcut `data_fetcher` modülünü kullanır. Bu yapı, ileride cache veya feature store tabanlı sağlayıcılar eklenebilmesi için hazırlık niteliğindedir; şu an davranış değişmez, tüm veri hâlâ yfinance üzerinden gelir.

## Kurulum

Ön koşullar:

- Python 3.10+ (önerilir)
- İnternet bağlantısı (yfinance ile veri çekmek için)

Adımlar:

```bash
cd us-market-opportunity-scanner  # proje kök klasörü
python -m venv venv
venv\Scripts\activate  # Windows PowerShell için
pip install --upgrade pip
pip install -r requirements.txt
```

Eğer API anahtarları kullanmanız gerekirse (bu MVP için zorunlu değildir), kod içine gömmek yerine `.env` dosyası kullanmanız önerilir ve `.env` dosyası kesinlikle versiyon kontrolüne eklenmemelidir.

### Testler

- **Tam suite** (yaklaşık 7–10 dk): `python -m pytest -q` — 230+ test, bazıları ağ/I/O nedeniyle yavaştır.
- **İlerleme görmek için**: `python -m pytest -v --tb=no` — her test adı tek satırda görünür.
- **Hızlı kontrol** (birkaç saniye): `python -m pytest tests/test_validation_framework.py tests/test_exit_rules.py tests/test_portfolio_guardrails.py -q`
- **Paralel** (`pytest-xdist`): `python -m pytest -n auto -q` hızlandırır ama bazı testler paylaşılan kaynak nedeniyle fail edebilir; tam regresyon için `-n` kullanmayın.

## Kullanım

Varsayılan örnek kullanım:

```bash
python -m src.main --tickers-file data/tickers.txt --period 6mo --output outputs/sonuclar.csv --backtest
```

Temel argümanlar:

- `--tickers-file`: Hisse sembollerinin bulunduğu metin dosyası (satır başına bir sembol, örn. `AAPL`).
- `--period`: yfinance `period` parametresi (örn. `3mo`, `6mo`, `1y`).
- `--output`: Sonuçların yazılacağı CSV dosyası yolu.
- `--backtest`: Verilen dönem için basit strateji geriye dönük testi çalıştırmak için bayrak (varsa çalıştırılır).
- `--portfolio-backtest`: Aynı strateji için basit portföy backtest'i çalıştırır.
- `--backtest-holding-days`: Stratejide pozisyonu elde tutma süresi (gün cinsinden).
- `--backtest-stop-loss`: Zarar durdurma yüzdesi (örn. `0.05` = %5).
- `--strategy-mode`: Giriş kuralı varyantı (aşağıdaki modlardan biri).

### Akış Özeti

1. `data/tickers.txt` içindeki semboller okunur.
2. Her sembol için yfinance ile tarihsel günlük OHLCV verisi indirilir.
3. Her DataFrame üzerinde:
   - SMA20
   - SMA50
   - RSI14
   - 20 günlük ortalama hacim
   hesaplanır.
4. Son gün için şu sinyaller değerlendirilir:
   - Kırılma (breakout): Güncel kapanış > önceki 20 günlük en yüksek fiyat.
   - Hacim sıçraması: Güncel hacim > son 20 gün ortalama hacminin 2 katı.
   - RSI aşırı satım: RSI < 30.
   - Trend onayı: SMA20 > SMA50.
5. Sinyallere göre puanlama yapılır:
   - Kırılma: 4 puan
   - Hacim sıçraması: 3 puan
   - RSI aşırı satım: 2 puan
   - Trend onayı: 3 puan
6. Tüm hisseler toplam puana göre sıralanır.
7. Sonuçlar terminale özet olarak yazılır ve CSV dosyasına kaydedilir.
8. `--backtest` verildiyse, aynı veri seti üzerinde basit bir strateji için geriye dönük test yapılır.

### Strateji modları (strategy modes)

Giriş kuralı, hangi sinyal kombinasyonunun trade tetikleyeceğini belirler. Aynı sinyaller (breakout, volume_spike, trend_confirmation) hesaplanır; yalnızca **giriş koşulu** seçilen moda göre değişir.

| Mod | Giriş koşulu |
|-----|----------------|
| `breakout_only` | Sadece breakout |
| `breakout_and_trend` | Breakout ve trend_confirmation |
| `breakout_and_volume` | Breakout ve volume_spike |
| `volume_and_trend` | volume_spike ve trend_confirmation (breakout gerekmez) |
| `breakout_volume_trend` | Üçü birden (varsayılan) |

- Kullanım: `--strategy-mode breakout_only` veya `config/settings.py` içinde `BacktestSettings.strategy_mode`.
- Deney koşucusunda: `--strategy-mode breakout_and_trend` ile tüm period/ticker kombinasyonları o modda çalışır; `experiments_summary.csv` ve analiz raporunda `strategy_mode` sütunu yer alır.
- **Sınırlama**: Bu modlar yalnızca araştırma karşılaştırması içindir; belirli bir modun gelecekte daha iyi performans göstereceği iddiası yoktur.

### Doğrulama ve kalite kontrol (MVP)

Tarama sırasında temel bir kalite kontrol katmanı uygulanır:

- **İndirme ve veri kalitesi**:
  - Her ticker için yfinance üzerinden günlük veri indirilmeye çalışılır.
  - Veri boş ya da indirilemezse, bu ticker için `data_status = "download_failed"` olarak işaretlenir ve skor **0** kabul edilir.
  - Boş veri durumunda loglarda, geçersiz sembol veya veri eksikliği olabileceğine dair uyarı bulunur.
- **Yetersiz tarihsel veri**:
  - İndikatörler için gereken minimum gün sayısı, `config/settings.py` içindeki pencerelerden türetilir (örn. SMA50 için en az 50 gün).
  - Bir ticker bu eşiği sağlayamazsa, sinyal hesaplanmaz, skor **0** kabul edilir ve `data_status = "insufficient_data"` olarak işaretlenir.
- **Sağlıklı sinyal üretimi**:
  - Yeterli ve tutarlı veriye sahip ticker’lar için `data_status = "ok"` atanır.
  - Sinyaller ve skorlar yalnızca bu ticker’lar için anlamlı kabul edilir.
- **Özet bilgiler**:
  - Terminal çıktısında, tarama sonrası şu özet sayılar loglanır:
    - İstenen toplam ticker sayısı
    - Başarılı indirme sayısı
    - Başarısız indirme sayısı
    - Yeterli veriye sahip ticker sayısı
    - Sıfırdan büyük skora sahip ticker sayısı
- **CSV içeriği**:
  - Çıktı dosyasında her satır için en az şu alanlar bulunur:
    - `Ticker`, `Close`, `Breakout`, `VolumeSpike`, `RSIOversold`, `TrendConfirmation`, `Score`, `DataStatus`
- **Sağlamlık**:
  - Herhangi bir ticker için veri indirme veya sinyal hesaplama sırasında hata oluşsa bile, bu yalnızca ilgili ticker’i etkiler; program tüm taramayı sonlandırmaz.

## Strateji Mantığı (MVP)

MVP stratejisi son derece basit ve öğretici olacak şekilde tasarlanmıştır; gerçek hayatta tek başına kullanılmamalıdır.

- Giriş (alış) koşulu:
  - Kırılma sinyali (breakout) **ve**
  - Hacim sıçraması **ve**
  - Trend onayı (SMA20 > SMA50)
  aynı gün oluştuğunda, gün kapanış fiyatından alım yapılmış varsayılır.
- Çıkış (satış) koşulları:
  - Sabit gün sayısı dolunca (örn. 10 gün sonra) **veya**
  - Fiyat giriş fiyatına göre belirli bir zarar oranına düştüğünde (stop loss).

Tek seferde yalnızca bir pozisyon taşıyan, kaldıraçsız, komisyonsuz, temettü hesaba katmayan sade bir model varsayılmıştır.

## Sınırlamalar ve Uyarılar

- yfinance verileri halka açık ve ücretsizdir; veri doğruluğu ve sürekliliği garanti edilemez.
- Fiyat ve hacim verilerinde gecikme, düzeltme veya boşluklar olabilir.
- Gerçek işlemlerde komisyon, kayma (slippage), vergiler, temettüler ve likidite etkileri gibi faktörler önemli rol oynar; bu MVP bunları hesaba katmaz.
- Strateji yalnızca tarihsel verilere bakar ve geleceği tahmin etmez.
- Teknik analiz sinyalleri tek başına yatırım kararı için yeterli değildir.
- Bu proje **yatırım tavsiyesi değildir**; yalnızca eğitim, deneme ve geliştirme amaçlıdır.
- Araç, temel olarak olası fikirleri ve sinyalleri **ön elemeden geçirmek** için tasarlanmış bir tarama aracıdır; herhangi bir kâr garantisi vermez.

### Benchmark (SPY) sınırlamaları

- Benchmark olarak kullanılan SPY, ilgili period için yalnızca basit bir fiyat endeksi temsilidir.
- Hesaplama, temettüleri, vergileri, komisyonları veya yeniden yatırım etkisini içermez; sadece kapanış fiyatına bakar.
- Strateji getirisi ile SPY getirisi karşılaştırması, gerçek dünyadaki alınabilir getiriyi tam olarak yansıtmaz; sadece kaba bir referans noktası sağlar.
- SPY verisi de yfinance üzerinden gelir ve aynı veri doğruluğu/süreklilik sınırlamalarına tabidir.

### İşlem maliyetleri ve sinyal katkısı

- Backtest, daha gerçekçi sonuçlar vermek için her işlemde:
  - Küçük bir **sabit komisyon** (`commission_per_trade`) ve
  - Giriş/çıkış fiyatına uygulanan küçük bir **slipaj yüzdesi** (`slippage_pct`)
  uygular.
- Bu maliyetler yalnızca getiri hesabına yansır; drawdown hesabı ham fiyat serisine göre yapılır; bu nedenle drawdown, maliyet etkisini kısmen eksik yansıtabilir.
- Tarama sonuçları üzerinden ayrıca basit bir **sinyal katkı özeti** üretilir:
  - Her sinyalin (breakout, volume_spike, rsi_oversold, trend_confirmation) kaç kez görüldüğü,
  - Backtest sırasında kaç trade tetiklendiği,
  - Breakout ile birlikte görülen temel kombinasyonların (sadece breakout, breakout + volume spike, breakout + trend confirmation, üçlü kombinasyon) kaç kez oluştuğu,
  - Bu özet hem terminale yazdırılır hem de `outputs/signal_contribution.csv` dosyasına kaydedilir.

### Portföy backtest (basit)

Tek-pozisyon backtest'e ek olarak, aynı stratejinin birden fazla eşzamanlı pozisyon ile nasıl davrandığını görmek için basit bir portföy backtest modu eklenmiştir.

- Varsayımlar:
  - Maksimum eşzamanlı pozisyon sayısı `max_positions` ile sınırlıdır (varsayılan 3).
  - Tüm pozisyonlar eşit ağırlıklı kabul edilir; her trade portföyün yaklaşık `1 / max_positions` kadarını temsil eder.
  - Giriş/çıkış kuralları, slipaj ve komisyon varsayımları tek-pozisyon backtest ile aynıdır.
  - Aynı gün birden fazla giriş sinyali oluşursa, daha yüksek `score_at_entry` değerine sahip olanlar önce seçilir.
- Çıktılar:
  - Portföy için:
    - toplam trade sayısı,
    - kazanma oranı,
    - ortalama getiri (trade başına),
    - kümülatif getiri,
    - maksimum çekilme (drawdown),
    - SPY benchmark kıyası.
  - `outputs/portfolio_trade_log.csv`:
    - `ticker`, `category`, `entry_date`, `exit_date`
    - `entry_price_effective`, `exit_price_effective`
    - `exit_reason`
    - `return_pct`
    - `score_at_entry`
    - `portfolio_slot`

Bu portföy backtest'i, tam nakit akışını ve yeniden dengeleme dinamiklerini modellemez; eşit ağırlıklı ve sınırlı pozisyon sayısına dayalı **kabaca bir performans karşılaştırması** sunar. Farklı evren ve parametre setlerini göreli olarak kıyaslamak için kullanılabilir, ancak gerçek portföy yönetim kararları için tek başına yeterli değildir.

Ek olarak, portföy mantığının iç tutarlılığını hızlıca kontrol etmek için basit bir doğrulama raporu üretilir:

- Dosya: `outputs/portfolio_validation.csv`
- İçerik:
  - Toplam kabul edilen trade sayısı
  - Trade yapılan benzersiz ticker sayısı
  - Kullanılan en yüksek portföy slot numarası
  - Aynı slot içinde tarihsel olarak çakışan (overlap) trade sayısı
  - Slot başına ortalama trade sayısı
  - Ortalama elde tutma süresi (gün)
  - Aynı gün birden fazla sinyal gelen gün sayısı
  - Kapasite dolu olduğu için atlanan trade sayısı

Bu rapor, portföy seçim kurallarının beklediğimiz gibi çalışıp çalışmadığını görmek için hafif bir denetim katmanı sağlar; stratejinin kârlılığı hakkında ek bir iddia üretmez.

### Trade log (işlem kaydı)

Backtest çalıştığında, tamamlanmış her işlem için detaylı bir kayıt dosyası üretilir:

- Dosya: `outputs/trade_log.csv`
- Alanlar:
  - `ticker`, `entry_date`, `exit_date`
  - `entry_price_raw`, `entry_price_effective`
  - `exit_price_raw`, `exit_price_effective`
  - `exit_reason` (örn. `stop_loss`, `time_exit`, `end_of_data`)
  - `return_pct`
  - `max_drawdown_trade`
  - `breakout`, `volume_spike`, `trend_confirmation`
  - `score_at_entry`

Notlar:

- `*_effective` fiyatlar, backtest varsayımlarındaki slipaj uygulanmış fiyatlardır.
- `return_pct`, komisyon ve slipaj etkisini içerir (bu nedenle ham fiyat hareketinden daha düşük olabilir).

### Deney (experiment) koşucu

Basit bir araştırma aracı olarak, aynı stratejiyi birden fazla ticker evreni ve period üzerinde çalıştırmak için `src/experiment_runner.py` modülü eklenmiştir.

- Birden fazla ticker dosyası ve period kombinasyonu için tarama + backtest çalıştırır.
- Her koşu için şu özet alanları üretir:
  - `experiment_name`
  - `ticker_file`
  - `period`
  - `total_tickers`
  - `successful_downloads`
  - `evaluated_tickers`
  - `non_zero_score_tickers`
  - `total_trades`
  - `win_rate`
  - `average_return`
  - `cumulative_return`
  - `max_drawdown`
  - `spy_return`
  - `excess_return_vs_spy`
- Tüm deney özetlerini tek bir CSV dosyasında toplar (varsayılan: `outputs/experiments_summary.csv`).

**Walk-forward değerlendirme (isteğe bağlı):** Stratejinin veriye aşırı uyum (overfitting) yapıp yapmadığını kabaca kontrol etmek için `--walk-forward` bayrağı kullanılabilir.

İlk sürümlerde walk-forward, her ticker DataFrame'inin **satır sayısına** göre ilk %70 / son %30 şeklinde bölünüyordu; bu, keşif/doğrulama sınırının ticker'dan ticker'a değişmesine ve yorumun zayıflamasına neden oluyordu. Şu anda yöntem daha temiz ve tutarlı:

- Tüm ticker'lar için ortak bir tarih aralığı bulunur (başlangıç = tüm ticker'ların en geç başlangıç tarihi, bitiş = en erken bitiş tarihi).
- Bu ortak aralıktaki işlem günlerinin birleşimi üzerinden yaklaşık **%70 noktasında tek bir ortak bölme tarihi** (`walk_forward_split_date`) seçilir.
- **Keşif dönemi** = bu tarihten ÖNCEKİ günler; **doğrulama dönemi** = bu tarihten SONRAKİ (ve aynı gün dahil) günler.
- Backtest iki kez çalıştırılır: biri yalnızca keşif verisiyle, biri yalnızca doğrulama verisiyle.
- CSV çıktısına ek kolonlar yazılır: `discovery_cumulative_return`, `validation_cumulative_return`, `discovery_excess_vs_spy`, `validation_excess_vs_spy`, `discovery_total_trades`, `validation_total_trades`, `walk_forward_split_date`.
- Keşif döneminde iyi görünüp doğrulama döneminde performansı belirgin biçimde düşen stratejiler, analiz raporunda "Walk-forward: olası overfitting" bölümünde vurgulanır.

Walk-forward, parametre veya kuralın sadece geçmiş veriye özel olarak ayarlandığını (overfitting) tespit etmeye yardımcı olur; yeni (görülmemiş) dönemde aynı performansı göstermeyen stratejileri işaret eder. Tahmin iddiası taşımaz, yalnızca araştırma ve karşılaştırma amaçlıdır. Ortak bir bölme tarihi kullanılması, keşif ve doğrulama dönemlerinin tüm evren için aynı piyasa koşullarını temsil etmesini sağlayarak kıyaslamayı daha anlamlı kılar; yine de tek bir kesim tarihi ve tek bir period kullanıldığı için, sonuçlar istatistiksel anlamda "kanıt" değil, **ipucu** olarak görülmelidir.

**Örneklem büyüklüğü:** Doğrulama dönemindeki trade sayısı çok düşükse (ör. 5’in altında), walk-forward sonuçları istatistiksel olarak zayıftır; overfitting yorumu güvenilir olmayabilir. Deney özetinde `discovery_total_trades` ve `validation_total_trades` alanları bu nedenle raporlanır; analiz raporunda doğrulama trade sayısı düşük deneyler "düşük örneklem dikkat" olarak işaretlenir ve yalnızca yeterli trade sayısına sahip deneyler "daha güçlü overfitting işareti" olarak gösterilir.

Örnek kullanım:

**Tek strateji modu** (mevcut davranış; `--strategy-mode`):

```bash
python -m src.experiment_runner \
  --experiment-name sektor_testi \
  --ticker-files data/tickers.txt \
  --periods 3mo 6mo 1y \
  --strategy-mode breakout_volume_trend \
  --output outputs/experiments_summary.csv
```

**Birden fazla strateji modu** (aynı komutta tüm modlar tek CSV’de; `--strategy-modes`):

```bash
python -m src.experiment_runner \
  --experiment-name modlar_test \
  --ticker-files data/tickers.txt \
  --periods 6mo 1y \
  --strategy-modes breakout_only breakout_and_trend breakout_and_volume volume_and_trend breakout_volume_trend \
  --output outputs/experiments_summary.csv
```

Bu komut her (ticker dosyası × period × strateji modu) kombinasyonu için bir deney çalıştırır ve tüm özetleri tek bir CSV dosyasına yazar. Deney adı (`experiment_name`) strateji modunu içerir (örn. `modlar_test_tickers_1y_breakout_only`). `--strategy-modes` verildiğinde `--strategy-mode` dikkate alınmaz.

Walk-forward modunda overfitting kontrolü için:

```bash
python -m src.experiment_runner \
  --experiment-name wf_test \
  --ticker-files data/tickers.txt \
  --periods 6mo 1y \
  --walk-forward \
  --strategy-mode breakout_volume_trend \
  --output outputs/experiments_summary.csv
```

**Parametre taraması (grid search):** `holding_days` ve `stop_loss` değerlerini ızgara üzerinde denemek için `--holding-days-list` ve `--stop-loss-list` kullanılır. Verilmezse `config/settings.py` içindeki varsayılan tek değer kullanılır.

- `--holding-days-list`: Birden fazla tam sayı (örn. `3 5 7 10`).
- `--stop-loss-list`: Birden fazla ondalık (örn. `0.03 0.05 0.08`).

Her (ticker dosyası × period × strateji modu × holding_days × stop_loss) kombinasyonu için bir deney çalıştırılır; tüm sonuçlar tek CSV'de toplanır. Deney adı parametreleri içerir (örn. `grid_tickers_2y_breakout_and_volume_h5_s0p05`). CSV'ye `holding_days` ve `stop_loss` sütunları eklenir. Analiz raporunda "En iyi parametre adayları (walk-forward validation)" ve "Daha riskli ama güçlü adaylar" bölümleri, walk-forward + parametre taraması çıktısına göre doldurulur.

Örnek parametre taraması (walk-forward açık):

```bash
python -m src.experiment_runner \
  --experiment-name grid \
  --ticker-files data/tickers.txt \
  --periods 2y \
  --strategy-modes breakout_and_volume breakout_volume_trend \
  --holding-days-list 5 7 \
  --stop-loss-list 0.03 0.05 \
  --walk-forward \
  --output outputs/experiments_summary.csv
```

**Uyarılar:** Bu araç bir **araştırma karşılaştırma** aracıdır; “en iyi” parametrelerin gelecekte de geçerli olacağını kanıtlamaz. Çok sayıda kombinasyon denemek, veriye aşırı uyum (overfitting) riskini artırabilir; walk-forward ve doğrulama trade sayısına dikkat edin.

İsterseniz farklı ticker dosyaları oluşturup (`data/tickers_tech.txt`, `data/tickers_finance.txt` vb.) aynı komutla çoklu evren deneyi yapabilirsiniz.

### Scenario Engine (senaryo orkestrasyonu)

Deney koşucusunun üzerinde, senaryo tanımlarını YAML ile yönetip tüm parametre kombinasyonlarını tek seferde çalıştıran bir orkestrasyon katmanı eklenmiştir. Backtest ve walk-forward mantığı değişmez; yalnızca `experiment_runner.run_single_experiment` farklı parametrelerle çağrılır.

- **Modüller:** `src/scenario_engine.py` (senaryo modeli, YAML okuma, parametre ızgarası genişletme), `src/run_scenarios.py` (CLI giriş noktası).
- **Örnek konfig:** `scenarios/default_scenarios.yaml` — her senaryo `name`, `ticker_files`, `periods`, `strategy_modes`, `holding_days`, `stop_loss`, `walk_forward` alanlarıyla tanımlanır; listeler tüm kombinasyonlara açılır.
- **Çalıştırma:**

```bash
python -m src.run_scenarios --config scenarios/default_scenarios.yaml
```

- **İsteğe bağlı argümanlar:** `--config` (varsayılan: `scenarios/default_scenarios.yaml`), `--output` (varsayılan: `outputs/scenario_runs_summary.csv`).
- **Çıktı:** `outputs/scenario_runs_summary.csv` — her satırda `scenario_name`, `source_config_file` ve tüm `ExperimentSummary` alanları (ticker_file, period, total_trades, win_rate, cumulative_return, walk_forward metrikleri vb.) bulunur; pandas veya Excel ile kolayca incelenebilir.

Mevcut runner scriptleri (experiment_runner, sector_strategy_runner, semiconductors_stability_runner, refined_semiconductors_runner, current_thesis_monitor vb.) değiştirilmez; Scenario Engine sadece ek bir kullanım yoludur.

### Strategy Parameter Research (strateji parametre araştırması)

Aşağıdaki strateji parametreleri artık senaryo deneylerinde **yapılandırılabilir**; senaryo ızgarasına eklenerek sistematik tarama yapılabilir:

| Parametre | Açıklama | Örnek değerler |
|-----------|----------|----------------|
| `breakout_lookback` | Kırılma için kullanılan geriye bakış penceresi (gün) | 20, 50, 55, 100 |
| `volume_spike_multiplier` | Hacim sıçraması: Volume > çarpan × PrevAvgVolume | 1.5, 2.0 |
| `holding_days` | Pozisyonu elde tutma süresi (gün) | 3, 5, 7, 10 |
| `stop_loss` | Zarar durdurma oranı | 0.04, 0.05, 0.06 |
| `strategy_mode` | Giriş kuralı modu | breakout_and_volume, breakout_volume_trend vb. |

Bu parametreler deney koşusunda **geçici override** olarak uygulanır; global `config/settings.py` değiştirilmez. Sonuç CSV'de (`scenario_runs_summary.csv`) her satırda `breakout_lookback`, `volume_spike_multiplier`, `holding_days`, `stop_loss`, `strategy_mode` sütunları yer alır; edge validation, meta analytics ve research memory bu sütunlarla analiz yapabilir.

**Örnek senaryo YAML** (`scenarios/default_scenarios.yaml` veya özel bir dosya):

```yaml
scenarios:
  - name: param_sweep
    ticker_files: [data/tickers_semiconductors.txt]
    periods: [2y]
    strategy_modes: [breakout_and_volume]
    breakout_lookback: [20, 50, 55]
    volume_spike_multiplier: [1.5, 2.0]
    holding_days: [5, 7, 10]
    stop_loss: [0.05]
    walk_forward: true
```

Tüm liste değerleri kartezyen çarpım ile genişletilir (örn. 3×2×3×1 = 18 kombinasyon). Çalıştırma:

```bash
python -m src.run_scenarios --config scenarios/default_scenarios.yaml --output outputs/scenario_runs_summary.csv
```

**İsteğe bağlı `top_n_candidates`:** Senaryoda `top_n_candidates: 20` gibi bir değer verirseniz, tam CSV'ye ek olarak `validation_total_trades >= 30` olan deneyler arasından `validation_excess_vs_spy`'ye göre en iyi N aday ayrı bir dosyaya yazılır (örn. `outputs/breakout_volume_research_summary_top20_breakout_volume_research.csv`). Böylece CSV şişmeden hızlıca umut veren kombinasyonlara bakabilirsiniz.

**Hazır araştırma grid'i:** `scenarios/breakout_volume_research.yaml` — breakout lookback (20, 50, 55, 100), volume multiplier (1.5, 2.0), holding_days (3, 5, 7, 10), stop_loss (0.04, 0.05, 0.06), 2y/3y, walk-forward; 96 kombinasyon × 2 period = 192 deney. Çalıştırma:

```bash
python -m src.run_scenarios --config scenarios/breakout_volume_research.yaml --output outputs/breakout_volume_research_summary.csv
```

Rolling edge raporu ve promote_thesis akışında, aktif tez veya rapor parametreleri içinde `breakout_lookback` ve `volume_spike_multiplier` (varsa) raporlanır.

### Research Memory (Araştırma Hafızası) katmanı

Tez terfi akışında, yalnızca aktif tez değil aynı zamanda **araştırma bağlamı** da saklanır:

- Modüller:
  - `src/research_memory.py`: Research run kayıtlarını JSON olarak yazma/yükleme, araştırma özeti üretme yardımcıları.
  - `src/research_memory_report.py`: Kayıtlı research run’lardan Markdown rapor üretir.
- Klasör yapısı:

```text
research_memory/
  runs/
    <timestamp>_scenario_runs_summary.json
    <timestamp>_sector_strategy_summary.json
    ...
  reports/
    research_memory_report.md
```

- Terfi sırasında (`python -m src.promote_thesis --input <csv>`):
  - Kaynak CSV okunur (örn. `outputs/scenario_runs_summary.csv`),
  - Mevcut sıralama mantığıyla en iyi adaylar hesaplanır,
  - En iyi birkaç aday (`top_candidates`) ve terfi edilen tez adı (`promoted_thesis`) ile küçük bir JSON kaydı `research_memory/runs/` altına yazılır.
- Research memory raporu:

```bash
python -m src.research_memory_report
```

- Rapor (`research_memory/reports/research_memory_report.md`) genel olarak şunları özetler:
  - Toplam research run sayısı ve zaman aralığı,
  - Universe ve strateji modu bazında ortalama `validation_excess_vs_spy`,
  - `holding_days` ve `stop_loss` parametrelerine göre basit stabilite özeti,
  - En sık görülen aday konfigürasyonlar,
  - Terfi edilen tezlerin zaman çizelgesi.

Bu katman, deney sonuçlarının ve tez terfi kararlarının hafif ama kalıcı bir izini tutarak projenin zaman içinde “öğrenen” bir araştırma aracı gibi davranmasına yardımcı olur.

### Meta Analytics katmanı

Research memory katmanı, her promotion çağrısında küçük JSON kayıtları ve karar raporları üretir. Meta analytics katmanı bu ham kayıtları kullanarak **meta-seviye araştırma içgörüleri** üretir.

- Veri kaynakları:
  - `research_memory/runs/*.json`: her run için:
    - `top_candidates`: en iyi adaylar ve metrikleri
    - `promoted_thesis`: terfi edilen tez adı
    - `strategy_versions`: kullanılan strateji/sinyal/backtest versiyonları
  - `research_memory/decisions/*.md`: promotion karar raporları, özellikle:
    - `Decision confidence` (high/medium/low)
    - Promoted thesis, zaman damgası, evren/strateji bağlamı
- Modüller:
  - `src/meta_analytics.py`: tüm run kayıtlarını yükler, adayları tek listeye çevirir, evren/strateji/parametre ve versiyon bazında özet istatistikler ve tekrar eden desenler üretir.
  - `src/meta_analytics_report.py`: komut satırı arayüzü; meta analytics sonuçlarını Markdown raporuna yazar.
- Klasör yapısı (ilgili kısım):

```text
research_memory/
  runs/
    <timestamp>_scenario_runs_summary.json
    ...
  decisions/
    <timestamp>_scenario_runs_summary_promotion_decision.md
  reports/
    research_memory_report.md
    meta_analytics_report.md
```

Rapor (varsayılan: `research_memory/reports/meta_analytics_report.md`) şu ana başlıkları içerir:

- **Research Dataset Summary**: toplam run sayısı, toplam aday strateji sayısı, kapsanan zaman aralığı.
- **Universe Performance**: evren bazında görünme sayısı, ortalama `validation_excess_vs_spy`, ortalama `validation_total_trades`.
- **Strategy Mode Frequency**: `strategy_mode` alanının frekans tablosu.
- **Holding Days / Stop Loss Distribution**: `holding_days` ve `stop_loss` için basit dağılım tabloları.
- **Strategy Version Performance**: `strategy_version`, `signal_schema_version`, `backtest_engine_version` üçlüsü için run sayısı, aday sayısı ve ortalama excess performansı.
- **Promotion Confidence Statistics**: karar raporlarından high/medium/low sayıları ve son düşük güvenli terfiler.
- **Recurring Candidate Patterns**: `(universe, strategy_mode, holding_days, stop_loss)` kombinasyonları içinde en sık tekrar eden konfigürasyonlar.

Çalıştırmak için:

```bash
python -m src.meta_analytics_report
```

veya özel çıktı yolu / farklı research_memory kökü ile:

```bash
python -m src.meta_analytics_report --output research_memory/reports/meta_analytics_custom.md --dir research_memory
```


### Edge Validation / Edge Robustness katmanı

Bu katman, deney özet CSV çıktılarından (örn. `outputs/scenario_runs_summary.csv`, `outputs/sector_strategy_summary.csv`) yola çıkarak bir edge'in gerçekten **tradeable** olup olmadığını değerlendirmeye yardımcı olur.

- Veri kaynakları:
  - `outputs/scenario_runs_summary.csv`
  - `outputs/sector_strategy_summary.csv`
  - `outputs/semiconductors_stability_summary.csv`
  - `outputs/refined_semiconductors_summary.csv`
  - ve aynı şemaya sahip diğer deney özetleri
- Kullandığı tipik kolonlar:
  - `universe` / `universe_name` / `universe_label`
  - `period`
  - `strategy_mode`
  - `holding_days`
  - `stop_loss`
  - `validation_excess_vs_spy` veya `excess_return_vs_spy`
  - `validation_total_trades` veya `total_trades`
- Modüller:
  - `src/edge_stress_test.py`: daha eski, hızlı bir edge stress testi; temel period/parametre/universe özetleri üretir.
  - `src/edge_validation.py`: yukarıdaki CSV'lerden normalize edilmiş bir şema çıkarır, zaman/parametre/stop-loss/universe/trade sayısı bazında detaylı sağlamlık analizi ve deterministik bir robustness skoru üretir.
  - `src/edge_validation_report.py`: komut satırı arayüzü; Markdown edge robustness raporunu dosyaya yazar.

Üretilen rapor (varsayılan: `outputs/edge_validation_report.md`) şu başlıkları içerir:

- **A. Dataset Summary**: kaç satır, hangi universe/period/parametre değerleri var.
- **B. Time Stability**: period bazında `Avg Excess vs SPY` ve `Avg Trades`.
- **C. Parameter Stability (Holding Days)**: `holding_days` bazında plateau / tek nokta davranışı.
- **D. Stop Loss Sensitivity**: `stop_loss` seviyelerine duyarlılık.
- **E. Universe Stability**: edge geniş mi (birden fazla universe), yoksa belirli bir alt evrene mi sıkışmış.
- **F. Trade Count Diagnostics**: ortalama/medyan/min/maks trade sayısı, düşük trade oranı.
- **G. Edge Robustness Score**: 0–5 arası skor ve kategorik etiket (çok zayıf / fragile / orta / güçlü / çok güçlü), tamamen deterministik kurallarla.
- **H. Edge Interpretation**: insan-okur dostu, kural tabanlı kısa yorumlar (ör. “plateau var, trade sayısı yeterli, sector-specific ama tutarlı bir edge”, “tek parametre noktasında pozitif; overfit riski yüksek”).

İlişki:

- `edge_stress_test.py` daha önce eklenmiş, hızlı bir kontrol aracı olarak kalır ve geriye dönük uyumluluk için korunur.
- `edge_validation.py` ve `edge_validation_report.py` ise daha yapılandırılmış, rapor odaklı ve meta analytics/tezi terfi akışıyla uyumlu yeni **edge robustness** katmanını temsil eder.

Çalıştırmak için örnek:

```bash
python -m src.edge_validation_report --input outputs/scenario_runs_summary.csv
```

veya özel çıktı yolu ile:

```bash
python -m src.edge_validation_report --input outputs/sector_strategy_summary.csv --output outputs/edge_validation_sector_report.md
```

### Rolling Window Edge Analysis katmanı

Statik edge validation (tek 2y/3y dilimleri) yeterli değildir: edge'in **zaman içinde** sürüp sürmediğini görmek için rolling pencerelerde aynı strateji çalıştırılır. Bu katman, seçilen konfigürasyonu kayan 6 aylık (veya istenen) pencerelerde backtest edip sürdürülebilirlik raporu üretir.

- Neden rolling pencereler:
  - Kalıcı edge / çürüyen edge / rejim duyarlı edge / şanslı dönem yoğunluğu / uzun kuru dönemler ayırt edilebilir.
- Modüller:
  - `src/rolling_edge_analysis.py`: pencere üretimi, pencere bazlı backtest (mevcut `backtest.run_simple_strategy_backtest` ve veri sağlayıcı kullanılır), pencere istatistikleri, deterministik verdict (weak / unstable / promising / robust), Markdown özeti.
  - `src/rolling_edge_report.py`: CLI; aktif tez veya manuel parametre ile rapor üretir.

İki kullanım modu:

- **Aktif tez modu:** `theses/active_thesis.yaml` içindeki `ticker_file`, `strategy_mode`, `holding_days`, `stop_loss` (ve varsa versiyon alanları) kullanılır.
- **Manuel mod:** `--ticker-file`, `--strategy-mode`, `--holding-days`, `--stop-loss` ile parametreler verilir.

Rapor bölümleri:

- **A. Strategy Under Test**: evren, ticker dosyası, strateji modu, holding_days, stop_loss, varsa strateji versiyon bilgisi.
- **B. Rolling Window Configuration**: period, window_months, step_months, denenen ve başarıyla değerlendirilen pencere sayısı.
- **C. Rolling Window Results**: Pencere başına Window Start, Window End, Trades, Cumulative Return, Excess vs SPY, Win Rate tablosu.
- **D. Rolling Stability Summary**: ortalama/medyan kümülatif getiri, ortalama excess vs SPY, pozitif excess/cum return oranları, ortalama trade sayısı, en uzun negatif/pozitif ardışık seri.
- **E. Rolling Robustness Interpretation**: kural tabanlı yorumlar (çoğu pencerede pozitif mi, uzun kuru seriler var mı, trade sayısı düşük mü).
- **F. Rolling Edge Verdict**: weak / unstable / promising / robust etiketi ve kısa açıklama.

Örnek komutlar:

```bash
# Aktif tez ile (varsayılan 6 ay pencere, 3 ay adım, 5y veri)
python -m src.rolling_edge_report --use-active-thesis
```

```bash
# Manuel parametreler ve özel çıktı
python -m src.rolling_edge_report --ticker-file data/tickers_semiconductors.txt --strategy-mode breakout_volume_momentum_exit --holding-days 7 --stop-loss 0.06 --window-months 6 --step-months 3 --period 5y --output outputs/reports/rolling/rolling_edge_report.md
```

Edge validation ile ilişki: Edge validation deney CSV'lerinden statik özet çıkarır; rolling analyzer ise ham veriyi kayan pencerelerde çalıştırarak **zaman içinde sürdürülebilirlik** kanıtı arar. İkisi birlikte tradeable strateji kararını destekler.


### Strategy Versioning (Strateji versiyonlama)

Gelecekte sinyal/strateji/backtest mantığında yapılacak değişiklikler, geçmiş araştırma sonuçlarının
hangi mantıkla üretildiğini gölgelememelidir. Bunun için basit bir versiyon katmanı eklenmiştir:

- Modül: `src/strategy_version.py`
  - `STRATEGY_VERSION`, `SIGNAL_SCHEMA_VERSION`, `BACKTEST_ENGINE_VERSION` sabitleri
  - `get_version_bundle()` → `{"strategy_version": "...", "signal_schema_version": "...", "backtest_engine_version": "..."}` döner.
- Tezler:
  - `promote_thesis` ile oluşturulan her tez sözlüğüne bu bundle eklenir:
    - `strategy_version`
    - `signal_schema_version`
    - `backtest_engine_version`
  - Bu alanlar hem `theses/active_thesis.yaml` hem de `theses/history/*.yaml` içinde bulunur.
- Research memory:
  - `log_research_run` JSON kayıtlarına `strategy_versions` alanı eklenir; böylece her research run, hangi strateji versiyonuna ait olduğu ile birlikte saklanır.
- Promotion karar raporu:

```markdown
## Strategy Version Context

Strategy Version: 1.0  
Signal Schema Version: 1.0  
Backtest Engine Version: 1.0
```

şeklinde versiyon bağlamını açıkça gösterir.
- Monitör:
  - `current_thesis_monitor`, aktif tezi yükledikten sonra versiyonları loglar:
    - strategy_version
    - signal_schema_version
    - backtest_engine_version

Bu katman, geçmişte alınan kararların ve üretilen tezlerin **hangi strateji mantığına** dayandığını
açıkça görmeyi sağlar; ileride sinyal veya backtest mantığı ciddi şekilde değişse bile eski sonuçlar
hangi versiyonla üretildiği bilgisiyle birlikte korunur.

### Offline analiz raporu

Tarama, backtest, portföy ve deney çıktıları üretildikten sonra, bunları tek seferde okuyup daha okunabilir bir araştırma özeti elde etmek için basit bir analiz modülü eklenmiştir.

- Modül: `src/analysis_report.py`
- Çalıştırma:

```bash
python -m src.analysis_report
```

Bu komut, aşağıdaki dosyalar mevcutsa okur (yoksa zarifçe atlar):

- `outputs/experiments_summary.csv`
- `outputs/category_summary.csv`
- `outputs/category_trade_summary.csv`
- `outputs/signal_contribution.csv`
- `outputs/trade_log.csv`
- `outputs/portfolio_trade_log.csv`
- `outputs/portfolio_validation.csv`

Üretilen rapor:

- Terminalde kısa ama dolu bir özet,
- Dosya olarak: `outputs/analysis_report.md`

Rapor kabaca şunlara cevap verir:

- Fazla getiriye (excess_return_vs_spy) göre en iyi ve en zayıf deney koşuları,
- Ortalama getiriye göre en iyi ve en zayıf kategoriler,
- Tek-pozisyon ve portföy backtest’lerinde en sık görülen çıkış sebepleri,
- Portföyde kapasite nedeniyle atlanan trade sayısı ve slot overlap ihlali olup olmadığı.

Bu analiz, sistemin hangi evrenlerde ve kategorilerde daha umut verici davrandığına dair ilk bakışta fikir vermek içindir; veri kalitesi, örneklem süresi ve model basitliği nedeniyle sonuçlar dikkatle ve eleştirel bir gözle yorumlanmalıdır.

### Sektör-spesifik strateji çerçevesi (research katmanı)

Universe/evren bazlı deneyler ve parametre taraması sonrasında, bazı sektörlerde belirli strateji modlarının ve parametre kombinasyonlarının daha tutarlı davrandığı gözlemlenebilir. Bu projede, canlı işlem katmanı eklemeden önce, sadece **kural tabanlı** ve **okunabilir** bir “sektör-spesifik strateji çerçevesi” tanımlanmıştır:

- Modül: `src/sector_strategy_config.py`
  - `SectorStrategyConfig`: `strategy_mode`, `holding_days`, `stop_loss` alanlarını tutar.
  - `DEFAULT_STRATEGY`: Genel fallback stratejisi:
    - `strategy_mode = breakout_volume_trend`
    - `holding_days = 5`
    - `stop_loss = 0.05`
  - `UNIVERSE_STRATEGY_MAP`: Universe adı → strateji konfigürasyonu eşlemesi.
    - Örneğin, yapılan universe deneylerinde:
      - `semiconductors` evreni için:
        - `strategy_mode = breakout_and_volume`
        - `holding_days = 7`
        - `stop_loss = 0.05`
      - Diğer tüm evrenler için şu an `DEFAULT_STRATEGY` kullanılır.
  - `get_strategy_for_universe(universe_name)`: Sözlükten uygun stratejiyi döndürür; yoksa `DEFAULT_STRATEGY`.

- Koşucu: `src/sector_strategy_runner.py`
  - Varsayılan evren dosyaları:
    - `data/tickers_tech.txt`
    - `data/tickers_semiconductors.txt`
    - `data/tickers_finance.txt`
    - `data/tickers_healthcare.txt`
    - `data/tickers_consumer.txt`
    - `data/tickers_etf.txt`
  - Varsayılan period: `2y`.
  - Her ticker dosyası için:
    - Dosya adına göre `universe_name` türetir (örn. `tickers_semiconductors.txt` → `semiconductors`).
    - `get_strategy_for_universe(universe_name)` ile strateji modunu ve parametrelerini seçer.
    - Mevcut `run_single_experiment` fonksiyonunu `walk_forward=True` ile çağırarak:
      - ortak `walk_forward_split_date` kullanarak discovery/validation backtest’lerini,
      - SPY benchmark karşılaştırmasını
      çalıştırır.
  - Çıktı:
    - `outputs/sector_strategy_summary.csv`: Her satır bir (universe × seçili strateji) kombinasyonu için:
      - `universe_name`, `ticker_file`
      - `strategy_mode`, `holding_days`, `stop_loss`
      - `period`
      - `total_trades`, `cumulative_return`, `max_drawdown`
      - `discovery_cumulative_return`, `validation_cumulative_return`
      - `discovery_excess_vs_spy`, `validation_excess_vs_spy`
      - `discovery_total_trades`, `validation_total_trades`
      - `walk_forward_split_date`
    - Terminalde kısa bir özet:
      - Hangi universe için hangi strateji konfigürasyonunun seçildiği,
      - universe bazında `avg_validation_excess_vs_spy`,
      - en iyi ve en zayıf universeler.

Bu “sektör-spesifik strateji çerçevesi”, tamamen **kural tabanlı** ve **araştırma amaçlıdır**; herhangi bir otomatik optimizasyon, makine öğrenmesi veya canlı işlem entegrasyonu içermez. Mevcut mapping (`semiconductors` için özel strateji, diğerleri için fallback) bugünkü deney sonuçlarına dayanır ve gelecekte yeni deneyler yapıldıkça değiştirilebilir. Amaç, farklı sektörlerde hangi parametre setlerinin daha istikrarlı davrandığını görmek ve ileride daha ciddi, istatistiksel olarak temellendirilmiş çalışmalar için bir başlangıç noktası sağlamaktır.

### Semiconductors stabilite testi (odaklı grid)

Universe sağlamlık testi ve sektör-spesifik strateji çerçevesi sonucunda, özellikle **semiconductors** evreninde `breakout_and_volume` modunun belirli parametrelerle umut verici davrandığı gözlemlenmiştir. Bu bulgunun “şans” mı yoksa görece daha **istikrarlı** bir desen mi olduğunu kabaca test edebilmek için, dar kapsamlı bir stabilite ızgarası eklenmiştir:

- Modül: `src/semiconductors_stability_runner.py`
- Varsayılan universe:
  - `data/tickers_semiconductors.txt`
- Sabit strateji modu:
  - `strategy_mode = breakout_and_volume`
- Test edilen periodler:
  - `1y`, `2y`, `3y`
- Test edilen `holding_days` değerleri:
  - `5`, `7`, `10`
- Test edilen `stop_loss` değerleri:
  - `0.04`, `0.05`, `0.06`

Her (period × holding_days × stop_loss) kombinasyonu için:

- Mevcut `run_single_experiment` fonksiyonu `walk_forward=True` ile çağrılır.
- Paylaşılan `walk_forward_split_date` kullanılarak discovery ve validation dönemleri ayrılır.
- SPY benchmark getirisi aynı kesim tarihiyle discovery/validation segmentlerine bölünür.
- Çıktı: `outputs/semiconductors_stability_summary.csv` dosyasında:
  - `period`, `strategy_mode`, `holding_days`, `stop_loss`
  - `total_trades`, `cumulative_return`, `max_drawdown`
  - `discovery_cumulative_return`, `validation_cumulative_return`
  - `discovery_excess_vs_spy`, `validation_excess_vs_spy`
  - `discovery_total_trades`, `validation_total_trades`
  - `walk_forward_split_date`

Terminalde kısa bir stabilite özeti yazdırılır:

- A) `validation_excess_vs_spy`'ye göre en iyi adaylar,
- B) `validation_cumulative_return`'a göre en iyi adaylar,
- C) Basit bir stabilite yorumu:
  - Bir konfigürasyon, en az 2 farklı periodda
    - `validation_excess_vs_spy > 0` ve
    - `validation_total_trades >= 10`
    koşullarını sağlıyorsa, “daha istikrarlı” olarak işaretlenir.

Bu stabilite testi, semiconductors evrenindeki `breakout_and_volume` tezinin gerçekten “her koşulda güçlü” olduğunu kanıtlamaz; sadece, seçilen dar parametre aralığında ve birkaç farklı periodda **benzer yönde sonuç üretip üretmediğini** görmeye yardımcı olur. Sonuçlar pozitif bile olsa, veri kaynağı sınırlamaları, örneklem süresi, model basitliği ve parametre taraması nedeniyle hâlâ overfitting riski vardır; bu nedenle test, daha çok “bu fikir üzerinde biraz daha çalışmaya değer mi?” sorusuna kaba bir yanıt sağlar.

### En güçlü mevcut semiconductors bulgusu ve refined semis runner

Yapılan universe ve stabilite testleri sonucunda, bugün için en ikna edici görünen sektör-spesifik bulgu şudur:

- Universe: `semiconductors`
- Strateji modu: `breakout_and_volume`
- Parametreler: `holding_days = 10`, `stop_loss = 0.05`

Bu konfigürasyon, özellikle **2y** ve **3y** periodlarında yapılan walk-forward stabilite testlerinde, validation_excess_vs_spy açısından güçlü ve görece tutarlı bir performans sergilemiştir. Bu nedenle:

- `config/recommended_configs.py` dosyasında:

```python
RECOMMENDED_SEMICONDUCTORS_CONFIG = {
    "universe": "semiconductors",
    "strategy_mode": "breakout_and_volume",
    "holding_days": 10,
    "stop_loss": 0.05,
    "reason": "...",
}
```

şeklinde açık bir araştırma önerisi olarak saklanır. Bu, **üretim kararı** değil, bugün için “üzerinde çalışmaya değer en güçlü semiconductors hipotezi”nin not edilmesidir; veri güncellenip yeni testler yapıldıkça bu öneri değişebilir.

Bu hipotezin sektörde gerçekten “geniş” mi yoksa belirli alt gruplarda mı yoğunlaştığını görmek için, semiconductors evreni alt gruplara ayrılır:

- `data/tickers_semis_fabless.txt` (örn. NVDA, AMD, AVGO, QCOM, MRVL, MCHP, ADI, NXPI)
- `data/tickers_semis_equipment.txt` (örn. ASML, LRCX, KLAC, AMAT, TER, ONTO)
- `data/tickers_semis_memory.txt` (örn. MU, WDC)
- `data/tickers_semis_foundry.txt` (örn. TSM, UMC)

Ve şu runner ile test edilir:

- Modül: `src/refined_semiconductors_runner.py`
  - Varsayılan ticker dosyaları:
    - `data/tickers_semiconductors.txt`
    - `data/tickers_semis_fabless.txt`
    - `data/tickers_semis_equipment.txt`
    - `data/tickers_semis_memory.txt`
    - `data/tickers_semis_foundry.txt`
  - Varsayılan periodler: `2y`, `3y`
  - Strateji:
    - `strategy_mode = breakout_and_volume`
    - `holding_days = 10`
    - `stop_loss = 0.05`
  - Her (universe × period) kombinasyonu için mevcut `run_single_experiment` fonksiyonu `walk_forward=True` ile çağrılır; discovery/validation ayrımı ve SPY benchmark, paylaşılan `walk_forward_split_date` ile yapılır.

Çıktılar:

- `outputs/refined_semiconductors_summary.csv`:
  - `universe_name`, `ticker_file`, `period`
  - `strategy_mode`, `holding_days`, `stop_loss`
  - `total_trades`, `cumulative_return`, `max_drawdown`
  - `discovery_cumulative_return`, `validation_cumulative_return`
  - `discovery_excess_vs_spy`, `validation_excess_vs_spy`
  - `discovery_total_trades`, `validation_total_trades`
  - `walk_forward_split_date`

Terminalde ayrıca:

- Her alt evren için ortalama `validation_excess_vs_spy` (ve mümkünse `validation_total_trades`) hesaplanır.
- En iyi ve en zayıf alt evrenler özetlenir.

Bu refined semis testi, “semiconductors edge”in gerçekten tüm yarı iletken evrenine mi yoksa özellikle fabless, equipment, memory veya foundry gibi belirli alt gruplara mı daha fazla yoğunlaştığını anlamaya yardımcı olur. Yine, bu sadece araştırma amaçlı bir çerçevedir; sonuçlar, veri ve yöntem sınırlamaları nedeniyle dikkatle ve eleştirel bir gözle yorumlanmalıdır.

### Kategori analizi

Ticker'lar basit bir kategori dosyası ile evrenlere ayrılabilir:

- Dosya: `data/ticker_categories.csv`
- Alanlar: `ticker`, `category` (örn. `tech`, `semiconductors`, `finance`, `healthcare`, `consumer`, `etf`)

Tarama ve backtest çalıştırıldığında ek olarak şu dosyalar üretilir:

- `outputs/results.csv`: Her satırda ilgili ticker'ın kategorisi için `Category` kolonu bulunur.
- `outputs/category_summary.csv`: Kategori bazında tarama özeti:
  - `total_tickers`, `successful_downloads`, `evaluated_tickers`, `non_zero_score_tickers`
  - `average_score`
  - `breakout_count`, `volume_spike_count`, `trend_confirmation_count`
- `outputs/trade_log.csv`: Her işlem satırı için `category` kolonu (ticker'dan türetilir).
- `outputs/category_trade_summary.csv`: Kategori bazında trade özeti:
  - `total_trades`, `average_return`, `win_rate`
  - `average_max_drawdown_trade`
  - `stop_loss_count`, `time_exit_count`, `end_of_data_count`

Terminal çıktısında ayrıca:

- Ortalama skor bazında en iyi ve en zayıf kategoriler,
- Ortalama getiri bazında en iyi ve en zayıf kategoriler

kısa tablolar halinde özetlenir. Bu sayede stratejinin hangi evrenlerde/sınıflarda daha iyi veya kötü davrandığı hızlıca görülebilir.

**Sınırlamalar**:

- Kategoriler kaba etiketlerdir; her kategorideki şirketlerin risk profili, likiditesi ve yapısı farklı olabilir.
- Kategori bazlı ortalama değerler (skor ve getiri), özellikle trade sayısı az olan kategorilerde istatistiksel olarak zayıf olabilir.
- Kategori karşılaştırmaları, veri kalitesi ve evren seçimindeki önyargılardan (örneğin sadece başarılı büyük şirketlerin dahil edilmesi) etkilenebilir.

## Güncel en güçlü araştırma tezi (semiconductors) ve hafif monitör

**Kanonik referans:** `config/recommended_configs.py` (CURRENT_BEST_THESIS) ve `theses/active_thesis.yaml` aynı konfigürasyonu işaret eder.

Bugün itibarıyla en güçlü ve en savunulabilir görünen tez:

- **Universe:** `semiconductors` (`data/tickers_semiconductors.txt`)
- **Strateji modu:** `breakout_volume_momentum_exit` (giriş: breakout + volume spike; çıkış: close &lt; SMA20)
- **Parametreler:** `breakout_lookback = 20`, `volume_spike_multiplier = 1.5`, `holding_days = 7`, `stop_loss = 0.06`

Bu konfigürasyon:

- Exit stratejisi araştırması ve robustness testleri (rolling, evren genişlemesi, uzun geçmiş) sonrasında,
- 3y / 5y / 10y walk-forward ve rolling pencerelerde **validation_excess_vs_spy** pozitif,
- Diğer çıkış kurallarına göre daha iyi drawdown ve tutarlı trade sayısı göstermiştir.

`config/recommended_configs.py` içinde `CURRENT_BEST_THESIS` bu tezi açıkça tanımlar. Bu:

- Bir **üretim kararı** veya **garanti edilmiş performans iddiası** değildir.
- Yalnızca mevcut veri ve test setine göre **bugün için** en mantıklı görünen hipotezin not edilmesidir.
- Yeni deneyler, daha uzun veri pencereleri veya farklı evrenler incelendikçe değişebilir; güncel “en iyi tez” her zaman revizyona açıktır.

### Güncel tez için hafif araştırma monitörü

Bu tezin pratikte, **bugünkü veriyle** neler ürettiğini görmek için hafif bir “research monitor” eklenmiştir:

- Modül: `src/current_thesis_monitor.py`
- Amaç:
  - Canlı işlem, emir gönderimi, paper trading veya portföy simülasyonu **yapmadan**,
  - Sadece **bugün** için hangi semiconductors hisselerinin:
    - `breakout == True` ve
    - `volume_spike == True`
    koşullarını sağlayarak tez giriş sinyaline uyduğunu görmek.
- Çalıştırma:

```bash
python -m src.current_thesis_monitor
```

- Çıktılar:
  - Terminalde:
    - Tez adı, universe, strateji modu, holding_days, stop_loss
    - Toplam taranan ticker sayısı
    - Güncel tez eşleşme sayısı
    - Varsa, en yüksek skorlu güncel eşleşmelerin kısa tablosu
    - Hiç eşleşme yoksa, tezi tetiklemeye en yakın near-miss ticker'ların küçük tablosu
  - CSV:
    - Anlık snapshot: `outputs/reports/monitor/current_thesis_signals.csv`
      - Güncel çalıştırma için son durum sinyalleri.
    - Tarihsel log: `outputs/reports/monitor/current_thesis_monitor_history.csv`
      - Her çalıştırmada, tüm ticker satırları **append-only** olarak bu dosyaya eklenir.
      - Temel alanlar:
        - `monitor_run_timestamp`, `thesis_name`, `universe`, `ticker`, `period`
        - `close`, `breakout`, `volume_spike`, `trend_confirmation`
        - `score`, `data_status`, `thesis_match`
        - `near_miss_flag`, `near_miss_reason`
        - `strategy_mode`, `holding_days`, `stop_loss`
      - Bu sayede, farklı gün ve period kombinasyonlarında tez sinyallerinin ve near-miss örneklerinin zaman içindeki evrimi takip edilebilir.

### Monitor history analiz raporu

Tarihsel monitör logu üzerinden betimleyici bir rapor üreten modül:

- **Modül:** `src/monitor_analysis_report.py`
- **Girdi:** `outputs/reports/monitor/current_thesis_monitor_history.csv` (mevcut değilse veya boşsa rapor üretilmez, uyarı mesajı verilir).
- **Çıktı:** `outputs/reports/monitor/monitor_analysis_report.md` (temel history özeti, exact match / near miss istatistikleri, ticker davranışı, skor davranışı, son run özeti ve kısa araştırma yorumu).
- **Çalıştırma:** `python -m src.monitor_analysis_report`

Bu modül yalnızca history dosyasını okur; monitörü veya tez mantığını değiştirmez.

### Edge stress test

Mevcut tez edge'inin deney çıktıları üzerinden ne kadar sağlam veya kırılgan olduğunu değerlendiren salt okuma analizi:

- **Modül:** `src/edge_stress_test.py`
- **Girdi:** Deney özet CSV (varsayılan: `outputs/experiments/sector_strategy_summary.csv`; `--file` ile farklı dosya verilebilir).
- **Çıktı:** `outputs/reports/analysis/edge_stress_test_report.md` (period stabilitesi, parametre stabilitesi, trade sayısı tanıları, universe davranışı, edge robustness skoru, yorum).
- **Örnek:** `python -m src.edge_stress_test --file outputs/experiments/sector_strategy_summary.csv`

Sinyal, backtest ve monitör mantığı değiştirilmez; sadece mevcut CSV'ler okunur.

Eğer bir çalıştırmada **hiçbir tez eşleşmesi yoksa**, terminalde bu durum açıkça belirtilir. Bu, tezin hatalı olduğu anlamına değil; yalnızca seçilen evrende ve bugünkü veride “kırılma + hacim sıçraması” kombinasyonunun aynı anda oluşmadığına işaret eder. Buna ek olarak, tezi tetiklemeye **en yakın** ticker'lar (örneğin sadece breakout olan, sadece hacim sıçraması olan veya güçlü trend onayı taşıyan near-miss örnekleri) küçük bir tabloda gösterilir. Bu monitor, üretim sistemi değil; sadece güncel ve tarihsel veri üzerinde en güçlü araştırma tezinin **gözlemlenmesini kolaylaştıran** hafif bir araştırma aracıdır.

## Gelecek Geliştirmeler (Önerilen Yol Haritası)

Bu MVP tamamlandıktan sonra aşağıdaki alanlara odaklanmak mantıklı olacaktır:

- **Daha iyi hisse evreni seçimi**:
  - Likidite ve piyasa değeri filtreleri
  - Sektör ve endeks bazlı seçim
  - Tarama evrenini dinamik olarak güncelleme
- **Daha zengin sinyal tasarımı**:
  - Farklı trend ve momentum indikatörleri
  - Çoklu zaman dilimi analizi
  - Farklı giriş/çıkış kuralları
- **Benchmark karşılaştırma**:
  - Örneğin S&P 500 gibi bir endeks ile performans kıyası
  - Fazla getiri (alpha) ve risk metrikleri
- **Zamanlama ve otomasyon**:
  - Günlük/haftalık otomatik tarama
  - Görev zamanlayıcıları (örn. cron benzeri çözümler) ile entegrasyon
- **Telegram veya Discord bildirimleri**:
  - Belirli eşiği geçen fırsatlar için bildirim gönderimi
  - Basit metin tabanlı raporlar
- **Kağıt üzerinde işlem (paper trading) entegrasyonu**:
  - Gerçek zamanlı olmayan ama tarihsel veriye dayalı simülasyonlar
  - Broker API’leri ile sanal portföy takibi
- **Dashboard / arayüz**:
  - Web tabanlı basit bir gösterge paneli
  - Puanlanmış fırsatların görsel sunumu, filtreleme
- **Makine öğrenmesi katmanı**:
  - Özellik mühendisliği ile daha zengin veri seti
  - Basit sınıflandırma / regresyon modelleri
  - Performansın dürüst ve çapraz doğrulamalı şekilde ölçülmesi

Bu yol haritası, MVP’nin üzerine kademeli olarak gerçekçi ve üretime yakın bileşenler eklemenizi hedefler.

