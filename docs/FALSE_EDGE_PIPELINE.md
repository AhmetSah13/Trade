# False Edge Detection Pipeline (V2)

Bu modül, strateji getirisinin **gerçek sinyal yapısından** mı yoksa **rastgele / bozulmuş koşullardan** mı geldiğini test etmek için kullanılır. Çekirdek strateji mantığına dokunmaz; yalnızca **sağlamlık / falsification** araçları sunar. Kesin kanıt iddia etmez.

## Mimari özeti

- **backtest.simulate_exit_from_entry**: Verilen bir giriş barından itibaren sadece çıkış kurallarını uygular.
- **false_edge_analysis**: Veriyi yükler, baseline trade listesini üretir; altı test + edge confidence skoru; detay CSV ve isteğe bağlı özet CSV yazar.
- **false_edge_report**: Detay veya özet CSV'den Markdown rapor üretir.

## Testler

### 1. Rastgele giriş (Random Entry)
- **Amaç:** Edge giriş sinyalinde mi, yoksa çıkış kurallarında mı?
- **Yöntem:** Girişi rastgele günlerle değiştir; çıkış mantığı aynı; ticker başına çakışmayan pozisyonlar.
- **Yorum:** Rastgele giriş getirisi baseline’a yakınsa → giriş sinyalinde edge zayıf.

### 2. Zaman karıştırma (Time Shuffle)
- **Amaç:** Zamanlama önemli mi?
- **Yöntem:** Ticker sabit; her ticker için sinyal sayısı sabit; giriş tarihleri o ticker’ın geçerli işlem günleri içinde rastgele yeniden atanır.
- **Yorum:** Performans burada çöküyorsa → zamanlama edge’i anlamlı.

### 3. Kesit yeniden atama (Cross-Sectional Reassignment)
- **Amaç:** Edge, “doğru” ticker’a giriş atamaya mı bağlı?
- **Yöntem:** Gerçek giriş tarihleri havuzu korunur; (ticker, tarih) eşlemesi evren genelinde rastgele yeniden atanır.
- **Yorum:** Performans burada çöküyorsa → ticker seçimi edge’i anlamlı.

### 4. Monte Carlo işlem sırası (Trade Order)
- **Amaç:** Özsermaye eğrisi şanslı işlem sırasına mı bağımlı?
- **Yöntem:** Gerçek işlem getirilerinin sırası rastgele permüte edilir; her run’da equity curve ve max drawdown hesaplanır.
- **Yorum:** Sıra değişince drawdown’lar çok kötüleşiyorsa → kırılgan strateji.

### 5. Bootstrap (yerine koyarak örnekleme)
- **Amaç:** Sonuçlar belirli bir örnekle ne kadar bağımlı?
- **Yöntem:** İşlem getirilerinden yerine koyarak örnekleme; her run’da birikimli getiri ve max drawdown.
- **Yorum:** Dağılım makul değilse → örnekleme riski yüksek.

### 6. Block bootstrap
- **Amaç:** Edge, seri kümelenmesine kırılgan mı?
- **Yöntem:** Getiriler ardışık bloklar halinde örneklenir (varsayılan blok boyutu 5).
- **Yorum:** Block bootstrap normal bootstrap’tan çok kötüleşiyorsa → seri yapısına kırılgan.

## Edge confidence skoru ve etiket

Kural tabanlı, şeffaf bir sınıflandırma kullanılır (kesinlik iddia edilmez).

- **Girdiler:** Baseline vs rastgele giriş / time shuffle / cross-sectional farkları; Monte Carlo ve bootstrap downside; işlem sayısı.
- **Çıktılar:** `edge_confidence_score` (0–100) ve `edge_confidence_label`.

### Etiketler
- **strong_candidate:** Baseline kontrollere göre belirgin üstün; downside kabul edilebilir; işlem sayısı yeterli.
- **promising_but_fragile:** Baseline daha iyi ama drawdown / yüzdelikler zayıf.
- **weak_signal:** Baseline sadece mütevazı şekilde kontrollerden iyi.
- **likely_spurious:** Baseline rastgele/karıştırılmış sonuçlara yakın.

### Skor kuralları (özet)
- Baseline − rastgele giriş farkı ≥ %1.5 → skor artar; < 0 → skor düşer.
- Aynı mantık time shuffle ve cross-sectional için uygulanır.
- Monte Carlo / bootstrap / block bootstrap’ta 5. yüzdelik veya medyan drawdown çok kötüyse skor düşer.
- İşlem sayısı azsa skor düşer; yeterliyse hafif artar.
- Detaylı eşikler: `false_edge_analysis.py` içinde `GAP_THRESHOLD_STRONG`, `GAP_THRESHOLD_WEAK`, `MIN_TRADES_STRONG`, `MIN_TRADES_PROMISING`, `DRAWDOWN_SEVERE`, `DRAWDOWN_ACCEPTABLE`.

## Örnek komutlar

```bash
# Tüm testler + detay CSV + özet CSV
python -m src.false_edge_analysis \
  --ticker-file data/tickers_semiconductors.txt \
  --period 5y \
  --strategy-mode breakout_volume_momentum_exit \
  --exit-mode momentum_sma20 \
  --holding-days 7 \
  --stop-loss 0.06 \
  --simulations 100 \
  --block-size 5 \
  --output outputs/false_edge_tests_v2.csv \
  --summary-output outputs/false_edge_summary_v2.csv

# Rapor (detay veya özet CSV ile)
python -m src.false_edge_report \
  --input outputs/false_edge_tests_v2.csv \
  --output outputs/reports/false_edge_analysis.md
```

Windows PowerShell’de satır sonu için `^` yerine backtick kullanın.

## Yorum rehberi

| Soru | Nereye bakılır |
|------|------------------|
| Edge büyük ölçüde zamanlama mı? | Time shuffle: performans düşüyorsa evet. |
| Edge ticker seçimine mi bağlı? | Cross-sectional: performans düşüyorsa evet. |
| Strateji sıra bağımlı mı? | Monte Carlo: 5. yüzdelik özsermaye ve medyan drawdown. |
| Bootstrap’ta downside ağır mı? | Bootstrap ve block bootstrap 5. yüzdelik ve medyan drawdown. |
| Genel verdict | edge_confidence_label ve raporun “Edge güven değerlendirmesi” bölümü. |

## Kısıtlamalar

- Testler istatistiksel sağlamlık / falsification amaçlıdır; “strateji kesin çalışır” kanıtı vermez.
- Eşikler (gap, drawdown, işlem sayısı) keyfi seçilebilir; farklı evrenler için ayarlanabilir.
- Block bootstrap blok boyutu sabit; otomatik seçim yok.
- Özet CSV tek satırlık; birden fazla strateji karşılaştırması için aynı özet dosyasına append kullanıcı tarafından yapılmalı (veya her çalıştırmada farklı özet dosyası kullanılır).

## Geriye dönük uyumluluk

- Detay CSV’de `section` değerleri: `baseline`, `random_entry`, `time_shuffle`, `cross_sectional_reassignment`, `signal_shuffle` (cross_sectional ile aynı), `monte_carlo_trade_order`, `bootstrap`, `block_bootstrap`.
- Eski raporlar `signal_shuffle` bölümünü okuyorsa hâlâ çalışır (cross_sectional ile doldurulur).
- CLI: `--output` zorunlu; `--summary-output` ve `--block-size` isteğe bağlı. Eski komutlar `--summary-output` ve `--block-size` olmadan da çalışır.
