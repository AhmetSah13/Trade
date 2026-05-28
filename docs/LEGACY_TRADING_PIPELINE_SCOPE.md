# Legacy Trading Pipeline Scope

## Amac

Bu dokuman, mevcut trading odakli modullerin yeni urun yonundeki konumunu netlestirir. Yeni ana urun yolu, benchmark-aware, explainable, factor-based stock scoring and research platform olarak tanimlanmistir.

Bu nedenle trading execution, broker, live gate ve paper trading parcalari yeni ana yolun parcasi degildir.

## Yeni Ana Yol

Yeni gelistirme odağı:

- Read-only stock scoring
- Benchmark context
- Explainable factor breakdown
- Candidate / Watchlist / Avoid / Insufficient Data siniflandirmasi
- Dashboard export files
- Veri kalitesi ve faktor drift izleme

Yeni gelistirmeler, emir veya execution akisi uretmeyecek sekilde tasarlanmalidir.

## Legacy / Out-of-Scope Moduller

Asagidaki moduller yeni urun ana yolunda aktif gelistirme hedefi degildir:

- `src/order_executor.py`
- `src/broker_adapter.py`
- `src/execution_simulator.py`
- `src/live_gate.py`
- `src/paper_trading_pipeline.py`
- `src/paper_trading_monitor.py`
- `src/paper_trading_tracker.py`
- `src/daily_pipeline_runner.py` icindeki execution/paper/live odakli akislar
- `src/daily_run_orchestrator.py` icindeki trading operasyon adimlari
- `scripts/live_readiness_check.py`
- live readiness ve broker/execution rapor akislari

Bu liste, modullerin silinecegi anlamina gelmez. Bu moduller mevcut sistem tarihinin parcasi olarak korunur, ancak yeni scoring platform MVP'sinin ana yolu degildir.

## Silinmeyecek Ama Dondurulacak

Legacy trading pipeline modulleri su asamada silinmeyecektir:

- Geriye donuk test ve karsilastirma icin referans olabilirler.
- Mevcut testler ve dokumanlar bu modullere bagli olabilir.
- Gecmis arastirma surecini aciklamak icin korunmalari degerlidir.

Ancak bu moduller uzerinde yeni ozellik gelistirme yapilmamalidir. Zorunlu bakim disinda trading execution kapsaminda degisiklik planlanmamalidir.

## Safety Boundary

Yeni scoring platform calismalari asagidaki sinirlari korumalidir:

- Broker baglantisi yok
- Otomatik emir yok
- Execution akisi yok
- Live gate etkisi yok
- Paper trading state degisikligi yok
- Sermaye tahsisi karari yok

Read-only scoring ciktilari dashboard veya rapor tarafinda kullanilabilir, ancak herhangi bir trading sistemi tetiklememelidir.

## Shadow Sistemin Konumu

Mevcut cross-sectional shadow sistemi, report-only yapisi nedeniyle yeni yone yakin bir gecis referansi olarak gorulebilir. Ancak mevcut shadow strateji mantigi degistirilmemelidir.

Shadow sistemi:

- Report-only kalmalidir.
- Mevcut safety boundaries korunmalidir.
- Yeni scoring platform icin kavramsal referans olabilir.
- Execution, broker veya live gate ile baglanmamalidir.

## Yeni Gelistirme Ilkeleri

Yeni gelistirmelerde oncelik sirasi:

1. Faktor tanimlarini netlestirme
2. Skor aciklanabilirligini artirma
3. Veri kalitesi raporlarini iyilestirme
4. Dashboard export standardini olusturma
5. Forward score tracking ve drift izleme

Trading execution, broker integration veya live deployment yeni yol haritasinin parcasi degildir.

## Dokumantasyon Dili

Yeni urun dokumanlarinda asagidaki dil korunmalidir:

- "Candidate", "Watchlist", "Avoid", "Insufficient Data"
- "Research classification"
- "Factor score"
- "Benchmark context"
- "Explainability"
- "Read-only output"

Asagidaki dil kullanilmamalidir:

- Kesin getiri iddiasi
- Otomatik islem iddiasi
- Canli isleme hazirlik iddiasi
- Sermaye tahsisi yonlendirmesi

## Sonuc

Legacy trading pipeline korunur fakat yeni urun ana yolunun disinda tutulur. Bundan sonraki ana gelistirme yonu, benchmark baglaminda aciklanabilir faktor skoru ureten read-only arastirma platformudur.
