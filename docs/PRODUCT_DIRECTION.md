# Product Direction

## Yeni Urun Tanimi

Bu sistem, ABD hisselerini benchmark baglaminda aciklanabilir faktorlere gore siniflandiran ve arastirma amacli aday listeleri ureten bir analiz platformudur. Al/sat tavsiyesi, otomatik emir, broker baglantisi veya getiri garantisi uretmez.

Yeni urun yonu:

- Benchmark-aware stock scoring
- Explainable factor breakdown
- Read-only research outputs
- Candidate / Watchlist / Avoid / Insufficient Data siniflandirmasi
- Veri kalitesi, benchmark baglami ve faktor katkilarinin gorunur olmasi

Bu sistemin amaci, kullaniciya kesin karar vermek degil; arastirma icin daha duzenli, test edilebilir ve aciklanabilir bir hisse aday havuzu sunmaktir.

## Pivot Nedeni

Proje ilk asamalarda otomatik hisse tarama, paper trading, execution simulation ve live readiness gibi trading pipeline parcalarini da iceriyordu. Bu altyapi degerli olmakla birlikte, mevcut arastirma bulgulari sunlari gosterdi:

- Tarihsel performans, gelecek icin kanit degildir.
- Mutlak getirisi iyi gorunen bircok sinyal benchmark karsisinda zayif kalabilir.
- Production/live/broker eksenine erken gecmek metodolojik ve operasyonel risk yaratir.
- En guvenli deger, emir ureten bir sistemden cok, objektif ve aciklanabilir arastirma altyapisidir.

Bu nedenle proje, otomatik trading odakli bir sistem olarak degil, benchmark baglaminda hisse skoru ve arastirma siniflandirmasi ureten bir platform olarak konumlandirilir.

## Sistem Ne Uretir?

Sistem asagidaki turde read-only ciktilar uretir:

- Hisse bazli faktor skor tablolari
- Benchmark-relative momentum ve baglam metrikleri
- Veri kalitesi ve eksik veri uyarilari
- Faktor katkilarini gosteren aciklama dosyalari
- Candidate / Watchlist / Avoid / Insufficient Data etiketleri
- Skor ve etiket degisim gecmisi
- Dashboard tarafinda kullanilabilecek CSV/JSON ciktilari

Uretilen ciktilar arastirma ve izleme amaclidir.

## Sistem Ne Uretmez?

Sistem asagidakileri uretmez:

- Al/sat tavsiyesi
- Otomatik emir
- Broker baglantisi
- Pozisyon acma veya kapama karari
- Sermaye tahsisi karari
- Getiri garantisi
- Kesin edge iddiasi
- Canli islem onayi

Bu ayrim urun dilinde, dokumantasyonda ve dashboard tasariminda korunmalidir.

## Al/Sat Tavsiyesi Degildir Cercevesi

Platformun uretecegi skorlar ve siniflandirmalar, arastirma icin onceliklendirme aracidir. Bir hissenin Candidate olarak isaretlenmesi, o hissenin alinmasi gerektigi anlamina gelmez. Avoid etiketi de otomatik olarak satis veya pozisyon kapatma anlami tasimaz.

Her rapor ve dashboard su cerceveyi korumalidir:

- Sonuclar modelin tanimli faktorlerine gore uretilir.
- Sonuclar eksik veya gecikmeli veriden etkilenebilir.
- Benchmark baglami sonuclarin yorumlanmasi icin zorunludur.
- Tarihsel davranis gelecekteki performansi kanitlamaz.
- Platform emir veya finansal tavsiye uretmez.

## Siniflandirma Dili

Platform dort temel etiket kullanir:

- Candidate: Faktor modeli icinde daha guclu gorunen ve veri kalitesi yeterli olan arastirma adayi.
- Watchlist: Bazi guclu ozellikleri olan, ancak baglam, risk veya veri kalitesi nedeniyle izlenmesi gereken aday.
- Avoid: Faktor modeli icinde zayif gorunen veya belirgin veri/risk uyarilari tasiyan hisse.
- Insufficient Data: Guvenilir skor uretmek icin yeterli veri bulunmayan hisse.

Bu etiketler karar emri degil, arastirma siniflandirmasidir.

## Edge Claim Yapilmamasi

Platform hicbir asamada "edge yakalandi", "para kazandirir", "gelecekte benchmark ustu performans uretir" gibi iddialar kurmaz.

Kabul edilebilir ifade:

- Bu faktor modeli tarihsel olarak incelenebilir.
- Bu hisse mevcut faktor setinde daha yuksek skor almistir.
- Bu evrende ve bu tarihte benchmark-relative momentum daha gucludur.
- Bu sonuc forward izleme gerektirir.

Kacinilmasi gereken ifade:

- Kesin firsat
- Guvenilir kazanc
- Kanitlanmis edge
- Otomatik isleme hazir
- Getiri potansiyeli kesin

## Dashboard Hedefi

Dashboard hedefi, kullaniciya emir veya karar ekrani sunmak degildir. Hedef, arastirma bilgilerini duzenli ve okunabilir hale getirmektir.

Ilk dashboard sunlari gostermelidir:

- Evren ve benchmark secimi
- Son skor tarihi
- Candidate / Watchlist / Avoid / Insufficient Data dagilimi
- Hisse bazli final score ve rank
- Faktor katkilarinin kirilimi
- Benchmark context paneli
- Veri kalitesi paneli
- Skor ve etiket degisimleri
- Model metadata ve faktor tanimlari

Dashboard read-only olmalidir; emir, broker veya execution akisi icermemelidir.
