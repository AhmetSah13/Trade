# Scoring Platform Spec

## Amac

Bu dokuman, benchmark-aware, explainable, factor-based stock scoring platformunun MVP mimarisini tanimlar. Sistem, ABD hisselerini benchmark baglaminda aciklanabilir faktorlere gore siniflandirir ve arastirma amacli aday listeleri uretir.

Platform al/sat tavsiyesi, otomatik emir, broker baglantisi veya getiri garantisi uretmez.

## MVP Scoring Architecture

MVP mimarisi read-only bir veri ve raporlama hatti olarak tasarlanir:

1. Universe Loader
2. Market Data Loader
3. Benchmark Context Engine
4. Factor Feature Builder
5. Cross-Sectional Normalizer
6. Scoring Engine
7. Label Engine
8. Explainability Engine
9. Dashboard Export Layer

Bu hat trading execution, paper trading veya live gate akisina baglanmaz.

## Universe Loader

Universe Loader, skorlanacak hisse evrenini belirler.

Ilk desteklenecek evrenler:

- sp500
- nasdaq100
- sektor veya tema bazli ticker listeleri

Beklenen davranis:

- Ticker listesini deterministik sekilde okur.
- Duplicate tickerlari temizler.
- Evren adini output metadata icine yazar.
- Eksik veya hatali tickerlari data quality raporuna ekler.

## Market Data Loader

Market Data Loader, OHLCV verisini ve benchmark verisini yukler.

Ilk MVP icin veri kaynaklari:

- `data/market_data/<universe>/<ticker>.csv`
- `data/market_data/benchmarks/SPY.csv`
- `data/market_data/benchmarks/QQQ.csv`

Beklenen davranis:

- Hisse ve benchmark tarihlerini hizalar.
- Stale veya eksik veriyi raporlar.
- Skor uretemeyen tickerlari Insufficient Data adayi olarak isaretler.
- Veri indirme veya broker baglantisi yapmaz; yalnizca mevcut veri store'u okur.

## Benchmark Context Engine

Benchmark Context Engine, skor tarihindeki piyasa baglamini hesaplar.

Ilk MVP metrikleri:

- Benchmark 20 gun momentum
- Benchmark 60 gun momentum
- Benchmark 20 gun realized volatility
- Benchmark trend/rejim etiketi, mevcut veriyle hesaplanabiliyorsa
- Benchmark data freshness

Bu bilgiler final score'u otomatik karar haline getirmez. Dashboard ve aciklama katmaninda baglam olarak kullanilir.

## Factor Feature Builder

Factor Feature Builder, hisse bazli ham faktorleri hesaplar.

Ilk OHLCV + benchmark faktorleri:

- `mom60`
- `mom20`
- `relative_momentum_60`
- `relative_momentum_20`, eklenirse
- `volatility_20`
- `distance_100dma`
- `pullback5`
- `avg_vol20_shifted`
- `liquidity_ok`

Her faktor icin:

- Tanim
- Veri penceresi
- Gecerlilik kosulu
- Eksik veri davranisi
- Dashboard aciklamasi

net olmalidir.

## Cross-Sectional Normalizer

Cross-Sectional Normalizer, ham faktorleri ayni evren icinde karsilastirilabilir hale getirir.

MVP icin onerilen yaklasim:

- Percentile rank
- Winsorized z-score, daha sonra eklenebilir
- Eksik degerleri skor disinda birakma
- Faktor bazinda `sample_count` raporlama

Amac, her hissenin kendi basina degil, secilen evren ve benchmark baglaminda nerede durdugunu gostermektir.

## Scoring Engine

Scoring Engine, faktor grup skorlarini ve final score'u uretir.

MVP skor gruplari:

- Relative Momentum Score
- Trend Quality Score
- Risk / Volatility Score
- Liquidity Score
- Pullback / Extension Score
- Benchmark Context Flag

Final score, faktor gruplarinin seffaf agirlikli bilesimi olabilir. Agirliklar model metadata icinde raporlanmalidir.

MVP ilkesi:

- Skor aciklanabilir olmali.
- Skor deterministik olmali.
- Skor emir veya pozisyon karari uretmemeli.
- Faktor katkisi her ticker icin gorunur olmali.

## Label Engine

Label Engine, final score, veri kalitesi ve risk uyarilarindan arastirma etiketi uretir.

Etiketler:

- Candidate
- Watchlist
- Avoid
- Insufficient Data

Etiketler karar emri degildir. Bir etiket yalnizca faktor modeli icindeki arastirma siniflandirmasini ifade eder.

Insufficient Data, skorun zorla uretilmesini engelleyen guvenlik etiketidir.

## Explainability Engine

Explainability Engine, her ticker icin skorun nedenlerini uretir.

Beklenen alanlar:

- `top_positive_drivers`
- `top_negative_drivers`
- `factor_contributions`
- `data_warnings`
- `benchmark_context`
- `label_reason`
- `model_limitations`

Aciklamalar sade ve denetlenebilir olmalidir. Tek satirlik guven iddiasi yerine, faktor katkilarini gostermelidir.

## Dashboard Export Layer

Dashboard Export Layer, skor sisteminin read-only ciktilarini uretir.

Ilk hedef dosyalar:

- `stock_scores_latest.csv`
- `stock_score_explanations_latest.json`
- `factor_distributions.csv`
- `benchmark_context.json`
- `data_quality_report.json`
- `score_history.csv`
- `watchlist_changes.csv`
- `model_metadata.json`

Bu dosyalar dashboard tarafindan okunabilir olmali, ancak herhangi bir trading veya execution aksiyonu tetiklememelidir.

## Ilk OHLCV + Benchmark Faktorleri

### Relative Momentum Score

Amac, hissenin benchmark'a gore goreli fiyat gucunu olcmektir.

Ilk girdiler:

- Hisse 60 gun momentum
- Benchmark 60 gun momentum
- Hisse 20 gun momentum
- Benchmark 20 gun momentum, eklenirse

Yorum:

- Pozitif goreli momentum arastirma acisindan olumlu faktor olabilir.
- Negatif goreli momentum otomatik karar degil, zayif faktor sinyalidir.

### Trend Quality Score

Amac, hissenin orta vadeli trend kalitesini olcmektir.

Ilk girdiler:

- Close / 100 gun hareketli ortalama
- 20 gun momentum
- Trendden asiri uzaklasma uyarisi

Yorum:

- Daha duzenli trend pozitif skor alabilir.
- Asiri uzamis hareketler aciklama katmaninda risk uyarisi uretebilir.

### Risk / Volatility Score

Amac, fiyat oynakligi ve kisa vadeli risk profilini faktor seviyesinde gostermektir.

Ilk girdiler:

- 20 gun realized volatility
- Son donem drawdown veya drawdown proxy, eklenirse
- Benchmark volatility context

Yorum:

- Dusuk risk otomatik olarak iyi aday anlamina gelmez.
- Cok yuksek volatility, model uyarisi olarak gorunmelidir.

### Liquidity Score

Amac, skorun guvenilir ve izlenebilir bir veri evreninde uretilmesini saglamaktir.

Ilk girdiler:

- Close >= minimum fiyat esigi
- 20 gun ortalama hacim
- Eksik OHLCV kontrolu

Yorum:

- Liquidity Score dusukse final label Candidate olmamalidir.
- Veri eksikligi varsa Insufficient Data oncelikli olmalidir.

### Pullback / Extension Score

Amac, hissenin son kisa vadeli hareketinin asiri geri cekilme veya asiri uzama icerip icermedigini gostermektir.

Ilk girdiler:

- 5 gun pullback
- Son fiyat / hareketli ortalama uzakligi

Yorum:

- Bu faktor tek basina karar uretmez.
- Aksine, momentum ve trend skorlarinin daha dengeli yorumlanmasina yardim eder.

### Benchmark Context Flag

Amac, skorun hangi piyasa kosulunda uretildigini gostermektir.

Ilk girdiler:

- Benchmark realized volatility
- Benchmark momentum
- Benchmark data freshness
- Benchmark regime label, varsa

Yorum:

- Bu alan final label'i aciklamak icin kullanilir.
- Benchmark context, otomatik emir veya pozisyon karari uretmez.

## Cikti Dosyalari

### stock_scores_latest.csv

Son skor kosusunun ticker bazli ana tablosu.

Beklenen kolonlar:

- `run_date`
- `universe`
- `benchmark`
- `ticker`
- `final_score`
- `rank`
- `label`
- `relative_momentum_score`
- `trend_quality_score`
- `risk_volatility_score`
- `liquidity_score`
- `pullback_extension_score`
- `benchmark_context_flag`
- `data_quality_status`
- `warning_count`

### stock_score_explanations_latest.json

Ticker bazli detayli aciklama dosyasi.

Beklenen alanlar:

- `ticker`
- `label`
- `final_score`
- `factor_contributions`
- `top_positive_drivers`
- `top_negative_drivers`
- `data_warnings`
- `benchmark_context`
- `model_limitations`

### factor_distributions.csv

Evren icindeki faktor dagilimlarini gosterir.

Beklenen kolonlar:

- `run_date`
- `universe`
- `factor_name`
- `mean`
- `median`
- `std`
- `min`
- `max`
- `sample_count`

### benchmark_context.json

Skor kosusundaki benchmark baglamini saklar.

Beklenen alanlar:

- `benchmark`
- `latest_date`
- `momentum_20`
- `momentum_60`
- `realized_volatility_20`
- `context_flags`
- `data_freshness_status`

### data_quality_report.json

Veri kalitesi ve kapsama durumunu saklar.

Beklenen alanlar:

- `universe`
- `ticker_count`
- `scored_ticker_count`
- `insufficient_data_count`
- `stale_ticker_count`
- `missing_factor_counts`
- `benchmark_latest_date`
- `universe_common_latest_date`

### score_history.csv

Zaman icinde skor ve etiket takibi icin kullanilir.

Beklenen kolonlar:

- `run_date`
- `ticker`
- `final_score`
- `rank`
- `label`
- `score_change`
- `rank_change`
- `label_previous`
- `label_changed`

### watchlist_changes.csv

Etiket ve aday havuzu degisimlerini ozetler.

Beklenen kolonlar:

- `run_date`
- `ticker`
- `previous_label`
- `current_label`
- `change_type`
- `primary_reason`

### model_metadata.json

Model tanimlarini ve kosu metadata'sini saklar.

Beklenen alanlar:

- `model_name`
- `model_version`
- `run_timestamp_utc`
- `universe`
- `benchmark`
- `factor_definitions`
- `factor_weights`
- `normalization_method`
- `label_rules`
- `limitations`
- `read_only_scope`

## Fundamental ve Earnings Extension

MVP OHLCV + benchmark ile baslar. Fundamental veya earnings revision verisi eklenirse yeni faktor aileleri ayrica tanimlanmalidir:

- Value
- Quality
- Growth
- Earnings Revision
- Event Response

Her yeni veri kaynagi icin:

- Veri tarihi
- Kaynak
- Gecikme
- Eksik veri davranisi
- Point-in-time riski

raporlanmalidir.

## Kapsam Disi

Bu scoring platform spec asagidakileri kapsamaz:

- Trading execution
- Broker integration
- Live gate
- Paper trading state management
- Otomatik emir akisi
- Getiri iddiasi
