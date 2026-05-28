# Execution Simulator

## Amaç

`execution_simulator.py`, risk engine tarafından **APPROVE** edilen sinyaller için kağıt emir ve dolum simülasyonu yapar. Canlı broker entegrasyonu yoktur; amaç şu soruyu yanıtlamaktır:

*“Onaylanan sinyallerden hangi emirler verilmiş olurdu, nasıl doldurulurdu ve hangi execution kayıtları saklanmalı?”*

Pipeline’daki yeri:

```
sinyaller → risk onayı → [execution_simulator] → simüle emirler / dolum kayıtları
```

## Çalışma Mantığı

1. **Girdi:** `outputs/paper_trading/` altında:
   - `latest_risk_checks.csv` → `decision == APPROVE` olanlar
   - `latest_signals.csv` → sinyal meta (signal_date, ranking_score, breakout_strength, …)
   - `open_positions.csv` → zaten açık pozisyonlarda olan ticker’lar atlanır

2. **Emir tipi:** `MARKET_ON_NEXT_OPEN` (bir sonraki işlem günü açılışta piyasa emri).

3. **Dolum fiyatı (v1):**
   - Tercih: bir sonraki işlem günü **Open**
   - Open yoksa: aynı gün **Close**
   - İkisi de yoksa: `FAILED_DATA`

4. **Çıktılar:**
   - `order_log.csv` — verilen emirler
   - `execution_log.csv` — simüle dolum sonuçları
   - `reports/execution_simulator_report.md` — özet rapor

## Varsayımlar ve Kısıtlar

- Kısmi dolum, slippage ve komisyon simüle edilmez.
- Miktar yerine **target_weight** (notional oran) saklanır; gerçek hisse adedi zorunlu değil.
- “Bir sonraki işlem günü”, indirilen fiyat verisindeki tarihlerden türetilir (takvim birleşimi).
- Veri eksikliği veya sinyal meta eşleşmemesi durumunda ilgili satır `FAILED_DATA` olur.

## Girdi Dosyaları

| Dosya | Kullanım |
|-------|----------|
| `latest_risk_checks.csv` | `decision`, `ticker`, `ranking_score`, `position_weight_assumed`, … |
| `latest_signals.csv` | `signal_date`, `ticker`, `ranking_score`, `breakout_strength`, `volume_ratio`, `trend_strength`, `suggested_priority_rank` |
| `open_positions.csv` | Aynı ticker zaten açıksa o sinyal için emir üretilmez. |

## Çıktı Dosyaları

### order_log.csv

- **ticker**, **signal_date**, **intended_execution_date**, **order_type**, **target_weight**, **ranking_score**, **order_status**, **notes**

### execution_log.csv

- **ticker**, **signal_date**, **intended_execution_date**, **actual_execution_date**, **execution_status**, **fill_price**, **target_weight**, **ranking_score**, **execution_price_source**, **notes**

- **execution_status:** `FILLED` | `SKIPPED` | `FAILED_DATA`
- **execution_price_source:** `next_day_Open` | `next_day_Close` | `FAILED_DATA`

### execution_simulator_report.md

- Context (strateji sürümü, evaluation date, execution model)
- Approved signals özeti
- Simulated orders tablosu
- Simulated fills (FILLED/SKIPPED/FAILED_DATA sayıları ve tablo)
- Execution notes
- Özet (toplam onaylı, doldurulan, başarısız)

## Örnek Kullanım

```powershell
# Varsayılan state-dir ve 2mo fiyat penceresi
python -m src.execution_simulator

# State dizini ve veri periyodu belirterek
python -m src.execution_simulator ^
  --state-dir outputs/paper_trading ^
  --ticker-file data/tickers_nasdaq100.txt ^
  --period 2mo

# Rapor dosyasını özelleştirme
python -m src.execution_simulator --output-report outputs/paper_trading/reports/execution_simulator_report.md
```

## Kenar Durumlar

1. **Onaylı sinyal yok:** Order ve execution log’lar boş veya sadece başlık; raporda “Bugün için onaylı sinyal yok” notu.
2. **Sinyal meta eşleşmedi:** İlgili satır `FAILED_DATA`; notes’ta açıklama.
3. **Sinyal tarihinden sonra işlem günü yok:** (örn. veri en son bara kadar) `FAILED_DATA`, not: “Sinyal tarihinden sonra işlem günü bulunamadı”.
4. **Ticker zaten açık:** Risk tarafında idealde engellenir; execution_simulator’da da açık pozisyonda olan ticker’lar atlanır, raporda not.

## Bağımlılıklar

- `data_fetcher.fetch_multiple_tickers` — onaylı ticker’lar için OHLCV (Open/Close) indirir.
- pandas, stdlib; ek paket yok.

## Sınırlamalar

- Sadece günlük bar; intraday veya gerçek açılış saatı simüle edilmez.
- Fiyat kaynağı yalnızca indirilen veri; gerçek execution maliyeti veya spread yok.
- İleride: kısmi dolum, slippage, komisyon modelleri eklenebilir.
