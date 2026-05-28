# Tez Kaydı (Thesis Registry)

Bu klasör, araştırma platformundaki **aktif tezin** tek kaynak olarak saklandığı yerdir.

## Ne işe yarar?

- **Tez kaydı**: En güçlü bulunan strateji konfigürasyonu (evren, strateji modu, holding_days, stop_loss) bir YAML dosyasında tutulur.
- **Aktif tez**: `active_thesis.yaml` dosyası, monitörün ve diğer bileşenlerin kullandığı “şu anki tez” tanımıdır. Config’te sabit kodlanmış tez yerine bu dosya okunur.

## Tez history / arşiv (lifecycle)

Tez terfi akışının denetlenebilir (auditable) olması için, her terfi edilen tez ayrıca arşivlenir:

```
theses/
  active_thesis.yaml
  history/
    <timestamp>_<universe>_<strategy_mode>_h<holding>_sl<stoploss>.yaml
    ...
```

- History dosyaları **üzerine yazılmaz**. Aynı isim çakışırsa sonuna `_n2`, `_n3` eklenir.
- Arşiv kopyasında `archived_at` alanı bulunur ve `status: archived` yapılır.
- Rollback sırasında, mevcut aktif tez de (mümkünse) history’ye arşivlenir; ardından seçilen tez `active_thesis.yaml` olarak yazılır.

## active_thesis.yaml

- İçeriği: tez adı, evren, ticker dosyası, strateji modu, holding_days, stop_loss, terfi zamanı, kaynak deney dosyası ve validation metrikleri.
- Bu dosya **promote_thesis** CLI ile deney/scenario özet CSV’lerinden üretilir veya elle düzenlenebilir.
- Geçersiz veya eksik alanlar `thesis_registry.validate_thesis_dict` ile reddedilir; hata mesajı açıklayıcıdır.

## Terfi (promotion) nasıl çalışır?

1. Deney veya senaryo koşucuları özet CSV üretir (örn. `outputs/scenario_runs_summary.csv`).
2. `python -m src.promote_thesis --input <csv>` ile otomatik sıralama yapılır; en iyi aday seçilip `active_thesis.yaml` güncellenir.
3. İsteğe bağlı: `--universe`, `--strategy_mode`, `--holding_days`, `--stop_loss` ile tek bir satıra filtreleyip o satırı tez olarak terfi ettirirsiniz.
4. Terfi edilen tez:
   - `active_thesis.yaml` olarak kaydedilir (**aktif tez güncellenir**),
   - ayrıca `theses/history/` altına arşivlenir (**tez geçmişi oluşur**).

Örnek:

```bash
python -m src.promote_thesis --input outputs/scenario_runs_summary.csv
python -m src.promote_thesis --input outputs/scenario_runs_summary.csv --universe semiconductors --strategy_mode breakout_and_volume --holding_days 10 --stop_loss 0.05
```

## Tezleri listeleme

```bash
python -m src.list_theses
python -m src.list_theses --verbose
```

## Rollback (history -> active)

Dosya yolu ile:

```bash
python -m src.rollback_thesis --file theses/history/<dosya>.yaml
```

Dosya adı / stem ile (tekil olmalı):

```bash
python -m src.rollback_thesis --name <dosya_adi_veya_stem>
```

## Monitör aktif tezi nasıl kullanır?

- `current_thesis_monitor` çalıştırıldığında `thesis_registry.load_active_thesis()` çağrılır.
- Tez dosyası yoksa monitör açık bir mesajla çıkar.
- Tez dosyası varsa ve geçerliyse: thesis_name, universe, ticker_file, strategy_mode, holding_days, stop_loss monitör tarafından kullanılır; aynı çıktılar (current_thesis_signals.csv, current_thesis_monitor_history.csv) üretilmeye devam eder.
