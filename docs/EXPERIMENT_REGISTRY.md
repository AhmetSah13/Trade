# Experiment Registry + Reproducibility Layer

Her deney ve önemli pipeline çalıştırmasını benzersiz şekilde tanımlayan, tekrarlanabilir ve denetlenebilir kılan altyapı katmanı.

---

## 1) Amaç

- **Benzersiz kimlik:** Her çalıştırma bir `experiment_id` alır.
- **Tekrarlanabilirlik:** Config ve girdi referansları manifest ve fingerprint ile saklanır.
- **Denetlenebilirlik:** Manifest ve çıktı snapshot’ları tek klasörde toplanır.
- **İzlenebilirlik:** Config, girdi dosyaları ve çıktılar ilişkilendirilir.

Mevcut çıktı konumları (örn. `outputs/paper_trading`, `outputs/research_results`) değişmez; registry ek bir “tarihsel kopya” katmanıdır.

---

## 2) experiment_id Yapısı

Format: `YYYYMMDD_HHMMSS_<8 karakter hash>`

Örnek: `20260316_214500_a1b2c3d4`

- İlk 8 karakter: UTC tarih (yıl-ay-gün).
- Sonraki 6 karakter: UTC saat (saat-dakika-saniye).
- Son 8 karakter: SHA256 tabanlı kısa hash (çakışma riski düşük).

Ayrıca manifest içinde `run_timestamp_utc` (ISO 8601) saklanır.

---

## 3) Manifest Şeması

Her çalıştırma için `outputs/experiments/{experiment_id}/manifest.json` oluşturulur.

| Alan | Açıklama |
|------|-----------|
| experiment_id | Benzersiz kimlik |
| run_timestamp_utc | Çalıştırma zamanı (ISO 8601) |
| pipeline_mode | daily_pipeline, research_parameter_sweep, walk_forward, strategy_comparison, diagnostics, robustness_analysis |
| strategy_name / strategy_set_name | Strateji adı veya set adı |
| config_path | Kullanılan config dosyası yolu |
| parameters | Parametre sözlüğü (opsiyonel) |
| date_range | Tarih aralığı (start/end) |
| as_of_date | Değerlendirme tarihi |
| ticker_files | Ticker dosyası yolları listesi |
| state_dir | Paper trading state dizini |
| output_dir | Bu deneyin çıktı dizini (experiments/{id}) |
| git_commit_hash | Git HEAD commit (varsa) |
| python_version | Python sürümü |
| platform | İşletim sistemi bilgisi |
| notes | Opsiyonel notlar |
| input_fingerprints | Girdi dosyaları için path, sha256, size_bytes, modified_time_utc |

Eksik alanlar `null` veya boş string olarak saklanır; manifest yazımı hata vermez.

---

## 4) Deney Klasör Yapısı

```
outputs/experiments/{experiment_id}/
├── manifest.json
├── config/          # Config snapshot’ları (strategies.yaml vb.)
├── outputs/         # Kopyalanan CSV/MD çıktıları
├── reports/
└── artifacts/
```

- **config:** Çalıştırmada kullanılan küçük config dosyalarının kopyaları.
- **outputs:** Pipeline türüne göre `latest_signals.csv`, `execution_log.csv`, `parameter_sweep_results.csv`, `trade_contributions.csv` vb. kopyalanır; dosya yoksa atlanır. Günlük pipeline’da Signal Feature Store çıktıları da kopyalanır: `latest_signal_features.csv`, `signal_feature_snapshots.csv`, `signal_outcome_links.csv`. Phase 10 Validation Framework, experiment_id ile çalıştırıldığında doğrulama çıktılarını ilgili deney klasörüne validation/ altına kopyalar.
- **reports / artifacts:** İleride rapor ve ek dosyalar için ayrılmıştır.

---

## 5) experiment_index.csv

`outputs/experiments/experiment_index.csv` tek bir arama indeksidir.

- **Yazım:** APPEND; her başarılı (ve isteğe bağlı hatalı) kayıt için bir satır eklenir.
- Kolonlar: experiment_id, run_timestamp_utc, pipeline_mode, strategy_name, config_path, as_of_date, date_range_start, date_range_end, git_commit_hash, status, output_path.

Böylece geçmiş çalıştırmalar mod, strateji veya tarih ile listelenebilir.

---

## 6) Girdi Parmak İzleri (Fingerprint)

Küçük metin dosyaları (ticker listesi, YAML config, senaryo dosyası) için:

- **path:** Mutlak dosya yolu
- **sha256:** Dosya içeriği hash (belirli boyut sınırına kadar, örn. 5 MB)
- **size_bytes:** Dosya boyutu
- **modified_time_utc:** Son değişiklik zamanı (UTC)

Büyük dosyalar (örn. ham piyasa verisi) bu sürümde hash’lenmez; sadece path/metadata saklanabilir. Amaç tekrarlanabilirlik için yeterli bilgiyi tutmaktır.

---

## 7) Tekrarlanabilirlik Garantileri ve Sınırlar

**Sağlanan:**

- Aynı experiment_id ile çıktılar ve config snapshot’ları saklanır.
- Git commit, Python sürümü ve platform kaydedilir (varsa).
- Küçük config/ticker dosyaları kopyalanır veya fingerprint ile referans verilir.

**Sınırlar:**

- Piyasa verisi (fetch edilen OHLCV) hash’lenmez; aynı tarih/periyot ile tekrar çalıştırma aynı veriyi varsayar.
- Ortam (pip paket sürümleri) manifest’te tutulmaz; tam tekrarlanabilirlik için ayrıca ortam kaydı (requirements.txt / env export) kullanılmalıdır.

---

## 8) Kullanım

**Otomatik:** daily_pipeline_runner, research_runner (parameter_sweep, walk_forward, strategy_comparison), run_full_diagnostics ve robustness fonksiyonları başarılı tamamlandığında registry’ye kayıt yapar. Kayıt hatası ana akışı kesmez (graceful degradation).

**Manuel / CLI:**

```bash
# Son N kayıtlı deneyi listele
python -m src.experiment_registry --list --limit 20

# Belirli bir deneyin manifest’ini göster
python -m src.experiment_registry --show 20260316_214500_a1b2c3d4
```

**Programatik:**

- `list_registered_experiments(experiments_root, limit=None)`
- `load_experiment_manifest(experiment_id, experiments_root)`
- `find_experiments_by_mode(pipeline_mode, experiments_root, limit=None)`
- `find_experiments_by_strategy(strategy_name, experiments_root, limit=None)`

---

## 9) Modül Özeti

| Fonksiyon | Açıklama |
|-----------|----------|
| generate_experiment_id() | YYYYMMDD_HHMMSS_<hash> formatında ID üretir |
| collect_run_metadata() | Manifest için metadata toplar |
| write_experiment_manifest() | manifest.json yazar |
| create_experiment_output_dir() | experiments/{id} ve alt dizinleri oluşturur |
| copy_or_snapshot_key_outputs() | İlgili CSV/MD dosyalarını kopyalar; eksikleri atlar |
| compute_file_fingerprint() | Küçük dosya için sha256, size, mtime döner |
| register_experiment() | Dizin + manifest + kopya + indeks append’i tek seferde yapar |
| load_experiment_manifest() | manifest.json okur |
| list_registered_experiments() | experiment_index.csv’den liste döner |
| find_experiments_by_mode() | pipeline_mode ile filtreler |
| find_experiments_by_strategy() | strategy_name ile filtreler |

Testler: `tests/test_experiment_registry.py`
