# Phase 10: Validation Framework / Strategy Promotion Gate

Strateji veya deney sonuçlarını nesnel kabul kurallarına göre değerlendiren, **PASS / WATCHLIST / FAIL** kararı üreten ve denetlenebilir raporlar yazan yönetişim katmanı. Trading motorunu değiştirmez; mevcut araştırma çıktıları üzerinde çalışır.

---

## 1) Amaç

- **Strateji yeterliliği:** Bu strateji promosyona uygun mu?
- **Sağlamlık:** Sonuçlar geniş tabanlı mı yoksa kırılgan mı?
- **Maliyet sonrası:** Sadece maliyet öncesi mi iyi?
- **Rejim / walk-forward:** Rejimler ve dönemler arasında tutarlı mı?
- **Sert kurallar:** Herhangi bir zorunlu araştırma kuralı ihlal edildi mi?

---

## 2) Skor Kartı Yapısı

Her strateji/deney için tek satırlık bir **skor kartı** oluşturulur. Alanlar (hepsi her zaman dolu olmayabilir):

| Alan | Açıklama |
|------|----------|
| strategy_name | Strateji adı |
| experiment_id | Deney kimliği (registry ile izlenebilir) |
| total_trades | Toplam işlem sayısı |
| win_rate | Kazanma oranı |
| cumulative_return | Kümülatif getiri |
| max_drawdown | Maksimum drawdown |
| stability_score | Stabilite skoru (stability_scores.csv) |
| robustness_score | Sağlamlık skoru (parameter_robustness) |
| walk_forward_pass_rate | Walk-forward geçiş oranı |
| regime_consistency_score | Rejimler arası tutarlılık (min/max rejim getirisi oranı) |
| top_5_trade_contribution_share | En büyük 5 işlemin katkı payı |
| top_10_trade_contribution_share | En büyük 10 işlemin katkı payı |
| feature_drift_flag_count | Drift bayraklı özellik sayısı |
| after_costs_return | Maliyet sonrası getiri |
| liquidity_failure_rate | Likidite hata oranı (execution_log) |
| validation_status | PASS / WATCHLIST / FAIL |
| validation_notes | Notlar |

Eksik veri olan alanlar `null` bırakılır; ilgili kural **SKIP** edilir.

---

## 3) Kural Yapılandırması

**Dosya:** `configs/validation_rules.yaml`

Örnek:

```yaml
validation_rules:
  min_total_trades: 50
  min_cumulative_return: 0.10
  max_drawdown_abs: 0.20
  require_positive_after_costs: true
  min_stability_score: 0.10
  min_robustness_score: 0.05
  max_top_5_trade_contribution_share: 0.50
  min_walk_forward_pass_rate: 0.60
  max_feature_drift_flags: 2
  max_liquidity_failure_rate: 0.10
  min_regime_consistency_score: 0.30

hard_rule_keys:
  - min_total_trades
  - min_cumulative_return
  - max_drawdown_abs
  - require_positive_after_costs
```

- **hard_rule_keys:** Bu kurallardan biri FAIL → genel sonuç **FAIL**.
- Listede olmayan kurallar **soft**; yalnızca soft ihlal varsa sonuç **WATCHLIST**.
- Eşik veya veri yoksa kural **SKIP**.

---

## 4) Kural Motoru

- **Girdi:** Skor kartı (tek satır), validation_rules config.
- **Çıktı:** Kural bazlı sonuçlar (rule_name, threshold, actual_value, rule_result: PASS/FAIL/SKIP, rule_notes) ve toplam **validation_status**.

**validation_status:**

- **PASS:** Hiç hard FAIL yok, yeterli veri ile değerlendirme yapıldı.
- **WATCHLIST:** En az bir soft FAIL veya çok fazla SKIP (örn. tüm kurallar atlandı).
- **FAIL:** En az bir hard kural ihlal edildi.

---

## 5) Rejim Tutarlılık Skoru

`regime_analysis.csv` varsa:

- Rejim bazlı getiri sütunu (cumulative_return / average_trade_return vb.) kullanılır.
- **regime_consistency_score** = min(rejim getirileri) / max(rejim getirileri), 0–1 aralığına normalize.
- Tek rejim veya getiri yoksa skor atanmaz (null).

---

## 6) Çıktı Dosyaları

**Konum:** `outputs/validation/`

| Dosya | Açıklama |
|-------|----------|
| strategy_validation_scorecard.csv | Strateji/deney başına tek satır skor kartı |
| validation_rule_results.csv | Kural bazlı sonuçlar (strategy_name, experiment_id, timestamp ile) |
| promotion_registry.csv | **APPEND** — Tüm doğrulama kararlarının kronolojik kaydı |
| validation_reports/{strategy_or_experiment}.md | İnsan tarafından okunabilir rapor |

**promotion_registry.csv** sütunları: strategy_name, experiment_id, validation_timestamp_utc, validation_status, promotion_state, notes.

---

## 7) Promosyon Durumları

Araştırma yaşam döngüsü (canlı dağıtım onayı değil):

| validation_status | promotion_state |
|-------------------|-----------------|
| PASS | CANDIDATE |
| WATCHLIST | WATCHLIST |
| FAIL | REJECTED |

İsteğe bağlı olarak CANDIDATE → APPROVED manuel/otomatik ilerleme tanımlanabilir; Phase 10’da sadece bu eşleme kullanılır.

---

## 8) Doğrulama Raporu

`validation_reports/{strategy_or_experiment}.md` içeriği:

- **Genel bakış:** Strateji adı, deney ID, nihai sonuç (PASS/WATCHLIST/FAIL).
- **Skor kartı özeti:** Tablo.
- **Kural değerlendirmesi:** Tablo (kural, eşik, gerçek değer, sonuç, not).
- **Güçlü yönler:** Geçen kurallar.
- **Riskler:** İhlal edilen kurallar ve notları.
- **Nihai karar:** Kısa gerekçe.

---

## 9) Girdi Kaynakları

Framework aşağıdaki dosyaları (varsa) okur; hepsi zorunlu değildir:

- outputs/research_results: parameter_sweep_results, walk_forward_results, strategy_comparison_results, parameter_robustness, regime_analysis, stability_scores, trade_contributions, drawdown_episodes, performance_breakdowns, outlier_dependency, feature_drift_report, strategy_attribution.
- state_dir: daily_equity_curve, trade_history, execution_log.

Eksik dosyalar atlanır; skor kartında ilgili alan null kalır ve ilgili kurallar SKIP edilir.

---

## 10) Experiment Registry ile İlişki

- Tüm doğrulama çıktılarında **experiment_id** saklanır; böylece deney ile karar eşleştirilir.
- **experiment_id** verildiğinde ve `outputs/experiments/{experiment_id}` mevcutsa, doğrulama CSV ve raporu bu klasörün **validation/** altına kopyalanır; böylece deney artifact’ları ile birlikte arşivlenir.

---

## 11) Kullanım

**Programatik:**

```python
from src.validation_framework import run_validation_framework

summary = run_validation_framework(
    strategy_name="breakout_v2",
    experiment_id="20260316_120000_abc",
    research_results_dir=Path("outputs/research_results"),
    state_dir=Path("outputs/paper_trading"),
    output_dir=Path("outputs/validation"),
    config_path=Path("configs/validation_rules.yaml"),
    write_report=True,
)
# summary["validation_status"], summary["promotion_state"]
```

**CLI (opsiyonel):**

```bash
python -m src.validation_framework --config configs/validation_rules.yaml --strategy-name breakout_v2 --experiment-id 20260316_120000_abc --inputs-dir outputs/research_results --output-dir outputs/validation --state-dir outputs/paper_trading
```

---

## 12) Sınırlar

- Canlı ticaret onayı veya risk limitleri bu katmanın kapsamında değildir; sadece araştırma yönetişimi sağlanır.
- Kurallar deterministik ve yapılandırılabilirdir; ilk sürümde karmaşık istatistiksel testler yoktur.
- Eksik veri durumunda kural atlanır (SKIP); veri kalitesi ileride ayrı kurallarla ele alınabilir.
