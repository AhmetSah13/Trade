# Strategy Promotion / Gating Engine v1

## Amaç

`strategy_promotion_engine.py`, strateji seçim ve ilerletme sürecini ad-hoc olmaktan çıkarıp,
deterministik bir yaşam döngüsü yönetimine dönüştürür:

```text
research → candidate → paper trading → approved
           ↘ hold / reject / demote
```

Hedef:

- Research tarafında iyi görünen ama overfit olabilecek stratejileri erken elemek,
- Paper trading ile gerçekçi kanıt toplayıp objektif eşiklerle karar vermek,
- Operasyonel sorunlar (eksik dosyalar, monitoring eksikliği, risk motoru sürekli BLOCK) varsa
  promosyonu durdurmak.

## Yaşam Döngüsü Aşamaları

V1’de şu açık stage/decision isimleri kullanılır:

- `REJECT`
- `HOLD`
- `CANDIDATE`
- `PROMOTE_TO_PAPER`
- `KEEP_IN_PAPER`
- `APPROVED`
- `DEMOTE` (v1’de altyapı hazır; koşullar genişletilebilir)

## Girdi Dosyaları (Kanıt Kaynakları)

### Research kanıtı

Öncelik sırası:

1. `edge_ranking.csv` (varsa)
2. `scenario_runs_summary.csv` (fallback)

Varsayılan research dosyası:

- `outputs/experiments/scenario_runs_summary.csv`

Not:

- `scenario_runs_summary.csv` içinde edge alt skorları yoksa, v1 deterministik bir “pseudo edge_score”
  üretir (excess_vs_spy + max_drawdown + walk-forward gap üzerinden).

### Paper kanıtı (opsiyonel)

`--paper-state-dir` verilirse şu dosyalar okunur:

- `monitor_history.csv` (monitoring gün sayısı ve trend)
- `trade_history.csv` (paper trade sayısı, win rate, ortalama getiri)
- `daily_equity_curve.csv` (paper drawdown, cumulative return, latest equity)
- `risk_state_history.csv` (son günlerde BLOCK sayısı)

Dosyalar eksikse crash etmez; “insufficient evidence” şeklinde HOLD/KEEP kararına düşer.

## Konfigürasyon ve Eşikler

Sınıf: `StrategyPromotionConfig`

### Research eşikleri

- `min_edge_score_for_candidate = 0.65`
- `min_edge_score_for_paper = 0.70`
- `min_return_score = 0.50`
- `min_risk_score = 0.40`
- `min_stability_score = 0.45`
- `min_walk_forward_score = 0.45`
- `min_regime_score = 0.45`
- `min_research_trades = 30`
- `max_research_drawdown = -0.35`

### Paper eşikleri

- `min_paper_trades = 20`
- `min_paper_win_rate = 0.45`
- `min_paper_avg_return = -0.001`
- `max_paper_drawdown = -0.20`

### Operasyonel eşikler

- `min_monitoring_days = 5`
- `max_recent_block_days = 3`
- `require_operational_cleanliness = False` (v1’de opsiyonel)

## Karar Mantığı (Özet)

Her strateji satırı için:

1. **Research pass**:
   - edge ve alt skorlar eşiklerin üstünde mi?
   - trade sayısı yeterli mi?
   - max drawdown çok derin mi?

2. **Paper pass** (paper_state_dir verilmişse):
   - paper trade sayısı yeterli mi?
   - paper win rate / avg return / drawdown eşikleri geçiyor mu?

3. **Operational pass**:
   - monitoring gün sayısı yeterli mi?
   - son günlerde BLOCK kararı çok mu?

Sonra deterministik stage:

- Research fail:
  - edge_score yoksa → `HOLD` (kanıt yetersiz)
  - edge_score var ama zayıf → `REJECT`
- Research güçlü, paper yok:
  - edge_score ≥ `min_edge_score_for_paper` → `PROMOTE_TO_PAPER`
  - aksi → `CANDIDATE`
- Paper var ama paper/operasyon yetersiz → `KEEP_IN_PAPER`
- Research + paper + operasyon geçildi → `APPROVED`

## Çıktılar

Varsayılan çıktı klasörü: `outputs/experiments`

1. Markdown rapor:
   - `strategy_promotion_report.md`
2. CSV özet:
   - `strategy_promotion_summary.csv`
3. JSON diagnostic:
   - `strategy_promotion_report.json`

Rapor bölümleri:

- Promotion-ready (`PROMOTE_TO_PAPER`)
- Paper’da kalsın (`KEEP_IN_PAPER`)
- Approved
- Rejected
- Hold
- Uyarılar
- Önerilen sonraki aksiyonlar

## Nasıl Çalıştırılır?

### Minimal (research-only)

```bash
python -m src.strategy_promotion_engine
```

Bu komut:

- `outputs/experiments/scenario_runs_summary.csv` okur
- `outputs/experiments/strategy_promotion_*` çıktıları yazar

### Paper kanıtı ile

```bash
python -m src.strategy_promotion_engine ^
  --paper-state-dir outputs/paper_trading_pipeline ^
  --paper-strategy-name paper_default
```

## Limitasyonlar (v1)

- Paper kanıtı şu an tek bir state dizini için tek “paper strategy” gibi ele alınır.
  Çoklu strateji paper trading için ileride strategy_name bazında ayrıştırma gerekir.
- `edge_ranking.csv` henüz üretilmemişse, scenario özetinden pseudo edge_score üretimi daha kaba kalır.
- `DEMOTE` stage v1’de temel altyapı olarak mevcut; degrade koşulları genişletilebilir.

