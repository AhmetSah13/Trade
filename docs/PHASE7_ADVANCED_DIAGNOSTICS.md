# Phase 7: Advanced Diagnostics & Attribution

Stratejinin **neden** böyle performans gösterdiğini anlamak için tanılama katmanı. Mevcut çıktıları analiz eder; simülasyon çalıştırmaz.

## Amaç

- Hangi trade’ler getiriye en çok / en az katkı yaptı?
- Hangi drawdown bölümleri en derin / en uzun?
- Sonuçlar birkaç aykırı trade’e mi bağlı?
- Performans ticker, exit_reason, holding süresi bazında nasıl dağılıyor?
- Getiri geniş tabanlı mı yoksa kırılgan mı?

## Modül

**src/diagnostics_analysis.py**

- `trade_contribution_analysis(trade_df)` → katkı sıralaması + top_5 / top_10 payı
- `drawdown_episode_analysis(equity_df)` → zirve–dip–toparlanma bölümleri
- `performance_breakdown_analysis(trade_df)` → ticker / exit_reason / holding_days_bucket dağılımı
- `outlier_dependency_analysis(trade_df)` → top 1/3/5/10 payı, hariç bırakılmış getiri, konsantrasyon
- `run_full_diagnostics(...)` → tüm analizleri çalıştırıp CSV yazar; eksik dosyada ilgili analizi atlar

## 1) Trade contribution analysis

**Girdi:** trade_history.csv (veya getiri sütunu içeren trade tablosu).

**Çıktı:** trade_contributions.csv  
Kolonlar: ticker, entry_date, exit_date, realized_return, realized_pnl (varsa), contribution_rank, contribution_sign, holding_days, exit_reason.

- Getiri sütunu: `realized_return`, `return_pct` veya `return`; yoksa entry/exit fiyatından türetilir.
- contribution_rank: getiriye göre azalan sıra (1 = en yüksek katkı).
- contribution_sign: positive / negative.
- **Özet:** top_5_trade_contribution_share, top_10_trade_contribution_share (mutlak getiri payı).

Böylece en çok katkı yapan ve en çok zarar yazan trade’ler ve konsantrasyon görülür.

## 2) Drawdown episode analysis

**Girdi:** daily_equity_curve.csv (date, equity).

**Çıktı:** drawdown_episodes.csv  
Kolonlar: episode_id, peak_date, trough_date, recovery_date, drawdown_pct, drawdown_days, recovery_days, recovered_flag.

- Zirve: bölüm öncesi equity zirvesi.
- Dip: zirveden sonraki minimum.
- Toparlanma: equity’nin tekrar zirve seviyesine geldiği ilk gün; gelmediyse recovery_date boş, recovered_flag False.
- **Özet:** max_drawdown_episode_depth, average_drawdown_duration, unrecovered_drawdown_count.

min_drawdown_pct (varsayılan 0.01) altındaki düşüşler bölüm sayılır.

## 3) Performance breakdown analysis

**Girdi:** trade_history.csv.

**Çıktı:** performance_breakdowns.csv  
Kolonlar: breakdown_type, breakdown_value, total_trades, win_rate, average_return, median_return, cumulative_return.

- **breakdown_type:** ticker, exit_reason, holding_days_bucket.
- **holding_days_bucket:** 1-3, 4-7, 8-14, 15+.

Hangi ticker, çıkış sebebi ve tutma süresi diliminin ne kadar iyi/kötü performans gösterdiği okunur.

## 4) Outlier dependency analysis

**Girdi:** trade_history.csv.

**Çıktı:** outlier_dependency.csv  
Metrikler: top_1_share, top_3_share, top_5_share, top_10_share, return_excluding_top_1, return_excluding_top_3, return_excluding_top_5, concentration_ratio.

- **top_k_share:** getirileri mutlak değerce sıralayıp en yüksek k trade’in toplam getirisinin, tüm mutlak getiriler toplamına oranı.
- **return_excluding_top_k:** en iyi k trade çıkarıldığında kalanların çarpımsal getirisi.
- **concentration_ratio:** top_5_share ile aynı (konsantrasyon göstergesi).

Top_share yüksek ve return_excluding_top_5 çok düşükse performans birkaç trade’e kırılgandır.

## 5) Full diagnostics runner

`run_full_diagnostics(trade_history_path=..., daily_equity_curve_path=..., results_dir=..., experiment_id=...)`:

- trade_history ve daily_equity_curve yolları verilmezse outputs/paper_trading altında veya results_dir içinde aranır.
- Eksik dosya varsa ilgili analiz atlanır, summary["notes"]’a not eklenir; çökmez.
- Tüm CSV’ler results_dir altına yazılır; diagnostics_summary.csv özet ve notları içerir.

## Çıktı dosyaları

| Dosya | İçerik |
|-------|--------|
| trade_contributions.csv | Trade bazlı katkı sıralaması |
| drawdown_episodes.csv | Drawdown bölümleri |
| performance_breakdowns.csv | Ticker / exit_reason / holding bucket dağılımı |
| outlier_dependency.csv | Aykırı bağımlılık metrikleri |
| diagnostics_summary.csv | Run özeti ve notlar |

Konum: outputs/research_results/ (veya verilen results_dir).

## Opsiyonel görselleştirme

Matplotlib ile (hafif, opsiyonel):

- `plot_drawdown_episodes(equity_df, episodes_df, output_path)` → equity + drawdown aralıkları
- `plot_trade_contribution_histogram(contributions_df, output_path)` → getiri histogramı
- `plot_breakdown_bar_chart(breakdown_df, output_path)` → breakdown bar
- `plot_outlier_dependency_curve(outlier_df, output_path)` → top-k pay eğrisi

Grafikler outputs/research_results/plots/ altına kaydedilir.

## Yorumlama

- **top_5_trade_contribution_share** yüksek → getiri birkaç trade’e bağlı; kırılganlık riski.
- **return_excluding_top_5** çok düşük veya negatif → strateji “birkaç şanslı trade” olmadan zayıf.
- **unrecovered_drawdown_count** > 0 → henüz toparlanmamış drawdown bölümleri var.
- **breakdown:** Hangi exit_reason ve holding bucket karlı; hangi ticker’lar zayıf, buna göre filtre veya pozisyon büyüklüğü gözden geçirilir.
