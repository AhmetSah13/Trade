# -*- coding: utf-8 -*-
"""
Monitoring snapshot üzerinden kural tabanlı operasyonel içgörü üretimi.
Trading / seçim / risk davranışını değiştirmez; yalnızca analiz metni üretir.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .monitoring_snapshot import DEFAULT_REPORTS_DIR, _safe_float, _safe_int

logger = logging.getLogger(__name__)

STATUS_ORDER = {"healthy": 0, "watch": 1, "warning": 2, "critical": 3}

INSIGHTS_LOG_COLUMNS: Tuple[str, ...] = (
    "run_id",
    "signal_date",
    "status",
    "headline",
    "tier1_count",
    "tier2_count",
    "tier3_count",
    "selected_position_count",
    "throttle_multiplier",
    "top_strategy_by_weight",
    "primary_pattern",
    "primary_action_item",
)

__all__ = [
    "build_monitoring_insights",
    "derive_monitoring_status",
    "generate_monitoring_headline",
    "derive_summary_bullets",
    "derive_risk_insights",
    "derive_adaptive_insights",
    "derive_strategy_insights",
    "derive_tier_insights",
    "derive_trend_insights",
    "derive_action_items",
    "derive_detected_patterns",
    "load_monitoring_history_csv",
    "render_monitoring_insights_markdown",
    "append_monitoring_insights_log_csv",
    "write_monitoring_insights_artifacts",
    "write_monitoring_insights_safe",
]


def _max_status(a: str, b: str) -> str:
    return a if STATUS_ORDER.get(a, 0) >= STATUS_ORDER.get(b, 0) else b


def _snap_tiers(snapshot: Mapping[str, Any]) -> Tuple[int, int, int]:
    ts = snapshot.get("tier_summary") or {}
    return (
        _safe_int(ts.get("tier1_count"), 0),
        _safe_int(ts.get("tier2_count"), 0),
        _safe_int(ts.get("tier3_count"), 0),
    )


def _snap_exec(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    return dict(snapshot.get("execution_summary") or {})


def _snap_risk(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    return dict(snapshot.get("risk_summary") or {})


def _snap_adaptive(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    return dict(snapshot.get("adaptive_summary") or {})


def _snap_strategy(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    return dict(snapshot.get("strategy_summary") or {})


def derive_monitoring_status(snapshot: Mapping[str, Any]) -> str:
    """Kural tabanlı en kötü durum; eksik alanlarda sağlam."""
    status = "healthy"
    t1, t2, t3 = _snap_tiers(snapshot)
    ex = _snap_exec(snapshot)
    rk = _snap_risk(snapshot)
    ad = _snap_adaptive(snapshot)
    ss = _snap_strategy(snapshot)
    sc = snapshot.get("signal_counts") or {}
    prob = snapshot.get("probation_summary") or {}
    sh = snapshot.get("shadow_summary") or {}

    sel = _safe_int(ex.get("selected_position_count"), 0)
    mult = _safe_float(rk.get("throttle_multiplier"), 1.0) or 1.0
    dd = _safe_float(rk.get("current_drawdown"))
    halt = bool(rk.get("halt_mode_active"))
    rej_sum = (
        _safe_int(rk.get("risk_rejections_sector"), 0)
        + _safe_int(rk.get("risk_rejections_correlation"), 0)
        + _safe_int(rk.get("risk_rejections_pattern"), 0)
    )
    cap_bad = bool(rk.get("post_risk_weight_cap_enabled")) and rk.get("post_risk_weight_cap_feasible") is False
    sizing_bad = bool(rk.get("risk_sizing_enabled")) and rk.get("risk_sizing_applied") is False
    conf = _safe_float(ad.get("adaptive_confidence"))
    total_sig = _safe_int(sc.get("total_signal_rows"), 0)

    if mult < 0.4 or halt:
        status = _max_status(status, "critical")
    if dd is not None and dd > 0.25:
        status = _max_status(status, "critical")
    if (
        sel == 0
        and t1 > 0
        and (halt or mult < 0.6 or (bool(rk.get("risk_engine_enabled")) and rej_sum >= 8))
    ):
        status = _max_status(status, "critical")

    if mult < 0.7:
        status = _max_status(status, "warning")
    if conf is not None and conf < 0.25 and bool(ad.get("adaptive_enabled")):
        status = _max_status(status, "warning")
    for _n, w in (ss.get("strategy_risk_budget_weights") or {}).items():
        fw = _safe_float(w, 0.0) or 0.0
        if fw > 0.85:
            status = _max_status(status, "warning")
            break
    if t1 == 0 and total_sig > 0 and (t2 + t3) >= max(15, total_sig // 2):
        status = _max_status(status, "warning")
    if cap_bad:
        status = _max_status(status, "warning")

    if t1 > 0 and t2 > t1 * 2:
        status = _max_status(status, "watch")
    rar = _safe_float(rk.get("recent_avg_return"))
    if rar is not None and rar < -0.005:
        status = _max_status(status, "watch")
    if sizing_bad:
        status = _max_status(status, "watch")
    if (
        bool(sh.get("shadow_enabled"))
        and _safe_int(sh.get("shadow_selected_count"), 0) > 0
        and t1 <= 2
        and t2 >= 5
    ):
        status = _max_status(status, "watch")
    if bool(prob.get("probation_enabled")) and _safe_int(prob.get("probation_selected_count"), 0) > 0 and t1 <= 2:
        status = _max_status(status, "watch")

    return status


def generate_monitoring_headline(snapshot: Mapping[str, Any], status: str) -> str:
    t1, t2, t3 = _snap_tiers(snapshot)
    ex = _snap_exec(snapshot)
    rk = _snap_risk(snapshot)
    mult = _safe_float(rk.get("throttle_multiplier"), 1.0) or 1.0
    sel = _safe_int(ex.get("selected_position_count"), 0)
    sc = snapshot.get("signal_counts") or {}
    total_sig = _safe_int(sc.get("total_signal_rows"), 0)
    halt = bool(rk.get("halt_mode_active"))

    if status == "critical":
        if halt:
            return "Durum kritik: durdurma (halt) sinyali aktif görünüyor; onay hattını ve risk durumunu önceliklendirin."
        if mult < 0.4:
            return "Durum kritik: risk throttle sermaye kullanımını güçlü şekilde kısıyor."
        if sel == 0 and t1 > 0:
            return "Durum kritik: Tier 1 adaylar var ancak seçilen pozisyon yok; risk veya seçim katmanı akışı sıkışmış olabilir."
        return "Durum kritik: risk veya sermaye tarafında belirgin baskı var."

    if status == "warning":
        if mult < 0.7:
            return "Sistem temkinli moda yakın; throttle sermaye tahsisini düşürüyor."
        if t1 == 0 and total_sig > 0:
            return "Tradable Tier 1 üretilmedi; aday sinyal yüksek ama yürütülebilir kapılar baskın olabilir."
        return "Dikkat: yapılandırma veya risk katmanında gözden geçirme gerektiren sinyaller var."

    if status == "watch":
        if t2 > t1 * 2 and t1 > 0:
            return "İzleme: Tier 2 adayları Tier 1’e göre belirgin yüksek; kapı sıkılığını takip edin."
        return "İzleme: metriklerde hafif sapma veya ikincil risk işaretleri var; rutin kontrol yeterli olabilir."

    if mult >= 0.95 and t1 >= 3:
        return "Sistem sağlıklı görünüyor; Tier 1 üretimi ve throttle tarafı dengeli."
    if t1 == 0 and total_sig == 0:
        return "Bugün ham sinyal satırı yok; veri veya evren tarafını doğrulayın."
    return "Sistem genel olarak normal aralıkta; üretim ve risk göstergeleri tutarlı görünüyor."


def derive_summary_bullets(snapshot: Mapping[str, Any]) -> List[str]:
    out: List[str] = []
    sc = snapshot.get("signal_counts") or {}
    t1, t2, t3 = _snap_tiers(snapshot)
    tot = t1 + t2 + t3
    total_rows = _safe_int(sc.get("total_signal_rows"), 0)
    if total_rows > 0 or tot > 0:
        base = total_rows if total_rows > 0 else tot
        out.append(
            f"Toplam {base} sinyal satırından {t1}’i Tier 1, {t2}’si Tier 2, {t3}’ü Tier 3."
        )

    ex = _snap_exec(snapshot)
    tac = ex.get("total_allocated_capital")
    sel = _safe_int(ex.get("selected_position_count"), 0)
    if tac is not None and sel > 0:
        out.append(
            f"Seçilen {sel} pozisyon için tahsis edilen sermaye toplamı yaklaşık {_fmt_num(tac)}."
        )
    elif sel == 0 and t1 > 0:
        out.append(f"Tier 1 aday sayısı {t1} iken seçilen pozisyon {sel}; seçim veya risk hattını kontrol edin.")

    rk = _snap_risk(snapshot)
    mult = _safe_float(rk.get("throttle_multiplier"), 1.0)
    if mult is not None and mult < 1.0:
        out.append(f"Risk throttle çarpanı {mult:.2f} ile sistem temkinli çalıştı.")

    ad = _snap_adaptive(snapshot)
    base_th = _safe_float(ad.get("baseline_min_breakout_strength"))
    rec_th = _safe_float(ad.get("recommended_min_breakout_strength"))
    if (
        base_th is not None
        and rec_th is not None
        and abs(rec_th - base_th) > 1e-6
        and bool(ad.get("adaptive_enabled"))
    ):
        if rec_th > base_th:
            out.append("Adaptive katman önerilen breakout eşiğini baseline üzerine çekti (daha seçici).")
        else:
            out.append("Adaptive katman önerilen breakout eşiğini baseline altına indirdi (daha toleranslı).")

    ss = _snap_strategy(snapshot)
    top_w = ss.get("top_strategy_by_weight")
    if top_w:
        wmap = ss.get("strategy_weights") or {}
        wv = _safe_float(wmap.get(top_w)) if isinstance(wmap, dict) else None
        if wv is not None:
            out.append(f"En yüksek strateji ağırlığı {top_w} üzerinde yoğunlaştı (yaklaşık {wv:.2f}).")
        else:
            out.append(f"En yüksek strateji ağırlığı {top_w} stratejisinde.")

    if len(out) > 6:
        out = out[:6]
    if not out:
        out.append("Özet: bu çalıştırma için sınırlı ölçüm verisi mevcut.")
    return out


def _fmt_num(x: Any) -> str:
    try:
        v = float(x)
        return f"{v:.4f}"
    except (TypeError, ValueError):
        return str(x)


def derive_risk_insights(snapshot: Mapping[str, Any]) -> List[str]:
    out: List[str] = []
    rk = _snap_risk(snapshot)
    ex = _snap_exec(snapshot)
    t1, _t2, _t3 = _snap_tiers(snapshot)
    sel = _safe_int(ex.get("selected_position_count"), 0)

    mult = _safe_float(rk.get("throttle_multiplier"), 1.0) or 1.0
    if mult < 1.0:
        out.append("Risk throttle sermaye kullanımını belirgin biçimde azaltmış.")

    rej_sum = (
        _safe_int(rk.get("risk_rejections_sector"), 0)
        + _safe_int(rk.get("risk_rejections_correlation"), 0)
        + _safe_int(rk.get("risk_rejections_pattern"), 0)
    )
    if rej_sum > 0:
        out.append(
            f"Risk engine adayların bir kısmını elemiş (sektör/korelasyon/desen toplamı {rej_sum})."
        )

    if bool(rk.get("post_risk_weight_cap_applied")):
        out.append("Risk sonrası ağırlık tavanı uygulandı.")
    if bool(rk.get("post_risk_weight_cap_enabled")) and rk.get("post_risk_weight_cap_feasible") is False:
        out.append("Post-risk weight cap istendi ancak uygulanabilir değildi; kısıt matematiksel olarak sıkışmış olabilir.")

    if bool(rk.get("risk_sizing_enabled")):
        if rk.get("risk_sizing_applied") is True:
            out.append("Risk boyutlandırma devrede ve uygulandı.")
        elif rk.get("risk_sizing_applied") is False:
            out.append("Risk boyutlandırma açık görünüyor ancak uygulanmadı; veri veya koşulları kontrol edin.")

    if bool(rk.get("halt_mode_active")):
        hr = rk.get("halt_reason")
        out.append(f"Durdurma (halt) modu aktif{': ' + str(hr) if hr else ''}.")

    if sel == 0 and t1 > 0 and mult < 1.0:
        out.append("Tier 1 varken seçim boş; throttle veya risk sonrası kısıtlar sermayeyi baskılıyor olabilir.")

    if bool(ex.get("realism_enabled")):
        fr = _safe_float(ex.get("realism_fill_rate"))
        if fr is not None and fr < 0.75:
            out.append(
                "Execution realism, tahsis edilen sermayenin önemli kısmının tam dolmadığını gösteriyor."
            )
        sl = _safe_float(ex.get("realism_avg_slippage_bps"))
        if sl is not None and sl > 25.0:
            out.append("Slipaj maliyeti yükselmiş; edge gerçek dünyada daha zayıf olabilir.")
        rpc = _safe_int(ex.get("realism_rejected_count"), 0)
        if rpc > 0:
            out.append(f"Yürütüm simülasyonunda {rpc} pozisyon düşük fill nedeniyle reddedildi.")

    return out


def derive_adaptive_insights(snapshot: Mapping[str, Any]) -> List[str]:
    out: List[str] = []
    ad = _snap_adaptive(snapshot)
    if not bool(ad.get("adaptive_enabled")) and not bool(ad.get("regime_adaptive_enabled")) and not bool(
        ad.get("adaptive_online_enabled")
    ):
        out.append("Adaptive katmanlar bu özet için kapalı veya tanımsız görünüyor.")
        return out

    if bool(ad.get("adaptive_enabled")):
        conf = _safe_float(ad.get("adaptive_confidence"))
        base_th = _safe_float(ad.get("baseline_min_breakout_strength"))
        rec_th = _safe_float(ad.get("recommended_min_breakout_strength"))
        if conf is not None and conf < 0.3:
            out.append("Adaptive güven düşük; eşik değişimini agresif yorumlamayın.")
        elif conf is not None and conf >= 0.5:
            out.append("Adaptive güven orta-üstü; önerilen eşik görece güvenilir.")
        if base_th is not None and rec_th is not None:
            if abs(rec_th - base_th) < 0.02:
                out.append("Önerilen eşik baseline’a yakın; güçlü bir sapma yok.")
            else:
                out.append(
                    f"Önerilen breakout eşiği baseline’dan sapıyor (baseline {base_th:.4f} → öneri {rec_th:.4f})."
                )

    bull = _safe_float(ad.get("bull_threshold"))
    bear = _safe_float(ad.get("bear_threshold"))
    if bull is not None and bear is not None and abs(bull - bear) > 0.03:
        out.append("Bull ve bear rejimlerinde farklı eşikler oluşmuş; rejim duyarlılığı belirgin.")

    if bool(ad.get("adaptive_online_enabled")):
        og = _safe_float(ad.get("online_global_threshold"))
        rec = _safe_float(ad.get("recommended_min_breakout_strength"))
        if og is not None and rec is not None and abs(og - rec) > 0.02:
            out.append("Online adaptive global eşiği statik öneriden ayrışıyor; drift olabilir.")

    return out


def derive_strategy_insights(snapshot: Mapping[str, Any]) -> List[str]:
    out: List[str] = []
    ss = _snap_strategy(snapshot)
    if not bool(ss.get("meta_strategy_enabled")):
        out.append("Meta-strateji katmanı kapalı veya tek strateji modu söz konusu olabilir.")
        return out

    wmap = ss.get("strategy_weights") or {}
    if not isinstance(wmap, dict) or not wmap:
        out.append("Strateji ağırlık haritası boş veya eksik.")
        return out

    vals = [_safe_float(v, 0.0) or 0.0 for v in wmap.values()]
    if vals:
        mx = max(vals)
        mn = min(vals)
        if mx > 0 and (mx - mn) < 0.15:
            out.append("Strateji ağırlıkları birbirine yakın; dağılım dengeli.")
        elif mx >= 0.55:
            out.append("Tek strateji ağırlığı baskın; yoğunlaşma artmış.")

    top_w = ss.get("top_strategy_by_weight")
    top_p = ss.get("top_strategy_by_performance")
    if top_w and top_p and str(top_w) != str(top_p):
        out.append("En yüksek ağırlıklı strateji, son performans lideri ile aynı değil; rotasyon veya gecikme olabilir.")
    elif top_w and top_p:
        out.append("Ağırlık lideri ile performans lideri uyumlu.")

    if bool(ss.get("strategy_risk_budget_enabled")):
        out.append("Strateji risk bütçesi aktif; limitler ağırlık dağılımını şekillendiriyor olabilir.")

    return out


def derive_tier_insights(snapshot: Mapping[str, Any]) -> List[str]:
    out: List[str] = []
    t1, t2, t3 = _snap_tiers(snapshot)
    tot = max(1, t1 + t2 + t3)
    prob = snapshot.get("probation_summary") or {}
    sh = snapshot.get("shadow_summary") or {}

    if t1 / tot < 0.15 and (t1 + t2 + t3) > 5:
        out.append("Tier 1 payı düşük; yürütülebilir üretim sınırlı.")
    if t1 / tot > 0.5:
        out.append("Tier 1 baskın; adayların çoğu yürütülebilir hatta.")

    if t2 > t1 and t1 > 0:
        out.append("Tier 2 adaylar Tier 1’e göre yüksek; tradable kapılar sıkı kalıyor olabilir.")
    if t3 > t1 and t1 > 0:
        out.append("Tier 3 (watchlist) yüksek; sinyal-benzeri akış execution seviyesine tam taşınmamış olabilir.")

    pc = _safe_int(prob.get("probation_selected_count"), 0)
    if bool(prob.get("probation_enabled")) and pc > 0:
        out.append(f"Probation bucket {pc} aday taşıyor; sınırlı sermaye ile Tier 2 yürütümü var.")

    if bool(sh.get("shadow_enabled")) and _safe_int(sh.get("shadow_selected_count"), 0) > 0:
        r5 = _safe_float(sh.get("shadow_portfolio_ret_5d"))
        extra = f" (5g portföy getirisi yaklaşık {_fmt_num(r5)})" if r5 is not None else ""
        out.append(f"Gölge portföy seçimi çalışmış{extra}.")

    if not out:
        out.append("Tier dağılımı bu çalıştırma için tipik sınırlarda.")
    return out


def _parse_hist_float(row: Mapping[str, Any], key: str) -> Optional[float]:
    v = row.get(key)
    if v is None or v == "":
        return None
    return _safe_float(v)


def load_monitoring_history_csv(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """monitoring_key_metrics.csv satırlarını sözlük listesi olarak okur."""
    pth = Path(path) if path else DEFAULT_REPORTS_DIR / "monitoring_key_metrics.csv"
    if not pth.exists() or pth.stat().st_size == 0:
        return []
    try:
        with pth.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except OSError as exc:
        logger.debug("load_monitoring_history_csv: %s", exc)
        return []


def derive_trend_insights(
    snapshot: Mapping[str, Any],
    historical_rows: Optional[Sequence[Mapping[str, Any]]] = None,
) -> List[str]:
    out: List[str] = []
    rows = list(historical_rows or [])
    if not rows:
        return out

    rm = snapshot.get("run_metadata") or {}
    cur_id = str(rm.get("run_id") or "")

    past = rows
    if cur_id and rows and str(rows[-1].get("run_id", "")) == cur_id:
        past = rows[:-1]
    if len(past) < 2:
        return out

    window = past[-5:]

    def _avg(key: str) -> Optional[float]:
        vals = [_parse_hist_float(r, key) for r in window]
        nums = [v for v in vals if v is not None]
        if len(nums) < 2:
            return None
        return sum(nums) / len(nums)

    t1, t2, t3 = _snap_tiers(snapshot)
    cur_t1 = float(t1)
    avg_t1 = _avg("tier1_count")
    if avg_t1 is not None:
        if cur_t1 < avg_t1 * 0.7:
            out.append("Son birkaç çalıştırmaya göre Tier 1 üretimi düşüş eğiliminde.")
        elif cur_t1 > avg_t1 * 1.3:
            out.append("Son birkaç çalıştırmaya göre Tier 1 üretimi artış eğiliminde.")

    cur_sel = float(_safe_int(_snap_exec(snapshot).get("selected_position_count"), 0))
    avg_sel = _avg("selected_position_count")
    if avg_sel is not None and avg_sel > 0:
        if cur_sel < avg_sel * 0.6:
            out.append("Seçilen pozisyon sayısı son ortalamaya göre düşük.")
        elif cur_sel > avg_sel * 1.4:
            out.append("Seçilen pozisyon sayısı son ortalamaya göre yüksek.")

    cur_mult = _safe_float(_snap_risk(snapshot).get("throttle_multiplier"), 1.0) or 1.0
    mults = [_parse_hist_float(r, "throttle_multiplier") for r in window]
    mults_n = [m for m in mults if m is not None]
    if len(mults_n) >= 2:
        prev_avg = sum(mults_n[:-1]) / max(1, len(mults_n) - 1)
        if cur_mult > prev_avg + 0.08:
            out.append("Throttle çarpanı son günlere göre toparlanıyor (daha az kısıt).")
        elif cur_mult < prev_avg - 0.08:
            out.append("Throttle çarpanı son günlere göre sıkılaşıyor.")

    cur_br = _safe_float(_snap_adaptive(snapshot).get("recommended_min_breakout_strength"))
    brs = [_parse_hist_float(r, "recommended_min_breakout_strength") for r in window]
    brs_n = [b for b in brs if b is not None]
    if cur_br is not None and len(brs_n) >= 2:
        br_avg = sum(brs_n) / len(brs_n)
        if cur_br > br_avg + 0.02:
            out.append("Önerilen breakout eşiği yukarı drift ediyor; sistem seçicileşiyor olabilir.")
        elif cur_br < br_avg - 0.02:
            out.append("Önerilen breakout eşiği aşağı drift ediyor.")

    leaders = [str(r.get("top_strategy_by_weight") or "") for r in window if r.get("top_strategy_by_weight")]
    cur_leader = str((_snap_strategy(snapshot).get("top_strategy_by_weight") or ""))
    if cur_leader and leaders.count(cur_leader) < len(leaders) * 0.4:
        out.append("Strateji liderliği son run’lara göre değişmiş olabilir.")

    tac_hist = [_parse_hist_float(r, "total_allocated_capital") for r in window]
    tac_n = [x for x in tac_hist if x is not None]
    cur_tac = _safe_float(_snap_exec(snapshot).get("total_allocated_capital"))
    if cur_tac is not None and len(tac_n) >= 2:
        mt = sum(tac_n) / len(tac_n)
        if cur_tac < mt * 0.75:
            out.append("Tahsis edilen sermaye son ortalamaya göre düşük.")
        elif cur_tac > mt * 1.25:
            out.append("Tahsis edilen sermaye son ortalamaya göre yüksek.")

    return out


def derive_action_items(snapshot: Mapping[str, Any]) -> List[str]:
    out: List[str] = []
    t1, t2, _t3 = _snap_tiers(snapshot)
    ex = _snap_exec(snapshot)
    sel = _safe_int(ex.get("selected_position_count"), 0)
    rk = _snap_risk(snapshot)
    ad = _snap_adaptive(snapshot)
    ss = _snap_strategy(snapshot)

    if sel == 0 and t1 > 0:
        out.append("Risk onay hattı ile portföy seçim çıktısını karşılaştırın.")

    conf = _safe_float(ad.get("adaptive_confidence"))
    if bool(ad.get("adaptive_enabled")) and conf is not None and conf < 0.3:
        out.append("Adaptive güven düşükken eşik değişimini hemen üretime taşımayın; gözlem penceresini uzatın.")

    if t2 > t1 * 2 and t1 > 0:
        out.append("Tier 2 yoğunluğu yüksek; conditional gate kırılımını (tier diagnostics) inceleyin.")

    if bool(ss.get("strategy_risk_budget_enabled")):
        for _n, w in (ss.get("strategy_risk_budget_weights") or {}).items():
            if (_safe_float(w, 0.0) or 0.0) > 0.8:
                out.append("Strateji ağırlık yoğunlaşması için risk bütçesi limitlerini gözden geçirin.")
                break

    mult = _safe_float(rk.get("throttle_multiplier"), 1.0) or 1.0
    if mult < 0.55:
        out.append("Throttle uzun süredir düşükse equity eğrisi ve son getirileri doğrulayın.")

    if bool(rk.get("post_risk_weight_cap_enabled")) and rk.get("post_risk_weight_cap_feasible") is False:
        out.append("Ağırlık tavanı uygulanabilirliği için kısıt setini ve hedef ağırlıkları gözden geçirin.")

    if bool(ex.get("realism_enabled")):
        tr = _safe_float(ex.get("realism_total_filled_capital"))
        tac = _safe_float(ex.get("total_allocated_capital"))
        if tr is not None and tac is not None and tac > 1e-9 and (tr / tac) < 0.8:
            out.append(
                "Tahsis edilen ile gerçekleşen sermaye arasında fark var; volume_ratio ve likidite vekillerini inceleyin."
            )

    u_req = _safe_int(ex.get("requested_position_count"), 0)
    u_rej = _safe_int(ex.get("rejected_position_count"), 0)
    u_red = _safe_int(ex.get("reduced_position_count"), 0)
    if u_req > 0 and u_rej >= max(2, u_req // 2):
        out.append(
            "Birleşik pozisyon kararı yüksek red oranı gösteriyor; guardrail ve risk CSV ile sinyal alanlarını karşılaştırın."
        )
    if u_red >= 3:
        out.append("Birleşik kararda çok sayıda REDUCE var; global sermaye çarpanı ve realism alanlarını kontrol edin.")

    return out


def derive_detected_patterns(snapshot: Mapping[str, Any]) -> List[str]:
    tags: List[str] = []
    t1, t2, t3 = _snap_tiers(snapshot)
    ex = _snap_exec(snapshot)
    rk = _snap_risk(snapshot)
    ad = _snap_adaptive(snapshot)
    ss = _snap_strategy(snapshot)
    prob = snapshot.get("probation_summary") or {}
    sh = snapshot.get("shadow_summary") or {}
    sc = snapshot.get("signal_counts") or {}
    total_sig = _safe_int(sc.get("total_signal_rows"), 0)

    if t2 > t1 * 2 and t1 > 0:
        tags.append("low_tier1_high_tier2")
    if (_safe_float(rk.get("throttle_multiplier"), 1.0) or 1.0) < 1.0:
        tags.append("throttle_active")
    if bool(ad.get("adaptive_enabled")):
        conf = _safe_float(ad.get("adaptive_confidence"))
        if conf is not None and conf < 0.3:
            tags.append("adaptive_low_confidence")
    for _n, w in (ss.get("strategy_risk_budget_weights") or {}).items():
        if (_safe_float(w, 0.0) or 0.0) > 0.8:
            tags.append("strategy_concentration")
            break
    if "strategy_concentration" not in tags:
        wmap = ss.get("strategy_weights") or {}
        if isinstance(wmap, dict):
            for _n, w in wmap.items():
                if (_safe_float(w, 0.0) or 0.0) > 0.65:
                    tags.append("strategy_concentration")
                    break

    sh_r5 = _safe_float(sh.get("shadow_portfolio_ret_5d"))
    if (
        sh_r5 is not None
        and sh_r5 > 0
        and _safe_int(sh.get("shadow_selected_count"), 0) > 0
        and t1 <= max(2, t2 // 3)
    ):
        tags.append("shadow_outperforming_tier1")

    if bool(prob.get("probation_enabled")) and _safe_int(prob.get("probation_selected_count"), 0) > 0:
        tags.append("probation_active")

    if bool(rk.get("post_risk_weight_cap_enabled")) and rk.get("post_risk_weight_cap_feasible") is False:
        tags.append("risk_cap_not_feasible")

    bull = _safe_float(ad.get("bull_threshold"))
    bear = _safe_float(ad.get("bear_threshold"))
    if bull is not None and bear is not None and abs(bull - bear) > 0.03:
        tags.append("regime_split_active")

    if t1 == 0 and total_sig > 0 and (t2 + t3) > 5:
        tags.append("tier1_empty_high_candidates")

    if bool(rk.get("risk_sizing_enabled")) and rk.get("risk_sizing_applied") is False:
        tags.append("risk_sizing_not_applied")

    seen: set[str] = set()
    deduped: List[str] = []
    for t in tags:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    return deduped


def build_monitoring_insights(
    *,
    snapshot: Dict[str, Any],
    historical_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    status = derive_monitoring_status(snapshot)
    headline = generate_monitoring_headline(snapshot, status)
    return {
        "status": status,
        "headline": headline,
        "summary_bullets": derive_summary_bullets(snapshot),
        "risk_insights": derive_risk_insights(snapshot),
        "adaptive_insights": derive_adaptive_insights(snapshot),
        "strategy_insights": derive_strategy_insights(snapshot),
        "tier_insights": derive_tier_insights(snapshot),
        "trend_insights": derive_trend_insights(snapshot, historical_rows),
        "action_items": derive_action_items(snapshot),
        "detected_patterns": derive_detected_patterns(snapshot),
    }


def render_monitoring_insights_markdown(insights: Mapping[str, Any]) -> str:
    lines = [
        "# İzleme içgörüleri",
        "",
        "## Durum",
        "",
        f"- **durum:** {insights.get('status', '—')}",
        "",
        "## Başlık",
        "",
        f"- {insights.get('headline', '—')}",
        "",
        "## Özet",
        "",
    ]
    for b in insights.get("summary_bullets") or []:
        lines.append(f"- {b}")
    if not insights.get("summary_bullets"):
        lines.append("- —")

    def _block(title: str, key: str) -> None:
        lines.extend(["", f"## {title}", ""])
        items = insights.get(key) or []
        if items:
            for x in items:
                lines.append(f"- {x}")
        else:
            lines.append("- —")

    _block("Risk içgörüleri", "risk_insights")
    _block("Adaptive içgörüleri", "adaptive_insights")
    _block("Strateji içgörüleri", "strategy_insights")
    _block("Tier içgörüleri", "tier_insights")
    _block("Trend içgörüleri", "trend_insights")
    _block("Önerilen aksiyonlar", "action_items")
    _block("Tespit edilen örüntüler", "detected_patterns")
    return "\n".join(lines)


def append_monitoring_insights_log_csv(
    insights: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    path: Optional[Path] = None,
) -> Path:
    pth = Path(path) if path else DEFAULT_REPORTS_DIR / "monitoring_insights_log.csv"
    pth.parent.mkdir(parents=True, exist_ok=True)
    rm = snapshot.get("run_metadata") or {}
    ts = snapshot.get("tier_summary") or {}
    es = snapshot.get("execution_summary") or {}
    rk = snapshot.get("risk_summary") or {}
    st = snapshot.get("strategy_summary") or {}
    patterns = list(insights.get("detected_patterns") or [])
    actions = list(insights.get("action_items") or [])
    row = {
        "run_id": rm.get("run_id", ""),
        "signal_date": rm.get("signal_date") or rm.get("effective_date") or "",
        "status": insights.get("status", ""),
        "headline": insights.get("headline", ""),
        "tier1_count": ts.get("tier1_count", 0),
        "tier2_count": ts.get("tier2_count", 0),
        "tier3_count": ts.get("tier3_count", 0),
        "selected_position_count": es.get("selected_position_count", 0),
        "throttle_multiplier": rk.get("throttle_multiplier", ""),
        "top_strategy_by_weight": st.get("top_strategy_by_weight", ""),
        "primary_pattern": patterns[0] if patterns else "",
        "primary_action_item": actions[0] if actions else "",
    }
    write_header = not pth.exists() or pth.stat().st_size == 0
    with pth.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(INSIGHTS_LOG_COLUMNS), extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in INSIGHTS_LOG_COLUMNS})
    return pth


def write_monitoring_insights_artifacts(
    insights: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    *,
    reports_dir: Optional[Path] = None,
    write_csv: bool = True,
) -> Dict[str, Optional[str]]:
    base = Path(reports_dir) if reports_dir else DEFAULT_REPORTS_DIR
    base.mkdir(parents=True, exist_ok=True)
    jp = base / "monitoring_insights.json"
    mp = base / "monitoring_insights.md"
    out: Dict[str, Optional[str]] = {"json": str(jp), "markdown": str(mp), "csv": None}
    payload = dict(insights)
    payload["run_metadata"] = snapshot.get("run_metadata")
    with jp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    mp.write_text(render_monitoring_insights_markdown(insights), encoding="utf-8")
    if write_csv:
        cp = append_monitoring_insights_log_csv(insights, snapshot, base / "monitoring_insights_log.csv")
        out["csv"] = str(cp)
    return out


def write_monitoring_insights_safe(
    *,
    snapshot: Optional[Dict[str, Any]] = None,
    reports_dir: Optional[Path] = None,
    history_csv_path: Optional[Path] = None,
) -> None:
    """Snapshot sonrası içgörü yazar; hata ana akışı bozmaz."""
    if not snapshot:
        return
    try:
        hist_path = Path(history_csv_path) if history_csv_path else DEFAULT_REPORTS_DIR / "monitoring_key_metrics.csv"
        historical = load_monitoring_history_csv(hist_path)
        insights = build_monitoring_insights(snapshot=snapshot, historical_rows=historical)
        write_monitoring_insights_artifacts(
            insights,
            snapshot,
            reports_dir=reports_dir,
            write_csv=True,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Monitoring insights üretilemedi: %s", exc)
