from __future__ import annotations

import re
from pathlib import Path

READ_ONLY_BANNER = (
    "Salt okunur araştırma sınıflandırması · Yatırım tavsiyesi değildir · "
    "Emir yok · Broker bağlantısı yok"
)

TAB_OVERVIEW = "Genel Bakış"
TAB_SCORES = "Skorlar"
TAB_INTEGRITY = "Veri Güvenilirliği"
TAB_OBSERVATIONS = "Gözlemler"

DASHBOARD_TABS = [TAB_OVERVIEW, TAB_SCORES, TAB_INTEGRITY, TAB_OBSERVATIONS]

LABEL_DISPLAY_TR = {
    "Candidate": "Aday",
    "Watchlist": "İzleme",
    "Avoid": "Kaçın",
    "Insufficient Data": "Yetersiz Veri",
}

FACTOR_DISPLAY_TR = {
    "relative_momentum_score": "Göreli Momentum",
    "trend_quality_score": "Trend Kalitesi",
    "risk_volatility_score": "Risk / Volatilite",
    "liquidity_score": "Likidite",
    "pullback_extension_score": "Geri Çekilme / Uzanım",
}

MISSING_FACTOR_DISPLAY_TR = {
    "relative_momentum_60": "60G Göreli Momentum",
    "relative_momentum_20": "20G Göreli Momentum",
    "volatility_20": "20G Volatilite",
    "avg_volume_20": "20G Ortalama Hacim",
    "distance_trend_ma": "Trend MA Uzaklığı",
    "pullback_5": "5G Geri Çekilme",
}

ALLOWED_NEGATION_PHRASES = (
    "yatırım tavsiyesi değildir",
    "tavsiyesi değildir",
)

FORBIDDEN_UI_TERMS = [
    "buy",
    "sell",
    "recommendation",
    "al ",
    "sat ",
    " tavsiye",
    "tavsiye ",
    "işlem aç",
    "işlem kapat",
    "hemen gir",
    "kazanç potansiyeli",
    "garanti",
    "edge kanıtlandı",
    "en iyi hisseler",
    "portföy dağılımı",
    "pozisyon boyutu",
    "undervalued",
    "overvalued",
    "ucuz",
    "pahalı",
    "alınabilir",
    "değerinin altında",
]


def display_label(label: str) -> str:
    return LABEL_DISPLAY_TR.get(str(label), str(label))


def display_label_with_canonical(label: str) -> str:
    canonical = str(label)
    translated = display_label(canonical)
    if translated == canonical:
        return canonical
    return f"{translated} ({canonical})"


def display_factor(factor: str) -> str:
    return FACTOR_DISPLAY_TR.get(str(factor), str(factor).replace("_", " ").title())


def display_missing_factor(factor: str) -> str:
    return MISSING_FACTOR_DISPLAY_TR.get(str(factor), str(factor).replace("_", " ").title())


def sanitize_for_forbidden_scan(payload: str) -> str:
    lowered = payload.lower()
    for phrase in ALLOWED_NEGATION_PHRASES:
        lowered = lowered.replace(phrase, " ")
    return lowered


def _term_matches(lowered: str, term: str) -> bool:
    normalized = term.strip()
    if normalized in {"al", "sat"}:
        return re.search(rf"\b{re.escape(normalized)}\b", lowered) is not None
    padded = f" {lowered} "
    return term in padded


def find_forbidden_ui_language(payload: str) -> list[str]:
    lowered = sanitize_for_forbidden_scan(payload)
    found: list[str] = []
    for term in FORBIDDEN_UI_TERMS:
        if _term_matches(lowered, term):
            found.append(term.strip())
    return found


def find_forbidden_ui_language_in_views() -> list[str]:
    return find_forbidden_ui_language(collect_dashboard_view_source())


def collect_dashboard_view_source() -> str:
    root = Path(__file__).resolve().parent
    paths = list(root.glob("views/*.py")) + [root / "app.py"]
    return "\n".join(path.read_text(encoding="utf-8") for path in paths if path.exists())
