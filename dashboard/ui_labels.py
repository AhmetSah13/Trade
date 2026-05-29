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

READ_ONLY_SCOPE_TR = {
    "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE": (
        "Emir yok · Broker yok · Execution yok · Live gate yok"
    ),
}

PIT_STATUS_TR = {
    "LOCAL_SNAPSHOT_ONLY": "Yalnızca yerel snapshot",
    "NOT_CONTROLLED": "Tam kontrol edilmemiş",
}

SURVIVORSHIP_STATUS_TR = {
    "NOT_CONTROLLED": "Tam kontrol edilmemiş",
}

PIT_MODE_TR = {
    "local_snapshot": "Yerel snapshot",
    "historical_membership_file": "Tarihsel üyelik dosyası",
}

FORWARD_STATUS_TR = {
    "TRACKING": "İzleniyor",
    "PENDING": "Bekliyor",
    "COMPLETED": "Tamamlandı",
    "MISSING_DATA": "Veri eksik",
    "INSUFFICIENT_DATA_AT_ENTRY": "Başlangıçta yetersiz veri",
    "NO_COMPLETED_OBSERVATIONS_YET": "Henüz tamamlanmış gözlem yok",
}

SAMPLE_NOTE_TR = {
    "NO_COMPLETED_OBSERVATIONS_YET": "Henüz tamamlanmış gözlem yok",
    "SMALL_SAMPLE": "Küçük örneklem",
    "OK_SAMPLE": "Yeterli örneklem",
}

FUNDAMENTAL_INPUT_STATUS_TR = {
    "MISSING_INPUT_FILE": "Temel veri girdi dosyası bulunamadı",
    "DISABLED": "Temel veri katmanı devre dışı",
    "AVAILABLE": "Girdi dosyası mevcut",
}

FUNDAMENTAL_DATA_STATUS_TR = {
    "AVAILABLE": "Mevcut",
    "PARTIAL": "Kısmi",
    "MISSING": "Eksik",
}

DATA_FRESHNESS_TR = {
    "FRESH": "Taze",
    "STALE": "Bayat",
}

DATA_QUALITY_STATUS_TR = {
    "OK": "Uygun",
    "INSUFFICIENT_DATA": "Yetersiz veri",
}

BENCHMARK_FLAG_TR = {
    "BENCHMARK_CONTEXT_NORMAL": "Benchmark bağlamı normal",
}

UNIVERSE_DISPLAY_TR = {
    "S&P 500 local scoring subset": "S&P 500 yerel skorlama alt kümesi",
    "local scoring subset": "yerel skorlama alt kümesi",
}

UNIVERSE_NOTE_TR = {
    (
        "Configured as sp500; scored tickers reflect the currently available local "
        "market-data subset, not the full index membership."
    ): (
        "sp500 olarak yapılandırıldı; skorlanan ticker'lar tam endeks üyeliğini değil, "
        "yerelde mevcut piyasa verisi alt kümesini yansıtır."
    ),
}

MODEL_LIMITATION_TR = {
    "Read-only research classification; not investment advice.": (
        "Salt okunur araştırma sınıflandırması; yatırım tavsiyesi değildir."
    ),
    "Read-only classification model for research inspection.": (
        "Araştırma incelemesi için salt okunur sınıflandırma modeli."
    ),
    "Uses OHLCV and benchmark context only.": "Yalnızca OHLCV ve benchmark bağlamı kullanır.",
    "Historical factor values do not prove future performance.": (
        "Tarihsel faktör değerleri gelecekteki davranışı kanıtlamaz."
    ),
    "Historical factor values do not prove future behavior.": (
        "Tarihsel faktör değerleri gelecekteki davranışı kanıtlamaz."
    ),
    "Data quality and survivorship effects can affect scores.": (
        "Veri kalitesi ve survivorship etkileri skorları etkileyebilir."
    ),
    "Scores depend on local data availability and quality.": (
        "Skorlar yerel veri erişilebilirliği ve kalitesine bağlıdır."
    ),
    "Fundamental data is read-only enrichment and does not affect final_score or labels.": (
        "Temel veri salt okunur zenginleştirmedir; final skor veya etiketleri etkilemez."
    ),
    "Optional local input file; no network fetch is performed during export.": (
        "Opsiyonel yerel girdi dosyası; export sırasında ağ isteği yapılmaz."
    ),
    "Missing metrics are reported explicitly and are not imputed.": (
        "Eksik metrikler açıkça raporlanır ve doldurulmaz."
    ),
}

PIT_REPORT_TEXT_TR = {
    "Current universe is a local static snapshot.": "Mevcut evren yerel statik bir snapshot'tır.",
    "Historical index membership is not available.": "Tarihsel endeks üyeliği mevcut değil.",
    "Results may contain survivorship bias.": "Sonuçlar survivorship önyargısı içerebilir.",
    "This does not demonstrate full historical point-in-time reconstruction.": (
        "Bu, tam tarihsel point-in-time yeniden inşasını göstermez."
    ),
    "Add a historical index membership dataset with ticker and as_of_date columns.": (
        "ticker ve as_of_date kolonları içeren tarihsel endeks üyelik veri seti ekleyin."
    ),
    "Set universe_tracking.point_in_time_mode to historical_membership_file when ready.": (
        "Hazır olduğunuzda universe_tracking.point_in_time_mode değerini "
        "historical_membership_file olarak ayarlayın."
    ),
    "Document universe_as_of_date for each research run.": (
        "Her araştırma çalıştırması için universe_as_of_date değerini belgeleyin."
    ),
}

FACTOR_DESCRIPTION_TR = {
    "Compares ticker momentum with benchmark momentum over the configured windows.": (
        "Ticker momentumunu yapılandırılmış pencerelerde benchmark momentumu ile karşılaştırır."
    ),
    "Summarizes trend alignment using momentum and distance from the trend moving average.": (
        "Momentum ve trend hareketli ortalamadan uzaklık ile trend uyumunu özetler."
    ),
    "Scores realized volatility on a relative basis within the selected universe.": (
        "Seçili evren içinde gerçekleşen volatiliteyi göreli olarak skorlar."
    ),
    "Reflects price and average-volume requirements for reliable inspection.": (
        "Güvenilir inceleme için fiyat ve ortalama hacim gereksinimlerini yansıtır."
    ),
    "Describes whether the ticker is extended or balanced versus recent trend context.": (
        "Ticker'ın son trend bağlamına göre uzanım veya dengede olup olmadığını açıklar."
    ),
}

LABEL_RULE_TR = {
    "Top-ranked classification with sufficient score, acceptable data quality, liquidity support, and no major warning.": (
        "Yeterli skor, kabul edilebilir veri kalitesi, likidite desteği ve majör uyarı olmadan üst sıra sınıflandırma."
    ),
    "Mixed or constrained classification that may include strong individual factors with offsetting constraints.": (
        "Güçlü tekil faktörlerin dengeleyici kısıtlarla birlikte görülebildiği karma/kısıtlı sınıflandırma."
    ),
    "Weak classification caused by low score, weak factor mix, limiting liquidity, or quality constraints.": (
        "Düşük skor, zayıf faktör karışımı, sınırlayıcı likidite veya kalite kısıtlarından kaynaklanan zayıf sınıflandırma."
    ),
    "Required OHLCV or factor inputs are incomplete, so a reliable score is not produced.": (
        "Gerekli OHLCV veya faktör girdileri eksik olduğu için güvenilir skor üretilmez."
    ),
}

NORMALIZATION_METHOD_TR = {
    "Cross-sectional percentile rank within the selected universe.": (
        "Seçili evren içinde kesit yüzdelik sıralama."
    ),
}

BENCHMARK_FLAG_DESCRIPTION_TR = {
    "Benchmark momentum and volatility do not trigger any caution flag in this read-only context model.": (
        "Benchmark momentum ve volatilitesi bu salt okunur bağlam modelinde uyarı bayrağı tetiklemez."
    ),
}

EXPLANATION_PHRASE_TR = {
    "Relative momentum is strong versus benchmark.": "Göreli momentum benchmark'a göre güçlü.",
    "Relative momentum is weak versus benchmark.": "Göreli momentum benchmark'a göre zayıf.",
    "Trend quality is strong.": "Trend kalitesi güçlü.",
    "Trend quality is weak.": "Trend kalitesi zayıf.",
    "Liquidity support is strong within this universe.": "Likidite desteği bu evren içinde güçlü.",
    "Volatility profile is comparatively controlled.": "Volatilite profili görece kontrollü.",
    "Pullback/extension balance is comparatively favorable.": "Geri çekilme/uzanım dengesi görece olumlu.",
    "Pullback/extension balance is less favorable.": "Geri çekilme/uzanım dengesi daha az olumlu.",
    "Volatility penalty keeps this name under closer review.": (
        "Volatilite cezası bu ismi daha yakın inceleme altında tutar."
    ),
    "Liquidity is a limiting factor.": "Likidite sınırlayıcı bir faktör.",
    "Top-ranked cross-sectional profile with acceptable data quality and liquidity.": (
        "Kabul edilebilir veri kalitesi ve likidite ile üst sıra kesit profili."
    ),
    "Liquidity is below the model requirement for this read-only classification.": (
        "Likidite, bu salt okunur sınıflandırma için model gereksiniminin altında."
    ),
    "High-ranking classification is held back by a major data quality warning.": (
        "Üst sıra sınıflandırma majör bir veri kalitesi uyarısı nedeniyle geri tutuldu."
    ),
    "High relative momentum is offset by elevated volatility.": (
        "Yüksek göreli momentum, yükselmiş volatilite ile dengeleniyor."
    ),
    "High-scoring profile, but at least one factor or warning keeps it outside Candidate.": (
        "Yüksek skor profili; ancak en az bir faktör veya uyarı Aday dışında tutuyor."
    ),
    "High-scoring watchlist profile within the selected universe.": (
        "Seçili evren içinde yüksek skorlu izleme profili."
    ),
    "Mixed factor profile in the selected universe.": "Seçili evren içinde karma faktör profili.",
    "Low cross-sectional score in the selected universe.": "Seçili evrende düşük kesit skoru.",
    "Missing OHLCV data prevents this ticker from receiving a reliable score.": (
        "Eksik OHLCV verisi bu ticker için güvenilir skor üretilmesini engeller."
    ),
    "Missing OHLCV data prevents a reliable read-only score.": (
        "Eksik OHLCV verisi güvenilir salt okunur skor üretilmesini engeller."
    ),
    "Available OHLCV history is shorter than the required factor windows.": (
        "Mevcut OHLCV geçmişi gerekli faktör pencerelerinden kısa."
    ),
    "Not enough OHLCV history is available for the required factor windows.": (
        "Gerekli faktör pencereleri için yeterli OHLCV geçmişi yok."
    ),
    "Required factor inputs are incomplete for this ticker.": (
        "Bu ticker için gerekli faktör girdileri eksik."
    ),
    "Reliable score could not be produced from the available OHLCV data.": (
        "Mevcut OHLCV verisinden güvenilir skor üretilemedi."
    ),
    "Weak relative momentum profile in the selected universe.": (
        "Seçili evrende zayıf göreli momentum profili."
    ),
    "Weak trend quality profile in the selected universe.": (
        "Seçili evrende zayıf trend kalitesi profili."
    ),
    "Weak risk/volatility profile in the selected universe.": (
        "Seçili evrende zayıf risk/volatilite profili."
    ),
    "Relative momentum versus benchmark is supportive.": "Benchmark'a göre göreli momentum destekleyici.",
    "Trend quality is supportive.": "Trend kalitesi destekleyici.",
    "Risk/volatility profile is supportive.": "Risk/volatilite profili destekleyici.",
    "Liquidity profile is supportive.": "Likidite profili destekleyici.",
    "Pullback/extension balance is supportive.": "Geri çekilme/uzanım dengesi destekleyici.",
    "Relative momentum versus benchmark is a limiting factor.": (
        "Benchmark'a göre göreli momentum sınırlayıcı bir faktör."
    ),
    "Trend quality is a limiting factor.": "Trend kalitesi sınırlayıcı bir faktör.",
    "Risk/volatility profile is a limiting factor.": "Risk/volatilite profili sınırlayıcı bir faktör.",
    "Liquidity profile is a limiting factor.": "Likidite profili sınırlayıcı bir faktör.",
    "Pullback/extension balance is a limiting factor.": "Geri çekilme/uzanım dengesi sınırlayıcı bir faktör.",
}

EXPLANATION_FRAGMENT_TR = {
    "Weak ": "Zayıf ",
    "relative momentum": "göreli momentum",
    "trend quality": "trend kalitesi",
    "risk/volatility": "risk/volatilite",
    " profile in the selected universe.": " profili (seçili evren).",
}

FUNDAMENTAL_METRIC_TR = {
    "fundamental_data_status": "Temel veri durumu",
    "has_fundamental_data": "Temel veri var",
    "as_of_date": "Tarih",
    "source": "Kaynak",
    "market_cap": "Piyasa değeri",
    "pe_ratio": "F/K",
    "forward_pe": "İleri F/K",
    "price_to_sales": "F/S",
    "price_to_book": "F/Defter",
    "revenue_growth": "Gelir büyümesi",
    "eps_growth": "EPS büyümesi",
    "gross_margin": "Brüt marj",
    "operating_margin": "Faaliyet marjı",
    "free_cash_flow_yield": "Serbest nakit akışı verimi",
    "debt_to_equity": "Borç/Özsermaye",
    "roe": "Özkaynak karlılığı",
    "missing_fundamental_fields": "Eksik alanlar",
}


def _lookup(mapping: dict[str, str], value: object) -> str:
    text = "" if value is None else str(value)
    return mapping.get(text, text)


def display_read_only_scope(value: object) -> str:
    return _lookup(READ_ONLY_SCOPE_TR, value)


def display_pit_status(value: object) -> str:
    return _lookup(PIT_STATUS_TR, value)


def display_survivorship_status(value: object) -> str:
    return _lookup(SURVIVORSHIP_STATUS_TR, value)


def display_pit_mode(value: object) -> str:
    return _lookup(PIT_MODE_TR, value)


def display_forward_status(value: object) -> str:
    return _lookup(FORWARD_STATUS_TR, value)


def display_sample_note(value: object) -> str:
    return _lookup(SAMPLE_NOTE_TR, value)


def display_fundamental_input_status(value: object) -> str:
    return _lookup(FUNDAMENTAL_INPUT_STATUS_TR, value)


def display_fundamental_data_status(value: object) -> str:
    return _lookup(FUNDAMENTAL_DATA_STATUS_TR, value)


def display_data_freshness_status(value: object) -> str:
    return _lookup(DATA_FRESHNESS_TR, value)


def display_data_quality_status(value: object) -> str:
    return _lookup(DATA_QUALITY_STATUS_TR, value)


def display_benchmark_flag(value: object) -> str:
    return _lookup(BENCHMARK_FLAG_TR, value)


def display_universe_display_name(value: object) -> str:
    text = "" if value is None else str(value)
    return UNIVERSE_DISPLAY_TR.get(text, text)


def display_universe_note(value: object) -> str:
    text = "" if value is None else str(value)
    return UNIVERSE_NOTE_TR.get(text, text)


def display_model_limitation(value: object) -> str:
    return _lookup(MODEL_LIMITATION_TR, value)


def display_pit_report_text(value: object) -> str:
    return _lookup(PIT_REPORT_TEXT_TR, value)


def display_factor_description(value: object) -> str:
    return _lookup(FACTOR_DESCRIPTION_TR, value)


def display_label_rule(value: object) -> str:
    return _lookup(LABEL_RULE_TR, value)


def display_normalization_method(value: object) -> str:
    return _lookup(NORMALIZATION_METHOD_TR, value)


def display_benchmark_flag_description(value: object) -> str:
    return _lookup(BENCHMARK_FLAG_DESCRIPTION_TR, value)


def display_fundamental_metric(value: object) -> str:
    return _lookup(FUNDAMENTAL_METRIC_TR, value)


def display_explanation_text(value: object) -> str:
    if value is None:
        return ""
    result = str(value)
    for english, turkish in EXPLANATION_PHRASE_TR.items():
        result = result.replace(english, turkish)
    for english, turkish in EXPLANATION_FRAGMENT_TR.items():
        result = result.replace(english, turkish)
    return result


def display_text_list(values: list[str] | None, mapper) -> list[str]:
    return [mapper(value) for value in (values or [])]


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
