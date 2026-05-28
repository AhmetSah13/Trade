"""
Tez kaydı (thesis registry) modülü.

Aktif tezin tek kaynak olarak diske yazılması ve okunması için formal API.
Monitör ve terfi (promotion) bu modülü kullanır.

Bu modül aynı zamanda tez yaşam döngüsü (lifecycle) işlemlerini destekler:
- Terfi edilen tezleri `theses/history/` altına arşivleme
- Tarihçeyi listeleme
- History içinden seçilen bir tezi aktif teze rollback etme
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Varsayılan aktif tez dosya yolu (proje köküne göre)
DEFAULT_THESIS_DIR = Path(__file__).resolve().parent.parent / "theses"
DEFAULT_ACTIVE_THESIS_FILENAME = "active_thesis.yaml"
DEFAULT_HISTORY_DIRNAME = "history"


def get_default_thesis_path() -> Path:
    """Aktif tez dosyasının varsayılan tam yolunu döndürür."""
    return DEFAULT_THESIS_DIR / DEFAULT_ACTIVE_THESIS_FILENAME


def get_history_dir(base_dir: Optional[Path] = None) -> Path:
    """
    Tez history klasörünü döndürür.

    base_dir verilirse (örn. testlerde) onun altındaki history kullanılır.
    Varsayılan: <proje_kökü>/theses/history
    """
    root = Path(base_dir) if base_dir is not None else DEFAULT_THESIS_DIR
    return root / DEFAULT_HISTORY_DIRNAME


def thesis_exists(path: Optional[Path] = None) -> bool:
    """Belirtilen yolda (veya varsayılan yolda) tez dosyası var mı kontrol eder."""
    p = Path(path) if path is not None else get_default_thesis_path()
    return p.is_file()


def _get_valid_strategy_modes() -> tuple:
    """config.settings'ten geçerli strateji modlarını alır."""
    try:
        from config.settings import VALID_STRATEGY_MODES
        return VALID_STRATEGY_MODES
    except ImportError:
        return (
            "breakout_only",
            "breakout_and_trend",
            "breakout_and_volume",
            "volume_and_trend",
            "breakout_volume_trend",
        )


def validate_thesis_dict(thesis_dict: Dict[str, Any]) -> None:
    """
    Tez sözlüğünün şemasını doğrular.
    Eksik veya geçersiz alan varsa ValueError fırlatır; sessiz kabul yok.
    """
    if not isinstance(thesis_dict, dict):
        raise ValueError("Tez verisi bir sözlük (dict) olmalıdır.")

    required = [
        "thesis_name",
        "status",
        "universe",
        "ticker_file",
        "strategy_mode",
        "holding_days",
        "stop_loss",
        "promotion_timestamp",
        "source_experiment_file",
        "validation_metrics",
    ]
    missing = [k for k in required if k not in thesis_dict]
    if missing:
        raise ValueError(f"Tezde zorunlu alanlar eksik: {missing}")

    # thesis_name, status, universe, ticker_file: boş olmayan string
    for key in ("thesis_name", "status", "universe", "ticker_file"):
        val = thesis_dict.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Tez alanı '{key}' boş olmayan string olmalıdır; alınan: {type(val)}")

    # strategy_mode: geçerli modlardan biri
    mode = (thesis_dict.get("strategy_mode") or "").strip().lower()
    valid_modes = _get_valid_strategy_modes()
    if mode not in valid_modes:
        raise ValueError(
            f"Tez alanı 'strategy_mode' şunlardan biri olmalıdır: {valid_modes}; alınan: {mode!r}"
        )

    # holding_days: sayısal, tamsayı benzeri
    h = thesis_dict.get("holding_days")
    try:
        h_int = int(h)
        if h_int != float(h) if isinstance(h, float) else True:
            pass
    except (TypeError, ValueError):
        raise ValueError(f"Tez alanı 'holding_days' tamsayı olmalıdır; alınan: {type(h)}")
    if h_int < 1:
        raise ValueError("Tez alanı 'holding_days' en az 1 olmalıdır.")

    # stop_loss: sayısal, 0-1 arası makul
    s = thesis_dict.get("stop_loss")
    try:
        s_float = float(s)
    except (TypeError, ValueError):
        raise ValueError(f"Tez alanı 'stop_loss' sayısal olmalıdır; alınan: {type(s)}")
    if not (0 < s_float < 1):
        raise ValueError("Tez alanı 'stop_loss' 0 ile 1 arasında olmalıdır.")

    # promotion_timestamp: string (ISO veya okunabilir)
    ts = thesis_dict.get("promotion_timestamp")
    if not isinstance(ts, str) or not ts.strip():
        raise ValueError("Tez alanı 'promotion_timestamp' boş olmayan string olmalıdır.")

    # source_experiment_file: string
    src = thesis_dict.get("source_experiment_file")
    if not isinstance(src, str) or not src.strip():
        raise ValueError("Tez alanı 'source_experiment_file' boş olmayan string olmalıdır.")

    # validation_metrics: sözlük benzeri
    vm = thesis_dict.get("validation_metrics")
    if not isinstance(vm, dict):
        raise ValueError(
            f"Tez alanı 'validation_metrics' sözlük (dict) olmalıdır; alınan: {type(vm)}"
        )


def _import_yaml() -> Any:
    try:
        import yaml
    except ImportError:
        raise ImportError("YAML desteği için PyYAML gerekir: pip install pyyaml") from None
    return yaml


def load_thesis_file(path: Path) -> Dict[str, Any]:
    """
    Belirtilen tez YAML dosyasını okur, doğrular ve sözlük olarak döndürür.
    Dosya yoksa FileNotFoundError; format/şema hatasında ValueError fırlatır.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Tez dosyası bulunamadı: {p}")
    yaml = _import_yaml()
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        raise ValueError("Tez dosyası boş veya geçersiz YAML.")
    validate_thesis_dict(data)
    return data


def _dump_thesis_yaml(thesis: Dict[str, Any], path: Path) -> Path:
    """Tez sözlüğünü YAML olarak yazar (önceden validate edilmelidir)."""
    yaml = _import_yaml()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(thesis, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
    return path


def _sanitize_filename_part(text: str) -> str:
    """History dosya adı için filesystem-safe ve okunabilir parça üretir."""
    s = str(text).strip() if text is not None else ""
    if not s:
        return "unknown"
    bad = '<>:"/\\\\|?*'
    for ch in bad:
        s = s.replace(ch, "-")
    s = s.replace(" ", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("._-") or "unknown"


def build_history_filename(thesis_dict: Dict[str, Any]) -> str:
    """
    History dosya adını deterministik, okunabilir ve güvenli şekilde üretir.

    Biçim:
      <promotion_timestamp>_<universe>_<strategy_mode>_h<holding_days>_sl<stoploss>.yaml

    stop_loss etiketi: sl050 -> 0.05 (binde cinsinden 3 hane).
    """
    validate_thesis_dict(thesis_dict)
    ts = _sanitize_filename_part(thesis_dict.get("promotion_timestamp", ""))
    universe = _sanitize_filename_part(thesis_dict.get("universe", ""))
    mode = _sanitize_filename_part(thesis_dict.get("strategy_mode", ""))
    h = int(thesis_dict.get("holding_days"))
    sl = float(thesis_dict.get("stop_loss"))
    sl_tag = f"{int(round(sl * 1000)):03d}"
    return f"{ts}_{universe}_{mode}_h{h}_sl{sl_tag}.yaml"


def archive_thesis(
    thesis_dict: Dict[str, Any],
    history_dir: Optional[Path] = None,
) -> Path:
    """
    Tezi `theses/history/` altına arşivler.

    Basit ve sağlam yaklaşım:
    - Dosya adı `build_history_filename` ile üretilir.
    - Çakışma olursa _n2/_n3 eklenerek üzerine yazma engellenir.
    - Arşiv kopyasında `archived_at` alanı eklenir ve `status` 'archived' yapılır.
    """
    validate_thesis_dict(thesis_dict)
    hist_dir = Path(history_dir) if history_dir is not None else get_history_dir()
    hist_dir.mkdir(parents=True, exist_ok=True)

    base_name = build_history_filename(thesis_dict)
    target = hist_dir / base_name
    if target.exists():
        stem = target.stem
        suffix = 2
        while True:
            cand = hist_dir / f"{stem}_n{suffix}.yaml"
            if not cand.exists():
                target = cand
                break
            suffix += 1

    archived = dict(thesis_dict)
    archived["archived_at"] = datetime.now(timezone.utc).isoformat()
    archived["status"] = "archived"
    _dump_thesis_yaml(archived, target)
    logger.info("Tez arşivlendi: %s", target)
    return target


def list_thesis_history(history_dir: Optional[Path] = None) -> List[Path]:
    """History klasöründeki tez dosyalarını (yeni -> eski) listeler."""
    hist_dir = Path(history_dir) if history_dir is not None else get_history_dir()
    if not hist_dir.exists():
        return []
    return sorted(hist_dir.glob("*.yaml"), key=lambda p: p.name, reverse=True)


def set_active_thesis_from_file(
    thesis_file_path: Path,
    active_path: Optional[Path] = None,
    history_dir: Optional[Path] = None,
    archive_current_active: bool = True,
) -> Path:
    """
    Bir tez YAML dosyasını yükler, doğrular ve aktif tez olarak yazar.

    Güvenlik:
    - archive_current_active=True ise, mevcut aktif tez varsa önce history'e arşivlenir.
    """
    active_file = Path(active_path) if active_path is not None else get_default_thesis_path()

    if archive_current_active and active_file.exists():
        try:
            current = load_thesis_file(active_file)
            archive_thesis(current, history_dir=history_dir)
        except Exception:
            logger.exception("Mevcut aktif tez arşivlenemedi (rollback öncesi).")

    selected = load_thesis_file(Path(thesis_file_path))
    selected_active = dict(selected)
    selected_active["status"] = "active"
    _dump_thesis_yaml(selected_active, active_file)
    logger.info("Aktif tez güncellendi: %s", active_file)
    return active_file


def rollback_to_thesis(
    path_or_name: str,
    active_path: Optional[Path] = None,
    history_dir: Optional[Path] = None,
) -> Path:
    """
    History içinden seçilen bir tez ile aktif tezi günceller (rollback).

    - path_or_name bir dosya yolu ise doğrudan kullanılır.
    - Değilse history klasöründe dosya adı veya stem'e göre aranır.
      Birden fazla eşleşme varsa ValueError.
    """
    hist_dir = Path(history_dir) if history_dir is not None else get_history_dir()

    candidate = Path(path_or_name)
    if candidate.exists():
        return set_active_thesis_from_file(
            thesis_file_path=candidate,
            active_path=active_path,
            history_dir=history_dir,
            archive_current_active=True,
        )

    if not hist_dir.exists():
        raise FileNotFoundError(f"History klasörü bulunamadı: {hist_dir}")

    matches = [
        p
        for p in hist_dir.glob("*.yaml")
        if p.name == path_or_name or p.stem == path_or_name
    ]
    if not matches:
        raise FileNotFoundError(f"History içinde eşleşen tez bulunamadı: {path_or_name}")
    if len(matches) > 1:
        raise ValueError(
            f"Birden fazla history dosyası eşleşti ({len(matches)}). Tam dosya adı veya yol verin."
        )
    return set_active_thesis_from_file(
        thesis_file_path=matches[0],
        active_path=active_path,
        history_dir=history_dir,
        archive_current_active=True,
    )

def load_active_thesis(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """
    Aktif tez dosyasını YAML'dan okur ve doğrulanmış sözlük olarak döndürür.
    Dosya yoksa None döner. Dosya varsa ama geçersizse ValueError fırlatır.
    """
    p = Path(path) if path is not None else get_default_thesis_path()
    if not p.exists():
        logger.debug("Tez dosyası bulunamadı: %s", p)
        return None
    return load_thesis_file(p)


def save_active_thesis(thesis: Dict[str, Any], path: Optional[Path] = None) -> Path:
    """
    Tez sözlüğünü doğrular ve YAML olarak diske yazar.
    Klasör yoksa oluşturulur. Yazılan dosya yolu döndürülür.
    """
    validate_thesis_dict(thesis)
    p = Path(path) if path is not None else get_default_thesis_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    _dump_thesis_yaml(thesis, p)
    logger.info("Aktif tez kaydedildi: %s", p)
    return p
