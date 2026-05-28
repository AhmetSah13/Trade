"""
Tez terfi (thesis promotion) CLI.

Deney veya senaryo özet CSV'sinden bir satır seçip aktif tez olarak kaydeder.
Otomatik sıralama veya manuel filtre (--universe, --strategy_mode, --holding_days, --stop_loss) desteklenir.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .thesis_registry import archive_thesis, get_default_thesis_path, get_history_dir, save_active_thesis
from .research_memory import log_research_run
from .promotion_decision import build_promotion_decision, save_promotion_decision
from .strategy_version import get_version_bundle

logger = logging.getLogger(__name__)

# Farklı CSV'lerdeki sütun adları eşlemesi: iç isim -> olası CSV sütun adları
COL_UNIVERSE = "universe"
COL_TICKER_FILE = "ticker_file"
COL_STRATEGY_MODE = "strategy_mode"
COL_HOLDING_DAYS = "holding_days"
COL_STOP_LOSS = "stop_loss"
COL_VALIDATION_EXCESS = "validation_excess_vs_spy"
COL_VALIDATION_TRADES = "validation_total_trades"
COL_VALIDATION_CUMRET = "validation_cumulative_return"
COL_EXPERIMENT_NAME = "experiment_name"
COL_WIN_RATE = "win_rate"
COL_BREAKOUT_LOOKBACK = "breakout_lookback"
COL_VOLUME_SPIKE_MULTIPLIER = "volume_spike_multiplier"

COLUMN_ALIASES = {
    COL_UNIVERSE: ["universe_name", "universe_label"],
    COL_TICKER_FILE: ["ticker_file"],
    COL_STRATEGY_MODE: ["strategy_mode"],
    COL_HOLDING_DAYS: ["holding_days"],
    COL_STOP_LOSS: ["stop_loss"],
    COL_VALIDATION_EXCESS: ["validation_excess_vs_spy"],
    COL_VALIDATION_TRADES: ["validation_total_trades"],
    COL_VALIDATION_CUMRET: ["validation_cumulative_return"],
    COL_EXPERIMENT_NAME: ["experiment_name"],
    COL_WIN_RATE: ["win_rate"],
    COL_BREAKOUT_LOOKBACK: ["breakout_lookback"],
    COL_VOLUME_SPIKE_MULTIPLIER: ["volume_spike_multiplier"],
}


def _resolve_column(df: pd.DataFrame, logical_name: str) -> Optional[str]:
    """
    CSV'deki gerçek sütun adını bulur.
    logical_name COL_* sabitlerinden biri; aliases listesinde ilk bulunan sütun döner.
    """
    aliases = COLUMN_ALIASES.get(logical_name, [logical_name])
    for alias in aliases:
        if alias in df.columns:
            return alias
    return None


def _normalize_universe_value(val: str) -> str:
    """Evren etiketinden tickers_ önekini kaldırır (tickers_semiconductors -> semiconductors)."""
    if not val or not isinstance(val, str):
        return ""
    s = val.strip()
    return s.replace("tickers_", "", 1) if s.startswith("tickers_") else s


def _normalize_universe_from_row(row: pd.Series, df: pd.DataFrame) -> str:
    """Bir satırdan evren etiketini türetir: universe_name varsa onu, yoksa universe_label veya ticker_file stem."""
    col_uname = _resolve_column(df, COL_UNIVERSE)
    if col_uname and pd.notna(row.get(col_uname)):
        return _normalize_universe_value(str(row[col_uname]))
    for c in ["universe_label", "universe_name"]:
        if c in df.columns and pd.notna(row.get(c)):
            return _normalize_universe_value(str(row[c]))
    ticker_file = row.get("ticker_file") or row.get(COL_TICKER_FILE)
    if pd.notna(ticker_file):
        stem = Path(str(ticker_file)).stem
        return _normalize_universe_value(stem)
    return ""


def _build_thesis_from_row(
    row: pd.Series,
    df: pd.DataFrame,
    source_experiment_file: str,
    source_config_file: Optional[str] = None,
    source_runner: Optional[str] = None,
) -> Dict[str, Any]:
    """Tek bir DataFrame satırından tez sözlüğü oluşturur."""
    ts = datetime.now(timezone.utc).isoformat()
    exp_col = _resolve_column(df, COL_EXPERIMENT_NAME)
    thesis_name = str(row[exp_col]).strip() if exp_col else "promoted_thesis"

    ticker_file_col = _resolve_column(df, COL_TICKER_FILE)
    strategy_col = _resolve_column(df, COL_STRATEGY_MODE)
    h_col = _resolve_column(df, COL_HOLDING_DAYS)
    s_col = _resolve_column(df, COL_STOP_LOSS)

    validation_metrics: Dict[str, Any] = {}
    for key, col in [
        (COL_VALIDATION_EXCESS, _resolve_column(df, COL_VALIDATION_EXCESS)),
        (COL_VALIDATION_TRADES, _resolve_column(df, COL_VALIDATION_TRADES)),
        (COL_VALIDATION_CUMRET, _resolve_column(df, COL_VALIDATION_CUMRET)),
        (COL_WIN_RATE, _resolve_column(df, COL_WIN_RATE)),
    ]:
        if col and col in row.index and pd.notna(row.get(col)):
            try:
                validation_metrics[key] = float(row[col])
            except (TypeError, ValueError):
                validation_metrics[key] = row[col]

    version_bundle = get_version_bundle()

    bl_col = _resolve_column(df, COL_BREAKOUT_LOOKBACK)
    vm_col = _resolve_column(df, COL_VOLUME_SPIKE_MULTIPLIER)
    thesis = {
        "thesis_name": thesis_name,
        "status": "active",
        "universe": _normalize_universe_from_row(row, df),
        "ticker_file": str(row[ticker_file_col]).strip() if ticker_file_col else "",
        "strategy_mode": str(row[strategy_col]).strip() if strategy_col else "",
        "holding_days": int(float(row[h_col])) if h_col else 10,
        "stop_loss": float(row[s_col]) if s_col else 0.05,
        "promotion_timestamp": ts,
        "source_experiment_file": source_experiment_file,
        "validation_metrics": validation_metrics,
    }
    if bl_col and bl_col in row.index and pd.notna(row.get(bl_col)):
        try:
            thesis["breakout_lookback"] = int(float(row[bl_col]))
        except (TypeError, ValueError):
            pass
    if vm_col and vm_col in row.index and pd.notna(row.get(vm_col)):
        try:
            thesis["volume_spike_multiplier"] = float(row[vm_col])
        except (TypeError, ValueError):
            pass
    thesis.update(version_bundle)
    if source_config_file:
        thesis["source_config_file"] = source_config_file
    if source_runner:
        thesis["notes"] = f"Kaynak: {source_runner}"
    return thesis


def _rank_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Otomatik sıralama: validation_excess_vs_spy öncelikli, düşük trade sayısı cezalandırılır,
    validation_cumulative_return ikincil, win_rate yardımcı.
    Sıralanmış DataFrame döner (en iyi ilk satır).
    """
    vex = _resolve_column(df, COL_VALIDATION_EXCESS)
    vtr = _resolve_column(df, COL_VALIDATION_TRADES)
    vcr = _resolve_column(df, COL_VALIDATION_CUMRET)
    wr = _resolve_column(df, COL_WIN_RATE)

    if not vex:
        raise ValueError(
            "Sıralama için gerekli sütun bulunamadı: 'validation_excess_vs_spy'. "
            "CSV'de validation_excess_vs_spy veya eşdeğeri olmalıdır."
        )

    out = df.copy()
    out["_vex"] = pd.to_numeric(out[vex], errors="coerce")
    out["_vtr"] = pd.to_numeric(out[vtr], errors="coerce").fillna(0)
    out["_vcr"] = pd.to_numeric(out[vcr], errors="coerce") if vcr else 0.0
    out["_wr"] = pd.to_numeric(out[wr], errors="coerce").fillna(0) if wr else 0.0

    # Çok düşük trade sayısı cezası: 5'in altı güvenilir değil
    MIN_TRADES = 5
    out["_trade_penalty"] = out["_vtr"].apply(lambda x: 0 if x >= MIN_TRADES else -1)

    # Önce trade cezası (yüksek iyi), sonra validation_excess (yüksek iyi), sonra validation_cumulative_return, sonra win_rate
    out = out.sort_values(
        by=["_trade_penalty", "_vex", "_vcr", "_wr"],
        ascending=[False, False, False, False],
    )
    return out.drop(columns=[c for c in out.columns if c.startswith("_")], errors="ignore")


def _filter_rows(
    df: pd.DataFrame,
    universe: Optional[str],
    strategy_mode: Optional[str],
    holding_days: Optional[int],
    stop_loss: Optional[float],
) -> pd.DataFrame:
    """Manuel filtre argümanlarına göre satırları daraltır."""
    out = df
    if universe is not None and universe.strip():
        target = universe.strip().lower()

        def _row_universe_matches(r: pd.Series) -> bool:
            norm = _normalize_universe_from_row(r, df)
            return norm.lower() == target

        out = out[out.apply(_row_universe_matches, axis=1)]
    if strategy_mode is not None and strategy_mode.strip():
        scol = _resolve_column(df, COL_STRATEGY_MODE)
        if scol:
            out = out[
                out[scol].astype(str).str.strip().str.lower() == strategy_mode.strip().lower()
            ]
    if holding_days is not None:
        hcol = _resolve_column(df, COL_HOLDING_DAYS)
        if hcol:
            out = out[pd.to_numeric(out[hcol], errors="coerce") == int(holding_days)]
    if stop_loss is not None:
        scol = _resolve_column(df, COL_STOP_LOSS)
        if scol:
            out = out[abs(pd.to_numeric(out[scol], errors="coerce") - float(stop_loss)) < 1e-6]
    return out


def promote_from_csv(
    input_path: str | Path,
    universe: Optional[str] = None,
    strategy_mode: Optional[str] = None,
    holding_days: Optional[int] = None,
    stop_loss: Optional[float] = None,
    output_thesis_path: Optional[Path] = None,
    research_base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    CSV'den tez adayı seçer (filtre veya otomatik sıralama) ve aktif tez olarak kaydeder.
    Tek satır seçilmeli; yoksa veya çok satır kalırsa ValueError.
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Özet CSV bulunamadı: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"CSV boş: {path}")

    # Manuel filtre verilmişse uygula
    has_filter = any(
        x is not None and (str(x).strip() if isinstance(x, str) else True)
        for x in (universe, strategy_mode, holding_days, stop_loss)
    )
    ranked_for_logging: Optional[pd.DataFrame] = None

    if has_filter:
        filtered = _filter_rows(df, universe, strategy_mode, holding_days, stop_loss)
        if len(filtered) == 0:
            raise ValueError(
                "Filtreye uyan satır yok. "
                f"universe={universe!r}, strategy_mode={strategy_mode!r}, "
                f"holding_days={holding_days!r}, stop_loss={stop_loss!r}"
            )
        if len(filtered) > 1:
            raise ValueError(
                f"Filtreye uyan birden fazla satır var ({len(filtered)}). "
                "Daha spesifik filtre verin veya tek satır kalacak şekilde --universe, "
                "--strategy_mode, --holding_days, --stop_loss kullanın."
            )
        row = filtered.iloc[0]
        selected_df = filtered
        # Sıralama/araştırma hafızası için tüm df üzerinde otomatik sıralamayı da deneyelim (başarısız olabilir).
        try:
            ranked_for_logging = _rank_candidates(df)
        except ValueError:
            ranked_for_logging = None
    else:
        ranked = _rank_candidates(df)
        row = ranked.iloc[0]
        selected_df = ranked
        ranked_for_logging = ranked

    # Kaynak config dosyası CSV'de varsa kullan
    source_config_file = None
    if "source_config_file" in df.columns and len(selected_df) > 0:
        sc = selected_df.iloc[0].get("source_config_file")
        if pd.notna(sc) and str(sc).strip():
            source_config_file = str(sc).strip()

    thesis = _build_thesis_from_row(
        row,
        df,
        source_experiment_file=str(path),
        source_config_file=source_config_file,
    )

    active_path = output_thesis_path or get_default_thesis_path()
    save_active_thesis(thesis, path=active_path)

    # History arşivi: aktif tez dosyasının bulunduğu klasörün altında history/ kullan.
    history_dir = get_history_dir(base_dir=active_path.parent)
    archive_thesis(thesis, history_dir=history_dir)

    # Araştırma hafızası kaydı: top candidate'lar + promoted tez
    top_candidates: list[dict] = []
    vex_col = _resolve_column(df, COL_VALIDATION_EXCESS)
    vtr_col = _resolve_column(df, COL_VALIDATION_TRADES)
    mode_col = _resolve_column(df, COL_STRATEGY_MODE)
    h_col = _resolve_column(df, COL_HOLDING_DAYS)
    s_col = _resolve_column(df, COL_STOP_LOSS)
    vcr_col = _resolve_column(df, COL_VALIDATION_CUMRET)
    wr_col = _resolve_column(df, COL_WIN_RATE)

    bl_col_log = _resolve_column(df, COL_BREAKOUT_LOOKBACK)
    vm_col_log = _resolve_column(df, COL_VOLUME_SPIKE_MULTIPLIER)
    if ranked_for_logging is not None and vex_col and vtr_col and mode_col and h_col and s_col:
        head = ranked_for_logging.head(5)
        for idx, (_, rrow) in enumerate(head.iterrows(), start=1):
            try:
                cand = {
                    "rank": idx,
                    "universe": _normalize_universe_from_row(rrow, df),
                    "strategy_mode": str(rrow[mode_col]).strip(),
                    "holding_days": int(float(rrow[h_col])),
                    "stop_loss": float(rrow[s_col]),
                    "validation_excess_vs_spy": float(rrow[vex_col]),
                    "validation_total_trades": float(rrow[vtr_col]),
                }
                if bl_col_log and bl_col_log in rrow.index and pd.notna(rrow.get(bl_col_log)):
                    cand["breakout_lookback"] = int(float(rrow[bl_col_log]))
                if vm_col_log and vm_col_log in rrow.index and pd.notna(rrow.get(vm_col_log)):
                    cand["volume_spike_multiplier"] = float(rrow[vm_col_log])
                top_candidates.append(cand)
            except Exception:  # pylint: disable=broad-except
                continue

    # Research memory JSON kaydı
    try:
        log_research_run(
            source_csv=str(path),
            source_runner="promote_thesis",
            row_count=len(df),
            top_candidates=top_candidates,
            promoted_thesis_name=thesis.get("thesis_name"),
            base_dir=research_base_dir,
        )
    except Exception:  # pylint: disable=broad-except
        logger.exception("Research memory kaydı yazılırken hata oluştu.")

    # Promotion decision Markdown raporu
    try:
        decision = build_promotion_decision(
            thesis=thesis,
            source_csv=str(path),
            source_runner="promote_thesis",
            ranked_df=ranked_for_logging,
            excess_col=vex_col,
            trades_col=vtr_col,
            cumret_col=vcr_col,
            winrate_col=wr_col,
            manual_filter_used=has_filter,
            filter_params={
                "universe": universe,
                "strategy_mode": strategy_mode,
                "holding_days": holding_days,
                "stop_loss": stop_loss,
            },
        )
        save_promotion_decision(decision)
    except Exception:  # pylint: disable=broad-except
        logger.exception("Promotion karar raporu yazılırken hata oluştu.")
    return thesis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deney özet CSV'sinden tez terfi ettirir; aktif tez dosyasını günceller.",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Deney/senaryo özet CSV dosyası (örn. outputs/experiments/scenario_runs_summary.csv).",
    )
    parser.add_argument(
        "--universe",
        type=str,
        default=None,
        help="Manuel filtre: evren adı (örn. semiconductors).",
    )
    parser.add_argument(
        "--strategy_mode",
        type=str,
        default=None,
        help="Manuel filtre: strateji modu (örn. breakout_and_volume).",
    )
    parser.add_argument(
        "--holding_days",
        type=int,
        default=None,
        help="Manuel filtre: holding_days değeri.",
    )
    parser.add_argument(
        "--stop_loss",
        type=float,
        default=None,
        help="Manuel filtre: stop_loss değeri (örn. 0.05).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Aktif tez YAML dosya yolu (varsayılan: theses/active_thesis.yaml).",
    )
    return parser.parse_args()


def main() -> int:
    from .utils import setup_logging
    setup_logging()
    args = parse_args()

    output_path = Path(args.output) if args.output else get_default_thesis_path()

    try:
        thesis = promote_from_csv(
            input_path=args.input,
            universe=args.universe,
            strategy_mode=args.strategy_mode,
            holding_days=args.holding_days,
            stop_loss=args.stop_loss,
            output_thesis_path=output_path,
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"Hata: {e}", file=sys.stderr)
        return 1

    # History arşiv dosya yolunu deterministik biçimde tahmin edip gösterelim.
    # (Çakışma durumunda archive_thesis _n2 ekleyebilir; bu durumda dosya adı değişebilir,
    # ancak arşiv klasörü doğru kalır.)
    history_dir = get_history_dir(base_dir=output_path.parent)
    print("Tez terfi edildi.\n")
    print(f"  Tez adı           : {thesis['thesis_name']}")
    print(f"  Kaynak dosya     : {thesis['source_experiment_file']}")
    print(f"  Evren            : {thesis['universe']}")
    print(f"  Ticker dosyası   : {thesis['ticker_file']}")
    print(f"  Strateji modu    : {thesis['strategy_mode']}")
    print(f"  holding_days     : {thesis['holding_days']}")
    print(f"  stop_loss        : {thesis['stop_loss']}")
    print(f"  Validation metrikleri : {thesis.get('validation_metrics', {})}")
    print(f"\nAktif tez dosyası : {output_path}")
    print(f"Tez history klasörü: {history_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
