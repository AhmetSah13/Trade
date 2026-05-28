from __future__ import annotations

"""
Paper Trading Monitoring / Diagnostics (v1).

Amaç:
- Paper trading pipeline çıktılarından günlük bir "ne oldu?" raporu üretmek.
- Sinyal hunisi, portföy durumu, risk kararı ve son dönem performansını özetlemek.
- Eksik dosya / şüpheli durumlar için uyarılar oluşturmak.

Bu modül canlı işlem yapmaz; sadece CSV/JSON/Markdown raporları üretir.
"""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import math
import pandas as pd
import yfinance as yf
import yaml

from config.paths import BASELINE_CONFIG
from config.paths import PAPER_TRADING_OUTPUT


def _normalize_yfinance_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    yfinance dönüşündeki MultiIndex kolonları normalize eder.
    Beklenen çıktı: tek seviye kolonlar (Close, High, Low, Open, Volume...)
    """
    if df is None or df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        # Tipik durum: (Price, Ticker) -> ikinci seviyeyi düşür.
        try:
            # Örn: ("Close","SPY"), ("High","SPY") ...
            second_level = set(str(x) for x in df.columns.get_level_values(1))
            if str(ticker).upper() in second_level and len(second_level) == 1:
                out = df.copy()
                out.columns = out.columns.droplevel(1)
                return out
        except Exception:  # noqa: BLE001
            pass
        # Fallback: ikinci seviyeyi zorla düşürmeye çalış
        try:
            out = df.copy()
            out.columns = out.columns.droplevel(1)
            return out
        except Exception:  # noqa: BLE001
            return df
    return df


@dataclass
class PaperMonitorConfig:
    """Paper trading monitoring konfigürasyonu."""

    enable_paper_monitoring: bool = True
    recent_days_short: int = 5
    recent_days_long: int = 20

    # Dosya isimleri (paper_trading_pipeline ile uyumlu)
    signals_today_csv: str = "signals_today.csv"
    portfolio_state_csv: str = "portfolio_state.csv"
    paper_equity_tracker_csv: str = "paper_equity_tracker.csv"
    trade_history_csv: str = "trade_history.csv"
    daily_equity_curve_csv: str = "daily_equity_curve.csv"
    risk_state_history_csv: str = "risk_state_history.csv"

    # Çıktılar
    daily_report_md: str = "daily_monitor_report.md"
    daily_report_json: str = "daily_monitor_report.json"
    monitor_history_csv: str = "monitor_history.csv"


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        v = float(val)
        if math.isnan(v):
            return default
        return v
    except (TypeError, ValueError):
        return default


def _finite_tracker_rows(equity_tracker_df: pd.DataFrame) -> pd.DataFrame:
    """
    Kümülatif getiri için: hem portfolio_value hem spy_value sonlu olan satırlar.
    Eksik (NaN/None) günler yanlış oran üretmesin diye dışarıda bırakılır.
    """
    if equity_tracker_df is None or equity_tracker_df.empty:
        return pd.DataFrame()
    need = {"portfolio_value", "spy_value"}
    if not need.issubset(set(equity_tracker_df.columns)):
        return pd.DataFrame()
    df = equity_tracker_df.copy()
    df["portfolio_value"] = pd.to_numeric(df["portfolio_value"], errors="coerce")
    df["spy_value"] = pd.to_numeric(df["spy_value"], errors="coerce")
    mask = df["portfolio_value"].notna() & df["spy_value"].notna()
    out = df.loc[mask]
    if out.empty:
        return pd.DataFrame()
    if "date" in out.columns:
        out = out.assign(_d=pd.to_datetime(out["date"], errors="coerce"))
        out = out.dropna(subset=["_d"]).sort_values("_d")
        out = out.drop(columns=["_d"], errors="ignore")
    return out


def compute_tracker_performance_metrics(equity_tracker_df: pd.DataFrame) -> Dict[str, float]:
    """
    Normalize edilmiş tracker (veya tutarlı ölçekli seri) için:
    cumulative_return = son_portföy / ilk_portföy - 1
    benchmark_return = son_spy / ilk_spy - 1
    alpha = cumulative_return - benchmark_return

    Yetersiz veya geçersiz veride 0.0 (NaN/None üretilmez).
    """
    rows = _finite_tracker_rows(equity_tracker_df)
    if len(rows) < 2:
        return {
            "cumulative_return": 0.0,
            "benchmark_return": 0.0,
            "alpha": 0.0,
        }
    first_pv = float(rows["portfolio_value"].iloc[0])
    last_pv = float(rows["portfolio_value"].iloc[-1])
    first_spy = float(rows["spy_value"].iloc[0])
    last_spy = float(rows["spy_value"].iloc[-1])
    if first_pv <= 0 or first_spy <= 0:
        return {
            "cumulative_return": 0.0,
            "benchmark_return": 0.0,
            "alpha": 0.0,
        }
    cum = float(last_pv / first_pv - 1.0)
    bench = float(last_spy / first_spy - 1.0)
    return {
        "cumulative_return": cum,
        "benchmark_return": bench,
        "alpha": float(cum - bench),
    }


def _load_position_params() -> Tuple[float, int]:
    """
    baseline.yaml içinden başlangıç sermayesi ve max_positions okur.
    """
    initial_capital = 100_000.0
    max_positions = 5
    try:
        with open(BASELINE_CONFIG, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        pos_cfg = cfg.get("position") or {}
        initial_capital = float(pos_cfg.get("initial_capital", initial_capital))
        max_positions = int(pos_cfg.get("max_positions", max_positions))
    except Exception:  # noqa: BLE001
        pass
    return initial_capital, max(max_positions, 1)


def _fetch_close_for_date(ticker: str, target_day: date) -> Optional[float]:
    """
    Verilen ticker için target_day'e ait en yakın önceki kapanışı döndürür.
    """
    try:
        hist = yf.download(
            tickers=ticker,
            period="1y",
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
        hist = _normalize_yfinance_columns(hist, ticker)
        if hist is None or hist.empty:
            return None
        if "Close" not in hist.columns:
            return None
        idx = pd.to_datetime(hist.index, errors="coerce")
        closes = pd.to_numeric(hist["Close"], errors="coerce")
        df = pd.DataFrame({"date": idx, "close": closes}).dropna()
        if df.empty:
            return None
        day_ts = pd.Timestamp(target_day)
        df = df[df["date"] <= day_ts]
        if df.empty:
            return None
        return float(df.iloc[-1]["close"])
    except Exception as exc:  # noqa: BLE001
        print(f"_fetch_close_for_date exception: ticker={ticker}, day={target_day}, err={exc}")
        return None


def _fetch_close_series_for_range(
    ticker: str,
    start_day: date,
    end_day: date,
) -> Dict[date, float]:
    """
    Verilen tarih aralığında (dahil) günlük kapanış serisini döndürür.
    Sadece gerçekten veri olan (piyasa açık) günler map'e girer.
    """
    print(f"_fetch_close_series_for_range çağrıldı: ticker={ticker}, start_day={start_day}, end_day={end_day}")
    if start_day > end_day:
        print(f"_fetch_close_series_for_range erken çıkış: start_day > end_day ({start_day} > {end_day})")
        return {}
    try:
        yf_start = pd.Timestamp(start_day)
        yf_end = pd.Timestamp(end_day) + pd.Timedelta(days=1)
        print(f"yfinance parametreleri: ticker={ticker}, start={yf_start}, end={yf_end}, interval=1d")
        hist = yf.download(
            tickers=ticker,
            start=yf_start,
            end=yf_end,
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
        hist = _normalize_yfinance_columns(hist, ticker)
        if hist is None:
            print("yfinance dönüşü: hist=None")
        else:
            print(f"yfinance dönüşü shape: {hist.shape}")
            try:
                print(f"yfinance index head(3): {list(hist.index[:3])}")
            except Exception:  # noqa: BLE001
                print("yfinance index head(3): okunamadı")
            try:
                print(f"yfinance ilk 3 satır:\n{hist.head(3)}")
            except Exception:  # noqa: BLE001
                print("yfinance head(3): okunamadı")
        if hist is None or hist.empty or "Close" not in hist.columns:
            print(f"_fetch_close_series_for_range boş/eksik veri: ticker={ticker}")
            return {}
        idx = pd.to_datetime(hist.index, errors="coerce")
        closes = pd.to_numeric(hist["Close"], errors="coerce")
        df = pd.DataFrame({"date": idx, "close": closes}).dropna()
        if df.empty:
            return {}
        out: Dict[date, float] = {}
        for _, row in df.iterrows():
            d = pd.Timestamp(row["date"]).date()
            c = float(row["close"])
            if c > 0:
                out[d] = c
        print(f"_fetch_close_series_for_range sonuç gün sayısı: {len(out)}")
        return out
    except Exception as exc:  # noqa: BLE001
        print(f"_fetch_close_series_for_range exception: ticker={ticker}, err={exc}")
        return {}


def _fetch_exact_close_for_day(ticker: str, target_day: date) -> Optional[float]:
    """
    Sadece target_day'e ait kapanışı döndürür (önceki güne fallback yapmaz).
    """
    series = _fetch_close_series_for_range(ticker, target_day, target_day)
    return series.get(target_day)


def _update_equity_tracker_mark_to_market(
    state_dir: Path,
    cfg: PaperMonitorConfig,
    run_day: Optional[date] = None,
) -> None:
    """
    portfolio_state.csv içindeki açık pozisyonları o günkü kapanışla değerleyip
    paper_equity_tracker.csv dosyasını günceller.
    """
    run_day = run_day or pd.Timestamp.now().date()
    portfolio_path = state_dir / cfg.portfolio_state_csv
    tracker_path = state_dir / cfg.paper_equity_tracker_csv
    portfolio_df = _safe_read_csv(portfolio_path)

    tracker_df = _safe_read_csv(tracker_path)
    initial_capital, max_positions = _load_position_params()
    per_position_notional = initial_capital / float(max_positions)

    # Tracker mevcut tarihleri
    out_df = tracker_df.copy() if tracker_df is not None and not tracker_df.empty else pd.DataFrame(columns=["date", "portfolio_value", "spy_value"])
    if "date" not in out_df.columns:
        out_df = pd.DataFrame(columns=["date", "portfolio_value", "spy_value"])
    existing_dates = set(out_df["date"].astype(str).tolist()) if not out_df.empty else set()
    parsed_dates = pd.to_datetime(out_df["date"], errors="coerce").dropna() if not out_df.empty else pd.Series(dtype="datetime64[ns]")
    last_tracked_day = parsed_dates.max().date() if len(parsed_dates) > 0 else None
    print(f"tracker son tarih: {last_tracked_day}")

    # Backfill başlangıcı: tracker son tarih + 1 gün; tracker boşsa bugün
    start_day = run_day if last_tracked_day is None else (pd.Timestamp(last_tracked_day) + pd.Timedelta(days=1)).date()
    print(f"start_day hesaplandı: tracker_son_tarih={last_tracked_day}, start_day={start_day}, run_day={run_day}")
    if start_day > run_day:
        start_day = run_day

    # Market açık günleri SPY kapanışından türet (hafta sonu/tatil otomatik elenir)
    spy_series = _fetch_close_series_for_range("SPY", start_day, run_day)
    market_days = sorted(spy_series.keys())
    print(f"backfill edilecek günler: {[str(d) for d in market_days]}")

    # Benchmark normalizasyonu için baz gün
    first_tracker_day = None
    if len(parsed_dates) > 0:
        first_tracker_day = parsed_dates.min().date()
    else:
        first_tracker_day = market_days[0] if market_days else run_day

    spy_base = _fetch_close_for_date("SPY", first_tracker_day)
    if spy_base is None or spy_base <= 0:
        spy_base = 1.0

    # Pozisyonları pre-normalize et
    positions: List[Dict[str, Any]] = []
    if portfolio_df is not None and not portfolio_df.empty:
        required = {"ticker", "entry_price"}
        if required.issubset(set(portfolio_df.columns)):
            for _, row in portfolio_df.iterrows():
                ticker = str(row.get("ticker") or "").strip().upper()
                entry_price = _safe_float(row.get("entry_price"), default=0.0)
                if not ticker or entry_price <= 0:
                    continue
                entry_date_val = row.get("entry_date")
                entry_day = None
                if entry_date_val is not None:
                    try:
                        entry_day = pd.Timestamp(entry_date_val).date()
                    except Exception:  # noqa: BLE001
                        entry_day = None
                positions.append({"ticker": ticker, "entry_price": entry_price, "entry_day": entry_day})

    # Gerekli tüm ticker close serilerini tek seferde çek
    ticker_series: Dict[str, Dict[date, float]] = {}
    if market_days:
        for p in positions:
            t = str(p["ticker"])
            if t not in ticker_series:
                ticker_series[t] = _fetch_close_series_for_range(t, market_days[0], market_days[-1])

    # Eksik günleri backfill (SPY'de bar olan günler)
    for day in market_days:
        day_str = str(day)
        if day_str in existing_dates:
            continue

        open_count = 0
        position_value_sum = 0.0
        for p in positions:
            entry_day = p.get("entry_day")
            if entry_day is not None and entry_day > day:
                continue
            close_px = ticker_series.get(str(p["ticker"]), {}).get(day)
            print(f"{day} günü için {p.get('ticker')} close: {close_px}")
            if close_px is None or close_px <= 0:
                # O gün veri yoksa sessizce atla
                continue
            open_count += 1
            position_value_sum += per_position_notional * (float(close_px) / float(p["entry_price"]))

        cash_value = initial_capital - (open_count * per_position_notional)
        portfolio_value_usd = cash_value + position_value_sum
        portfolio_value = float(portfolio_value_usd / initial_capital) if initial_capital > 0 else 1.0

        spy_today = spy_series.get(day)
        spy_value = 1.0
        if spy_today is not None and spy_today > 0 and spy_base > 0:
            spy_value = float(spy_today / spy_base)
        elif "spy_value" in out_df.columns and len(out_df) > 0:
            spy_value = _safe_float(out_df.iloc[-1].get("spy_value"), default=1.0)

        row = {
            "date": day_str,
            "portfolio_value": round(float(portfolio_value), 6),
            "spy_value": round(float(spy_value), 6),
        }
        out_df = pd.concat([out_df, pd.DataFrame([row])], ignore_index=True)
        existing_dates.add(day_str)

    # run_day SPY serisinde yoksa bile (örn. gün içi/henüz kapanış yok),
    # önce run_day exact veri kontrolü yap.
    run_day_str = str(run_day)
    if run_day_str in existing_dates:
        # Sentetik/eski yanlış satır olasılığına karşı run_day'i yeniden değerlendireceğiz.
        out_df = out_df[out_df["date"].astype(str) != run_day_str]
        existing_dates.discard(run_day_str)

    spy_today_exact = _fetch_exact_close_for_day("SPY", run_day)
    if spy_today_exact is None or spy_today_exact <= 0:
        print(f"run_day exact veri yok, tracker'a yazılmayacak: {run_day}")
    else:
        open_count = 0
        position_value_sum = 0.0
        missing_exact = False
        for p in positions:
            entry_day = p.get("entry_day")
            if entry_day is not None and entry_day > run_day:
                continue
            close_px = _fetch_exact_close_for_day(str(p["ticker"]), run_day)
            print(f"{run_day} günü için {p.get('ticker')} close (exact): {close_px}")
            if close_px is None or close_px <= 0:
                missing_exact = True
                continue
            open_count += 1
            position_value_sum += per_position_notional * (float(close_px) / float(p["entry_price"]))

        if missing_exact:
            row = {
                "date": run_day_str,
                "portfolio_value": None,
                "spy_value": None,
                "status": "incomplete",
            }
        else:
            cash_value = initial_capital - (open_count * per_position_notional)
            portfolio_value_usd = cash_value + position_value_sum
            portfolio_value = float(portfolio_value_usd / initial_capital) if initial_capital > 0 else 1.0
            spy_value = float(spy_today_exact / spy_base) if spy_base > 0 else None
            row = {
                "date": run_day_str,
                "portfolio_value": round(float(portfolio_value), 6),
                "spy_value": round(float(spy_value), 6) if spy_value is not None else None,
                "status": "complete",
            }
        out_df = pd.concat([out_df, pd.DataFrame([row])], ignore_index=True)
        existing_dates.add(run_day_str)

    if not out_df.empty:
        out_df["date"] = pd.to_datetime(out_df["date"], errors="coerce")
        out_df = out_df.dropna(subset=["date"]).sort_values("date").drop_duplicates(subset=["date"], keep="last")
        out_df["date"] = out_df["date"].dt.strftime("%Y-%m-%d")
        output_cols = ["date", "portfolio_value", "spy_value"]
        if "status" in out_df.columns:
            output_cols.append("status")
        out_df.to_csv(tracker_path, index=False, columns=output_cols)
        print(f"tracker güncellendi: {len(out_df)} satır")


def _compute_signal_funnel(signals_df: pd.DataFrame) -> Dict[str, int]:
    """
    signals_today.csv içinden sinyal hunisi istatistikleri.
    Beklenen opsiyonel kolonlar:
    - quality_score, selected_flag, rejected_by_capacity, rejected_by_diversification,
      risk_blocked
    """
    if signals_df is None or signals_df.empty:
        return {
            "raw_signals": 0,
            "quality_accepted": 0,
            "quality_rejected": 0,
            "portfolio_selected": 0,
            "portfolio_rejected_capacity": 0,
            "portfolio_rejected_diversification": 0,
            "risk_allowed": 0,
            "risk_blocked": 0,
            "executed_signals": 0,
        }

    n = len(signals_df)
    # raw_signals: kalite öncesini bilemeyiz; v1'de signals_today kalite sonrası kabul edilenlerdir.
    raw_signals = n

    # quality_accepted / rejected: rejection bilgisi JSON'dan daha iyi; burada sadece accepted seviyesini sayabiliyoruz.
    # signals_today kalite filtresini geçenleri içerdiği için:
    quality_accepted = n
    quality_rejected = 0

    portfolio_selected = int(signals_df.get("selected_flag", False).astype(bool).sum()) if "selected_flag" in signals_df.columns else n
    portfolio_rejected_capacity = int(signals_df.get("rejected_by_capacity", False).astype(bool).sum()) if "rejected_by_capacity" in signals_df.columns else 0
    portfolio_rejected_div = int(signals_df.get("rejected_by_diversification", False).astype(bool).sum()) if "rejected_by_diversification" in signals_df.columns else 0

    if "risk_blocked" in signals_df.columns:
        risk_blocked = int(signals_df["risk_blocked"].astype(bool).sum())
        risk_allowed = int(n - risk_blocked)
    else:
        risk_blocked = 0
        risk_allowed = n

    executed_signals = risk_allowed  # v1: risk tarafından bloklanmayan sinyaller trade edilmeye aday

    return {
        "raw_signals": int(raw_signals),
        "quality_accepted": int(quality_accepted),
        "quality_rejected": int(quality_rejected),
        "portfolio_selected": int(portfolio_selected),
        "portfolio_rejected_capacity": int(portfolio_rejected_capacity),
        "portfolio_rejected_diversification": int(portfolio_rejected_div),
        "risk_allowed": int(risk_allowed),
        "risk_blocked": int(risk_blocked),
        "executed_signals": int(executed_signals),
    }


def _infer_signal_date_from_df(df: pd.DataFrame) -> Optional[pd.Timestamp]:
    """
    Sinyal dataframe'i içinden tarih tahmini.
    Öncelik: signal_date, ardından date kolonu.
    """
    if df is None or df.empty:
        return None
    for col in ("signal_date", "date"):
        if col in df.columns:
            non_null = df[col].dropna()
            if non_null.empty:
                continue
            parsed = pd.to_datetime(str(non_null.iloc[0]), errors="coerce")
            if parsed is not None and not pd.isna(parsed):
                return parsed
    return None


def _compute_portfolio_state(
    portfolio_df: pd.DataFrame,
    equity_tracker_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Portföy büyüklüğü ve son equity / drawdown tahmini.
    """
    open_positions = int(len(portfolio_df)) if portfolio_df is not None and not portfolio_df.empty else 0

    latest_equity = None
    current_dd = None
    if (
        equity_tracker_df is not None
        and not equity_tracker_df.empty
        and "portfolio_value" in equity_tracker_df.columns
    ):
        initial_capital, _ = _load_position_params()
        pv_norm = pd.to_numeric(equity_tracker_df["portfolio_value"], errors="coerce").dropna().reset_index(drop=True)
        if not pv_norm.empty:
            pv_usd = pv_norm.astype(float) * float(initial_capital)
            latest_equity = float(pv_usd.iloc[-1])
            run_max = pv_usd.cummax()
            dd = (pv_usd - run_max) / run_max.replace(0, float("nan"))
            if not dd.empty:
                current_dd = float(dd.iloc[-1])

    return {
        "open_positions": open_positions,
        "latest_equity": latest_equity,
        "current_drawdown": current_dd,
    }


def _compute_recent_paper_metrics(trade_history_df: pd.DataFrame, cfg: PaperMonitorConfig) -> Dict[str, Any]:
    """
    Son kısa/uzun dönem performans metrikleri.
    Beklenen kolonlar:
    - realized_return veya return_pct
    """
    if trade_history_df is None or trade_history_df.empty:
        return {
            "short_win_rate": None,
            "short_avg_return": None,
            "short_trades": 0,
            "long_win_rate": None,
            "long_avg_return": None,
            "long_trades": 0,
        }

    col = None
    for c in ("realized_return", "return_pct"):
        if c in trade_history_df.columns:
            col = c
            break
    if col is None:
        return {
            "short_win_rate": None,
            "short_avg_return": None,
            "short_trades": 0,
            "long_win_rate": None,
            "long_avg_return": None,
            "long_trades": 0,
        }

    rets = trade_history_df[col].astype(float).tolist()

    def _window_stats(window: List[float]) -> Tuple[Optional[float], Optional[float], int]:
        if not window:
            return None, None, 0
        wins = sum(1 for r in window if r > 0)
        win_rate = wins / len(window)
        avg_ret = sum(window) / len(window)
        return float(win_rate), float(avg_ret), len(window)

    short = rets[-cfg.recent_days_short :] if len(rets) >= 1 else []
    long = rets[-cfg.recent_days_long :] if len(rets) >= 1 else []

    s_wr, s_ar, s_n = _window_stats(short)
    l_wr, l_ar, l_n = _window_stats(long)

    return {
        "short_win_rate": s_wr,
        "short_avg_return": s_ar,
        "short_trades": s_n,
        "long_win_rate": l_wr,
        "long_avg_return": l_ar,
        "long_trades": l_n,
    }


def _read_latest_risk_state(state_dir: Path) -> Tuple[Optional[str], Optional[List[str]]]:
    """
    risk_state_history.csv veya son risk kararını içeren başka bir kaynaktan
    (v1: sadece history CSV) son risk_decision / reasons bilgisini çeker.
    """
    path = state_dir / "risk_state_history.csv"
    df = _safe_read_csv(path)
    if df.empty or "risk_decision" not in df.columns:
        return None, None
    last = df.iloc[-1]
    decision = str(last.get("risk_decision"))
    reasons_raw = last.get("risk_reasons", "")
    reasons: List[str] = []
    if isinstance(reasons_raw, str) and reasons_raw:
        reasons = [r for r in reasons_raw.split(";") if r]
    return decision, reasons or None


def collect_operational_warnings(
    state_dir: Path,
    cfg: PaperMonitorConfig,
    signals_df: pd.DataFrame,
    portfolio_df: pd.DataFrame,
    equity_tracker_df: pd.DataFrame,
    trade_history_df: pd.DataFrame,
) -> List[str]:
    """
    Eksik dosyalar, şüpheli durumlar ve aktivite düşüşleri için uyarılar üretir.
    """
    warnings: List[str] = []

    # Dosya bazlı uyarılar
    expected_files = [
        cfg.signals_today_csv,
        cfg.portfolio_state_csv,
        cfg.paper_equity_tracker_csv,
    ]
    for fname in expected_files:
        p = state_dir / fname
        if not p.exists() or p.stat().st_size == 0:
            warnings.append(f"eksik_veya_bos_dosya:{fname}")

    # Sinyal aktivitesi
    if signals_df is not None and signals_df.empty:
        # Rejim kapalıysa bu normal olabilir; v1'de yalnızca dikkat uyarısı
        warnings.append("bugun_sinyal_yok:signals_today_bos")

    # Portföy aktivitesi
    if portfolio_df is not None and portfolio_df.empty:
        warnings.append("acik_pozisyon_yok:portfolio_state_bos")

    # Equity tracker güncelliği
    if equity_tracker_df is not None and not equity_tracker_df.empty and "date" in equity_tracker_df.columns:
        try:
            dates = pd.to_datetime(equity_tracker_df["date"])
            last_date = dates.max()
            if pd.Timestamp.now().normalize() - last_date > pd.Timedelta(days=5):
                warnings.append("paper_equity_tracker_guncel_degildir:5_gunden_eski")
        except Exception:  # noqa: BLE001
            pass

    # Kısa dönem aktivite düşüşü için basit kontrol: son N günde trade yok
    if trade_history_df is not None and not trade_history_df.empty:
        if "exit_date" in trade_history_df.columns:
            try:
                dates = pd.to_datetime(trade_history_df["exit_date"])
                last_trade_date = dates.max()
                if pd.Timestamp.now().normalize() - last_trade_date > pd.Timedelta(days=cfg.recent_days_short):
                    warnings.append("son_kisa_donemde_trade_yok")
            except Exception:  # noqa: BLE001
                pass

    return warnings


def summarize_paper_trading_state(
    state_dir: str | Path,
    cfg: Optional[PaperMonitorConfig] = None,
) -> Dict[str, Any]:
    """
    Paper trading state dizininden günlük özet + metrikler çıkarır.
    """
    cfg = cfg or PaperMonitorConfig()
    state_path = Path(state_dir)

    signals_today_df = _safe_read_csv(state_path / cfg.signals_today_csv)
    latest_signals_df = _safe_read_csv(state_path / "latest_signals.csv")
    portfolio_df = _safe_read_csv(state_path / cfg.portfolio_state_csv)
    equity_tracker_df = _safe_read_csv(state_path / cfg.paper_equity_tracker_csv)
    trade_history_df = _safe_read_csv(state_path / cfg.trade_history_csv)

    # Varsayılan kaynak: signals_today.csv
    effective_signals_df = signals_today_df
    signal_source = "signals_today"
    signal_source_reason: Optional[str] = None

    # 1) signals_today tamamen boş / sadece header ise fakat latest_signals doluysa fallback
    if (signals_today_df is None or signals_today_df.empty) and latest_signals_df is not None and not latest_signals_df.empty:
        effective_signals_df = latest_signals_df
        signal_source = "latest_signals_fallback"
        signal_source_reason = "signals_today_missing_or_empty"
    # 2) Her ikisi de doluysa ve latest_signals daha yeni görünüyorsa, kontrollü fallback
    elif signals_today_df is not None and not signals_today_df.empty and latest_signals_df is not None and not latest_signals_df.empty:
        d_today = _infer_signal_date_from_df(signals_today_df)
        d_latest = _infer_signal_date_from_df(latest_signals_df)
        if d_today is not None and d_latest is not None and d_latest > d_today:
            effective_signals_df = latest_signals_df
            signal_source = "latest_signals_fallback"
            signal_source_reason = "signals_today_stale_vs_latest"

    signal_funnel = _compute_signal_funnel(effective_signals_df)
    # latest_equity ve drawdown için tracker kaynağını kullan:
    # tracker _update_equity_tracker_mark_to_market çağrısından sonra güncel olmalıdır.
    portfolio_state = _compute_portfolio_state(portfolio_df, equity_tracker_df)
    recent_metrics = _compute_recent_paper_metrics(trade_history_df, cfg)
    risk_decision, risk_reasons = _read_latest_risk_state(state_path)
    warnings = collect_operational_warnings(
        state_path, cfg, signals_today_df, portfolio_df, equity_tracker_df, trade_history_df
    )

    # Fallback kullanıldıysa bu durumu rapora açıkça işle.
    if signal_source != "signals_today":
        tag = f"signal_source_fallback:{signal_source}"
        if signal_source_reason:
            tag = f"{tag}:{signal_source_reason}"
        warnings.append(tag)

    perf = compute_tracker_performance_metrics(equity_tracker_df)

    summary: Dict[str, Any] = {
        "signal_funnel": signal_funnel,
        "portfolio_state": portfolio_state,
        "recent_metrics": recent_metrics,
        "risk_decision": risk_decision,
        "risk_reasons": risk_reasons,
        "operational_warnings": warnings,
        "cumulative_return": perf["cumulative_return"],
        "benchmark_return": perf["benchmark_return"],
        "alpha": perf["alpha"],
        "signal_source": signal_source,
        "signal_source_reason": signal_source_reason,
    }

    # Tarih: signals_today (veya fallback) veya equity_tracker'dan tahmin
    run_date = None
    if effective_signals_df is not None and not effective_signals_df.empty and "date" in effective_signals_df.columns:
        run_date = str(effective_signals_df["date"].iloc[0])
    elif not equity_tracker_df.empty and "date" in equity_tracker_df.columns:
        run_date = str(equity_tracker_df["date"].iloc[-1])
    summary["run_date"] = run_date

    return summary


def _write_markdown_report(state_dir: Path, summary: Dict[str, Any], cfg: PaperMonitorConfig) -> None:
    """
    Günlük Markdown raporunu yazar.
    """
    out_path = state_dir / cfg.daily_report_md
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sf = summary.get("signal_funnel", {})
    ps = summary.get("portfolio_state", {})
    cr = summary.get("cumulative_return")
    br = summary.get("benchmark_return")
    al = summary.get("alpha")
    rm = summary.get("recent_metrics", {})
    warnings = summary.get("operational_warnings", [])
    risk_decision = summary.get("risk_decision")
    risk_reasons = summary.get("risk_reasons") or []
    run_date = summary.get("run_date") or "—"

    def _v(val: Any, pct: bool = False) -> str:
        if val is None:
            return "—"
        try:
            x = float(val)
        except (TypeError, ValueError):
            return str(val)
        if pct:
            return f"{x:.2%}"
        return f"{x:.4f}"

    lines: List[str] = [
        "# Paper Trading Daily Monitor",
        "",
        f"- **Tarih:** {run_date}",
        "",
        "## 1. Günlük pipeline özeti",
        "",
        f"- raw_signals: {sf.get('raw_signals', 0)}",
        f"- quality_accepted: {sf.get('quality_accepted', 0)}",
        f"- quality_rejected: {sf.get('quality_rejected', 0)}",
        f"- portfolio_selected: {sf.get('portfolio_selected', 0)}",
        f"- portfolio_rejected_capacity: {sf.get('portfolio_rejected_capacity', 0)}",
        f"- portfolio_rejected_diversification: {sf.get('portfolio_rejected_diversification', 0)}",
        f"- risk_allowed: {sf.get('risk_allowed', 0)}",
        f"- risk_blocked: {sf.get('risk_blocked', 0)}",
        f"- executed_signals: {sf.get('executed_signals', 0)}",
        "",
        "## 2. Portföy / exposure durumu",
        "",
        f"- Açık pozisyon sayısı: {ps.get('open_positions', 0)}",
        f"- Son equity: {_v(ps.get('latest_equity'))}",
        f"- Güncel drawdown: {_v(ps.get('current_drawdown'), pct=True)}",
        f"- Kümülatif getiri (tracker): {_v(cr, pct=True)}",
        f"- Benchmark getiri (SPY): {_v(br, pct=True)}",
        f"- Alpha (portföy - SPY): {_v(al, pct=True)}",
        "",
        "## 3. Risk kararı",
        "",
        f"- risk_decision: {risk_decision or '—'}",
        f"- risk_reasons: {', '.join(risk_reasons) if risk_reasons else '—'}",
        "",
        "## 4. Son performans metrikleri",
        "",
        f"- Son {cfg.recent_days_short} trade win_rate: {_v(rm.get('short_win_rate'), pct=True)}",
        f"- Son {cfg.recent_days_short} trade avg_return: {_v(rm.get('short_avg_return'), pct=True)}",
        f"- Son {cfg.recent_days_short} trade sayısı: {rm.get('short_trades', 0)}",
        "",
        f"- Son {cfg.recent_days_long} trade win_rate: {_v(rm.get('long_win_rate'), pct=True)}",
        f"- Son {cfg.recent_days_long} trade avg_return: {_v(rm.get('long_avg_return'), pct=True)}",
        f"- Son {cfg.recent_days_long} trade sayısı: {rm.get('long_trades', 0)}",
        "",
        "## 5. Operasyonel uyarılar",
        "",
    ]

    if not warnings:
        lines.append("- Önemli uyarı yok.")
    else:
        for w in warnings:
            lines.append(f"- {w}")
    lines.append("")

    lines.append("## 6. Dikkat edilmesi önerilen noktalar")
    lines.append("")
    if sf.get("executed_signals", 0) == 0 and ps.get("open_positions", 0) == 0:
        lines.append(
            "- Son günlerde hiç trade olmuyor; rejim filtresi, kalite filtresi veya risk motorunun "
            "tüm girişleri bloklayıp bloklamadığını incelemek faydalı olabilir."
        )
    elif sf.get("risk_blocked", 0) > 0 and (risk_decision or "").upper() == "BLOCK":
        lines.append(
            "- Risk motoru bugün yeni girişleri blokladı; drawdown ve son dönem performans metriklerini "
            "detaylı olarak gözden geçirmek gerekebilir."
        )
    else:
        lines.append(
            "- Paper trading akışı çalışıyor gibi görünüyor; yine de kısa/uzun dönem metrikleri düzenli takip etmek önemli."
        )
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def _append_history_row(state_dir: Path, summary: Dict[str, Any], cfg: PaperMonitorConfig) -> None:
    """
    monitor_history.csv dosyasına günlük bir satır ekler.
    """
    hist_path = state_dir / cfg.monitor_history_csv
    hist_path.parent.mkdir(parents=True, exist_ok=True)

    sf = summary.get("signal_funnel", {})
    ps = summary.get("portfolio_state", {})
    rm = summary.get("recent_metrics", {})
    risk_decision = summary.get("risk_decision")
    run_date = summary.get("run_date")

    row = {
        "date": run_date,
        "raw_signals": sf.get("raw_signals"),
        "quality_accepted": sf.get("quality_accepted"),
        "portfolio_selected": sf.get("portfolio_selected"),
        "risk_allowed": sf.get("risk_allowed"),
        "risk_blocked": sf.get("risk_blocked"),
        "executed_signals": sf.get("executed_signals"),
        "open_positions": ps.get("open_positions"),
        "latest_equity": ps.get("latest_equity"),
        "current_drawdown": ps.get("current_drawdown"),
        "short_win_rate": rm.get("short_win_rate"),
        "long_win_rate": rm.get("long_win_rate"),
        "risk_decision": risk_decision,
    }

    if hist_path.exists() and hist_path.stat().st_size > 0:
        try:
            existing = pd.read_csv(hist_path)
            existing = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
            existing.to_csv(hist_path, index=False)
            return
        except Exception:  # noqa: BLE001
            pass

    pd.DataFrame([row]).to_csv(hist_path, index=False)


def generate_daily_paper_trading_report(
    state_dir: str | Path,
    cfg: Optional[PaperMonitorConfig] = None,
    run_day: Optional[date] = None,
) -> Dict[str, Any]:
    """
    Tüm monitoring adımlarını çalıştırır:
    - state özetini hesaplar
    - Markdown ve JSON raporu yazar
    - history CSV'ye ekler
    Döndürdüğü summary, upstream loglama veya konsol çıktısı için kullanılabilir.
    """
    cfg = cfg or PaperMonitorConfig()
    if not cfg.enable_paper_monitoring:
        return {}

    state_path = Path(state_dir)
    _update_equity_tracker_mark_to_market(state_path, cfg, run_day=run_day)
    summary = summarize_paper_trading_state(state_path, cfg)

    # Markdown
    _write_markdown_report(state_path, summary, cfg)

    # JSON
    json_path = state_path / cfg.daily_report_json
    json_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import json

        with json_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    except Exception:  # noqa: BLE001
        pass

    # History
    _append_history_row(state_path, summary, cfg)

    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Paper trading monitor raporu üretir.")
    parser.add_argument("--date", type=str, default=None, help="Tarih YYYY-MM-DD (opsiyonel).")
    parser.add_argument(
        "--state-dir",
        type=str,
        default=str(PAPER_TRADING_OUTPUT),
        help="Paper trading state dizini.",
    )
    args = parser.parse_args()

    target_day = None
    if args.date:
        target_day = pd.Timestamp(args.date).date()

    generate_daily_paper_trading_report(
        state_dir=args.state_dir,
        cfg=PaperMonitorConfig(),
        run_day=target_day,
    )

