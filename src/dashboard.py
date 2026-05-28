"""
Terminal Dashboard — Rich ile günlük sistem özeti

Kullanım:
  python -m src.dashboard
  python -m src.dashboard --date 2026-03-19
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from config.paths import DAILY_RUN_OUTPUT, PAPER_TRADING_OUTPUT, ORDER_PLANS_DIR, BASELINE_CONFIG

console = Console(legacy_windows=True)
logger = logging.getLogger(__name__)


def run_dashboard(target_date: Optional[date] = None) -> None:
    """Ana dashboard fonksiyonu."""
    if target_date is None:
        target_date = date.today()

    date_str = target_date.strftime("%Y%m%d")
    console.print()

    # Ay ismini locale'den almayalim; tamamen sayisal gosterelim.
    tur_date = f"{target_date.day:02d}.{target_date.month:02d}.{target_date.year}"
    console.rule(f"[bold cyan]TRADE SISTEMI - {tur_date}[/bold cyan]")
    console.print()

    _render_system_status()
    console.print()
    _render_vix_status()
    console.print()
    _render_portfolio_summary()
    console.print()
    _render_signals(target_date)
    console.print()
    _render_order_plan(target_date)
    console.print()
    _render_equity_curve()

    console.print()
    console.rule("[dim]C:\\Trade - python -m src.dashboard[/dim]")


def _render_system_status() -> None:
    summary_path = DAILY_RUN_OUTPUT / "daily_run_summary.json"
    if not summary_path.exists():
        console.print(
            Panel("[yellow]Henüz calistirilmadi[/yellow]", title="Sistem Durumu", border_style="yellow")
        )
        return

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        console.print(Panel(f"[red]summary okunamadi: {exc}[/red]", title="Sistem Durumu", border_style="red"))
        return

    overall = str(summary.get("overall_status", "?"))
    color = "green" if overall == "SUCCESS" else "red"

    ts = str(summary.get("run_timestamp_utc", "?"))[:19]

    table = Table(box=box.ASCII, show_header=False, padding=(0, 1))
    table.add_column("Alan", style="dim", width=22)
    table.add_column("Deger", width=38)

    table.add_row("Son Calisma", ts)
    table.add_row("Genel Durum", f"[{color}]{overall}[/{color}]")

    steps = summary.get("steps") or []
    if isinstance(steps, list):
        for s in steps:
            step_name = s.get("step_name", "?")
            status = s.get("status", "?")
            if status == "SUCCESS":
                s_color = "green"
            elif status == "SKIPPED":
                s_color = "yellow"
            else:
                s_color = "red"
            table.add_row(f"{step_name}", f"[{s_color}]{status}[/{s_color}]")
    else:
        # Beklenmeyen format: yine de akisi bozmamak icin.
        table.add_row("Steps", f"[red]{type(steps).__name__}[/red]")

    console.print(Panel(table, title="Sistem Durumu", border_style=color))


def _render_vix_status() -> None:
    try:
        from src.vix_filter import VixRegime, get_vix_reading

        vix = get_vix_reading(use_cache=True)

        color_map = {
            VixRegime.NORMAL: "green",
            VixRegime.CAUTION: "yellow",
            VixRegime.ELEVATED: "orange3",
            VixRegime.CRISIS: "red",
        }
        color = color_map.get(vix.regime, "white")

        text = Text()
        text.append(f"VIX: {vix.value:.1f}  ", style=f"bold {color}")
        text.append(f"[{vix.regime.value.upper()}]  ", style=color)
        # Mesajda ayirici olarak em-dash kullaniliyor (—). Bulamazsak '-' ile boluyoruz.
        msg = str(vix.message or "")
        tail = msg.split("—")[-1].split("-")[-1].strip()
        text.append(tail, style="dim")

        console.print(Panel(text, title="Piyasa Rejimi (VIX)", border_style=color))
    except Exception as exc:  # noqa: BLE001
        console.print(Panel(f"[red]VIX okunamadi: {exc}[/red]", title="Piyasa Rejimi (VIX)", border_style="red"))


def _render_portfolio_summary() -> None:
    tracker_path = PAPER_TRADING_OUTPUT / "paper_equity_tracker.csv"
    state_path = PAPER_TRADING_OUTPUT / "portfolio_state.csv"

    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    table.add_column("Alan", style="dim", width=22)
    table.add_column("Deger", width=38)

    if tracker_path.exists():
        try:
            from src.portfolio_value_reader import get_current_portfolio_value

            val = get_current_portfolio_value()
            table.add_row("Portfoy Degeri", f"[bold green]${val:>12,.2f}[/bold green]")
        except Exception:  # noqa: BLE001
            table.add_row("Portfoy Degeri", "[yellow]okunamadi[/yellow]")
    else:
        table.add_row("Portfoy Degeri", "[dim]veri yok[/dim]")

    if state_path.exists():
        try:
            df = pd.read_csv(state_path)
            table.add_row("Acik Pozisyon", str(len(df)))
            if not df.empty and "ticker" in df.columns:
                tickers = ", ".join(df["ticker"].astype(str).tolist())
                table.add_row("Pozisyonlar", tickers if len(tickers) < 60 else tickers[:57] + "...")
        except Exception:  # noqa: BLE001
            table.add_row("Acik Pozisyon", "[yellow]okunamadi[/yellow]")
    else:
        table.add_row("Acik Pozisyon", "[dim]veri yok[/dim]")

    console.print(Panel(table, title="Portfoy Ozeti", border_style="cyan"))


def _infer_synth_path(target_date: date) -> Optional[Path]:
    """Belirtilen tarihte synthesized_scores yoksa son available dosyayi bulur."""
    direct = DAILY_RUN_OUTPUT / f"synthesized_scores_{target_date.strftime('%Y%m%d')}.json"
    if direct.exists():
        return direct

    # Fallback: en son synthesized_scores_*.json
    paths = sorted(DAILY_RUN_OUTPUT.glob("synthesized_scores_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return paths[0] if paths else None


def _render_signals(target_date: date) -> None:
    synth_path = _infer_synth_path(target_date)
    signal_path_primary = DAILY_RUN_OUTPUT / "signals_today.csv"
    signal_path_fallback = PAPER_TRADING_OUTPUT / "signals_today.csv"

    if synth_path is not None:
        try:
            scores = json.loads(synth_path.read_text(encoding="utf-8"))
            table = Table(box=box.SIMPLE, padding=(0, 1))
            table.add_column("Ticker", style="bold", width=10)
            table.add_column("Teknik", justify="right", width=8)
            table.add_column("Temel", justify="right", width=8)
            table.add_column("Final", justify="right", width=10)

            items = list(scores.items()) if isinstance(scores, dict) else []
            items = sorted(items, key=lambda x: (x[1] or {}).get("final_score", 0.0), reverse=True)

            for ticker, data in items[:30]:
                data = data or {}
                final = float(data.get("final_score", 0.0) or 0.0)
                color = "green" if final > 0.6 else "yellow" if final > 0.3 else "dim"
                table.add_row(
                    str(ticker),
                    f"{float(data.get('technical_score', 0.0) or 0.0):.3f}",
                    f"{float(data.get('fundamental_score', 0.0) or 0.0):.3f}",
                    f"[{color}]{final:.3f}[/{color}]",
                )

            console.print(Panel(table, title="Sinyal Skorlari (Sentez)", border_style="green"))
            return
        except Exception as exc:  # noqa: BLE001
            console.print(Panel(f"[red]sentez skorleri okunamadi: {exc}[/red]", title="Sinyaller", border_style="red"))

    # Sentez yoksa daily sinyal CSV'sine bak.
    signal_path = signal_path_primary if signal_path_primary.exists() else signal_path_fallback
    if not signal_path.exists():
        console.print(Panel("[dim]Bugun sinyal dosyasi yok[/dim]", title="Sinyaller", border_style="dim"))
        return

    try:
        df = pd.read_csv(signal_path)
        if df.empty:
            console.print(Panel("[dim]Bugun sinyal yok[/dim]", title="Sinyaller", border_style="dim"))
            return

        table = Table(box=box.ASCII, padding=(0, 1))
        # Basliklarda ilk 6 kolonu gostermek yeterli.
        cols = list(df.columns)[:6]
        for c in cols:
            table.add_column(c, width=12)
        for _, row in df.iterrows():
            table.add_row(*[str(row.get(c, ""))[:16] for c in cols])
        console.print(Panel(table, title="Sinyaller (Teknik)", border_style="green"))
    except Exception as exc:  # noqa: BLE001
        console.print(Panel(f"[red]{exc}[/red]", title="Sinyaller", border_style="red"))


def _render_order_plan(target_date: date) -> None:
    date_candidates = [target_date, target_date + timedelta(days=1)]
    plan_path = None
    for d in date_candidates:
        p = ORDER_PLANS_DIR / f"order_plan_{d.strftime('%Y%m%d')}.json"
        if p.exists():
            plan_path = p
            break

    if plan_path is None:
        console.print(Panel("[dim]Order plan yok[/dim]", title="Order Plan", border_style="dim"))
        return

    try:
        data = json.loads(plan_path.read_text(encoding="utf-8"))
        orders = data.get("orders") or []
    except Exception as exc:  # noqa: BLE001
        console.print(Panel(f"[red]order plan okunamadi: {exc}[/red]", title="Order Plan", border_style="red"))
        return

    if not orders:
        console.print(Panel("[dim]Emir niyeti yok[/dim]", title="Order Plan", border_style="dim"))
        return

    table = Table(box=box.ASCII, padding=(0, 1))
    table.add_column("Ticker", style="bold", width=10)
    table.add_column("Yon", width=6)
    table.add_column("Notional", justify="right", width=14)
    table.add_column("Tarih", width=12)

    for o in orders[:50]:
        side = str(o.get("side", "?")).upper()
        side_color = "green" if side.lower() == "buy" else "red"
        valid_for = o.get("valid_for_date", "?")
        target_notional = float(o.get("target_notional", 0.0) or 0.0)
        table.add_row(
            str(o.get("ticker", "?")),
            f"[{side_color}]{side}[/{side_color}]",
            f"${target_notional:>10,.2f}",
            str(valid_for),
        )

    console.print(Panel(table, title=f"Order Plan (T+1 civari) - {plan_path.name}", border_style="blue"))


def _render_equity_curve() -> None:
    tracker_path = PAPER_TRADING_OUTPUT / "paper_equity_tracker.csv"
    if not tracker_path.exists():
        return

    try:
        import yaml

        with open(BASELINE_CONFIG, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        initial = float(((cfg.get("position") or {}).get("initial_capital")) or 100000.0)

        df = pd.read_csv(tracker_path)
        if df.empty:
            return

        df = df.tail(10)
        table = Table(box=box.ASCII, padding=(0, 1))
        table.title = "Son 10 Gun"
        table.add_column("Tarih", width=12)
        table.add_column("Equity", justify="right", width=16)
        table.add_column("Degisim", justify="right", width=12)

        prev_val = None
        for _, row in df.iterrows():
            equity_norm = float(row.get("portfolio_value", 0.0) or 0.0)
            val = equity_norm * initial
            change_txt = ""
            if prev_val is not None and prev_val != 0:
                pct = (val - prev_val) / prev_val * 100
                color = "green" if pct >= 0 else "red"
                change_txt = f"[{color}]{pct:+.2f}%[/{color}]"
            table.add_row(str(row.get("date", "?")), f"${val:>12,.2f}", change_txt)
            prev_val = val

        console.print(Panel(table, title="Equity Egrisi", border_style="cyan"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Equity curve render hatasi: %s", exc)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Terminal dashboard (Rich).")
    parser.add_argument("--date", type=str, default=None, help="Tarih YYYY-MM-DD. Varsayilan: bugun.")
    args = parser.parse_args()

    target = datetime.strptime(args.date, "%Y-%m-%d").date() if args.date else date.today()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    run_dashboard(target)

