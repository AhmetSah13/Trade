"""
Emir Planı Üretici (Order Plan Generator)

Günlük sinyal çıktısından T+1 için icra edilecek emir planını üretir.
Çıktı: outputs/daily_run/order_plans/order_plan_YYYYMMDD.json + .csv

Akış:
  T kapanış → sinyal filtresi → emir planı (niyet belgesi)
  T+1 açılış → bu plan okunur → adapter'a gönderilir
"""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import asdict, dataclass
from datetime import date, timedelta, datetime, timezone
from pathlib import Path
from typing import List, Optional

import pandas as pd

from config.paths import ORDER_PLANS_DIR

logger = logging.getLogger(__name__)


@dataclass
class OrderIntent:
    """Tek bir emir niyeti (henüz gönderilmedi)."""

    idempotency_key: str  # ticker_side_valid_for_date
    ticker: str
    side: str  # "buy" | "sell"
    target_notional: float  # USD cinsinden hedef büyüklük
    quantity: Optional[float]  # Hisse adedi (fiyat bilinince doldurulur)
    order_type: str  # "market"
    valid_for_date: str  # "YYYY-MM-DD" — T+1
    risk_tags: List[str]  # örn. ["stop_loss_active", "reduced_risk"]
    signal_score: float
    notes: str = ""


class OrderPlanGenerator:
    """
    Sinyal listesinden OrderIntent listesi üretir ve
    JSON + CSV olarak kaydeder.
    """

    def __init__(
        self,
        output_dir: Path = ORDER_PLANS_DIR,
        order_type: str = "market",
        max_notional_per_position: float = 10_000.0,
    ) -> None:
        self.output_dir = output_dir
        self.order_type = order_type
        self.max_notional_per_position = max_notional_per_position
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        signals_df: pd.DataFrame,
        signal_date: date,
        portfolio_value: float,
        max_positions: int,
    ) -> List[OrderIntent]:
        """
        signals_df: en az [ticker, side, score, risk_tags] kolonları olan DataFrame
        signal_date: sinyal tarihi (T) — emir tarihi T+1 olur
        portfolio_value: toplam portföy değeri (pozisyon büyüklüğü için)
        max_positions: maksimum açık pozisyon
        """
        plan_date = signal_date + timedelta(days=1)
        valid_for = plan_date.strftime("%Y-%m-%d")
        notional = min(
            portfolio_value / max(max_positions, 1),
            self.max_notional_per_position,
        )

        intents: List[OrderIntent] = []
        if signals_df is None or signals_df.empty:
            self._save(intents, plan_date=plan_date, signal_date=signal_date)
            logger.info("Order plan oluşturuldu: 0 emir niyeti, valid_for=%s", valid_for)
            return intents

        for _, row in signals_df.iterrows():
            ticker = str(row["ticker"])
            side = str(row.get("side", "buy"))
            score = float(row.get("score", 0.0))
            risk_tags = row.get("risk_tags", [])
            if isinstance(risk_tags, str):
                risk_tags = [t.strip() for t in risk_tags.split(",") if t.strip()]
            if risk_tags is None:
                risk_tags = []

            intent = OrderIntent(
                idempotency_key=f"{ticker}_{side}_{valid_for}",
                ticker=ticker,
                side=side,
                target_notional=notional,
                quantity=None,  # T+1 açılış fiyatı belli olunca hesaplanır
                order_type=self.order_type,
                valid_for_date=valid_for,
                risk_tags=list(risk_tags),
                signal_score=score,
            )
            intents.append(intent)

        self._save(intents, plan_date=plan_date, signal_date=signal_date)
        logger.info(
            "Order plan oluşturuldu: %d emir niyeti, valid_for=%s",
            len(intents),
            valid_for,
        )
        return intents

    def _save(self, intents: List[OrderIntent], plan_date: date, signal_date: date) -> None:
        """
        Plan dosyası isim standardı:
        - Dosya adı: planın geçerli olduğu tarih (T+1) → order_plan_YYYYMMDD.json
        - İçerik: `valid_for_date` zaten her order intent içinde var.
        """
        date_str = plan_date.strftime("%Y%m%d")
        json_path = self.output_dir / f"order_plan_{date_str}.json"
        csv_path = self.output_dir / f"order_plan_{date_str}.csv"

        # JSON
        data = [asdict(i) for i in intents]
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "plan_date": plan_date.strftime("%Y-%m-%d"),
                    "signal_date": signal_date.strftime("%Y-%m-%d"),
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "orders": data,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        # CSV
        if data:
            keys = list(data[0].keys())
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                for row in data:
                    row = dict(row)
                    row["risk_tags"] = ",".join(row.get("risk_tags") or [])
                    writer.writerow(row)

        logger.info("Order plan kaydedildi: %s | %s", json_path, csv_path)

    @staticmethod
    def load_plan(plan_path: Path) -> List[dict]:
        """Kaydedilmiş emir planı JSON'ını okur."""
        with open(plan_path, encoding="utf-8") as f:
            data = json.load(f)
        return data.get("orders", [])


if __name__ == "__main__":
    import argparse
    import sys
    from datetime import date as _date
    from datetime import datetime as _datetime
    from datetime import timedelta as _timedelta
    from pathlib import Path as _Path

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Günlük sinyal dosyasından T+1 order plan üretir.",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Sinyal tarihi (YYYY-MM-DD). Varsayılan: bugün (UTC).",
    )
    parser.add_argument(
        "--signals-file",
        type=str,
        default=None,
        help="Sinyal CSV dosyası. Varsayılan: outputs/daily_run/signals_today.csv",
    )
    parser.add_argument(
        "--portfolio-value",
        type=float,
        default=None,
        help="Portföy değeri (USD). Varsayılan: equity tracker'dan alınır.",
    )
    parser.add_argument(
        "--max-positions",
        type=int,
        default=None,
        help="Maks pozisyon. Varsayılan: configs/baseline.yaml'dan alınır.",
    )
    args = parser.parse_args()

    # Tarih
    if args.date:
        signal_date = _datetime.strptime(args.date, "%Y-%m-%d").date()
    else:
        signal_date = _date.today()

    # Sinyal dosyası
    import pandas as pd
    from config.paths import BASELINE_CONFIG, DAILY_RUN_OUTPUT, PAPER_TRADING_OUTPUT, OUTPUTS_ROOT
    import yaml

    if args.signals_file:
        signals_path = _Path(args.signals_file)
    else:
        # Varsayılan dosya farklı yerlerde üretilebildiği için fallback zinciri.
        candidates = [
            DAILY_RUN_OUTPUT / "signals_today.csv",
            PAPER_TRADING_OUTPUT / "signals_today.csv",
            OUTPUTS_ROOT / "daily_signals.csv",
        ]
        signals_path = next((p for p in candidates if p.exists()), candidates[0])

    if not signals_path.exists():
        print(f"HATA: Sinyal dosyası bulunamadı: {signals_path}", file=sys.stderr)
        sys.exit(1)

    signals_df = pd.read_csv(signals_path)
    if signals_df.empty:
        # Tarih geçmişse ve default sinyal dosyası boşsa,
        # günlük sinyal generator'dan sinyali üretmeyi dene.
        if args.date and not args.signals_file:
            try:
                import subprocess

                cmd = [
                    sys.executable,
                    "-m",
                    "src.daily_signal_generator",
                    "--as-of-date",
                    signal_date.strftime("%Y-%m-%d"),
                    "--output-csv",
                    str(OUTPUTS_ROOT / "daily_signals.csv"),
                ]
                _proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
                if _proc.returncode == 0:
                    signals_path = OUTPUTS_ROOT / "daily_signals.csv"
                    if signals_path.exists():
                        signals_df = pd.read_csv(signals_path)
            except Exception:
                # Üretim başarısızsa aşağıdaki boş kontrolle devam edeceğiz.
                pass

        if signals_df.empty:
            print("Sinyal yok — order plan oluşturulmadı.")
            sys.exit(0)

    # Kolon normalizasyonu
    if "ticker" not in signals_df.columns:
        ticker_col = next(
            (c for c in signals_df.columns if c.lower() in ("ticker", "symbol", "stock")),
            None,
        )
        if ticker_col:
            signals_df = signals_df.rename(columns={ticker_col: "ticker"})
        else:
            print("HATA: ticker kolonu bulunamadı.", file=sys.stderr)
            sys.exit(1)

    if "side" not in signals_df.columns:
        signals_df["side"] = "buy"

    if "score" not in signals_df.columns:
        score_col = next((c for c in signals_df.columns if "score" in c.lower()), None)
        if score_col:
            signals_df = signals_df.rename(columns={score_col: "score"})
        else:
            signals_df["score"] = 0.0

    if "risk_tags" not in signals_df.columns:
        signals_df["risk_tags"] = ""

    # baseline'dan max_positions
    if args.max_positions is not None:
        max_positions = args.max_positions
    else:
        with open(BASELINE_CONFIG, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        max_positions = int((cfg.get("position") or {}).get("max_positions", 5))

    # portfolio_value
    if args.portfolio_value is not None:
        portfolio_value = float(args.portfolio_value)
    else:
        from src.portfolio_value_reader import get_current_portfolio_value

        portfolio_value = float(get_current_portfolio_value())

    # Üret
    generator = OrderPlanGenerator()
    intents = generator.generate(
        signals_df=signals_df,
        signal_date=signal_date,
        portfolio_value=portfolio_value,
        max_positions=max_positions,
    )

    plan_date = signal_date + _timedelta(days=1)
    plan_json = generator.output_dir / f"order_plan_{plan_date.strftime('%Y%m%d')}.json"

    print(f"OK: Order plan uretildi: {len(intents)} niyet")
    print(f"   Sinyal tarihi      : {signal_date} (T)")
    print(f"   Plan tarihi        : {plan_date} (T+1)")
    print(f"   Portföy değeri USD : {portfolio_value:,.2f}")
    print(f"   Plan dosyasi       : {plan_json}")
    for i in intents:
        print(
            f"   {i.ticker:8} {i.side:4} notional={i.target_notional:,.0f} "
            f"valid_for={i.valid_for_date}"
        )
