"""
Emir Yürütücü (Order Executor)

T+1 açılışında order_plan dosyasını okur, güvenlik kapılarından geçirir
ve broker adapter üzerinden emirleri iletir.

Akış:
  order_plan_YYYYMMDD.json
      → preflight_check
      → kill_switch kontrolü
      → trading_control kontrolü
      → live_gate kontrolü
      → idempotency kontrolü
      → Adapter.submit_order()
      → fill_log_YYYYMMDD.json
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import List, Optional

from config.paths import ORDER_PLANS_DIR, OUTPUTS_ROOT

from .broker_adapter import BrokerAdapter, OrderResult, get_default_adapter

logger = logging.getLogger(__name__)

FILL_LOGS_DIR = OUTPUTS_ROOT / "daily_run" / "fill_logs"


@dataclass
class ExecutionRecord:
    """Tek bir emir icrasının kaydı."""

    idempotency_key: str
    ticker: str
    side: str
    target_notional: float
    quantity: float
    order_type: str
    valid_for_date: str
    submitted_at: str  # ISO timestamp
    status: str  # filled | rejected | dry_run | blocked
    filled_price: Optional[float]
    filled_quantity: float
    error_message: Optional[str]
    block_reason: Optional[str]  # kill_switch | trading_control | live_gate | idempotency | invalid_date | no_price


class OrderExecutor:
    """
    Order plan dosyasını okuyup emirleri broker'a iletir.
    Her kapıdan geçemeyen emir 'blocked' olarak loglanır, atlanır.
    """

    def __init__(
        self,
        adapter: Optional[BrokerAdapter] = None,
        fill_logs_dir: Path = FILL_LOGS_DIR,
        dry_run: bool = False,
    ) -> None:
        """
        adapter : BrokerAdapter instance. None ise get_default_adapter() kullanılır.
        dry_run : True ise emir gönderilmez, sadece loglanır (test için).
        """
        self.adapter = adapter or get_default_adapter()
        self.fill_logs_dir = fill_logs_dir
        self.dry_run = dry_run
        self.fill_logs_dir.mkdir(parents=True, exist_ok=True)

    def execute_plan(
        self,
        plan_date: date,
        portfolio_value: float,
        price_map: dict[str, float],  # ticker → açılış fiyatı tahmini
    ) -> List[ExecutionRecord]:
        """
        plan_date için kaydedilmiş order_plan dosyasını okur ve çalıştırır.
        price_map: her ticker için tahmini açılış fiyatı (qty hesabı için).
        """
        plan_path = ORDER_PLANS_DIR / f"order_plan_{plan_date.strftime('%Y%m%d')}.json"
        if not plan_path.exists():
            logger.warning("Order plan bulunamadı: %s", plan_path)
            return []

        orders = self._load_plan(plan_path)
        records: List[ExecutionRecord] = []

        # Güvenlik kapısı 1: kill-switch
        if self._is_kill_switch_active():
            logger.warning("KILL SWITCH aktif — tüm emirler engellendi.")
            for o in orders:
                records.append(self._blocked_record(o, "kill_switch"))
            self._save_fill_log(records, plan_date)
            return records

        # Güvenlik kapısı 2: VIX filtresi (piyasa kriz koruması)
        try:
            from .vix_filter import VixRegime, get_vix_reading

            vix = get_vix_reading(use_cache=True)
            logger.info("VIX durumu: %s", vix.message)

            position_scale = float(vix.position_scale or 1.0)

            # Karar:
            # - CRISIS: position_scale=0.0 => tüm emirler engellensin
            # - CAUTION: allow_new_positions=False ve scale=1.0 => tüm emirler engellensin
            # - ELEVATED: allow_new_positions=False ama scale=0.5 => emirler gönderilsin, notional ölçeklensin
            if position_scale <= 0.0 or ((not vix.allow_new_positions) and position_scale >= 1.0):
                logger.warning(
                    "VIX filtresi engeli — emirler blocked: rejim=%s scale=%.2f allow_new_positions=%s",
                    vix.regime.value,
                    position_scale,
                    vix.allow_new_positions,
                )
                for o in orders:
                    records.append(self._blocked_record(o, f"vix:{vix.regime.value}"))
                self._save_fill_log(records, plan_date)
                return records

            # ELEVATED modunda hedef büyüklük ölçeklenir.
            if position_scale != 1.0:
                for o in orders:
                    o["target_notional"] = float(o.get("target_notional", 0)) * position_scale
        except Exception as exc:  # noqa: BLE001
            # VIX motoru hata verirse pipeline'ı durdurmayız.
            logger.warning("VIX filtresi atlandi (hata): %s", exc)

        # Güvenlik kapısı 2: trading_control
        trading_control_block = self._check_trading_control()
        if trading_control_block:
            logger.warning("TRADING CONTROL engel: %s", trading_control_block)
            for o in orders:
                records.append(
                    self._blocked_record(o, f"trading_control:{trading_control_block}")
                )
            self._save_fill_log(records, plan_date)
            return records

        for o in orders:
            record = self._execute_single(o, plan_date, portfolio_value, price_map)
            records.append(record)

        self._save_fill_log(records, plan_date)
        filled = sum(1 for r in records if r.status == "filled")
        blocked = sum(1 for r in records if r.status == "blocked")
        logger.info(
            "Execution tamamlandı: %d filled, %d blocked, %d toplam",
            filled,
            blocked,
            len(records),
        )
        return records

    def _execute_single(
        self,
        order: dict,
        plan_date: date,
        portfolio_value: float,
        price_map: dict[str, float],
    ) -> ExecutionRecord:
        ticker = order["ticker"]
        side = order["side"]
        notional = float(order["target_notional"])
        valid_for = order["valid_for_date"]

        # valid_for_date kontrolü
        if valid_for != plan_date.strftime("%Y-%m-%d"):
            logger.warning("Geçersiz tarih: %s için plan %s'e ait", ticker, valid_for)
            return self._blocked_record(order, "invalid_date")

        # Idempotency kontrolü
        if self.adapter.is_idempotent_check(ticker, side, valid_for):
            return self._blocked_record(order, "idempotency")

        # Fiyat ve miktar hesabı
        price = price_map.get(ticker)
        if not price or price <= 0:
            logger.warning("Fiyat bulunamadı: %s — emir atlandı", ticker)
            return self._blocked_record(order, "no_price")

        quantity = round(notional / price, 4)
        if quantity <= 0:
            return self._blocked_record(order, "zero_quantity")

        # Dry-run modu
        if self.dry_run:
            logger.info("DRY RUN — emir gönderilmedi: %s %s qty=%.4f", side, ticker, quantity)
            return ExecutionRecord(
                idempotency_key=order["idempotency_key"],
                ticker=ticker,
                side=side,
                target_notional=notional,
                quantity=quantity,
                order_type=order.get("order_type", "market"),
                valid_for_date=valid_for,
                submitted_at=datetime.utcnow().isoformat(),
                status="dry_run",
                filled_price=None,
                filled_quantity=0.0,
                error_message=None,
                block_reason=None,
            )

        # Emir gönder
        result: OrderResult = self.adapter.submit_order(
            ticker=ticker,
            side=side,
            quantity=quantity,
            order_type=order.get("order_type", "market"),
            metadata={"date": valid_for, "idempotency_key": order["idempotency_key"]},
        )

        return ExecutionRecord(
            idempotency_key=order["idempotency_key"],
            ticker=ticker,
            side=side,
            target_notional=notional,
            quantity=quantity,
            order_type=order.get("order_type", "market"),
            valid_for_date=valid_for,
            submitted_at=datetime.utcnow().isoformat(),
            status=result.status.value,
            filled_price=result.filled_price,
            filled_quantity=result.filled_quantity,
            error_message=result.error_message,
            block_reason=None,
        )

    def _is_kill_switch_active(self) -> bool:
        """
        TRADING_KILL_SWITCH=true env değişkeni veya
        outputs/daily_run/KILL_SWITCH dosyası varsa True.
        """
        if os.environ.get("TRADING_KILL_SWITCH", "").lower() == "true":
            return True
        kill_file = OUTPUTS_ROOT / "daily_run" / "KILL_SWITCH"
        return kill_file.exists()

    def _check_trading_control(self) -> Optional[str]:
        """
        Şimdilik env değişkeni tabanlı basit kontrol.
        Gelecekte: trading_control_state.json + risk motoru ile entegre edilecek.

        Returns: engel nedeni string'i veya None (geçti).
        """
        if os.environ.get("TRADING_PAUSED", "").lower() == "true":
            return "TRADING_PAUSED env aktif"
        return None

    def _load_plan(self, plan_path: Path) -> list:
        with open(plan_path, encoding="utf-8") as f:
            data = json.load(f)
        return data.get("orders", [])

    def _blocked_record(self, order: dict, reason: str) -> ExecutionRecord:
        return ExecutionRecord(
            idempotency_key=order.get("idempotency_key", ""),
            ticker=order.get("ticker", ""),
            side=order.get("side", ""),
            target_notional=float(order.get("target_notional", 0)),
            quantity=0.0,
            order_type=order.get("order_type", "market"),
            valid_for_date=order.get("valid_for_date", ""),
            submitted_at=datetime.utcnow().isoformat(),
            status="blocked",
            filled_price=None,
            filled_quantity=0.0,
            error_message=None,
            block_reason=reason,
        )

    def _save_fill_log(self, records: List[ExecutionRecord], plan_date: date) -> None:
        date_str = plan_date.strftime("%Y%m%d")
        log_path = self.fill_logs_dir / f"fill_log_{date_str}.json"
        data = {
            "date": date_str,
            "dry_run": self.dry_run,
            "records": [asdict(r) for r in records],
        }
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info("Fill log kaydedildi: %s", log_path)

