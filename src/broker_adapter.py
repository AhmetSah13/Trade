"""
Broker adapter katmanı.

Amaç: paper trading pipeline ile gelecekteki gerçek broker entegrasyonu
arasında tek tip bir arayüz sağlamak.

Şu an desteklenen mod: "simulated"
Gelecekte eklenecek: "alpaca", "ibkr" gibi gerçek broker adaptörleri.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from enum import Enum

logger = logging.getLogger(__name__)


class BrokerMode(str, Enum):
    SIMULATED = "simulated"
    ALPACA = "alpaca"
    # Gelecekte: IBKR = "ibkr"


class OrderStatus(str, Enum):
    PENDING = "pending"
    FILLED = "filled"
    PARTIAL = "partial"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


@dataclass
class Order:
    """Tek bir emir."""
    order_id: str
    ticker: str
    side: str                    # "buy" veya "sell"
    quantity: float
    order_type: str              # "market" veya "limit"
    limit_price: Optional[float] = None
    status: OrderStatus = OrderStatus.PENDING
    filled_price: Optional[float] = None
    filled_quantity: float = 0.0
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OrderResult:
    """Emir sonucu."""
    order_id: str
    ticker: str
    status: OrderStatus
    filled_price: Optional[float]
    filled_quantity: float
    error_message: Optional[str] = None


class BrokerAdapter:
    """
    Broker soyutlama katmanı.
    Tüm broker modları bu sınıftan türetilir veya bu sınıf
    simulated mod için doğrudan kullanılır.
    """

    def __init__(self, mode: BrokerMode = BrokerMode.SIMULATED) -> None:
        self.mode = mode
        self._order_log: List[Order] = []
        logger.info("BrokerAdapter başlatıldı: mode=%s", mode)

    def submit_order(
        self,
        ticker: str,
        side: str,
        quantity: float,
        order_type: str = "market",
        limit_price: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> OrderResult:
        """
        Emir gönderir. Simulated modda anında dolar.
        Gerçek broker modlarında override edilecek.
        """
        import uuid
        order_id = str(uuid.uuid4())[:8]
        order = Order(
            order_id=order_id,
            ticker=ticker,
            side=side,
            quantity=quantity,
            order_type=order_type,
            limit_price=limit_price,
            metadata=metadata or {},
        )
        result = self._execute(order)
        self._order_log.append(order)
        logger.info(
            "Emir sonucu: ticker=%s side=%s qty=%.2f status=%s filled_price=%s",
            ticker, side, quantity, result.status, result.filled_price,
        )
        return result

    def _execute(self, order: Order) -> OrderResult:
        """
        Simulated execution: limit_price varsa onu, yoksa None döner
        (caller fill price'ı market veriden alır).
        Gerçek broker adaptörleri bu metodu override eder.
        """
        if self.mode != BrokerMode.SIMULATED:
            raise NotImplementedError(
                f"Broker modu '{self.mode}' henüz uygulanmadı. "
                "Şu an sadece 'simulated' modu destekleniyor."
            )
        order.status = OrderStatus.FILLED
        order.filled_price = order.limit_price  # None ise caller market fiyat kullanır
        order.filled_quantity = order.quantity
        return OrderResult(
            order_id=order.order_id,
            ticker=order.ticker,
            status=OrderStatus.FILLED,
            filled_price=order.filled_price,
            filled_quantity=order.filled_quantity,
        )

    def cancel_order(self, order_id: str) -> bool:
        """
        Emir iptal eder. Simulated modda her zaman True döner.
        Gerçek broker modlarında override edilecek.
        """
        for order in self._order_log:
            if order.order_id == order_id and order.status == OrderStatus.PENDING:
                order.status = OrderStatus.CANCELLED
                logger.info("Emir iptal edildi: order_id=%s", order_id)
                return True
        logger.warning("İptal edilecek PENDING emir bulunamadı: order_id=%s", order_id)
        return False

    def get_order_log(self) -> List[Dict[str, Any]]:
        """Tüm emir geçmişini dict listesi olarak döndürür."""
        return [
            {
                "order_id": o.order_id,
                "ticker": o.ticker,
                "side": o.side,
                "quantity": o.quantity,
                "order_type": o.order_type,
                "limit_price": o.limit_price,
                "status": o.status.value,
                "filled_price": o.filled_price,
                "filled_quantity": o.filled_quantity,
                "error_message": o.error_message,
            }
            for o in self._order_log
        ]

    def is_idempotent_check(self, ticker: str, side: str, date_str: str) -> bool:
        """
        Aynı gün aynı ticker için aynı yönde emir zaten gönderildi mi?
        Idempotency kontrolü — çift emir önler.
        """
        for o in self._order_log:
            if (
                o.ticker == ticker
                and o.side == side
                and o.metadata.get("date") == date_str
                and o.status in (OrderStatus.FILLED, OrderStatus.PENDING)
            ):
                logger.warning(
                    "Idempotency ihlali engellendi: ticker=%s side=%s date=%s",
                    ticker, side, date_str,
                )
                return True
        return False


class AlpacaAdapter(BrokerAdapter):
    """
    Alpaca paper/live trading adapter.
    alpaca-py SDK kullanır.
    API key'ler .env üzerinden okunur (kod içinde asla hardcode etme).

    Kullanım:
        adapter = AlpacaAdapter()          # .env'den okur
        result  = adapter.submit_order(...)
    """

    def __init__(self) -> None:
        super().__init__(mode=BrokerMode.ALPACA)
        api_key = os.environ.get("ALPACA_API_KEY", "")
        api_secret = os.environ.get("ALPACA_API_SECRET", "")
        base_url = os.environ.get(
            "ALPACA_BASE_URL", "https://paper-api.alpaca.markets"
        )
        paper = "paper" in base_url

        if not api_key or not api_secret:
            raise EnvironmentError(
                "ALPACA_API_KEY ve ALPACA_API_SECRET ortam değişkenleri "
                "ayarlanmamış. Lütfen .env dosyasını kontrol et."
            )

        from alpaca.trading.client import TradingClient

        self._client = TradingClient(
            api_key=api_key,
            secret_key=api_secret,
            paper=paper,
        )
        logger.info(
            "AlpacaAdapter başlatıldı: base_url=%s paper=%s", base_url, paper
        )

    def _execute(self, order: Order) -> OrderResult:
        """
        Alpaca'ya market veya limit emir gönderir.
        Doldurulmuş (filled) emir bilgisini döndürür.
        """
        from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce

        side = OrderSide.BUY if order.side == "buy" else OrderSide.SELL
        tif = TimeInForce.DAY

        try:
            if order.order_type == "market":
                req = MarketOrderRequest(
                    symbol=order.ticker,
                    qty=order.quantity,
                    side=side,
                    time_in_force=tif,
                )
            else:
                if order.limit_price is None:
                    raise ValueError("Limit emir için limit_price zorunlu.")
                req = LimitOrderRequest(
                    symbol=order.ticker,
                    qty=order.quantity,
                    side=side,
                    time_in_force=tif,
                    limit_price=order.limit_price,
                )

            alpaca_order = self._client.submit_order(req)

            order.status = OrderStatus.FILLED
            order.filled_price = float(alpaca_order.filled_avg_price or 0)
            order.filled_quantity = float(alpaca_order.filled_qty or order.quantity)
            order.metadata["alpaca_order_id"] = str(alpaca_order.id)

            return OrderResult(
                order_id=order.order_id,
                ticker=order.ticker,
                status=OrderStatus.FILLED,
                filled_price=order.filled_price,
                filled_quantity=order.filled_quantity,
            )

        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Alpaca emir hatası: ticker=%s side=%s exc=%s",
                order.ticker, order.side, exc,
            )
            order.status = OrderStatus.REJECTED
            order.error_message = str(exc)
            return OrderResult(
                order_id=order.order_id,
                ticker=order.ticker,
                status=OrderStatus.REJECTED,
                filled_price=None,
                filled_quantity=0.0,
                error_message=str(exc),
            )

# Modül seviyesinde varsayılan simulated adapter (paper trading için)
_default_adapter: Optional[BrokerAdapter] = None


def get_default_adapter() -> BrokerAdapter:
    """
    TRADING_MODE env değişkenine göre adapter döndürür:
      paper / simulated → SimulatedAdapter (mevcut BrokerAdapter)
      alpaca            → AlpacaAdapter
    """
    global _default_adapter
    if _default_adapter is None:
        mode = os.environ.get("TRADING_MODE", "simulated").lower()
        if mode == "alpaca":
            _default_adapter = AlpacaAdapter()
        else:
            _default_adapter = BrokerAdapter(mode=BrokerMode.SIMULATED)
    return _default_adapter


def reset_default_adapter() -> None:
    """Test ve replay senaryolarında adapter'ı sıfırlar."""
    global _default_adapter
    _default_adapter = None
    logger.info("BrokerAdapter sıfırlandı.")

