"""Paper Trading (sanal bakiye) işlem yürütme ve işlem günlüğü modülü.

İlk aşamada gerçek para ile emir gönderilmez. Onaylanan `RiskPlan` nesneleri
sanal portföyde takip edilir, her açılış ve kapanış olayı denetlenebilir
JSONL formatında (`data/paper_trades.jsonl`) kaydedilir.

Muhafazakâr Dolum Kuralı (Conservative Fill):
    Aynı mum içerisinde hem Stop-Loss hem Take-Profit fiyat aralığı görülürse
    iyimser varsayım yapılmaz; her zaman önce Stop-Loss tetiklenmiş kabul edilir.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from config import TradingMode
from src.models import RiskPlan, SignalDirection

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PaperPosition:
    """Açık sanal pozisyon kaydı."""

    position_id: str
    symbol: str
    timeframe: str
    direction: SignalDirection
    entry_time: datetime
    entry_price: float
    stop_loss: float
    take_profit: float
    quantity: float
    risk_amount_usdt: float
    risk_reward_ratio: float
    setup_type: str
    candle_pattern: str
    rsi_confirmation: str
    fee_rate: float


@dataclass(frozen=True)
class ClosedTrade:
    """Kapanmış sanal işlem ve gerçekleşen net kâr/zarar kaydı."""

    position_id: str
    symbol: str
    timeframe: str
    direction: SignalDirection
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    stop_loss: float
    take_profit: float
    quantity: float
    exit_reason: str  # "TAKE_PROFIT", "STOP_LOSS", "MANUAL_CLOSE"
    gross_pnl_usdt: float
    fees_usdt: float
    net_pnl_usdt: float
    setup_type: str
    candle_pattern: str
    rsi_confirmation: str


class PaperExecutor:
    """Sanal bakiye ile pozisyon açma, SL/TP takibi ve JSONL günlüğü yöneticisi."""

    def __init__(
        self,
        mode: TradingMode,
        journal_path: Optional[Path] = None,
        taker_fee_rate: float = 0.00055,
    ) -> None:
        self.mode = mode
        self.journal_path = journal_path
        self.taker_fee_rate = taker_fee_rate
        self.open_positions: dict[str, PaperPosition] = {}
        self.closed_trades: list[ClosedTrade] = []

    @property
    def open_positions_count(self) -> int:
        return len(self.open_positions)

    def has_open_position(self, symbol: str) -> bool:
        return symbol in self.open_positions

    def execute_plan(self, plan: RiskPlan) -> Optional[PaperPosition]:
        """Onaylı RiskPlan'ı çalışma moduna göre işler.

        - `SIGNAL_ONLY`: Pozisyon açmaz, yalnızca sinyal günlüğüne yazar.
        - `PAPER`: Paritede açık pozisyon yoksa sanal pozisyon açar.
        """
        if not plan.approved:
            logger.debug("Reddedilmiş RiskPlan yürütülmedi: %s", plan.rejection_reason)
            return None

        sig = plan.signal
        if self.mode == TradingMode.SIGNAL_ONLY:
            self._append_journal(
                {
                    "event": "SIGNAL_ONLY",
                    "timestamp": sig.timestamp.isoformat(),
                    "symbol": sig.symbol,
                    "direction": sig.direction.value,
                    "entry_price": sig.entry_price,
                    "stop_loss": plan.stop_loss,
                    "take_profit": plan.take_profit,
                    "rr_ratio": plan.risk_reward_ratio,
                    "risk_amount_usdt": plan.risk_amount_usdt,
                    "quantity": plan.position_size_qty,
                }
            )
            return None

        if self.has_open_position(sig.symbol):
            logger.info("Paritede zaten açık pozisyon var (%s); yeni giriş atlandı.", sig.symbol)
            return None

        position = PaperPosition(
            position_id=uuid.uuid4().hex[:12],
            symbol=sig.symbol,
            timeframe=sig.timeframe,
            direction=sig.direction,
            entry_time=sig.timestamp,
            entry_price=sig.entry_price,
            stop_loss=plan.stop_loss,
            take_profit=plan.take_profit,
            quantity=plan.position_size_qty,
            risk_amount_usdt=plan.risk_amount_usdt,
            risk_reward_ratio=plan.risk_reward_ratio,
            setup_type=sig.setup_type.value,
            candle_pattern=sig.candle_pattern.value,
            rsi_confirmation=sig.rsi_confirmation.value,
            fee_rate=self.taker_fee_rate,
        )
        self.open_positions[sig.symbol] = position

        self._append_journal(
            {
                "event": "OPEN",
                **self._serialize_record(position),
            }
        )
        logger.info(
            "PAPER POZİSYON AÇILDI | %s %s @ %.4f | SL=%.4f | TP=%.4f | Miktar=%.6f",
            position.direction.value,
            position.symbol,
            position.entry_price,
            position.stop_loss,
            position.take_profit,
            position.quantity,
        )
        return position

    def update_open_positions(
        self,
        symbol: str,
        high: float,
        low: float,
        close: float,
        candle_time: Optional[datetime] = None,
    ) -> Optional[ClosedTrade]:
        """Paritedeki açık sanal pozisyonun SL veya TP tetiklenmesini kontrol eder.

        Aynı mum içinde hem SL hem TP aralığı görülürse muhafazakâr olarak
        Stop-Loss önce gerçekleşmiş kabul edilir.
        """
        pos = self.open_positions.get(symbol)
        if pos is None:
            return None

        exit_price: Optional[float] = None
        exit_reason: Optional[str] = None

        if pos.direction == SignalDirection.LONG:
            if low <= pos.stop_loss:
                exit_price = pos.stop_loss
                exit_reason = "STOP_LOSS"
            elif high >= pos.take_profit:
                exit_price = pos.take_profit
                exit_reason = "TAKE_PROFIT"
        else:
            if high >= pos.stop_loss:
                exit_price = pos.stop_loss
                exit_reason = "STOP_LOSS"
            elif low <= pos.take_profit:
                exit_price = pos.take_profit
                exit_reason = "TAKE_PROFIT"

        if exit_price is None or exit_reason is None:
            return None

        return self._close_position(
            pos=pos,
            exit_price=exit_price,
            exit_reason=exit_reason,
            exit_time=candle_time or datetime.now(timezone.utc),
        )

    def force_close_position(
        self,
        symbol: str,
        exit_price: float,
        exit_time: Optional[datetime] = None,
        reason: str = "MANUAL_CLOSE",
    ) -> Optional[ClosedTrade]:
        """Açık bir sanal pozisyonu belirtilen fiyattan kapatır."""
        pos = self.open_positions.get(symbol)
        if pos is None:
            return None
        return self._close_position(
            pos=pos,
            exit_price=exit_price,
            exit_reason=reason,
            exit_time=exit_time or datetime.now(timezone.utc),
        )

    def _close_position(
        self,
        pos: PaperPosition,
        exit_price: float,
        exit_reason: str,
        exit_time: datetime,
    ) -> ClosedTrade:
        if pos.direction == SignalDirection.LONG:
            gross_pnl = (exit_price - pos.entry_price) * pos.quantity
        else:
            gross_pnl = (pos.entry_price - exit_price) * pos.quantity

        fees = (pos.entry_price + exit_price) * pos.quantity * pos.fee_rate
        net_pnl = gross_pnl - fees

        closed = ClosedTrade(
            position_id=pos.position_id,
            symbol=pos.symbol,
            timeframe=pos.timeframe,
            direction=pos.direction,
            entry_time=pos.entry_time,
            exit_time=exit_time,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            stop_loss=pos.stop_loss,
            take_profit=pos.take_profit,
            quantity=pos.quantity,
            exit_reason=exit_reason,
            gross_pnl_usdt=round(gross_pnl, 4),
            fees_usdt=round(fees, 4),
            net_pnl_usdt=round(net_pnl, 4),
            setup_type=pos.setup_type,
            candle_pattern=pos.candle_pattern,
            rsi_confirmation=pos.rsi_confirmation,
        )

        del self.open_positions[pos.symbol]
        self.closed_trades.append(closed)

        self._append_journal(
            {
                "event": "CLOSE",
                **self._serialize_record(closed),
            }
        )
        logger.info(
            "PAPER POZİSYON KAPANDI | %s %s (%s) @ %.4f | Net PnL: %+.2f USDT",
            closed.direction.value,
            closed.symbol,
            closed.exit_reason,
            closed.exit_price,
            closed.net_pnl_usdt,
        )
        return closed

    def _append_journal(self, payload: dict) -> None:
        if self.journal_path is None:
            return
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        with self.journal_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    @staticmethod
    def _serialize_record(record: PaperPosition | ClosedTrade) -> dict:
        data = asdict(record)
        for key, value in list(data.items()):
            if isinstance(value, datetime):
                data[key] = value.isoformat()
            elif isinstance(value, SignalDirection):
                data[key] = value.value
        return data
