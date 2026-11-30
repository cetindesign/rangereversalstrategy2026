"""Paper Trading (sanal bakiye) işlem yürütme, Kısmi TP / Breakeven ve işlem günlüğü modülü.

İlk aşamada gerçek para ile emir gönderilmez. Onaylanan `RiskPlan` nesneleri
sanal portföyde takip edilir; açılış, kısmi kâr al (Partial TP + Breakeven)
ve kapanış olayları JSONL formatında (`data/paper_trades.jsonl`) kaydedilir.

Muhafazakâr Dolum Kuralı (Conservative Fill):
    Aynı mum içerisinde hem Stop-Loss hem (Kısmi veya Tam) Take-Profit fiyat
    aralığı görülürse iyimser varsayım yapılmaz; her zaman önce Stop-Loss
    tetiklenmiş kabul edilir.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from config import TradingMode
from src.models import RiskPlan, SignalDirection

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PaperPosition:
    """Açık sanal pozisyon kaydı (kısmi TP ve breakeven durumu dahil)."""

    position_id: str
    symbol: str
    timeframe: str
    direction: SignalDirection
    entry_time: datetime
    entry_price: float
    stop_loss: float
    take_profit: float
    quantity: float
    remaining_quantity: float
    risk_amount_usdt: float
    risk_reward_ratio: float
    setup_type: str
    candle_pattern: str
    rsi_confirmation: str
    fee_rate: float
    slippage_rate: float = 0.0002
    partial_tp_price: Optional[float] = None
    partial_tp_ratio: float = 0.0
    partial_tp_hit: bool = False
    breakeven_active: bool = False
    realized_partial_gross_usdt: float = 0.0
    realized_partial_fees_usdt: float = 0.0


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
    exit_reason: str  # "TAKE_PROFIT", "STOP_LOSS", "BREAKEVEN_STOP", "MANUAL_CLOSE"
    gross_pnl_usdt: float
    fees_usdt: float
    net_pnl_usdt: float
    setup_type: str
    candle_pattern: str
    rsi_confirmation: str
    partial_tp_hit: bool = False


class PaperExecutor:
    """Sanal bakiye ile pozisyon açma, Kısmi TP / Breakeven ve JSONL günlüğü yöneticisi."""

    def __init__(
        self,
        mode: TradingMode,
        journal_path: Optional[Path] = None,
        taker_fee_rate: float = 0.00055,
        slippage_rate: float = 0.0002,
        move_sl_to_breakeven: bool = True,
    ) -> None:
        self.mode = mode
        self.journal_path = journal_path
        self.taker_fee_rate = taker_fee_rate
        self.slippage_rate = slippage_rate
        self.move_sl_to_breakeven = move_sl_to_breakeven
        self.open_positions: dict[str, PaperPosition] = {}
        self.closed_trades: list[ClosedTrade] = []
        self.partial_tps_triggered: int = 0

    @property
    def open_positions_count(self) -> int:
        return len(self.open_positions)

    def has_open_position(self, symbol: str) -> bool:
        return symbol in self.open_positions

    def execute_plan(self, plan: RiskPlan) -> Optional[PaperPosition]:
        """Onaylı RiskPlan'ı çalışma moduna göre işler."""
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
                    "partial_tp": plan.partial_tp_price,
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

        # Gerçekçi giriş kayması (slippage): LONG daha yukarıdan, SHORT daha aşağıdan dolar
        filled_entry = self._apply_slippage(
            price=sig.entry_price,
            direction=sig.direction,
            is_entry=True,
        )

        position = PaperPosition(
            position_id=uuid.uuid4().hex[:12],
            symbol=sig.symbol,
            timeframe=sig.timeframe,
            direction=sig.direction,
            entry_time=sig.timestamp,
            entry_price=filled_entry,
            stop_loss=plan.stop_loss,
            take_profit=plan.take_profit,
            quantity=plan.position_size_qty,
            remaining_quantity=plan.position_size_qty,
            risk_amount_usdt=plan.risk_amount_usdt,
            risk_reward_ratio=plan.risk_reward_ratio,
            setup_type=sig.setup_type.value,
            candle_pattern=sig.candle_pattern.value,
            rsi_confirmation=sig.rsi_confirmation.value,
            fee_rate=self.taker_fee_rate,
            slippage_rate=self.slippage_rate,
            partial_tp_price=plan.partial_tp_price,
            partial_tp_ratio=plan.partial_tp_ratio,
        )
        self.open_positions[sig.symbol] = position

        self._append_journal(
            {
                "event": "OPEN",
                **self._serialize_record(position),
            }
        )
        logger.info(
            "PAPER POZİSYON AÇILDI | %s %s @ %.4f | SL=%.4f | TP1=%s | TP2=%.4f | Miktar=%.6f",
            position.direction.value,
            position.symbol,
            position.entry_price,
            position.stop_loss,
            f"{position.partial_tp_price:.4f}" if position.partial_tp_price else "-",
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
        """Paritedeki açık sanal pozisyonun SL, Kısmi TP (Breakeven) ve tam TP kontrolünü yapar.

        Muhafazakâr dolum kuralı: Aynı mumda SL de görülürse daima önce SL çalışır.
        """
        pos = self.open_positions.get(symbol)
        if pos is None:
            return None

        event_time = candle_time or datetime.now(timezone.utc)

        # 1. Önce muhafazakâr Stop-Loss kontrolü
        sl_hit = (
            low <= pos.stop_loss
            if pos.direction == SignalDirection.LONG
            else high >= pos.stop_loss
        )
        if sl_hit:
            reason = "BREAKEVEN_STOP" if pos.breakeven_active else "STOP_LOSS"
            return self._close_position(
                pos=pos,
                exit_price=pos.stop_loss,
                exit_reason=reason,
                exit_time=event_time,
            )

        # 2. Kısmi Kâr Al (Partial TP - Bant Ortası) + Otomatik Breakeven SL
        if (
            pos.partial_tp_price is not None
            and pos.partial_tp_ratio > 0
            and not pos.partial_tp_hit
        ):
            partial_hit = (
                high >= pos.partial_tp_price
                if pos.direction == SignalDirection.LONG
                else low <= pos.partial_tp_price
            )
            if partial_hit:
                pos = self._execute_partial_tp(pos, event_time=event_time)

        # 3. Ana Take-Profit kontrolü (kalan pozisyon için)
        tp_hit = (
            high >= pos.take_profit
            if pos.direction == SignalDirection.LONG
            else low <= pos.take_profit
        )
        if tp_hit:
            return self._close_position(
                pos=pos,
                exit_price=pos.take_profit,
                exit_reason="TAKE_PROFIT",
                exit_time=event_time,
            )

        return None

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

    def _execute_partial_tp(self, pos: PaperPosition, event_time: datetime) -> PaperPosition:
        assert pos.partial_tp_price is not None
        close_qty = pos.remaining_quantity * pos.partial_tp_ratio
        remaining_qty = pos.remaining_quantity - close_qty
        filled_exit = self._apply_slippage(
            price=pos.partial_tp_price,
            direction=pos.direction,
            is_entry=False,
        )

        gross_partial = self._leg_gross_pnl(pos.direction, pos.entry_price, filled_exit, close_qty)
        fees_partial = (pos.entry_price + filled_exit) * close_qty * pos.fee_rate

        new_sl = pos.stop_loss
        be_active = pos.breakeven_active
        if self.move_sl_to_breakeven:
            # Komisyon + kayma maliyetini karşılayan başa-baş (Breakeven) seviyesi
            be_buffer = pos.entry_price * (pos.fee_rate + pos.slippage_rate) * 2.0
            if pos.direction == SignalDirection.LONG:
                new_sl = max(pos.stop_loss, pos.entry_price + be_buffer)
            else:
                new_sl = min(pos.stop_loss, pos.entry_price - be_buffer)
            be_active = True

        updated = replace(
            pos,
            stop_loss=round(new_sl, 6),
            remaining_quantity=remaining_qty,
            partial_tp_hit=True,
            breakeven_active=be_active,
            realized_partial_gross_usdt=pos.realized_partial_gross_usdt + gross_partial,
            realized_partial_fees_usdt=pos.realized_partial_fees_usdt + fees_partial,
        )
        self.open_positions[pos.symbol] = updated
        self.partial_tps_triggered += 1

        self._append_journal(
            {
                "event": "PARTIAL_TP",
                "position_id": pos.position_id,
                "symbol": pos.symbol,
                "direction": pos.direction.value,
                "timestamp": event_time.isoformat(),
                "exit_price": round(filled_exit, 6),
                "closed_qty": round(close_qty, 8),
                "remaining_qty": round(remaining_qty, 8),
                "new_stop_loss": updated.stop_loss,
                "net_partial_pnl_usdt": round(gross_partial - fees_partial, 4),
            }
        )
        logger.info(
            "KISMİ TP ALINDI | %s %s @ %.4f | Kalan=%.6f | Yeni SL(BE)=%.4f",
            pos.direction.value,
            pos.symbol,
            filled_exit,
            remaining_qty,
            updated.stop_loss,
        )
        return updated

    def _close_position(
        self,
        pos: PaperPosition,
        exit_price: float,
        exit_reason: str,
        exit_time: datetime,
    ) -> ClosedTrade:
        filled_exit = self._apply_slippage(
            price=exit_price,
            direction=pos.direction,
            is_entry=False,
        )
        rem_gross = self._leg_gross_pnl(
            pos.direction,
            pos.entry_price,
            filled_exit,
            pos.remaining_quantity,
        )
        rem_fees = (pos.entry_price + filled_exit) * pos.remaining_quantity * pos.fee_rate

        total_gross = pos.realized_partial_gross_usdt + rem_gross
        total_fees = pos.realized_partial_fees_usdt + rem_fees
        total_net = total_gross - total_fees

        closed = ClosedTrade(
            position_id=pos.position_id,
            symbol=pos.symbol,
            timeframe=pos.timeframe,
            direction=pos.direction,
            entry_time=pos.entry_time,
            exit_time=exit_time,
            entry_price=round(pos.entry_price, 6),
            exit_price=round(filled_exit, 6),
            stop_loss=pos.stop_loss,
            take_profit=pos.take_profit,
            quantity=pos.quantity,
            exit_reason=exit_reason,
            gross_pnl_usdt=round(total_gross, 4),
            fees_usdt=round(total_fees, 4),
            net_pnl_usdt=round(total_net, 4),
            setup_type=pos.setup_type,
            candle_pattern=pos.candle_pattern,
            rsi_confirmation=pos.rsi_confirmation,
            partial_tp_hit=pos.partial_tp_hit,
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

    def _apply_slippage(self, price: float, direction: SignalDirection, is_entry: bool) -> float:
        if self.slippage_rate <= 0:
            return price
        # Her işlemde fiyat aleyhimize kayar (LONG giriş +, çıkış -; SHORT giriş -, çıkış +)
        adverse_up = (direction == SignalDirection.LONG and is_entry) or (
            direction == SignalDirection.SHORT and not is_entry
        )
        return price * (1.0 + self.slippage_rate) if adverse_up else price * (1.0 - self.slippage_rate)

    @staticmethod
    def _leg_gross_pnl(
        direction: SignalDirection,
        entry_price: float,
        exit_price: float,
        qty: float,
    ) -> float:
        if direction == SignalDirection.LONG:
            return (exit_price - entry_price) * qty
        return (entry_price - exit_price) * qty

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
