"""Modüller arası paylaşılan değiştirilemez (immutable) veri modelleri.

Tüm bileşenler (`market_scanner`, `strategy`, `risk_manager`, `executor`,
`notifier`, `backtest`) birbiriyle gevşek bağlı (loosely coupled) kalmak için
buradaki standart sözleşmeler üzerinden haberleşir.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class SignalDirection(str, Enum):
    """İşlem yönü."""

    LONG = "LONG"
    SHORT = "SHORT"


class SetupType(str, Enum):
    """Tetiklenen Range Reversal kurulum türü."""

    BOUNDARY_BOUNCE = "BOUNDARY_BOUNCE"
    LIQUIDITY_SWEEP_FAKEOUT = "LIQUIDITY_SWEEP_FAKEOUT"


class CandlePattern(str, Enum):
    """Tespit edilen ters yönlü mum formasyonu."""

    NONE = "NONE"
    BULLISH_PIN_BAR = "BULLISH_PIN_BAR"
    BEARISH_PIN_BAR = "BEARISH_PIN_BAR"
    BULLISH_ENGULFING = "BULLISH_ENGULFING"
    BEARISH_ENGULFING = "BEARISH_ENGULFING"


class RsiConfirmation(str, Enum):
    """Tespit edilen RSI dönüş / uyumsuzluk onayı."""

    NONE = "NONE"
    OVERSOLD_REVERSAL = "OVERSOLD_REVERSAL"
    OVERBOUGHT_REVERSAL = "OVERBOUGHT_REVERSAL"
    BULLISH_DIVERGENCE = "BULLISH_DIVERGENCE"
    BEARISH_DIVERGENCE = "BEARISH_DIVERGENCE"


@dataclass(frozen=True)
class RangeContext:
    """Piyasa tarayıcısının (`market_scanner`) ürettiği yatay bant özeti."""

    symbol: str
    timeframe: str
    range_high: float
    range_low: float
    adx: float
    bb_width: float
    atr: float
    is_range_bound: bool
    rejection_reason: Optional[str] = None
    support_touches: int = 0
    resistance_touches: int = 0
    htf_adx: Optional[float] = None

    @property
    def range_height(self) -> float:
        return self.range_high - self.range_low

    @property
    def range_mid(self) -> float:
        return self.range_low + (self.range_height / 2.0)

    def position_ratio(self, price: float) -> float:
        """Fiyatın bant içindeki normalize konumunu döndürür (0.0=Destek, 1.0=Direnç)."""
        if self.range_height <= 0:
            return 0.5
        return (price - self.range_low) / self.range_height


@dataclass(frozen=True)
class TradeSignal:
    """Strateji motorunun (`strategy`) ürettiği doğrulanmış ham işlem sinyali."""

    symbol: str
    timeframe: str
    timestamp: datetime
    direction: SignalDirection
    setup_type: SetupType
    entry_price: float
    invalidation_price: float  # Fakeout fitil ucu veya range sınırı (SL referansı)
    suggested_tp_mid: float
    suggested_tp_opposite: float
    candle_pattern: CandlePattern
    rsi_confirmation: RsiConfirmation
    rsi_value: float
    atr_value: float
    range_position_ratio: float
    range_context: RangeContext
    volume_ratio: float = 1.0
    notes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class RiskPlan:
    """Risk yöneticisinin (`risk_manager`) onayladığı veya reddettiği pozisyon planı."""

    approved: bool
    signal: TradeSignal
    stop_loss: float = 0.0
    take_profit: float = 0.0
    risk_reward_ratio: float = 0.0
    risk_amount_usdt: float = 0.0
    position_size_qty: float = 0.0
    notional_value_usdt: float = 0.0
    rejection_reason: Optional[str] = None
    partial_tp_price: Optional[float] = None
    partial_tp_ratio: float = 0.0
