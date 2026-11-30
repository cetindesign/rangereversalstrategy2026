"""Risk, pozisyon büyüklüğü ve devre kesici (Circuit Breaker) modülü.

Sorumluluklar:
    1. Kasa bakiyesine (örn. 200 USDT) göre işlem başı maksimum riski %2-%3
       (4-6 USDT) ile sınırlandırmak; kalan günlük zarar bütçesini aşmamak.
    2. Stop-Loss seviyesini otomatik olarak fakeout fitilinin veya range
       sınırının hemen dışına (`sl_buffer_atr_mult * ATR` tamponu ile) yerleştirmek.
    3. Stop-Loss mesafesine (ve tahmini komisyonlara) göre pozisyon büyüklüğünü
       (lot/kontrat miktarını) ve kaldıraç sınırını otomatik hesaplamak.
    4. Net Risk/Ödül (R:R) oranı 1:2 altında kalan tüm sinyalleri kesin reddetmek.
    5. Devre Kesici (Circuit Breaker): Günlük maksimum zarar (%5), günlük hedef
       kâr bandı (20-50 USDT) veya ardışık zarar sınırına ulaşılınca o UTC günü
       için yeni işlem açmayı otomatik durdurmak.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Optional

from config import CircuitBreakerConfig, RiskConfig, TakeProfitMode
from src.models import RiskPlan, SignalDirection, TradeSignal


@dataclass
class DailyAccountState:
    """Gün içi gerçekleşen kâr/zarar ve devre kesici takip durumu."""

    trading_day: date
    starting_balance_usdt: float
    current_balance_usdt: float
    realized_pnl_usdt: float = 0.0
    trades_closed_today: int = 0
    consecutive_losses: int = 0
    is_halted: bool = False
    halt_reason: Optional[str] = None


class RiskManager:
    """Matematiksel sermaye koruma, pozisyon boyutlandırma ve devre kesici motoru."""

    def __init__(
        self,
        risk_config: RiskConfig,
        circuit_breaker_config: CircuitBreakerConfig,
        now: Optional[datetime] = None,
    ) -> None:
        self.risk_config = risk_config
        self.cb_config = circuit_breaker_config
        init_dt = self._normalize_utc(now)
        self.daily_state = DailyAccountState(
            trading_day=init_dt.date(),
            starting_balance_usdt=risk_config.initial_balance_usdt,
            current_balance_usdt=risk_config.initial_balance_usdt,
        )

    def check_circuit_breaker(
        self,
        now: Optional[datetime] = None,
    ) -> tuple[bool, Optional[str]]:
        """Devre kesici limitlerinin aşılıp aşılmadığını kontrol eder.

        Returns:
            (is_allowed, halt_reason): İşlem açmaya izin varsa `(True, None)`,
            devre kesici tetiklendiyse `(False, neden)`.
        """
        self._rollover_day_if_needed(now)
        state = self.daily_state

        if state.current_balance_usdt <= 0:
            state.is_halted = True
            state.halt_reason = "Kasa bakiyesi tükendi (<= 0 USDT)."
            return False, state.halt_reason

        daily_loss_limit = state.starting_balance_usdt * self.cb_config.daily_max_loss_pct
        if state.realized_pnl_usdt <= -daily_loss_limit:
            state.is_halted = True
            state.halt_reason = (
                f"Günlük maksimum zarar limiti aşıldı: "
                f"{state.realized_pnl_usdt:.2f} USDT <= -{daily_loss_limit:.2f} USDT "
                f"(%{self.cb_config.daily_max_loss_pct * 100:.1f})."
            )
            return False, state.halt_reason

        if state.realized_pnl_usdt >= self.cb_config.daily_profit_stop_usdt:
            state.is_halted = True
            state.halt_reason = (
                f"Günlük hedef kâr limitine ulaşıldı: "
                f"+{state.realized_pnl_usdt:.2f} USDT >= "
                f"+{self.cb_config.daily_profit_stop_usdt:.2f} USDT. Gün kapatıldı."
            )
            return False, state.halt_reason

        if state.consecutive_losses >= self.cb_config.max_consecutive_losses:
            state.is_halted = True
            state.halt_reason = (
                f"Ardışık zarar limitine ulaşıldı: "
                f"{state.consecutive_losses} üst üste zarar."
            )
            return False, state.halt_reason

        state.is_halted = False
        state.halt_reason = None
        return True, None

    def calculate_stop_loss(self, signal: TradeSignal) -> float:
        """Stop-Loss'u fakeout fitili veya range sınırının hemen dışına yerleştirir."""
        buffer = max(signal.atr_value, 0.0) * self.risk_config.sl_buffer_atr_mult
        if signal.direction == SignalDirection.LONG:
            return signal.invalidation_price - buffer
        return signal.invalidation_price + buffer

    def select_take_profit(self, signal: TradeSignal) -> float:
        """Konfigürasyona göre Take-Profit hedefini (bant ortası veya karşı sınır) seçer."""
        if self.risk_config.tp_mode == TakeProfitMode.MIDPOINT:
            return signal.suggested_tp_mid
        return signal.suggested_tp_opposite

    def evaluate_signal(
        self,
        signal: TradeSignal,
        open_positions_count: int = 0,
        now: Optional[datetime] = None,
    ) -> RiskPlan:
        """Sinyali risk kuralları ve devre kesici süzgecinden geçirir.

        Tüm kurallar sağlanırsa onaylı `RiskPlan`, aksi halde ret gerekçesiyle
        birlikte `approved=False` döndürür.
        """
        # 1. Devre Kesici Kontrolü
        allowed, halt_reason = self.check_circuit_breaker(now=now)
        if not allowed:
            return RiskPlan(approved=False, signal=signal, rejection_reason=halt_reason)

        # 2. Eşzamanlı Açık Pozisyon Limiti
        if open_positions_count >= self.risk_config.max_open_positions:
            return RiskPlan(
                approved=False,
                signal=signal,
                rejection_reason=(
                    f"Maksimum açık pozisyon limitine ulaşıldı "
                    f"({open_positions_count}/{self.risk_config.max_open_positions})."
                ),
            )

        entry = signal.entry_price
        if entry <= 0:
            return RiskPlan(
                approved=False,
                signal=signal,
                rejection_reason="Geçersiz giriş fiyatı (<= 0).",
            )

        # 3. Stop-Loss ve Take-Profit Hesabı
        stop_loss = self.calculate_stop_loss(signal)
        take_profit = self.select_take_profit(signal)

        if signal.direction == SignalDirection.LONG:
            if stop_loss <= 0 or stop_loss >= entry:
                return RiskPlan(
                    approved=False,
                    signal=signal,
                    rejection_reason=(
                        f"LONG için geçersiz Stop-Loss ({stop_loss:.4f} >= giriş {entry:.4f})."
                    ),
                )
            if take_profit <= entry:
                return RiskPlan(
                    approved=False,
                    signal=signal,
                    rejection_reason=(
                        f"LONG için geçersiz Take-Profit ({take_profit:.4f} <= giriş {entry:.4f})."
                    ),
                )
            gross_risk_per_unit = entry - stop_loss
            gross_reward_per_unit = take_profit - entry
        else:
            if stop_loss <= entry:
                return RiskPlan(
                    approved=False,
                    signal=signal,
                    rejection_reason=(
                        f"SHORT için geçersiz Stop-Loss ({stop_loss:.4f} <= giriş {entry:.4f})."
                    ),
                )
            if take_profit >= entry:
                return RiskPlan(
                    approved=False,
                    signal=signal,
                    rejection_reason=(
                        f"SHORT için geçersiz Take-Profit ({take_profit:.4f} >= giriş {entry:.4f})."
                    ),
                )
            gross_risk_per_unit = stop_loss - entry
            gross_reward_per_unit = entry - take_profit

        # 4. Komisyon + Slippage Düzeltmeli Net Risk/Ödül (R:R >= 1:2) Kapısı
        partial_tp_price: Optional[float] = None
        partial_tp_ratio = 0.0
        effective_gross_reward = gross_reward_per_unit

        if (
            self.risk_config.enable_partial_tp
            and self.risk_config.tp_mode == TakeProfitMode.OPPOSITE_BOUNDARY
        ):
            mid = signal.suggested_tp_mid
            mid_valid = (
                (signal.direction == SignalDirection.LONG and entry < mid < take_profit)
                or (signal.direction == SignalDirection.SHORT and take_profit < mid < entry)
            )
            if mid_valid:
                partial_tp_price = round(mid, 6)
                partial_tp_ratio = self.risk_config.partial_tp_close_ratio
                mid_reward = abs(mid - entry)
                effective_gross_reward = (
                    (partial_tp_ratio * mid_reward)
                    + ((1.0 - partial_tp_ratio) * gross_reward_per_unit)
                )

        round_trip_cost_per_unit = (
            entry * (self.risk_config.taker_fee_rate + self.risk_config.slippage_rate) * 2.0
        )
        net_risk_per_unit = gross_risk_per_unit + round_trip_cost_per_unit
        net_reward_per_unit = effective_gross_reward - round_trip_cost_per_unit

        if net_reward_per_unit <= 0 or net_risk_per_unit <= 0:
            return RiskPlan(
                approved=False,
                signal=signal,
                stop_loss=stop_loss,
                take_profit=take_profit,
                rejection_reason="Komisyon ve kayma sonrası net ödül pozitif değil.",
            )

        rr_ratio = net_reward_per_unit / net_risk_per_unit
        if rr_ratio < self.risk_config.min_risk_reward_ratio:
            return RiskPlan(
                approved=False,
                signal=signal,
                stop_loss=stop_loss,
                take_profit=take_profit,
                risk_reward_ratio=round(rr_ratio, 3),
                rejection_reason=(
                    f"Yetersiz Risk/Ödül oranı: 1:{rr_ratio:.2f} < "
                    f"1:{self.risk_config.min_risk_reward_ratio:.2f}"
                ),
            )

        # 5. İşlem Başı Risk Bütçesi & Kalan Günlük Zarar Bütçesi Koruması
        state = self.daily_state
        target_risk_usdt = state.current_balance_usdt * self.risk_config.risk_per_trade_pct
        daily_loss_limit = state.starting_balance_usdt * self.cb_config.daily_max_loss_pct
        remaining_daily_loss_budget = daily_loss_limit + state.realized_pnl_usdt

        allowed_risk_usdt = min(target_risk_usdt, remaining_daily_loss_budget)
        if allowed_risk_usdt <= 0:
            return RiskPlan(
                approved=False,
                signal=signal,
                stop_loss=stop_loss,
                take_profit=take_profit,
                risk_reward_ratio=round(rr_ratio, 3),
                rejection_reason="Kalan günlük risk bütçesi yetersiz.",
            )

        # 6. Pozisyon Büyüklüğü (Lot/Kontrat) ve Maksimum Kaldıraç Sınırı
        position_size_qty = allowed_risk_usdt / net_risk_per_unit
        notional_value_usdt = position_size_qty * entry

        max_notional_usdt = state.current_balance_usdt * self.risk_config.max_leverage
        if notional_value_usdt > max_notional_usdt:
            notional_value_usdt = max_notional_usdt
            position_size_qty = notional_value_usdt / entry
            allowed_risk_usdt = position_size_qty * net_risk_per_unit

        return RiskPlan(
            approved=True,
            signal=signal,
            stop_loss=round(stop_loss, 6),
            take_profit=round(take_profit, 6),
            risk_reward_ratio=round(rr_ratio, 3),
            risk_amount_usdt=round(allowed_risk_usdt, 4),
            position_size_qty=round(position_size_qty, 8),
            notional_value_usdt=round(notional_value_usdt, 4),
            rejection_reason=None,
            partial_tp_price=partial_tp_price,
            partial_tp_ratio=partial_tp_ratio,
        )

    def record_trade_result(
        self,
        realized_pnl_usdt: float,
        now: Optional[datetime] = None,
    ) -> DailyAccountState:
        """Kapanan işlemin gerçekleşen PnL'ini kasa ve devre kesiciye işler."""
        self._rollover_day_if_needed(now)
        state = self.daily_state

        state.current_balance_usdt = round(state.current_balance_usdt + realized_pnl_usdt, 4)
        state.realized_pnl_usdt = round(state.realized_pnl_usdt + realized_pnl_usdt, 4)
        state.trades_closed_today += 1

        if realized_pnl_usdt < 0:
            state.consecutive_losses += 1
        elif realized_pnl_usdt > 0:
            state.consecutive_losses = 0

        self.check_circuit_breaker(now=now)
        return state

    def _rollover_day_if_needed(self, now: Optional[datetime] = None) -> None:
        """Yeni UTC günü başladığında günlük PnL ve devre kesici sayaçlarını sıfırlar."""
        current_day = self._normalize_utc(now).date()
        if current_day > self.daily_state.trading_day:
            self.daily_state = DailyAccountState(
                trading_day=current_day,
                starting_balance_usdt=self.daily_state.current_balance_usdt,
                current_balance_usdt=self.daily_state.current_balance_usdt,
            )

    @staticmethod
    def _normalize_utc(dt: Optional[datetime]) -> datetime:
        if dt is None:
            return datetime.now(timezone.utc)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
