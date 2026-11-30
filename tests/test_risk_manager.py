"""RiskManager (SL/TP, 1:2 R:R kapısı, lot hesabı ve Devre Kesici) birim testleri."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from config import CircuitBreakerConfig, RiskConfig, TakeProfitMode
from src.models import (
    CandlePattern,
    RangeContext,
    RsiConfirmation,
    SetupType,
    SignalDirection,
    TradeSignal,
)
from src.risk_manager import RiskManager


def _make_signal(
    direction: SignalDirection = SignalDirection.LONG,
    entry: float = 100.8,
    invalidation: float = 99.5,
    range_low: float = 100.0,
    range_high: float = 110.0,
    atr: float = 0.5,
) -> TradeSignal:
    ctx = RangeContext(
        symbol="BTC/USDT:USDT",
        timeframe="15m",
        range_high=range_high,
        range_low=range_low,
        adx=18.0,
        bb_width=0.03,
        atr=atr,
        is_range_bound=True,
    )
    return TradeSignal(
        symbol="BTC/USDT:USDT",
        timeframe="15m",
        timestamp=datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc),
        direction=direction,
        setup_type=SetupType.LIQUIDITY_SWEEP_FAKEOUT,
        entry_price=entry,
        invalidation_price=invalidation,
        suggested_tp_mid=ctx.range_mid,
        suggested_tp_opposite=range_high if direction == SignalDirection.LONG else range_low,
        candle_pattern=(
            CandlePattern.BULLISH_PIN_BAR
            if direction == SignalDirection.LONG
            else CandlePattern.BEARISH_PIN_BAR
        ),
        rsi_confirmation=(
            RsiConfirmation.OVERSOLD_REVERSAL
            if direction == SignalDirection.LONG
            else RsiConfirmation.OVERBOUGHT_REVERSAL
        ),
        rsi_value=26.5 if direction == SignalDirection.LONG else 74.5,
        atr_value=atr,
        range_position_ratio=0.08 if direction == SignalDirection.LONG else 0.92,
        range_context=ctx,
    )


class TestRiskManager(unittest.TestCase):
    """Pozisyon boyutlandırma, R:R doğrulama ve devre kesici kurallarını test eder."""

    def setUp(self) -> None:
        self.day_one = datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc)
        self.risk_cfg = RiskConfig(
            initial_balance_usdt=200.0,
            risk_per_trade_pct=0.02,   # 4 USDT
            min_risk_reward_ratio=2.0,
            sl_buffer_atr_mult=0.20,
            tp_mode=TakeProfitMode.OPPOSITE_BOUNDARY,
            max_open_positions=2,
            max_leverage=3.0,
            taker_fee_rate=0.00055,
        )
        self.cb_cfg = CircuitBreakerConfig(
            daily_max_loss_pct=0.05,   # -10 USDT
            daily_profit_stop_usdt=30.0,
            max_consecutive_losses=3,
        )
        self.rm = RiskManager(self.risk_cfg, self.cb_cfg, now=self.day_one)

    def test_approves_valid_long_with_exact_sl_tp_and_position_sizing(self) -> None:
        # Entry=100.8, Invalidation=99.5, ATR=0.5 -> SL = 99.5 - 0.1 = 99.4 (mesafe 1.4)
        # TP = 110.0 (mesafe 9.2) -> R:R >> 2.0
        signal = _make_signal(
            direction=SignalDirection.LONG,
            entry=100.8,
            invalidation=99.5,
            atr=0.5,
        )
        plan = self.rm.evaluate_signal(signal, open_positions_count=0, now=self.day_one)

        self.assertTrue(plan.approved, plan.rejection_reason)
        self.assertAlmostEqual(plan.stop_loss, 99.4, places=5)
        self.assertAlmostEqual(plan.partial_tp_price or 0.0, 105.0, places=5)
        self.assertAlmostEqual(plan.partial_tp_ratio, 0.5, places=3)
        self.assertAlmostEqual(plan.take_profit, 110.0, places=5)
        self.assertGreater(plan.risk_reward_ratio, 4.0)
        self.assertAlmostEqual(plan.risk_amount_usdt, 4.0, places=2)
        self.assertLessEqual(plan.notional_value_usdt, 600.0)
        self.assertGreater(plan.position_size_qty, 0.0)

    def test_approves_valid_short_signal(self) -> None:
        # Entry=109.2, Invalidation=110.4, ATR=0.5 -> SL = 110.5, TP = 100.0
        signal = _make_signal(
            direction=SignalDirection.SHORT,
            entry=109.2,
            invalidation=110.4,
            atr=0.5,
        )
        plan = self.rm.evaluate_signal(signal, open_positions_count=0, now=self.day_one)

        self.assertTrue(plan.approved, plan.rejection_reason)
        self.assertAlmostEqual(plan.stop_loss, 110.5, places=5)
        self.assertAlmostEqual(plan.take_profit, 100.0, places=5)
        self.assertGreater(plan.risk_reward_ratio, 2.0)

    def test_rejects_signal_below_1_to_2_rr(self) -> None:
        # Midpoint TP modu: Entry=102.5, Invalidation=99.5, ATR=0.5 -> SL=99.4 (risk=3.1), TP=105.0 (reward=2.5) -> R:R < 1
        midpoint_cfg = RiskConfig(
            initial_balance_usdt=200.0,
            risk_per_trade_pct=0.02,
            tp_mode=TakeProfitMode.MIDPOINT,
        )
        rm = RiskManager(midpoint_cfg, self.cb_cfg, now=self.day_one)
        signal = _make_signal(
            direction=SignalDirection.LONG,
            entry=102.5,
            invalidation=99.5,
            atr=0.5,
        )
        plan = rm.evaluate_signal(signal, now=self.day_one)

        self.assertFalse(plan.approved)
        self.assertLess(plan.risk_reward_ratio, 2.0)
        self.assertIsNotNone(plan.rejection_reason)
        assert plan.rejection_reason is not None
        self.assertIn("Risk/Ödül", plan.rejection_reason)

    def test_rejects_when_max_open_positions_reached(self) -> None:
        signal = _make_signal()
        plan = self.rm.evaluate_signal(signal, open_positions_count=2, now=self.day_one)
        self.assertFalse(plan.approved)
        self.assertIn("Maksimum açık pozisyon", plan.rejection_reason or "")

    def test_caps_leverage_on_very_tight_stop_loss(self) -> None:
        # Çok dar SL mesafesi -> kaldıraç sınırı (3x * 200 = 600 USDT) aşılmasın
        signal = _make_signal(
            direction=SignalDirection.LONG,
            entry=100.1,
            invalidation=100.0,
            atr=0.1,
        )
        plan = self.rm.evaluate_signal(signal, now=self.day_one)

        self.assertTrue(plan.approved, plan.rejection_reason)
        self.assertLessEqual(plan.notional_value_usdt, 600.0001)
        self.assertLess(plan.risk_amount_usdt, 4.0)

    def test_caps_risk_to_remaining_daily_loss_budget(self) -> None:
        # Günlük limit -10 USDT; iki işlemde toplam -8 USDT zarar -> kalan bütçe 2 USDT
        self.rm.record_trade_result(-4.0, now=self.day_one)
        self.rm.record_trade_result(-4.0, now=self.day_one)

        signal = _make_signal()
        plan = self.rm.evaluate_signal(signal, now=self.day_one)

        self.assertTrue(plan.approved, plan.rejection_reason)
        self.assertAlmostEqual(plan.risk_amount_usdt, 2.0, places=2)

    def test_circuit_breaker_halts_on_daily_max_loss(self) -> None:
        # 200 USDT'nin %5'i = -10 USDT
        self.rm.record_trade_result(-5.0, now=self.day_one)
        self.rm.record_trade_result(-5.0, now=self.day_one)

        allowed, reason = self.rm.check_circuit_breaker(now=self.day_one)
        self.assertFalse(allowed)
        self.assertIn("Günlük maksimum zarar", reason or "")

        plan = self.rm.evaluate_signal(_make_signal(), now=self.day_one)
        self.assertFalse(plan.approved)

    def test_circuit_breaker_halts_on_daily_profit_target(self) -> None:
        # Günlük kâr hedefi: 30 USDT
        self.rm.record_trade_result(18.0, now=self.day_one)
        self.rm.record_trade_result(12.5, now=self.day_one)

        allowed, reason = self.rm.check_circuit_breaker(now=self.day_one)
        self.assertFalse(allowed)
        self.assertIn("Günlük hedef kâr", reason or "")

        plan = self.rm.evaluate_signal(_make_signal(), now=self.day_one)
        self.assertFalse(plan.approved)

    def test_circuit_breaker_halts_on_consecutive_losses(self) -> None:
        # Toplam zarar -6 USDT (< %5 limit) ama 3 ardışık zarar!
        self.rm.record_trade_result(-2.0, now=self.day_one)
        self.rm.record_trade_result(-2.0, now=self.day_one)
        self.rm.record_trade_result(-2.0, now=self.day_one)

        allowed, reason = self.rm.check_circuit_breaker(now=self.day_one)
        self.assertFalse(allowed)
        self.assertIn("Ardışık zarar", reason or "")

    def test_circuit_breaker_resets_on_new_utc_day_with_updated_balance(self) -> None:
        self.rm.record_trade_result(32.0, now=self.day_one)
        self.assertFalse(self.rm.check_circuit_breaker(now=self.day_one)[0])

        day_two = self.day_one + timedelta(days=1)
        allowed, reason = self.rm.check_circuit_breaker(now=day_two)
        self.assertTrue(allowed, reason)
        self.assertAlmostEqual(self.rm.daily_state.starting_balance_usdt, 232.0)
        self.assertAlmostEqual(self.rm.daily_state.current_balance_usdt, 232.0)
        self.assertAlmostEqual(self.rm.daily_state.realized_pnl_usdt, 0.0)


if __name__ == "__main__":
    unittest.main()
