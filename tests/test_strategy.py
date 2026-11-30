"""Konfigürasyon güvenlik doğrulamaları ve RangeReversalStrategy birim testleri."""

from __future__ import annotations

import unittest

from config import CircuitBreakerConfig, RiskConfig, StrategyConfig, load_config


class TestConfigSafetyGuards(unittest.TestCase):
    """Fail-fast risk ve sermaye koruma doğrulamalarını test eder."""

    def test_default_config_loads_safely(self) -> None:
        cfg = load_config()
        self.assertEqual(cfg.risk.initial_balance_usdt, 200.0)
        self.assertEqual(cfg.risk.max_risk_usdt, 4.0)
        self.assertGreaterEqual(cfg.risk.min_risk_reward_ratio, 2.0)

    def test_rejects_excessive_risk_per_trade(self) -> None:
        with self.assertRaises(ValueError):
            RiskConfig(risk_per_trade_pct=0.05)

    def test_rejects_low_risk_reward_ratio(self) -> None:
        with self.assertRaises(ValueError):
            RiskConfig(min_risk_reward_ratio=1.5)

    def test_rejects_invalid_no_trade_zone(self) -> None:
        with self.assertRaises(ValueError):
            StrategyConfig(no_trade_zone_lower=0.80, no_trade_zone_upper=0.20)

    def test_rejects_profit_stop_outside_band(self) -> None:
        with self.assertRaises(ValueError):
            CircuitBreakerConfig(daily_profit_stop_usdt=100.0)


try:
    import pandas as pd
    from src.models import (
        CandlePattern,
        RangeContext,
        RsiConfirmation,
        SetupType,
        SignalDirection,
    )
    from src.strategy import RangeReversalStrategy

    HAS_PANDAS = True
except ImportError:  # pragma: no cover
    HAS_PANDAS = False


@unittest.skipUnless(HAS_PANDAS, "pandas yüklü değil (pip install -r requirements.txt)")
class TestRangeReversalStrategy(unittest.TestCase):
    """RangeReversalStrategy sinyal ve filtre kurallarını test eder."""

    def setUp(self) -> None:
        self.cfg = StrategyConfig()
        self.strategy = RangeReversalStrategy(self.cfg)
        self.range_ctx = RangeContext(
            symbol="BTC/USDT:USDT",
            timeframe="15m",
            range_high=110.0,
            range_low=100.0,
            adx=18.5,
            bb_width=0.03,
            atr=1.5,
            is_range_bound=True,
        )

    @staticmethod
    def _build_downtrend_to_support_df() -> "pd.DataFrame":
        """Destek seviyesine inerken RSI'ı aşırı satıma çeken sentetik seri oluşturur."""
        rows = []
        price = 109.5
        for i in range(35):
            prev_p = price
            price = max(100.4, price - 0.30)
            rows.append(
                {
                    "open": prev_p,
                    "high": prev_p + 0.25,
                    "low": price - 0.15,
                    "close": price,
                    "volume": 100.0,
                }
            )
        # Son mum: Destek (100.0) altına kontrollü likidite fitili atıp 100.8'de kapanan Bullish Pin Bar
        rows.append(
            {
                "open": 100.5,
                "high": 100.9,
                "low": 99.3,
                "close": 100.8,
                "volume": 250.0,
            }
        )
        return pd.DataFrame(rows)

    def test_no_signal_in_non_range_market(self) -> None:
        df = self._build_downtrend_to_support_df()
        trending_ctx = RangeContext(
            symbol="BTC/USDT:USDT",
            timeframe="15m",
            range_high=110.0,
            range_low=100.0,
            adx=34.0,
            bb_width=0.08,
            atr=1.5,
            is_range_bound=False,
            rejection_reason="ADX >= 25",
        )
        self.assertIsNone(self.strategy.evaluate(df, trending_ctx))

    def test_no_signal_inside_no_trade_zone(self) -> None:
        df = self._build_downtrend_to_support_df()
        # Son mumu bandın tam ortasına (%50 = 105.0) taşı
        df.iloc[-1] = {"open": 104.8, "high": 105.3, "low": 104.5, "close": 105.0, "volume": 150.0}
        self.assertIsNone(self.strategy.evaluate(df, self.range_ctx))

    def test_liquidity_sweep_bullish_pin_bar_and_rsi_generates_long(self) -> None:
        df = self._build_downtrend_to_support_df()
        signal = self.strategy.evaluate(df, self.range_ctx)

        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.direction, SignalDirection.LONG)
        self.assertEqual(signal.setup_type, SetupType.LIQUIDITY_SWEEP_FAKEOUT)
        self.assertEqual(signal.candle_pattern, CandlePattern.BULLISH_PIN_BAR)
        self.assertIn(
            signal.rsi_confirmation,
            {RsiConfirmation.OVERSOLD_REVERSAL, RsiConfirmation.BULLISH_DIVERGENCE},
        )
        self.assertAlmostEqual(signal.invalidation_price, 99.3)

    def test_rejects_excessive_fakeout_sweep_as_breakout(self) -> None:
        df = self._build_downtrend_to_support_df()
        # Destek altına aşırı derin ihlal (> max_fakeout_atr_mult * ATR) -> reddedilmeli
        df.loc[df.index[-1], "low"] = 97.5
        self.assertIsNone(self.strategy.evaluate(df, self.range_ctx))

    def test_rejects_fakeout_without_volume_spike(self) -> None:
        df = self._build_downtrend_to_support_df()
        # Fakeout mumunun hacmini ortalamanın altına düşür (100 ort. -> 90 hacim = 0.9x < 1.5x)
        df.loc[df.index[-1], "volume"] = 90.0
        self.assertIsNone(self.strategy.evaluate(df, self.range_ctx))

    def test_allows_spot_fx_fakeout_when_volume_feed_is_zero(self) -> None:
        df = self._build_downtrend_to_support_df()
        # Spot Forex (EUR/USD vb.) beslemelerinde hacim=0 gelir -> hacim filtresi sahte ret üretmemeli
        df["volume"] = 0.0
        signal = self.strategy.evaluate(df, self.range_ctx)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.direction, SignalDirection.LONG)

    def test_resistance_bearish_engulfing_and_rsi_generates_short(self) -> None:
        rows = []
        price = 100.5
        for _ in range(34):
            prev_p = price
            price = min(109.2, price + 0.30)
            rows.append(
                {
                    "open": prev_p,
                    "high": price + 0.15,
                    "low": prev_p - 0.20,
                    "close": price,
                    "volume": 100.0,
                }
            )
        # Önceki mum: direnç bölgesinde yeşil mum
        rows.append(
            {
                "open": 109.1,
                "high": 109.8,
                "low": 109.0,
                "close": 109.6,
                "volume": 150.0,
            }
        )
        # Son mum: direnç zonuna temas eden Bearish Engulfing
        rows.append(
            {
                "open": 109.7,
                "high": 109.9,
                "low": 108.4,
                "close": 108.6,
                "volume": 280.0,
            }
        )
        df = pd.DataFrame(rows)
        signal = self.strategy.evaluate(df, self.range_ctx)

        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.direction, SignalDirection.SHORT)
        self.assertEqual(signal.setup_type, SetupType.BOUNDARY_BOUNCE)
        self.assertEqual(signal.candle_pattern, CandlePattern.BEARISH_ENGULFING)
        self.assertIn(
            signal.rsi_confirmation,
            {RsiConfirmation.OVERBOUGHT_REVERSAL, RsiConfirmation.BEARISH_DIVERGENCE},
        )

    def test_rejects_when_confluence_missing(self) -> None:
        # RSI nötr (~50) kalacak şekilde yatay seri + sadece destekte pin bar -> reddedilmeli
        rows = []
        for i in range(35):
            base = 104.0 if i % 2 == 0 else 105.0
            rows.append(
                {
                    "open": base,
                    "high": base + 0.5,
                    "low": base - 0.5,
                    "close": base + (0.2 if i % 2 == 0 else -0.2),
                    "volume": 100.0,
                }
            )
        rows.append(
            {
                "open": 100.5,
                "high": 100.8,
                "low": 99.4,
                "close": 100.7,
                "volume": 200.0,
            }
        )
        df = pd.DataFrame(rows)
        self.assertIsNone(self.strategy.evaluate(df, self.range_ctx))


if __name__ == "__main__":
    unittest.main()
