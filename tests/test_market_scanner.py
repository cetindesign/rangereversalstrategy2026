"""MarketScanner (CCXT veri çekimi ve yatay piyasa filtreleri) birim testleri."""

from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from config import ExchangeConfig, MarketScannerConfig, StrategyConfig
from src.market_scanner import MarketScanner, calculate_adx, calculate_bollinger_width
from src.models import SetupType, SignalDirection
from src.strategy import RangeReversalStrategy


class _MockExchange:
    """Offline testler için sahte CCXT borsa istemcisi."""

    def __init__(self, candles: list[list[float]]) -> None:
        self._candles = candles
        self.last_call: tuple[str, str, int] | None = None

    def fetch_ohlcv(self, symbol: str, timeframe: str = "15m", limit: int = 100):
        self.last_call = (symbol, timeframe, limit)
        return self._candles[-limit:]


def _build_range_bound_df(bars: int = 90, center: float = 100.0, amp: float = 1.6) -> pd.DataFrame:
    """Düşük ADX ve kontrollü volatiliteye sahip yatay salınımlı sentetik OHLCV üretir."""
    rows = []
    start_ts = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
    for i in range(bars):
        # Kısa periyotlu yatay sinüs dalgası -> yönlü trend oluşmaz (düşük ADX)
        open_p = center + amp * math.sin(i * 0.65)
        close_p = center + amp * math.sin((i + 1) * 0.65)
        high_p = max(open_p, close_p) + 0.25
        low_p = min(open_p, close_p) - 0.25
        rows.append(
            {
                "timestamp": start_ts + pd.Timedelta(minutes=15 * i),
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": 500.0,
            }
        )
    return pd.DataFrame(rows)


def _build_trending_df(bars: int = 90) -> pd.DataFrame:
    """Güçlü yükseliş trendine sahip (yüksek ADX) sentetik OHLCV üretir."""
    rows = []
    price = 100.0
    start_ts = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
    for i in range(bars):
        open_p = price
        close_p = price + 0.6
        rows.append(
            {
                "timestamp": start_ts + pd.Timedelta(minutes=15 * i),
                "open": open_p,
                "high": close_p + 0.15,
                "low": open_p - 0.10,
                "close": close_p,
                "volume": 800.0,
            }
        )
        price = close_p
    return pd.DataFrame(rows)


class TestMarketScanner(unittest.TestCase):
    """MarketScanner indikatör, veri çekimi ve yatay bant tespiti testleri."""

    def setUp(self) -> None:
        self.exchange_cfg = ExchangeConfig(ohlcv_limit=100)
        self.scanner_cfg = MarketScannerConfig(range_lookback=40)

    def test_fetch_closed_ohlcv_drops_forming_candle(self) -> None:
        base_ms = 1_767_225_600_000
        candles = [
            [base_ms + i * 900_000, 100.0, 101.0, 99.0, 100.5, 10.0]
            for i in range(105)
        ]
        mock_ex = _MockExchange(candles)
        scanner = MarketScanner(self.exchange_cfg, self.scanner_cfg, exchange=mock_ex)

        closed_df = scanner.fetch_closed_ohlcv("BTC/USDT:USDT", limit=50)

        self.assertEqual(mock_ex.last_call, ("BTC/USDT:USDT", "15m", 51))
        self.assertEqual(len(closed_df), 50)
        # Son canlı mumun (index 104) dışarıda bırakıldığını doğrula
        expected_last_ts = pd.to_datetime(candles[-2][0], unit="ms", utc=True)
        self.assertEqual(closed_df["timestamp"].iloc[-1], expected_last_ts)

    def test_yfinance_forex_gold_ticker_resolution_and_multiindex_normalization(self) -> None:
        from src.market_scanner import resolve_yfinance_ticker

        self.assertEqual(resolve_yfinance_ticker("XAU/USD"), "GC=F")
        self.assertEqual(resolve_yfinance_ticker("XAG/USD"), "SI=F")
        self.assertEqual(resolve_yfinance_ticker("EUR/USD"), "EURUSD=X")
        self.assertEqual(resolve_yfinance_ticker("USD/JPY"), "USDJPY=X")
        self.assertEqual(resolve_yfinance_ticker("AUD/USD"), "AUDUSD=X")

        # yfinance>=0.2.50 MultiIndex sütun çıktısını simüle et
        idx = pd.date_range("2026-03-01", periods=10, freq="15min", tz="UTC")
        cols = pd.MultiIndex.from_tuples(
            [
                ("Open", "GC=F"),
                ("High", "GC=F"),
                ("Low", "GC=F"),
                ("Close", "GC=F"),
                ("Volume", "GC=F"),
            ]
        )
        raw_df = pd.DataFrame(
            [[2900.0, 2905.0, 2898.0, 2902.0, 1200.0]] * 10,
            index=idx,
            columns=cols,
        )
        seen: list[tuple[str, str, str]] = []

        def _fake_yf(ticker: str, period: str, interval: str) -> pd.DataFrame:
            seen.append((ticker, period, interval))
            return raw_df

        scanner = MarketScanner(
            ExchangeConfig(provider="yfinance"),
            self.scanner_cfg,
            yf_downloader=_fake_yf,
        )
        closed = scanner.fetch_closed_ohlcv("XAU/USD", timeframe="15m", limit=50)
        self.assertEqual(seen, [("GC=F", "14d", "15m")])
        self.assertEqual(len(closed), 9)  # Son canlı mum atıldı
        self.assertAlmostEqual(float(closed["close"].iloc[-1]), 2902.0)

    def test_detects_valid_range_bound_market_and_excludes_last_candle_from_bounds(self) -> None:
        df = _build_range_bound_df(bars=90)
        expected_window = df.iloc[-(self.scanner_cfg.range_lookback + 1) : -1]
        expected_high = float(expected_window["high"].max())
        expected_low = float(expected_window["low"].min())

        # Son kapanmış mumu destek altına fitil atacak şekilde değiştir (fakeout simülasyonu)
        df.loc[df.index[-1], "low"] = expected_low - 0.35
        df.loc[df.index[-1], "close"] = expected_low + 0.15

        scanner = MarketScanner(self.exchange_cfg, self.scanner_cfg)
        ctx = scanner.detect_range("BTC/USDT:USDT", df)

        self.assertTrue(ctx.is_range_bound, f"Beklenmeyen ret: {ctx.rejection_reason}")
        self.assertLess(ctx.adx, self.scanner_cfg.adx_max_threshold)
        self.assertAlmostEqual(ctx.range_high, expected_high)
        self.assertAlmostEqual(ctx.range_low, expected_low)
        # Fakeout fitili range_low'un altında kalabildiğini doğrula
        self.assertLess(float(df["low"].iloc[-1]), ctx.range_low)

    def test_rejects_strong_trending_market_via_adx(self) -> None:
        df = _build_trending_df(bars=90)
        scanner = MarketScanner(self.exchange_cfg, self.scanner_cfg)
        ctx = scanner.detect_range("BTC/USDT:USDT", df)

        self.assertFalse(ctx.is_range_bound)
        self.assertGreaterEqual(ctx.adx, self.scanner_cfg.adx_max_threshold)
        self.assertIsNotNone(ctx.rejection_reason)
        assert ctx.rejection_reason is not None
        self.assertIn("ADX", ctx.rejection_reason)

    def test_rejects_overly_narrow_flat_market(self) -> None:
        # %0.06 genişlikte ölü piyasa (< %0.12 Forex min_range_height_pct)
        df = _build_range_bound_df(bars=90, center=100.0, amp=0.02)
        df["high"] = df[["open", "close"]].max(axis=1) + 0.01
        df["low"] = df[["open", "close"]].min(axis=1) - 0.01

        scanner = MarketScanner(self.exchange_cfg, self.scanner_cfg)
        ctx = scanner.detect_range("XAU/USD", df)

        self.assertFalse(ctx.is_range_bound)
        self.assertIsNotNone(ctx.rejection_reason)
        assert ctx.rejection_reason is not None
        self.assertIn("Bant aşırı dar", ctx.rejection_reason)

    def test_rejects_excessive_volatility_bb_and_atr(self) -> None:
        df = _build_range_bound_df(bars=90, center=100.0, amp=6.0)
        scanner = MarketScanner(self.exchange_cfg, self.scanner_cfg)
        ctx = scanner.detect_range("BTC/USDT:USDT", df)

        self.assertFalse(ctx.is_range_bound)
        self.assertIsNotNone(ctx.rejection_reason)
        assert ctx.rejection_reason is not None
        self.assertTrue(
            "Bollinger" in ctx.rejection_reason or "ATR" in ctx.rejection_reason
        )

    def test_indicator_helpers_produce_finite_values(self) -> None:
        df = _build_range_bound_df(bars=80)
        adx = calculate_adx(df, period=14)
        bb_w = calculate_bollinger_width(df["close"], period=20)
        self.assertFalse(np.isnan(adx.iloc[-1]))
        self.assertFalse(np.isnan(bb_w.iloc[-1]))
        self.assertGreaterEqual(adx.iloc[-1], 0.0)
        self.assertGreater(bb_w.iloc[-1], 0.0)

    def test_rejects_range_when_htf_trend_is_strong(self) -> None:
        ltf_df = _build_range_bound_df(bars=90)
        htf_trending_df = _build_trending_df(bars=60)
        scanner = MarketScanner(self.exchange_cfg, self.scanner_cfg)

        ctx = scanner.detect_range("BTC/USDT:USDT", ltf_df, htf_df=htf_trending_df)
        self.assertFalse(ctx.is_range_bound)
        self.assertIsNotNone(ctx.htf_adx)
        assert ctx.htf_adx is not None
        self.assertGreaterEqual(ctx.htf_adx, self.scanner_cfg.htf_adx_max_threshold)
        self.assertIn("Üst zaman dilimi", ctx.rejection_reason or "")

    def test_rejects_weak_range_with_insufficient_boundary_touches(self) -> None:
        df = _build_range_bound_df(bars=90, center=100.0, amp=1.2)
        # Tek bir izole tepe fitili oluştur -> direnç yalnızca 1 kez test edilmiş olur
        df.loc[df.index[-20], "high"] = 104.5
        scanner = MarketScanner(self.exchange_cfg, self.scanner_cfg)

        ctx = scanner.detect_range("BTC/USDT:USDT", df)
        self.assertFalse(ctx.is_range_bound)
        self.assertEqual(ctx.resistance_touches, 1)
        self.assertIn("Bant teması yetersiz", ctx.rejection_reason or "")

    def test_full_pipeline_scanner_strategy_and_risk_manager(self) -> None:
        """MarketScanner -> RangeReversalStrategy -> RiskManager uçtan uca entegrasyon testi."""
        from config import CircuitBreakerConfig, RiskConfig
        from src.risk_manager import RiskManager

        # Gerçekçi 15m yatay piyasa: 98.4 - 101.6 bandında yumuşak salınımlar
        rows = []
        start_ts = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
        # 5 tam dalga (her dalga 16 mum: 8 yukarı, 8 aşağı -> ADX düşük, dip/tepede RSI aşırı)
        cycle_closes = [
            98.6, 99.0, 99.4, 99.8, 100.2, 100.6, 101.0, 101.4,
            101.2, 100.8, 100.4, 100.0, 99.6, 99.2, 98.8, 98.5,
        ]
        prev_close = 98.5
        for i, close_p in enumerate(cycle_closes * 5):
            open_p = prev_close
            high_p = max(open_p, close_p) + 0.12
            low_p = min(open_p, close_p) - 0.12
            rows.append(
                {
                    "timestamp": start_ts + pd.Timedelta(minutes=15 * i),
                    "open": open_p,
                    "high": high_p,
                    "low": low_p,
                    "close": close_p,
                    "volume": 500.0,
                }
            )
            prev_close = close_p

        df = pd.DataFrame(rows)
        ref_low = float(df.iloc[-self.scanner_cfg.range_lookback :]["low"].min())

        # Son mum: destek altına kontrollü likidite fitili + Bullish Pin Bar kapanışı
        sweep_candle = pd.DataFrame(
            [
                {
                    "timestamp": df["timestamp"].iloc[-1] + pd.Timedelta(minutes=15),
                    "open": ref_low + 0.15,
                    "high": ref_low + 0.30,
                    "low": ref_low - 0.40,
                    "close": ref_low + 0.28,
                    "volume": 1200.0,
                }
            ]
        )
        full_df = pd.concat([df, sweep_candle], ignore_index=True)

        scanner = MarketScanner(self.exchange_cfg, self.scanner_cfg)
        range_ctx = scanner.detect_range("BTC/USDT:USDT", full_df)
        self.assertTrue(range_ctx.is_range_bound, f"Ret: {range_ctx.rejection_reason}")

        strategy = RangeReversalStrategy(StrategyConfig())
        signal = strategy.evaluate(full_df, range_ctx)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.direction, SignalDirection.LONG)
        self.assertEqual(signal.setup_type, SetupType.LIQUIDITY_SWEEP_FAKEOUT)

        risk_manager = RiskManager(RiskConfig(), CircuitBreakerConfig())
        plan = risk_manager.evaluate_signal(signal)
        self.assertTrue(plan.approved, f"Risk reddi: {plan.rejection_reason}")
        self.assertGreaterEqual(plan.risk_reward_ratio, 2.0)
        self.assertLess(plan.stop_loss, signal.invalidation_price)
        self.assertAlmostEqual(plan.take_profit, range_ctx.range_high)


if __name__ == "__main__":
    unittest.main()
