"""PaperExecutor, Notifier, BacktestEngine ve TradingOrchestrator birim/entegrasyon testleri."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config import (
    AppConfig,
    CircuitBreakerConfig,
    ExchangeConfig,
    MarketScannerConfig,
    NotificationConfig,
    RiskConfig,
    StrategyConfig,
    TradingMode,
)
from main import TradingOrchestrator
from src.backtest import BacktestEngine
from src.executor import PaperExecutor
from src.models import (
    CandlePattern,
    RangeContext,
    RiskPlan,
    RsiConfirmation,
    SetupType,
    SignalDirection,
    TradeSignal,
)
from src.notifier import Notifier


class _DummyResponse:
    def __init__(self, status_code: int = 200, text: str = "ok") -> None:
        self.status_code = status_code
        self.text = text


class _MockHttpSession:
    def __init__(self, status_code: int = 200) -> None:
        self.status_code = status_code
        self.calls: list[tuple[str, dict, int]] = []

    def post(self, url: str, json: dict, timeout: int = 10):
        self.calls.append((url, json, timeout))
        return _DummyResponse(status_code=self.status_code)


def _make_approved_plan(
    direction: SignalDirection = SignalDirection.LONG,
    entry: float = 100.5,
    sl: float = 99.5,
    tp: float = 104.5,
    qty: float = 4.0,
) -> RiskPlan:
    ctx = RangeContext(
        symbol="BTC/USDT:USDT",
        timeframe="15m",
        range_high=104.5,
        range_low=100.0,
        adx=17.5,
        bb_width=0.03,
        atr=0.5,
        is_range_bound=True,
    )
    sig = TradeSignal(
        symbol="BTC/USDT:USDT",
        timeframe="15m",
        timestamp=datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc),
        direction=direction,
        setup_type=SetupType.LIQUIDITY_SWEEP_FAKEOUT,
        entry_price=entry,
        invalidation_price=99.6,
        suggested_tp_mid=ctx.range_mid,
        suggested_tp_opposite=tp,
        candle_pattern=CandlePattern.BULLISH_PIN_BAR,
        rsi_confirmation=RsiConfirmation.OVERSOLD_REVERSAL,
        rsi_value=27.0,
        atr_value=0.5,
        range_position_ratio=0.11,
        range_context=ctx,
    )
    return RiskPlan(
        approved=True,
        signal=sig,
        stop_loss=sl,
        take_profit=tp,
        risk_reward_ratio=3.6,
        risk_amount_usdt=4.0,
        position_size_qty=qty,
        notional_value_usdt=entry * qty,
    )


def _build_backtest_range_with_sweep_and_rally() -> pd.DataFrame:
    """5 yatay salınım + destek fakeout pin bar + dirence ralli (TP) üreten seri."""
    rows = []
    start_ts = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
    cycle_closes = [
        98.6, 99.0, 99.4, 99.8, 100.2, 100.6, 101.0, 101.4,
        101.2, 100.8, 100.4, 100.0, 99.6, 99.2, 98.8, 98.5,
    ]
    prev_close = 98.5
    bar_idx = 0
    for close_p in cycle_closes * 5:
        open_p = prev_close
        rows.append(
            {
                "timestamp": start_ts + pd.Timedelta(minutes=15 * bar_idx),
                "open": open_p,
                "high": max(open_p, close_p) + 0.12,
                "low": min(open_p, close_p) - 0.12,
                "close": close_p,
                "volume": 500.0,
            }
        )
        prev_close = close_p
        bar_idx += 1

    ref_low = min(r["low"] for r in rows[-40:])
    # Fakeout + Bullish Pin Bar giriş mumu
    rows.append(
        {
            "timestamp": start_ts + pd.Timedelta(minutes=15 * bar_idx),
            "open": ref_low + 0.15,
            "high": ref_low + 0.30,
            "low": ref_low - 0.40,
            "close": ref_low + 0.28,
            "volume": 1200.0,
        }
    )
    bar_idx += 1

    # Sonraki 8 mum: SL'ye değmeden karşı sınıra (Range High ~ 101.52) doğru ralli -> TP
    rally_closes = [99.1, 99.5, 99.9, 100.3, 100.7, 101.1, 101.5, 101.7]
    prev_close = rows[-1]["close"]
    for close_p in rally_closes:
        open_p = prev_close
        rows.append(
            {
                "timestamp": start_ts + pd.Timedelta(minutes=15 * bar_idx),
                "open": open_p,
                "high": close_p + 0.10,
                "low": open_p - 0.05,
                "close": close_p,
                "volume": 700.0,
            }
        )
        prev_close = close_p
        bar_idx += 1

    return pd.DataFrame(rows)


class TestPaperExecutor(unittest.TestCase):
    """PaperExecutor sanal işlem, muhafazakâr SL/TP ve JSONL kayıt testleri."""

    def test_paper_open_take_profit_close_and_journal_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            journal = Path(tmpdir) / "trades.jsonl"
            executor = PaperExecutor(
                mode=TradingMode.PAPER,
                journal_path=journal,
                taker_fee_rate=0.0005,
                slippage_rate=0.0,
            )
            plan = _make_approved_plan(entry=100.0, sl=99.0, tp=104.0, qty=2.0)

            pos = executor.execute_plan(plan)
            self.assertIsNotNone(pos)
            self.assertEqual(executor.open_positions_count, 1)

            # Aynı paritede mükerrer pozisyon açılmamalı
            self.assertIsNone(executor.execute_plan(plan))

            # TP tetiklenmesi
            closed = executor.update_open_positions(
                symbol="BTC/USDT:USDT",
                high=104.5,
                low=100.2,
                close=104.2,
            )
            self.assertIsNotNone(closed)
            assert closed is not None
            self.assertEqual(closed.exit_reason, "TAKE_PROFIT")
            self.assertAlmostEqual(closed.gross_pnl_usdt, 8.0, places=4)
            self.assertLess(closed.net_pnl_usdt, 8.0)  # Komisyon düşülmüş
            self.assertEqual(executor.open_positions_count, 0)

            # JSONL kayıtlarını doğrula
            lines = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([item["event"] for item in lines], ["OPEN", "CLOSE"])

    def test_partial_tp_moves_sl_to_breakeven_and_locks_profit(self) -> None:
        from dataclasses import replace

        executor = PaperExecutor(
            mode=TradingMode.PAPER,
            journal_path=None,
            taker_fee_rate=0.0005,
            slippage_rate=0.0002,
            move_sl_to_breakeven=True,
        )
        plan = replace(
            _make_approved_plan(entry=100.0, sl=99.0, tp=104.0, qty=2.0),
            partial_tp_price=102.0,
            partial_tp_ratio=0.5,
        )
        executor.execute_plan(plan)

        # Mum 1: Bant ortası (102.0) görülüyor -> %50 kapanır, SL giriş üstüne (Breakeven) taşınır
        closed_mid = executor.update_open_positions("BTC/USDT:USDT", high=102.3, low=100.1, close=101.9)
        self.assertIsNone(closed_mid)
        self.assertEqual(executor.partial_tps_triggered, 1)
        pos = executor.open_positions["BTC/USDT:USDT"]
        self.assertTrue(pos.partial_tp_hit)
        self.assertTrue(pos.breakeven_active)
        self.assertAlmostEqual(pos.remaining_quantity, 1.0, places=6)
        self.assertGreater(pos.stop_loss, pos.entry_price)

        # Mum 2: Fiyat geri dönüp Breakeven SL'ye çarpar -> işlem kârla kapanır!
        closed_be = executor.update_open_positions("BTC/USDT:USDT", high=101.5, low=99.8, close=100.0)
        self.assertIsNotNone(closed_be)
        assert closed_be is not None
        self.assertEqual(closed_be.exit_reason, "BREAKEVEN_STOP")
        self.assertTrue(closed_be.partial_tp_hit)
        self.assertGreater(closed_be.net_pnl_usdt, 1.5)

    def test_conservative_fill_prefers_stop_loss_when_both_hit_same_bar(self) -> None:
        executor = PaperExecutor(mode=TradingMode.PAPER, journal_path=None)
        executor.execute_plan(_make_approved_plan(entry=100.0, sl=99.0, tp=104.0, qty=1.0))

        # Aynı mumda hem SL (98.5 <= 99.0) hem TP (105.0 >= 104.0) görülüyor -> SL önce!
        closed = executor.update_open_positions(
            symbol="BTC/USDT:USDT",
            high=105.0,
            low=98.5,
            close=102.0,
        )
        self.assertIsNotNone(closed)
        assert closed is not None
        self.assertEqual(closed.exit_reason, "STOP_LOSS")
        self.assertLess(closed.net_pnl_usdt, 0.0)

    def test_signal_only_mode_never_opens_virtual_position(self) -> None:
        executor = PaperExecutor(mode=TradingMode.SIGNAL_ONLY, journal_path=None)
        pos = executor.execute_plan(_make_approved_plan())
        self.assertIsNone(pos)
        self.assertEqual(executor.open_positions_count, 0)


class TestNotifier(unittest.TestCase):
    """Konsol metin biçimlendirme, grafik özeti ve Telegram gönderim testleri."""

    def test_formats_alert_with_chart_and_dispatches_telegram(self) -> None:
        session = _MockHttpSession(status_code=200)
        cfg = NotificationConfig(
            enable_console=False,
            enable_telegram=True,
            telegram_bot_token="12345:TEST_TOKEN",
            telegram_chat_id="999999",
        )
        notifier = Notifier(cfg, http_session=session)
        plan = _make_approved_plan()

        alert = notifier.format_trade_alert(plan)
        self.assertIn("RANGE REVERSAL SİNYALİ", alert)
        self.assertIn("1:3.60", alert)
        self.assertIn("No-Trade Zone", alert)

        ok = notifier.notify(plan)
        self.assertTrue(ok)
        self.assertEqual(len(session.calls), 1)
        url, payload, _timeout = session.calls[0]
        self.assertIn("12345:TEST_TOKEN/sendMessage", url)
        self.assertEqual(payload["chat_id"], "999999")

    def test_telegram_failure_returns_false_without_crashing(self) -> None:
        session = _MockHttpSession(status_code=401)
        cfg = NotificationConfig(
            enable_console=False,
            enable_telegram=True,
            telegram_bot_token="bad",
            telegram_chat_id="1",
        )
        notifier = Notifier(cfg, http_session=session)
        self.assertFalse(notifier.notify_circuit_breaker("Limit aşıldı", -10.0))

    def test_notify_falls_back_to_text_when_chart_not_rendered(self) -> None:
        session = _MockHttpSession(status_code=200)
        cfg = NotificationConfig(
            enable_console=False,
            enable_telegram=True,
            telegram_bot_token="12345:TEST",
            telegram_chat_id="999",
        )
        notifier = Notifier(cfg, http_session=session)
        with tempfile.TemporaryDirectory() as tmpdir:
            df = _build_backtest_range_with_sweep_and_rally()
            ok = notifier.notify(
                _make_approved_plan(),
                df=df,
                chart_path=Path(tmpdir) / "chart.png",
            )
            self.assertTrue(ok)
            self.assertEqual(len(session.calls), 1)


class TestBacktestAndOrchestrator(unittest.TestCase):
    """Bar-by-bar backtest ve TradingOrchestrator entegrasyon testleri."""

    def test_backtest_engine_executes_sweep_trade_to_take_profit(self) -> None:
        df = _build_backtest_range_with_sweep_and_rally()
        cfg = AppConfig(
            exchange=ExchangeConfig(symbols=("BTC/USDT:USDT",)),
            scanner=MarketScannerConfig(range_lookback=40),
            strategy=StrategyConfig(),
            risk=RiskConfig(initial_balance_usdt=200.0, risk_per_trade_pct=0.02),
            circuit_breaker=CircuitBreakerConfig(),
        )
        engine = BacktestEngine(cfg)
        report = engine.run("BTC/USDT:USDT", df)

        self.assertGreaterEqual(report.total_trades, 1)
        self.assertGreaterEqual(report.winning_trades, 1)
        self.assertGreater(report.net_pnl_usdt, 0.0)
        self.assertGreater(report.final_balance_usdt, 200.0)
        self.assertIn("BACKTEST RAPORU", report.format_summary())

    def test_backtest_csv_loader(self) -> None:
        df = _build_backtest_range_with_sweep_and_rally()
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "btc_15m.csv"
            df.to_csv(csv_path, index=False)
            loaded = BacktestEngine.load_csv(csv_path)
            self.assertEqual(len(loaded), len(df))
            self.assertTrue(pd.api.types.is_datetime64_any_dtype(loaded["timestamp"]))

    def test_orchestrator_runs_cycle_and_prevents_duplicate_bar_signals(self) -> None:
        df = _build_backtest_range_with_sweep_and_rally()
        # Fakeout giriş mumunda duran dilim
        entry_slice = df.iloc[:81].reset_index(drop=True)
        cfg = AppConfig(
            mode=TradingMode.PAPER,
            exchange=ExchangeConfig(symbols=("BTC/USDT:USDT",)),
            scanner=MarketScannerConfig(range_lookback=40),
            notification=NotificationConfig(enable_console=False, enable_telegram=False),
        )

        class _StaticScanner:
            def __init__(self, frame: pd.DataFrame) -> None:
                from src.market_scanner import MarketScanner

                self._inner = MarketScanner(cfg.exchange, cfg.scanner)
                self._frame = frame

            def scan_symbols(self):
                ctx = self._inner.detect_range("BTC/USDT:USDT", self._frame)
                return [("BTC/USDT:USDT", self._frame, ctx)]

        with tempfile.TemporaryDirectory() as tmpdir:
            executor = PaperExecutor(
                mode=TradingMode.PAPER,
                journal_path=Path(tmpdir) / "paper.jsonl",
            )
            orch = TradingOrchestrator(
                config=cfg,
                scanner=_StaticScanner(entry_slice),  # type: ignore[arg-type]
                executor=executor,
            )

            first_approved = orch.run_cycle()
            second_approved = orch.run_cycle()  # Aynı kapanmış mum tekrar işlenmemeli

            self.assertEqual(first_approved, 1)
            self.assertEqual(second_approved, 0)
            self.assertEqual(executor.open_positions_count, 1)


class TestHistoricalDownloader(unittest.TestCase):
    """scripts/download_ohlcv.py sayfalama ve CSV uyumluluk testleri."""

    def test_paginated_download_deduplicates_and_drops_live_candle(self) -> None:
        from scripts.download_ohlcv import download_historical_ohlcv, sanitize_filename

        self.assertEqual(sanitize_filename("BTC/USDT:USDT", "15m"), "btc_usdt_15m.csv")

        start_dt = datetime(2026, 3, 1, 0, 0, tzinfo=timezone.utc)
        now_dt = datetime(2026, 3, 2, 0, 0, tzinfo=timezone.utc)  # 1 gün = 96 adet 15m mum
        tf_ms = 900_000
        base_ms = int(start_dt.timestamp() * 1000)
        all_bars = [
            [base_ms + i * tf_ms, 100.0, 101.0, 99.0, 100.5, 50.0]
            for i in range(96)
        ]

        class _PaginatedExchange:
            def __init__(self) -> None:
                self.calls = 0

            def fetch_ohlcv(self, symbol: str, timeframe: str, since: int, limit: int):
                self.calls += 1
                chunk = [bar for bar in all_bars if bar[0] >= since][:limit]
                return chunk

        ex = _PaginatedExchange()
        df = download_historical_ohlcv(
            exchange=ex,
            symbol="BTC/USDT:USDT",
            timeframe="15m",
            days=1,
            batch_size=30,
            now=now_dt,
        )

        self.assertGreaterEqual(ex.calls, 3)
        self.assertEqual(len(df), 95)  # 96 mumun son canlı mumu atıldı
        self.assertTrue(df["timestamp"].is_monotonic_increasing)


if __name__ == "__main__":
    unittest.main()
