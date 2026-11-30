"""Kalıcı durum yönetimi (state_store) ve Web Dashboard JSON dışa aktarım testleri."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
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
    TradingMode,
)
from main import TradingOrchestrator
from src.executor import PaperExecutor
from src.market_scanner import MarketScanner
from src.risk_manager import RiskManager
from src.state_store import export_web_snapshot, load_bot_state, save_bot_state
from tests.test_execution_and_backtest import (
    _build_backtest_range_with_sweep_and_rally,
    _make_approved_plan,
)


class TestStateStoreAndWebExport(unittest.TestCase):
    """state.json kalıcılığı ve docs/data/dashboard_state.json üretimini doğrular."""

    def test_save_and_load_preserves_balance_positions_and_bars(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = Path(tmpdir) / "state.json"
            risk_cfg = RiskConfig(initial_balance_usdt=200.0)
            cb_cfg = CircuitBreakerConfig()

            rm1 = RiskManager(risk_cfg, cb_cfg)
            rm1.record_trade_result(12.5)
            ex1 = PaperExecutor(mode=TradingMode.PAPER, journal_path=None)
            plan = replace(
                _make_approved_plan(entry=100.0, sl=99.0, tp=104.0, qty=2.0),
                partial_tp_price=102.0,
                partial_tp_ratio=0.5,
            )
            ex1.execute_plan(plan)
            ex1.update_open_positions("BTC/USDT:USDT", high=102.5, low=100.1, close=102.1)

            save_bot_state(
                state_path=state_file,
                risk_manager=rm1,
                executor=ex1,
                last_processed_bar={"BTC/USDT:USDT": "2026-03-01T12:00:00+00:00"},
                equity_curve=[{"timestamp": "2026-03-01T12:00:00+00:00", "equity": 212.5}],
            )

            # Yeni bir süreçte sıfırdan yükle
            rm2 = RiskManager(risk_cfg, cb_cfg)
            ex2 = PaperExecutor(mode=TradingMode.PAPER, journal_path=None)
            bars, eq = load_bot_state(state_file, rm2, ex2)

            self.assertAlmostEqual(rm2.daily_state.current_balance_usdt, 212.5)
            self.assertAlmostEqual(rm2.daily_state.realized_pnl_usdt, 12.5)
            self.assertEqual(ex2.open_positions_count, 1)
            pos = ex2.open_positions["BTC/USDT:USDT"]
            self.assertTrue(pos.partial_tp_hit)
            self.assertTrue(pos.breakeven_active)
            self.assertEqual(ex2.partial_tps_triggered, 1)
            self.assertEqual(bars["BTC/USDT:USDT"], "2026-03-01T12:00:00+00:00")
            self.assertEqual(len(eq), 1)

    def test_orchestrator_persists_state_and_exports_secret_free_web_snapshot(self) -> None:
        df = _build_backtest_range_with_sweep_and_rally()
        entry_slice = df.iloc[:81].reset_index(drop=True)

        cfg = AppConfig(
            mode=TradingMode.PAPER,
            exchange=ExchangeConfig(
                symbols=("BTC/USDT:USDT",),
                api_key="SUPER_SECRET_KEY_MUST_NOT_LEAK",
                api_secret="SUPER_SECRET_VALUE",
            ),
            scanner=MarketScannerConfig(range_lookback=40),
            notification=NotificationConfig(
                enable_console=False,
                enable_telegram=False,
                telegram_bot_token="SECRET_TG_TOKEN",
                telegram_chat_id="12345",
            ),
        )

        class _StaticScanner:
            def __init__(self, frame: pd.DataFrame) -> None:
                self._inner = MarketScanner(cfg.exchange, cfg.scanner)
                self._frame = frame

            def scan_symbols(self):
                ctx = self._inner.detect_range("BTC/USDT:USDT", self._frame)
                return [("BTC/USDT:USDT", self._frame, ctx)]

        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "state.json"
            web_path = Path(tmpdir) / "dashboard_state.json"

            # 1. Çalıştırma: sinyal yakalanır, pozisyon açılır ve dosyaya kaydedilir
            orch1 = TradingOrchestrator(
                config=cfg,
                scanner=_StaticScanner(entry_slice),  # type: ignore[arg-type]
                state_path=state_path,
                web_export_path=web_path,
            )
            self.assertEqual(orch1.run_cycle(), 1)
            self.assertTrue(state_path.exists())
            self.assertTrue(web_path.exists())

            # Gizli anahtarların JSON çıktısına kesinlikle sızmadığını doğrula
            raw_web = web_path.read_text(encoding="utf-8")
            self.assertNotIn("SUPER_SECRET", raw_web)
            self.assertNotIn("SECRET_TG_TOKEN", raw_web)

            snap = json.loads(raw_web)
            self.assertEqual(len(snap["scanner_pairs"]), 1)
            self.assertEqual(len(snap["open_positions"]), 1)
            pair0 = snap["scanner_pairs"][0]
            self.assertGreater(len(pair0["candles"]), 20)
            op = pair0["order_plan"]
            self.assertEqual(op["action"], "BUY_NOW")
            self.assertTrue(op["buy_plan"]["is_active_now"])
            self.assertLess(op["buy_plan"]["stop_loss"], op["buy_plan"]["entry"])
            self.assertLess(op["buy_plan"]["entry"], op["buy_plan"]["tp1"])
            self.assertLess(op["buy_plan"]["tp1"], op["buy_plan"]["tp2"])
            self.assertGreater(op["sell_plan"]["stop_loss"], op["sell_plan"]["entry"])

            # 2. Yeni süreç: aynı mum tekrar işlenmez ve açık pozisyon korunur
            orch2 = TradingOrchestrator(
                config=cfg,
                scanner=_StaticScanner(entry_slice),  # type: ignore[arg-type]
                state_path=state_path,
                web_export_path=web_path,
            )
            self.assertEqual(orch2.run_cycle(), 0)
            self.assertEqual(orch2.executor.open_positions_count, 1)


if __name__ == "__main__":
    unittest.main()
