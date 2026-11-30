"""Yerel Web Kontrol Paneli (src/dashboard.py) HTTP API birim testleri."""

from __future__ import annotations

import json
import threading
import unittest
from urllib.request import Request, urlopen

from config import AppConfig
from src.dashboard import create_dashboard_server


class TestDashboardServer(unittest.TestCase):
    """Dashboard HTML, /api/status ve /api/backtest uçlarını doğrular."""

    def setUp(self) -> None:
        self.server = create_dashboard_server(AppConfig(), host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_serves_dashboard_html(self) -> None:
        with urlopen(f"{self.base_url}/", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("Range Reversal 2026", html)

    def test_status_endpoint_returns_risk_and_circuit_breaker(self) -> None:
        with urlopen(f"{self.base_url}/api/status", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["mode"], "paper")
            self.assertEqual(data["risk"]["initial_balance_usdt"], 200.0)
            self.assertFalse(data["daily_state"]["is_halted"])

    def test_backtest_endpoint_runs_real_python_engine(self) -> None:
        req = Request(
            f"{self.base_url}/api/backtest",
            data=json.dumps({}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertGreaterEqual(data["total_trades"], 1)
            self.assertGreaterEqual(data["partial_tps_triggered"], 1)
            self.assertGreater(data["net_pnl_usdt"], 0.0)
            self.assertGreater(len(data["candles"]), 20)
            self.assertGreater(len(data["equity_curve"]), 10)
            self.assertGreater(data["range_high"], data["range_low"])
            self.assertIn("BACKTEST RAPORU", data["summary"])


if __name__ == "__main__":
    unittest.main()
