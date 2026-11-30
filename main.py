"""Range Reversal algoritmik ticaret sistemi ana orkestratör ve CLI giriş noktası.

Kullanım Örnekleri:
    python3 main.py                                    # Konfigürasyon özetini doğrular
    python3 main.py --once                             # Tüm paritelerde tek seferlik tarama yapar
    python3 main.py --loop                             # Sürekli Paper / Sinyal döngüsünü başlatır
    python3 main.py --backtest data/btc_15m.csv        # CSV dosyası üzerinde backtest çalıştırır
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from config import AppConfig, load_config
from src.backtest import BacktestEngine
from src.executor import PaperExecutor
from src.market_scanner import MarketScanner
from src.notifier import Notifier
from src.risk_manager import RiskManager
from src.state_store import export_web_snapshot, load_bot_state, save_bot_state
from src.strategy import RangeReversalStrategy


def setup_logging(config: AppConfig) -> logging.Logger:
    """Yapısal konsol ve dosya loglamasını başlatır."""
    config.logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = config.logs_dir / "range_reversal.log"

    logging.basicConfig(
        level=getattr(logging, config.log_level, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    return logging.getLogger("range_reversal")


class TradingOrchestrator:
    """Tarama -> Strateji -> Risk -> Paper Yürütme -> Bildirim -> Web Dışa Aktarım yöneticisi."""

    def __init__(
        self,
        config: AppConfig,
        scanner: Optional[MarketScanner] = None,
        strategy: Optional[RangeReversalStrategy] = None,
        risk_manager: Optional[RiskManager] = None,
        executor: Optional[PaperExecutor] = None,
        notifier: Optional[Notifier] = None,
        state_path: Optional[Path] = None,
        web_export_path: Optional[Path] = None,
    ) -> None:
        self.config = config
        self.logger = logging.getLogger("range_reversal.orchestrator")
        self.scanner = scanner or MarketScanner(config.exchange, config.scanner)
        self.strategy = strategy or RangeReversalStrategy(config.strategy)
        self.risk_manager = risk_manager or RiskManager(config.risk, config.circuit_breaker)
        self.executor = executor or PaperExecutor(
            mode=config.mode,
            journal_path=config.data_dir / "paper_trades.jsonl",
            taker_fee_rate=config.risk.taker_fee_rate,
            slippage_rate=config.risk.slippage_rate,
            move_sl_to_breakeven=config.risk.move_sl_to_breakeven_on_partial,
        )
        self.notifier = notifier or Notifier(config.notification)
        self.state_path = state_path
        self.web_export_path = web_export_path
        self._last_processed_bar: dict[str, str] = {}
        self._equity_curve: list[dict[str, object]] = [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "equity": round(self.risk_manager.daily_state.current_balance_usdt, 4),
            }
        ]
        self._circuit_breaker_notified_day: Optional[str] = None

        if self.state_path is not None:
            loaded_bars, loaded_eq = load_bot_state(
                self.state_path,
                self.risk_manager,
                self.executor,
            )
            self._last_processed_bar = loaded_bars
            if loaded_eq:
                self._equity_curve = loaded_eq

    def run_cycle(self) -> int:
        """Tanımlı tüm pariteler üzerinde tek bir analiz ve işlem döngüsü çalıştırır.

        Returns:
            Bu döngüde onaylanıp bildirilen sinyal sayısı.
        """
        approved_count = 0
        scan_results = self.scanner.scan_symbols()
        signals_by_symbol: dict[str, object] = {}
        plans_by_symbol: dict[str, object] = {}

        for symbol, closed_df, range_ctx in scan_results:
            last_bar = closed_df.iloc[-1]
            bar_key = str(last_bar["timestamp"]) if "timestamp" in closed_df.columns else str(len(closed_df))

            # 1. Açık sanal pozisyon varsa SL / Kısmi TP / TP kontrolünü her taramada yap
            bar_ts = (
                last_bar["timestamp"].to_pydatetime()
                if "timestamp" in closed_df.columns and hasattr(last_bar["timestamp"], "to_pydatetime")
                else datetime.now(timezone.utc)
            )
            closed_trade = self.executor.update_open_positions(
                symbol=symbol,
                high=float(last_bar["high"]),
                low=float(last_bar["low"]),
                close=float(last_bar["close"]),
                candle_time=bar_ts,
            )
            if closed_trade is not None:
                state = self.risk_manager.record_trade_result(closed_trade.net_pnl_usdt, now=bar_ts)
                self.notifier.notify_closed_trade(
                    trade=closed_trade,
                    current_balance_usdt=state.current_balance_usdt,
                    daily_pnl_usdt=state.realized_pnl_usdt,
                )

            # Aynı kapanmış mumu ikinci kez sinyal üretimi için işleme (duplicate koruması)
            if self._last_processed_bar.get(symbol) == bar_key:
                continue
            self._last_processed_bar[symbol] = bar_key

            # 2. Devre kesici aktifse yeni giriş arama
            allowed, halt_reason = self.risk_manager.check_circuit_breaker(now=bar_ts)
            if not allowed:
                day_key = self.risk_manager.daily_state.trading_day.isoformat()
                if self._circuit_breaker_notified_day != day_key:
                    self._circuit_breaker_notified_day = day_key
                    self.notifier.notify_circuit_breaker(
                        reason=halt_reason or "Devre kesici aktif",
                        daily_pnl_usdt=self.risk_manager.daily_state.realized_pnl_usdt,
                    )
                continue

            if not range_ctx.is_range_bound:
                self.logger.debug("Yatay değil (%s): %s", symbol, range_ctx.rejection_reason)
                continue

            # 3. Strateji sinyali üret
            signal = self.strategy.evaluate(closed_df, range_ctx)
            if signal is None:
                continue
            signals_by_symbol[symbol] = signal

            # 4. Risk yönetimi ve 1:2 R:R kapısı
            plan = self.risk_manager.evaluate_signal(
                signal=signal,
                open_positions_count=self.executor.open_positions_count,
                now=bar_ts,
            )
            if not plan.approved:
                self.logger.info("Sinyal risk kapısında reddedildi (%s): %s", symbol, plan.rejection_reason)
                continue
            plans_by_symbol[symbol] = plan

            # 5. Paper yürütme ve bildirim (opsiyonel grafik PNG özeti ile)
            self.executor.execute_plan(plan)
            safe_symbol = symbol.lower().replace("/", "_").replace(":", "_")
            chart_path = self.config.data_dir / f"last_signal_{safe_symbol}.png"
            self.notifier.notify(plan, df=closed_df, chart_path=chart_path)
            approved_count += 1

        # Döngü sonu sermaye eğrisi kaydı, durum kalıcılığı ve Web JSON dışa aktarımı
        self.risk_manager.check_circuit_breaker()
        self._equity_curve.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "equity": round(self.risk_manager.daily_state.current_balance_usdt, 4),
            }
        )
        if self.state_path is not None:
            save_bot_state(
                state_path=self.state_path,
                risk_manager=self.risk_manager,
                executor=self.executor,
                last_processed_bar=self._last_processed_bar,
                equity_curve=self._equity_curve,
            )
        if self.web_export_path is not None:
            export_web_snapshot(
                output_path=self.web_export_path,
                config=self.config,
                risk_manager=self.risk_manager,
                executor=self.executor,
                scan_results=scan_results,
                equity_curve=self._equity_curve,
                is_demo_snapshot=False,
                signals_by_symbol=signals_by_symbol,  # type: ignore[arg-type]
                plans_by_symbol=plans_by_symbol,      # type: ignore[arg-type]
            )

        return approved_count

    def run_forever(self) -> None:
        """Belirlenen aralıklarla sürekli piyasa tarama döngüsünü çalıştırır."""
        self.logger.info(
            "Sürekli tarama döngüsü başlatıldı (aralık: %ds). Durdurmak için Ctrl+C.",
            self.config.scan_interval_seconds,
        )
        try:
            while True:
                self.run_cycle()
                time.sleep(self.config.scan_interval_seconds)
        except KeyboardInterrupt:
            self.logger.info("Kullanıcı isteğiyle güvenli şekilde durduruldu.")


def log_startup_summary(config: AppConfig, logger: logging.Logger) -> None:
    logger.info("Range Reversal Sistemi Başlatıldı | Mod: %s", config.mode.value.upper())
    logger.info(
        "Borsa: %s (%s) | Zaman Dilimi: %s | Pariteler: %s",
        config.exchange.exchange_id,
        config.exchange.market_type,
        config.exchange.timeframe,
        ", ".join(config.exchange.symbols),
    )
    logger.info(
        "Sermaye: %.2f USDT | İşlem Başı Risk: %.1f%% (%.2f USDT) | Min R:R: 1:%.1f",
        config.risk.initial_balance_usdt,
        config.risk.risk_per_trade_pct * 100,
        config.risk.max_risk_usdt,
        config.risk.min_risk_reward_ratio,
    )
    logger.info(
        "Devre Kesici -> Max Günlük Zarar: %.1f%% | Günlük Kâr Durdurma: %.2f USDT",
        config.circuit_breaker.daily_max_loss_pct * 100,
        config.circuit_breaker.daily_profit_stop_usdt,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Range Reversal Algoritmik Ticaret Sistemi")
    parser.add_argument("--once", action="store_true", help="Tek seferlik piyasa taraması çalıştırır.")
    parser.add_argument("--loop", action="store_true", help="Sürekli tarama döngüsünü başlatır.")
    parser.add_argument("--ui", action="store_true", help="Yerel Web Kontrol Panelini başlatır.")
    parser.add_argument("--port", type=int, default=8080, help="Web panel portu (varsayılan: 8080).")
    parser.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help="Kalıcı Paper Trading durum JSON dosyası (örn. data/state.json).",
    )
    parser.add_argument(
        "--export-web",
        type=Path,
        default=None,
        help="GitHub Pages dashboard için JSON anlık görüntüsü dışa aktarır.",
    )
    parser.add_argument(
        "--backtest",
        type=Path,
        default=None,
        help="Belirtilen OHLCV CSV dosyası üzerinde tarihsel backtest çalıştırır.",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default=None,
        help="Backtest için parite adı (varsayılan: config içindeki ilk parite).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()
    logger = setup_logging(config)
    log_startup_summary(config, logger)

    if args.ui:
        from src.dashboard import serve_dashboard

        serve_dashboard(config, port=args.port)
        return

    if args.backtest is not None:
        symbol = args.symbol or config.exchange.symbols[0]
        engine = BacktestEngine(config)
        df = engine.load_csv(args.backtest)
        report = engine.run(symbol=symbol, historical_df=df)
        print(report.format_summary())
        return

    if args.once:
        orchestrator = TradingOrchestrator(
            config,
            state_path=args.state_file,
            web_export_path=args.export_web,
        )
        approved = orchestrator.run_cycle()
        logger.info("Tek seferlik tarama tamamlandı | Onaylanan sinyal: %d", approved)
        return

    if args.loop:
        orchestrator = TradingOrchestrator(
            config,
            state_path=args.state_file or (config.data_dir / "state.json"),
            web_export_path=args.export_web,
        )
        orchestrator.run_forever()
        return

    logger.info("Çalıştırma seçenekleri: --ui | --once | --loop | --backtest <csv_yolu>")


if __name__ == "__main__":
    main()
