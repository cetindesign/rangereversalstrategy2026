"""Geçmiş veriler üzerinde lookahead-siz (bar-by-bar) strateji backtest motoru.

`MarketScanner` -> `RangeReversalStrategy` -> `RiskManager` -> `PaperExecutor`
hattını geçmiş OHLCV mumları üzerinde kronolojik sırayla çalıştırır.
Her mumda yalnızca o ana kadar kapanmış geçmiş veriler görünür; geleceğe
bakma (lookahead bias) kesinlikle engellenir.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from config import AppConfig, TradingMode
from src.executor import ClosedTrade, PaperExecutor
from src.market_scanner import MarketScanner
from src.risk_manager import RiskManager
from src.strategy import REQUIRED_OHLCV_COLUMNS, RangeReversalStrategy


@dataclass(frozen=True)
class BacktestReport:
    """Backtest performans özeti ve sermaye eğrisi (equity curve)."""

    symbol: str
    timeframe: str
    bars_processed: int
    signals_detected: int
    signals_rejected_by_risk: int
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    profit_factor: float
    net_pnl_usdt: float
    max_drawdown_pct: float
    initial_balance_usdt: float
    final_balance_usdt: float
    partial_tps_triggered: int = 0
    trades: tuple[ClosedTrade, ...] = field(default_factory=tuple)
    equity_curve: tuple[dict[str, float | int | str], ...] = field(default_factory=tuple)

    def format_summary(self) -> str:
        """Backtest sonuçlarını okunabilir özet tablosuna dönüştürür."""
        return (
            f"================ BACKTEST RAPORU ================\n"
            f"Parite / TF       : {self.symbol} ({self.timeframe})\n"
            f"İşlenen Mum       : {self.bars_processed}\n"
            f"Tespit Edilen Sin.: {self.signals_detected} "
            f"(Risk Reddi: {self.signals_rejected_by_risk})\n"
            f"Toplam İşlem      : {self.total_trades} "
            f"(Kazanan: {self.winning_trades} | Kaybeden: {self.losing_trades})\n"
            f"Kısmi TP + BE     : {self.partial_tps_triggered}\n"
            f"Kazanma Oranı     : %{self.win_rate_pct:.2f}\n"
            f"Profit Factor     : {self.profit_factor:.2f}\n"
            f"Max Drawdown      : %{self.max_drawdown_pct:.2f}\n"
            f"Başlangıç Bakiye  : {self.initial_balance_usdt:.2f} USDT\n"
            f"Bitiş Bakiye      : {self.final_balance_usdt:.2f} USDT\n"
            f"Net PnL           : {self.net_pnl_usdt:+.2f} USDT\n"
            f"================================================="
        )


class BacktestEngine:
    """Bar-by-bar tarihsel strateji simülatörü."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    @staticmethod
    def load_csv(csv_path: Path | str) -> pd.DataFrame:
        """Standart OHLCV CSV dosyasını yükler ve doğrular."""
        df = pd.read_csv(csv_path)
        df.columns = [c.strip().lower() for c in df.columns]
        missing = [c for c in REQUIRED_OHLCV_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"CSV dosyası eksik OHLCV sütunları içeriyor: {missing}")

        if "timestamp" in df.columns:
            ts = df["timestamp"]
            if pd.api.types.is_numeric_dtype(ts):
                df["timestamp"] = pd.to_datetime(ts, unit="ms", utc=True)
            else:
                df["timestamp"] = pd.to_datetime(ts, utc=True)
            df = df.sort_values("timestamp").reset_index(drop=True)

        for col in REQUIRED_OHLCV_COLUMNS:
            df[col] = df[col].astype(float)
        return df

    def run(
        self,
        symbol: str,
        historical_df: pd.DataFrame,
        timeframe: Optional[str] = None,
        close_open_at_end: bool = True,
        htf_df: Optional[pd.DataFrame] = None,
    ) -> BacktestReport:
        """Verilen OHLCV geçmişi üzerinde Range Reversal stratejisini simüle eder."""
        tf = timeframe or self.config.exchange.timeframe
        df = historical_df.reset_index(drop=True).copy()

        scanner = MarketScanner(self.config.exchange, self.config.scanner)
        strategy = RangeReversalStrategy(self.config.strategy)

        first_ts = self._bar_timestamp(df, 0)
        risk_manager = RiskManager(
            self.config.risk,
            self.config.circuit_breaker,
            now=first_ts,
        )
        executor = PaperExecutor(
            mode=TradingMode.PAPER,
            journal_path=None,  # Backtest canlı paper günlüğünü kirletmez
            taker_fee_rate=self.config.risk.taker_fee_rate,
            slippage_rate=self.config.risk.slippage_rate,
            move_sl_to_breakeven=self.config.risk.move_sl_to_breakeven_on_partial,
        )

        warmup = max(
            self.config.scanner.range_lookback + 2,
            self.config.scanner.adx_period * 2 + 2,
            self.config.scanner.bb_period + 2,
            self.config.strategy.rsi_period + self.config.strategy.divergence_lookback + 3,
        )

        initial_balance = self.config.risk.initial_balance_usdt
        peak_equity = initial_balance
        max_drawdown_pct = 0.0
        signals_detected = 0
        signals_rejected_by_risk = 0
        bars_processed = 0
        equity_curve: list[dict[str, float | int | str]] = []

        for i in range(warmup, len(df)):
            bars_processed += 1
            bar = df.iloc[i]
            bar_ts = self._bar_timestamp(df, i)

            # 1. Önce mevcut açık pozisyonların SL / Kısmi TP / TP tetiklenmesini kontrol et
            closed = executor.update_open_positions(
                symbol=symbol,
                high=float(bar["high"]),
                low=float(bar["low"]),
                close=float(bar["close"]),
                candle_time=bar_ts,
            )
            if closed is not None:
                risk_manager.record_trade_result(closed.net_pnl_usdt, now=bar_ts)

            # Equity & Max Drawdown güncellemesi
            current_equity = risk_manager.daily_state.current_balance_usdt
            equity_curve.append(
                {
                    "bar": i,
                    "timestamp": bar_ts.isoformat(),
                    "equity": round(current_equity, 4),
                }
            )
            if current_equity > peak_equity:
                peak_equity = current_equity
            if peak_equity > 0:
                dd_pct = ((peak_equity - current_equity) / peak_equity) * 100.0
                if dd_pct > max_drawdown_pct:
                    max_drawdown_pct = dd_pct

            # 2. Açık pozisyon yoksa yeni sinyal ara (yalnızca i dahil geçmiş mumlar!)
            if executor.has_open_position(symbol):
                continue

            window_df = df.iloc[: i + 1]
            htf_window: Optional[pd.DataFrame] = None
            if htf_df is not None and "timestamp" in htf_df.columns:
                htf_window = htf_df[htf_df["timestamp"] <= bar_ts]

            range_ctx = scanner.detect_range(symbol, window_df, timeframe=tf, htf_df=htf_window)
            if not range_ctx.is_range_bound:
                continue

            signal = strategy.evaluate(window_df, range_ctx)
            if signal is None:
                continue

            signals_detected += 1
            plan = risk_manager.evaluate_signal(
                signal=signal,
                open_positions_count=executor.open_positions_count,
                now=bar_ts,
            )
            if not plan.approved:
                signals_rejected_by_risk += 1
                continue

            executor.execute_plan(plan)

        # Backtest sonunda hâlâ açık pozisyon varsa son kapanıştan kapat
        if close_open_at_end and executor.has_open_position(symbol) and len(df) > 0:
            last_bar = df.iloc[-1]
            last_ts = self._bar_timestamp(df, len(df) - 1)
            closed = executor.force_close_position(
                symbol=symbol,
                exit_price=float(last_bar["close"]),
                exit_time=last_ts,
                reason="END_OF_BACKTEST",
            )
            if closed is not None:
                risk_manager.record_trade_result(closed.net_pnl_usdt, now=last_ts)
                equity_curve.append(
                    {
                        "bar": len(df) - 1,
                        "timestamp": last_ts.isoformat(),
                        "equity": round(risk_manager.daily_state.current_balance_usdt, 4),
                    }
                )

        trades = tuple(executor.closed_trades)
        total_trades = len(trades)
        winning_trades = sum(1 for t in trades if t.net_pnl_usdt > 0)
        losing_trades = sum(1 for t in trades if t.net_pnl_usdt <= 0)
        win_rate_pct = (winning_trades / total_trades * 100.0) if total_trades > 0 else 0.0

        gross_wins = sum(t.net_pnl_usdt for t in trades if t.net_pnl_usdt > 0)
        gross_losses = abs(sum(t.net_pnl_usdt for t in trades if t.net_pnl_usdt < 0))
        if gross_losses > 0:
            profit_factor = gross_wins / gross_losses
        else:
            profit_factor = float("inf") if gross_wins > 0 else 0.0

        final_balance = risk_manager.daily_state.current_balance_usdt
        net_pnl = round(final_balance - initial_balance, 4)

        return BacktestReport(
            symbol=symbol,
            timeframe=tf,
            bars_processed=bars_processed,
            signals_detected=signals_detected,
            signals_rejected_by_risk=signals_rejected_by_risk,
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate_pct=round(win_rate_pct, 2),
            profit_factor=round(profit_factor, 3) if profit_factor != float("inf") else profit_factor,
            net_pnl_usdt=net_pnl,
            max_drawdown_pct=round(max_drawdown_pct, 2),
            initial_balance_usdt=initial_balance,
            final_balance_usdt=round(final_balance, 4),
            partial_tps_triggered=executor.partial_tps_triggered,
            trades=trades,
            equity_curve=tuple(equity_curve),
        )

    @staticmethod
    def _bar_timestamp(df: pd.DataFrame, index: int) -> datetime:
        if "timestamp" in df.columns:
            ts_val = df.iloc[index]["timestamp"]
            if isinstance(ts_val, pd.Timestamp):
                return ts_val.to_pydatetime()
            if isinstance(ts_val, datetime):
                return ts_val
        return datetime.now(timezone.utc)
