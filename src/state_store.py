"""Kalıcı durum yönetimi (`data/state.json`) ve Web Dashboard veri dışa aktarımı.

GitHub Actions (15 dakikada bir çalışan cron) veya yeniden başlatılan yerel
süreçler arasında Paper Trading bakiyesini, açık pozisyonları, kapanan işlemleri,
günlük Devre Kesici durumunu ve son işlenen mumları kayıpsız saklar.

Güvenlik:
    Hem `state.json` hem `docs/data/dashboard_state.json` kesinlikle hiçbir
    API anahtarı, Telegram tokenı veya gizli bilgi içermez (public repo güvenliği).
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from config import AppConfig
from src.executor import ClosedTrade, PaperExecutor, PaperPosition
from src.models import RangeContext, RiskPlan, SignalDirection, TradeSignal
from src.order_planner import build_live_order_plan
from src.risk_manager import DailyAccountState, RiskManager
from src.strategy import calculate_rsi

logger = logging.getLogger("range_reversal.state")

MAX_EQUITY_POINTS = 500
MAX_CLOSED_TRADES_IN_WEB = 100
CHART_CANDLES_LIMIT = 65


def _dt_to_iso(val: datetime | date) -> str:
    return val.isoformat()


def _parse_dt(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def save_bot_state(
    state_path: Path,
    risk_manager: RiskManager,
    executor: PaperExecutor,
    last_processed_bar: dict[str, str],
    equity_curve: list[dict[str, Any]],
) -> None:
    """Botun çalışma zamanı durumunu atomik olarak JSON dosyasına kaydeder."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    ds = risk_manager.daily_state

    payload = {
        "schema_version": 1,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "daily_state": {
            "trading_day": ds.trading_day.isoformat(),
            "starting_balance_usdt": ds.starting_balance_usdt,
            "current_balance_usdt": ds.current_balance_usdt,
            "realized_pnl_usdt": ds.realized_pnl_usdt,
            "trades_closed_today": ds.trades_closed_today,
            "consecutive_losses": ds.consecutive_losses,
            "is_halted": ds.is_halted,
            "halt_reason": ds.halt_reason,
        },
        "partial_tps_triggered": executor.partial_tps_triggered,
        "last_processed_bar": dict(last_processed_bar),
        "open_positions": [
            _serialize_dataclass(pos) for pos in executor.open_positions.values()
        ],
        "closed_trades": [
            _serialize_dataclass(tr) for tr in executor.closed_trades[-MAX_CLOSED_TRADES_IN_WEB:]
        ],
        "equity_curve": equity_curve[-MAX_EQUITY_POINTS:],
    }

    tmp_path = state_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(state_path)


def load_bot_state(
    state_path: Path,
    risk_manager: RiskManager,
    executor: PaperExecutor,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Önceden kaydedilmiş JSON durumunu RiskManager ve PaperExecutor içine geri yükler."""
    if not state_path.exists():
        initial_eq = [
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "equity": round(risk_manager.daily_state.current_balance_usdt, 4),
            }
        ]
        return {}, initial_eq

    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Durum dosyası okunamadı (%s), temiz başlatılıyor: %s", state_path, exc)
        return {}, []

    ds_raw = raw.get("daily_state")
    if isinstance(ds_raw, dict):
        risk_manager.daily_state = DailyAccountState(
            trading_day=date.fromisoformat(ds_raw["trading_day"]),
            starting_balance_usdt=float(ds_raw["starting_balance_usdt"]),
            current_balance_usdt=float(ds_raw["current_balance_usdt"]),
            realized_pnl_usdt=float(ds_raw.get("realized_pnl_usdt", 0.0)),
            trades_closed_today=int(ds_raw.get("trades_closed_today", 0)),
            consecutive_losses=int(ds_raw.get("consecutive_losses", 0)),
            is_halted=bool(ds_raw.get("is_halted", False)),
            halt_reason=ds_raw.get("halt_reason"),
        )

    executor.partial_tps_triggered = int(raw.get("partial_tps_triggered", 0))
    executor.open_positions.clear()
    for p_raw in raw.get("open_positions", []):
        pos = PaperPosition(
            position_id=str(p_raw["position_id"]),
            symbol=str(p_raw["symbol"]),
            timeframe=str(p_raw["timeframe"]),
            direction=SignalDirection(p_raw["direction"]),
            entry_time=_parse_dt(p_raw["entry_time"]),
            entry_price=float(p_raw["entry_price"]),
            stop_loss=float(p_raw["stop_loss"]),
            take_profit=float(p_raw["take_profit"]),
            quantity=float(p_raw["quantity"]),
            remaining_quantity=float(p_raw.get("remaining_quantity", p_raw["quantity"])),
            risk_amount_usdt=float(p_raw["risk_amount_usdt"]),
            risk_reward_ratio=float(p_raw["risk_reward_ratio"]),
            setup_type=str(p_raw["setup_type"]),
            candle_pattern=str(p_raw["candle_pattern"]),
            rsi_confirmation=str(p_raw["rsi_confirmation"]),
            fee_rate=float(p_raw.get("fee_rate", executor.taker_fee_rate)),
            slippage_rate=float(p_raw.get("slippage_rate", executor.slippage_rate)),
            partial_tp_price=(
                float(p_raw["partial_tp_price"]) if p_raw.get("partial_tp_price") is not None else None
            ),
            partial_tp_ratio=float(p_raw.get("partial_tp_ratio", 0.0)),
            partial_tp_hit=bool(p_raw.get("partial_tp_hit", False)),
            breakeven_active=bool(p_raw.get("breakeven_active", False)),
            realized_partial_gross_usdt=float(p_raw.get("realized_partial_gross_usdt", 0.0)),
            realized_partial_fees_usdt=float(p_raw.get("realized_partial_fees_usdt", 0.0)),
        )
        executor.open_positions[pos.symbol] = pos

    executor.closed_trades.clear()
    for t_raw in raw.get("closed_trades", []):
        trade = ClosedTrade(
            position_id=str(t_raw["position_id"]),
            symbol=str(t_raw["symbol"]),
            timeframe=str(t_raw["timeframe"]),
            direction=SignalDirection(t_raw["direction"]),
            entry_time=_parse_dt(t_raw["entry_time"]),
            exit_time=_parse_dt(t_raw["exit_time"]),
            entry_price=float(t_raw["entry_price"]),
            exit_price=float(t_raw["exit_price"]),
            stop_loss=float(t_raw["stop_loss"]),
            take_profit=float(t_raw["take_profit"]),
            quantity=float(t_raw["quantity"]),
            exit_reason=str(t_raw["exit_reason"]),
            gross_pnl_usdt=float(t_raw["gross_pnl_usdt"]),
            fees_usdt=float(t_raw["fees_usdt"]),
            net_pnl_usdt=float(t_raw["net_pnl_usdt"]),
            setup_type=str(t_raw["setup_type"]),
            candle_pattern=str(t_raw["candle_pattern"]),
            rsi_confirmation=str(t_raw["rsi_confirmation"]),
            partial_tp_hit=bool(t_raw.get("partial_tp_hit", False)),
        )
        executor.closed_trades.append(trade)

    last_bars = {str(k): str(v) for k, v in raw.get("last_processed_bar", {}).items()}
    eq_curve = list(raw.get("equity_curve", []))
    return last_bars, eq_curve


def export_web_snapshot(
    output_path: Path,
    config: AppConfig,
    risk_manager: RiskManager,
    executor: PaperExecutor,
    scan_results: list[tuple[str, pd.DataFrame, RangeContext]],
    equity_curve: list[dict[str, Any]],
    is_demo_snapshot: bool = False,
    signals_by_symbol: Optional[dict[str, TradeSignal]] = None,
    plans_by_symbol: Optional[dict[str, RiskPlan]] = None,
) -> dict[str, Any]:
    """GitHub Pages (mobil + masaüstü) panelinin okuyacağı herkese açık JSON verisini üretir."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ds = risk_manager.daily_state
    sig_map = signals_by_symbol or {}
    plan_map = plans_by_symbol or {}

    latest_prices: dict[str, float] = {}
    scanner_pairs: list[dict[str, Any]] = []

    for symbol, df, ctx in scan_results:
        if df.empty:
            continue
        rsi_series = calculate_rsi(df["close"], period=config.strategy.rsi_period)
        last_close = float(df["close"].iloc[-1])
        last_rsi = float(rsi_series.iloc[-1]) if pd.notna(rsi_series.iloc[-1]) else 50.0
        latest_prices[symbol] = last_close

        order_plan = build_live_order_plan(
            symbol=symbol,
            df=df,
            ctx=ctx,
            balance_usd=ds.current_balance_usdt,
            risk_cfg=config.risk,
            live_signal=sig_map.get(symbol),
            approved_plan=plan_map.get(symbol),
        )

        tail = df.tail(CHART_CANDLES_LIMIT)
        tail_rsi = rsi_series.tail(CHART_CANDLES_LIMIT)
        candles = []
        for idx, row in tail.iterrows():
            ts_val = row["timestamp"].isoformat() if "timestamp" in tail.columns and hasattr(row["timestamp"], "isoformat") else str(idx)
            r_val = float(tail_rsi.loc[idx]) if pd.notna(tail_rsi.loc[idx]) else 50.0
            candles.append(
                {
                    "t": ts_val,
                    "o": round(float(row["open"]), 6),
                    "h": round(float(row["high"]), 6),
                    "l": round(float(row["low"]), 6),
                    "c": round(float(row["close"]), 6),
                    "v": round(float(row["volume"]), 2),
                    "rsi": round(r_val, 2),
                }
            )

        scanner_pairs.append(
            {
                "symbol": symbol,
                "timeframe": ctx.timeframe,
                "price": round(last_close, 6),
                "range_low": round(ctx.range_low, 6),
                "range_high": round(ctx.range_high, 6),
                "range_mid": round(ctx.range_mid, 6),
                "position_ratio": round(ctx.position_ratio(last_close), 4),
                "adx": ctx.adx if pd.notna(ctx.adx) else None,
                "htf_adx": ctx.htf_adx,
                "bb_width": ctx.bb_width if pd.notna(ctx.bb_width) else None,
                "atr": round(ctx.atr, 6) if pd.notna(ctx.atr) else None,
                "rsi": round(last_rsi, 2),
                "support_touches": ctx.support_touches,
                "resistance_touches": ctx.resistance_touches,
                "is_range_bound": ctx.is_range_bound,
                "rejection_reason": ctx.rejection_reason,
                "order_plan": order_plan,
                "candles": candles,
            }
        )

    open_positions_payload = []
    for pos in executor.open_positions.values():
        cur_price = latest_prices.get(pos.symbol, pos.entry_price)
        if pos.direction == SignalDirection.LONG:
            unrealized = (cur_price - pos.entry_price) * pos.remaining_quantity
        else:
            unrealized = (pos.entry_price - cur_price) * pos.remaining_quantity
        entry_dict = _serialize_dataclass(pos)
        entry_dict["current_price"] = round(cur_price, 6)
        entry_dict["unrealized_pnl_usdt"] = round(unrealized, 4)
        open_positions_payload.append(entry_dict)

    trades = executor.closed_trades
    total_trades = len(trades)
    wins = [t for t in trades if t.net_pnl_usdt > 0]
    losses = [t for t in trades if t.net_pnl_usdt <= 0]
    win_rate = round((len(wins) / total_trades) * 100.0, 2) if total_trades > 0 else 0.0
    gross_win = sum(t.net_pnl_usdt for t in wins)
    gross_loss = abs(sum(t.net_pnl_usdt for t in losses))
    profit_factor = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)

    # Max drawdown hesabı
    peak = config.risk.initial_balance_usdt
    max_dd = 0.0
    for pt in equity_curve:
        eq = float(pt.get("equity", peak))
        if eq > peak:
            peak = eq
        if peak > 0:
            dd = ((peak - eq) / peak) * 100.0
            if dd > max_dd:
                max_dd = dd

    snapshot: dict[str, Any] = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_demo_snapshot": is_demo_snapshot,
        "mode": config.mode.value,
        "exchange": {
            "exchange_id": config.exchange.exchange_id,
            "market_type": config.exchange.market_type,
            "timeframe": config.exchange.timeframe,
            "htf_timeframe": config.scanner.htf_timeframe,
        },
        "rules": {
            "adx_max": config.scanner.adx_max_threshold,
            "htf_adx_max": config.scanner.htf_adx_max_threshold,
            "min_touches": config.scanner.min_boundary_touches,
            "fakeout_volume_mult": config.strategy.fakeout_min_volume_ratio,
            "no_trade_zone": [
                config.strategy.no_trade_zone_lower,
                config.strategy.no_trade_zone_upper,
            ],
            "risk_per_trade_pct": config.risk.risk_per_trade_pct,
            "min_rr": config.risk.min_risk_reward_ratio,
            "partial_tp_ratio": config.risk.partial_tp_close_ratio if config.risk.enable_partial_tp else 0.0,
        },
        "account": {
            "initial_balance_usdt": config.risk.initial_balance_usdt,
            "starting_balance_usdt": ds.starting_balance_usdt,
            "current_balance_usdt": ds.current_balance_usdt,
            "realized_pnl_usdt": ds.realized_pnl_usdt,
            "daily_max_loss_pct": config.circuit_breaker.daily_max_loss_pct,
            "daily_profit_stop_usdt": config.circuit_breaker.daily_profit_stop_usdt,
            "consecutive_losses": ds.consecutive_losses,
            "is_halted": ds.is_halted,
            "halt_reason": ds.halt_reason,
        },
        "metrics": {
            "total_trades": total_trades,
            "winning_trades": len(wins),
            "losing_trades": len(losses),
            "win_rate_pct": win_rate,
            "profit_factor": profit_factor,
            "partial_tps_triggered": executor.partial_tps_triggered,
            "max_drawdown_pct": round(max_dd, 2),
        },
        "scanner_pairs": scanner_pairs,
        "open_positions": open_positions_payload,
        "closed_trades": [
            _serialize_dataclass(t) for t in reversed(trades[-MAX_CLOSED_TRADES_IN_WEB:])
        ],
        "equity_curve": equity_curve[-MAX_EQUITY_POINTS:],
    }

    tmp_path = output_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(output_path)
    return snapshot


def _serialize_dataclass(obj: PaperPosition | ClosedTrade) -> dict[str, Any]:
    data = asdict(obj)
    for k, v in list(data.items()):
        if isinstance(v, (datetime, date)):
            data[k] = _dt_to_iso(v)
        elif isinstance(v, SignalDirection):
            data[k] = v.value
    return data
