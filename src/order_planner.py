"""Her parite için anlık, sade Türkçe ALIM / SATIŞ emir planı (Giriş, SL, TP1, TP2) üretir.

Strateji henüz aktif bir sinyal tetiklememiş olsa bile, mevcut yatay kanalın
alt (Destek) ve üst (Direnç) sınırlarına göre:
  - Aşağıdan nerede ALINACAĞINI (Buy Limit / Destek girişi)
  - Yukarıdan nerede SATILACAĞINI (Sell Limit / Direnç girişi)
  - Nerede ZARAR KES (Stop-Loss) yapılacağını
  - Nerede 1. ve 2. KÂR AL (TP1 & TP2) yapılacağını
  - 200 USD kasada %2 ($4) riskle kaç birim/lot açılacağını
net ve anlaşılır Türkçe açıklamayla hesaplar.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from config import RiskConfig
from src.models import RangeContext, RiskPlan, SignalDirection, TradeSignal


def _fmt_price(price: float, symbol: str) -> str:
    s = symbol.upper()
    if "JPY" in s:
        return f"{price:.3f}"
    if "XAU" in s or price >= 500:
        return f"{price:.2f}"
    if "XAG" in s or price >= 10:
        return f"{price:.3f}"
    return f"{price:.5f}"


def _build_side_plan(
    direction: SignalDirection,
    entry: float,
    stop_loss: float,
    tp1: float,
    tp2: float,
    balance_usd: float,
    risk_cfg: RiskConfig,
    is_active_now: bool,
) -> dict[str, Any]:
    risk_per_unit = abs(entry - stop_loss) + entry * (risk_cfg.taker_fee_rate + risk_cfg.slippage_rate) * 2.0
    reward_tp1 = abs(tp1 - entry)
    reward_tp2 = abs(tp2 - entry)
    blended_reward = (
        (risk_cfg.partial_tp_close_ratio * reward_tp1 + (1.0 - risk_cfg.partial_tp_close_ratio) * reward_tp2)
        if risk_cfg.enable_partial_tp
        else reward_tp2
    ) - entry * (risk_cfg.taker_fee_rate + risk_cfg.slippage_rate) * 2.0

    rr = (blended_reward / risk_per_unit) if (risk_per_unit > 0 and blended_reward > 0) else 0.0
    target_risk_usd = balance_usd * risk_cfg.risk_per_trade_pct
    qty = (target_risk_usd / risk_per_unit) if risk_per_unit > 0 else 0.0
    max_notional = balance_usd * risk_cfg.max_leverage
    if entry > 0 and qty * entry > max_notional:
        qty = max_notional / entry
        target_risk_usd = qty * risk_per_unit

    expected_profit_usd = max(0.0, qty * blended_reward)
    return {
        "direction": direction.value,
        "entry": round(entry, 6),
        "stop_loss": round(stop_loss, 6),
        "tp1": round(tp1, 6),
        "tp2": round(tp2, 6),
        "rr_ratio": round(rr, 2),
        "rr_valid": rr >= risk_cfg.min_risk_reward_ratio,
        "risk_usd": round(target_risk_usd, 2),
        "target_profit_usd": round(expected_profit_usd, 2),
        "qty": round(qty, 4),
        "is_active_now": is_active_now,
    }


def build_live_order_plan(
    symbol: str,
    df: pd.DataFrame,
    ctx: RangeContext,
    balance_usd: float,
    risk_cfg: RiskConfig,
    live_signal: Optional[TradeSignal] = None,
    approved_plan: Optional[RiskPlan] = None,
) -> dict[str, Any]:
    """Parite için anlık durum, sade Türkçe tavsiye ve hazır AL / SAT emir seviyeleri üretir."""
    last = df.iloc[-1]
    price = float(last["close"])
    atr = ctx.atr if (ctx.atr and ctx.atr > 0 and not pd.isna(ctx.atr)) else max(ctx.range_height * 0.15, price * 0.001)
    sl_buffer = max(atr * 0.5, ctx.range_height * 0.12)

    # Hazır Aşağıdan AL (Destek) planı
    buy_entry = ctx.range_low
    buy_sl = max(0.00001, ctx.range_low - sl_buffer)
    buy_tp1 = ctx.range_mid
    buy_tp2 = ctx.range_high
    buy_active = False

    # Hazır Yukarıdan SAT (Direnç) planı
    sell_entry = ctx.range_high
    sell_sl = ctx.range_high + sl_buffer
    sell_tp1 = ctx.range_mid
    sell_tp2 = ctx.range_low
    sell_active = False

    # Eğer şu an onaylı aktif sinyal varsa gerçek giriş/SL/TP rakamlarını öne çıkar
    if approved_plan is not None and approved_plan.approved and live_signal is not None:
        if live_signal.direction == SignalDirection.LONG:
            buy_entry = live_signal.entry_price
            buy_sl = approved_plan.stop_loss
            buy_tp1 = approved_plan.partial_tp_price or ctx.range_mid
            buy_tp2 = approved_plan.take_profit
            buy_active = True
        else:
            sell_entry = live_signal.entry_price
            sell_sl = approved_plan.stop_loss
            sell_tp1 = approved_plan.partial_tp_price or ctx.range_mid
            sell_tp2 = approved_plan.take_profit
            sell_active = True

    buy_plan = _build_side_plan(
        SignalDirection.LONG,
        buy_entry,
        buy_sl,
        buy_tp1,
        buy_tp2,
        balance_usd,
        risk_cfg,
        is_active_now=buy_active,
    )
    sell_plan = _build_side_plan(
        SignalDirection.SHORT,
        sell_entry,
        sell_sl,
        sell_tp1,
        sell_tp2,
        balance_usd,
        risk_cfg,
        is_active_now=sell_active,
    )

    pos_ratio = ctx.position_ratio(price)
    f_price = _fmt_price(price, symbol)
    f_low = _fmt_price(buy_plan["entry"], symbol)
    f_high = _fmt_price(sell_plan["entry"], symbol)
    f_mid = _fmt_price(ctx.range_mid, symbol)

    # Sade Türkçe karar & tek cümle yönlendirme
    if buy_active:
        action = "BUY_NOW"
        action_label = "🟢 ŞİMDİ AL (BUY)"
        advice = (
            f"Alt destekte dönüş onayı geldi! {f_low} civarından ALIM aç; "
            f"Stop-Loss {_fmt_price(buy_plan['stop_loss'], symbol)}, "
            f"1. Kâr Al {_fmt_price(buy_plan['tp1'], symbol)}, "
            f"2. Kâr Al {_fmt_price(buy_plan['tp2'], symbol)}."
        )
    elif sell_active:
        action = "SELL_NOW"
        action_label = "🔴 ŞİMDİ SAT (SELL)"
        advice = (
            f"Üst dirençte dönüş onayı geldi! {f_high} civarından SATIŞ aç; "
            f"Stop-Loss {_fmt_price(sell_plan['stop_loss'], symbol)}, "
            f"1. Kâr Al {_fmt_price(sell_plan['tp1'], symbol)}, "
            f"2. Kâr Al {_fmt_price(sell_plan['tp2'], symbol)}."
        )
    elif ctx.htf_adx is not None and ctx.htf_adx >= 30.0:
        action = "WAIT_TREND"
        action_label = "⚠️ TREND VAR — ŞİMDİ GİRME"
        advice = (
            f"1 saatlik grafikte güçlü trend var (Fiyat: {f_price}). "
            f"Piyasa yataylaşmadan ters işlem açma; yataylaşınca alt sınır {f_low}, üst sınır {f_high}."
        )
    elif pos_ratio <= 0.25:
        action = "WATCH_BUY"
        action_label = "👀 ALIM BÖLGESİNE YAKIN"
        advice = (
            f"Fiyat ({f_price}) alt destek ({f_low}) bölgesinde. "
            f"Dönüş mumu kapandığında AL sinyali verecek; 1. hedef {f_mid}, 2. hedef {f_high}."
        )
    elif pos_ratio >= 0.75:
        action = "WATCH_SELL"
        action_label = "👀 SATIŞ BÖLGESİNE YAKIN"
        advice = (
            f"Fiyat ({f_price}) üst direnç ({f_high}) bölgesinde. "
            f"Dönüş mumu kapandığında SAT sinyali verecek; 1. hedef {f_mid}, 2. hedef {f_low}."
        )
    else:
        action = "WAIT_MIDDLE"
        action_label = "🟡 BEKLE — ORTADA İŞLEM AÇMA"
        advice = (
            f"Fiyat şu an kanalın ortasında ({f_price}). Buradan girme! "
            f"Aşağıda {f_low} gelirse AL, yukarıda {f_high} gelirse SAT."
        )

    return {
        "action": action,
        "action_label": action_label,
        "plain_advice": advice,
        "last_candle": {
            "open": round(float(last["open"]), 6),
            "high": round(float(last["high"]), 6),
            "low": round(float(last["low"]), 6),
            "close": round(price, 6),
            "is_bullish": float(last["close"]) >= float(last["open"]),
        },
        "buy_plan": buy_plan,
        "sell_plan": sell_plan,
    }
