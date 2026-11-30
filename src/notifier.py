"""Konsol ve Telegram sinyal bildirim modülü.

Tespit edilen her onaylı kurulumu (giriş, Stop-Loss, Take-Profit, R:R oranı,
pozisyon büyüklüğü ve metin tabanlı bant grafik özeti) konsol ve/veya
Telegram Bot API üzerinden operatöre iletir.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from config import NotificationConfig
from src.executor import ClosedTrade
from src.models import RiskPlan

logger = logging.getLogger(__name__)


class Notifier:
    """Konsol ve Telegram Bot bildirim dağıtıcısı."""

    TELEGRAM_API_BASE = "https://api.telegram.org"

    def __init__(
        self,
        config: NotificationConfig,
        http_session: Optional[Any] = None,
    ) -> None:
        self.config = config
        self._http_session = http_session

    @staticmethod
    def build_range_chart_summary(plan: RiskPlan, width: int = 24) -> str:
        """Fiyatın yatay bant içindeki konumunu görselleştiren metin grafik özeti."""
        sig = plan.signal
        ctx = sig.range_context
        ratio = max(0.0, min(1.0, sig.range_position_ratio))
        marker_idx = int(round(ratio * (width - 1)))

        bar = []
        for i in range(width):
            pos = i / max(1, width - 1)
            if i == marker_idx:
                bar.append("●")
            elif 0.25 <= pos <= 0.75:
                bar.append("░")  # No-Trade Zone orta bölgesi
            else:
                bar.append("─")

        return (
            f"Destek {ctx.range_low:.4f} [{''.join(bar)}] {ctx.range_high:.4f} Direnç\n"
            f"   (● = Giriş %{ratio * 100:.1f} | ░ = No-Trade Zone | ADX={ctx.adx:.1f})"
        )

    def format_trade_alert(self, plan: RiskPlan) -> str:
        """Onaylı işlem planını okunabilir konsol / Telegram mesajına dönüştürür."""
        sig = plan.signal
        icon = "🟢" if sig.direction.value == "LONG" else "🔴"
        chart = self.build_range_chart_summary(plan)
        partial_line = (
            f"Kısmi TP  : {plan.partial_tp_price:.4f} (%{plan.partial_tp_ratio * 100:.0f} + Breakeven)\n"
            if plan.partial_tp_price is not None
            else ""
        )
        return (
            f"{icon} RANGE REVERSAL SİNYALİ | {sig.direction.value} {sig.symbol} ({sig.timeframe})\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"Kurulum   : {sig.setup_type.value} | Hacim: {sig.volume_ratio:.2f}x\n"
            f"Formasyon : {sig.candle_pattern.value}\n"
            f"RSI Onayı : {sig.rsi_confirmation.value} (RSI={sig.rsi_value:.2f})\n"
            f"Giriş     : {sig.entry_price:.4f}\n"
            f"Stop-Loss : {plan.stop_loss:.4f}\n"
            f"{partial_line}"
            f"Take-Prof : {plan.take_profit:.4f}\n"
            f"R:R Oranı : 1:{plan.risk_reward_ratio:.2f}\n"
            f"Risk/Lot  : {plan.risk_amount_usdt:.2f} USDT | Miktar: {plan.position_size_qty:.6f}\n"
            f"Hacim     : {plan.notional_value_usdt:.2f} USDT\n"
            f"Grafik    :\n{chart}"
        )

    def format_closed_trade_alert(
        self,
        trade: ClosedTrade,
        current_balance_usdt: float,
        daily_pnl_usdt: float,
    ) -> str:
        """Kapanan sanal işlem bildirim mesajını oluşturur."""
        icon = "✅" if trade.net_pnl_usdt > 0 else "🛑"
        return (
            f"{icon} İŞLEM KAPANDI | {trade.direction.value} {trade.symbol} ({trade.exit_reason})\n"
            f"Giriş: {trade.entry_price:.4f} -> Çıkış: {trade.exit_price:.4f}\n"
            f"Net PnL : {trade.net_pnl_usdt:+.2f} USDT (Komisyon: {trade.fees_usdt:.2f} USDT)\n"
            f"Kasa    : {current_balance_usdt:.2f} USDT | Günlük PnL: {daily_pnl_usdt:+.2f} USDT"
        )

    def format_circuit_breaker_alert(self, reason: str, daily_pnl_usdt: float) -> str:
        """Devre kesici tetiklendiğinde acil bildirim mesajı oluşturur."""
        return (
            f"⛔ DEVRE KESİCİ TETİKLENDİ\n"
            f"Neden      : {reason}\n"
            f"Günlük PnL : {daily_pnl_usdt:+.2f} USDT\n"
            f"Durum      : Bugün için yeni işlem açımı durduruldu."
        )

    def render_setup_chart(
        self,
        df: Any,
        plan: RiskPlan,
        output_path: Any,
        bars: int = 60,
    ) -> Optional[str]:
        """mplfinance mevcutsa destek/direnç, SL ve TP çizgili PNG mum grafiği üretir.

        mplfinance/matplotlib yüklü değilse sessizce None döner (metin bildirimi devam eder).
        """
        try:
            import matplotlib

            matplotlib.use("Agg")
            import mplfinance as mpf
            import pandas as pd
        except ImportError:
            return None

        try:
            plot_df = df.tail(bars).copy()
            if "timestamp" in plot_df.columns:
                plot_df["timestamp"] = pd.to_datetime(plot_df["timestamp"], utc=True)
                plot_df = plot_df.set_index("timestamp")
            elif not isinstance(plot_df.index, pd.DatetimeIndex):
                return None

            sig = plan.signal
            ctx = sig.range_context
            hlines = dict(
                hlines=[ctx.range_high, ctx.range_low, sig.entry_price, plan.stop_loss, plan.take_profit],
                colors=["#f59e0b", "#f59e0b", "#3b82f6", "#ef4444", "#22c55e"],
                linestyle=["-", "-", ":", "--", "--"],
                linewidths=[1.2, 1.2, 1.0, 1.4, 1.4],
            )
            title = (
                f"{sig.symbol} ({sig.timeframe}) | {sig.direction.value} "
                f"| {sig.setup_type.value} | R:R 1:{plan.risk_reward_ratio:.2f}"
            )
            mpf.plot(
                plot_df[["open", "high", "low", "close", "volume"]],
                type="candle",
                style="charles",
                title=title,
                hlines=hlines,
                volume=True,
                savefig=str(output_path),
            )
            return str(output_path)
        except Exception as exc:
            logger.warning("Grafik PNG oluşturulamadı, metin bildirimine düşülüyor: %s", exc)
            return None

    def send_text(self, message: str) -> bool:
        """Metin mesajını aktif bildirim kanallarına (Konsol / Telegram) gönderir."""
        sent = True
        if self.config.enable_console:
            print(message)
        if self.config.enable_telegram:
            sent = self._send_telegram(message)
        return sent

    def notify(self, plan: RiskPlan, df: Optional[Any] = None, chart_path: Optional[Any] = None) -> bool:
        """Onaylı RiskPlan için kurulum bildirimini (opsiyonel PNG grafikle) gönderir."""
        message = self.format_trade_alert(plan)
        if self.config.enable_console:
            print(message)

        if not self.config.enable_telegram:
            return True

        if df is not None and chart_path is not None:
            rendered = self.render_setup_chart(df=df, plan=plan, output_path=chart_path)
            if rendered is not None and self._send_telegram_photo(rendered, caption=message):
                return True

        return self._send_telegram(message)

    def notify_closed_trade(
        self,
        trade: ClosedTrade,
        current_balance_usdt: float,
        daily_pnl_usdt: float,
    ) -> bool:
        """Kapanan işlem bildirimini gönderir."""
        return self.send_text(
            self.format_closed_trade_alert(trade, current_balance_usdt, daily_pnl_usdt)
        )

    def notify_circuit_breaker(self, reason: str, daily_pnl_usdt: float) -> bool:
        """Devre kesici bildirimini gönderir."""
        return self.send_text(self.format_circuit_breaker_alert(reason, daily_pnl_usdt))

    def _send_telegram(self, text: str) -> bool:
        url = f"{self.TELEGRAM_API_BASE}/bot{self.config.telegram_bot_token}/sendMessage"
        payload = {
            "chat_id": self.config.telegram_chat_id,
            "text": text,
            "disable_web_page_preview": True,
        }
        try:
            client = self._get_http_client()
            response = client.post(url, json=payload, timeout=10)
            if getattr(response, "status_code", 200) >= 400:
                logger.error(
                    "Telegram gönderimi başarısız (HTTP %s): %s",
                    response.status_code,
                    getattr(response, "text", ""),
                )
                return False
            return True
        except Exception as exc:
            logger.error("Telegram gönderim hatası: %s", exc)
            return False

    def _send_telegram_photo(self, image_path: str, caption: str) -> bool:
        url = f"{self.TELEGRAM_API_BASE}/bot{self.config.telegram_bot_token}/sendPhoto"
        data = {
            "chat_id": self.config.telegram_chat_id,
            "caption": caption[:1024],  # Telegram photo caption karakter limiti
        }
        try:
            client = self._get_http_client()
            with open(image_path, "rb") as photo_file:
                response = client.post(
                    url,
                    data=data,
                    files={"photo": photo_file},
                    timeout=15,
                )
            if getattr(response, "status_code", 200) >= 400:
                logger.error(
                    "Telegram grafik gönderimi başarısız (HTTP %s): %s",
                    response.status_code,
                    getattr(response, "text", ""),
                )
                return False
            return True
        except Exception as exc:
            logger.error("Telegram grafik gönderim hatası: %s", exc)
            return False

    def _get_http_client(self) -> Any:
        if self._http_session is not None:
            return self._http_session
        import requests

        return requests
