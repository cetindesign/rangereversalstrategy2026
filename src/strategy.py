"""Range Reversal (Yatay Bant Dönüşü) strateji ve sinyal motoru.

Bu modül duygusal kararları tamamen dışlar ve yalnızca aşağıdaki matematiksel
koşullar birlikte sağlandığında `TradeSignal` üretir:

1. Piyasa yatay (range-bound) olarak doğrulanmış olmalıdır (`RangeContext`).
2. Kapanış fiyatı kesinlikle "No-Trade Zone" (bant orta bölgesi) dışında olmalıdır.
3. Fiyat destek/direnç sınırına temas etmeli (Boundary Bounce) veya sınırı
   hafifçe ihlal edip tekrar bant içinde kapanmalıdır (Liquidity Sweep / Fakeout).
4. Dönüş onayı (Confirmation) için:
   - Ters yönlü fiyat hareketi (Pin Bar veya Engulfing mum formasyonu)
   - RSI aşırı alım/satım dönüşü veya düzenli RSI uyumsuzluğu (Divergence)
   birlikte doğrulanmalıdır.

Not (Repaint / Lookahead Koruması):
    `evaluate()` metoduna gönderilen OHLCV DataFrame'inin yalnızca **kapanmış**
    mumlardan oluşması gerekir; oluşmakta olan canlı mum dışarıda bırakılmalıdır.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from config import StrategyConfig
from src.models import (
    CandlePattern,
    RangeContext,
    RsiConfirmation,
    SetupType,
    SignalDirection,
    TradeSignal,
)

REQUIRED_OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder'ın üstel yumuşatma (RMA) yöntemine göre RSI hesaplar."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    # avg_loss == 0 ve avg_gain > 0 ise RSI = 100, ikisi de 0 ise RSI = 50
    rsi = rsi.where(avg_loss != 0.0, np.where(avg_gain > 0.0, 100.0, 50.0))
    return rsi


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder'ın yöntemine göre Average True Range (ATR) hesaplar."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


class RangeReversalStrategy:
    """Kural tabanlı Range Reversal sinyal motoru."""

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config

    def evaluate(
        self,
        df: pd.DataFrame,
        range_ctx: RangeContext,
    ) -> Optional[TradeSignal]:
        """Kapanmış OHLCV verisi ve RangeContext üzerinde sinyal taraması yapar.

        Args:
            df: En az `rsi_period + divergence_lookback` adet kapanmış mum içeren
                ve `open, high, low, close, volume` sütunlarına sahip DataFrame.
            range_ctx: `MarketScanner` tarafından hesaplanan yatay bant bilgisi.

        Returns:
            Tüm kurallar sağlanırsa `TradeSignal`, aksi halde `None`.
        """
        if not range_ctx.is_range_bound or range_ctx.range_height <= 0:
            return None

        self._validate_dataframe(df)

        min_bars = max(self.config.rsi_period, self.config.divergence_lookback) + 3
        if len(df) < min_bars:
            return None

        work_df = df.copy()
        rsi_series = calculate_rsi(work_df["close"], period=self.config.rsi_period)
        atr_series = calculate_atr(work_df, period=self.config.rsi_period)

        curr = work_df.iloc[-1]
        prev = work_df.iloc[-2]
        curr_rsi = float(rsi_series.iloc[-1])
        curr_atr = float(atr_series.iloc[-1]) if not np.isnan(atr_series.iloc[-1]) else range_ctx.atr

        if np.isnan(curr_rsi) or curr_atr <= 0:
            return None

        # 1. KATI KURAL: No-Trade Zone kontrolü (bant ortasında kesinlikle işlem yok)
        pos_ratio = range_ctx.position_ratio(float(curr["close"]))
        if self.is_in_no_trade_zone(pos_ratio):
            return None

        # 2. Destek / Direnç teması veya Liquidity Sweep (Fakeout) tespiti
        boundary_event = self._detect_boundary_event(
            candle=curr,
            range_ctx=range_ctx,
            atr=curr_atr,
        )
        if boundary_event is None:
            return None

        direction, setup_type, invalidation_price = boundary_event

        # 2.5. Hacim Onayı (Altın/Gümüş vadeli gibi gerçek hacim verisi varsa uygula;
        # spot FX beslemelerinde hacim=0 geldiği için sahte ret üretmez)
        prior_vol_window = work_df["volume"].iloc[:-1].tail(self.config.volume_ma_period)
        avg_volume = float(prior_vol_window.mean()) if len(prior_vol_window) > 0 else 0.0
        curr_volume = float(curr["volume"])
        has_volume_feed = avg_volume > 0.0
        volume_ratio = (curr_volume / avg_volume) if has_volume_feed else 1.0

        if (
            has_volume_feed
            and setup_type == SetupType.LIQUIDITY_SWEEP_FAKEOUT
            and self.config.require_fakeout_volume_spike
            and volume_ratio < self.config.fakeout_min_volume_ratio
        ):
            return None

        # 3. Ters yönlü fiyat hareketi (Pin Bar / Engulfing) onayı
        candle_pattern = self._detect_candle_pattern(
            prev_candle=prev,
            curr_candle=curr,
            direction=direction,
            atr=curr_atr,
        )

        # 4. RSI aşırı bölge dönüşü veya uyumsuzluk (Divergence) onayı
        rsi_confirmation = self._detect_rsi_confirmation(
            df=work_df,
            rsi_series=rsi_series,
            direction=direction,
        )

        # 5. Confluence (Çoklu Onay) Kapısı
        has_price_action = candle_pattern != CandlePattern.NONE
        has_rsi = rsi_confirmation != RsiConfirmation.NONE

        if self.config.require_confluence:
            if not (has_price_action and has_rsi):
                return None
        elif not (has_price_action or has_rsi):
            return None

        # 6. Hedef seviyeler ve sinyal nesnesinin inşası
        entry_price = float(curr["close"])
        suggested_tp_mid = range_ctx.range_mid
        suggested_tp_opposite = (
            range_ctx.range_high
            if direction == SignalDirection.LONG
            else range_ctx.range_low
        )

        signal_ts = self._extract_timestamp(work_df)
        notes = (
            f"Kurulum: {setup_type.value}",
            f"Formasyon: {candle_pattern.value}",
            f"RSI Onayı: {rsi_confirmation.value} (RSI={curr_rsi:.2f})",
            f"Hacim: {volume_ratio:.2f}x ort.",
            f"Bant Konumu: %{pos_ratio * 100:.1f}",
        )

        return TradeSignal(
            symbol=range_ctx.symbol,
            timeframe=range_ctx.timeframe,
            timestamp=signal_ts,
            direction=direction,
            setup_type=setup_type,
            entry_price=entry_price,
            invalidation_price=invalidation_price,
            suggested_tp_mid=suggested_tp_mid,
            suggested_tp_opposite=suggested_tp_opposite,
            candle_pattern=candle_pattern,
            rsi_confirmation=rsi_confirmation,
            rsi_value=round(curr_rsi, 2),
            atr_value=curr_atr,
            range_position_ratio=round(pos_ratio, 4),
            range_context=range_ctx,
            volume_ratio=round(volume_ratio, 2),
            notes=notes,
        )

    def is_in_no_trade_zone(self, range_position_ratio: float) -> bool:
        """Fiyat bant ortasındaki yasak bölgedeyse (No-Trade Zone) True döner."""
        return (
            self.config.no_trade_zone_lower
            <= range_position_ratio
            <= self.config.no_trade_zone_upper
        )

    def _detect_boundary_event(
        self,
        candle: pd.Series,
        range_ctx: RangeContext,
        atr: float,
    ) -> Optional[Tuple[SignalDirection, SetupType, float]]:
        """Destek/Direnç etkileşimini (Bounce veya Fakeout) tespit eder."""
        high = float(candle["high"])
        low = float(candle["low"])
        close = float(candle["close"])

        zone_width = range_ctx.range_height * self.config.boundary_zone_pct
        max_sweep_depth = atr * self.config.max_fakeout_atr_mult

        # --- LONG ADAYI (Destek / Range Low Bölgesi) ---
        # Durum A: Liquidity Sweep / Fakeout (destek altına fitil atıp içeride kapanış)
        if low < range_ctx.range_low < close:
            sweep_depth = range_ctx.range_low - low
            if sweep_depth <= max_sweep_depth:
                return (
                    SignalDirection.LONG,
                    SetupType.LIQUIDITY_SWEEP_FAKEOUT,
                    low,
                )
            return None  # Aşırı derin ihlal -> gerçek aşağı kırılım riski

        # Durum B: Boundary Bounce (destek zonuna temas ve içeride kapanış)
        if range_ctx.range_low <= low <= (range_ctx.range_low + zone_width) and close >= range_ctx.range_low:
            return (
                SignalDirection.LONG,
                SetupType.BOUNDARY_BOUNCE,
                min(low, range_ctx.range_low),
            )

        # --- SHORT ADAYI (Direnç / Range High Bölgesi) ---
        # Durum A: Liquidity Sweep / Fakeout (direnç üstüne fitil atıp içeride kapanış)
        if high > range_ctx.range_high > close:
            sweep_depth = high - range_ctx.range_high
            if sweep_depth <= max_sweep_depth:
                return (
                    SignalDirection.SHORT,
                    SetupType.LIQUIDITY_SWEEP_FAKEOUT,
                    high,
                )
            return None  # Aşırı derin ihlal -> gerçek yukarı kırılım riski

        # Durum B: Boundary Bounce (direnç zonuna temas ve içeride kapanış)
        if (range_ctx.range_high - zone_width) <= high <= range_ctx.range_high and close <= range_ctx.range_high:
            return (
                SignalDirection.SHORT,
                SetupType.BOUNDARY_BOUNCE,
                max(high, range_ctx.range_high),
            )

        return None

    def _detect_candle_pattern(
        self,
        prev_candle: pd.Series,
        curr_candle: pd.Series,
        direction: SignalDirection,
        atr: float,
    ) -> CandlePattern:
        """Ters yönlü Pin Bar veya Engulfing mum formasyonunu doğrular."""
        c_open = float(curr_candle["open"])
        c_high = float(curr_candle["high"])
        c_low = float(curr_candle["low"])
        c_close = float(curr_candle["close"])

        candle_range = c_high - c_low
        if candle_range <= 0 or candle_range < (atr * self.config.min_candle_range_atr_ratio):
            return CandlePattern.NONE

        body = abs(c_close - c_open)
        effective_body = max(body, candle_range * 0.05)  # Doji sıfıra bölünme koruması
        upper_wick = c_high - max(c_open, c_close)
        lower_wick = min(c_open, c_close) - c_low

        p_open = float(prev_candle["open"])
        p_close = float(prev_candle["close"])

        if direction == SignalDirection.LONG:
            # 1. Bullish Engulfing: Önceki mum kırmızı, güncel mum yeşil ve önceki gövdeyi yutar
            is_bullish_engulfing = (
                p_close < p_open
                and c_close > c_open
                and c_open <= p_close
                and c_close >= p_open
                and body > abs(p_close - p_open)
            )
            if is_bullish_engulfing:
                return CandlePattern.BULLISH_ENGULFING

            # 2. Bullish Pin Bar: Uzun alt reddetme fitili, küçük üst fitil, üst yarıda kapanış
            is_bullish_pin = (
                lower_wick >= effective_body * self.config.pin_bar_wick_to_body_ratio
                and upper_wick <= lower_wick * self.config.pin_bar_max_opposite_wick_ratio
                and c_close >= c_low + (candle_range * 0.60)
            )
            if is_bullish_pin:
                return CandlePattern.BULLISH_PIN_BAR

        elif direction == SignalDirection.SHORT:
            # 1. Bearish Engulfing: Önceki mum yeşil, güncel mum kırmızı ve önceki gövdeyi yutar
            is_bearish_engulfing = (
                p_close > p_open
                and c_close < c_open
                and c_open >= p_close
                and c_close <= p_open
                and body > abs(p_close - p_open)
            )
            if is_bearish_engulfing:
                return CandlePattern.BEARISH_ENGULFING

            # 2. Bearish Pin Bar: Uzun üst reddetme fitili, küçük alt fitil, alt yarıda kapanış
            is_bearish_pin = (
                upper_wick >= effective_body * self.config.pin_bar_wick_to_body_ratio
                and lower_wick <= upper_wick * self.config.pin_bar_max_opposite_wick_ratio
                and c_close <= c_high - (candle_range * 0.60)
            )
            if is_bearish_pin:
                return CandlePattern.BEARISH_PIN_BAR

        return CandlePattern.NONE

    def _detect_rsi_confirmation(
        self,
        df: pd.DataFrame,
        rsi_series: pd.Series,
        direction: SignalDirection,
    ) -> RsiConfirmation:
        """RSI uyumsuzluğu (Divergence) veya aşırı alım/satım dönüşünü kontrol eder."""
        curr_rsi = float(rsi_series.iloc[-1])
        prev_rsi = float(rsi_series.iloc[-2])

        lookback = self.config.divergence_lookback
        window_df = df.iloc[-(lookback + 1) : -1]
        window_rsi = rsi_series.iloc[-(lookback + 1) : -1]

        if direction == SignalDirection.LONG:
            # Öncelik 1: Regular Bullish Divergence (fiyat daha düşük dip, RSI daha yüksek dip)
            prior_low_idx = window_df["low"].idxmin()
            prior_low_price = float(window_df.loc[prior_low_idx, "low"])
            prior_low_rsi = float(window_rsi.loc[prior_low_idx])
            curr_low_price = float(df.iloc[-1]["low"])

            if (
                not np.isnan(prior_low_rsi)
                and curr_low_price < prior_low_price
                and curr_rsi > prior_low_rsi
                and prior_low_rsi <= (self.config.rsi_oversold + 10.0)
            ):
                return RsiConfirmation.BULLISH_DIVERGENCE

            # Öncelik 2: Aşırı satım bölgesinden yukarı dönüş
            if prev_rsi <= self.config.rsi_oversold and curr_rsi > prev_rsi:
                return RsiConfirmation.OVERSOLD_REVERSAL

        elif direction == SignalDirection.SHORT:
            # Öncelik 1: Regular Bearish Divergence (fiyat daha yüksek tepe, RSI daha düşük tepe)
            prior_high_idx = window_df["high"].idxmax()
            prior_high_price = float(window_df.loc[prior_high_idx, "high"])
            prior_high_rsi = float(window_rsi.loc[prior_high_idx])
            curr_high_price = float(df.iloc[-1]["high"])

            if (
                not np.isnan(prior_high_rsi)
                and curr_high_price > prior_high_price
                and curr_rsi < prior_high_rsi
                and prior_high_rsi >= (self.config.rsi_overbought - 10.0)
            ):
                return RsiConfirmation.BEARISH_DIVERGENCE

            # Öncelik 2: Aşırı alım bölgesinden aşağı dönüş
            if prev_rsi >= self.config.rsi_overbought and curr_rsi < prev_rsi:
                return RsiConfirmation.OVERBOUGHT_REVERSAL

        return RsiConfirmation.NONE

    @staticmethod
    def _validate_dataframe(df: pd.DataFrame) -> None:
        missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"OHLCV DataFrame eksik sütunlar içeriyor: {missing}")

    @staticmethod
    def _extract_timestamp(df: pd.DataFrame) -> datetime:
        if "timestamp" in df.columns:
            ts_val = df.iloc[-1]["timestamp"]
            if isinstance(ts_val, pd.Timestamp):
                return ts_val.to_pydatetime()
            if isinstance(ts_val, datetime):
                return ts_val
        if isinstance(df.index, pd.DatetimeIndex):
            return df.index[-1].to_pydatetime()
        return datetime.now(timezone.utc)
