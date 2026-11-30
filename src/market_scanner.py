"""Veri çekme ve yatay piyasa (Range-Bound) tarama modülü.

Sorumluluklar:
    1. CCXT kullanarak seçilen borsadan (örn. Bybit) OHLCV mum verilerini çekmek
       ve kapanmamış canlı mumu (repaint / lookahead koruması için) dışarıda bırakmak.
    2. Wilder ADX (< 25), Bollinger Bantları genişliği ve ATR volatilite filtreleriyle
       piyasanın yatay (range-bound) olup olmadığını matematiksel olarak doğrulamak.
    3. Son kapanmış mumdan önceki N mumluk pencerede Range High (Direnç) ve
       Range Low (Destek) seviyelerini belirleyip `RangeContext` nesnesi üretmek.

Not (Fakeout Tespiti için Pencere Tasarımı):
    Range High / Range Low seviyeleri `df.iloc[-(range_lookback + 1) : -1]`
    aralığından (son kapanmış mum hariç önceki N mum) hesaplanır. Böylece son
    kapanmış mumun desteği/direnci hafifçe ihlal edip tekrar içeride kapanması
    (Liquidity Sweep / Fakeout) strateji motoru tarafından doğru tespit edilebilir.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from config import DEFAULT_FOREX_SYMBOL_MAP, ExchangeConfig, MarketScannerConfig
from src.models import RangeContext
from src.strategy import REQUIRED_OHLCV_COLUMNS, calculate_atr

logger = logging.getLogger(__name__)

YFINANCE_PERIOD_BY_TIMEFRAME: dict[str, str] = {
    "1m": "5d",
    "5m": "10d",
    "15m": "14d",
    "30m": "30d",
    "1h": "60d",
    "60m": "60d",
    "4h": "180d",
    "1d": "1y",
}


def resolve_yfinance_ticker(symbol: str) -> str:
    """Forex / Altın sembolünü (örn. XAU/USD, EUR/USD) Yahoo Finance ticker'ına çevirir."""
    upper = symbol.strip().upper()
    if upper in DEFAULT_FOREX_SYMBOL_MAP:
        return DEFAULT_FOREX_SYMBOL_MAP[upper]
    # Standart 6 harfli FX çifti (örn. AUD/USD -> AUDUSD=X)
    cleaned = upper.replace("/", "")
    if len(cleaned) == 6 and cleaned.isalpha():
        return f"{cleaned}=X"
    return symbol


def normalize_yfinance_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    """yfinance çıktısını (MultiIndex dahil) standart UTC OHLCV DataFrame'e dönüştürür."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(col[0]).strip().lower() for col in df.columns]
    else:
        df.columns = [str(col).strip().lower() for col in df.columns]

    df = df.reset_index()
    ts_col = None
    for candidate in ("datetime", "date", "timestamp", "index"):
        if candidate in df.columns:
            ts_col = candidate
            break
    if ts_col is None:
        ts_col = df.columns[0]

    df = df.rename(columns={ts_col: "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    if "volume" not in df.columns:
        df["volume"] = 0.0

    keep = ["timestamp", "open", "high", "low", "close", "volume"]
    df = df[keep].dropna(subset=["open", "high", "low", "close"])
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)

    df = (
        df.drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return df


def calculate_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder'ın üstel yumuşatma (RMA) yöntemine göre ADX hesaplar."""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0),
        index=df.index,
        dtype=float,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0),
        index=df.index,
        dtype=float,
    )

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    alpha = 1.0 / period
    smoothed_tr = tr.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
    smoothed_plus_dm = plus_dm.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
    smoothed_minus_dm = minus_dm.ewm(alpha=alpha, min_periods=period, adjust=False).mean()

    safe_tr = smoothed_tr.replace(0.0, np.nan)
    plus_di = 100.0 * (smoothed_plus_dm / safe_tr)
    minus_di = 100.0 * (smoothed_minus_dm / safe_tr)

    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = (100.0 * (plus_di - minus_di).abs() / di_sum).fillna(0.0)

    adx = dx.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
    return adx


def calculate_bollinger_width(
    close: pd.Series,
    period: int = 20,
    num_std: float = 2.0,
) -> pd.Series:
    """Normalize Bollinger Bant genişliğini hesaplar: (Upper - Lower) / Middle."""
    mid = close.rolling(window=period, min_periods=period).mean()
    std = close.rolling(window=period, min_periods=period).std(ddof=0)
    upper = mid + (num_std * std)
    lower = mid - (num_std * std)
    return (upper - lower) / mid.replace(0.0, np.nan)


class MarketScanner:
    """Forex / Altın (yfinance) ve CCXT uyumlu OHLCV veri sağlayıcı ve yatay piyasa tarayıcısı."""

    def __init__(
        self,
        exchange_config: ExchangeConfig,
        scanner_config: MarketScannerConfig,
        exchange: Optional[Any] = None,
        yf_downloader: Optional[Any] = None,
    ) -> None:
        self.exchange_config = exchange_config
        self.scanner_config = scanner_config
        self._exchange: Optional[Any] = exchange
        self._yf_downloader: Optional[Any] = yf_downloader

    def connect(self) -> Any:
        """CCXT borsa istemcisini başlatır (yalnızca provider='ccxt' kullanıldığında)."""
        if self._exchange is not None:
            return self._exchange

        try:
            import ccxt
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "CCXT kütüphanesi yüklü değil. Kurulum için: pip install -r requirements.txt"
            ) from exc

        exchange_id = self.exchange_config.exchange_id
        if not hasattr(ccxt, exchange_id):
            raise ValueError(f"Desteklenmeyen CCXT borsası: '{exchange_id}'")

        exchange_cls = getattr(ccxt, exchange_id)
        params: dict[str, Any] = {
            "enableRateLimit": True,
            "options": {"defaultType": self.exchange_config.market_type},
        }
        if self.exchange_config.api_key and self.exchange_config.api_secret:
            params["apiKey"] = self.exchange_config.api_key
            params["secret"] = self.exchange_config.api_secret

        exchange = exchange_cls(params)
        if self.exchange_config.sandbox and hasattr(exchange, "set_sandbox_mode"):
            try:
                exchange.set_sandbox_mode(True)
            except Exception as exc:  # pragma: no cover
                logger.warning("Sandbox modu etkinleştirilemedi (%s): %s", exchange_id, exc)

        self._exchange = exchange
        return self._exchange

    def fetch_closed_ohlcv(
        self,
        symbol: str,
        timeframe: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        """Seçilen parite için yalnızca kapanmış OHLCV mumlarını çeker.

        Repaint / lookahead önlemi olarak oluşmakta olan son canlı mum dışarıda bırakılır.
        """
        tf = timeframe or self.exchange_config.timeframe
        target_limit = limit or self.exchange_config.ohlcv_limit

        if self._exchange is not None or self.exchange_config.provider == "ccxt":
            return self._fetch_ccxt_closed_ohlcv(symbol, tf, target_limit)

        return self._fetch_yfinance_closed_ohlcv(symbol, tf, target_limit)

    def _fetch_yfinance_closed_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        target_limit: int,
    ) -> pd.DataFrame:
        ticker = resolve_yfinance_ticker(symbol)
        period = YFINANCE_PERIOD_BY_TIMEFRAME.get(timeframe, "14d")

        if self._yf_downloader is not None:
            raw_df = self._yf_downloader(ticker, period=period, interval=timeframe)
        else:
            try:
                import yfinance as yf
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "yfinance kütüphanesi yüklü değil. Kurulum için: pip install -r requirements.txt"
                ) from exc

            raw_df = yf.download(
                tickers=ticker,
                period=period,
                interval=timeframe,
                progress=False,
                auto_adjust=False,
                threads=False,
            )

        df = normalize_yfinance_frame(raw_df)
        if len(df) < 2:
            raise ValueError(f"{symbol} ({ticker}, {timeframe}) için yeterli Forex/Altın verisi alınamadı.")

        # Oluşmakta olan son canlı mumu dışarıda bırak (yalnızca kapanmış mumlar)
        return df.iloc[:-1].tail(target_limit).reset_index(drop=True)

    def _fetch_ccxt_closed_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        target_limit: int,
    ) -> pd.DataFrame:
        exchange = self.connect()
        raw_ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=target_limit + 1)
        if not raw_ohlcv or len(raw_ohlcv) < 2:
            raise ValueError(f"{symbol} ({timeframe}) için yeterli OHLCV verisi alınamadı.")

        df = pd.DataFrame(
            raw_ohlcv,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = df[col].astype(float)

        df = (
            df.drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        return df.iloc[:-1].tail(target_limit).reset_index(drop=True)

    def detect_range(
        self,
        symbol: str,
        df: pd.DataFrame,
        timeframe: Optional[str] = None,
        htf_df: Optional[pd.DataFrame] = None,
    ) -> RangeContext:
        """ADX, Bollinger genişliği, ATR, temas sayısı ve MTF filtresi ile bant tespiti yapar."""
        self._validate_dataframe(df)
        tf = timeframe or self.exchange_config.timeframe
        cfg = self.scanner_config

        min_required = max(cfg.range_lookback + 1, cfg.adx_period * 2, cfg.bb_period, cfg.atr_period) + 1
        if len(df) < min_required:
            return RangeContext(
                symbol=symbol,
                timeframe=tf,
                range_high=0.0,
                range_low=0.0,
                adx=float("nan"),
                bb_width=float("nan"),
                atr=float("nan"),
                is_range_bound=False,
                rejection_reason=f"Yetersiz mum sayısı ({len(df)} < {min_required}).",
            )

        adx_series = calculate_adx(df, period=cfg.adx_period)
        bb_width_series = calculate_bollinger_width(
            df["close"],
            period=cfg.bb_period,
            num_std=cfg.bb_std,
        )
        atr_series = calculate_atr(df, period=cfg.atr_period)

        curr_adx = float(adx_series.iloc[-1])
        curr_bb_width = float(bb_width_series.iloc[-1])
        curr_atr = float(atr_series.iloc[-1])
        curr_close = float(df["close"].iloc[-1])

        # Son kapanmış mumdan önceki N mumluk pencere -> Range High & Range Low
        lookback_window = df.iloc[-(cfg.range_lookback + 1) : -1]
        range_high = float(lookback_window["high"].max())
        range_low = float(lookback_window["low"].min())

        if (
            np.isnan(curr_adx)
            or np.isnan(curr_bb_width)
            or np.isnan(curr_atr)
            or curr_close <= 0
            or range_low <= 0
            or range_high <= range_low
        ):
            return RangeContext(
                symbol=symbol,
                timeframe=tf,
                range_high=range_high,
                range_low=range_low,
                adx=curr_adx,
                bb_width=curr_bb_width,
                atr=curr_atr,
                is_range_bound=False,
                rejection_reason="Geçersiz indikatör veya fiyat verisi.",
            )

        atr_pct = curr_atr / curr_close
        range_height_pct = (range_high - range_low) / range_low
        support_touches, resistance_touches = self.count_boundary_touches(
            lookback_window,
            range_low=range_low,
            range_high=range_high,
            touch_zone_pct=cfg.touch_zone_pct,
        )

        htf_adx_val: Optional[float] = None
        if cfg.enable_mtf_filter and htf_df is not None and len(htf_df) >= cfg.adx_period * 2 + 1:
            self._validate_dataframe(htf_df)
            raw_htf_adx = float(calculate_adx(htf_df, period=cfg.adx_period).iloc[-1])
            if not np.isnan(raw_htf_adx):
                htf_adx_val = round(raw_htf_adx, 2)

        rejection_reasons: list[str] = []
        if curr_adx >= cfg.adx_max_threshold:
            rejection_reasons.append(
                f"Trend güçlü: ADX={curr_adx:.2f} >= {cfg.adx_max_threshold:.1f}"
            )
        if curr_bb_width > cfg.bb_width_max:
            rejection_reasons.append(
                f"Bollinger genişliği yüksek: {curr_bb_width:.4f} > {cfg.bb_width_max:.4f}"
            )
        if atr_pct > cfg.atr_max_pct:
            rejection_reasons.append(
                f"ATR volatilitesi yüksek: %{atr_pct * 100:.2f} > %{cfg.atr_max_pct * 100:.2f}"
            )
        if range_height_pct < cfg.min_range_height_pct:
            rejection_reasons.append(
                f"Bant aşırı dar: %{range_height_pct * 100:.2f} < %{cfg.min_range_height_pct * 100:.2f}"
            )
        if support_touches < cfg.min_boundary_touches or resistance_touches < cfg.min_boundary_touches:
            rejection_reasons.append(
                f"Bant teması yetersiz: Destek={support_touches}, Direnç={resistance_touches} "
                f"(min {cfg.min_boundary_touches})"
            )
        if htf_adx_val is not None and htf_adx_val >= cfg.htf_adx_max_threshold:
            rejection_reasons.append(
                f"Üst zaman dilimi ({cfg.htf_timeframe}) trendi güçlü: "
                f"HTF ADX={htf_adx_val:.2f} >= {cfg.htf_adx_max_threshold:.1f}"
            )

        is_range_bound = len(rejection_reasons) == 0
        return RangeContext(
            symbol=symbol,
            timeframe=tf,
            range_high=range_high,
            range_low=range_low,
            adx=round(curr_adx, 2),
            bb_width=round(curr_bb_width, 5),
            atr=curr_atr,
            is_range_bound=is_range_bound,
            rejection_reason=" | ".join(rejection_reasons) if rejection_reasons else None,
            support_touches=support_touches,
            resistance_touches=resistance_touches,
            htf_adx=htf_adx_val,
        )

    @staticmethod
    def count_boundary_touches(
        window_df: pd.DataFrame,
        range_low: float,
        range_high: float,
        touch_zone_pct: float = 0.12,
    ) -> tuple[int, int]:
        """Destek ve direnç zonlarına yapılan ayrı (ardışık olmayan) temas kümelerini sayar."""
        height = range_high - range_low
        if height <= 0:
            return 0, 0

        zone = height * touch_zone_pct
        sup_mask = window_df["low"] <= (range_low + zone)
        res_mask = window_df["high"] >= (range_high - zone)

        # Ardışık temasları tek bir test kümesi say (False -> True geçiş sayısı)
        sup_touches = int((sup_mask & ~sup_mask.shift(1, fill_value=False)).sum())
        res_touches = int((res_mask & ~res_mask.shift(1, fill_value=False)).sum())
        return sup_touches, res_touches

    def scan_symbols(
        self,
        symbols: Optional[Sequence[str]] = None,
    ) -> list[tuple[str, pd.DataFrame, RangeContext]]:
        """Tanımlı tüm pariteleri tarar ve (symbol, closed_df, range_ctx) listesi döndürür."""
        target_symbols = symbols or self.exchange_config.symbols
        results: list[tuple[str, pd.DataFrame, RangeContext]] = []
        fetch_htf = (
            self.scanner_config.enable_mtf_filter
            and self.scanner_config.htf_timeframe != self.exchange_config.timeframe
        )

        for symbol in target_symbols:
            try:
                closed_df = self.fetch_closed_ohlcv(symbol)
                htf_df: Optional[pd.DataFrame] = None
                if fetch_htf:
                    try:
                        htf_df = self.fetch_closed_ohlcv(
                            symbol,
                            timeframe=self.scanner_config.htf_timeframe,
                            limit=max(60, self.scanner_config.adx_period * 4),
                        )
                    except Exception as htf_exc:
                        logger.warning("Üst zaman dilimi verisi alınamadı (%s): %s", symbol, htf_exc)

                range_ctx = self.detect_range(symbol, closed_df, htf_df=htf_df)
                results.append((symbol, closed_df, range_ctx))
            except Exception as exc:
                logger.error("Parite tarama hatası (%s): %s", symbol, exc)

        return results

    @staticmethod
    def _validate_dataframe(df: pd.DataFrame) -> None:
        missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"OHLCV DataFrame eksik sütunlar içeriyor: {missing}")
