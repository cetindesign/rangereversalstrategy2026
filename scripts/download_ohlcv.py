"""Geçmiş OHLCV mum verilerini CCXT üzerinden indirip CSV'ye kaydeden yardımcı araç.

Kullanım:
    python3 scripts/download_ohlcv.py --symbol BTC/USDT:USDT --timeframe 15m --days 30
    python3 main.py --backtest data/btc_usdt_15m.csv --symbol BTC/USDT:USDT
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

# Proje kök dizinini import yoluna ekle (doğrudan script çalıştırması için)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import load_config

logger = logging.getLogger("range_reversal.downloader")

TIMEFRAME_SECONDS: dict[str, int] = {
    "1m": 60,
    "3m": 180,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "6h": 21600,
    "12h": 43200,
    "1d": 86400,
}


def timeframe_to_ms(timeframe: str) -> int:
    """Zaman dilimi metnini (örn. '15m') milisaniye cinsine çevirir."""
    if timeframe not in TIMEFRAME_SECONDS:
        raise ValueError(
            f"Desteklenmeyen zaman dilimi: '{timeframe}'. "
            f"Desteklenenler: {sorted(TIMEFRAME_SECONDS)}"
        )
    return TIMEFRAME_SECONDS[timeframe] * 1000


def sanitize_filename(symbol: str, timeframe: str) -> str:
    """Parite ve zaman diliminden güvenli CSV dosya adı üretir."""
    clean_symbol = (
        symbol.lower()
        .replace(":usdt", "")
        .replace("/", "_")
        .replace(":", "_")
    )
    return f"{clean_symbol}_{timeframe}.csv"


def download_historical_ohlcv(
    exchange: Any,
    symbol: str,
    timeframe: str,
    days: int = 30,
    batch_size: int = 200,
    now: Optional[datetime] = None,
    sleep_seconds: float = 0.0,
) -> pd.DataFrame:
    """Belirtilen gün sayısı boyunca sayfalamalı (paginated) OHLCV verisi indirir.

    Oluşmakta olan en son canlı mumu dışarıda bırakarak yalnızca kapanmış mumları döndürür.
    """
    if days < 1:
        raise ValueError("days en az 1 olmalıdır.")

    tf_ms = timeframe_to_ms(timeframe)
    end_dt = now or datetime.now(timezone.utc)
    if end_dt.tzinfo is None:
        end_dt = end_dt.replace(tzinfo=timezone.utc)
    start_dt = end_dt - timedelta(days=days)

    since_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)

    collected: list[list[float]] = []
    max_iterations = max(10, int((end_ms - since_ms) / (tf_ms * max(1, batch_size))) + 10)

    for _ in range(max_iterations):
        if since_ms >= end_ms:
            break

        batch = exchange.fetch_ohlcv(
            symbol,
            timeframe=timeframe,
            since=since_ms,
            limit=batch_size,
        )
        if not batch:
            break

        collected.extend(batch)
        last_ts = int(batch[-1][0])
        next_since = last_ts + tf_ms
        if next_since <= since_ms:
            break
        since_ms = next_since

        if len(batch) < batch_size:
            break
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    if len(collected) < 2:
        raise ValueError(f"{symbol} ({timeframe}) için yeterli tarihsel mum indirilemedi.")

    df = pd.DataFrame(
        collected,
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
    # Oluşmakta olan son mumu hariç tut
    return df.iloc[:-1].reset_index(drop=True)


def create_ccxt_exchange(exchange_id: str, market_type: str = "swap") -> Any:
    """Halk açık OHLCV verisi çekmek için CCXT borsa istemcisi oluşturur."""
    try:
        import ccxt
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "CCXT yüklü değil. Kurulum için: pip install -r requirements.txt"
        ) from exc

    if not hasattr(ccxt, exchange_id):
        raise ValueError(f"Desteklenmeyen CCXT borsası: '{exchange_id}'")

    cls = getattr(ccxt, exchange_id)
    return cls(
        {
            "enableRateLimit": True,
            "options": {"defaultType": market_type},
        }
    )


def download_yfinance_ohlcv(symbol: str, timeframe: str, days: int = 30) -> pd.DataFrame:
    """Yahoo Finance üzerinden Forex / Altın geçmiş OHLCV mumlarını indirir."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "yfinance yüklü değil. Kurulum için: pip install -r requirements.txt"
        ) from exc

    from src.market_scanner import normalize_yfinance_frame, resolve_yfinance_ticker

    ticker = resolve_yfinance_ticker(symbol)
    max_days = min(days, 59) if timeframe in {"5m", "15m", "30m"} else days
    raw_df = yf.download(
        tickers=ticker,
        period=f"{max_days}d",
        interval=timeframe,
        progress=False,
        auto_adjust=False,
        threads=False,
    )
    df = normalize_yfinance_frame(raw_df)
    if len(df) < 2:
        raise ValueError(f"{symbol} ({ticker}, {timeframe}) için tarihsel veri indirilemedi.")
    return df.iloc[:-1].reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Forex / Altın Tarihsel OHLCV İndirici")
    parser.add_argument("--provider", default=cfg.exchange.provider, choices=["yfinance", "ccxt"])
    parser.add_argument("--symbol", default=cfg.exchange.symbols[0], help="Parite (örn. XAU/USD, EUR/USD)")
    parser.add_argument("--timeframe", default=cfg.exchange.timeframe, help="Zaman dilimi (örn. 15m, 1h)")
    parser.add_argument("--days", type=int, default=30, help="Kaç günlük geçmiş veri indirileceği")
    parser.add_argument("--exchange", default=cfg.exchange.exchange_id, help="CCXT borsa adı (ccxt modu için)")
    parser.add_argument("--market-type", default=cfg.exchange.market_type, help="forex / swap / spot")
    parser.add_argument("--output", type=Path, default=None, help="Hedef CSV dosya yolu")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
    args = parse_args()
    cfg = load_config()

    output_path = args.output or (cfg.data_dir / sanitize_filename(args.symbol, args.timeframe))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Veri indiriliyor -> %s | %s (%s) | Son %d gün",
        args.provider,
        args.symbol,
        args.timeframe,
        args.days,
    )
    if args.provider == "yfinance":
        df = download_yfinance_ohlcv(
            symbol=args.symbol,
            timeframe=args.timeframe,
            days=args.days,
        )
    else:
        exchange = create_ccxt_exchange(args.exchange, market_type=args.market_type)
        df = download_historical_ohlcv(
            exchange=exchange,
            symbol=args.symbol,
            timeframe=args.timeframe,
            days=args.days,
            sleep_seconds=0.15,
        )
    df.to_csv(output_path, index=False)
    logger.info("Tamamlandı: %d kapanmış mum kaydedildi -> %s", len(df), output_path)


if __name__ == "__main__":
    main()
