"""Merkezi yapılandırma (configuration) ve güvenlik doğrulama modülü — Forex & Altın.

Bu modül, Forex ve Kıymetli Madenler (XAU/USD Altın, XAG/USD Gümüş, EUR/USD,
GBP/USD, USD/JPY) için Range Reversal algoritmik ticaret sisteminin tüm
parametrelerini değiştirilemez (frozen) veri sınıflarında toplar.

Tasarım İlkesi (Fail-Fast Safety):
    Matematiksel risk sınırlarını ihlal eden (ör. işlem başı %3 üzeri risk
    veya 1:2 altı Risk/Ödül oranı) herhangi bir ayar başlangıçta hata fırlatır;
    sistem güvensiz parametrelerle kesinlikle çalışmaz.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - python-dotenv opsiyonel başlangıç desteği
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False


PROJECT_ROOT = Path(__file__).resolve().parent

# Standart Forex & Altın sembol -> Yahoo Finance ticker eşlemesi
DEFAULT_FOREX_SYMBOL_MAP: dict[str, str] = {
    "XAU/USD": "GC=F",      # Altın (Gold Futures - canlı 15m/1h + gerçek hacim)
    "XAG/USD": "SI=F",      # Gümüş (Silver Futures - canlı 15m/1h + gerçek hacim)
    "EUR/USD": "EURUSD=X",  # Euro / Amerikan Doları
    "GBP/USD": "GBPUSD=X",  # İngiliz Sterlini / Amerikan Doları
    "USD/JPY": "USDJPY=X",  # Amerikan Doları / Japon Yeni
}


class TradingMode(str, Enum):
    """İlk faz çalışma modları.

    Güvenlik gereği canlı (LIVE) emir modu bu aşamada kasıtlı olarak kapalıdır.
    """

    SIGNAL_ONLY = "signal_only"
    PAPER = "paper"


class TakeProfitMode(str, Enum):
    """Take-Profit hedefleme modu."""

    MIDPOINT = "midpoint"
    OPPOSITE_BOUNDARY = "opposite_boundary"


@dataclass(frozen=True)
class ExchangeConfig:
    """Veri sağlayıcı ve Forex / Altın parite ayarları."""

    provider: str = "yfinance"       # "yfinance" (Forex & Altın) veya "ccxt"
    exchange_id: str = "yahoo_fx"    # Görünen sağlayıcı adı veya CCXT borsa kimliği
    market_type: str = "forex"       # "forex", "metals" veya CCXT için "swap"/"spot"
    currency: str = "USD"
    symbols: tuple[str, ...] = (
        "XAU/USD",
        "XAG/USD",
        "EUR/USD",
        "GBP/USD",
        "USD/JPY",
    )
    timeframe: str = "15m"
    ohlcv_limit: int = 200
    sandbox: bool = True
    api_key: str = ""
    api_secret: str = ""

    def __post_init__(self) -> None:
        if self.provider not in {"yfinance", "ccxt"}:
            raise ValueError("provider yalnızca 'yfinance' veya 'ccxt' olabilir.")
        if not self.exchange_id.strip():
            raise ValueError("exchange_id boş olamaz.")
        if not self.symbols:
            raise ValueError("En az bir işlem paritesi (symbols) tanımlanmalıdır.")
        if self.ohlcv_limit < 100:
            raise ValueError("İndikatör ısınması için ohlcv_limit en az 100 olmalıdır.")


@dataclass(frozen=True)
class MarketScannerConfig:
    """Yatay piyasa (Range-Bound) tespiti, temas gücü ve MTF trend filtreleri (Forex & Altın)."""

    range_lookback: int = 50             # Son N mumda Range High / Range Low tespiti
    adx_period: int = 14
    adx_max_threshold: float = 25.0      # ADX < 25 -> trend zayıf / yatay piyasa
    bb_period: int = 20
    bb_std: float = 2.0
    bb_width_max: float = 0.05           # Forex/Altın için Bollinger bant genişliği tavanı
    atr_period: int = 14
    atr_max_pct: float = 0.015           # ATR / Close <= %1.5 volatilite tavanı (haber şoku koruması)
    min_range_height_pct: float = 0.0012 # Min %0.12 bant genişliği (~13 pip FX / ~$3.5 Altın)
    min_boundary_touches: int = 2        # Destek ve direncin ayrı ayrı en az 2 kez test edilmesi
    touch_zone_pct: float = 0.12         # Temas sayımı için sınır toleransı (bant yüksekliği %)

    # Üst Zaman Dilimi (MTF) Trend Koruması
    enable_mtf_filter: bool = True
    htf_timeframe: str = "1h"
    htf_adx_max_threshold: float = 30.0  # 1h ADX >= 30 ise üst trend güçlü -> range işlemi açma

    def __post_init__(self) -> None:
        if self.range_lookback < 20:
            raise ValueError("range_lookback anlamlı bir yatay bant için en az 20 olmalıdır.")
        if not (5.0 <= self.adx_max_threshold <= 40.0):
            raise ValueError("adx_max_threshold 5 ile 40 arasında olmalıdır.")
        if self.bb_width_max <= 0 or self.atr_max_pct <= 0:
            raise ValueError("Volatilite eşikleri pozitif olmalıdır.")
        if self.min_boundary_touches < 1:
            raise ValueError("min_boundary_touches en az 1 olmalıdır.")
        if not (10.0 <= self.htf_adx_max_threshold <= 50.0):
            raise ValueError("htf_adx_max_threshold 10 ile 50 arasında olmalıdır.")


@dataclass(frozen=True)
class StrategyConfig:
    """Range Reversal sinyal, mum formasyonu, RSI ve hacim onay parametreleri."""

    # Destek / direnç sınır toleransı (bant yüksekliğinin yüzdesi)
    boundary_zone_pct: float = 0.10

    # No-Trade Zone: Range'in orta bölgesi (%25 - %75 arası kesinlikle işlem yasak)
    no_trade_zone_lower: float = 0.25
    no_trade_zone_upper: float = 0.75

    # Fakeout (Liquidity Sweep) filtresi:
    # Sınır dışına taşan fitil max_fakeout_atr_mult * ATR değerini aşarsa gerçek kırılım sayılır.
    max_fakeout_atr_mult: float = 1.25

    # Hacim Onayı (Altın/Gümüş vadeli gibi gerçek hacim verisi olan paritelerde uygulanır)
    volume_ma_period: int = 20
    fakeout_min_volume_ratio: float = 1.5
    require_fakeout_volume_spike: bool = True

    # RSI parametreleri
    rsi_period: int = 14
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    divergence_lookback: int = 15

    # Fiyat hareketi (Price Action) mum formasyonu parametreleri
    pin_bar_wick_to_body_ratio: float = 2.0
    pin_bar_max_opposite_wick_ratio: float = 0.40
    min_candle_range_atr_ratio: float = 0.25  # Aşırı küçük (doji/gürültü) mumları ele

    # Katı kural: Hem RSI onayı hem mum formasyonu birlikte zorunlu olsun
    require_confluence: bool = True

    def __post_init__(self) -> None:
        if not (0.0 < self.no_trade_zone_lower < self.no_trade_zone_upper < 1.0):
            raise ValueError(
                "No-Trade Zone sınırları 0 < lower < upper < 1 koşulunu sağlamalıdır."
            )
        if self.boundary_zone_pct >= self.no_trade_zone_lower:
            raise ValueError(
                "boundary_zone_pct, no_trade_zone_lower değerinden küçük olmalıdır."
            )
        if not (10.0 <= self.rsi_oversold < 50.0 < self.rsi_overbought <= 90.0):
            raise ValueError("RSI eşikleri geçersiz (oversold < 50 < overbought olmalı).")
        if self.fakeout_min_volume_ratio < 1.0:
            raise ValueError("fakeout_min_volume_ratio en az 1.0 olmalıdır.")


@dataclass(frozen=True)
class RiskConfig:
    """Sermaye koruma, pozisyon büyüklüğü, kısmi TP/Breakeven ve R:R kuralları (Forex & Altın)."""

    initial_balance_usdt: float = 200.0    # Hesap bakiyesi (USD; geriye dönük alan adı uyumu korunur)
    risk_per_trade_pct: float = 0.02       # İşlem başı %2 risk (200 USD için 4 USD)
    max_risk_per_trade_pct: float = 0.03   # Sert üst sınır: %3 (200 USD için 6 USD)
    min_risk_reward_ratio: float = 2.0     # Minimum 1:2 R:R zorunlu
    sl_buffer_atr_mult: float = 0.20       # Fakeout fitili / sınır dışına ATR tamponu
    tp_mode: TakeProfitMode = TakeProfitMode.OPPOSITE_BOUNDARY
    max_open_positions: int = 2
    max_leverage: float = 30.0             # Forex / Altın perakende kaldıraç sınırı (risk yine %2 sabit!)
    taker_fee_rate: float = 0.00015        # ECN Forex/Altın spread + komisyon tahmini (~1.5 bps)
    slippage_rate: float = 0.0001          # Gerçekçi piyasa kayması tahmini (%0.01)

    # Kısmi Kâr Al (Partial TP) + Breakeven Stop-Loss
    enable_partial_tp: bool = True
    partial_tp_close_ratio: float = 0.50   # Bant ortasında pozisyonun %50'sini kapat
    move_sl_to_breakeven_on_partial: bool = True

    def __post_init__(self) -> None:
        if self.initial_balance_usdt <= 0:
            raise ValueError("initial_balance_usdt pozitif olmalıdır.")
        if not (0.005 <= self.risk_per_trade_pct <= self.max_risk_per_trade_pct):
            raise ValueError(
                f"risk_per_trade_pct %0.5 ile %{self.max_risk_per_trade_pct * 100:.1f} arasında olmalıdır."
            )
        if self.max_risk_per_trade_pct > 0.03:
            raise ValueError(
                "Güvenlik kuralı ihlali: İşlem başı maksimum risk %3'ü aşamaz!"
            )
        if self.min_risk_reward_ratio < 2.0:
            raise ValueError(
                "Güvenlik kuralı ihlali: Minimum Risk/Ödül oranı 1:2 (2.0) altında olamaz!"
            )
        if self.max_open_positions < 1:
            raise ValueError("max_open_positions en az 1 olmalıdır.")
        if not (0.1 <= self.partial_tp_close_ratio <= 0.9):
            raise ValueError("partial_tp_close_ratio 0.1 ile 0.9 arasında olmalıdır.")
        if self.slippage_rate < 0:
            raise ValueError("slippage_rate negatif olamaz.")

    @property
    def max_risk_usdt(self) -> float:
        """Başlangıç bakiyesine göre işlem başı hedef risk tutarı (USD)."""
        return round(self.initial_balance_usdt * self.risk_per_trade_pct, 2)


@dataclass(frozen=True)
class CircuitBreakerConfig:
    """Devre kesici (Circuit Breaker) günlük zarar ve kâr limitleri."""

    daily_max_loss_pct: float = 0.05          # Günlük max %5 zarar (200 USD için 10 USD)
    daily_profit_target_min_usdt: float = 20.0
    daily_profit_target_max_usdt: float = 50.0
    daily_profit_stop_usdt: float = 30.0      # Günlük bu kâra ulaşılınca yeni işlem durdurulur
    max_consecutive_losses: int = 3           # Üst üste 3 zarar sonrası zorunlu duraklatma

    def __post_init__(self) -> None:
        if not (0.01 <= self.daily_max_loss_pct <= 0.10):
            raise ValueError("daily_max_loss_pct %1 ile %10 arasında olmalıdır.")
        if not (
            self.daily_profit_target_min_usdt
            <= self.daily_profit_stop_usdt
            <= self.daily_profit_target_max_usdt
        ):
            raise ValueError(
                "daily_profit_stop_usdt, günlük hedef kâr bandı [min, max] içinde olmalıdır."
            )
        if self.max_consecutive_losses < 1:
            raise ValueError("max_consecutive_losses en az 1 olmalıdır.")


@dataclass(frozen=True)
class NotificationConfig:
    """Konsol ve Telegram bildirim ayarları."""

    enable_console: bool = True
    enable_telegram: bool = False
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    def __post_init__(self) -> None:
        if self.enable_telegram and (not self.telegram_bot_token or not self.telegram_chat_id):
            raise ValueError(
                "Telegram bildirimi açıkken TELEGRAM_BOT_TOKEN ve TELEGRAM_CHAT_ID zorunludur."
            )


@dataclass(frozen=True)
class AppConfig:
    """Tüm alt yapılandırmaları birleştiren kök konfigürasyon nesnesi."""

    mode: TradingMode = TradingMode.PAPER
    scan_interval_seconds: int = 60
    log_level: str = "INFO"
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    logs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "logs")

    exchange: ExchangeConfig = field(default_factory=ExchangeConfig)
    scanner: MarketScannerConfig = field(default_factory=MarketScannerConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    circuit_breaker: CircuitBreakerConfig = field(default_factory=CircuitBreakerConfig)
    notification: NotificationConfig = field(default_factory=NotificationConfig)


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_config(env_file: Path | str | None = None) -> AppConfig:
    """Ortam değişkenlerini (.env) okuyarak doğrulanmış AppConfig üretir."""
    dotenv_path = Path(env_file) if env_file else PROJECT_ROOT / ".env"
    if dotenv_path.exists():
        load_dotenv(dotenv_path=dotenv_path)

    raw_mode = os.getenv("TRADING_MODE", TradingMode.PAPER.value).strip().lower()
    mode = TradingMode(raw_mode)

    provider = os.getenv("DATA_PROVIDER", "yfinance").strip().lower()
    default_exchange = "yahoo_fx" if provider == "yfinance" else "okx"
    default_market = "forex" if provider == "yfinance" else "swap"

    exchange = ExchangeConfig(
        provider=provider,
        exchange_id=os.getenv("EXCHANGE_ID", default_exchange).strip().lower(),
        market_type=os.getenv("MARKET_TYPE", default_market).strip().lower(),
        currency=os.getenv("ACCOUNT_CURRENCY", "USD").strip().upper(),
        sandbox=_parse_bool(os.getenv("EXCHANGE_SANDBOX"), default=True),
        api_key=os.getenv("EXCHANGE_API_KEY", "").strip(),
        api_secret=os.getenv("EXCHANGE_API_SECRET", "").strip(),
    )

    raw_balance = os.getenv("INITIAL_BALANCE_USD") or os.getenv("INITIAL_BALANCE_USDT") or "200.0"
    risk = RiskConfig(
        initial_balance_usdt=float(raw_balance),
        risk_per_trade_pct=float(os.getenv("RISK_PER_TRADE_PCT", "0.02")),
    )

    raw_profit_stop = (
        os.getenv("DAILY_PROFIT_STOP_USD")
        or os.getenv("DAILY_PROFIT_STOP_USDT")
        or "30.0"
    )
    circuit_breaker = CircuitBreakerConfig(
        daily_max_loss_pct=float(os.getenv("DAILY_MAX_LOSS_PCT", "0.05")),
        daily_profit_stop_usdt=float(raw_profit_stop),
    )

    notification = NotificationConfig(
        enable_console=True,
        enable_telegram=_parse_bool(os.getenv("ENABLE_TELEGRAM"), default=False),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
    )

    return AppConfig(
        mode=mode,
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
        exchange=exchange,
        risk=risk,
        circuit_breaker=circuit_breaker,
        notification=notification,
    )
