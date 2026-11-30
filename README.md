# Range Reversal Algorithmic Trading System (2026)

Kripto para piyasalarında **Yatay Bant Dönüşü (Range Reversal)** stratejisini sıkı matematiksel kurallar ve sermaye koruma mekanizmalarıyla otomatikleştiren modüler Python analiz ve ticaret sistemi.

> **Güvenlik İlkesi:** Sistem ilk aşamada yalnızca **Paper Trading (sanal bakiye)** ve **Sinyal Bildirim** modlarında çalışır. Gerçek sermaye ile otomatik emir gönderimi kapalıdır.

---

## Proje Klasör Yapısı

```text
rangereversalstrategy2026/
├── config.py                 # Doğrulanmış merkezi ayarlar (kasa, risk, devre kesici, pariteler)
├── main.py                   # Ana orkestratör giriş noktası
├── requirements.txt          # Python bağımlılıkları
├── .env.example              # API anahtarı ve Telegram ayar şablonu
├── src/
│   ├── models.py             # Modüller arası paylaşılan immutable veri modelleri
│   ├── market_scanner.py     # CCXT OHLCV verisi + ADX / BB Width / ATR yatay piyasa taraması
│   ├── strategy.py           # Range Reversal sinyal motoru (No-Trade Zone, Fakeout, Pin Bar/Engulfing, RSI)
│   ├── risk_manager.py       # %2-%3 risk hesabı, SL/TP, min 1:2 R:R kapısı, Devre Kesici
│   ├── executor.py           # Paper Trading motoru ve işlem günlüğü
│   ├── notifier.py           # Konsol ve Telegram sinyal bildirimleri
│   ├── backtest.py           # Bar-by-bar geçmiş veri test (backtest) altyapısı
│   └── dashboard.py          # Ek bağımlılıksız yerel Web Kontrol Paneli (UI)
├── scripts/
│   └── download_ohlcv.py     # CCXT üzerinden geçmiş OHLCV CSV indirme aracı
├── data/                     # Geçmiş OHLCV önbelleği ve paper trade kayıtları
├── logs/                     # Çalışma zamanı log dosyaları
└── tests/
    ├── test_strategy.py
    ├── test_market_scanner.py
    ├── test_risk_manager.py
    ├── test_execution_and_backtest.py
    └── test_dashboard.py
```

---

## Temel Matematiksel Kurallar

1. **Yatay Piyasa Filtresi (`market_scanner.py`):**
   - `ADX < 25`, kontrollü Bollinger Bant genişliği ve `ATR / Close` tavanı ile yalnızca gerçek yatay piyasalar seçilir.
   - Son `N` (varsayılan 50) kapanmış mum üzerinden `Range High` (Direnç) ve `Range Low` (Destek) otomatik belirlenir.
2. **Sinyal ve Onay Motoru (`strategy.py`):**
   - **No-Trade Zone:** Bandın orta `%25 - %75` bölgesinde kesinlikle sinyal üretilmez.
   - **Tetikleyici:** Destek/direnç sınır teması (`BOUNDARY_BOUNCE`) veya sınır dışına kontrollü likidite süpürmesi sonrası tekrar bant içinde kapanış (`LIQUIDITY_SWEEP_FAKEOUT`).
   - **Çoklu Onay (Confluence):** Ters yönlü mum formasyonu (`Pin Bar` veya `Engulfing`) **VE** `RSI` aşırı alım/satım dönüşü ya da düzenli uyumsuzluk (`Divergence`) birlikte aranır.
3. **Risk Yönetimi ve Devre Kesici (`risk_manager.py`):**
   - Başlangıç kasa: `200 USDT`, işlem başı maksimum risk: `%2 - %3` (`4 - 6 USDT`).
   - Stop-Loss: Fakeout fitilinin veya range sınırının hemen dışına (`ATR` tamponlu).
   - Minimum Risk/Ödül oranı: **1:2** (`< 2.0` ise sinyal reddedilir).
   - **Devre Kesici:** Günlük `%5` zarar veya `20 - 50 USDT` hedef kâr bandına (varsayılan `30 USDT`) ulaşılınca o gün yeni işlem açılmaz.

---

## Kurulum ve Çalıştırma

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env

# 1) Yerel Web Arayüzünü (Dashboard UI) başlat
python3 main.py --ui --port 8080

# 2) Konfigürasyon ve güvenlik sınırlarını terminalden doğrula
python3 main.py

# 3) Geçmiş veri indir ve bar-by-bar backtest çalıştır
python3 scripts/download_ohlcv.py --symbol BTC/USDT:USDT --timeframe 15m --days 30
python3 main.py --backtest data/btc_usdt_15m.csv --symbol BTC/USDT:USDT

# 4) Tek seferlik canlı tarama (Paper / Sinyal modu)
python3 main.py --once

# 5) Sürekli tarama döngüsü
python3 main.py --loop

# 6) Tüm birim ve entegrasyon testlerini çalıştır
pytest -v
```

---

## 7/24 Sunucusuz Bulut Çalıştırma (Mobil + Masaüstü Canlı Panel)

Herhangi bir VPS satın almadan, **GitHub Actions + GitHub Pages** ile 7/24 ücretsiz çalıştırılabilir:
- `.github/workflows/scanner.yml` her **15 dakikada bir** otomatik piyasa taraması yapar, Paper Trading durumunu `data/state.json` içinde saklar ve canlı panel verisini `docs/data/dashboard_state.json` olarak günceller.
- **Canlı Panel (Mobil & Masaüstü):** `https://cetindesign.github.io/rangereversalstrategy2026/`
  - Telefon tarayıcısında açıp **"Ana Ekrana Ekle"** diyerek mobil uygulama gibi kullanabilirsin.
- **Telegram Bildirimlerini Aktifleştirmek için:** GitHub repo → *Settings → Secrets and variables → Actions* bölümüne `TELEGRAM_BOT_TOKEN` ve `TELEGRAM_CHAT_ID` eklemen yeterlidir.
- **Borsa Değiştirmek için:** Aynı sayfada *Variables* altına `EXCHANGE_ID` (ör. `okx`, `kucoin`, `bitget`, `bybit`) ekleyebilirsin.
