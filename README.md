# Range Reversal Algorithmic Trading System — Forex & Altın (2026)

**Forex ve Kıymetli Madenler (XAU/USD Altın, XAG/USD Gümüş, EUR/USD, GBP/USD, USD/JPY)** piyasalarında **Yatay Bant Dönüşü (Range Reversal)** stratejisini sıkı matematiksel kurallar ve sermaye koruma mekanizmalarıyla otomatikleştiren modüler Python analiz ve ticaret sistemi.

> **Güvenlik İlkesi:** Sistem ilk aşamada yalnızca **Paper Trading (sanal bakiye)** ve **Sinyal Bildirim** modlarında çalışır. Gerçek sermaye ile otomatik emir gönderimi kapalıdır.

---

## Canlı 7/24 Panel (Mobil & Masaüstü)

- **Canlı Dashboard:** https://cetin.design/rangereversalstrategy2026/
- `.github/workflows/scanner.yml` her **15 dakikada bir** Yahoo Finance (`yfinance`) üzerinden canlı **XAU/USD (Altın), XAG/USD, EUR/USD, GBP/USD, USD/JPY** verilerini tarar, Paper Trading durumunu `data/state.json` içinde saklar ve paneli otomatik günceller.
- Telefon tarayıcısından açıp **"Ana Ekrana Ekle"** diyerek mobil uygulama gibi kullanabilirsin.

---

## Temel Matematiksel Kurallar (Forex & Altın Kalibrasyonu)

1. **Yatay Piyasa ve MTF Filtresi (`src/market_scanner.py`):**
   - `15m ADX < 25` + üst zaman dilimi `1h HTF ADX < 30` (güçlü trend kırılımlarına ters işlem yasağı).
   - Forex & Altın'a özel volatilite sınırları (`BB Width <= 0.035`, `ATR/Close <= %1.5`, min bant genişliği `%0.12`).
   - Destek ve direncin son `50` mumda ayrı ayrı en az **2 kez** test edilip reddedilmesi zorunluluğu.
2. **Sinyal ve Onay Motoru (`src/strategy.py`):**
   - **No-Trade Zone:** Bandın orta `%25 - %75` bölgesinde kesinlikle sinyal üretilmez.
   - **Tetikleyici:** Destek/direnç teması (`BOUNDARY_BOUNCE`) veya kontrollü likidite süpürmesi sonrası bant içinde kapanış (`LIQUIDITY_SWEEP_FAKEOUT`).
   - **Çoklu Onay (Confluence):** Ters yönlü mum formasyonu (`Pin Bar` / `Engulfing`) **VE** `RSI` aşırı alım-satım dönüşü ya da düzenli uyumsuzluk (`Divergence`) + gerçek hacim beslemesi olan Altın/Gümüş vadeli paritelerinde `>= 1.5x` hacim onayı.
3. **Risk Yönetimi, Kısmi TP ve Devre Kesici (`src/risk_manager.py` & `src/executor.py`):**
   - Başlangıç kasa: `200 USD`, işlem başı maksimum risk: `%2 - %3` (`4 - 6 USD`).
   - Stop-Loss: Fakeout fitilinin veya range sınırının hemen dışına (`ATR` tamponlu).
   - **Kısmi TP + Breakeven:** Bant ortasında pozisyonun `%50`'si kârla kapatılır ve kalan `%50` için Stop-Loss otomatik başa-baş (Breakeven) seviyesine taşınır.
   - Minimum harmanlanmış Risk/Ödül oranı: **1:2** (`< 2.0` ise sinyal reddedilir).
   - **Devre Kesici:** Günlük `%5` zarar (`-10 USD`), günlük `20 - 50 USD` kâr hedefi (varsayılan `30 USD`) veya üst üste 3 zarar oluşunca o gün yeni işlem açılmaz.

---

## Yerel Kurulum ve Çalıştırma

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env

# 1) Yerel Web Arayüzünü (Dashboard UI) başlat
python3 main.py --ui --port 8080

# 2) Altın (XAU/USD) veya EUR/USD geçmiş verisi indir ve backtest çalıştır
python3 scripts/download_ohlcv.py --symbol XAU/USD --timeframe 15m --days 30
python3 main.py --backtest data/xau_usd_15m.csv --symbol XAU/USD

# 3) Tek seferlik canlı tarama
python3 main.py --once --state-file data/state.json --export-web docs/data/dashboard_state.json

# 4) Tüm testleri çalıştır
pytest -v
```

### Telegram Bildirimlerini Açmak için
GitHub repo → **Settings → Secrets and variables → Actions → New repository secret** altına `TELEGRAM_BOT_TOKEN` ve `TELEGRAM_CHAT_ID` eklemen yeterlidir.
