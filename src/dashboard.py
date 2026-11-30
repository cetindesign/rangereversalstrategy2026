"""Yerel Web Arayüzü (Dashboard) sunucusu — ek bağımlılık gerektirmez.

Kullanıcının kendi bilgisayarında `python3 main.py --ui` komutuyla başlatarak
gerçek Python motorunu (`config.py`, `MarketScanner`, `RangeReversalStrategy`,
`RiskManager`, `PaperExecutor`, `BacktestEngine`) tarayıcı üzerinden izleyip
yönetebilmesini sağlar.

API Uçları:
    GET  /              -> Etkileşimli Türkçe web kontrol paneli
    GET  /api/status    -> Kasa, devre kesici, ayarlar, açık/kapanmış paper işlemler
    POST /api/backtest  -> Gerçek Python BacktestEngine çalıştırma (CSV veya örnek veri)
    POST /api/scan      -> Tek seferlik canlı CCXT tarama döngüsü
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from config import AppConfig
from src.backtest import BacktestEngine
from src.executor import PaperExecutor
from src.market_scanner import MarketScanner
from src.notifier import Notifier
from src.risk_manager import RiskManager
from src.strategy import RangeReversalStrategy

logger = logging.getLogger("range_reversal.dashboard")


def _build_sample_backtest_df() -> pd.DataFrame:
    """Kullanıcı CSV indirmeden de gerçek Python BacktestEngine'i deneyebilsin diye örnek seri."""
    rows = []
    start_ts = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
    cycle_closes = [
        98.6, 99.0, 99.4, 99.8, 100.2, 100.6, 101.0, 101.4,
        101.2, 100.8, 100.4, 100.0, 99.6, 99.2, 98.8, 98.5,
    ]
    prev_close = 98.5
    bar_idx = 0
    for close_p in cycle_closes * 5:
        open_p = prev_close
        rows.append(
            {
                "timestamp": start_ts + pd.Timedelta(minutes=15 * bar_idx),
                "open": open_p,
                "high": max(open_p, close_p) + 0.12,
                "low": min(open_p, close_p) - 0.12,
                "close": close_p,
                "volume": 500.0,
            }
        )
        prev_close = close_p
        bar_idx += 1

    ref_low = min(r["low"] for r in rows[-40:])
    rows.append(
        {
            "timestamp": start_ts + pd.Timedelta(minutes=15 * bar_idx),
            "open": ref_low + 0.15,
            "high": ref_low + 0.30,
            "low": ref_low - 0.40,
            "close": ref_low + 0.28,
            "volume": 1200.0,
        }
    )
    bar_idx += 1

    prev_close = rows[-1]["close"]
    for close_p in [99.1, 99.5, 99.9, 100.3, 100.7, 101.1, 101.5, 101.7]:
        open_p = prev_close
        rows.append(
            {
                "timestamp": start_ts + pd.Timedelta(minutes=15 * bar_idx),
                "open": open_p,
                "high": close_p + 0.10,
                "low": open_p - 0.05,
                "close": close_p,
                "volume": 700.0,
            }
        )
        prev_close = close_p
        bar_idx += 1
    return pd.DataFrame(rows)


def _read_journal_entries(journal_path: Path, limit: int = 50) -> list[dict[str, Any]]:
    if not journal_path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in journal_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(entries[-limit:]))


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Range Reversal 2026 — Kontrol Paneli</title>
  <style>
    :root {
      --bg: #0b1220; --card: #121c2e; --border: #22304a; --fg: #e2e8f0;
      --muted: #94a3b8; --primary: #3b82f6; --green: #22c55e; --red: #ef4444; --amber: #f59e0b;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--fg); font-size: 14px; }
    .wrap { max-width: 1180px; margin: 0 auto; padding: 20px; display: grid; gap: 16px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
    .row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }
    .grid4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }
    .badge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #1d4ed8; color: #fff; }
    .badge.ok { background: rgba(34,197,94,.18); color: var(--green); border: 1px solid rgba(34,197,94,.4); }
    .badge.halt { background: rgba(239,68,68,.18); color: var(--red); border: 1px solid rgba(239,68,68,.4); }
    .kpi-label { font-size: 12px; color: var(--muted); }
    .kpi-val { font-size: 22px; font-weight: 700; font-family: ui-monospace, monospace; margin-top: 4px; }
    .btn { background: var(--primary); color: #fff; border: 0; border-radius: 8px; padding: 8px 14px; font-size: 13px; font-weight: 600; cursor: pointer; }
    .btn.sec { background: #1e293b; border: 1px solid var(--border); }
    .btn:disabled { opacity: .55; cursor: wait; }
    select { background: var(--bg); color: var(--fg); border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-size: 13px; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    .mono { font-family: ui-monospace, monospace; }
    .pos { color: var(--green); }
    .neg { color: var(--red); }
    pre { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 12px; overflow-x: auto; font-size: 12px; margin: 0; }
    .msg { font-size: 12.5px; color: var(--amber); }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card row">
      <div>
        <div class="row" style="justify-content:flex-start; gap:8px;">
          <h2 style="margin:0;">Range Reversal 2026</h2>
          <span id="mode-badge" class="badge">PAPER</span>
          <span id="cb-badge" class="badge ok">DEVRE KESİCİ: AKTİF</span>
        </div>
        <div id="sub-info" class="kpi-label" style="margin-top:4px;">Yükleniyor...</div>
      </div>
      <div class="row">
        <select id="csv-select"><option value="">Örnek Yatay Veri (Hızlı Test)</option></select>
        <button id="btn-backtest" class="btn">⚡ Python Backtest Çalıştır</button>
        <button id="btn-scan" class="btn sec">🔍 Tek Seferlik Canlı Tarama</button>
        <button id="btn-refresh" class="btn sec">↻ Yenile</button>
      </div>
    </div>

    <div class="grid4">
      <div class="card">
        <div class="kpi-label">Güncel Sanal Kasa</div>
        <div id="kpi-bal" class="kpi-val">—</div>
        <div id="kpi-risk" class="kpi-label">İşlem başı risk: —</div>
      </div>
      <div class="card">
        <div class="kpi-label">Günlük Gerçekleşen PnL</div>
        <div id="kpi-pnl" class="kpi-val">—</div>
        <div id="kpi-cb" class="kpi-label">Limitler: —</div>
      </div>
      <div class="card">
        <div class="kpi-label">Açık Pozisyon / Min R:R</div>
        <div id="kpi-pos" class="kpi-val">—</div>
        <div id="kpi-rr" class="kpi-label">Min R:R: —</div>
      </div>
      <div class="card">
        <div class="kpi-label">Strateji Filtreleri</div>
        <div id="kpi-adx" class="kpi-val">ADX &lt; —</div>
        <div id="kpi-ntz" class="kpi-label">No-Trade Zone: —</div>
      </div>
    </div>

    <div id="feedback" class="msg"></div>

    <div class="card">
      <div class="row" style="margin-bottom:10px;">
        <h3 style="margin:0; font-size:15px;">Canlı Backtest Grafiği (Mumlar + No-Trade Zone) &amp; Sermaye Eğrisi</h3>
        <span id="chart-meta" class="kpi-label mono">Backtest çalıştırıldığında grafik güncellenir</span>
      </div>
      <div style="display:grid; grid-template-columns: 2fr 1fr; gap:12px;">
        <canvas id="bt-candles" style="width:100%; height:260px; background:var(--bg); border:1px solid var(--border); border-radius:8px; display:block;"></canvas>
        <canvas id="bt-equity" style="width:100%; height:260px; background:var(--bg); border:1px solid var(--border); border-radius:8px; display:block;"></canvas>
      </div>
      <pre id="bt-output" style="margin-top:12px;">Henüz backtest çalıştırılmadı. Yukarıdan "⚡ Python Backtest Çalıştır" butonuna tıklayın.</pre>
    </div>

    <div class="card" style="overflow-x:auto;">
      <h3 style="margin:0 0 10px 0; font-size:15px;">Paper Trading İşlem Günlüğü (data/paper_trades.jsonl)</h3>
      <table>
        <thead>
          <tr><th>Olay</th><th>Parite</th><th>Yön</th><th>Giriş</th><th>SL / TP</th><th>Net PnL</th><th>Zaman</th></tr>
        </thead>
        <tbody id="journal-body">
          <tr><td colspan="7" style="color:var(--muted); text-align:center; padding:18px;">Henüz kayıt yok.</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <script>
    function drawBacktestCharts(data) {
      const candles = data.candles || [];
      const equity = data.equity_curve || [];
      if (!candles.length) return;

      const dpr = window.devicePixelRatio || 1;
      const cCanvas = document.getElementById('bt-candles');
      const cw = cCanvas.clientWidth || 680, ch = 260;
      cCanvas.width = cw * dpr; cCanvas.height = ch * dpr;
      const ctx = cCanvas.getContext('2d');
      ctx.scale(dpr, dpr);
      ctx.fillStyle = '#0b1220'; ctx.fillRect(0, 0, cw, ch);

      const pad = { top: 14, right: 56, bottom: 16, left: 10 };
      const pw = cw - pad.left - pad.right, ph = ch - pad.top - pad.bottom;
      let minP = Math.min(...candles.map(c => c.low), data.range_low || Infinity);
      let maxP = Math.max(...candles.map(c => c.high), data.range_high || -Infinity);
      const span = (maxP - minP) || 1;
      minP -= span * 0.06; maxP += span * 0.06;
      const yOf = p => pad.top + ((maxP - p) / (maxP - minP)) * ph;
      const xOf = i => pad.left + ((i + 0.5) / candles.length) * pw;

      if (data.range_high > data.range_low) {
        const rh = data.range_high, rl = data.range_low, h = rh - rl;
        ctx.fillStyle = 'rgba(148,163,184,0.12)';
        ctx.fillRect(pad.left, yOf(rl + h * 0.75), pw, yOf(rl + h * 0.25) - yOf(rl + h * 0.75));
        [rh, rl].forEach(lvl => {
          ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 1.1;
          ctx.beginPath(); ctx.moveTo(pad.left, yOf(lvl)); ctx.lineTo(cw - pad.right, yOf(lvl)); ctx.stroke();
          ctx.fillStyle = '#f59e0b'; ctx.font = '11px monospace';
          ctx.fillText(lvl.toFixed(2), cw - pad.right + 4, yOf(lvl) + 4);
        });
      }

      const bw = Math.max(2.5, (pw / candles.length) * 0.62);
      candles.forEach((c, i) => {
        const x = xOf(i), col = c.close >= c.open ? '#22c55e' : '#ef4444';
        ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x, yOf(c.high)); ctx.lineTo(x, yOf(c.low)); ctx.stroke();
        const top = yOf(Math.max(c.open, c.close)), bot = yOf(Math.min(c.open, c.close));
        ctx.fillRect(x - bw / 2, top, bw, Math.max(1.5, bot - top));
      });

      // Sermaye (Equity) Eğrisi
      const eCanvas = document.getElementById('bt-equity');
      const ew = eCanvas.clientWidth || 320, eh = 260;
      eCanvas.width = ew * dpr; eCanvas.height = eh * dpr;
      const ectx = eCanvas.getContext('2d');
      ectx.scale(dpr, dpr);
      ectx.fillStyle = '#0b1220'; ectx.fillRect(0, 0, ew, eh);
      if (equity.length > 1) {
        const vals = equity.map(e => e.equity);
        let mn = Math.min(...vals), mx = Math.max(...vals);
        if (mx - mn < 0.5) { mn -= 1; mx += 1; }
        const ep = { top: 20, right: 54, bottom: 20, left: 12 };
        const epw = ew - ep.left - ep.right, eph = eh - ep.top - ep.bottom;
        const ey = v => ep.top + ((mx - v) / (mx - mn)) * eph;
        const ex = i => ep.left + (i / (equity.length - 1)) * epw;
        ectx.strokeStyle = '#38bdf8'; ectx.lineWidth = 2;
        ectx.beginPath();
        equity.forEach((pt, i) => { i === 0 ? ectx.moveTo(ex(i), ey(pt.equity)) : ectx.lineTo(ex(i), ey(pt.equity)); });
        ectx.stroke();
        ectx.fillStyle = '#94a3b8'; ectx.font = '11px monospace';
        ectx.fillText(mx.toFixed(1) + '$', ew - ep.right + 4, ep.top + 4);
        ectx.fillText(mn.toFixed(1) + '$', ew - ep.right + 4, eh - ep.bottom);
      }
      document.getElementById('chart-meta').textContent =
        `${data.symbol} | İşlem: ${data.total_trades} | Kısmi TP+BE: ${data.partial_tps_triggered} | Net PnL: ${data.net_pnl_usdt >= 0 ? '+' : ''}${data.net_pnl_usdt.toFixed(2)} USDT`;
    }

    async function loadStatus() {
      const res = await fetch('/api/status');
      const d = await res.json();
      document.getElementById('mode-badge').textContent = d.mode.toUpperCase();
      document.getElementById('sub-info').textContent =
        `${d.exchange.exchange_id.toUpperCase()} (${d.exchange.market_type}) • ${d.exchange.timeframe} / MTF ${d.scanner.htf_timeframe} • Pariteler: ${d.exchange.symbols.join(', ')}`;

      document.getElementById('kpi-bal').textContent = `${d.daily_state.current_balance_usdt.toFixed(2)} USDT`;
      document.getElementById('kpi-risk').textContent = `İşlem başı risk: %${(d.risk.risk_per_trade_pct * 100).toFixed(1)} (${d.risk.max_risk_usdt.toFixed(2)} USDT)`;

      const pnlEl = document.getElementById('kpi-pnl');
      const pnl = d.daily_state.realized_pnl_usdt;
      pnlEl.textContent = `${pnl >= 0 ? '+' : ''}${pnl.toFixed(2)} USDT`;
      pnlEl.className = 'kpi-val ' + (pnl >= 0 ? 'pos' : 'neg');
      document.getElementById('kpi-cb').textContent =
        `Max Zarar: -%${(d.circuit_breaker.daily_max_loss_pct * 100).toFixed(0)} | Kâr Stop: +${d.circuit_breaker.daily_profit_stop_usdt} USDT`;

      const cbBadge = document.getElementById('cb-badge');
      if (d.daily_state.is_halted) {
        cbBadge.textContent = '⛔ DURDURULDU: ' + (d.daily_state.halt_reason || '');
        cbBadge.className = 'badge halt';
      } else {
        cbBadge.textContent = 'DEVRE KESİCİ: AKTİF';
        cbBadge.className = 'badge ok';
      }

      document.getElementById('kpi-pos').textContent = `${d.open_positions_count} / ${d.risk.max_open_positions}`;
      document.getElementById('kpi-rr').textContent = `Min R:R: 1:${d.risk.min_risk_reward_ratio.toFixed(1)} • Kısmi TP + BE Aktif`;
      document.getElementById('kpi-adx').textContent = `ADX < ${d.scanner.adx_max_threshold} (HTF < ${d.scanner.htf_adx_max_threshold})`;
      document.getElementById('kpi-ntz').textContent =
        `Temas >= ${d.scanner.min_boundary_touches} • Hacim >= ${d.strategy.fakeout_min_volume_ratio}x`;

      const sel = document.getElementById('csv-select');
      const prevVal = sel.value;
      sel.innerHTML = '<option value="">Örnek Yatay Veri (Hızlı Test)</option>' +
        d.available_csvs.map(f => `<option value="${f}">${f}</option>`).join('');
      if (prevVal) sel.value = prevVal;

      const tbody = document.getElementById('journal-body');
      if (!d.journal.length) {
        tbody.innerHTML = '<tr><td colspan="7" style="color:var(--muted); text-align:center; padding:18px;">Henüz kayıt yok.</td></tr>';
      } else {
        tbody.innerHTML = d.journal.map(j => `
          <tr>
            <td class="mono">${j.event || ''}</td>
            <td class="mono">${j.symbol || ''}</td>
            <td>${j.direction || ''}</td>
            <td class="mono">${j.entry_price ?? '—'}</td>
            <td class="mono">${j.stop_loss ?? '—'} / ${j.take_profit ?? '—'}</td>
            <td class="mono ${(j.net_pnl_usdt || 0) >= 0 ? 'pos' : 'neg'}">${j.net_pnl_usdt !== undefined ? (j.net_pnl_usdt >= 0 ? '+' : '') + j.net_pnl_usdt.toFixed(2) + ' USDT' : '—'}</td>
            <td class="mono">${j.exit_time || j.entry_time || j.timestamp || ''}</td>
          </tr>`).join('');
      }
    }

    async function runBacktest() {
      const btn = document.getElementById('btn-backtest');
      btn.disabled = true;
      document.getElementById('feedback').textContent = 'Backtest çalıştırılıyor...';
      try {
        const csvFile = document.getElementById('csv-select').value;
        const res = await fetch('/api/backtest', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ csv_file: csvFile || null }),
        });
        const data = await res.json();
        document.getElementById('bt-output').textContent = data.summary || JSON.stringify(data, null, 2);
        drawBacktestCharts(data);
        document.getElementById('feedback').textContent = data.error ? 'Hata: ' + data.error : 'Backtest tamamlandı.';
      } finally {
        btn.disabled = false;
      }
    }

    async function runScan() {
      const btn = document.getElementById('btn-scan');
      btn.disabled = true;
      document.getElementById('feedback').textContent = 'Canlı borsa taraması yapılıyor...';
      try {
        const res = await fetch('/api/scan', { method: 'POST' });
        const data = await res.json();
        document.getElementById('feedback').textContent = data.error
          ? 'Tarama uyarısı: ' + data.error
          : `Tarama tamamlandı. Onaylanan yeni sinyal: ${data.approved_signals}`;
        await loadStatus();
      } finally {
        btn.disabled = false;
      }
    }

    document.getElementById('btn-backtest').addEventListener('click', runBacktest);
    document.getElementById('btn-scan').addEventListener('click', runScan);
    document.getElementById('btn-refresh').addEventListener('click', loadStatus);
    loadStatus().then(runBacktest);
  </script>
</body>
</html>
"""


class DashboardContext:
    """Web arayüzü isteklerinin paylaştığı uygulama durumu."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.risk_manager = RiskManager(config.risk, config.circuit_breaker)
        self.journal_path = config.data_dir / "paper_trades.jsonl"
        self.executor = PaperExecutor(
            mode=config.mode,
            journal_path=self.journal_path,
            taker_fee_rate=config.risk.taker_fee_rate,
            slippage_rate=config.risk.slippage_rate,
            move_sl_to_breakeven=config.risk.move_sl_to_breakeven_on_partial,
        )
        self.notifier = Notifier(config.notification)
        self.scanner = MarketScanner(config.exchange, config.scanner)
        self.strategy = RangeReversalStrategy(config.strategy)

    def get_status_payload(self) -> dict[str, Any]:
        self.risk_manager.check_circuit_breaker()
        csv_files = (
            sorted(p.name for p in self.config.data_dir.glob("*.csv"))
            if self.config.data_dir.exists()
            else []
        )
        state = self.risk_manager.daily_state
        return {
            "mode": self.config.mode.value,
            "exchange": {
                "exchange_id": self.config.exchange.exchange_id,
                "market_type": self.config.exchange.market_type,
                "timeframe": self.config.exchange.timeframe,
                "symbols": list(self.config.exchange.symbols),
            },
            "scanner": asdict(self.config.scanner),
            "strategy": asdict(self.config.strategy),
            "risk": {
                "initial_balance_usdt": self.config.risk.initial_balance_usdt,
                "risk_per_trade_pct": self.config.risk.risk_per_trade_pct,
                "max_risk_usdt": self.config.risk.max_risk_usdt,
                "min_risk_reward_ratio": self.config.risk.min_risk_reward_ratio,
                "max_open_positions": self.config.risk.max_open_positions,
                "max_leverage": self.config.risk.max_leverage,
            },
            "circuit_breaker": asdict(self.config.circuit_breaker),
            "daily_state": {
                "trading_day": state.trading_day.isoformat(),
                "starting_balance_usdt": state.starting_balance_usdt,
                "current_balance_usdt": state.current_balance_usdt,
                "realized_pnl_usdt": state.realized_pnl_usdt,
                "consecutive_losses": state.consecutive_losses,
                "is_halted": state.is_halted,
                "halt_reason": state.halt_reason,
            },
            "open_positions_count": self.executor.open_positions_count,
            "available_csvs": csv_files,
            "journal": _read_journal_entries(self.journal_path),
        }

    def run_backtest_payload(self, csv_file: Optional[str] = None, symbol: Optional[str] = None) -> dict[str, Any]:
        engine = BacktestEngine(self.config)
        target_symbol = symbol or self.config.exchange.symbols[0]

        if csv_file:
            # Dizin dışına çıkma (path traversal) koruması
            safe_name = Path(csv_file).name
            target_path = self.config.data_dir / safe_name
            if not target_path.exists():
                return {"error": f"CSV bulunamadı: {safe_name}"}
            df = engine.load_csv(target_path)
            run_config = self.config
        else:
            df = _build_sample_backtest_df()
            from dataclasses import replace

            run_config = replace(
                self.config,
                scanner=replace(self.config.scanner, range_lookback=40),
            )
            engine = BacktestEngine(run_config)

        report = engine.run(symbol=target_symbol, historical_df=df)
        tail_df = df.tail(100)
        lookback = run_config.scanner.range_lookback
        win = df.iloc[-(lookback + 1) : -1] if len(df) > lookback + 1 else tail_df
        candles_payload = [
            {
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
            }
            for _, r in tail_df.iterrows()
        ]
        return {
            "symbol": report.symbol,
            "timeframe": report.timeframe,
            "total_trades": report.total_trades,
            "partial_tps_triggered": report.partial_tps_triggered,
            "win_rate_pct": report.win_rate_pct,
            "net_pnl_usdt": report.net_pnl_usdt,
            "final_balance_usdt": report.final_balance_usdt,
            "max_drawdown_pct": report.max_drawdown_pct,
            "range_high": float(win["high"].max()) if len(win) else 0.0,
            "range_low": float(win["low"].min()) if len(win) else 0.0,
            "candles": candles_payload,
            "equity_curve": list(report.equity_curve),
            "summary": report.format_summary(),
        }

    def run_single_scan_payload(self) -> dict[str, Any]:
        from main import TradingOrchestrator

        try:
            orch = TradingOrchestrator(
                config=self.config,
                scanner=self.scanner,
                strategy=self.strategy,
                risk_manager=self.risk_manager,
                executor=self.executor,
                notifier=self.notifier,
            )
            approved = orch.run_cycle()
            return {"approved_signals": approved, "timestamp": datetime.now(timezone.utc).isoformat()}
        except Exception as exc:
            return {"error": str(exc), "approved_signals": 0}


def create_dashboard_server(
    config: AppConfig,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> ThreadingHTTPServer:
    """Yerel kontrol paneli HTTP sunucusunu oluşturur."""
    context = DashboardContext(config)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            logger.debug("HTTP %s - " + format, self.address_string(), *args)

        def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in {"/", "/index.html"}:
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/status":
                self._send_json(context.get_status_payload())
                return

            self._send_json({"error": "Bulunamadı"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except json.JSONDecodeError:
                body = {}

            if self.path == "/api/backtest":
                result = context.run_backtest_payload(
                    csv_file=body.get("csv_file"),
                    symbol=body.get("symbol"),
                )
                self._send_json(result)
                return

            if self.path == "/api/scan":
                self._send_json(context.run_single_scan_payload())
                return

            self._send_json({"error": "Bulunamadı"}, status=HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), _Handler)


def serve_dashboard(config: AppConfig, host: str = "127.0.0.1", port: int = 8080) -> None:
    """Kontrol panelini başlatır ve Ctrl+C gelene kadar hizmet verir."""
    server = create_dashboard_server(config, host=host, port=port)
    actual_port = server.server_address[1]
    logger.info("Web Kontrol Paneli başlatıldı: http://%s:%d (Durdurmak için Ctrl+C)", host, actual_port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Web Kontrol Paneli kapatıldı.")
    finally:
        server.server_close()
