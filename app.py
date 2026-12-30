from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import time
from threading import Lock, Thread

import pandas as pd
import yfinance as yf
from flask import Flask, jsonify, render_template_string

from engine import analyze_ohlc
from symbols import SYMBOLS

app = Flask(__name__)
CACHE_SECONDS = 120
_cache = {}
_cache_lock = Lock()
_scan_state = {"running": False, "started_at": None, "finished_at": None, "scanned": 0, "available": 0, "unavailable": 0, "results": [], "unavailable_symbols": []}
_scan_lock = Lock()
DATA_SOURCE = "Yahoo Finance public chart feed (via yfinance) — not Pepperstone/MT5"


def _fetch_and_analyze(symbol: str) -> dict:
    ticker = f"{symbol}=X"
    try:
        raw = yf.download(ticker, period="5d", interval="15m", auto_adjust=False,
                          progress=False, threads=False, timeout=15)
        if raw is None or raw.empty:
            raise ValueError("No Yahoo Finance candles for this pair.")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw.loc[:, ~raw.columns.duplicated()].copy()
        if not isinstance(raw.index, pd.DatetimeIndex):
            raise ValueError("Unexpected candle timestamps.")
        raw.index = raw.index.tz_localize("UTC") if raw.index.tz is None else raw.index.tz_convert("UTC")
        # Yahoo timestamps each candle by its opening time; exclude a still-forming bar.
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=15)
        raw = raw.loc[raw.index <= cutoff]
        if len(raw) < 40:
            raise ValueError("Not enough completed 15-minute candles from source.")
        result = analyze_ohlc(raw, symbol)
        result.update({"data_source": "Yahoo Finance", "source_ticker": ticker, "status": "available"})
        return result
    except Exception as exc:
        return {"symbol": symbol, "timeframe": "15m", "status": "unavailable",
                "reason": str(exc)[:180], "data_source": "Yahoo Finance"}


def analyze_symbol(symbol: str, force: bool = False) -> dict:
    symbol = symbol.upper().strip()
    if symbol not in SYMBOLS:
        return {"symbol": symbol, "status": "error", "reason": "Symbol is not in the configured watchlist."}
    now = time.time()
    with _cache_lock:
        cached = _cache.get(symbol)
        if not force and cached and now - cached[0] < CACHE_SECONDS:
            return cached[1]
    result = _fetch_and_analyze(symbol)
    with _cache_lock:
        _cache[symbol] = (time.time(), result)
    return result


@app.get("/")
def home():
    return render_template_string(PAGE, symbols_count=len(SYMBOLS))


@app.get("/health")
def health():
    return jsonify({"status": "ok", "service": "pressure-bender-forex-radar"})


@app.get("/api/status")
def status():
    with _cache_lock:
        available = sum(1 for _, item in _cache.values() if item.get("status") == "available")
        unavailable = sum(1 for _, item in _cache.values() if item.get("status") == "unavailable")
    return jsonify({
        "service": "Pressure Bender Forex Radar", "data_source": DATA_SOURCE,
        "timeframe": "15m", "analysis_mode": "closed candles only",
        "watchlist_size": len(SYMBOLS), "cached_available": available,
        "cached_unavailable": unavailable, "last_scan": {k: v for k, v in _scan_state.items() if k not in ("results", "unavailable_symbols")},
        "warning": "Not a Pepperstone/MT5 feed. Yahoo coverage and delays vary; Render free services may sleep."
    })


from study_48h import run_48h_study


@app.get("/api/study/48h")
def study_48h():
    """Run the requested last-48-hour, two-day M15 repeatability study."""
    try:
        return jsonify(run_48h_study())
    except Exception as exc:
        return jsonify({"status": "error", "reason": str(exc)[:240]}), 500


@app.get("/api/symbols")
def symbols():
    return jsonify({"count": len(SYMBOLS), "symbols": SYMBOLS})


@app.get("/api/analyze/<symbol>")
def analyze_one(symbol):
    return jsonify(analyze_symbol(symbol, force=True))


def _scan_worker():
    try:
        results = []
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = [pool.submit(analyze_symbol, symbol, True) for symbol in SYMBOLS]
            for future in as_completed(futures):
                results.append(future.result())
        available = [item for item in results if item.get("status") == "available"]
        unavailable = [item for item in results if item.get("status") != "available"]
        available.sort(key=lambda item: item.get("score", 0), reverse=True)
        with _scan_lock:
            _scan_state.update({
                "running": False, "finished_at": datetime.now(timezone.utc).isoformat(),
                "scanned": len(results), "available": len(available), "unavailable": len(unavailable),
                "results": available, "unavailable_symbols": unavailable
            })
    except Exception as exc:
        with _scan_lock:
            _scan_state.update({"running": False, "error": str(exc)[:200],
                                "finished_at": datetime.now(timezone.utc).isoformat()})


@app.get("/api/radar")
def radar():
    with _scan_lock:
        if _scan_state["running"]:
            return jsonify({"status": "running"}), 202
        _scan_state.update({
            "running": True, "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None, "scanned": 0, "available": 0, "unavailable": 0,
            "results": [], "unavailable_symbols": []
        })
    Thread(target=_scan_worker, daemon=True).start()
    return jsonify({"status": "started", "message": "Scan running in background."}), 202


@app.get("/api/results")
def results():
    with _scan_lock:
        snapshot = dict(_scan_state)
    snapshot.update({"data_source": DATA_SOURCE, "timeframe": "15m"})
    return jsonify(snapshot)


PAGE = r"""
<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#090d14"><title>Pressure Bender — Forex Radar</title>
<style>
:root{color-scheme:dark;--bg:#090d14;--line:#243246;--muted:#91a0b5;--text:#edf3fb;--green:#38d996;--red:#ff6b78;--amber:#f4c66a;--blue:#72a9ff}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 15% 0%,#16243a 0,transparent 42%),var(--bg);color:var(--text);font:14px Inter,system-ui,Segoe UI,sans-serif}
main{max-width:1320px;margin:auto;padding:24px 18px 60px}.top{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap}
.brand{font-size:12px;letter-spacing:2.2px;color:var(--blue);font-weight:800}.sub{color:var(--muted);margin-top:6px}.title{font-size:clamp(25px,4vw,38px);font-weight:850;letter-spacing:-1.3px;margin:8px 0}
button{background:var(--green);color:#07130f;border:0;border-radius:10px;padding:13px 20px;font-weight:850;cursor:pointer}button:disabled{opacity:.5;cursor:wait}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:24px 0}.card,.panel{background:linear-gradient(145deg,#141f2e,#0e1621);border:1px solid var(--line);border-radius:15px;padding:16px}.k{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:1.1px}.v{font-size:25px;font-weight:800;margin-top:8px}
.notice{border:1px solid #65502b;background:#241e13;color:#f5d99e;border-radius:12px;padding:12px 14px;line-height:1.5;margin:14px 0}
.toolbar{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:14px}.toolbar input{background:#0b121c;border:1px solid var(--line);color:var(--text);border-radius:9px;padding:11px 12px;min-width:220px}
.panel{padding:0;overflow:hidden}.panelhead{padding:16px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;min-width:1020px}th,td{text-align:left;padding:13px 12px;border-bottom:1px solid #1c2939;white-space:nowrap}th{font-size:10px;color:var(--muted);letter-spacing:1px;text-transform:uppercase;background:#101925}td{font-size:12px}.pair{font-weight:850;font-size:13px}.muted{color:var(--muted)}.up{color:var(--green)}.down{color:var(--red)}.pill{display:inline-block;border:1px solid var(--line);border-radius:20px;padding:5px 8px;font-size:10px;font-weight:800}.empty{padding:38px 18px;text-align:center;color:var(--muted)}.foot{color:var(--muted);font-size:11px;margin-top:16px;line-height:1.6}
@media(max-width:760px){main{padding:18px 12px 40px}.grid{grid-template-columns:repeat(2,1fr)}.v{font-size:22px}.top{align-items:flex-start}}
</style></head><body><main>
<div class="top"><div><div class="brand">PRESSURE BENDER / INTELLIGENCE SYSTEM</div><div class="title">FOREX RADAR<span style="color:var(--green)">.</span></div><div class="sub">15-minute pressure intelligence · closed candles · analysis only</div></div><button id="scan" onclick="runScan()">SCAN 55 PAIRS ↗</button></div>
<div class="notice"><b>DATA FEED NOTICE:</b> Initial build uses Yahoo Finance public data, not Pepperstone or MT5. Coverage and delays vary by pair. Unsupported pairs are shown as unavailable — no synthetic prices. Render's free service may sleep.</div>
<div class="grid"><div class="card"><div class="k">Watchlist</div><div class="v">{{ symbols_count }}</div></div><div class="card"><div class="k">Available</div><div class="v" id="available">—</div></div><div class="card"><div class="k">Unavailable</div><div class="v" id="unavailable">—</div></div><div class="card"><div class="k">Timeframe</div><div class="v">15M</div></div></div>
<div class="toolbar"><div><b>Ranked opportunities</b><div class="sub" id="scanstate">Awaiting first scan.</div></div><input id="filter" placeholder="Filter pair or pressure state…" oninput="filterRows()"></div>
<div class="panel"><div class="panelhead"><b>PRESSURE MATRIX</b><span class="muted" id="source">Yahoo Finance · 15m</span></div><div class="scroll"><table><thead><tr><th>Pair</th><th>Rating</th><th>Direction</th><th>DI Pressure State</th><th>+DI / EMA</th><th>−DI / EMA</th><th>ADX</th><th>Push</th><th>Efficiency</th><th>Score</th></tr></thead><tbody id="rows"><tr><td colspan="10" class="empty">Run a scan to load market data.</td></tr></tbody></table></div></div>
<div class="foot">DI length 10 · DI EMA 5 (separate +DI and −DI averages) · ADX smoothing 7. Strong Developing is a rule-based classification, not a probability. Verify candles and spreads on your broker before trading. No auto-trading.</div>
</main>
<script>
let allRows=[];
function esc(s){return String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
function rowHtml(x){const up=x.direction==="BULLISH";const c=up?"up":"down";return '<tr><td class="pair">'+esc(x.symbol)+'</td><td><span class="pill">'+esc(x.classification)+'</span></td><td class="'+c+'">'+(up?'▲ BUY':'▼ SELL')+'</td><td>'+esc(x.pressure_state)+'</td><td>'+x.plus_di.toFixed(1)+' / '+x.plus_di_ema.toFixed(1)+'</td><td>'+x.minus_di.toFixed(1)+' / '+x.minus_di_ema.toFixed(1)+'</td><td>'+x.adx.toFixed(1)+' '+(x.adx_rising?'↗':'↘')+'</td><td>'+esc(x.push_state)+'</td><td>'+(x.directional_efficiency*100).toFixed(0)+'%</td><td><b>'+x.score+'</b></td></tr>';}
function filterRows(){const q=document.getElementById('filter').value.toLowerCase();const rows=allRows.filter(x=>(x.symbol+' '+x.pressure_state+' '+x.classification).toLowerCase().includes(q));document.getElementById('rows').innerHTML=rows.length?rows.map(rowHtml).join(''):'<tr><td colspan="10" class="empty">No matching pairs.</td></tr>';}
async function runScan(){const b=document.getElementById('scan');b.disabled=true;b.textContent='SCANNING…';document.getElementById('scanstate').textContent='Requesting completed 15-minute candles…';try{await fetch('/api/radar');let d;do{await new Promise(resolve=>setTimeout(resolve,2500));const r=await fetch('/api/results');d=await r.json();document.getElementById('scanstate').textContent=d.running?'Scanning pairs in background…':('Scanned '+d.scanned+' pairs · '+d.available+' returned data · '+d.unavailable+' unavailable');}while(d.running);if(d.error)throw new Error(d.error);allRows=d.results||[];document.getElementById('available').textContent=d.available;document.getElementById('unavailable').textContent=d.unavailable;document.getElementById('source').textContent=d.data_source;filterRows();}catch(e){document.getElementById('scanstate').textContent='Scan error: '+e.message;}finally{b.disabled=false;b.textContent='SCAN 55 PAIRS ↗';}}
</script></body></html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
