# Pressure Bender — Forex Radar AI

A mobile-first, analysis-only Forex radar. The first release scans a fixed watchlist on **15-minute candles** and reports DI commitment, DI pressure state, ADX trend strength, push acceleration, directional efficiency and opposing pressure.

## Important data honesty
The initial adapter uses Yahoo Finance's public chart feed via `yfinance`. It is **not a Pepperstone/MT5 feed**, is not guaranteed real-time, and may not support every exotic cross. Unsupported or stale symbols are marked unavailable — never filled with invented prices. Render's free web service may sleep when idle, so this is not a guaranteed always-on scanner.

## Deploy to Render
1. Push this repository to GitHub.
2. In Render, create **New → Web Service**, connect this repo.
3. Render detects `render.yaml`; use the free instance if available.
4. Build: `pip install -r requirements.txt`
5. Start: `gunicorn app:app`

## Local run
```bash
pip install -r requirements.txt
python app.py
```

## API
- `GET /health` — health check
- `GET /api/symbols` — watchlist
- `GET /api/radar` — scan supported symbols
- `GET /api/analyze/<SYMBOL>` — analyse one symbol
- `GET /api/status` — data-source and engine status

## Engine settings
- Timeframe: 15 minutes
- +DI / -DI length: 10
- ADX smoothing: 7
- Separate EMA for +DI and -DI: 5
- Closed-candle analysis only

This is a research tool, not a trading signal service. Scores are rule-based prioritisation, not proven probabilities or guaranteed outcomes. Validate every setup on your broker chart before acting.
