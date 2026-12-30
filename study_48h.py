"""Two-day repeatability study for eight FX pairs using closed 15-minute candles."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timezone
import numpy as np
import pandas as pd
import yfinance as yf

PAIRS = ["NZDUSD", "GBPUSD", "AUDUSD", "EURUSD", "USDCHF", "EURJPY", "USDCAD", "USDJPY"]
DI_LENGTH = 10
DI_EMA = 5
ADX_LENGTH = 7
MIN_TREND_BARS = 3


def _rma(s: pd.Series, length: int) -> pd.Series:
    out = pd.Series(np.nan, index=s.index, dtype=float)
    valid = s.dropna()
    if len(valid) < length:
        return out
    seed_idx = valid.index[length - 1]
    prev = float(valid.iloc[:length].mean())
    out.loc[seed_idx] = prev
    for idx, val in valid.iloc[length:].items():
        prev = (prev * (length - 1) + float(val)) / length
        out.loc[idx] = prev
    return out


def _normalize(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise ValueError("No candles returned by Yahoo Finance.")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.loc[:, ~raw.columns.duplicated()].copy()
    raw.index = pd.DatetimeIndex(raw.index)
    raw.index = raw.index.tz_localize("UTC") if raw.index.tz is None else raw.index.tz_convert("UTC")
    return raw.sort_index()


def _analyse_pair(pair: str, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    ticker = pair + "=X"
    try:
        # Fetch extra warm-up candles so DI/ADX values at the start of the study are seeded.
        raw = yf.download(ticker, period="5d", interval="15m", auto_adjust=False,
                          progress=False, threads=False, timeout=20)
        data = _normalize(raw)
        required = ["High", "Low", "Close"]
        if not set(required).issubset(data.columns):
            raise ValueError("OHLC columns missing from source.")
        data[required] = data[required].apply(pd.to_numeric, errors="coerce")
        # Yahoo labels bars by opening time. At time T, only bars opened by floor(T/15m)-15m are closed.
        now = pd.Timestamp.now(tz="UTC")
        last_closed_open = now.floor("15min") - pd.Timedelta(minutes=15)
        data = data.loc[data.index <= last_closed_open].dropna(subset=required).copy()
        if len(data) < 40:
            raise ValueError(f"Only {len(data)} completed candles; at least 40 required.")

        h, l, c = data["High"], data["Low"], data["Close"]
        up, down = h.diff(), -l.diff()
        plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=data.index)
        minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=data.index)
        prev_c = c.shift(1)
        tr = pd.concat([(h-l), (h-prev_c).abs(), (l-prev_c).abs()], axis=1).max(axis=1)
        atr = _rma(tr, DI_LENGTH)
        plus_di = 100 * _rma(plus_dm, DI_LENGTH) / atr.replace(0, np.nan)
        minus_di = 100 * _rma(minus_dm, DI_LENGTH) / atr.replace(0, np.nan)
        plus_ema = plus_di.ewm(span=DI_EMA, adjust=False, min_periods=DI_EMA).mean()
        minus_ema = minus_di.ewm(span=DI_EMA, adjust=False, min_periods=DI_EMA).mean()
        denom = (plus_di + minus_di).replace(0, np.nan)
        dx = 100 * (plus_di - minus_di).abs() / denom
        adx = _rma(dx, ADX_LENGTH)
        efficiency = (c - c.shift(8)).abs() / c.diff().abs().rolling(8).sum().replace(0, np.nan)
        adx_rising = adx.diff() > 0
        # Require commitment, ADX >= 23, directional efficiency >= 0.30,
        # and ADX rising in at least 2 of the last 3 completed candles.
        rise_confirm = adx_rising.rolling(3, min_periods=3).sum() >= 2
        bull = (plus_di > plus_ema) & (minus_di < minus_ema) & (plus_di > minus_di)
        bear = (minus_di > minus_ema) & (plus_di < plus_ema) & (minus_di > plus_di)
        common = (adx >= 23) & (efficiency >= 0.30) & rise_confirm
        state = pd.Series(np.where(bull & common, "BULLISH",
                          np.where(bear & common, "BEARISH", "")), index=data.index)
        study = pd.DataFrame({
            "state": state, "plus_di": plus_di, "plus_ema": plus_ema,
            "minus_di": minus_di, "minus_ema": minus_ema,
            "adx": adx, "efficiency": efficiency,
        }).loc[(data.index >= start) & (data.index < end)]
        study = study.dropna(subset=["adx", "efficiency"])
        study = study.loc[study.index >= start]
        # Segment contiguous directional states; discard one/two-candle bursts.
        segments = []
        active = None
        for ts, row in study.iterrows():
            direction = row["state"] if row["state"] else None
            if direction != (active["direction"] if active else None):
                if active and active["bars"] >= MIN_TREND_BARS:
                    segments.append(active)
                active = None
                if direction:
                    active = {"direction": direction, "start": ts, "end": ts,
                              "bars": 1, "adx_values": [float(row["adx"])],
                              "plus_di": [float(row["plus_di"])], "minus_di": [float(row["minus_di"])]}
            elif direction and active:
                active["end"] = ts
                active["bars"] += 1
                active["adx_values"].append(float(row["adx"]))
                active["plus_di"].append(float(row["plus_di"]))
                active["minus_di"].append(float(row["minus_di"]))
        if active and active["bars"] >= MIN_TREND_BARS:
            segments.append(active)

        def local(ts):
            return ts.tz_convert("Africa/Nairobi").strftime("%Y-%m-%d %H:%M")
        out = []
        for seg in segments:
            out.append({
                "pair": pair, "direction": seg["direction"],
                "start_eat": local(seg["start"]),
                "end_eat": local(seg["end"] + pd.Timedelta(minutes=15)),
                "start_utc": seg["start"].isoformat(),
                "end_utc": (seg["end"] + pd.Timedelta(minutes=15)).isoformat(),
                "bars": seg["bars"], "duration_minutes": seg["bars"] * 15,
                "avg_adx": round(float(np.mean(seg["adx_values"])), 2),
                "max_adx": round(float(np.max(seg["adx_values"])), 2),
                "avg_plus_di": round(float(np.mean(seg["plus_di"])), 2),
                "avg_minus_di": round(float(np.mean(seg["minus_di"])), 2),
            })
        return {"pair": pair, "status": "available", "candles": len(study), "segments": out}
    except Exception as exc:
        return {"pair": pair, "status": "unavailable", "reason": str(exc)[:200], "segments": []}


def run_48h_study() -> dict:
    now = pd.Timestamp.now(tz="UTC")
    # Use the last fully closed 15-minute boundary as the study endpoint.
    end = now.floor("15min")
    start = end - pd.Timedelta(hours=48)
    midpoint = start + pd.Timedelta(hours=24)
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(_analyse_pair, pair, start, end): pair for pair in PAIRS}
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda x: PAIRS.index(x["pair"]))
    segments = [s for r in results for s in r["segments"]]
    day1 = [s for s in segments if pd.Timestamp(s["start_utc"]) < midpoint]
    day2 = [s for s in segments if pd.Timestamp(s["start_utc"]) >= midpoint]

    def minute_of_day(s):
        return pd.Timestamp(s["start_utc"]).tz_convert("Africa/Nairobi").hour * 60 + pd.Timestamp(s["start_utc"]).tz_convert("Africa/Nairobi").minute

    recurring = []
    for pair in PAIRS:
        a = [s for s in day1 if s["pair"] == pair]
        b = [s for s in day2 if s["pair"] == pair]
        for x in a:
            for y in b:
                delta = abs(minute_of_day(x) - minute_of_day(y))
                delta = min(delta, 1440 - delta)
                if x["direction"] == y["direction"] and delta <= 30:
                    recurring.append({
                        "pair": pair, "direction": x["direction"],
                        "day1_start_eat": x["start_eat"], "day1_end_eat": x["end_eat"],
                        "day2_start_eat": y["start_eat"], "day2_end_eat": y["end_eat"],
                        "time_of_day_difference_minutes": int(delta),
                        "day1_avg_adx": x["avg_adx"], "day2_avg_adx": y["avg_adx"],
                    })
    # Rank local clock-hour bins by how many distinct pairs were trending in each day.
    hourly = []
    for hour in range(24):
        per_day = []
        for day_segments in (day1, day2):
            pairs = set()
            for s in day_segments:
                ts = pd.Timestamp(s["start_utc"]).tz_convert("Africa/Nairobi")
                if ts.hour == hour:
                    pairs.add(s["pair"])
            per_day.append(len(pairs))
        if per_day[0] or per_day[1]:
            hourly.append({"hour_eat": f"{hour:02d}:00-{(hour+1)%24:02d}:00",
                           "day1_pairs": per_day[0], "day2_pairs": per_day[1],
                           "repeat_score": min(per_day), "total_pair_hours": sum(per_day)})
    hourly.sort(key=lambda x: (x["repeat_score"], x["total_pair_hours"]), reverse=True)
    return {
        "status": "complete" if all(r["status"] == "available" for r in results) else "partial",
        "data_source": "Yahoo Finance public chart feed via yfinance (not Pepperstone/MT5)",
        "timeframe": "15m", "timezone": "Africa/Nairobi (EAT)",
        "method": {"DI_length": DI_LENGTH, "DI_EMA": DI_EMA, "ADX_smoothing": ADX_LENGTH,
                   "minimum_consecutive_candles": MIN_TREND_BARS, "minimum_ADX": 23,
                   "minimum_directional_efficiency": 0.30, "ADX_rising": "at least 2 of last 3 closed candles"},
        "window": {"start_utc": start.isoformat(), "end_utc": end.isoformat(),
                   "day1_start_eat": start.tz_convert("Africa/Nairobi").isoformat(),
                   "day1_end_eat": midpoint.tz_convert("Africa/Nairobi").isoformat(),
                   "day2_start_eat": midpoint.tz_convert("Africa/Nairobi").isoformat(),
                   "day2_end_eat": end.tz_convert("Africa/Nairobi").isoformat()},
        "pairs": results, "recurring_same_pair_windows": recurring,
        "ranked_hourly_overlap": hourly,
        "cross_market_segments": segments,
        "limitations": ["Dukascopy/Pepperstone/TradingView feeds can differ; this study uses Yahoo Finance candles.",
                        "A trend segment is a rule-based historical classification, not a trade signal or guarantee.",
                        "If Yahoo does not return enough candles for a pair, that pair is explicitly unavailable."]
    }
