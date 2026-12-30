"""15-minute DI/ADX pressure engine. Uses closed candles only."""
from __future__ import annotations

import numpy as np
import pandas as pd

TIMEFRAME_MINUTES = 15
DI_LENGTH = 10
ADX_SMOOTHING = 7
DI_EMA_LENGTH = 5


def _wilder(series: pd.Series, length: int) -> pd.Series:
    # Wilder RMA with an SMA seed over the first length valid observations.
    clean = series.astype(float)
    valid = clean.dropna()
    out = pd.Series(np.nan, index=clean.index, dtype=float)
    if len(valid) < length:
        return out
    seed_index = valid.index[length - 1]
    previous = float(valid.iloc[:length].mean())
    out.loc[seed_index] = previous
    for idx, value in valid.iloc[length:].items():
        previous = (previous * (length - 1) + float(value)) / length
        out.loc[idx] = previous
    return out


def analyze_ohlc(frame: pd.DataFrame, symbol: str = "UNKNOWN") -> dict:
    required = {"High", "Low", "Close"}
    if frame is None or len(frame) < 40 or not required.issubset(frame.columns):
        raise ValueError("At least 40 valid 15-minute OHLC candles are required.")

    data = frame.copy()
    for col in ("High", "Low", "Close"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["High", "Low", "Close"])
    if len(data) < 40:
        raise ValueError("Insufficient valid candles after cleaning.")

    high, low, close = data["High"], data["Low"], data["Close"]
    prev_close = close.shift(1)
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=data.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=data.index,
    )
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    atr = _wilder(tr, DI_LENGTH)
    plus_di = 100.0 * _wilder(plus_dm, DI_LENGTH) / atr.replace(0, np.nan)
    minus_di = 100.0 * _wilder(minus_dm, DI_LENGTH) / atr.replace(0, np.nan)
    plus_ema = plus_di.ewm(span=DI_EMA_LENGTH, adjust=False, min_periods=DI_EMA_LENGTH).mean()
    minus_ema = minus_di.ewm(span=DI_EMA_LENGTH, adjust=False, min_periods=DI_EMA_LENGTH).mean()

    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    adx = _wilder(dx, ADX_SMOOTHING)

    # Efficiency ratio: net directional displacement / total path travelled.
    net_move = close - close.shift(8)
    path = close.diff().abs().rolling(8).sum().replace(0, np.nan)
    efficiency = (net_move.abs() / path).clip(0, 1)

    values = pd.DataFrame({
        "plus_di": plus_di, "minus_di": minus_di,
        "plus_ema": plus_ema, "minus_ema": minus_ema,
        "adx": adx, "efficiency": efficiency,
    }).dropna()
    if len(values) < 3:
        raise ValueError("Indicator warm-up incomplete.")

    now, prev = values.iloc[-1], values.iloc[-2]
    gap = float(now.plus_di - now.minus_di)
    prev_gap = float(prev.plus_di - prev.minus_di)
    dominant_up = now.plus_di >= now.minus_di
    direction = "BULLISH" if dominant_up else "BEARISH"
    dominant = now.plus_di if dominant_up else now.minus_di
    opposing = now.minus_di if dominant_up else now.plus_di
    dominant_ema = now.plus_ema if dominant_up else now.minus_ema
    opposing_ema = now.minus_ema if dominant_up else now.plus_ema
    dominant_rising = dominant > dominant_ema
    opposition_fading = opposing < opposing_ema
    adx_rising = now.adx > prev.adx
    gap_expanding = abs(gap) > abs(prev_gap)
    acceleration = "ACCELERATING" if gap_expanding and dominant_rising else (
        "DECELERATING" if not gap_expanding else "MIXED"
    )

    if dominant_rising and opposition_fading:
        pressure_state = "BUY COMMITTED" if dominant_up else "SELL COMMITTED"
    elif dominant_rising and not opposition_fading:
        pressure_state = "BUY PRESSURE + OPPOSITION" if dominant_up else "SELL PRESSURE + OPPOSITION"
    elif not dominant_rising and not opposition_fading:
        pressure_state = "HANDOVER / CONTESTED"
    else:
        pressure_state = "WEAKENING / UNCOMMITTED"

    # A transparent heuristic ranking score, not a probability.
    score = 0
    score += 30 if dominant_rising and opposition_fading else 16 if dominant_rising else 0
    score += 20 if now.adx >= 23 and adx_rising else 12 if now.adx >= 20 else 0
    score += 20 if gap_expanding and dominant_rising else 8 if dominant_rising else 0
    score += int(round(float(now.efficiency) * 20))
    score -= 15 if not opposition_fading else 0
    score = max(0, min(100, score))

    if pressure_state in ("BUY COMMITTED", "SELL COMMITTED") and now.adx >= 23 and adx_rising and now.efficiency >= 0.35 and gap_expanding:
        classification = "STRONG DEVELOPING"
    elif pressure_state in ("BUY COMMITTED", "SELL COMMITTED") and now.adx >= 18:
        classification = "DEVELOPING — WATCH"
    elif pressure_state == "HANDOVER / CONTESTED":
        classification = "CONTESTED"
    else:
        classification = "WEAK / NO CONFIRMATION"

    timestamp = data.index[-1]
    if hasattr(timestamp, "isoformat"):
        timestamp = timestamp.isoformat()

    return {
        "symbol": symbol,
        "timeframe": "15m",
        "direction": direction,
        "classification": classification,
        "score": score,
        "pressure_state": pressure_state,
        "plus_di": round(float(now.plus_di), 2),
        "plus_di_ema": round(float(now.plus_ema), 2),
        "minus_di": round(float(now.minus_di), 2),
        "minus_di_ema": round(float(now.minus_ema), 2),
        "dominant_di": round(float(dominant), 2),
        "dominant_di_ema": round(float(dominant_ema), 2),
        "opposing_di": round(float(opposing), 2),
        "opposing_di_ema": round(float(opposing_ema), 2),
        "di_gap": round(gap, 2),
        "adx": round(float(now.adx), 2),
        "adx_rising": bool(adx_rising),
        "push_state": acceleration,
        "directional_efficiency": round(float(now.efficiency), 3),
        "opposition_fading": bool(opposition_fading),
        "dominant_committed": bool(dominant_rising),
        "candle_time": str(timestamp),
        "candles_used": int(len(data)),
    }
