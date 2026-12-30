import numpy as np
import pandas as pd

from engine import analyze_ohlc
from symbols import SYMBOLS


def test_watchlist_has_55_unique_symbols():
    assert len(SYMBOLS) == 55
    assert len(set(SYMBOLS)) == 55


def test_engine_returns_di_pressure_and_ema_fields():
    n = 160
    x = np.arange(n, dtype=float)
    close = 1.05 + x * 0.0002 + np.sin(x / 5) * 0.0003
    frame = pd.DataFrame({
        "High": close + 0.0005,
        "Low": close - 0.0005,
        "Close": close,
    }, index=pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC"))
    result = analyze_ohlc(frame, "EURUSD")
    required = {
        "pressure_state", "plus_di", "plus_di_ema", "minus_di", "minus_di_ema",
        "dominant_di", "dominant_di_ema", "adx", "push_state",
        "directional_efficiency", "classification", "score",
    }
    assert required.issubset(result)
    assert result["timeframe"] == "15m"
    assert 0 <= result["score"] <= 100
    assert 0 <= result["directional_efficiency"] <= 1
