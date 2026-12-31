from ctrader_feed import bars_to_frame


def test_decodes_prices_and_drops_forming_bar():
    bar = {"low": 108000, "deltaOpen": 10, "deltaHigh": 50, "deltaClose": 30}
    frame = bars_to_frame([bar | {"utcTimestampInMinutes": 0}, bar | {"utcTimestampInMinutes": 15}],
                          now_ms=1_000_000)
    assert len(frame) == 1
    assert frame.iloc[0].to_dict() == {"Open": 1.0801, "High": 1.0805, "Close": 1.0803, "Low": 1.08}
