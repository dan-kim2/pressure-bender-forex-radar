"""Pepperstone candles through the cTrader Open API (JSON over WebSocket)."""
from __future__ import annotations

import itertools
import json
import os
import time

import pandas as pd

M15 = 7
APP_AUTH, ACCOUNT_AUTH, SYMBOLS, TRENDBARS, ACCOUNTS = 2100, 2102, 2114, 2137, 2149
ERRORS, HEARTBEAT = (50, 2142), 51


def bars_to_frame(bars: list, now_ms: int) -> pd.DataFrame:
    """Decode cTrader bars (low + deltas, 1/100000 units); drop the forming bar."""
    rows, index = [], []
    for bar in sorted(bars, key=lambda b: int(b["utcTimestampInMinutes"])):
        opened = int(bar["utcTimestampInMinutes"]) * 60_000
        if opened + 900_000 > now_ms:
            continue
        low = int(bar["low"])
        rows.append({k: (low + int(bar.get(d, 0))) / 100_000 for k, d in
                     (("Open", "deltaOpen"), ("High", "deltaHigh"), ("Close", "deltaClose"))}
                    | {"Low": low / 100_000})
        index.append(pd.Timestamp(opened, unit="ms", tz="UTC"))
    return pd.DataFrame(rows, index=index)


class CTraderFeed:
    """One authorised connection, reused for a whole scan."""

    def __enter__(self):
        import websocket

        names = ("CTRADER_CLIENT_ID", "CTRADER_CLIENT_SECRET", "CTRADER_ACCESS_TOKEN")
        missing = [n for n in names if not os.getenv(n)]
        if missing:
            raise RuntimeError("Missing Render environment variables: " + ", ".join(missing))
        client_id, secret, token = (os.environ[n].strip() for n in names)
        live = os.getenv("CTRADER_HOST", "demo").strip().lower() == "live"
        self._ids = itertools.count(1)
        self._last_history = 0.0
        self.ws = websocket.create_connection(
            f"wss://{'live' if live else 'demo'}.ctraderapi.com:5036", timeout=20)
        try:
            self._call(APP_AUTH, {"clientId": client_id, "clientSecret": secret})
            self.account = self._pick_account(token, live)
            self._call(ACCOUNT_AUTH, {"ctidTraderAccountId": self.account, "accessToken": token})
            listed = self._call(SYMBOLS, {"ctidTraderAccountId": self.account}).get("symbol", [])
            self.symbols = {s["symbolName"].upper().replace("/", ""): int(s["symbolId"])
                            for s in listed if s.get("symbolName")}
        except Exception:
            self.ws.close()
            raise
        return self

    def __exit__(self, *exc):
        self.ws.close()

    def _pick_account(self, token: str, live: bool) -> int:
        wanted = os.getenv("CTRADER_ACCOUNT_ID", "").strip()
        if wanted:
            return int(wanted)
        found = self._call(ACCOUNTS, {"accessToken": token}).get("ctidTraderAccount", [])
        for account in found:
            if bool(account.get("isLive")) == live:
                return int(account["ctidTraderAccountId"])
        raise RuntimeError("The access token has no matching cTrader account.")

    def _call(self, payload_type: int, payload: dict) -> dict:
        msg_id = str(next(self._ids))
        self.ws.send(json.dumps({"clientMsgId": msg_id, "payloadType": payload_type, "payload": payload}))
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            message = json.loads(self.ws.recv())
            kind = message.get("payloadType")
            if kind == HEARTBEAT:
                continue
            body = message.get("payload", {})
            if kind in ERRORS and message.get("clientMsgId") in (msg_id, None):
                raise RuntimeError(f"cTrader: {body.get('errorCode')} {body.get('description', '')}".strip())
            if message.get("clientMsgId") == msg_id:
                return body
        raise TimeoutError("cTrader did not answer in time.")

    def candles(self, symbol: str) -> pd.DataFrame:
        if symbol not in self.symbols:
            raise ValueError("Pair is not offered on this Pepperstone account.")
        # cTrader allows 5 history requests per second.
        time.sleep(max(0.0, 0.25 - (time.monotonic() - self._last_history)))
        self._last_history = time.monotonic()
        now_ms = int(time.time() * 1000)
        body = self._call(TRENDBARS, {
            "ctidTraderAccountId": self.account, "symbolId": self.symbols[symbol], "period": M15,
            "fromTimestamp": now_ms - 7 * 86_400_000, "toTimestamp": now_ms, "count": 200})
        return bars_to_frame(body.get("trendbar", []), now_ms)
