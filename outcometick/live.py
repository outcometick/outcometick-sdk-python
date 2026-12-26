"""Live stream client: ``outcometick.live``. Follows the first server that answers, moves to the
next one when a connection is lost, and keeps the order books for you.

    pip install 'outcometick[live]'

    import asyncio
    from outcometick.live import LiveStream

    async def main():
        live = LiveStream(venue="polymarket")                 # key from OT_LIVE_KEY
        async for m in live.stream(assets=["BTC"], intervals=["5m"], channels=["book", "trades"]):
            if m["type"] in ("snapshot", "delta"):
                book = live.books[m["market"]]
                print(book.market, book.bids()[:1], book.asks()[:1])

    asyncio.run(main())

Like the data client it is not for strategies: the sandbox has no network and rejects this
import. The protocol is docs/specs/live-stream.md.
"""

import asyncio
import json
import os
import random
import socket
import time
import uuid
from decimal import Decimal
from urllib.parse import urlsplit
from urllib.request import getproxies

try:
    from websockets.asyncio.client import connect
    from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException
except ImportError as e:
    raise ImportError("outcometick.live needs websockets 13 or newer: pip install 'outcometick[live]'") from e

__all__ = ("LiveStream", "LiveBook", "StreamRefused")

# The server ended the connection for good: reconnecting would only repeat it, and for
# "replaced" two programs sharing a key would keep throwing each other out.
FATAL = {"replaced", "revoked", "expired", "too_many_requests"}
MAX_BACKOFF = 15.0
OPEN_TIMEOUT = 10
STABLE = 30.0  # a connection that lasted this long clears the backoff


def backoff(rounds):
    # the exponent is capped first: after days of outage 2 ** rounds no longer fits a float
    return min(0.25 * 2 ** min(rounds, 10), MAX_BACKOFF) * random.uniform(0.75, 1.25)


class StreamRefused(Exception):
    """The key was refused, or the server ended the connection for good."""


class LiveBook:
    """One market's Up order book. The Down book is its exact mirror: see down_bids/down_asks."""

    def __init__(self, market):
        self.market, self.seq, self._bids, self._asks = market, 0, {}, {}

    def _set(self, m):
        for side, levels in ((self._bids, m["bids"]), (self._asks, m["asks"])):
            for price, size in levels:
                price, size = Decimal(price), Decimal(size)
                if size:
                    side[price] = size
                else:
                    side.pop(price, None)
        self.seq = m["seq"]

    def bids(self):
        return sorted(self._bids.items(), reverse=True)

    def asks(self):
        return sorted(self._asks.items())

    def down_bids(self):
        return [(1 - p, s) for p, s in self.asks()]

    def down_asks(self):
        return [(1 - p, s) for p, s in self.bids()]


VENUES = ("polymarket", "predict", "kalshi")


def venue_url(venue):
    """A venue's stream. The name lists every node of that venue; see pick_address."""
    return f"wss://live-{venue}.outcometick.com/v1/stream"


def pick_address(addresses, last_failed=None, rnd=random.random):
    """Which of a name's addresses to connect to: a random one, so clients spread over the nodes,
    and not the one that just failed when there is another, so a dead node costs one attempt."""
    rest = [a for a in addresses if a != last_failed] or list(addresses)
    return rest[int(rnd() * len(rest))]


class LiveStream:
    def __init__(self, urls=None, key=None, client_id=None, venue=None):
        """Pass venue= (its host lists every node) or urls=.

        client_id names this program to the connection limit: a new connection takes the place
        of the old one with the same id. With several programs on one key, give each its own fixed
        id, or restarting one can end another. The default is random and only covers reconnects."""
        if urls is None and venue in VENUES:
            urls = [venue_url(venue)]
        if not urls or isinstance(urls, str):
            raise ValueError(f"pass venue= (one of {', '.join(VENUES)}) or urls= as a list")
        self.urls, self.key = list(urls), key or os.environ.get("OT_LIVE_KEY")
        if not self.key:
            raise ValueError("no live key: pass key= or set OT_LIVE_KEY")
        self._id = client_id or uuid.uuid4().hex
        self.markets = {}  # slug -> market message
        self.books = {}  # slug -> LiveBook; only books that are correct right now

    async def stream(self, assets=None, intervals=None, channels=None):
        """Yield every message, across reconnects. {"type": "disconnected"} marks a lost
        connection: books are empty until their next snapshot, and trades in between are missed."""
        request = {"op": "subscribe", "assets": assets, "intervals": intervals, "channels": channels}
        request = json.dumps({k: v for k, v in request.items() if v is not None})
        attempt = failures = 0
        failed_at = None
        while True:
            url = self.urls[attempt % len(self.urls)]
            attempt += 1
            reason, opened = "", None
            # The name is resolved again for every connection and one address is picked from all
            # it lists: a node added to the name starts taking clients, a node removed stops, and
            # a node that just failed is passed over. TLS still checks the name in the URL.
            target, at = {}, None
            try:
                # Behind a proxy the address is the proxy's business: newer versions of the
                # library connect through the one in the environment and take no host of ours.
                if getproxies():
                    raise OSError("proxy configured")
                u = urlsplit(url)
                port = u.port or (443 if u.scheme == "wss" else 80)
                infos = await asyncio.get_running_loop().getaddrinfo(u.hostname, port, type=socket.SOCK_STREAM)
                at = pick_address(sorted({i[4][0] for i in infos}), failed_at)
                target = {"host": at, "port": port}
            except OSError:
                at = None  # let connect() report the failure in its own words
            try:
                async with connect(
                    url,
                    **target,
                    additional_headers={"Authorization": f"Bearer {self.key}", "X-Client-Id": self._id},
                    max_size=None,
                    open_timeout=OPEN_TIMEOUT,
                    ping_interval=20,
                    ping_timeout=20,
                ) as ws:
                    opened = time.monotonic()
                    await ws.send(request)
                    async for data in ws:
                        m = json.loads(data)
                        if not self._apply(m):
                            reason = "sequence gap"
                            break
                        yield m
            except InvalidStatus as e:
                if e.response.status_code == 401:
                    raise StreamRefused("the key was refused (invalid, revoked or expired)") from None
                reason = f"HTTP {e.response.status_code}"
            except ConnectionClosed as e:
                reason = e.rcvd.reason if e.rcvd else ""
            except (OSError, asyncio.TimeoutError, WebSocketException) as e:  # 3.10: not the built-in one
                reason = type(e).__name__
            finally:
                # Nothing from this connection may be mixed with the next one's.
                self.books.clear()
                self.markets.clear()
            failed_at = at
            if reason in FATAL:
                raise StreamRefused(f"the server ended the connection: {reason}")
            if opened is not None and time.monotonic() - opened >= STABLE:
                failures = 0
            # The first retry is immediate: with a second server that is the failover.
            wait = backoff(failures // len(self.urls)) if failures else 0
            failures += 1
            yield {"type": "disconnected", "url": url, "reason": reason}
            await asyncio.sleep(wait)

    def _apply(self, m):
        """Update markets and books; False when a change is missing."""
        kind, slug = m["type"], m.get("market")
        if kind == "market":
            if m["status"] == "closed":
                self.markets.pop(slug, None)
                self.books.pop(slug, None)
            else:
                self.markets[slug] = m
        elif kind == "snapshot":
            self.books[slug] = book = LiveBook(slug)
            book._set(m)
        elif kind == "delta" and slug in self.books:
            book = self.books[slug]
            if m["first_seq"] != book.seq + 1:
                return False
            book._set(m)
        elif kind == "stale":
            self.books.pop(slug, None)
        return True
