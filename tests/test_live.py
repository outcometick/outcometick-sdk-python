import asyncio
import json
import unittest
import unittest.mock

try:
    from websockets.asyncio.server import serve
except ImportError:
    raise unittest.SkipTest("websockets is not installed (pip install 'outcometick[live]')")

from outcometick.live import LiveStream, StreamRefused, backoff

SNAP = {"type": "snapshot", "market": "btc", "epoch": "e", "seq": 1, "bids": [["0.4", "1"]], "asks": [["0.6", "2"]]}


class LiveTest(unittest.IsolatedAsyncioTestCase):
    async def serve(self, *messages, close=None):
        self.n = 0

        async def handler(ws):
            self.n += 1
            await ws.recv()
            for m in messages:
                await ws.send(json.dumps(m))
            if close:
                await ws.close(*close)
            await ws.wait_closed()

        server = await serve(handler, "127.0.0.1", 0)
        self.addCleanup(server.close)
        return "ws://127.0.0.1:%d" % server.sockets[0].getsockname()[1]

    async def test_a_dropping_server_is_not_hammered(self):
        live = LiveStream([await self.serve(SNAP, close=(1012, "restarting"))], "k")

        async def follow():
            async for m in live.stream():
                self.assertEqual(bool(live.books), m["type"] == "snapshot")

        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(follow(), 2)
        self.assertTrue(3 <= self.n <= 5, self.n)

    async def test_a_server_that_never_answers_is_retried(self):
        async def silent(_reader, writer):
            await asyncio.sleep(1)
            writer.close()

        server = await asyncio.start_server(silent, "127.0.0.1", 0)
        self.addCleanup(server.close)
        url = "ws://127.0.0.1:%d" % server.sockets[0].getsockname()[1]
        with unittest.mock.patch("outcometick.live.OPEN_TIMEOUT", 0.05):
            async for m in LiveStream([url], "k").stream():
                self.assertEqual(m["type"], "disconnected")
                break

    async def test_a_key_is_required(self):
        with unittest.mock.patch.dict("os.environ", {"OT_LIVE_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "OT_LIVE_KEY"):
                LiveStream(["ws://x"])

    async def test_backoff_survives_a_long_outage(self):
        self.assertLessEqual(backoff(100_000), 15 * 1.25)

    async def test_a_missing_change_is_not_shown(self):
        gap = {"type": "delta", "market": "btc", "first_seq": 3, "seq": 3, "bids": [], "asks": []}
        live = LiveStream([await self.serve(SNAP, gap)], "k")
        kinds = []
        async for m in live.stream():
            kinds.append(m["type"])
            if len(kinds) == 3:
                break
        self.assertEqual(kinds, ["snapshot", "disconnected", "snapshot"])

    async def test_a_final_reason_raises(self):
        for reason in ("replaced", "revoked", "expired"):
            live = LiveStream([await self.serve(SNAP, close=(1008, reason))], "k")
            with self.assertRaisesRegex(StreamRefused, reason):
                async for _ in live.stream():
                    pass
            self.assertEqual(self.n, 1)


if __name__ == "__main__":
    unittest.main()


class NodesTest(unittest.TestCase):
    def test_venue_names_its_host(self):
        from outcometick.live import venue_url
        self.assertEqual(venue_url("kalshi"), "wss://live-kalshi.outcometick.com/v1/stream")
        self.assertEqual(LiveStream(venue="predict", key="k").urls, ["wss://live-predict.outcometick.com/v1/stream"])
        with self.assertRaises(ValueError):
            LiveStream(key="k")
        with self.assertRaises(ValueError):
            LiveStream(venue="nowhere", key="k")

    def test_pick_address_spreads_and_skips_the_failed_node(self):
        from outcometick.live import pick_address
        nodes = ["10.0.0.1", "10.0.0.2", "10.0.0.3"]
        self.assertEqual({pick_address(nodes) for _ in range(300)}, set(nodes))
        for _ in range(100):
            self.assertNotEqual(pick_address(nodes, "10.0.0.2"), "10.0.0.2")
        self.assertEqual(pick_address(nodes, None, lambda: 0), "10.0.0.1")
        self.assertEqual(pick_address(nodes, None, lambda: 0.999), "10.0.0.3")
        self.assertEqual(pick_address(["10.0.0.1"], "10.0.0.1"), "10.0.0.1")
        self.assertEqual(pick_address(["10.0.0.9", "10.0.0.9"], "10.0.0.9"), "10.0.0.9")

    def test_no_address_of_ours_behind_a_proxy(self):
        # the library connects through the proxy in the environment and refuses a host of ours
        import inspect
        from outcometick import live
        src = inspect.getsource(live.LiveStream.stream)
        self.assertLess(src.index("getproxies()"), src.index("getaddrinfo"))
