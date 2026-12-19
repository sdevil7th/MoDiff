"""Exercise the local approval page with the real HTTP boundary in place."""

import tempfile
import unittest

from aiohttp.test_utils import TestClient, TestServer

from modiff.server import WebServer


class WebBridgeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.app = WebServer(
            modules={},
            work_dir=root.name,
            data_dir=root.name,
            cors=True,
            cors_routes=["http://127.0.0.1:5173"],
        ).app
        self.client = TestClient(TestServer(self.app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def test_only_fixed_document_and_its_own_assets(self):
        for path, mime in (
            ("/web-bridge", "text/html"),
            ("/web-bridge.js", "text/javascript"),
            ("/web-bridge.css", "text/css"),
        ):
            with self.subTest(path=path):
                response = await self.client.get(path)
                self.assertEqual(response.status, 200)
                self.assertEqual(response.content_type, mime)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                self.assertEqual(response.headers["Referrer-Policy"], "no-referrer")
                self.assertEqual(response.headers["X-Frame-Options"], "DENY")
                self.assertEqual(response.headers["Cross-Origin-Resource-Policy"], "same-origin")
                self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
                policy = response.headers["Content-Security-Policy"].split("; ")
                for rule in ("default-src 'none'", "script-src 'self'", "frame-ancestors 'none'", "connect-src 'self'"):
                    self.assertIn(rule, policy)
                self.assertNotIn("unsafe-inline", response.headers["Content-Security-Policy"])
                self.assertTrue(await response.read())
                self.assertEqual((await self.client.head(path)).status, 200)
                self.assertEqual((await self.client.post(path)).status, 405)
        self.assertEqual((await self.client.get("/web-bridge/__init__.py")).status, 404)

    async def test_keep_site_outside_loopback_api_even_with_development_cors(self):
        for path in ("/web-bridge", "/web-bridge.js", "/web-bridge.css", "/hf_cache?compact=1"):
            for headers in ({"Origin": "https://modiff.sourav-das.in"}, {"Host": "modiff.sourav-das.in"}):
                with self.subTest(path=path, headers=headers):
                    response = await self.client.get(path, headers=headers)
                    self.assertEqual(response.status, 403)
                    self.assertEqual((await response.json())["code"], "untrusted_request_boundary")
            if path.startswith("/web-bridge"):
                response = await self.client.get(path, headers={"Origin": "http://127.0.0.1:5173"})
                self.assertNotIn("Access-Control-Allow-Origin", response.headers)
