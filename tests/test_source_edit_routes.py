"""Exercise the editor over HTTP with work and data on separate managed roots."""

import asyncio
import base64
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from modiff.server import WebServer


class SourceEditRoutes(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        work = Path(tmp) / "work"
        self.data = Path(tmp) / "data"
        work.mkdir()
        self.data.mkdir()
        server = WebServer(modules={}, work_dir=str(work), data_dir=str(self.data))
        self.http = await self.enterAsyncContext(TestClient(TestServer(server.app)))

    async def test_object_proposal_uses_managed_source_and_never_saves_implicitly(self):
        Image.new("RGB", (73, 29), "white").save(self.data / "scene.png")
        endpoint = "/media/source-selection"
        body = {"source": "@data/scene.png", "recipe": {"kind": "image", "version": 1},
                "selection": {"method": "name", "phrase": "jug", "confidence": .4,
                              "points":[{"point": [0, .5], "include": False}]}}
        with patch("modiff.source_object_models.cache_roots", return_value=[]):
            setup = await self.http.get(endpoint)
            self.assertEqual([item["ready"] for item in await setup.json()], [False, False])
            self.assertEqual((await self.http.post(endpoint, json=body)).status, 422)
        with patch("modiff.source_object_models.predict_object", return_value=Image.new("L",(73,29),255)) as segment:
            result = await self.http.post(endpoint, json=body)
            self.assertEqual(result.status, 200)
            self.assertTrue((await result.json())["png"].startswith("data:image/png;base64,"))
            self.assertEqual(segment.call_args.args[1:], ([[0,14]], [0], "jug", .4))
            self.assertEqual((await self.http.post(endpoint, json=dict(body,source="@data/../scene.png"))).status,422)
            self.assertEqual((await self.http.post(endpoint, json=dict(body,selection=[]))).status,422)
            self.assertEqual(segment.call_count,1)
        self.assertFalse((self.data / "source-edits").exists())

    async def test_preview_apply_reopen_and_read_without_the_editor(self):
        img = Image.new("RGB", (73, 29), "#b68a4e")
        img.save(self.data / "scene.png")
        body = {"source": "@data/scene.png", "recipe": {"kind": "image", "version": 1, "guide": "outline"}}
        preview = await self.http.post("/media/source-preview", json=body)
        self.assertEqual(preview.status, 200)
        data = await preview.json()
        thumbnail = Image.open(io.BytesIO(base64.b64decode(data["views"]["image"].split(",")[1])))
        self.assertEqual(thumbnail.size, (73, 29))
        self.assertFalse((self.data / "source-edits").exists())
        apply = await self.http.post("/media/source-edit", json=body)
        self.assertEqual(apply.status, 200)
        rev = await apply.json()
        reopen = await self.http.get("/media/source-edit", params={"file": rev["file"]})
        self.assertEqual((await reopen.json())["revision"], rev)
        backup = await self.http.get("/media/source-backup", params={"file": rev["file"]})
        self.assertEqual(backup.status, 200)
        self.assertIn("attachment", backup.headers["Content-Disposition"])
        restored = await self.http.post("/media/source-restore?kinds=image", data=await backup.read())
        self.assertEqual(restored.status, 200)
        self.assertEqual(await restored.json(), {"file": rev["file"]})
        media = await self.http.get("/file", params={"file": rev["file"]})
        with Image.open(io.BytesIO(await media.read())) as pixels:
            self.assertEqual(pixels.getpixel((72, 28)), (182, 138, 78, 255))

    async def test_magic_selection_preview_is_region_specific_and_never_becomes_an_output(self):
        Image.new("RGB", (31, 24), "blue").save(self.data / "sample.png")
        recipe = {
            "kind": "image", "version": 1, "regions": [{"id": "one", "role": "edit"}],
            "strokes": [{"layer": "one", "tool": "magic-v1", "method": "edge", "points": [[0.5, 0.5]]}],
        }
        body = {"source": "@data/sample.png", "recipe": recipe, "activeRegion": "one"}
        preview = await self.http.post("/media/source-preview", json=body)
        self.assertEqual(preview.status, 200)
        views = (await preview.json())["views"]
        self.assertEqual(views["selection"], views["mask"])
        invalid = await self.http.post("/media/source-preview", json={**body, "activeRegion": "gone"})
        self.assertEqual(invalid.status, 422)
        self.assertFalse((self.data / "source-edits").exists())
        applied = await self.http.post("/media/source-edit", json=body)
        self.assertEqual(applied.status, 200)
        record = await applied.json()
        self.assertNotIn("selection", record["outputs"])
        self.assertEqual(record["recipe"]["strokes"], recipe["strokes"])

    async def test_invalid_requests_leave_no_edit(self):
        denied = await self.http.get("/media/timeline", params={"file": "@data/../invalid.wav"})
        self.assertEqual(denied.status, 403)
        malformed = await self.http.post("/media/source-edit", json={"recipe": []})
        self.assertEqual(malformed.status, 422)
        large = await self.http.post("/media/source-edit", data=b" " * 2_000_001)
        self.assertEqual(large.status, 413)
        self.assertFalse((self.data / "source-edits").exists())

    async def test_disconnect_stops_the_codec_and_discards_the_incomplete_revision(self):
        from modiff.source_edit_worker import run_source_codec

        (self.data / "test.wav").write_bytes(b"test source")
        started = threading.Event()
        finished = threading.Event()
        children = []
        popen = subprocess.Popen

        def capture(*args, **kwargs):
            child = popen(*args, **kwargs)
            children.append(child)
            started.set()
            return child

        def slow_edit(*args):
            try:
                run_source_codec([sys.executable, "-c", "import time; time.sleep(30)"], timeout=35)
            finally:
                finished.set()

        # Go through the real HTTP transport; aborting it is how closing the
        # dialog signals a cancellation, even while its response is pending.
        with (
            patch("modiff.source_edits._timed_output", slow_edit),
            patch("modiff.source_edit_worker.subprocess.Popen", side_effect=capture),
        ):
            _, writer = await asyncio.open_connection(self.http.server.host, self.http.server.port)
            try:
                body = json.dumps({"source": "@data/test.wav", "recipe": {"version": 1, "kind": "audio"}}).encode()
                writer.write(
                    f"POST /media/source-edit HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}\r\n\r\n".encode()
                    + body
                )
                await writer.drain()
                self.assertTrue(await asyncio.to_thread(started.wait, 5))
            finally:
                writer.close()
                await writer.wait_closed()
            self.assertTrue(await asyncio.to_thread(finished.wait, 5))
        self.assertIsNotNone(children[0].poll())
        async with asyncio.timeout(5):
            while list((self.data / "source-edits").iterdir()):
                await asyncio.sleep(0.01)
        self.assertFalse(any((self.data / "source-originals").iterdir()))
