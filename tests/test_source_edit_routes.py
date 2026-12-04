"""Exercise the editor over HTTP with work and data on separate managed roots."""

import base64
import io
from pathlib import Path
import tempfile
import unittest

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

    async def test_invalid_requests_leave_no_edit(self):
        denied = await self.http.get("/media/timeline", params={"file": "@data/../invalid.wav"})
        self.assertEqual(denied.status, 403)
        malformed = await self.http.post("/media/source-edit", json={"recipe": []})
        self.assertEqual(malformed.status, 422)
        large = await self.http.post("/media/source-edit", data=b" " * 2_000_001)
        self.assertEqual(large.status, 413)
        self.assertFalse((self.data / "source-edits").exists())
