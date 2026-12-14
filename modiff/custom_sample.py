"""Temporary custom-node samples use the normal graph queue and execution lease."""

import base64
import io
import json
import math
import secrets
import time
import traceback
from pathlib import Path

from modiff.custom_extensions import module_name


class SampleGraph(dict):
    """An ordinary graph with a server-only witness. JSON cannot supply it."""


def sample_graph(store, registry, *, name, action, codeHash, values):
    item = store.require_enabled(module_name(name))
    key = item["moduleKey"]
    if item["codeHash"] != codeHash:
        raise ValueError("The source changed. Review and load it again.")
    if item["runtimeRole"] != "data":
        raise ValueError("Test this node in its workflow with its reviewed model owner and memory settings.")
    if not isinstance(action, str) or action not in registry.get(key, {}) or not isinstance(values, dict):
        raise ValueError("Choose an enabled action and supply its sample fields.")
    fields = registry[key][action]["params"]
    params, fixtures = {}, {}
    for k, field in fields.items():
        display, kind = field.get("display", ""), field.get("type")
        if display == "output" or (display or "").startswith("ui_"):
            continue
        if k not in values and kind in ("image", "video", "audio") and display == "input":
            fixtures[k] = kind
            continue
        if k not in values and "default" not in field:
            if field.get("required", True):
                raise ValueError(f"Give {field.get('label', k)} a sample value.")
            continue
        value = values.get(k, field.get("default"))
        if kind in ("image", "video", "audio"):
            raise ValueError("Choose the built-in media sample or test with a real wire on the canvas.")
        if kind in ("bool", "boolean") and not isinstance(value, bool):
            raise ValueError(f"{k} needs a switch value.")
        options = field.get("options")
        if isinstance(options, list) and all(isinstance(x, str) for x in options) and options and value not in options:
            raise ValueError(f"Choose a listed option for {k}.")
        if kind in ("float", "int"):
            if (type(value) not in (float, int) or not math.isfinite(value)
                    or (kind == "int" and type(value) is not int)
                    or value < field.get("min", -math.inf) or value > field.get("max", math.inf)):
                raise ValueError(f"Check the numeric range for {k}.")
        if kind in ("string", "str") and not isinstance(value, str):
            raise ValueError(f"{k} needs text.")
        params[k] = {"value": value}
    if values.keys() - params.keys():
        raise ValueError("Unexpected sample fields. Recheck this node.")
    nid = "sample_" + secrets.token_hex(12)
    graph = SampleGraph(sid=nid, paths=[[nid]], nodes={nid: dict(module=key, action=action, params=params)})
    graph.sample = dict(node=nid, code=codeHash, fixtures=fixtures)
    return graph


def _fixture(kind):
    if kind == "audio":
        import numpy as np
        t = np.arange(16000) / 16000
        return dict(samples=(0.12 * np.sin(t * 440 * math.tau)).astype("float32")[:, None],
                    sample_rate=16000, sample_layout="frames_first", channels=1, duration_seconds=1.0)
    from PIL import Image, ImageDraw
    frames = []
    for index in range(12 if kind == "video" else 1):
        frame = Image.new("RGB", (192, 112), "#213448")
        ImageDraw.Draw(frame).ellipse((24 + index * 8, 22, 92 + index * 8, 90), fill="#ffcf51")
        frames.append(frame)
    return frames if kind == "video" else frames[0]


def _describe(value, field):
    from PIL import Image
    result = dict(declared=field.get("type"), observed=type(value).__name__)
    kind = field.get("type")
    buf = io.BytesIO()
    if kind == "image" and not isinstance(value, Image.Image):
        raise ValueError("Return a decoded image for this test.")
    if kind == "image":
        result.update(width=value.width, height=value.height)
        copy = value.copy()
        copy.thumbnail((400, 300))
        copy.convert("RGBA").save(buf, format="PNG")
        mime = "image/png"
    elif kind == "audio" and isinstance(value, dict):
        import numpy as np
        import wave
        rate = value["sample_rate"]
        samples = value["samples"]
        if not 1 <= rate <= 192000 or not 1 <= value["channels"] <= 2:
            raise ValueError("Use mono or stereo audio up to 192 kHz for the test.")
        with wave.open(buf, "wb") as w:
            w.setparams((value["channels"], 2, rate, 0, "NONE", "NONE"))
            w.writeframes((np.clip(samples[:rate * 3], -1, 1) * 32767).astype("<i2").tobytes())
        result.update(seconds=len(samples) / rate, channels=value["channels"])
        mime = "audio/wav"
    elif kind == "video" and isinstance(value, list) and value and isinstance(value[0], Image.Image):
        frames = []
        for source in value[:24]:
            frame = source.convert("RGB")
            frame.thumbnail((240, 160))
            frames.append(frame)
        frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=100, loop=0)
        result.update(frames=len(value), width=value[0].width, height=value[0].height)
        mime = "image/gif"
    else:
        if (kind in ("string", "str") and not isinstance(value, str)
                or kind in ("int", "float") and type(value) not in (int, float)
                or kind == "int" and type(value) is not int
                or kind in ("bool", "boolean") and not isinstance(value, bool)
                or kind in ("image", "video", "audio")):
            raise ValueError(f"Expected {kind}, received {type(value).__name__}. Check the output type.")
        if len(json.dumps(value, allow_nan=False)) > 65536:
            raise ValueError("Use a smaller sample. The test result exceeds 64 KiB.")
        return dict(result, value=value)
    return dict(result, media=f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii"))


def execute_sample(server, graph, invoke):
    """Only bind synthetic inputs on the leased worker. Release only this test."""
    info = graph.sample
    nid = info["node"]
    node = graph["nodes"][nid]
    record = server.task_graphs[server.current_task["task_id"]]
    start = time.monotonic()
    try:
        if server._require_custom_module_enabled(node["module"])["codeHash"] != info["code"]:
            raise ValueError("Source changed after sample submission.")
        graph.overrides = {k: _fixture(kind) for k, kind in info["fixtures"].items()}
        receipt = invoke(graph)
        instance = server.node_cache.get(nid)
        if instance is not None and not server.interrupt_flag:
            fields = server.modules[node["module"]][node["action"]]["params"]
            result = {}
            size = 0
            for key, value in instance.output.items():
                result[key] = _describe(value, fields[key])
                size += len(json.dumps(result[key]))
                if size > 2_000_000:
                    raise ValueError("Use smaller outputs for the sample.")
            record.sample_result = dict(outputs=result, elapsedMs=round(1000 * (time.monotonic() - start)))
        return receipt
    except Exception as error:
        cause = error.__cause__ or error
        lines = [frame.lineno for frame in traceback.extract_tb(cause.__traceback__)
                 if Path(frame.filename).name in ("main.py", "block.py")]
        record.sample_result = dict(message=str(cause)[:600], line=lines[-1] if lines else None)
        raise
    finally:
        # The receipt outlives this task. Never retain the decoded fixtures in it.
        graph.overrides = {}
        if nid in server.node_cache:
            server._release_cached_nodes([nid])
