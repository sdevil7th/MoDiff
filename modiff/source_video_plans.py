"""Persist editable camera, subject and speech plans without invoking a generator."""

import json

from modiff.path_identifiers import data_path_identifier, resolve_data_path_identifier
from modiff.source_image_edit import number
from modiff.source_timeline import inspect_source_window


def write_shot_plan(recipe, source, root, work, rendered, preserve):
    meta = inspect_source_window(source, track="video", span=0.01, bins=1)
    start, end = recipe.get("start", 0), recipe.get("end", meta["durationSeconds"])
    if not start < end:
        raise ValueError("Choose a nonempty interval for the shot plan.")
    plan = {"version": 1, "coordinateSpace": "original-source-normalized", "sourceStart": start, "sourceEnd": end}
    for field in ("cameraKeys", "subjectPath"):
        if field not in recipe:
            continue
        keys = recipe[field]
        if not isinstance(keys, list) or len(keys) > 256:
            raise ValueError("A camera or subject path accepts at most 256 points.")
        points = []
        for key in keys:
            if not isinstance(key, dict):
                raise ValueError("A path point needs its time and picture coordinates.")
            t = number(key.get("time"), start, end)
            if points and points[-1]["sourceTime"] >= t:
                raise ValueError("Place path points at distinct times in order.")
            point = {
                "time": t - start,
                "sourceTime": t,
                "x": number(key.get("x"), 0, 1),
                "y": number(key.get("y"), 0, 1),
            }
            if field == "cameraKeys":
                point["zoom"] = number(key.get("zoom"), 1, 8)
            points.append(point)
        if points:
            plan[field] = points
    if "subjectPath" in plan:
        name = recipe.get("subjectName", "Subject")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 120:
            raise ValueError("Give the subject a name of 1 to 120 characters.")
        plan["subject"] = name.strip()
    snapshots = []
    if "speechGuide" in recipe:
        guide = recipe["speechGuide"]
        if not isinstance(guide, dict):
            raise ValueError("Choose a local driving recording.")
        staged, target = preserve(resolve_data_path_identifier(guide.get("file"), root), root, work)
        snapshots.append((staged, target))
        length = inspect_source_window(staged, track="audio", span=0.01, bins=1)["durationSeconds"]
        offset = number(guide.get("offset", start), start, end)
        first = number(guide.get("in", 0), 0, length)
        last = number(guide.get("out", min(length, first + end - offset)), first, length)
        if last <= first or offset + (last - first) > end + 1e-6:
            raise ValueError("The speech passage must fit inside the selected shot.")
        saved = {"file": data_path_identifier(target, root), "offset": offset, "in": first, "out": last}
        plan["drivingSpeech"] = {**saved, "outputOffset": offset - start}
        recipe = {**recipe, "speechGuide": saved}
    if plan.keys() & {"cameraKeys", "subjectPath", "drivingSpeech"}:
        (rendered / "shot-plan.json").write_text(json.dumps(plan, allow_nan=False), encoding="utf-8")
    return recipe, snapshots
