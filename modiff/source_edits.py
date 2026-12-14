"""Immutable, local revisions shared by source cards and headless media readers."""

import base64
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

from modiff.path_identifiers import data_path_identifier, resolve_data_path_identifier
from modiff.source_edit_worker import check_source_edit, run_source_codec
from modiff.source_image_edit import number, render_image
from modiff.source_region_media import region_media


def preview_image(source, recipe, data_root, pixel_window=None, active_region=None):
    prepared = (
        resolve_data_path_identifier(recipe["guideSource"], data_root)
        if recipe.get("guide") == "imported" and recipe.get("guideSource")
        else None
    )
    recipe, files = region_media(recipe, lambda ref: (ref, resolve_data_path_identifier(ref, data_root)))
    from modiff.source_image_guidance import image_guidance_files
    recipe, guidance = image_guidance_files(recipe, lambda ref: (ref, resolve_data_path_identifier(ref, data_root)))
    files.update(guidance)
    outputs = render_image(source, recipe, prepared_guide=prepared, include_edit_canvas=True, region_files=files,
                           active_region=active_region)
    canvas = outputs.get("canvas_image", outputs["image"])
    result = {"width": canvas.width, "height": canvas.height, "views": {}}
    if pixel_window is not None:
        if not isinstance(pixel_window, dict) or pixel_window.get("view") not in ("guide", "depth", "pose"):
            raise ValueError("Choose the guide to inspect at native resolution.")
        x = int(number(pixel_window.get("x"), 0, canvas.width - 1))
        y = int(number(pixel_window.get("y"), 0, canvas.height - 1))
        width, height = min(768, canvas.width - x), min(512, canvas.height - y)
        box = (x, y, x + width, y + height)
        view = pixel_window["view"]
        if view not in outputs:
            raise ValueError("Prepare this guide before inspecting its pixels.")
        outputs = {"image": canvas.crop(box), view: outputs.get("canvas_" + view, outputs[view]).crop(box)}
        result.update(width=width, height=height)
    for name, image in outputs.items():
        image.thumbnail((960, 960))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        result["views"][name] = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return result


def _crossfade_samples(recipe, start, end, meta):
    if start <= 0 or end >= meta["durationSeconds"]:
        return 0
    overlap = number(recipe.get("crossfadeMs", 0), 0, 2000) / 1000
    if overlap > min(start, meta["durationSeconds"] - end):
        raise ValueError("The crossfade must fit on both sides of the cut.")
    return round(overlap * meta["sampleRate"])


def _timed_output(source, recipe, destination):
    from imageio_ffmpeg import get_ffmpeg_exe
    from modiff.source_timeline import inspect_source_window

    kind = recipe["kind"]
    meta = inspect_source_window(source, track=kind, span=0.01, bins=1)
    framing = None
    if kind == "video" and recipe.get("framing") is not None:
        from modiff.source_framing import clip_framing

        framing = clip_framing(recipe["framing"], (meta["width"], meta["height"]))
    duration = meta["durationSeconds"]
    if duration is None or not math.isfinite(duration) or duration > 7200:
        raise ValueError("The editor needs a source with a known duration of up to two hours.")
    start = number(recipe.get("start", 0), 0, duration)
    end = number(recipe.get("end", duration), start, duration)
    if end <= start:
        raise ValueError("Set the end after the start.")
    cues = recipe.get("cues", [])
    if not isinstance(cues, list) or len(cues) > 256:
        raise ValueError("Too many cues.")
    for cue in cues:
        if not isinstance(cue, dict) or not isinstance(cue.get("name"), str) or not 1 <= len(cue["name"]) <= 128:
            raise ValueError("Give each cue a name.")
        number(cue.get("time"), 0, duration)
    ranges = recipe.get("ranges", [])
    if not isinstance(ranges, list) or len(ranges) > 256:
        raise ValueError("Too many named ranges.")
    for zone in ranges:
        if (
            not isinstance(zone, dict)
            or not isinstance(zone.get("name"), str)
            or not 1 <= len(zone["name"].strip()) <= 128
        ):
            raise ValueError("Give each saved range a name.")
        first = number(zone.get("start"), 0, duration)
        if number(zone.get("end"), first, duration) <= first:
            raise ValueError("A named range must end after it starts.")
    mode = recipe.get("operation", "trim")
    if mode not in {"trim", "silence", "delete", "gain", "fade_in", "fade_out"} or (
        kind == "video" and mode != "trim"
    ):
        raise ValueError("Choose a supported range operation.")
    start, end = float(start), float(end)
    command = [
        get_ffmpeg_exe(),
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "mov,matroska,webm,avi,mpeg,mpegts,flv,asf,ogg,wav,aiff,flac,mp3,aac",
        "-threads",
        "2",
        "-filter_threads",
        "2",
    ]
    if kind == "video":
        command += ["-ss", str(start)]
    command += ["-i", str(source)]
    if mode == "trim":
        if kind == "video":
            command += [
                "-t",
                str(end - start),
                "-map",
                "0:V:0",
                "-fps_mode",
                "passthrough",
                "-enc_time_base:v",
                "demux",
                "-c:v",
                "libx264",
                "-bf",
                "0",
                "-crf",
                "18",
                "-preset",
                "veryfast",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv444p"
                if any(n % 2 for n in (framing.size if framing else (meta["width"], meta["height"])))
                else "yuv420p",
            ]
            if framing:
                command += ["-vf", framing.filters()]
        if meta["hasAudio"] and (kind == "audio" or recipe.get("linkedAudio", True)):
            command += ["-map", "0:a:0"]
            if kind == "audio":
                command += ["-af", f"atrim=start={start}:end={end},asetpts=PTS-{start}/TB"]
        else:
            command += ["-an"]
    elif mode != "delete":
        # aeval runs per sample; a frame-level volume enable rounds both joins.
        factor = "0"
        if mode == "gain":
            factor = str(10 ** (number(recipe.get("gain", 0), -96, 24) / 20))
        elif mode in {"fade_in", "fade_out"}:
            fraction = f"(t-{start})/{end - start}"
            factor = f"1-({fraction})" if mode == "fade_out" else fraction
        selected = f"gte(t,{start})*lt(t,{end})"
        command += ["-map", "0:a:0", "-af", f"aeval=exprs='val(ch)*if({selected},{factor},1)':c=same"]
    else:
        if start == 0 and end >= duration:
            raise ValueError("Deleting the whole recording would leave no audio.")
        join = "concat=n=2:v=0:a=1"
        samples = _crossfade_samples(recipe, start, end, meta)
        if samples:
            join = f"acrossfade=ns={samples}:c1=tri:c2=tri"
        command += [
            "-filter_complex",
            (
                f"[0:a:0]asplit[a][b];[a]atrim=end={start},asetpts=PTS-STARTPTS[x];"
                f"[b]atrim=start={end},asetpts=PTS-STARTPTS[y];[x][y]{join}[z]"
            ),
            "-map",
            "[z]",
        ]
    command += ["-c:a", "pcm_f32le"] if kind == "audio" else ["-c:a", "aac", "-movflags", "+faststart"]
    command += ["-map_metadata", "-1", "-map_chapters", "-1", "-fs", str(2 * 1024**3), str(destination)]
    if (
        run_source_codec(command, timeout=300)
        or not destination.is_file()
        or destination.stat().st_size >= 2 * 1024**3
    ):
        raise ValueError("Could not finish this edit. Try a shorter selection or a supported source format.")
    return framing


def _preserve_source(source, data_root, temp):
    originals = resolve_data_path_identifier("@data/source-originals", data_root)
    originals.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256()
    temp_file = temp / uuid4().hex
    size = 0
    with source.open("rb") as src, temp_file.open("xb") as out:
        while chunk := src.read(1024 * 1024):
            check_source_edit()
            size += len(chunk)
            if size > 2 * 1024**3:
                raise ValueError("This source exceeds the 2 GiB editing limit.")
            digest.update(chunk)
            out.write(chunk)
    suffix = source.suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
        suffix = ".bin"
    target = originals / (digest.hexdigest() + suffix)
    if target.is_symlink() or target.resolve() != target:
        raise ValueError("The stored source has an invalid location.")
    return temp_file, target


def publish_original(staged, target):
    """Publish a verified hash-named original without replacing a conflicting file."""

    def check_existing():
        if target.is_symlink() or not target.is_file():
            raise ValueError("The stored source identity is invalid.")
        with target.open("rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest() != target.stem:
                raise ValueError("The stored original no longer matches its content hash.")

    try:
        os.link(staged, target)
    except FileExistsError:
        check_existing()
    except OSError as exc:
        if exc.errno not in {errno.ENOTSUP, errno.EPERM, errno.EXDEV} and getattr(exc, "winerror", None) not in {
            1,
            50,
        }:
            raise
        if target.exists() or target.is_symlink():
            check_existing()
        else:
            # A removable volume may have no hard links. Concurrent restores
            # still publish complete files with the same verified digest.
            os.replace(staged, target)


def save_revision(source, recipe, data_root, prepare_selection=None):
    if recipe.get("version") != 1 or recipe.get("kind") not in {"image", "audio", "video"}:
        raise ValueError("Unsupported source edit version or media kind.")
    kind = recipe["kind"]
    from_stills = kind == "video" and "stills" in recipe
    if kind != "image" and source is None and not from_stills:
        raise ValueError("Select a local recording or clip first.")
    root = resolve_data_path_identifier("@data/source-edits", data_root)
    root.mkdir(parents=True, exist_ok=True)
    revision = uuid4().hex
    with TemporaryDirectory(dir=root) as work:
        temp = Path(work)
        if from_stills:
            from modiff.source_stills import build_still_source

            snapshot, original, recipe, snapshots = build_still_source(recipe, data_root, temp, _preserve_source)
        else:
            snapshot, original = _preserve_source(source, data_root, temp) if source is not None else (None, None)
            snapshots = [(snapshot, original)] if snapshot else []
        rendered = temp / "rendered"
        rendered.mkdir()
        levels = []
        audio_guides = {}
        motion_review = []
        reference_samples = []

        def store_mask(ref):
            path = resolve_data_path_identifier(ref, data_root)
            if path.stat().st_size > 512 * 1024**2:
                raise ValueError("An imported mask must fit within 512 MiB.")
            staged, target = _preserve_source(path, data_root, temp)
            snapshots.append((staged, target))
            return data_path_identifier(target, data_root), staged

        recipe, masks = region_media(recipe, store_mask) if kind != "audio" else (recipe, {})
        if kind == "image":
            from modiff.source_image_guidance import image_guidance_files
            recipe, guidance = image_guidance_files(recipe, store_mask)
            masks.update(guidance)
            guide = None
            if recipe.get("guideSource"):
                guide, target = _preserve_source(
                    resolve_data_path_identifier(recipe["guideSource"], data_root), data_root, temp
                )
                snapshots.append((guide, target))
                recipe = {**recipe, "guideSource": data_path_identifier(target, data_root)}
            images = render_image(snapshot, recipe, prepared_guide=guide, region_files=masks)
            from modiff.source_image_guidance import save_region_layout
            if prepare_selection is not None:
                if prepare_selection not in ("mask", "regions"):
                    raise ValueError("Choose a mask or a set of regions.")
                names = (["mask"] if prepare_selection == "mask" else
                         [key for key in images if key.startswith("region")])
                if not names or any(key not in images or not images[key].getbbox() for key in names):
                    raise ValueError("Paint a visible selection for each edit, outside protected areas.")
            save_region_layout(recipe, images, rendered)
            for name, image in images.items():
                image.save(rendered / f"{name}.png")
            primary_name = "image.png"
        else:
            primary_name = "clip.mp4" if kind == "video" else "sound.wav"
            framing = _timed_output(snapshot, recipe, rendered / primary_name)
            if recipe.get("soundLayers"):
                from modiff.source_audio_layers import mix_layers

                recipe, layer_snapshots, levels = mix_layers(
                    rendered / primary_name, recipe, data_root, temp, _preserve_source
                )
                snapshots.extend(layer_snapshots)
            if kind == "audio" and "audioGuidance" in recipe:
                from modiff.source_audio_guidance import render_audio_guidance

                recipe, guide_snapshots, audio_guides = render_audio_guidance(
                    snapshot, recipe, data_root, temp, rendered, _preserve_source
                )
                snapshots.extend(guide_snapshots)
            if kind == "video":
                from modiff.source_video_edit import render_video_guides

                if recipe.keys() & {"cameraKeys", "subjectPath", "speechGuide"}:
                    from modiff.source_video_plans import write_shot_plan

                    recipe, plan_snapshots = write_shot_plan(recipe, snapshot, data_root, temp, rendered, _preserve_source)
                    snapshots.extend(plan_snapshots)
                if "performerKeys" in recipe:
                    from modiff.source_performance_guides import render_manual_performance

                    render_manual_performance(recipe, snapshot, rendered, framing, _timed_output)
                elif "performanceClips" in recipe:
                    from modiff.source_performance_guides import prepare_performance_guides

                    recipe, performance_snapshots = prepare_performance_guides(
                        recipe, data_root, temp, rendered, _preserve_source, _timed_output
                    )
                    snapshots.extend(performance_snapshots)

                motion_review = render_video_guides(
                    rendered / primary_name, recipe, framing, region_files=masks, reference_samples=reference_samples
                )
        record = {
            "source": data_path_identifier(original, data_root) if original else None,
            "recipe": recipe,
            "file": f"@data/source-edits/{revision}/{primary_name}",
            "levels": levels,
            **({"selectionSize": list(images["image"].size)} if kind == "image" and prepare_selection else {}),
            **({"audioGuides": audio_guides} if audio_guides else {}),
            "motionReview": motion_review,
            **({"referenceSamples": reference_samples} if reference_samples else {}),
            "outputs": {
                path.stem: f"@data/source-edits/{revision}/{path.name}"
                for path in rendered.iterdir()
                if path.name != primary_name
            },
        }
        # Link an explicit Predict Map handoff to exactly what the reader
        # decodes. The draft can differ from the original after source edits.
        if kind == "image" and recipe.get("editorTool") == "depth":
            with (rendered / primary_name).open("rb") as image_file:
                record["renderedSha256"] = hashlib.file_digest(image_file, "sha256").hexdigest()
        (rendered / "edit.json").write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
        for item, target in snapshots:
            check_source_edit()
            publish_original(item, target)
        check_source_edit()
        rendered.rename(root / revision)
    return record


def revision_record(path, data_root):
    root = resolve_data_path_identifier("@data/source-edits", data_root)
    if path.parent.parent != root or not re.fullmatch(r"[0-9a-f]{32}", path.parent.name):
        return None
    if path.name not in {"image.png", "clip.mp4", "sound.wav"}:
        return None
    manifest = path.parent / "edit.json"
    if manifest.resolve() != manifest or not manifest.is_file() or manifest.stat().st_size > 3_000_000:
        raise ValueError("Source revision record is missing or invalid.")
    return json.loads(manifest.read_text(encoding="utf-8"))


def image_edit_files(values):
    """Only a complete, aligned set of authored outputs can form a batch."""
    from modiff.config import CONFIG
    from modiff.path_identifiers import resolve_runtime_input_path

    paths = [
        resolve_runtime_input_path(value).resolve()
        for value in values
        if value and isinstance(value, str) and not value.startswith(("https://", "http://"))
    ]
    if not paths or len(paths) != len([value for value in values if value]):
        return {}
    root = resolve_data_path_identifier("@data/source-edits", CONFIG.paths["data"])
    if any(
        path.name != "image.png" or path.parent.parent != root or not re.fullmatch(r"[0-9a-f]{32}", path.parent.name)
        for path in paths
    ):
        return {}
    result = {}
    for port, name in (("edit_mask", "mask.png"), ("structure_guide", "guide.png"),
                       ("pose_map", "pose.png"), ("depth_map", "depth.png")):
        files = [path.parent / name for path in paths]
        if all(file.resolve() == file and file.is_file() for file in files):
            result[port] = files
    return result


def image_edit_values(values, *, load=False):
    """A reference or control set belongs to one revision. Never flatten nested batches."""
    from modiff.config import CONFIG
    from modiff.path_identifiers import resolve_runtime_input_path
    from modiff.source_image_guidance import structured_outputs

    if len(values) != 1 or not isinstance(values[0], str) or values[0].startswith(("http://", "https://")):
        return {}
    if not values[0]:
        return {}
    return structured_outputs(resolve_runtime_input_path(values[0]).resolve(), CONFIG.paths["data"], load=load)


def timed_edit_outputs(value, *, load=False, interrupted=None):
    from modiff.config import CONFIG
    from modiff.path_identifiers import resolve_runtime_input_path

    if not value:
        return {}
    path = resolve_runtime_input_path(value).resolve()
    record = revision_record(path, CONFIG.paths["data"])
    if not record or path.name == "image.png":
        return {}
    result = {}
    recipe = record["recipe"]
    if recipe.get("kind") == "audio" and recipe.get("audioGuidance"):
        from modiff.source_audio_guidance import load_audio_guidance

        result.update(load_audio_guidance(path, record, load=load, interrupted=interrupted))
    if recipe.get("kind") == "video":
        from modiff.source_video_anchors import read_references

        result.update(read_references(path.parent, record, load=load, interrupted=interrupted))
        plan = path.parent / "shot-plan.json"
        if plan.is_file() and plan.resolve() == plan and plan.stat().st_size <= 256 * 1024:
            result["shot_plan"] = json.loads(plan.read_text(encoding="utf-8")) if load else True
    if recipe.get("cues"):
        cues = []
        start, end = recipe.get("start", 0), recipe.get("end")
        overlap = 0
        if recipe.get("operation") == "delete" and recipe.get("crossfadeMs") and end is not None and start > 0:
            from modiff.source_timeline import inspect_source_window

            original = resolve_data_path_identifier(record["source"], CONFIG.paths["data"])
            meta = inspect_source_window(original, track="audio", span=0.01, bins=1)
            overlap = _crossfade_samples(recipe, start, end, meta) / meta["sampleRate"]
        for cue in recipe["cues"]:
            t = cue["time"]
            if recipe.get("operation", "trim") == "trim":
                if t < start or (end is not None and t >= end):
                    continue
                t -= start
            elif recipe.get("operation") == "delete" and t >= start:
                if end is None or t < end:
                    continue
                t -= end - start + overlap
            cues.append({"name": cue["name"], "time": t, "sourceTime": cue["time"]})
        result["timing_cues"] = cues
    for key, name in (
        ("first_frame", "first.png"),
        ("last_frame", "last.png"),
        ("mask_video", "mask.mkv"),
        ("guide_video", "guide.mkv"),
        ("pose_video", "pose.mp4"),
        ("face_video", "face.mp4"),
    ):
        file = path.parent / name
        if file.resolve() != file or not file.is_file():
            continue
        if not load:
            result[key] = True
        elif file.suffix == ".png":
            from PIL import Image

            with Image.open(file, formats=["PNG"]) as img:
                if img.width * img.height > 32_000_000:
                    raise ValueError("The saved guide image exceeds the source pixel limit.")
                result[key] = img.copy()
        else:
            import av

            # A restored guide is user-supplied media. Decode the single stored
            # file, using only the container that the source editor writes.
            with file.open("rb") as stream, av.open(
                stream, format="mov" if file.suffix == ".mp4" else "matroska", options={"protocol_whitelist": "pipe"}
            ) as container:
                frames = []
                pixels = 0
                for frame in container.decode(video=0):
                    if interrupted and interrupted():
                        raise InterruptedError("Guide loading interrupted.")
                    pixels += frame.width * frame.height
                    if len(frames) >= 3600 or frame.width * frame.height > 32_000_000 or pixels > 950_000_000:
                        raise ValueError("Guide exceeds the decoded frame limit.")
                    frames.append(frame.to_image().convert("RGB"))
            result[key] = frames
    return result
