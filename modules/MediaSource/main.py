from modiff.NodeBase import NodeBase
from modiff.source_image_guidance import GUIDANCE_PORTS as IMAGE_GUIDANCE_FIELDS
from modiff.source_audio_guidance import AUDIO_PORTS
from modiff.media_import import import_web_media, import_youtube_media
from modiff.path_identifiers import resolve_runtime_input_path


def _identify_local_media(values):
    from modiff.media_io import local_media_streams

    selected = values.get("file")
    selected = selected[0] if isinstance(selected, list) and selected else selected
    if not selected:
        return None, None, False
    path = resolve_runtime_input_path(selected).resolve()
    if not path.is_file():
        raise ValueError("Choose an existing local media file.")
    kind, soundtrack = local_media_streams(path)
    if soundtrack and values.get("audio_track"):
        kind = "audio"
    return path, kind, soundtrack


class ReadLocalMedia(NodeBase):
    """Read a local image, video or audio recording. Select the audio track to use a clip as sound."""

    label = "Detect local media"
    category = "Media sources"
    resizable = True
    params = {
        "selected_sound": {"label": "Selected sound", "display": "output", "type": "audio", "hidden": True},
        "melody_audio": {"label": "Melody audio", "display": "output", "type": "audio", "hidden": True},
        "melody_notes": {"label": "Melody notes", "display": "output", "type": "collection", "hidden": True},
        "reference_audio": {"label": "Music reference", "display": "output", "type": "audio", "hidden": True},
        "repaint_ranges": {"label": "Repaint ranges", "display": "output", "type": "collection", "hidden": True},
        "edited_speech": {"label": "Edited speech", "display": "output", "type": "audio", "hidden": True},
        "sound_layer": {"label": "Timed sound layer", "display": "output", "type": "audio", "hidden": True},
        "file": {
            "label": "Local file",
            "display": "filebrowser",
            "type": "str",
            "fieldOptions": {"fileTypes": ["image", "video", "audio"], "editable": False},
            "onChange": "show_reader",
        },
        "audio_track": {
            "label": "Use the audio track",
            "type": "bool",
            "default": False,
            "hidden": True,
            "onChange": "show_reader",
            "fieldOptions": {"suppressInitialFieldAction": True},
        },
        "image": {"label": "Image", "display": "output", "type": "image", "hidden": True},
        "edit_mask": {"label": "Edit mask", "display": "output", "type": "image", "hidden": True},
        "depth_map": {"display": "output", "type": "image", "label": "Prepared depth", "hidden": True},
        "pose_map": {"display": "output", "type": "image", "label": "Pose drawing", "hidden": True},
        "pose_joints": {"display": "output", "type": "collection", "label": "Normalized pose joints", "hidden": True},
        "regional_prompts": {"display": "output", "type": "collection", "label": "Regional prompts and masks", "hidden": True},
        "region_layout": {"display": "output", "type": "layout_conditioning", "label": "Regional prompt boxes", "hidden": True},
        "reference_images": {"display": "output", "type": "image", "label": "Ordered references", "hidden": True},
        "control_images": {"display": "output", "type": "image", "label": "Ordered control images", "hidden": True},
        "control_scales": {"display": "output", "type": "float", "label": "Control strengths", "hidden": True},
        "control_starts": {"display": "output", "type": "float", "label": "Control sampling starts", "hidden": True},
        "control_ends": {"display": "output", "type": "float", "label": "Control sampling ends", "hidden": True},
        "structure_guide": {"label": "Structure guide", "display": "output", "type": "image", "hidden": True},
        "audio": {"label": "Audio", "display": "output", "type": "audio", "hidden": True},
        "clip": {"label": "Original clip", "display": "output", "type": "video_asset", "hidden": True},
        "timing_cues": {"label": "Timing cues", "display": "output", "type": "collection", "hidden": True},
        "mask_video": {"label": "Edit mask video", "display": "output", "type": "video", "hidden": True},
        "guide_video": {"label": "Structure guide video", "display": "output", "type": "video", "hidden": True},
        "first_frame": {"label": "Opening frame", "display": "output", "type": "image", "hidden": True},
        "last_frame": {"label": "Closing frame", "display": "output", "type": "image", "hidden": True},
        "reference_frames": {"label": "Ordered reference frames", "display": "output", "type": "image", "hidden": True},
        "pose_video": {"label": "Body pose video", "display": "output", "type": "video", "hidden": True},
        "shot_plan": {"label": "Shot plan", "display": "output", "type": "collection", "hidden": True},
        "face_video": {"label": "Face video", "display": "output", "type": "video", "hidden": True},
        "reference_times": {"label": "Reference times (seconds)", "display": "output", "type": "collection", "hidden": True},
        "video": {"label": "Video frames", "display": "output", "type": "video", "hidden": True},
    }

    def show_reader(self, values, ref):
        from modiff.source_edits import image_edit_files, image_edit_values, timed_edit_outputs

        kind, soundtrack = None, False
        outputs = {}
        try:
            path, kind, soundtrack = _identify_local_media(values)
            if kind == "image":
                outputs = {**image_edit_files([str(path)]), **image_edit_values([str(path)])}
            elif path:
                outputs = timed_edit_outputs(str(path))
        finally:
            self.set_field_visibility(
                {
                    "audio_track": soundtrack,
                    "image": kind == "image",
                    **{
                        key: key in outputs and kind == "video"
                        for key in ("mask_video", "guide_video", "first_frame", "last_frame", "reference_frames",
                                    "reference_times", "pose_video", "face_video", "shot_plan")
                    },
                    "timing_cues": "timing_cues" in outputs,
                    **{key: key in outputs and kind == "audio" for key in AUDIO_PORTS},
                    "edit_mask": "edit_mask" in outputs,
                    **{key: key in outputs and kind == "image" for key in IMAGE_GUIDANCE_FIELDS},
                    "structure_guide": "structure_guide" in outputs,
                    "audio": kind == "audio",
                    "video": kind == "video",
                    "clip": kind == "video",
                }
            )

    def execute(self, **kwargs):
        path, kind, _ = _identify_local_media(kwargs)
        if path is None:
            raise ValueError("Choose a local image, audio recording or clip.")
        result = dict.fromkeys(key for key, field in type(self).params.items() if field.get("display") == "output")
        if kind == "image":
            from modules.Image.main import Load

            loaded = Load().execute(file=[str(path)])
            result.update({key: loaded[key] for key in ("image", "edit_mask", "structure_guide", *IMAGE_GUIDANCE_FIELDS)
                           if key in loaded})
        elif kind == "audio":
            from modules.Audio.main import Load

            loaded = Load().execute(file=[str(path)])
            result.update({key: loaded[key] for key in ("audio", "timing_cues", *AUDIO_PORTS) if key in loaded})
        elif kind == "video":
            from modiff.media_assets import coerce_video_asset
            from modules.Video.main import load_video_file

            result["clip"] = coerce_video_asset(str(path))
            result["video"] = load_video_file(str(path), interrupted=lambda: self._interrupt)["video"]
            from modiff.source_edits import timed_edit_outputs

            result.update(timed_edit_outputs(str(path), load=True, interrupted=lambda: self._interrupt))
        return result


class LocalMedia(NodeBase):
    """Select a backend-managed image, audio file, or video file."""

    label = "Local Media"
    category = "Media sources"
    params = {
        "file": {
            "label": "Media file",
            "display": "filebrowser",
            "type": "str",
            "fieldOptions": {"fileTypes": ["image", "audio", "video"], "multiple": False},
        },
        "path": {"label": "Local path", "display": "output", "type": "str"},
    }

    def execute(self, **kwargs):
        value = kwargs.get("file")
        value = value[0] if isinstance(value, list) and value else value
        path = resolve_runtime_input_path(str(value or "")).resolve()
        if not path.is_file():
            raise ValueError("Local Media needs an existing image, audio file, or video file.")
        return {"path": str(path)}


class WebMedia(NodeBase):
    """Download one public HTTP(S) media file into the backend import cache."""

    label = "Web Media"
    category = "Media sources"
    params = {
        "url": {"label": "Media URL", "type": "str", "default": "https://"},
        "max_size_mb": {"label": "Maximum size", "type": "int", "default": 256, "min": 1, "max": 2048},
        "path": {"label": "Cached path", "display": "output", "type": "str"},
    }

    def execute(self, **kwargs):
        limit = int(kwargs.get("max_size_mb") or 256) * 1024 * 1024
        return {"path": str(import_web_media(kwargs.get("url"), max_bytes=limit))}


class YouTubeMedia(NodeBase):
    """Download one user-authorized YouTube item into the backend import cache."""

    label = "YouTube Media"
    category = "Media sources"
    params = {
        "url": {"label": "YouTube URL", "type": "str", "default": "https://www.youtube.com/watch?v="},
        "media_kind": {"label": "Import as", "type": "string", "options": ["video", "audio"], "default": "video"},
        "max_duration_seconds": {"label": "Maximum duration", "type": "int", "default": 1800, "min": 1, "max": 21600},
        "max_size_mb": {"label": "Maximum size", "type": "int", "default": 512, "min": 1, "max": 4096},
        "rights_confirmed": {
            "label": "I have permission to use this media",
            "type": "bool",
            "default": False,
        },
        "path": {"label": "Cached path", "display": "output", "type": "str"},
    }

    def execute(self, **kwargs):
        if not kwargs.get("rights_confirmed"):
            raise ValueError("Confirm that you have permission to download and use this media.")
        path = import_youtube_media(
            kwargs.get("url"),
            media_kind=str(kwargs.get("media_kind") or "video"),
            max_duration_seconds=int(kwargs.get("max_duration_seconds") or 1800),
            max_bytes=int(kwargs.get("max_size_mb") or 512) * 1024 * 1024,
        )
        return {"path": str(path)}
