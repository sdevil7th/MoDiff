"""Exercise the video adapter with Diffusers' segment-local step callbacks."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from modules.DiffusersVideo.main import Generate


@pytest.mark.parametrize(
    "mode,frames,segment_length,overlap,scale,segments",
    [
        ("character_replace", 81, 77, 1, 4, 2),  # Gallery replacement
        ("character_animate", 77, 77, 1, 4, 1),  # exact single segment
        ("character_animate", 153, 77, 1, 4, 2),  # exact second boundary
        ("character_replace", 153, 77, 5, 4, 3),  # five-frame motion overlap
        ("character_animate", 78, 79, 1, 4, 2),  # rounded to 77
        ("character_animate", 81, 80, 1, 8, 1),  # rounded to 81
    ],
)
def test_wan_animate_eta_covers_all_segments(mode, frames, segment_length, overlap, scale, segments):
    class Pipeline:
        _modiff_video_pipeline_class = "WanAnimatePipeline"
        _execution_device = "cpu"
        vae_scale_factor_temporal = scale
        _num_timesteps = 2
        _cfg_cutoff_step = 0.5

        def __call__(self, **values):
            assert values["segment_frame_length"] == segment_length
            assert values["prev_segment_conditioning_frames"] == overlap
            callback = values["callback_on_step_end"]
            for _ in range(segments):
                for step in range(self._num_timesteps):
                    payload = {"prompt_embeds": ["negative", "positive"]}
                    clock.return_value += 10
                    assert callback(self, step, None, payload) is payload
                    # The CFG cutoff must see each segment's local step index.
                    assert len(payload["prompt_embeds"]) == (2 if step == 0 else 1)
            return SimpleNamespace(frames=[values["pose_video"]])

    node = Generate("wan-animate-progress")
    media = ["frame"] * frames
    replacement = {"mask": media, "background_video": media} if mode == "character_replace" else {}
    with (
        patch("modiff.NodeBase._server", return_value=SimpleNamespace(current_task={})),
        patch("modiff.NodeBase.time.time", return_value=100.0) as clock,
        patch.object(node, "progress") as report,
    ):
        node.execute(
            pipeline=Pipeline(), mode=mode, reference_images=[object()], pose_video=media, face_video=media,
            segment_frame_length=segment_length, previous_conditioning_frames=overlap,
            num_inference_steps=2, **replacement,
        )
    calls = [call for call in report.call_args_list if call.kwargs.get("current_step")]
    total = 2 * segments
    assert [call.kwargs["current_step"] for call in calls] == list(range(1, total + 1))
    assert [call.kwargs["total_steps"] for call in calls] == [total] * total
    assert [call.kwargs["eta_seconds"] for call in calls] == [None] + [
        10 * (total - completed) for completed in range(2, total + 1)
    ]
    assert [call.args[0] for call in calls] == [int(n / total * 100) for n in range(1, total + 1)]
