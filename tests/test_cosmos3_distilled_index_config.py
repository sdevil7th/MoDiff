"""CPU contract for the two publisher-defined Cosmos 3 four-step schedules."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.modular_pipelines.cosmos.before_denoise import Cosmos3DistilledSetTimestepsStep
from diffusers.modular_pipelines.modular_pipeline import ModularPipeline, PipelineState

from modiff.modular_workflow_contracts import COSMOS3_DISTILLED_I2V_REPOSITORY, COSMOS3_DISTILLED_T2I_REPOSITORY
from modules.ModularDiffusers import cosmos_safety, workflow_blocks
from modules.ModularDiffusers.route_state import issue_pipeline_instance_token


PIPELINE = "Cosmos3DistilledModularPipeline"
SCHEDULE = (1.0, 0.9375, 0.8333333333333334, 0.625)
T2I = (COSMOS3_DISTILLED_T2I_REPOSITORY, "aa0d5a57b7b045d68daa60fbacd84ec723c7cb7b")
I2V = (COSMOS3_DISTILLED_I2V_REPOSITORY, "cd55ce81bc5cea51a09c37cd7652144e7278f049")


def token_from_index(index, identity=T2I):
    repo, revision = identity
    return issue_pipeline_instance_token(
        model_type=PIPELINE, repo_id=repo, repo_source="hub", revision=revision, model_index=index,
    )


@pytest.mark.parametrize(("workflow", "identity"), [("text2image", T2I), ("image2video", I2V)])
def test_rebuilt_denoise_uses_the_checkpoint_schedule(monkeypatch, workflow, identity):
    index = {"is_distilled": True, "distilled_sigmas": list(SCHEDULE), "unrelated": 42}
    token = token_from_index(index, identity)
    index["distilled_sigmas"].clear()
    # Keep the installed block, config API and scheduler. No model weights are needed for set_timesteps.
    monkeypatch.setattr(workflow_blocks, "require_component_binding", lambda *args, **kwargs: token)
    monkeypatch.setattr(ModularPipeline, "pretrained_component_names", property(lambda self: []))
    monkeypatch.setattr(workflow_blocks, "collect_model_ids", lambda *args, **kwargs: [])
    attach = Mock()
    monkeypatch.setattr(cosmos_safety, "attach_cosmos_safety_checker", attach)
    bundle = {}
    _, pipeline = workflow_blocks.WorkflowCosmos3DistilledDenoise("cosmos-denoise")._prepare_pipeline(
        pipeline_components=bundle, pipeline_class=PIPELINE, workflow_id=workflow, block_path="denoise",
    )
    attach.assert_called_once_with(pipeline, bundle, model_type=PIPELINE)
    components = SimpleNamespace(
        config=pipeline.config, scheduler=FlowMatchEulerDiscreteScheduler(), _execution_device="cpu",
    )
    state = PipelineState(values={"num_inference_steps": 4, "guidance_scale": 1.0})
    Cosmos3DistilledSetTimestepsStep()(components, state)
    assert state.get("timesteps").tolist() == pytest.approx([s * 1000 for s in SCHEDULE])
    assert dict(token._workflow_config) == {"distilled_sigmas": SCHEDULE}


@pytest.mark.parametrize("sigmas", [None, [], [True, *SCHEDULE[1:]], [1.0, 0.93, 0.83, 0.62], list(SCHEDULE[:3])])
def test_missing_or_altered_distilled_schedule_is_rejected(sigmas):
    with pytest.raises(ValueError, match="distilled_sigmas"):
        token_from_index({"is_distilled": True, "distilled_sigmas": sigmas})


def test_distilled_schedule_cannot_configure_a_different_model():
    token = issue_pipeline_instance_token(
        model_type="Cosmos3OmniModularPipeline", repo_id="other", repo_source="local", revision=None,
        model_index={"is_distilled": True, "distilled_sigmas": list(SCHEDULE)},
    )
    assert not token._workflow_config
