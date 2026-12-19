"""Compare published API contracts without installing a provider or loading weights."""
from copy import deepcopy

import pytest

from modiff import supplemental_modular_contracts as sources
from modiff.modular_block_contracts import build_modular_block_contracts
from modiff.modular_conditional_contracts import build_modular_conditional_contract
from modiff.modular_workflow_discovery import build_modular_workflow_contract, reviewed_modular_workflow_contract
from optional_provider_fixtures import h3_api_runtime


@pytest.mark.parametrize('name', [sources.H3_IMAGE_PIPELINE, sources.PIKA_PIPELINE])
def test_real_h3_workflow_blocks_and_conditionals_match_the_supplement(name):
    import diffusers

    h3_api_runtime(image=name == sources.H3_IMAGE_PIPELINE)
    expected = sources.reviewed_supplemental_modular_contract(name)
    aliases = {row['id']: row['taskId'] for row in expected['workflows']}
    pipeline = getattr(diffusers, expected['blocksClass'])().init_pipeline()
    assert build_modular_workflow_contract(pipeline, aliases=aliases) == expected
    # Compare the actual payloads. The immutable historical source revision
    # and wheel hashes still belong to their respective source-only audits.
    blocks = sources.reviewed_supplemental_modular_blocks(name)['blocks']
    assert build_modular_block_contracts(pipeline) == {
        key: blocks[key] for key in ('blockDefinitions', 'workflows')
    }
    tree = sources.reviewed_supplemental_modular_conditionals(name)['snapshot']
    assert build_modular_conditional_contract(pipeline) == {
        'blockDefinitions': tree['blockDefinitions'], 'pipeline': tree['pipelines'][0]
    }


def test_minimax_joint_video_stable_contract_has_only_reviewed_differences():
    if h3_api_runtime() != 'base':
        pytest.skip('Compares the stable release to the historical contract')
    from diffusers import MiniMaxH3Blocks

    expected = deepcopy(reviewed_modular_workflow_contract('MiniMaxH3ModularPipeline'))
    aliases = {row['id']: row['taskId'] for row in expected['workflows']}
    actual = build_modular_workflow_contract(MiniMaxH3Blocks().init_pipeline(), aliases=aliases)
    # 0.43.0 no longer declares the historical state keys and makes sampler
    # steps optional. Do not rewrite saved graphs or infer runtime equivalence.
    for row in expected['workflows']:
        assert row['stateKeys']
        row['stateKeys'] = []
        steps = next(field for field in row['inputs'] if field['name'] == 'num_inference_steps')
        assert steps['required']
        steps['required'] = False
        row['requiredInputs'].remove('num_inference_steps')
        for alternative in row.get('requiredInputAlternatives', []):
            alternative.remove('num_inference_steps')
    assert actual == expected


@pytest.mark.parametrize("profile_id", [
    "minimax-h3:official-provider:v1", "pika-h3-flex:official-provider:v1",
    "minimax-h3-image:official-provider:v1",
])
def test_stable_delivery_across_the_loader_setup_and_all_bound_tasks(profile_id):
    from dataclasses import replace

    from modiff import diffusers_base_routes as routes
    from modiff import optional_runtime_execution as runtime
    from modiff.diffusers_profiles import DIFFUSERS_EXECUTION_PROFILES

    if h3_api_runtime(image="h3-image" in profile_id) != "base":
        pytest.skip("Requires the stable distribution")
    profile = DIFFUSERS_EXECUTION_PROFILES[profile_id]
    assert routes.has_reviewed_base_route(profile)
    if "h3-image" not in profile_id:
        from modiff.studio_execution_specs import studio_capability_definitions

        notes = studio_capability_definitions()[profile.model_type]["notes"]
        assert any(f"Diffusers {routes.REVIEWED_BASE_DIFFUSERS_VERSION} base installation" in note for note in notes)
    assert not routes.has_reviewed_base_route(replace(profile))
    assert not routes.has_reviewed_base_route(DIFFUSERS_EXECUTION_PROFILES["minimax-h3:official-modular-workflow"])

    def forbidden():
        pytest.fail("Base execution must not request a source provider")

    expected = profile.to_public_dict(observe_optional_runtime=True,
                                      optional_runtime_catalog_resolver=forbidden)["optionalRuntimeRequirement"]
    assert expected["profileIds"] == [profile.required_diffusers_provider]
    assert expected["reason"] == "reviewed_base_diffusers"
    assert expected["delivery"] == "base" and expected["state"] == "base_satisfied"
    assert expected["requiredNow"] is False
    for task in profile.modes:
        assert runtime.optional_runtime_requirement_for_execution(
            profile.model_type, task, catalog_resolver=forbidden) == expected
    values = {"model_type": profile.model_type, "repo_id": {"source": "hub", "value": profile.default_repo}}
    for selection in (values, {**values, "execution_profile_id": profile.id}):
        assert runtime.loader_optional_runtime_requirement(
            profile.loader_module, profile.loader_action, selection, catalog_resolver=forbidden) == expected
        node = {"module": profile.loader_module, "action": profile.loader_action,
                "params": {key: {"value": value} for key, value in selection.items()}}
        graph = {"nodes": {"model": node}, "paths": [["model"]]}
        assert runtime.graph_optional_runtime_requirement(graph, catalog_resolver=forbidden) == expected
        runtime.assert_optional_runtime_ready(expected)
