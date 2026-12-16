"""Offline component and partial-base assembly contracts. No model downloads."""

import asyncio
import hashlib
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import torch

from modiff import comfy_quantization as comfy
from modules.DiffusersImage import main as images
from modules.DiffusersRuntime.main import LoadPrequantizedDiffusersComponent


Z = "Comfy-Org/Z-Image-Turbo"
QWEN = "Comfy-Org/Qwen-Image"


def test_gguf_partial_download_retains_both_encoders_and_excludes_replaced_shards():
    from modiff.server import _reviewed_download_request
    artifact = "city96/FLUX.1-schnell-gguf"
    base = "black-forest-labs/FLUX.1-schnell"
    pin, selected = _reviewed_download_request(artifact, None, [], None)
    assert pin == "f495746ed9c5efcf4661f53ef05401dceadc17d2" and selected == ["flux1-schnell-Q4_0.gguf"]
    revision, partial = _reviewed_download_request(base, None, [], artifact)
    assert revision == "741f7c3ce8b383c54771c7003378a50191e9efe9"
    assert [name for name in partial if name.startswith("transformer/")] == ["transformer/config.json"]
    assert "text_encoder/model.safetensors" in partial
    assert "text_encoder_2/model.safetensors.index.json" in partial
    assert "tokenizer_2/spiece.model" in partial
    assert any("transformer/diffusion" in name for name in _reviewed_download_request(base, revision, [], None)[1])
    for files in (["*"], partial[:-1], [*partial, "transformer/extra.safetensors"]):
        with pytest.raises(ValueError, match="exact"):
            _reviewed_download_request(base, revision, files, artifact)


def _options(spec):
    return dict(filename=spec.filename, revision=spec.revision, component_class=spec.component_class,
                config_model=spec.base_repo, config_revision=spec.base_revision,
                subfolder="transformer", compute_dtype="bfloat16")


@pytest.mark.parametrize("repo", [Z, QWEN])
def test_only_non_transformer_weights_selected(repo):
    spec = comfy.COMFY_COMPONENTS[repo]
    files = comfy.base_files(repo)
    assert spec.base_repo == {Z: "Tongyi-MAI/Z-Image-Turbo", QWEN: "Qwen/Qwen-Image"}[repo]
    assert spec.byte_size == {Z: 6201001296, QWEN: 20533672381}[repo]
    assert len(spec.sha256) == 64
    assert spec.filename.endswith({Z: "z_image_turbo_int8_convrot.safetensors",
                                   QWEN: "qwen_image_fp8mixed.safetensors"}[repo])
    assert [file for file in files if file.startswith("transformer/")] == ["transformer/config.json"]
    assert {"model_index.json", "vae/diffusion_pytorch_model.safetensors", "text_encoder/config.json",
            "tokenizer/tokenizer_config.json", "scheduler/scheduler_config.json"} <= set(files)
    assert sum(file.startswith("text_encoder/") and file.endswith(".safetensors")
               for file in files) == {Z: 3, QWEN: 4}[repo]


@pytest.mark.parametrize("key,value", [
    ("filename", "../foo.safetensors"), ("revision", "main"), ("component_class", "FluxTransformer2DModel"),
    ("config_model", "Qwen/Qwen-Image-2512"), ("config_revision", "a" * 40),
    ("subfolder", "unet"), ("compute_dtype", "float16"),
])
def test_incompatible_metadata_refused_before_any_cache_or_runtime_lookup(key, value, monkeypatch):
    monkeypatch.setattr(comfy, "_require_runtime", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="reviewed"):
        comfy.load_component(QWEN, **{**_options(comfy.COMFY_COMPONENTS[QWEN]), key: value})


def test_regular_provider_cannot_load_comfy(monkeypatch):
    monkeypatch.setattr("modiff.runtime_overlays.exact_diffusers_provider_available", lambda _: False)
    monkeypatch.setattr("utils.huggingface.exact_cached_snapshot_path", Mock(side_effect=AssertionError))
    with pytest.raises(RuntimeError, match="Comfy"):
        comfy.load_component(Z, **_options(comfy.COMFY_COMPONENTS[Z]))


class _SyntheticLinear(torch.nn.Linear):
    """A marked layer for testing MoDiff's admission and recheck, without an optional runtime."""


@pytest.fixture(params=[Z, QWEN])
def fixture_component(request, monkeypatch, tmp_path):
    spec = comfy.COMFY_COMPONENTS[request.param]
    weights = tmp_path / "component" / spec.filename
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"tiny-fixture")
    spec = replace(spec, sha256=hashlib.sha256(weights.read_bytes()).hexdigest(), byte_size=weights.stat().st_size)
    monkeypatch.setitem(comfy.COMFY_COMPONENTS, spec.repo, spec)
    base = tmp_path / "base"
    for name in comfy.base_files(spec.repo):
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}")

    def snapshot(repo, revision, marker_file="model_index.json"):
        assert (repo, revision) in {(spec.repo, spec.revision), (spec.base_repo, spec.base_revision)}
        root = base if repo == spec.base_repo else tmp_path / "component"
        if not (root / marker_file).is_file():
            raise FileNotFoundError(marker_file)
        return root

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = _SyntheticLinear(4, 4)
            self.embedding = torch.nn.Linear(4, 4)
            self.projection.weight.comfy_quant = (dict(format="int8_tensorwise", params={"convrot": True})
                                                  if spec.repo == Z else dict(format="float8_e4m3fn"))

    model = Model()
    Model.from_single_file = Mock(return_value=model)
    config = Mock(return_value=object())
    monkeypatch.setattr(comfy, "_require_runtime", lambda: None)
    monkeypatch.setattr(comfy, "_bindings", lambda _: (Model, config, _SyntheticLinear))
    monkeypatch.setattr("utils.huggingface.exact_cached_snapshot_path", snapshot)
    return spec, model, config, weights, base


def _pipeline_args(spec, model):
    return dict(model_id={"source": "hub", "value": spec.base_repo}, revision=spec.base_revision,
                pipeline_class=spec.pipeline_class, mode="text_to_image", dtype="bfloat16",
                prequantized_transformer=model, auto_offload=False, device="cpu")


def _loader(monkeypatch):
    loader = images.LoadPipeline("comfy-component")
    monkeypatch.setattr(loader, "progress", Mock())
    monkeypatch.setattr(loader, "mm_add", Mock())
    monkeypatch.setattr(images, "apply_pipeline_offload", Mock())
    return loader


def test_injected_component_and_no_original_transformer_weights(fixture_component, monkeypatch):
    spec, model, config, weights, base = fixture_component
    result = comfy.load_component(spec.repo, **_options(spec))
    assert result["component"] is model and result["quantization"] == spec.label
    assert result["resolved_artifact"] == f"{spec.repo}@{spec.revision}:{spec.filename}"
    config.assert_called_once_with(compute_dtype=torch.bfloat16)
    model.from_single_file.assert_called_once_with(
        str(weights), config=str(base), subfolder="transformer", device="cpu",
        local_files_only=True, low_cpu_mem_usage=True, torch_dtype=torch.bfloat16,
        quantization_config=config.return_value,
    )
    supplied = {}

    class Pipeline:
        config_name = "model_index.json"

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert path == base and not list((base / "transformer").glob("*.safetensors"))
            supplied.update(kwargs)
            pipeline = cls()
            pipeline.transformer = kwargs["transformer"]
            return pipeline

    monkeypatch.setattr(images, "pipeline_class_from_name", lambda _: Pipeline)
    result = _loader(monkeypatch).execute(**_pipeline_args(spec, model))
    assert result["pipeline"].transformer is model
    assert supplied["local_files_only"] and supplied["use_safetensors"]
    assert "quantization_config" not in supplied


def test_component_rejects_corruption_before_conversion(fixture_component):
    spec, model, _, weights, _ = fixture_component
    for bad_bytes in (b"x", b"x" * spec.byte_size):
        weights.write_bytes(bad_bytes)
        with pytest.raises(RuntimeError, match="size|SHA-256"):
            comfy.load_component(spec.repo, **_options(spec))
        model.from_single_file.assert_not_called()


def test_action_populates_exact_file_and_keeps_gguf_default(fixture_component, monkeypatch):
    spec, model, *_ = fixture_component
    loader = LoadPrequantizedDiffusersComponent("comfy-file")
    values = {"artifact": {"source": "hub", "value": spec.repo}}
    assert loader.default_params["artifact"]["fieldOptions"]["suppressInitialFieldAction"] is True
    monkeypatch.setattr(loader, "set_field_value", values.update)
    monkeypatch.setattr(loader, "progress", Mock())
    handler = getattr(loader, loader.default_params["artifact"]["onChange"])
    handler(values, {"key": "artifact"})
    assert values == {"artifact": {"source": "hub", "value": spec.repo}, **_options(spec)}
    assert spec.component_class in loader.default_params["component_class"]["options"]
    assert loader.execute(**values)["component"] is model
    with pytest.raises(ValueError, match="Hub"):
        loader.execute(**{**values, "artifact": {"source": "local", "value": spec.repo}})
    values["artifact"] = loader.default_params["artifact"]["value"]
    handler(values, {"key": "artifact"})
    for key in _options(spec):
        assert values[key] == loader.default_params[key]["default"]


def test_field_action_has_no_model_ownership_or_initial_restore_rewrite():
    from modiff.field_metadata import metadata_field_callback

    node = LoadPrequantizedDiffusersComponent
    callback = metadata_field_callback(node.__name__, "update_artifact", module="modules.DiffusersRuntime",
                                       node_id="edit", sid="session")
    assert not hasattr(callback.__self__, "execute")
    defaults = node.params
    values = {"artifact": Z, "filename": "my-saved-filename.gguf"}
    callback.__self__.set_field_value = update = Mock()
    callback(values, {"key": "revision"})
    callback({"artifact": defaults["artifact"]["value"], "filename": values["filename"]}, {"key": "artifact"})
    update.assert_not_called()
    callback(values, {"key": "artifact"})
    update.assert_called_once_with(_options(comfy.COMFY_COMPONENTS[Z]))
    update.reset_mock()
    callback({"artifact": defaults["artifact"]["value"], "filename": comfy.COMFY_COMPONENTS[Z].filename},
             {"key": "artifact"})
    update.assert_called_once_with({key: defaults[key]["default"] for key in _options(comfy.COMFY_COMPONENTS[Z])})


def test_new_architecture_does_not_enable_arbitrary_gguf():
    loader = LoadPrequantizedDiffusersComponent("invalid-architecture")
    with pytest.raises(ValueError, match="reviewed"):
        loader.execute(artifact="example/arbitrary", revision="a" * 40,
                       filename="whatever.gguf", component_class="ZImageTransformer2DModel")


def test_node_rejects_wrong_selected_base_before_normalization(fixture_component, monkeypatch):
    spec, model, *_ = fixture_component
    comfy.load_component(spec.repo, **_options(spec))
    args = {**_pipeline_args(spec, model), "model_id": "Qwen/Qwen-Image-2512", "revision": None}
    with pytest.raises(ValueError, match="base"):
        _loader(monkeypatch)(**args)


def test_missing_text_encoder_never_triggers_a_base_download(fixture_component, monkeypatch):
    spec, model, _, _, base = fixture_component
    comfy.load_component(spec.repo, **_options(spec))
    next((base / "text_encoder").glob("*.safetensors")).unlink()
    monkeypatch.setattr(images, "pipeline_class_from_name", Mock(side_effect=AssertionError))
    with pytest.raises(FileNotFoundError, match="text_encoder"):
        _loader(monkeypatch).execute(**_pipeline_args(spec, model))


@pytest.mark.parametrize("repo", [Z, QWEN])
def test_manager_uses_same_bounded_selection_for_preview_and_submit(repo):
    from modiff.server import WebServer

    async def check():
        spec = comfy.COMFY_COMPONENTS[repo]
        server = WebServer(modules={})
        server.loop = asyncio.get_running_loop()
        server._run_hf_download_task = AsyncMock(return_value={"complete": True})
        plans = (
            (dict(repo_id=repo), [spec.filename], spec.revision),
            (dict(repo_id=spec.base_repo, prequantized_component=repo), sorted(comfy.base_files(repo)), spec.base_revision),
        )
        for query, files, revision in plans:
            request = SimpleNamespace(query=query)
            with patch("modiff.server.plan_hub_model_download", return_value={}) as planner:
                response = await server.hf_download_plan(request)
                assert response.status == 200
                planner.assert_called_once_with(query["repo_id"], files, revision)
            response = await server.hf_download(SimpleNamespace(can_read_body=True, json=AsyncMock(return_value=query)))
            assert response.status == 200
            actual_repo, entry = server._run_hf_download_task.call_args.args
            assert actual_repo == query["repo_id"]
            assert entry["revision"] == revision and entry["requested_files"] == files
            server._run_hf_download_task.reset_mock()
            for override in (dict(file="*"), dict(revision="a" * 40), dict(prequantized_component="unreviewed/example"),
                             dict(prequantized_component=[])):
                with patch("modiff.server.plan_hub_model_download", side_effect=AssertionError):
                    bad = {**query, **override}
                    assert (await server.hf_download_plan(SimpleNamespace(query=bad))).status == 400
                    assert (await server.hf_download(SimpleNamespace(query=bad))).status == 400
                    server._run_hf_download_task.assert_not_called()
        # A plain base model request still needs the original transformer.
        with patch("modiff.server.plan_hub_model_download", return_value={}) as planner:
            await server.hf_download_plan(SimpleNamespace(query={"repo_id": spec.base_repo}))
            requested = planner.call_args.args[1]
            assert not requested or any(filename.startswith("transformer/") and filename.endswith(".safetensors")
                                        for filename in requested)

    asyncio.run(check())


def test_layer_marker_must_match_the_file(fixture_component):
    spec, model, *_ = fixture_component
    for invalid in ({}, {"format": "int8_tensorwise", "convrot": False}, {"format": "nvfp4"}):
        model.projection.weight.comfy_quant = invalid
        with pytest.raises(ValueError, match="quantized"):
            comfy.load_component(spec.repo, **_options(spec))


def test_wrong_base_double_quantization_or_tampering_stops_before_pipeline(fixture_component, monkeypatch):
    spec, model, *_ = fixture_component
    comfy.load_component(spec.repo, **_options(spec))
    monkeypatch.setattr(images, "pipeline_class_from_name", Mock(side_effect=AssertionError))
    node = _loader(monkeypatch)
    args = _pipeline_args(spec, model)
    for override in (dict(model_id="Qwen/Qwen-Image-2512", revision=None), dict(dtype="float16"),
                     dict(quantization_mode="bnb_4bit"), dict(quantized_components=["transformer"]),
                     dict(execution_recipe={"quantization_config": {"disabled": True}}),
                     dict(execution_recipe={"offload_mode": "group_disk"}),
                     dict(execution_recipe={"layerwise_casting": True})):
        with pytest.raises(ValueError):
            node.execute(**{**args, **override})
    model._modiff_prequantized_component_contract["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="reviewed"):
        node.execute(**args)
