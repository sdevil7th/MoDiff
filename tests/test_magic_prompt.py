"""Offline provider, normal graph dispatch and cancellation. No publisher code or weights."""
import asyncio
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from PIL import Image
import torch

from examples.ideogram_magic_prompt import artifacts, main, prepare
from modiff.custom_extensions import ExtensionError, ExtensionStore
from modiff.model_artifact_catalog import require_catalog_revision
from modules.DiffusersImage.main import IMAGE_PIPELINE_ADAPTERS, _tag_image_pipeline


SPEC = main.ExpandPrompt.params["pipeline"]["promptPreview"]


def pipeline(mode):
    result = type(SPEC["pipelineClass"], (), {})()
    result.text_encoder = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
    result._execution_device = "cuda:0"
    _tag_image_pipeline(result, IMAGE_PIPELINE_ADAPTERS[SPEC["pipelineClass"]], mode, SPEC["modelId"],
                        "hub", require_catalog_revision(SPEC["modelId"]))
    return result


@pytest.fixture
def snapshots(monkeypatch, tmp_path):
    # Present tiny dummy artifacts at the real pinned paths. Executing a
    # publisher file during inspection, activation or discovery would fail.
    cache = tmp_path / "hub"
    files = {}
    pins = {}
    for key, entries in artifacts.REVISIONS.items():
        repo, revision = key
        directory = cache / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
        pins[key] = {}
        for name in entries:
            alias = directory / name
            alias.parent.mkdir(exist_ok=True, parents=True)
            data = b'raise RuntimeError("unexpected import")\n' if name.endswith(".py") else name.encode()
            alias.write_bytes(data)
            pins[key][name] = hashlib.sha256(data).hexdigest()
            files[name] = alias
    monkeypatch.setattr(artifacts, "REVISIONS", pins)
    return cache, files


def test_preparation_blocks_unreviewed_source_before_creating_copy(snapshots, tmp_path):
    cache, files = snapshots
    with pytest.raises(ValueError, match="Source changed"):
        prepare.prepare(cache, tmp_path / "review")
    assert not (tmp_path / "review").exists()
    adapter = files["magic_prompt_lora/adapter_model.safetensors"]
    adapter.write_bytes(b"_" * adapter.stat().st_size)
    with pytest.raises(ValueError, match="adapter_model.safetensors"):
        artifacts.verified_files([cache])


def test_verification_blocks_escapes_and_isolates_extra_files(snapshots, tmp_path, monkeypatch):
    cache, files = snapshots
    monkeypatch.setattr("utils.huggingface._hf_cache_locations", lambda: [("test", cache)])
    config = files["config.json"]
    config.with_name("processor_config.json").write_bytes(b"unexpected extra configuration")
    with artifacts.verified_inputs() as view:
        assert (view / "config.json").read_bytes() == config.read_bytes()
        assert not (view / "processor_config.json").exists()
        assert not (view / "block.py").exists()
    assert not view.exists() and config.is_file()
    replacement = tmp_path / "config.json"
    config.replace(replacement)
    config.symlink_to(replacement)
    with pytest.raises(ValueError, match="outside"):
        artifacts.verified_files([cache])


def test_registry_and_ordered_edit_reach_text_cache(snapshots, tmp_path, monkeypatch):
    from modiff.server import WebServer
    from modules import MODULE_MAP

    cache, files = snapshots
    source = tmp_path / "review"
    # Bind the synthetic provider to the synthetic file digests.
    # It never loads the publisher modules or their runtime dependencies.
    fixture_code = Path(artifacts.__file__).read_text()
    for key, prior in prepare.PUBLISHER.items():
        digest = hashlib.sha256(files[key].read_bytes()).hexdigest()
        monkeypatch.setitem(prepare.PUBLISHER, key, digest)
        fixture_code = fixture_code.replace(prior, digest)
    prepare.prepare(cache, source)
    (source / "artifacts.py").write_text(fixture_code)
    (source / "requirements.txt").write_text("# Synthetic provider uses standard library fixtures.\n")
    assert not list(source.rglob("*.safetensors"))
    store = ExtensionStore(tmp_path / "custom")
    name = "PromptTest"
    module = "custom." + name
    item = store.stage(kind="local", source=str(source), name=name)
    assert item["runtimeRole"] == "manual" and not item["enabled"]
    assert item["preview"]["nodes"]["ExpandPrompt"]["params"]["pipeline"]["promptPreview"] == SPEC
    assert module not in sys.modules
    server = WebServer(modules={}, work_dir=str(tmp_path), data_dir=str(tmp_path / "data"))
    monkeypatch.setattr(server, "_extension_store", lambda: store)
    monkeypatch.setattr("modiff.NodeBase._server", lambda: server)
    try:
        registry = store.enable(name, code_hash=item["codeHash"], consent=True)
        monkeypatch.setitem(MODULE_MAP, module, registry)
        server.modules[module] = registry
        response = asyncio.run(server.nodes(SimpleNamespace(match_info={})))
        definition = json.loads(response.body)["nodes"][module + ".ExpandPrompt"]
        assert definition["params"]["pipeline"]["promptPreview"] == SPEC
        sources = [Image.new("RGB", (256 + 32 * i, 256)) for i in range(8)]
        caption = '{"instruction_caption":{"high_level_instruction":"Replace the café sign"}}'
        owner = pipeline("multi_image_reference_edit")
        server.node_cache["loader"] = SimpleNamespace(output={"pipeline": owner})
        server.node_cache["sources"] = SimpleNamespace(output={"image": sources})

        def rewrite(encoder, device, inputs, check, progress):
            assert encoder is owner.text_encoder and str(device) == "cuda:0"
            assert inputs["image"] == sources and inputs["height"] == inputs["width"] == 256
            assert inputs["prompt"] == "A café" and inputs["seed"] == 173
            assert callable(progress)
            check()
            return [caption]

        monkeypatch.setattr(sys.modules[module + ".main"], "_rewrite", rewrite)
        node = {"module": module, "action": "ExpandPrompt", "params": {
            "pipeline": {"sourceId": "loader", "sourceKey": "pipeline"},
            "reference": {"sourceId": "sources", "sourceKey": "image"},
            "expected_references": {"value": 8},
            "width": {"value": 0}, "height": {"value": 0},
            "prompt": {"value": "A café"}, "seed": {"value": 173},
        }}
        server.execute_node("preview", node, "test", quiet=True)
        request = SimpleNamespace(match_info={"node": "preview", "field": "caption", "index": "0"},
                                  query={}, headers={})
        result = asyncio.run(server.cache(request))
        assert result.content_type == "text/plain" and result.text == caption
        server.node_cache["sources"].output["image"] = sources[1:]
        with pytest.raises(RuntimeError, match="Expected 8 source images.*received 7"):
            server.execute_node("partial", node, "test", quiet=True)
        (store.path(name) / "block.py").write_text("# edited\n")
        with pytest.raises(ExtensionError, match="changed"):
            server.execute_node("preview", node, "test", quiet=True)
        changed = store.inspect(name)
        with pytest.raises(ExtensionError, match="pinned Magic Prompt"):
            store.enable(name, code_hash=changed["codeHash"], consent=True)
    finally:
        store.unload(name)
        if server._model_executor:
            server._model_executor.shutdown(wait=True)


def test_runtime_rejects_wrong_pipeline_refs_and_incomplete_responses(monkeypatch):
    stage = object.__new__(main.ExpandPrompt)
    stage._interrupt = False
    stage._sid = None
    scene = '{"compositional_deconstruction":{"background":"Dawn"}}'
    captions = [scene]
    monkeypatch.setattr(main, "_rewrite", lambda *_: captions)
    source = Image.new("RGB", (256, 256))
    owner = pipeline("text_to_image")
    assert stage.execute(owner, "Dawn", 512, 512, 173)["caption"] == scene
    assert stage.execute(owner, "Dawn", 512, 512, 173, expected_references=0)["caption"] == scene
    for expected in (-2, 1, 9, 0.5, False):
        with pytest.raises(ValueError):
            stage.execute(owner, "Dawn", 512, 512, 173, expected_references=expected)
    for width, prompt, refs in [(0, "Dawn", None), (512, "", None), (512, "Dawn", source),
                                 (512, "a" * 8193, None)]:
        with pytest.raises(ValueError):
            stage.execute(owner, prompt, width, 512, 173, refs)
    owner._modiff_image_revision = "0" * 40
    with pytest.raises(ValueError, match="pinned"):
        stage.execute(owner, "Dawn", 512, 512, 173)
    owner = pipeline("edit_image")
    with pytest.raises(ValueError, match="incomplete caption"):
        stage.execute(owner, "Edit", 512, 512, 173, source)
    for mode, count in [("edit_image", 2), ("multi_image_reference_edit", 9)]:
        with pytest.raises(ValueError, match="at most"):
            stage.execute(pipeline(mode), "Edit", 512, 512, 173, [source] * count)


def test_adapter_round_trip_after_interruption_uses_real_tiny_peft(tmp_path):
    """Exercise the installed Transformers/PEFT boundary without trained weights."""
    from peft import LoraConfig
    from transformers import Qwen3VLConfig, Qwen3VLModel

    config = Qwen3VLConfig(
        text_config=dict(hidden_size=8, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, intermediate_size=16, head_dim=8,
                         vocab_size=32, max_position_embeddings=64),
        vision_config=dict(hidden_size=8, depth=2, num_heads=2, intermediate_size=16,
                           out_hidden_size=8, patch_size=14),
    )
    stage = object.__new__(main.ExpandPrompt)
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(77)
        trained = Qwen3VLModel(config).eval()
        trained.add_adapter(LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "k_proj"],
                                       init_lora_weights=False))
        trained.save_pretrained(tmp_path)
        with pytest.raises(ValueError, match="another active adapter"):
            with main._adapt(trained, tmp_path, "cpu", stage._check):
                pytest.fail("unexpected activation")
        assert trained.peft_config
        owner = Qwen3VLModel(config).eval().to(torch.bfloat16)
        tokens = torch.tensor([[1, 2, 3]])
        baseline = owner(input_ids=tokens).last_hidden_state
        for cancel in (True, False):
            stage._interrupt = False
            try:
                with main._adapt(owner, tmp_path, "cpu", stage._check):
                    layers = [p.dtype for key, p in owner.named_parameters() if "lora_" in key]
                    assert set(layers) == {torch.float32}
                    stage._interrupt = cancel
                    adapted = owner(input_ids=tokens).last_hidden_state
                    assert not cancel and not torch.equal(adapted, baseline)
            except InterruptedError:
                assert cancel
            assert not getattr(owner, "peft_config", None)
            assert not any("lora_" in key for key, _ in owner.named_parameters())
            assert torch.equal(owner(input_ids=tokens).last_hidden_state, baseline)
