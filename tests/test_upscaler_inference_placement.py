import torch


def test_records_the_loaded_tensors_without_guessing_from_checkpoint_or_requested_device():
    from modules.Spandrel.main import observed_placement

    net = torch.nn.Conv2d(3, 3, 1).to(dtype=torch.float64)
    class Descriptor:
        model = net

    placement = observed_placement(Descriptor())
    assert placement["floatingDtypes"] == ["float64"]
    assert placement["devices"] == ["cpu"]
    assert placement["parameterCount"] == 2
    assert placement["hookedModules"] == 0
    net.register_buffer("other", torch.ones(1, dtype=torch.float16))
    net._hf_hook = object()
    placement = observed_placement(Descriptor())
    assert placement["floatingDtypes"] == ["float16", "float64"]
    assert placement["hookedModules"] == 1
    assert observed_placement(object()) is None

def test_placement_is_retained_only_for_the_builtin_owner_and_within_the_receipt_budget(monkeypatch):
    from modiff import execution_input_provenance as provenance

    owner = {"module": "modules.Spandrel", "action": "Upscaler", "params": {}}
    record = {"fields": {}, "omittedFields": {}, "inferencePlacement": {"devices": ["cuda:0"]}}
    custom = provenance.bind_generation_input_origins("a", {**owner, "module": "custom"}, record)
    assert "inferencePlacement" not in custom
    bound = provenance.bind_generation_input_origins("a", owner, record)
    result = provenance.build_resolved_execution_inputs(
        {"nodes": {"a": owner}}, {"a": bound}, task_id="run", attempt_index=0, node_id="a"
    )
    assert result["nodes"][0]["inferencePlacement"] == record["inferencePlacement"]
    monkeypatch.setattr(provenance, "MAX_RECORD_BYTES", 16)
    clipped = provenance.build_resolved_execution_inputs(
        {"nodes": {"a": owner}}, {"a": bound}, task_id="run", attempt_index=0, node_id="a"
    )
    assert "inferencePlacement" not in clipped["nodes"][0]
    assert clipped["nodes"][0]["fields"] == {}
