"""The application manager must preserve the same isolation as Diffusers."""

import pytest

from modiff.flux3_lora_placement import assert_manager_placement_scope


@pytest.mark.parametrize("application", [False, True])
def test_model_cpu_placement_requires_exclusive_ownership(application):
    from diffusers import ComponentsManager
    from torch.nn import Linear
    from modules.ModularDiffusers import _MoDiffComponentsManager

    manager = _MoDiffComponentsManager() if application else ComponentsManager()
    transformer = Linear(1, 1)
    manager.add("transformer", transformer, collection="mine")
    assert_manager_placement_scope(manager, "mine")
    with pytest.raises(ValueError, match="another neural owner"):
        assert_manager_placement_scope(manager, "other")
    manager.add("transformer", transformer, collection="other")
    with pytest.raises(ValueError, match="another neural owner"):
        assert_manager_placement_scope(manager, "mine")


def test_model_cpu_rejects_unknown_manager_subclasses():
    from modules.ModularDiffusers import _MoDiffComponentsManager

    class Unreviewed(_MoDiffComponentsManager):
        pass

    with pytest.raises(ValueError, match="genuine component manager"):
        assert_manager_placement_scope(Unreviewed(), "mine")
