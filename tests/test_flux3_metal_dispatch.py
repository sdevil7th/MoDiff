"""Opt-in joined FLUX.3 stages on Apple Metal using offline synthetic weights.

Run with MODIFF_RUN_FLUX3_TINY_MPS=1 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
and python -m pytest -q tests/test_flux3_metal_dispatch.py. This checks actual
MPS placement and upstream parity, without granting pretrained model fit.
"""
import os

import pytest
import torch

import test_flux3_bfl_stage_dispatch as joined


pytestmark = pytest.mark.skipif(os.environ.get('MODIFF_RUN_FLUX3_TINY_MPS') != '1',
                               reason='Requires an explicit Apple Metal test run.')
stage_runtime = joined.stage_runtime


@pytest.mark.parametrize('pair', joined.PAIRS, ids=lambda row: row[0])
@pytest.mark.parametrize('reference_count', [0, 1, 2])
def test_native_joined_stages_on_metal(stage_runtime, pair, reference_count):
    from modiff.diffusers_base_routes import reviewed_base_diffusers_available

    assert reviewed_base_diffusers_available()
    assert os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') == '0'
    assert torch.backends.mps.is_available(), 'The Metal lane requires a real Apple MPS device.'
    joined.assert_joined_stages(stage_runtime, pair, 'native', reference_count, device='mps:0')
