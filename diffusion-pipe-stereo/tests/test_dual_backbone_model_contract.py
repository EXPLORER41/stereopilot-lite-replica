import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / 'models' / 'wan_stereo_dual.py'
UTILS_PATH = ROOT / 'models' / 'wan_stereo_dual_utils.py'


class TinyDirectionalModel(nn.Module):
    def __init__(self, weight=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(float(weight)))

    def forward(self, value):
        return value * self.weight


class StubWanStereoPipeline:
    def __init__(self, config):
        self.config = config
        self.model_config = config['model']
        self.cache_text_embeddings = self.model_config.get('cache_text_embeddings', True)

    def _stereo_loss_mode(self):
        return self.model_config.get('stereo_loss_mode', 'single_direction')

    def load_diffusion_model(self):
        self.transformer = TinyDirectionalModel()


class StubStereoCycleLayer(nn.Module):
    def __init__(self, model, text_encoder, cycle_detach=True, checkpoint_blocks=True):
        super().__init__()
        self.model = model

    def _forward_once(self, value, timestep, text_embeddings_or_ids, seq_lens_or_text_mask, domain_label):
        return self.model(value)


def load_dual_module(monkeypatch):
    models_package = types.ModuleType('models')
    models_package.__path__ = []
    monkeypatch.setitem(sys.modules, 'models', models_package)

    wan_stereo_module = types.ModuleType('models.wan_stereo')
    wan_stereo_module.WanStereoPipeline = StubWanStereoPipeline
    wan_stereo_module.StereoCycleLayer = StubStereoCycleLayer
    monkeypatch.setitem(sys.modules, 'models.wan_stereo', wan_stereo_module)

    utils_spec = importlib.util.spec_from_file_location('models.wan_stereo_dual_utils', UTILS_PATH)
    utils_module = importlib.util.module_from_spec(utils_spec)
    monkeypatch.setitem(sys.modules, 'models.wan_stereo_dual_utils', utils_module)
    utils_spec.loader.exec_module(utils_module)

    save_calls = []
    safetensors_module = types.ModuleType('safetensors')
    safetensors_module.__path__ = []
    safetensors_torch_module = types.ModuleType('safetensors.torch')

    def save_file(state_dict, path, metadata):
        save_calls.append({
            'state_dict': dict(state_dict),
            'path': Path(path),
            'metadata': dict(metadata),
        })

    safetensors_torch_module.save_file = save_file
    safetensors_module.torch = safetensors_torch_module
    monkeypatch.setitem(sys.modules, 'safetensors', safetensors_module)
    monkeypatch.setitem(sys.modules, 'safetensors.torch', safetensors_torch_module)

    model_spec = importlib.util.spec_from_file_location('models.wan_stereo_dual', MODEL_PATH)
    model_module = importlib.util.module_from_spec(model_spec)
    monkeypatch.setitem(sys.modules, 'models.wan_stereo_dual', model_module)
    model_spec.loader.exec_module(model_module)
    return model_module, save_calls


def make_config(**model_overrides):
    model_config = {
        'stereo_loss_mode': 'cycle_recon',
        'cache_text_embeddings': True,
        'cycle_detach': False,
        'cycle_checkpoint_blocks': True,
    }
    model_config.update(model_overrides)
    return {'pipeline_stages': 1, 'model': model_config}


def test_pipeline_constructs_independent_directional_parameters(monkeypatch):
    module, _ = load_dual_module(monkeypatch)
    pipeline = module.WanStereoDualPipeline(make_config())
    assert pipeline.name == 'wan_stereo_dual'
    assert pipeline.cache_namespace == 'wan_stereo'
    pipeline.load_diffusion_model()

    assert pipeline.transformer is pipeline.l2r_transformer
    assert pipeline.l2r_transformer.weight.item() == pipeline.r2l_transformer.weight.item()
    assert pipeline.l2r_transformer.weight.data_ptr() != pipeline.r2l_transformer.weight.data_ptr()
    assert pipeline.l2r_transformer.weight.original_name == 'l2r_transformer.weight'
    assert pipeline.r2l_transformer.weight.original_name == 'r2l_transformer.weight'

    layer = pipeline.to_layers()[0]
    assert {id(parameter) for parameter in layer.parameters()} == {
        id(pipeline.l2r_transformer.weight),
        id(pipeline.r2l_transformer.weight),
    }


def test_direction_routing_and_cycle_gradient(monkeypatch):
    module, _ = load_dual_module(monkeypatch)
    l2r = TinyDirectionalModel(weight=2.0)
    r2l = TinyDirectionalModel(weight=5.0)
    layer = module.StereoDualCycleLayer(l2r, r2l, text_encoder=None, cycle_detach=False)

    pred_right, pred_left, cycle_left, _, _ = layer((
        torch.tensor(2.0), torch.tensor(3.0), None, None, None, None,
    ))
    assert pred_right.item() == 4.0
    assert pred_left.item() == 15.0
    assert cycle_left.item() == 20.0

    cycle_left.backward()
    assert l2r.weight.grad.item() == 10.0
    assert r2l.weight.grad.item() == 4.0


def test_cycle_detach_blocks_cycle_gradient_into_l2r(monkeypatch):
    module, _ = load_dual_module(monkeypatch)
    l2r = TinyDirectionalModel(weight=2.0)
    r2l = TinyDirectionalModel(weight=5.0)
    layer = module.StereoDualCycleLayer(l2r, r2l, text_encoder=None, cycle_detach=True)

    _, _, cycle_left, _, _ = layer((
        torch.tensor(2.0), torch.tensor(3.0), None, None, None, None,
    ))
    cycle_left.backward()
    assert l2r.weight.grad is None
    assert r2l.weight.grad.item() == 4.0


@pytest.mark.parametrize(
    'config, expected_message',
    [
        ({
            'pipeline_stages': 2,
            'model': {'stereo_loss_mode': 'cycle_recon', 'cache_text_embeddings': True},
        }, 'pipeline_stages=1'),
        (make_config(cache_text_embeddings=False), 'cache_text_embeddings=true'),
        ({**make_config(), 'adapter': {'type': 'lora'}}, 'FullFT only'),
    ],
)
def test_rejects_unsupported_execution_modes(monkeypatch, config, expected_message):
    module, _ = load_dual_module(monkeypatch)
    with pytest.raises(ValueError, match=expected_message):
        module.WanStereoDualPipeline(config)


def test_save_contract_separates_l2r_and_r2l(monkeypatch, tmp_path):
    module, save_calls = load_dual_module(monkeypatch)
    pipeline = module.WanStereoDualPipeline(make_config())
    state_dict = {
        'l2r_transformer.weight': torch.tensor([1.0]),
        'r2l_transformer.weight': torch.tensor([2.0]),
    }

    pipeline.save_model(tmp_path, state_dict)

    assert len(save_calls) == 2
    assert save_calls[0]['path'].name == 'model.safetensors'
    assert save_calls[0]['state_dict']['weight'].item() == 1.0
    assert save_calls[1]['path'].name == 'r2l_model.safetensors'
    assert save_calls[1]['state_dict']['weight'].item() == 2.0

    manifest = json.loads((tmp_path / 'dual_backbone_manifest.json').read_text(encoding='utf-8'))
    assert manifest['paper_parameterization'] == 'two_independent_transformers'
    assert manifest['cycle_detach'] is False
    assert manifest['pipeline_stages'] == 1
