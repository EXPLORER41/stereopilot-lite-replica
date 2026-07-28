import importlib.util
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
VALIDATOR_PATH = ROOT / 'tools' / 'validate_wan_stereo_dual_artifacts.py'
SPEC = importlib.util.spec_from_file_location('dual_artifact_validator', VALIDATOR_PATH)
VALIDATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VALIDATOR)


def save_model_state(path, optimizer=None, step=2):
    payload = {'global_steps': step, 'step': step, 'skipped_steps': 0}
    if optimizer is not None:
        payload.update({
            'optimizer': optimizer,
            'lr_scheduler': {'last_epoch': step},
            'global_samples': step,
            'examples': step,
            'custom_loader': {'epoch': 1, 'num_batches_pulled': step + 1},
        })
    torch.save(payload, path)


def adamw_optimizer(step=2):
    return {
        'state': {
            0: {
                'step': torch.tensor(float(step)),
                'exp_avg': torch.zeros(1),
                'exp_avg_sq': torch.zeros(1),
            },
            1: {
                'step': torch.tensor(float(step)),
                'exp_avg': torch.zeros(1),
                'exp_avg_sq': torch.zeros(1),
            },
        },
        'param_groups': [{'params': [0, 1]}],
    }


def test_accepts_stage0_embedded_standard_adamw_state(tmp_path):
    layer = tmp_path / 'layer_00-model_states.pt'
    rank = tmp_path / 'mp_rank_00_model_states.pt'
    save_model_state(layer)
    save_model_state(rank, adamw_optimizer())

    summaries = VALIDATOR.inspect_embedded_optimizer(sorted(tmp_path.glob('*model_states.pt')))
    assert len(summaries) == 1
    assert summaries[0]['optimizer_state_entries'] == 2
    assert summaries[0]['optimizer_step_counts'] == {'2.0': 2}
    VALIDATOR.validate_standard_adamw_state(summaries[0], expected_step=2)


@pytest.mark.parametrize('optimizer', [None, {}, {'state': {}}])
def test_rejects_missing_or_empty_embedded_optimizer_state(tmp_path, optimizer):
    path = tmp_path / 'mp_rank_00_model_states.pt'
    save_model_state(path, optimizer)
    assert VALIDATOR.inspect_embedded_optimizer([path]) == []


def test_rejects_adamw_state_with_wrong_step(tmp_path):
    path = tmp_path / 'mp_rank_00_model_states.pt'
    save_model_state(path, adamw_optimizer(step=1), step=2)
    summary = VALIDATOR.inspect_embedded_optimizer([path])[0]
    with pytest.raises(SystemExit, match='optimizer state steps'):
        VALIDATOR.validate_standard_adamw_state(summary, expected_step=2)


def test_rejects_adamw_state_with_missing_moment(tmp_path):
    path = tmp_path / 'mp_rank_00_model_states.pt'
    optimizer = adamw_optimizer()
    del optimizer['state'][1]['exp_avg_sq']
    save_model_state(path, optimizer)
    summary = VALIDATOR.inspect_embedded_optimizer([path])[0]
    with pytest.raises(SystemExit, match='exp_avg_sq'):
        VALIDATOR.validate_standard_adamw_state(summary, expected_step=2)


def test_reports_corrupt_model_state(tmp_path):
    path = tmp_path / 'mp_rank_00_model_states.pt'
    path.write_bytes(b'not a torch checkpoint')
    with pytest.raises(SystemExit, match='could not safely inspect.*mp_rank_00'):
        VALIDATOR.inspect_embedded_optimizer([path])
