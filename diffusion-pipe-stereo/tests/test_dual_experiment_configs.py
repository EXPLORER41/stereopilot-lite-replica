from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / 'examples'


def load_config(name):
    with open(EXAMPLES / name, 'rb') as handle:
        return tomllib.load(handle)


def assert_dual_contract(config):
    assert config['pipeline_stages'] == 1
    assert config['micro_batch_size_per_gpu'] == 1
    assert config['seed'] == 20260726
    assert config['model']['type'] == 'wan_stereo_dual'
    assert config['model']['cache_text_embeddings'] is True
    assert config['model']['stereo_loss_mode'] == 'cycle_recon'
    assert config['model']['cycle_detach'] is False
    assert config['model']['cycle_checkpoint_blocks'] is True
    assert config['optimizer']['type'] == 'AdamW'
    assert '/home/' not in str(config)
    assert 'C:\\Users' not in str(config)


def test_rtx5090_smoke_is_standard_adamw_ga1_two_updates():
    config = load_config('wan_stereo_dual_fullft_smoke_512_ga1_adamw.toml')
    assert_dual_contract(config)
    assert config['max_steps'] == 2
    assert config['gradient_accumulation_steps'] == 1
    assert config['warmup_steps'] == 0
    assert config['save_every_n_steps'] == 2


def test_high_vram_template_keeps_reference_ga16():
    config = load_config('wan_stereo_dual_fullft_832_ga16_adamw_high_vram_unvalidated.toml')
    assert_dual_contract(config)
    assert config['gradient_accumulation_steps'] == 16
    assert config['dataset'].endswith('wan_stereo_dataset.balanced5k_832_ga16.toml')
