import copy
import json

import safetensors.torch
from torch import nn

from models.wan_stereo import StereoCycleLayer, WanStereoPipeline
from models.wan_stereo_dual_utils import (
    assign_directional_original_names,
    duplicate_parameter_original_names,
    shared_parameter_storage_names,
    split_dual_state_dict,
)


class WanStereoDualPipeline(WanStereoPipeline):
    """Paper-faithful StereoPilot training with independent L2R and R2L DiTs.

    This class intentionally remains separate from ``WanStereoPipeline`` so the
    existing shared-backbone experiments and checkpoints keep their meaning.
    Both directional models start from identical Wan2.1 weights, then optimize
    independently under the same bidirectional reconstruction and cycle loss.
    """

    # Keep model identity separate from cache compatibility. The dual model
    # changes only the Transformer topology, so its VAE latents and text
    # embeddings are byte-compatible with the existing wan_stereo cache.
    name = 'wan_stereo_dual'
    cache_namespace = 'wan_stereo'

    def __init__(self, config):
        super().__init__(config)
        if self._stereo_loss_mode() != 'cycle_recon':
            raise ValueError('wan_stereo_dual currently requires stereo_loss_mode="cycle_recon"')
        if int(config.get('pipeline_stages', 1)) != 1:
            raise ValueError(
                'wan_stereo_dual v0 keeps both directional Transformers in one '
                'pipeline layer and therefore requires pipeline_stages=1'
            )
        if not self.cache_text_embeddings:
            raise ValueError(
                'wan_stereo_dual v0 requires model.cache_text_embeddings=true; '
                'the controlled experiment reuses the existing cached text embeddings'
            )
        if config.get('adapter') is not None:
            raise ValueError('wan_stereo_dual v0 supports FullFT only, not adapters/LoRA')
        self.name = 'wan_stereo_dual'
        self.cache_namespace = 'wan_stereo'

    def load_diffusion_model(self):
        super().load_diffusion_model()

        # The first model is the inference-facing L2R generator. Deep-copy while
        # it is still on CPU so the R2L generator starts identically but owns
        # completely independent parameter storage.
        self.l2r_transformer = self.transformer
        self.r2l_transformer = copy.deepcopy(self.l2r_transformer)
        self.r2l_transformer.train()

        assign_directional_original_names(self.l2r_transformer, self.r2l_transformer)
        shared = shared_parameter_storage_names(self.l2r_transformer, self.r2l_transformer)
        if shared:
            raise RuntimeError(
                'Dual-backbone construction accidentally shared parameter storage: '
                + ', '.join(shared[:5])
            )
        duplicate_names = duplicate_parameter_original_names(
            self.l2r_transformer,
            self.r2l_transformer,
        )
        if duplicate_names:
            raise RuntimeError(
                'Dual-backbone Saver names collide across directions: '
                + ', '.join(duplicate_names[:5])
            )

        l2r_count = sum(parameter.numel() for parameter in self.l2r_transformer.parameters())
        r2l_count = sum(parameter.numel() for parameter in self.r2l_transformer.parameters())
        if l2r_count != r2l_count:
            raise RuntimeError(f'Directional parameter counts differ: L2R={l2r_count}, R2L={r2l_count}')
        print(
            'Initialized independent StereoPilot Transformers: '
            f'L2R={l2r_count:,}, R2L={r2l_count:,}, total={l2r_count + r2l_count:,}'
        )

    def configure_adapter(self, adapter_config):
        raise NotImplementedError('wan_stereo_dual v0 supports FullFT only, not adapters/LoRA')

    def to_layers(self):
        text_encoder = None if self.cache_text_embeddings else self.text_encoder.model
        layer = StereoDualCycleLayer(
            self.l2r_transformer,
            self.r2l_transformer,
            text_encoder,
            cycle_detach=bool(self.model_config.get('cycle_detach', False)),
            checkpoint_blocks=bool(self.model_config.get('cycle_checkpoint_blocks', True)),
        )

        expected_parameter_ids = {
            id(parameter)
            for model in (self.l2r_transformer, self.r2l_transformer)
            for parameter in model.parameters()
        }
        layer_parameter_ids = {id(parameter) for parameter in layer.parameters()}
        if layer_parameter_ids != expected_parameter_ids:
            missing = len(expected_parameter_ids - layer_parameter_ids)
            unexpected = len(layer_parameter_ids - expected_parameter_ids)
            raise RuntimeError(
                'StereoDualCycleLayer parameter coverage mismatch: '
                f'missing={missing}, unexpected={unexpected}'
            )
        return [layer]

    def save_model(self, save_dir, state_dict):
        """Save L2R in the normal inference filename and R2L alongside it."""
        save_dir.mkdir(parents=True, exist_ok=True)
        l2r_state_dict, r2l_state_dict = split_dual_state_dict(state_dict)
        l2r_state_dict = {
            name: value.detach().to(device='cpu').contiguous()
            for name, value in l2r_state_dict.items()
        }
        r2l_state_dict = {
            name: value.detach().to(device='cpu').contiguous()
            for name, value in r2l_state_dict.items()
        }

        safetensors.torch.save_file(
            l2r_state_dict,
            save_dir / 'model.safetensors',
            metadata={'format': 'pt', 'direction': 'left_to_right'},
        )
        safetensors.torch.save_file(
            r2l_state_dict,
            save_dir / 'r2l_model.safetensors',
            metadata={'format': 'pt', 'direction': 'right_to_left'},
        )
        manifest = {
            'model_type': 'wan_stereo_dual',
            'paper_parameterization': 'two_independent_transformers',
            'left_to_right': 'model.safetensors',
            'right_to_left': 'r2l_model.safetensors',
            'parameter_tensors_per_direction': len(l2r_state_dict),
            'cycle_detach': bool(self.model_config.get('cycle_detach', False)),
            'pipeline_stages': int(self.config.get('pipeline_stages', 1)),
        }
        with open(save_dir / 'dual_backbone_manifest.json', 'w', encoding='utf-8') as handle:
            json.dump(manifest, handle, indent=2)


class StereoDualCycleLayer(nn.Module):
    """Route each direction through its own Transformer parameter set."""

    def __init__(
        self,
        l2r_model,
        r2l_model,
        text_encoder,
        cycle_detach=False,
        checkpoint_blocks=True,
    ):
        super().__init__()
        self.left_to_right = StereoCycleLayer(
            l2r_model,
            text_encoder,
            cycle_detach=cycle_detach,
            checkpoint_blocks=checkpoint_blocks,
        )
        self.right_to_left = StereoCycleLayer(
            r2l_model,
            text_encoder,
            cycle_detach=cycle_detach,
            checkpoint_blocks=checkpoint_blocks,
        )
        self.cycle_detach = cycle_detach

    def forward(self, inputs):
        left, right, t, text_embeddings_or_ids, seq_lens_or_text_mask, domain_label = inputs

        pred_right = self.left_to_right._forward_once(
            left,
            t,
            text_embeddings_or_ids,
            seq_lens_or_text_mask,
            domain_label,
        )
        pred_left = self.right_to_left._forward_once(
            right,
            t,
            text_embeddings_or_ids,
            seq_lens_or_text_mask,
            domain_label,
        )
        cycle_input = pred_right.detach() if self.cycle_detach else pred_right
        cycle_left = self.right_to_left._forward_once(
            cycle_input,
            t,
            text_embeddings_or_ids,
            seq_lens_or_text_mask,
            domain_label,
        )
        return pred_right, pred_left, cycle_left, right, left
