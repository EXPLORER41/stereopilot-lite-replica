import argparse
from collections import Counter
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import torch


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_schema(path):
    from safetensors import safe_open

    schema = {}
    with safe_open(path, framework='pt', device='cpu') as handle:
        for key in handle.keys():
            tensor = handle.get_slice(key)
            schema[key] = {
                'shape': list(tensor.get_shape()),
                'dtype': str(tensor.get_dtype()),
            }
    return schema


def scalar_number(value):
    if torch.is_tensor(value) and value.numel() == 1:
        return value.item()
    if isinstance(value, (int, float)):
        return value
    return None


def inspect_embedded_optimizer(model_state_files):
    embedded = []
    for path in model_state_files:
        try:
            payload = torch.load(
                path,
                map_location='cpu',
                mmap=True,
                weights_only=True,
            )
        except Exception as error:
            raise SystemExit(
                f'could not safely inspect DeepSpeed model state {path}: {error}'
            ) from error

        optimizer = payload.get('optimizer') if isinstance(payload, Mapping) else None
        state = optimizer.get('state') if isinstance(optimizer, Mapping) else None
        if not isinstance(state, Mapping) or not state:
            continue

        field_counts = Counter()
        optimizer_steps = Counter()
        for entry in state.values():
            if not isinstance(entry, Mapping):
                continue
            field_counts.update(str(key) for key in entry)
            step = scalar_number(entry.get('step'))
            if step is not None:
                optimizer_steps[str(step)] += 1

        scheduler = payload.get('lr_scheduler')
        custom_loader = payload.get('custom_loader')
        embedded.append({
            'path': str(path),
            'optimizer_state_entries': len(state),
            'optimizer_state_field_counts': dict(sorted(field_counts.items())),
            'optimizer_step_counts': dict(sorted(optimizer_steps.items())),
            'global_steps': scalar_number(payload.get('global_steps')),
            'step': scalar_number(payload.get('step')),
            'skipped_steps': scalar_number(payload.get('skipped_steps')),
            'global_samples': scalar_number(payload.get('global_samples')),
            'examples': scalar_number(payload.get('examples')),
            'scheduler_last_epoch': (
                scalar_number(scheduler.get('last_epoch'))
                if isinstance(scheduler, Mapping)
                else None
            ),
            'custom_loader': dict(custom_loader) if isinstance(custom_loader, Mapping) else None,
        })
    return embedded


def validate_standard_adamw_state(summary, expected_step):
    entries = summary['optimizer_state_entries']
    field_counts = summary['optimizer_state_field_counts']
    for field in ('step', 'exp_avg', 'exp_avg_sq'):
        if field_counts.get(field) != entries:
            raise SystemExit(
                f'standard AdamW state field {field} is not present in all {entries} entries'
            )

    expected_step_counts = {str(float(expected_step)): entries}
    if summary['optimizer_step_counts'] != expected_step_counts:
        raise SystemExit(
            'optimizer state steps do not all match expected step '
            f'{expected_step}: {summary["optimizer_step_counts"]}'
        )

    for field in ('global_steps', 'step', 'scheduler_last_epoch'):
        if summary[field] != expected_step:
            raise SystemExit(
                f'checkpoint {field} does not match expected step '
                f'{expected_step}: {summary[field]}'
            )
    if summary['skipped_steps'] != 0:
        raise SystemExit(f'checkpoint reports skipped_steps={summary["skipped_steps"]}')


def main():
    parser = argparse.ArgumentParser(
        description='Validate StereoPilot dual L2R/R2L exports and optional DeepSpeed state.'
    )
    parser.add_argument('export_dir')
    parser.add_argument('--checkpoint-dir')
    parser.add_argument('--expected-step', type=int)
    parser.add_argument('--require-standard-adamw-state', action='store_true')
    args = parser.parse_args()

    if args.require_standard_adamw_state and args.expected_step is None:
        parser.error('--require-standard-adamw-state requires --expected-step')

    export_dir = Path(args.export_dir).resolve()
    manifest_path = export_dir / 'dual_backbone_manifest.json'
    if not manifest_path.is_file():
        raise SystemExit(f'missing manifest: {manifest_path}')

    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('model_type') != 'wan_stereo_dual':
        raise SystemExit('manifest model_type is not wan_stereo_dual')

    l2r_path = export_dir / manifest.get('left_to_right', 'model.safetensors')
    r2l_path = export_dir / manifest.get('right_to_left', 'r2l_model.safetensors')
    for path in (l2r_path, r2l_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f'missing or empty directional export: {path}')

    l2r_schema = tensor_schema(l2r_path)
    r2l_schema = tensor_schema(r2l_path)
    if l2r_schema != r2l_schema:
        raise SystemExit('L2R and R2L tensor schemas differ')
    if len(l2r_schema) != manifest.get('parameter_tensors_per_direction'):
        raise SystemExit('manifest tensor count does not match directional exports')

    l2r_hash = sha256(l2r_path)
    r2l_hash = sha256(r2l_path)
    if l2r_hash == r2l_hash:
        raise SystemExit('L2R and R2L exports are byte-identical')

    result = {
        'export_dir': str(export_dir),
        'tensor_count_per_direction': len(l2r_schema),
        'l2r_bytes': l2r_path.stat().st_size,
        'r2l_bytes': r2l_path.stat().st_size,
        'l2r_sha256': l2r_hash,
        'r2l_sha256': r2l_hash,
    }

    if args.checkpoint_dir:
        checkpoint_dir = Path(args.checkpoint_dir).resolve()
        model_states = sorted(
            path for path in checkpoint_dir.glob('*model_states.pt')
            if path.is_file() and path.stat().st_size > 0
        )
        optimizer_states = sorted(
            path for path in checkpoint_dir.glob('*optim_states.pt')
            if path.is_file() and path.stat().st_size > 0
        )
        if not model_states:
            raise SystemExit('checkpoint does not contain a non-empty DeepSpeed model state file')

        embedded_optimizer_states = []
        if not optimizer_states:
            embedded_optimizer_states = inspect_embedded_optimizer(model_states)
        if not optimizer_states and not embedded_optimizer_states:
            raise SystemExit(
                'checkpoint contains neither a separate DeepSpeed optimizer-state file '
                'nor a non-empty embedded optimizer state'
            )

        if optimizer_states:
            optimizer_layout = 'separate_optim_states'
            if args.expected_step is not None or args.require_standard_adamw_state:
                raise SystemExit(
                    'step-aware optimizer validation currently requires the stage-0 '
                    'embedded optimizer layout'
                )
        else:
            optimizer_layout = 'embedded_in_model_states'
            if len(embedded_optimizer_states) != 1:
                raise SystemExit(
                    'expected exactly one model-state file carrying embedded optimizer '
                    f'state, found {len(embedded_optimizer_states)}'
                )
            if args.expected_step is not None:
                summary = embedded_optimizer_states[0]
                if summary['global_steps'] != args.expected_step or summary['step'] != args.expected_step:
                    raise SystemExit(
                        f'checkpoint step does not match expected step {args.expected_step}'
                    )
            if args.require_standard_adamw_state:
                validate_standard_adamw_state(embedded_optimizer_states[0], args.expected_step)

        result['checkpoint_dir'] = str(checkpoint_dir)
        result['checkpoint_model_state_files'] = len(model_states)
        result['checkpoint_optimizer_state_layout'] = optimizer_layout
        result['checkpoint_separate_optimizer_state_files'] = len(optimizer_states)
        result['checkpoint_embedded_optimizer_states'] = embedded_optimizer_states

    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
