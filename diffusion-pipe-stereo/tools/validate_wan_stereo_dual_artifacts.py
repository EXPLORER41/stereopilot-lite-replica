import argparse
import hashlib
import json
from pathlib import Path

from safetensors import safe_open


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_schema(path):
    schema = {}
    with safe_open(path, framework='pt', device='cpu') as handle:
        for key in handle.keys():
            tensor = handle.get_slice(key)
            schema[key] = {
                'shape': list(tensor.get_shape()),
                'dtype': str(tensor.get_dtype()),
            }
    return schema


def main():
    parser = argparse.ArgumentParser(
        description='Validate StereoPilot dual L2R/R2L exports and optional DeepSpeed state.'
    )
    parser.add_argument('export_dir')
    parser.add_argument('--checkpoint-dir')
    args = parser.parse_args()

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
        model_states = list(checkpoint_dir.rglob('*model_states.pt'))
        optimizer_states = list(checkpoint_dir.rglob('*optim_states.pt'))
        if not model_states or not optimizer_states:
            raise SystemExit(
                'checkpoint does not contain both DeepSpeed model and optimizer state files'
            )
        result['checkpoint_dir'] = str(checkpoint_dir)
        result['checkpoint_model_state_files'] = len(model_states)
        result['checkpoint_optimizer_state_files'] = len(optimizer_states)

    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
