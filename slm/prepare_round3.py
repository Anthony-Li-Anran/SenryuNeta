"""Bind the third-round schedule to the unchanged, frozen round-two data."""
import argparse
import shutil
from pathlib import Path

from .protocol import read_json, sha256, verify_manifest, write_json


CONFIG_CHANGES = {
    'scheduler', 'wsd_decay_steps', 'expected_optimizer_steps', 'stop_on_plateau',
    'training_seconds', 'stage_seconds', 'window_seconds', 'round2_manifest_sha256',
}


def freeze(source, output, config):
    source, output = Path(source), Path(output)
    previous = verify_manifest(source)
    previous_digest = sha256(source / 'manifest.json')
    if previous_digest != config['round2_manifest_sha256']:
        raise ValueError('Source data is not the frozen round-two package')

    old_config = previous['config']
    fixed_keys = (old_config.keys() | config.keys()) - CONFIG_CHANGES
    changed = sorted(key for key in fixed_keys if old_config.get(key) != config.get(key))
    if changed:
        raise ValueError(f'Fixed conditions changed: {", ".join(changed)}')

    output.mkdir(parents=True, exist_ok=False)
    for name, digest in previous['files'].items():
        shutil.copyfile(source / name, output / name)
        if sha256(output / name) != digest:
            raise ValueError(f'Frozen file changed while copying: {name}')
    write_json(output / 'manifest.json', {**previous, 'config': config,
                                         'round2_manifest_sha256': previous_digest})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', default='configs/midtrain_round3.json')
    args = parser.parse_args()
    freeze(args.source, args.output, read_json(args.config))


if __name__ == '__main__':
    main()
