"""Run one formal Mid-train, final evaluation, and a best-effort local backup."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from .protocol import read_json, write_json


def run(args):
    from . import train, evaluate
    from .backup import backup

    output = Path(args.output)
    primary_error = None
    try:
        train.run(args)
        summary = read_json(output/'summary.json')
        if summary['status'] == 'awaiting_final_evaluation':
            evaluate.run(SimpleNamespace(data=args.data, run=args.output))
        elif summary['status'] == 'not_passed':
            write_json(output/'acceptance.json', {
                'status': 'not_passed',
                'reason': 'No validation-eligible checkpoint; final test was not opened',
            })
        else:
            raise RuntimeError('Formal run ended without a valid outcome')
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        if output.is_dir():
            try:
                backup(args.output, args.data, args.backup)
            except Exception as exc:
                write_json(output/'backup_failure.json', {'error': repr(exc)})
                if primary_error is None:
                    raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['model', 'data', 'window', 'readiness', 'output', 'backup']:
        parser.add_argument('--'+key, required=True)
    parser.add_argument('--config', default='configs/midtrain.json')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
