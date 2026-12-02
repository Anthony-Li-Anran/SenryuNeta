"""Create a checksummed local run archive; off-instance transfer remains explicit."""
import argparse
import tarfile
from pathlib import Path
from .protocol import sha256,write_json


def backup(run,data,output):
    root=Path(run).resolve();dataset=Path(data).resolve();dest=Path(output).resolve()
    if not root.is_dir() or not dataset.is_dir() or dest==root or root in dest.parents or dataset in dest.parents:
        raise ValueError('Archive must be outside the run directory')
    from .protocol import verify_manifest
    verify_manifest(dataset)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(dest,'x:gz') as archive:
        for label,directory in [('run',root),('data',dataset)]:
            for path in sorted(directory.rglob('*')):
                if path.is_symlink():raise ValueError('Refuse symlinks in backup')
                if path.is_file():archive.add(path,arcname=label+'/'+str(path.relative_to(directory)),recursive=False)
    write_json(str(dest)+'.sha256.json',{'sha256':sha256(dest),'bytes':dest.stat().st_size,
        'contains':'selected adapter, run logs, exact train/validation/test data, benchmarks, audit, manifest',
        'note':'Local archive only: copy off instance and verify checksum before shutting down'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--data',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();backup(a.run,a.data,a.output)
