"""Materialize a writable experiment directory without changing the archive."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OLD = ROOT / 'v1.18/evidence/timing'
NEW = ROOT / 'v2.1/evidence/entries'
SUPPORT = ROOT / 'support'


def copy(src, dest):
    shutil.copytree(src, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))


def prepare(job, dest):
    for row in (ROOT / 'SHA256SUMS').read_text().splitlines():
        digest, name = row.split('  ', 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError('Archive mismatch: ' + name)
    dest.mkdir(parents=True, exist_ok=False)
    if job == 'figures':
        copy(ROOT / 'v2.1', dest)
        (dest / 'picture').mkdir()
        table = dest / 'evidence/table2.csv'
        expected = table.read_bytes().splitlines()
        for script in ('evidence/table2.py', 'figures/redraw_v2.py'):
            subprocess.run([sys.executable, script], cwd=dest, check=True)
        if table.read_bytes().splitlines() != expected:
            raise ValueError('Table 2 differs from archived values')
        return
    for folder in ('results', 'logs', 'traces'):
        (dest / folder).mkdir()
    shutil.copy2(OLD / 'main/psf_gaussian_fit.npy', dest)
    shutil.copy2(SUPPORT / 'PAPER10/nvtx.c', dest)
    if job in ('10', '13', '22', 'sizes', 'numeric', 'extensions'):
        copy(OLD / 'reference', dest)
        shutil.copy2(dest / 'paper_benchmark/methods.py', dest)
        shutil.copy2(SUPPORT / 'PAPER10/jax_paper10.py', dest)
        copy({'10': SUPPORT / 'PAPER10', '13': NEW / 'PAPER13',
              '22': OLD / 'main'}.get(job, OLD / job), dest)
        (dest / 'raw').mkdir()
        # Only the host affinity metadata is Linux-specific.
        for script in dest.glob('*.py'):
            data = script.read_text()
            if 'os.sched_getaffinity' in data and 'hasattr(os' not in data:
                script.write_text(data.replace(
                    'sorted(os.sched_getaffinity(0))',
                    'sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None'))
    elif job == '25':
        copy(SUPPORT / 'PAPER25', dest)
    else:
        source = SUPPORT / 'PAPER26' if job == '26' else NEW / ('PAPER' + job)
        copy(source, dest)
        if job == '28':
            copy(SUPPORT / 'PAPER28/config', dest / 'config')
            copy(SUPPORT / 'PAPER28/paper_benchmark', dest / 'paper_benchmark')
        if job == '27':
            copy(source / 'configs', dest / 'config')
        shutil.copy2(NEW / 'PAPER27/configs/identities.json', dest / 'config')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', choices=['figures', '10', '13', '22', '25', '26', '27', '28', 'sizes', 'numeric', 'extensions'])
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    prepare(args.job, args.dest)
