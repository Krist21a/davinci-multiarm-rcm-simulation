"""Independently audit the registered path-reader series."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_series_v2 as run
from run_phase3_series_v2 import base, path_reader, series
import verify_phase3_series as parent


def verify(root, path):
    with patch.object(series, 'registration', run.registration), patch.object(
            series.wall, 'transverse', path_reader.spanning_path):
        doc = parent.verify(root, path)
    doc['path_verifier_sha256'] = base.sha256(Path(__file__))
    return doc


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    base.write(args.out, verify(args.root, args.protocol))
