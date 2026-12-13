"""Apply the unmodified paired equivalence gates under the new registration."""
from pathlib import Path
from unittest.mock import patch
import argparse

import verify_phase4_fast_equivalence as original
import run_phase4_snapshot as snap


def verify(root, prior, build):
    with patch.object(original, 'registration', snap.registration):
        return original.verify(root,prior,build)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root','prior','build'):
        p.add_argument(k,type=Path)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    report = verify(a.root,a.prior,a.build)
    original.base.write(a.out,report)
    print('Snapshot replay',report['exact'])
