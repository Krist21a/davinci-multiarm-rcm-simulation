"""Apply original native replay comparison to the staged height implementation."""
from pathlib import Path
from unittest.mock import patch
import argparse

import verify_phase4_fast_equivalence as baseline
import run_phase4_height_replay as live


def verify(root,prior,build,height):
    reg = live.registration(build,height)
    with patch.object(baseline,'registration',lambda _:reg):
        return baseline.verify(root,prior,build)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','prior','build','height'):
        p.add_argument(name,type=Path)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    report = verify(a.root,a.prior,a.build,a.height)
    baseline.base.write(a.out,report)
    print('Exact replay',report['exact'])
