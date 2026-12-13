"""Apply the original no-cut check to translated fixture slopes."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_tilt_check as first
import run_phase4_tilt_screen_v2 as screen
from phase4_tilt_check import require, load, sha, ROOT


def run(root, build, out):
    original = first.verify
    def checked(path, directory):
        expected = screen.registration(directory)
        with patch.object(first.screen,'registration',lambda _:expected):
            info = original(path,directory)
        for name,row in info['records'].items():
            job = expected['probes'][name]
            run = load(path/name/'result.json')
            if 'mount' in run:
                require(job['offset_normal_mm']==run['mount']['offset_normal_mm']
                        and job['angle_deg']==run['mount']['angle_deg'],'wrong fixture')
            row.update(offset_normal_mm=job['offset_normal_mm'])
        info['sources'][Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
        return info
    with patch.object(first,'verify',checked):
        first.run(root,build,out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('build',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    run(a.root,a.build,a.out)
