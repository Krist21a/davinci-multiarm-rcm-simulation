"""Export exact pixel windows for the P1 documentation. No overlays or simulation requests."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from lock_phase4_plain_read import sha, ROOT, write
from verify_phase4_plain_pairs import loaded


def export(root, out):
    pred = loaded()
    summary = ROOT/'validation/task/phase4_plain_read_v1/summary.json'
    if sha(summary) != 'eb87b0d6ed99f173e5e05ccb99c64f1c3dad50f9c2bf44c396be9ac4b5e07f76':
        raise ValueError('wrong P1 comparison')
    out.mkdir(parents=True, exist_ok=False)
    windows = {}
    for alias, slot, key, u, v in [
            ('closed', 'probe_0_0', '000_work', 938, 206),
            ('open', 'probe_0_0', '002_work', 938, 206),
            ('partial', 'probe_0_0', '009_review', 910, 758),
            ('complete', 'probe_0_1', '009_review', 910, 758)]:
        source = root/slot/(key+'.npz')
        pin = pred[slot][key]['sha256']
        if sha(source) != pin:
            raise ValueError('frame changed')
        with np.load(source, allow_pickle=False) as z:
            image = z['rgb'][v:v+400, u:u+560]
        target = out/(alias+'.png')
        Image.fromarray(image).save(target)
        with Image.open(target) as png:
            if not np.array_equal(image, np.asarray(png)):
                raise ValueError('pixel changed')
        windows[alias] = dict(slot=slot, frame=key, source_sha256=pin, box_xywh=[u,v,560,400],
                              png_sha256=sha(target))
    write(out/'windows.json', windows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    export(args.root, args.out)
