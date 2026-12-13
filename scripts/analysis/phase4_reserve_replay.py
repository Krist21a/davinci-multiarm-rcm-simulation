"""Read only previously audited training and calibration supports. No evaluation paths."""
from pathlib import Path
import argparse
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import phase4_stroke_reserve as timing
import phase4_narrow_v3 as old
from phase4_narrow_v3 import check,read,put,sha


def evaluate(folder,episode):
    path = folder/episode['name']
    file = path/'result.json'
    check(sha(file)==episode['result_sha256'],'changed trajectory')
    pin = re.search(rb'"support_sha256":\s*"([a-f0-9]{64})"',file.read_bytes()).group(1).decode('ascii')
    check(sha(path/'support.npz')==pin,'changed support')
    with np.load(path/'support.npz',allow_pickle=False) as z:
        g,v = z['nodes'][444:478],z['v']
    report,_,proposals = timing.reconstruct(g,v)
    target = initial = timing.measure(g[0],v)
    total = 0.
    for k,q in zip(range(2,29,2),proposals,strict=True):
        target,total = timing.adjust(initial,target,timing.measure(g[k],v),v,total)
        check(np.allclose(target,q,atol=1e-12,rtol=0),'different reserve reconstruction')
    report['sum_um'] = sum(report['adjustment_um'])
    report['update_um'] = max(report.pop('adjustment_um'))
    report['before_um'] = episode['stroke']['max_gap_um']
    return report


def summarize(root,split):
    check(split in ('train','calibration'),'wrong cohort')
    directory = root/'analysis'/(split+'-audit')
    index = directory/'audit.json'
    check(sha(index)==read(old.HOME/(split+'-receipt.json'))['audits'][split],'audit drift')
    files = read(index)['files']
    estimates = []
    for name,h in files.items():
        file = directory/(name+'.json')
        check(sha(file)==h,'changed score')
        for ep in read(file)['episodes']:
            estimates.append(evaluate(root/split/name,ep))
    check(len(estimates)=={'train':384,'calibration':128}[split],'missing history')
    return dict(audit=sha(index),episodes=len(estimates),
                maximum={k:max(row[k] for row in estimates) for k in estimates[0]})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    results = {g:summarize(a.root,g) for g in ('train','calibration')}
    put(a.out,dict(analysis='Existing support traces only. No physical or optical credit.',
                   source=sha(Path(__file__)),timing=sha(Path(timing.__file__)),results=results))
    print(results,sha(a.out))
