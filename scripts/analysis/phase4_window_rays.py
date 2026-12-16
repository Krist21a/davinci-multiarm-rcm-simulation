"""Post-lock diagnostic. Track actual reads of noisy depth and validity, without changing a pixel."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import phase4_window_audit as audit
from phase4_window_audit import (window,full,trial,entry,check,sha,read,write,SLOTS,KEYS)
from phase4_work_window import split

ROOT = trial.ROOT
OUT = trial.OUT/'diagnostics'
EXPECTED = 'f1abb5779823cc1ac479b94a23ecdafd4284d00e6f4600eedf89d80db71359c2'


class Tracked(window.Window):
    def __init__(self,data):
        super().__init__(data)
        self.accessed = np.zeros(window.SHAPE,bool)

    def __getitem__(self,key):
        result = super().__getitem__(key)
        y,x = key
        self.accessed[window.offset(y,window.ORIGIN[0],window.SHAPE[0]),
                      window.offset(x,window.ORIGIN[1],window.SHAPE[1])] = True
        return result


def usage(arrays,constants,geometry,fixed):
    for a in arrays:
        a.flags.writeable = False
    inputs = tuple(Tracked(a) for a in arrays)
    with patch.object(split.bent.arc.sensor,'boundary',split.bent.arc.arc.boundary):
        split.direction.direction(inputs,geometry)
        split.tip(inputs,constants,fixed)
        split.surface(inputs,fixed)
    return tuple(x.accessed for x in inputs)


def compare(original,current,touched):
    rgb,z,valid = original
    color,depth,good = current
    common = good & valid
    delta = np.abs(z.astype(float)-depth)*1000.
    severe = common & (delta > 1.)
    raw,read_z,read_valid = touched
    changed = (valid != good) | (common & (delta > .01))
    read = read_z | read_valid
    details = []
    for y,x in zip(*np.nonzero(severe),strict=True):
        box = np.s_[max(0,y-1):y+2,max(0,x-1):x+2]
        a,b = z[box][valid[box]],depth[box][good[box]]
        details.append(dict(x=int(x+window.ORIGIN[1]),y=int(y+window.ORIGIN[0]),
                            prior_mm=1000.*float(z[y,x]),current_mm=1000.*float(depth[y,x]),
                            delta_mm=float(delta[y,x]),queried=bool(read[y,x]),
                            span_mm=1000.*max(float(np.ptp(a)),float(np.ptp(b)))))
    return dict(color_changed=int(np.any(color!=rgb,axis=2).sum()),
                color_queried=int(np.sum(raw & np.any(color!=rgb,axis=2))),
                validity_changed=int(np.sum(good!=valid)),above_10um=int(np.sum(common & (delta > .01))),
                depth_or_mask_queried=int(np.sum(read & changed)),depth_samples=int(read_z.sum()),
                max_queried_mm=float(np.max(delta[common & read_z])),above_1mm=details)


def run():
    src = audit.AUDIT
    summary = read(src/'summary.json')
    check(sha(src/'summary.json') == EXPECTED and sha(src/'scores.json') == summary['scores']
          and sha(src/'start.json') == summary['start'] and summary['matched_window'] == 18
          and sha(audit.BASE/'summary.json') == read(src/'start.json')['control']
          and sha(audit.BASE/'scores.json') == read(audit.BASE/'summary.json')['scores'],'wrong captures')
    report = dict(summary=EXPECTED,source=sha(Path(__file__)),
                  scope='Post-hoc diagnostic only. All 18 previously scored direct WORK views. '
                        'Independently repeat the three optical calculations, tracing every indexed depth '
                        'and validity location before any selection. Count all validity changes and all '
                        'common valid depth differences above 10 micrometres touched by either channel. '
                        'Report every >1 mm outlier, its full-frame pixel coordinates and maximum depth '
                        'span in the original or current valid 3 by 3 neighbourhood. Compare final positions '
                        'in the identical sheet axes. No filtering, rescoring or authority change.')
    OUT.mkdir(exist_ok=False)
    write(OUT/'start.json',report)
    results = []
    geometry,fixed = split.direction.surface.calibration(),split.bent.calibration()
    constants = entry.archive.constants()
    for slot in SLOTS:
        folders = (full.OUT/slot,trial.OUT/slot)
        logs = [read(folder/'run.json') for folder in folders]
        shots = [read(folder/'scores.json')[slot]['rows'] for folder in (audit.BASE,src)]
        for key,a,b in zip(KEYS,*shots,strict=True):
            check(a['key'] == b['key'] == key and a['ok'] and b['ok'],'different frame')
            arrays = []
            for folder,log,score in zip(folders,logs,(a,b),strict=True):
                check(sha(folder/(key+'.npz')) == score['sha256'] == log['captures'][key]['sha256'],
                      'different exposure')
                arrays.append(audit.cross.readers.seq.frame(folder,key,log['captures']))
            observed = usage(arrays[1],constants,geometry,fixed)
            row = compare(window.crop(arrays[0]),arrays[1],observed)
            delta = np.linalg.norm(np.subtract(a['error_vector_mm'],b['error_vector_mm']))
            results.append(dict(row,slot=slot,key=key,pose_delta_mm=float(delta)))
    write(OUT/'rays.json',results)
    stats = {k:sum(row[k] for row in results) for k in ('color_changed','color_queried','above_10um',
             'validity_changed','depth_or_mask_queried')}
    stats.update(first=sha(OUT/'start.json'),results=sha(OUT/'rays.json'),
                 max_queried_mm=max(row['max_queried_mm'] for row in results),
                 max_pose_delta_mm=max(row['pose_delta_mm'] for row in results),
                 above_1mm=sum(len(row['above_1mm']) for row in results),posthoc=True,motion_authority=False)
    write(OUT/'summary.json',stats)
    print(stats)
    print([r['above_1mm'] for r in results if r['above_1mm']][:3])


if __name__ == '__main__':
    run()
