"""Fixed optical-axis roll screen on the four known P1 sequences, without motion."""
import argparse
from collections import Counter
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import phase4_station_check as station
from phase4_station_check import ROOT,require,sha,load,emit,pf,CUT

PRIOR = ROOT/'validation/task/phase4_station_v1/registration.json'
PIN = 'ed8baff1de4c299dc4e5ade709e7dbd62fa030d4d5d4ee99387aa3b3b33f3a5f'
ANGLES = [0]+[sign*i for i in range(2,31,2) for sign in (-1,1)]
MODES = ['native_independent','original_correlated_dropout']
RANGES = [.30,.15]
CROP = np.s_[224:736,384:896]


def mapping(angle):
    """Rotate rays around the calibrated principal point, in the original 70 degree optics."""
    rad = math.radians(angle)
    c,s = math.cos(rad),math.sin(rad)
    rot = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    y,x = np.ogrid[-255.5:256:1,-255.5:256:1]
    u = np.rint(639.5+c*x-s*y).astype(np.int32)
    v = np.rint(479.5+s*x+c*y).astype(np.int32)
    require(u.min() >= 0 and v.min() >= 0 and u.max() < 1280 and v.max() < 960,'unobserved ray')
    return rot,v,u


def resample(frame,rays,far):
    info,color,z = frame
    start = perf_counter_ns()
    rot,v,u = rays
    require(far in RANGES and info['K'][3] == .30 and color.shape == (960,1280,3)
            and z.shape == (960,1280),'non-native sensor')
    # READ consumes only this central square. Do not extrapolate the unobserved corners.
    rgb = np.zeros_like(color)
    depth = np.zeros_like(z)
    rgb[CROP] = color[v,u]
    local = z[v,u]
    local[local>far] = 0.
    depth[CROP] = local
    meta = dict(info,R=(np.asarray(info['R'])@rot).tolist(),K=[*info['K'][:3],far])
    return (meta,rgb,depth),(perf_counter_ns()-start)*1.e-6


def registration(root):
    require(sha(PRIOR) == PIN and sha(root/'registration.json') == load(PRIOR)['registration_sha256']
            and load(pf.TH)['threshold'] == CUT,'unverified station or head')
    sources = [Path(__file__),Path(station.__file__),pf.TH,*pf.SRC]
    reg = load(PRIOR)
    frames = {}
    for name,rec in reg['ledger'].items():
        views = [f['views'][0] for f in rec['views']]
        require(len(views) == 5 and all(v['pose'] == [0,4.5,.088]
                and sha(root/name/'station'/v['file']) == v['sha256'] for v in views),'changed sensor')
        frames[name] = [v['sha256'] for v in views]
    return dict(prior=PIN,inputs=frames,sources={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
                angles_deg=ANGLES,noise=MODES,ranges_m=RANGES,head=CUT,
                scope='Known P1 only. Approximate roll via nearest original pixel for both RGB and noisy Z. '
                      'Rotate the camera basis consistently, no fill, labels, added texture or pose switching. '
                      'The complete 512-square worker crop is covered. Other pixels are not used. '
                      'Each angle, sensor and global far limit is fixed for all four full sequences.',
                criterion='Screen all combinations without selection or retries. Need four accepted first shots, '
                          '12 increasing BELOW_CERT within 0.80 mm of known 3/5/7 pilot stages, both clean '
                          'TARGET_CERT, zero partial TARGET_CERT, all replies within 200 ms including remap. '
                          'Report target calls independently of the old secondary head. Stale frames never count. '
                          'Lock all outputs before comparing with pilot outcomes. No motion or qualification.')


def score(rows,probes):
    def timely(r):
        reply = r['reply']
        return all(type(v) in (float,int) and 0 <= v <= 200 for v in
                   (r['elapsed_ms']+r['remap_ms'],reply['wall_ms'],reply['observer_wall_ms'],reply['ready_to_reply_ms']))
    require(len(rows) == 4 and set(rows) == set(probes)
            and sorted(v['offset_mm'] for v in probes.values()) == [.36,.36,.5,.5]
            and all(len(seq) == 5 for seq in rows.values()),'incomplete controls')
    first = intermediate = accurate = clean = partial = complete = 0
    failures = Counter()
    for name,seq in rows.items():
        accepted = seq[0]['committed'] is True and seq[0]['reply']['action'] == 'UNCUT'
        first += accepted
        last = 0.
        good = accepted
        for r,expected in zip(seq[1:4],(3.,5.,7.),strict=True):
            below = r['reply']['action'] == 'BELOW_CERT'
            value = r['reply'].get('s_hat_mm')
            intermediate += below
            valid = (below and type(value) in (float,int) and last < value < 9. and abs(value-expected) <= .80)
            accurate += valid
            good &= valid
            if valid:
                last = value
        terminal = seq[-1]['reply']['action'] == 'TARGET_CERT'
        cut = probes[name]['offset_mm'] == .36
        clean += terminal and cut
        partial += terminal and not cut
        complete += good and cut and terminal and all(map(timely,seq))
        failures.update(r['reply']['reason'] or r['reply']['action'] for r in seq
                        if r['reply']['action'] not in ('UNCUT','BELOW_CERT','TARGET_CERT'))
    expired = sum(not timely(r) for seq in rows.values() for r in seq)
    return dict(refs=first,below=intermediate,accurate=accurate,clean=clean,partial=partial,
                complete_clean=complete,expired=expired,refusals=dict(failures),
                passed=(first,accurate,clean,partial,expired) == (4,12,2,0,0))


def run(root,out):
    reg = registration(root)
    out.mkdir(parents=True,exist_ok=False)
    emit(out/'registration.json',reg)
    inputs = {(mode,name):station.packets(root/name/'station',r['views'],0,mode)
              for name,r in load(PRIOR)['ledger'].items() for mode in MODES}
    files = {}
    with pf.run.__globals__['channel']() as pipe:
        for angle in ANGLES:
            rays = mapping(angle)
            for mode in MODES:
                for far in RANGES:
                    rows = {}
                    for name in reg['inputs']:
                        packets,times = zip(*(resample(x,rays,far) for x in inputs[mode,name]))
                        seq = pf.old.pair(pipe,packets,CUT)
                        for row,ms in zip(seq,times,strict=True):
                            row['remap_ms'] = ms
                        rows[name] = seq
                    path = out/f'{angle}_{mode}_{round(1000*far)}.json'
                    emit(path,rows)
                    files[path.name] = sha(path)
            print('sealed angle',angle,flush=True)
    require(reg == registration(root),'changed inputs during screen')
    emit(out/'lock.json',dict(registration=sha(out/'registration.json'),files=files))
    probes = load(root/'registration.json')['probes']
    scores = {}
    for name,pin in files.items():
        require(sha(out/name) == pin,'changed result')
        scores[name] = score(load(out/name),probes)
    passed = [k for k,v in scores.items() if v['passed']]
    emit(out/'summary.json',dict(lock=sha(out/'lock.json'),scores=scores,passed=passed,
                                 online=False,new_families=0,motion_authority=False))
    print('combinations',len(scores),'passed',len(passed),'maxima',
          {k:max(v[k] for v in scores.values()) for k in ('refs','below','accurate','clean','partial','complete_clean')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    run(args.root,args.out)
