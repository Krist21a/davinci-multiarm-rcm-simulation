"""Locate first-shot losses in the exact original validity chain. No replacement reference."""
from collections import Counter
import argparse
from pathlib import Path

import numpy as np

import phase4_triplet_read as trial
from phase4_triplet_read import RAW, ROOT, rig, paired, optics, old, require, sha, read, emit
import phase4_wide_bias as bias

ID = 'phase4_entry_banks_v1'
WORKER = ROOT/'scripts/learn/phase4_entry_banks.py'
OUT = rig.DATA/ID
INPUT = ROOT/'validation/task'/rig.ID
TRIPLET = 'eb6290f2f462bab33c21a6b0b4e37a864c88c0fedad8d9b2e228de25b60a9806'
PROOF = 'b2b8a79fd70f831b2d468d85bef66d4359bdf753a069a1a67fccdc36653dbedf'
COLUMNS = [9,14]


def registration():
    trial.verify(TRIPLET)
    outcome = read(INPUT/'summary.json')
    require(sha(INPUT/'summary.json')==PROOF==sha(trial.OUT/'summary.json')
            and outcome['lock']==TRIPLET and outcome['scores']==sha(INPUT/'scores.json')
            and outcome['wide_reasons']=={'no_aperture':8} and outcome['identical']==8
            and sha(INPUT/'start.json')==sha(trial.OUT/'start.json'),'unknown prior')
    sources = (Path(__file__),Path(trial.__file__),Path(bias.__file__),WORKER,bias.WORKER,
               Path(optics.wall.__file__),Path(old.legacy.__file__),Path(trial.archive.damage.__file__),
               ROOT/'scripts/learn/markerless_stage1_supervision.py',ROOT/'scripts/learn/s2q2_pipe_v1.py',
               ROOT/'scripts/learn/s2q3_refdiag_tap_v1.py',ROOT/'scripts/learn/s2q3_refdiag_worker_v1.py',
               ROOT/'scripts/learn/s2u3b1_slit_reader_v5_1.py',ROOT/'scripts/learn/s2u3b1_planes.py',
               ROOT/'scripts/learn/s1b_reader_v3_1.py')
    return dict(proof=PROOF,lock=TRIPLET,names=rig.NAMES,columns=COLUMNS,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
                protocol='Known uncut passive triplets only. No permission, fitting, retake or application '
                'to refused frames. In a separate non-command worker inspect the original first shot at '
                'the first three material stations. Send the same raw wide RGB and noisy depth in both '
                'transport slots, and retain only the first observation. Report visibility, cycle <=1.5, '
                'bilateral masks and plane validity separately. Keep every violation, count the first '
                'failing test in the registered order. Reproduce all native no_aperture refusals. '
                'After sealing compare corresponding wide and narrow measured RGB and noisy validity at '
                'the predicted rays and at independently projected row 0, 2 and 4 bank locations. '
                'Classify visible stock by the original optical face and rim rules only. Report centre '
                'and nearest stock pixel inside a 2 wide-pixel disc. Positive axial error points from '
                'the entrance toward the fixed edge. No coordinate correction or new certification.')


def acquire():
    start = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    inputs = read(INPUT/'start.json')['frames']
    files = {}
    with bias.channel(bias.screen.pf.v.optical.PY,WORKER) as ask:
        for name in rig.NAMES:
            wide = paired.load(RAW/name,'wide/000_review',inputs[name]['wide/000_review'])
            crop = tuple(a[bias.roll.CROP] for a in wide)
            reply,unused = ask(bias.F,[crop,crop])
            require(unused is None,'not a first-only diagnostic')
            path = OUT/(name+'.json')
            emit(path,reply)
            files[path.name] = sha(path)
    require(registration()==start,'changed method')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('lock',sha(OUT/'lock.json'),flush=True)


def failure(s):
    if not s['visible']:
        return 'visibility'
    if s['cycle'] is None or s['cycle']>1.5:
        return 'cycle'
    if not s['mask']:
        return 'mask'
    return 'ok' if s['lifted'] else 'plane'


def station(s):
    pair = s['sides']
    reasons = [failure(side) for side in pair]
    # A failed pair is never lifted, even when one bank has full input support.
    for name in ('visibility','cycle','mask','plane','ok'):
        if name in reasons:
            require(s['valid']==(name=='ok'),'invalid failure chain')
            return name


def region(arrays):
    rgb,depth = arrays[:2]
    codes = optics.wall.face(rgb).astype(np.uint8)+2*optics.wall.wall(rgb).astype(np.uint8)
    return codes,depth


def support(data,pt,scale):
    codes,depth = data
    h,w = codes.shape
    q = (np.asarray(pt)-bias.CENTER)*scale+np.array([(w-1)/2,(h-1)/2])
    a,b = np.rint(q).astype(int)
    r = int(np.ceil(2.*scale))+1
    require(r<=a<w-r and r<=b<h-r,'uncovered witness')
    y,x = np.mgrid[b-r:b+r+1,a-r:a+r+1]
    dist = np.hypot(y-q[1],x-q[0])/scale
    near = dist[(dist<=2.) & (codes[y,x]>0) & (depth[y,x]>0)]
    return dict(center=['other','face','rim'][codes[b,a]],depth_mm=float(depth[b,a])*1.e3,
                nearest=float(near.min()) if len(near) else None)


def grade(name,inputs):
    folder = RAW/name
    obs = read(OUT/(name+'.json'))
    baseline = read(trial.OUT/(name+'.json'))['001_review']
    wide,narrow = ('wide/000_review','001_review')
    images = [paired.load(folder,key,inputs[key]) for key in (wide,narrow)]
    require(obs['reason']==baseline['wide']['row']['reason']=='no_aperture' and not obs['intact']
            and optics.fingerprint(images[0])==baseline['wide_digest']
            and optics.fingerprint(images[1])==baseline['digest'],'fresh shot does not reproduce')
    regions = list(map(region,images))
    ratio = inputs[narrow]['focal']/inputs[wide]['focal']
    _,_,_,side = old.legacy.labels(folder,read(folder/'run.json'),narrow,inputs[narrow]['sha256'])
    trial.archive.damage.DamageBaseline(side['edges'])
    pose = inputs[wide]
    uv = bias.project((side['nodes']-np.asarray(pose['cam_t']))@np.asarray(pose['cam_R']))
    def check_point(p):
        return {k:support(a,p,s) for a,s,k in zip(regions,[1.,ratio],['wide','narrow'],strict=True)}
    rows = []
    for j,s in enumerate(obs['stations']):
        key = station(s)
        row = 2*j
        banks = []
        for col,b in zip(COLUMNS,s['sides'],strict=True):
            anchor = uv[row,col]
            axis = uv[row+2,col]-anchor
            delta = np.asarray(b['xy'])-anchor
            axis_mm = float(2*(axis@delta)/(axis@axis))
            banks.append(dict(col=col,visible=b['visible'],mask=b['mask'],cycle=b['cycle'],
                              nearest_mask=b['nearest'],axial_mm=axis_mm,
                              anchor=check_point(anchor),predicted=check_point(b['xy'])))
        rows.append(dict(row=row,first_loss=key,banks=banks))
    return dict(witness=obs['witness'],stations=rows)


def summarize(grades):
    require(list(grades)==rig.NAMES,'missing cases')
    first = [r['stations'][0] for r in grades.values()]
    records = [b for station in first for b in station['banks']]
    points = {}
    for location in ('predicted','anchor'):
        for lens in ('wide','narrow'):
            pts = [b[location][lens] for b in records]
            points[location+'_'+lens] = dict(material=dict(Counter(p['center'] for p in pts)),
                                             supported=sum(p['nearest'] is not None for p in pts))
    sides = {}
    for col in COLUMNS:
        rows = [b for b in records if b['col']==col]
        sides[str(col)] = dict(n=len(rows),visible=sum(b['visible'] for b in rows),
                               masks=sum(b['mask'] for b in rows),
                               cycles=sum(b['cycle'] is not None and b['cycle']<=1.5 for b in rows),
                               median_axial_mm=float(np.median([b['axial_mm'] for b in rows])))
    return dict(entry=dict(Counter(x['witness']['stage'] for x in grades.values())),
                losses=[dict(Counter(r['stations'][i]['first_loss'] for r in grades.values())) for i in range(3)],
                points=points,sides=sides,authority=False,qualification=False,new_families=0)


def score(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==pin and sha(OUT/'start.json')==lock['start']
            and read(OUT/'start.json')==registration()
            and list(lock['files'])==[n+'.json' for n in rig.NAMES]
            and all(sha(OUT/k)==h for k,h in lock['files'].items()),'changed predictions')
    frames = read(INPUT/'start.json')['frames']
    grades = {name:grade(name,frames[name]) for name in rig.NAMES}
    report = summarize(grades)
    emit(OUT/'scores.json',grades)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock')
    args = p.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
