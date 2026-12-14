"""Conditional sensor precision and bank-disagreement attribution on frozen training frames."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
from phase4_medial_study import HOME,ROOT,PLAN,check,read,sha,put,pilot,dev,BANDS

SPEC = ROOT/'config/learn/phase4_medial_precision_v1.json'
optics = pilot.sensor.surface
SHOTS = dev.models.READS


def covariance(left,right,sigma):
    """Accumulate Jacobians by native pixel before calculating the two-by-two covariance."""
    ids = np.concatenate((left[0],right[0]))
    unique,inverse = np.unique(ids,return_inverse=True)
    n = len(left[0])
    J = np.stack([np.bincount(ix,weights=w,minlength=len(unique)) for ix,w in (
        (inverse[:n],left[1]),(inverse[n:],right[1]))])
    counts = [len(np.unique(a[0])) for a in (left,right)]
    return dict(unique=counts,samples=[n,len(ids)-n],shared=sum(counts)-len(unique),
                cov_mm2=(sigma**2*(J@J.T)).tolist())


def projection(axis,x,y,u,d,ends,good,z,expected):
    # Exactly the frozen support, at the observed (rounded) image coordinates.
    chosen = np.abs(ends-np.median(ends))<8
    keep = (d>=2)&(d<=ends-2)&chosen&good
    check(keep.sum()==expected['samples'],'sample set drift')
    h = d[keep]/ends[np.where(keep)[1]]-1.
    a = (u[keep]+6.5)/8
    X = np.column_stack((np.ones(len(h)),h,h*h,a))
    weights = X@np.linalg.solve(X.T@X,[1.,0.,0.,0.])
    depth = float(weights@(z[keep].astype(float)*1000))
    c,s = math.cos(axis.angle),math.sin(axis.angle)
    midx,midy = axis.x-6.5*c,axis.y-6.5*s
    distance = expected['lip_px']
    origin = optics.point(midx,midy,axis.depth*1000)
    ray = optics.point(midx+s*distance,midy-c*distance,1.)
    diff = depth*ray-origin
    length = np.linalg.norm(diff)
    check(abs(length-expected['length_mm'])<1e-8,'measurement mismatch')
    gradient = weights*float(diff@ray/length)
    return y[keep]*2560+x[keep],gradient


def image_stats(arrays,sigma):
    rgb,z,valid = arrays
    baseline = optics.measure(*arrays)
    axis = optics.datum(*arrays,20)
    u,d = np.meshgrid(np.arange(-22,10),np.arange(360,-1,-1))
    x,y = axis.pixels(u,d)
    face = optics.face(rgb[y,x])
    ends = 360-face.argmax(0)
    good = face&valid[y,x]&np.isfinite(z[y,x])
    pieces = []
    for i,bank in enumerate(baseline['banks']):
        col = slice(i*16,i*16+16)
        pieces.append(projection(axis,x[:,col],y[:,col],u[:,col],d[:,col],ends[col],
                                 good[:,col],z[y[:,col],x[:,col]],bank))
    stats = covariance(*pieces,sigma)
    stats.update(length_mm=[b['length_mm'] for b in baseline['banks']],
                 lip_px=[b['lip_px'] for b in baseline['banks']],
                 color=sha256(memoryview(rgb)).hexdigest())
    return stats


def propagate(base,now):
    initial = np.asarray(base['length_mm'])
    current = np.asarray(now['length_mm'])
    progress = 13*(1-current/initial)
    sign = np.array([1.,-1.])
    ref_j = sign*13*current/initial**2
    now_j = -sign*13/initial
    ref_var = float(ref_j@np.asarray(base['cov_mm2'])@ref_j)
    now_var = float(now_j@np.asarray(now['cov_mm2'])@now_j)
    delta = float(progress[0]-progress[1])
    from_current = 13*float((current[1]-current[0])*np.mean(1/initial))
    from_base = 13*float((1/initial[1]-1/initial[0])*np.mean(current))
    check(abs(from_base+from_current-delta)<1.e-10 and ref_var+now_var>0,'invalid decomposition')
    return dict(left_right_mm=progress.tolist(),difference_mm=delta,current_mm=from_current,
                baseline_mm=from_base,baseline_variance=ref_var,current_variance=now_var,
                conditional_sigma_mm=math.sqrt(ref_var+now_var))


def group_rows(folder,registration,locked,audit,bg,sigma):
    name = folder.name
    pred = folder.parent/'pred'/(name+'.json')
    score = folder.parent/'audit'/(name+'.json')
    check(sha(pred)==locked and sha(score)==audit,'unbound grade')
    grades = read(score)
    entries = read(pred)
    check(sha(folder/'acquired.json')==grades['acquired']
          and sha(folder/'camera.zip')==read(folder/'acquired.json')['camera']
          and len(grades['pairs'])==4 and all(t['matched'] for t in grades['pairs'])
          and list(entries)==list(registration),'altered source or contrast')
    result = []
    with ZipFile(folder/'camera.zip') as archive:
        for (slot,job),e in zip(registration.items(),grades['episodes'],strict=True):
            check(e['name']==slot and e['actual'] in ('FULL','PARTIAL') and
                  e['band_m']==job['band'],'wrong label or guide')
            dec = pilot.delta.Sequence(bg,job['seed'])
            records = {}
            for frame in pilot.delta.SHOTS:
                key = frame[:-4]
                call = entries[slot][key]
                data = dec.decode(archive.read(slot+'/'+frame),frame,call['sha256'])
                if key not in SHOTS:
                    continue
                first = call['optical']
                check(pilot.delta.digest(data)==first['digest'],'different exposure')
                stats = image_stats(data,sigma)
                stats['bound'] = first['bound']
                if key!=SHOTS[0]:
                    stats.update(propagate(records[SHOTS[0]],stats))
                    if first['bound']:
                        check(np.allclose(stats['left_right_mm'],first['banks_mm'],atol=1e-9,rtol=0),
                              'disagreement with stored measurement')
                records[key] = stats
            check(list(records)==SHOTS,'missing review')
            result.append(dict(key=name+'/'+slot,actual=e['actual'],guide=BANDS.index(e['band_m']),
                               records=records))
    return result


def describe(values):
    x = np.array(values)
    check(len(x)>0 and np.isfinite(x).all(),'empty diagnostic')
    return dict(n=len(x),mean=float(x.mean()),sd=float(x.std()),median=float(np.median(x)),
                p95_abs=float(np.percentile(abs(x),95)),max_abs=float(abs(x).max()))


def terminal(rows):
    data = [r['records'][SHOTS[-1]] for r in rows]
    ratios = [t['current_variance']/(t['baseline_variance']+t['current_variance']) for t in data]
    return dict(signed_mm=describe([t['difference_mm'] for t in data]),
                baseline_mm=describe([t['baseline_mm'] for t in data]),
                current_mm=describe([t['current_mm'] for t in data]),
                conditional_sigma_mm=describe([t['conditional_sigma_mm'] for t in data]),
                median_current_fraction=float(np.median(ratios)),
                missing=sum(not t['bound'] for t in data))


def summarize(rows):
    all_frames = [f for row in rows for f in row['records'].values()]
    comparisons = {}
    for key in SHOTS[:-1]:
        identical,dispersion,standardized = 0,[],[]
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            check(a['guide']==b['guide'] and {a['actual'],b['actual']}=={'PARTIAL','FULL'},
                  'wrong pair order')
            x,y = [r['records'][key] for r in (a,b)]
            identical += int(x['color']==y['color'])
            if key!=SHOTS[0]:
                delta = x['difference_mm']-y['difference_mm']
                dispersion.append(delta/math.sqrt(2))
                standardized.append(delta/math.hypot(x['conditional_sigma_mm'],y['conditional_sigma_mm']))
        values = dict(pairs=len(rows)//2,same_rgb=identical)
        if dispersion:
            values.update(per_exposure_difference_mm=describe(dispersion),
                          standardized_difference=describe(standardized))
        comparisons[key] = values
    bands = []
    for j,value in enumerate(BANDS):
        bands.append(dict(guide_m=value,**{label:terminal([row for row in rows if
            row['guide']==j and row['actual']==label]) for label in ('PARTIAL','FULL')}))
    pixels = dict(reviews=len(all_frames),samples=sum(sum(v['samples']) for v in all_frames),
                  within_duplicate=sum(sum(v['samples'])-sum(v['unique']) for v in all_frames),
                  frames_sharing=sum(v['shared']>0 for v in all_frames),
                  shared=describe([v['shared'] for v in all_frames]))
    refusals = [dict(key=row['key'],shot=k,observed=t) for row in rows
                for k,t in row['records'].items() if not t['bound']]
    return dict(pixels=pixels,matched=comparisons,bands=bands,refusals=refusals)


def run(root,out):
    conf = read(SPEC)
    folder = root/'train'
    proof = read(folder/'summary.json')
    check(sha(folder/'summary.json')==sha(HOME/'train-summary.json')==conf['train_sha256']
          and sha(PLAN)==proof['schedule']==conf['schedule_sha256']
          and sha(folder/'audit/audit.json')==proof['scoring']
          and sha(folder/'pred/lock.json')==proof['predictions']
          and all(sha(ROOT/p)==h for p,h in read(PLAN)['sources'].items()),
          'source drift')
    lock = read(folder/'pred/lock.json')['files']
    audit = read(folder/'audit/audit.json')['files']
    entries = pilot.inventory(read(PLAN),'train')
    check(list(entries)==list(lock)==list(audit) and len(entries)==48,'not the training split')
    bg = pilot.delta.dictionary(root/'dictionary')
    rows = []
    for n,r in entries.items():
        rows.extend(group_rows(folder/n,r['jobs'],lock[n],audit[n],bg,conf['sigma_mm']))
        print('checked',n,flush=True)
    check(len(rows)==conf['n']==384,'incomplete diagnostic')
    doc = dict(spec=sha(SPEC),source=sha(Path(__file__)),training=conf['train_sha256'],
               posthoc=True,qualification=False,online=False,**summarize(rows))
    put(out,doc)
    print('training precision',sha(out))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    run(args.root,args.out)
