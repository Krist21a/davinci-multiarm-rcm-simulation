"""Evaluator-only upper bound on patch visibility and changes to the quantity measured."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_burst_partition as previous
from phase4_burst_partition import evaluator as old,live,ROOT,DATA,HOME,SLOTS,read,sha,emit,check,lock

ID = 'phase4_inner_station_v1'
OUT = DATA/ID
PIN = '33dd2d0e46b8347827e304ebd7863a79441a02fd35ed2a4c731e3a4b8dc1b45d'
HISTORY = 'f08ec9d78120a6dd8b20a3095bb6fb80d366d8143d1d444092c3d4565e5c6294'
COLS = (*range(1,10),14)
SETS = ('history','recovered','online')


def plan(pin):
    check(pin==PIN and len(COLS)==len(old.COLS),'wrong comparison')
    groups = dict(read(HOME/old.ID/'start.json')['groups'],**{live.ID:read(HOME/previous.ID/'start.json')['physical']})
    for g,h in ((old.ID,HISTORY),(previous.ID,PIN)):
        p = HOME/g
        summary = read(p/'summary.json')
        check(sha(p/'summary.json')==h==sha(DATA/g/'summary.json') and
              sha(p/'scores.json')==summary['scores']==sha(DATA/g/'scores.json')
              and sha(p/'lock.json')==summary['lock']==sha(DATA/g/'lock.json')
              and lock(DATA/g)==read(p/'lock.json'),'changed reference')
    for g,h in groups.items():
        check(sha(HOME/g/'lock.json')==h==sha(DATA/g/'lock.json') and
              sha(HOME/g/'registration.json')==read(HOME/g/'lock.json')['registration.json'],
              'changed camera archive')
    paths = [Path(__file__),*(Path(m.__file__) for m in (previous,old,old.history.prior,old.material,old.lens))]
    return dict(id=ID,reference=pin,history=HISTORY,groups=groups,columns=list(COLS),
                inputs={x.relative_to(ROOT).as_posix():sha(x) for x in paths},
                authority=False,qualification=False,independent_trials=0,
                design='Evaluator only. Reuse 218 challenge, 24 recovered and 15 new online images. '
                'Assume exact material correspondence. Compare columns 1 through 9 with fixed 14. '
                'Require simultaneous patch evidence at both ends in both frames, 8 to 18 mm, '
                'three of rows 4 through 7, unchanged median and MAD rule. Pick the first usable '
                'band from outside inward by visibility and length only. Record each fixed station '
                'and the nearest rule. Test unchanged widths and uniform strain scaling against '
                'original left, full and all-three labels. Count false quiets and false pull votes. '
                'Visible pixels do not imply identifiable material. Never feed markers or truth to control.')


def records():
    seq = [dict(r,cohort='recovered' if r['group']==old.NEW else 'history') for r in old.evidence()]
    for n,series in read(previous.OUT/'predictions.json').items():
        for i,r in enumerate(series):
            seq.append(dict(cohort='online',group=live.ID,slot=n,index=i,tick=live.task.TICKS[i],
                            images=r['item']['images']))
    check([sum(r['cohort']==k for r in seq) for k in SETS]==[218,24,15],'different cohort')
    return seq


def predict(pin):
    cfg = plan(pin)
    seq = records()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',seq)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def series(group,n,seq):
    p = DATA/group/n
    files = read(HOME/group/'lock.json')
    check(sha(p/'support.npz')==files[n+'/support.npz'] and sha(p/'run.json')==files[n+'/run.json'],
          'changed motion')
    d = read(p/'run.json')
    with np.load(p/'support.npz',allow_pickle=False) as f:
        nodes = f['nodes']
    camera = read(HOME/group/'registration.json')['station']
    R,t = (np.asarray(camera[k]) for k in ('cam_R','cam_t'))
    check(t.shape==(3,) and np.allclose(R.T@R,np.eye(3),atol=1.e-7),'invalid calibration')
    def view(tag,frame,digest):
        pixels,h = old.history.prior.frame(p,files,tag)
        points = frame[4:8][:,COLS]
        check(h==digest,'wrong frame')
        mask = old.visible(pixels,(points-t)@R)
        distances = np.linalg.norm(points[:,:-1]-points[:,-1:],axis=-1)*1000.
        return mask,distances
    ref = nodes[143]
    start,first = view('arrival',ref,seq[0]['images'][0])
    rows = []
    for r in seq:
        key = 'recovery_'+str(r['index'])
        check(d[key]['steps']==r['tick'] and r['images'][0]==seq[0]['images'][0],'different exposure')
        now = nodes[r['tick']-1]
        end,last = view(key,now,r['images'][1])
        common = [a&b&start[-1]&end[-1] for a,b in zip(start[:-1],end[:-1],strict=True)]
        admissible = (first>=8.)&(first<=18.)&(last>=8.)&(last<=18.)
        valid = np.array([1,2,4,8])@admissible
        masks = [int(a&b) for a,b in zip(common,valid,strict=True)]
        spans = old.material.spans(ref,now)
        change = (first-last).T
        check(abs(float(np.median(change[0]))-spans['left']['mm'])<1.e-9,'different physical chord')
        rows.append(dict(frame=r,geometry=sha256(np.stack((ref,now)).tobytes()).hexdigest(),
                         common=common,masks=masks,delta=change.tolist(),
                         truth={k:v['action'] for k,v in spans.items()}))
    return rows


def observations(row):
    entries = {}
    closest = None
    for c,vis,m,d in zip(COLS[:-1],row['common'],row['masks'],row['delta'],strict=True):
        check(type(m) is type(vis) is int and 0<=m<=vis<16 and m&vis==m
              and len(d)==4 and np.isfinite(d).all(),'invalid support')
        values = np.array(d)[(m&np.array([1,2,4,8]))!=0]
        if closest is None and len(values)>=3:
            closest = str(c)
        entries[str(c)] = dict(raw=old.estimate(values)['label'],
                               scaled=old.estimate(values*(13./(14-c)))['label'])
    entries['nearest'] = entries.get(closest,dict(raw=old.UNKNOWN,scaled=old.UNKNOWN))
    return closest,entries


def report(seq):
    selected = [observations(r) for r in seq]
    result = {}
    for key in selected[0][1]:
        result[key] = {}
        for method in ('raw','scaled'):
            counts = dict(read=0,left_wrong=0,full_wrong=0,false_quiet=0,false_pull=0)
            for r,(_,est) in zip(seq,selected,strict=True):
                label = est[key][method]
                if label==old.UNKNOWN:
                    continue
                t = r['truth']
                check(list(t)==['left','right','full'],'missing physical grade')
                counts['read'] += 1
                counts['left_wrong'] += int(label!=t['left'])
                counts['full_wrong'] += int(label!=t['full'])
                counts['false_quiet'] += int(label==old.NORMAL and any(x!=label for x in t.values()))
                counts['false_pull'] += int(label=='would_pull' and any(x!=label for x in t.values()))
            result[key][method] = counts
    choices = [q[0] for q in selected]
    return dict(count=len(seq),states=len({r['geometry'] for r in seq}),
                covered=[sum(r['common'][j].bit_count()>=3 for r in seq) for j in range(9)],
                choices={str(k):choices.count(k) for k in sorted(set(choices),key=str)},methods=result)


def summarize(rows):
    cohorts = {k:[r for r in rows if r['frame']['cohort']==k] for k in SETS}
    check([len(v) for v in cohorts.values()]==[218,24,15],'incomplete comparison')
    return dict(results={k:report(v) for k,v in cohorts.items()},authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = plan(PIN)
    seq = read(OUT/'predictions.json')
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and cfg==read(OUT/'start.json')
          and seq==records() and not (OUT/'scores.json').exists(),'different split')
    rows = []
    for g in cfg['groups']:
        for n in SLOTS:
            rows.extend(series(g,n,[r for r in seq if (r['group'],r['slot'])==(g,n)]))
        print(g,len(rows),flush=True)
    check([r['frame'] for r in rows]==seq and cfg==plan(PIN) and lock(OUT)==read(OUT/'lock.json'),
          'inconsistent source order')
    result = summarize(rows)
    emit(OUT/'scores.json',dict(records=rows))
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply reference or cohort seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
