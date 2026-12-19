"""Separate a chord across the incision into its two same-side components and the gap."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_post_support as prior
import phase4_next_stroke as path
from phase4_post_support import (run,DATA,HOME,ROOT,still,dual,material,POST,END,read,sha,check,emit,lock)

ID = 'phase4_post_partition_v1'
PIN = '2fbcbca9d5eb79c7c14ae05f3b51051eaa7fb156113628c40069e76678751f25'
OUT = DATA/ID
CONTROL = 'phase4_visual_resume_v16'
PARENTS = {CONTROL:('resume','51d3d98b42f9056a2dd7f3c2ee90c7fbe03385f040a5d6c3cb4238e0d1677818'),
           run.ID:('recovery','c0a04286ad0aea15a50e33de9a0457fc9117a9158c60897c970f81a7be17746a')}
GROUPS = {CONTROL:tuple(run.SLOTS),run.ID:tuple(prior.SLOTS)}
PARTS = ('left_side','centre','right_side')


def plan():
    check(sha(prior.OUT/'summary.json')==PIN==sha(HOME/prior.ID/'summary.json')
          and read(prior.OUT/'summary.json')['scores']==sha(prior.OUT/'scores.json')
          and read(prior.OUT/'lock.json')==lock(prior.OUT) and
          read(prior.OUT/'start.json')==prior.plan(),'unverified return study')
    trials = {}
    for g,(sub,pin) in PARENTS.items():
        root = DATA/g
        r = read(root/sub/'summary.json')
        check(sha(root/sub/'summary.json')==sha(HOME/g/sub/'summary.json')==pin
              and r['scores']==sha(root/sub/'scores.json')==sha(HOME/g/sub/'scores.json')
              and r['physical']==sha(root/'lock.json')==sha(HOME/g/'lock.json')
              and read(root/'lock.json')['registration.json']==sha(root/'registration.json'),
              'changed matched cohort')
        trials[g] = dict(pin=pin,physical=r['physical'],slots=list(GROUPS[g]))
    paths = [Path(__file__),*(Path(m.__file__) for m in (prior,material,path,path.chart_reader,still.wall.eye))]
    return dict(id=ID,source=PIN,cohorts=trials,authority=False,qualification=False,independent_trials=0,
        inputs={k.relative_to(ROOT).as_posix():sha(k) for k in paths},
        design='Retrospective diagnostic. Compare the two matched large-release returns and all four '
        'previously completed V16 returns, no selection by sign. Re-read the image, slit and closed '
        'tip without issuing a shutter ticket or treating a refused frame as consumed. Freeze the '
        'optical outputs first. For each original width 1-14, 9-22 and 1-22, report the exact '
        'signed length change due to each segment on both sides and between columns 11 and 12. '
        'Aggregate the contributions on the two middle rows by total change. Report direct same-side '
        'lengths independently, using initial loading and the last pre-cut frame as distinct origins. '
        'Do not reinterpret historical decisions, change a threshold or equate a chord with force.')


def diagnostic(frame,row,station,model):
    r = frame['result']
    chart,landmark = r['chart'],r['landmark']
    check(r['digest']==row['digest'] and row['stamp']==row['shutter']['stamp']
          and row['jaws']==[0.,0.],'changed return')
    out = dict(used=row['consumed'],image=r['digest'],valid=False,authority=False)
    if not (r['bound'] and r['jaw']=='closed' and chart and chart['observed'] and landmark):
        return out
    R,t = path.geo.orthogonal(station['cam_R']),path.geo.array(station['cam_t'],(3,))
    u,v = (R@path.geo.array(chart[k],(3,)) for k in ('u','v'))
    path.geo.orthogonal([u,v,np.cross(u,v)])
    error = path.distance(R@path.geo.array(chart['tip_m'],(3,))+t,model.pose(np.asarray(row['q']))[:,3])
    f = R@path.geo.array(landmark['point_m'],(3,))+t-.001*(1.5*landmark['pitch_mm']-.10)*v
    distal = path.distance(f,R@path.geo.array(r['front_m'],(3,))+t)
    ok = (chart['state']==path.chart_reader.coordinates(chart)[0]=='remote'
          and landmark==path.chart_reader.landmark(chart) and not landmark['cross_checked']
          and landmark['prefix']==7 and .70<landmark['pitch_mm']<1.10 and error<=.40 and distal<=.15)
    return dict(out,valid=bool(ok),prefix=landmark['prefix'],tip_mm=error,front_mm=distal)


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    model = still.trial.first.reach.constants()[0]
    results = {}
    with run.optics(),run.route.development(),still.wall.eye.channel(*still.trial.first.archive.constants()) as camera:
        for g,names in GROUPS.items():
            p = DATA/g
            files = read(p/'lock.json')
            station = read(p/'registration.json')['station']
            group = results[g] = {}
            for n in names:
                d = read(dual.evidence(p/n,files,'run.json'))
                row = d[POST]
                frame = dual.image(p/n,files,POST,row['digest'])
                camera.reset()
                chart = still.trial.s.live.eyes.capture(camera,frame)
                group[n] = diagnostic(chart,row,station,model)
    check(plan()==cfg,'changed optical inputs')
    emit(OUT/'predictions.json',results)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def partition(a,b,start,end):
    """Change in length equals the signed projection of the change in the chord.

    Project onto (a+b)/(|a|+|b|), not the unit vector of the first chord.
    Segment differences telescope in each row. Use identical median weights.
    """
    check(a.shape==b.shape and a.ndim==3 and a.shape[0]==4 and a.shape[2]==3
          and 0<=start<11<12<end<a.shape[1] and np.isfinite([a,b]).all(),'invalid geometry')
    def vectors(f):
        p = f[:,[start,11,12,end]]
        return 1000.*np.diff(p,axis=1)
    x,y = vectors(a),vectors(b)
    p,q = x.sum(1),y.sum(1)
    xlen,ylen = (np.linalg.norm(v,axis=1) for v in (p,q))
    check(min(xlen.min(),ylen.min())>0.,'collapsed chord')
    axis = (p+q)/(xlen+ylen)[:,None]
    parts = np.einsum('ijk,ik->ij',x-y,axis)
    diff = xlen-ylen
    middle = np.argsort(diff,kind='stable')[1:3]
    values = parts[middle].mean(0)
    check(np.allclose(diff,parts.sum(1),atol=1.e-9,rtol=0.)
          and abs(np.median(diff)-values.sum())<1.e-9,'decomposition error')
    direct = np.linalg.norm(x,axis=2)-np.linalg.norm(y,axis=2)
    return dict(total_mm=float(np.median(diff)),rows_mm=diff.tolist(),middle=(middle+4).tolist(),
                terms_mm=dict(zip(PARTS,values.tolist(),strict=True)),by_row_mm=parts.tolist(),
                direct_mm=dict(zip(PARTS,np.median(direct,axis=0).tolist(),strict=True)))


def compare(a,b):
    spans = material.spans(a,b)
    result = {}
    for k,cols in material.STATIONS.items():
        value = partition(a[material.WINDOW],b[material.WINDOW],*cols)
        check(abs(value['total_mm']-spans[k]['mm'])<1.e-9,'changed measured width')
        result[k] = dict(value,action=spans[k]['action'])
    return result


def grade(g,n,view):
    p = DATA/g
    files = read(p/'lock.json')
    d = read(dual.evidence(p/n,files,'run.json'))
    record = read(p/PARENTS[g][0]/'scores.json')[n]
    third = record['damage']['events'][2]
    with np.load(dual.evidence(p/n,files,'support.npz'),allow_pickle=False) as pack:
        nodes = pack['nodes']
    t,j = d[END]['steps'],d[POST]['steps']
    check(j==t+53 and d['observations']['arrival']['steps']==144 and d[POST]['digest']==view['image']
          and d[POST]['consumed']==view['used']==(g==CONTROL) and third['passed'] and third['exact']
          and third['edges']['newly_dead_edges']==14 and third['target']==7 and len(nodes)>=j,
          'not a matched third return')
    event = d['cycles']['2']['hold'][POST]['reply']['current']['measurement']
    return dict(optical=view,ticks=[144,t,j],decision=event['action'],pair=event['pair'],rows=event['rows'],
                loaded=compare(nodes[143],nodes[j-1]),recent=compare(nodes[t-1],nodes[j-1]))


def summarize(rows):
    check(list(rows)==list(GROUPS),'missing cohort')
    groups = {}
    for g,items in rows.items():
        check(list(items)==list(GROUPS[g]),'missing return')
        for v in items.values():
            check(v['optical']['used']==(g==CONTROL) and not v['optical']['authority']
                  and v['ticks'][2]-v['ticks'][1]==53,'wrong source')
            for ref in ('loaded','recent'):
                check(list(v[ref])==list(material.STATIONS),'missing width')
                for m in v[ref].values():
                    parts = np.array(m['by_row_mm'])
                    x = np.array(m['rows_mm'])
                    j = np.argsort(x,kind='stable')[1:3]
                    check(parts.shape==(4,3) and m['middle']==(j+4).tolist() and
                          np.allclose(parts.sum(1),x,rtol=0.,atol=1.e-9) and
                          np.allclose(parts[j].mean(0),[m['terms_mm'][k] for k in PARTS],rtol=0.,atol=1.e-9)
                          and abs(np.median(x)-m['total_mm'])<1.e-9,'changed contribution')
        groups[g] = dict(n=len(items),geometry=sum(v['optical']['valid'] for v in items.values()),
            full_normal=sum(v['loaded']['full']['action']=='in_band' for v in items.values()),
            right_alarm=sum(v['loaded']['right']['action']=='overstretch_veto' for v in items.values()),
            left_alarm=sum(v['loaded']['left']['action']=='overstretch_veto' for v in items.values()))
    return dict(groups=groups,authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed or already scored')
    rows = {g:{n:grade(g,n,x) for n,x in seq.items()} for g,seq in read(OUT/'predictions.json').items()}
    result = summarize(rows)
    check(plan()==cfg and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(cfg,sys.argv[2])
