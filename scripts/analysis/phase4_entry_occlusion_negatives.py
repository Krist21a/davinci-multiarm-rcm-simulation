"""Stress the entrance reader with controlled RGB-D contradictions. No controller or geometry."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_entry_occlusion_replay as source
from phase4_entry_occlusion_replay import ROOT,HOME,DATA,check,read,sha,emit,lock,optic,eyes,original,METHODS

ID = 'phase4_entry_occlusion_negatives_v1'
BASE = HOME/source.ID
OUT = DATA/ID
PIN = 'a9d2a86bc16e1313c04f0349341989bef8a5e62fdd3000faca3003604dd97574'
ALL = ('reference','right_depth','missing_skin','extra_blade')
MASK = ('invalid_metal','same_depth')


def plan(pin):
    s = read(BASE/'summary.json')
    check(pin==PIN==sha(BASE/'summary.json') and s['scores']==sha(BASE/'scores.json')
          and s['lock']==sha(BASE/'lock.json') and read(BASE/'start.json')==source.plan(source.PIN)
          and read(BASE/'lock.json')['start']==sha(BASE/'start.json'),'unbound prior optical experiment')
    return dict(id=ID,source=pin,inputs={Path(__file__).resolve().relative_to(ROOT).as_posix():sha(Path(__file__))},
        authority=False,qualification=False,independent_trials=0,
        design='All 234 unique raw camera packets. Reproduce both unmodified fits. For each image '
        'independently generate three negative controls in the measured frame of the fixed edge. '
        'Move right rim depths 1 mm away, remove five by five samples inside the visible bank, or '
        'extend a measured metal color and its depth across the visible tangent at columns 2 to 10. '
        'A returned entrance on any of the three contradictions counts as a false positive. For '
        'every image with observed mixed columns additionally invalidate their metal depth or make '
        'it equal to the median local rim depth. Require no mask, no extra positive and the same '
        'response as baseline for both ablations. Retain unchanged positives. Test only optical '
        'output, not mechanical false-release risk or application to novel scenes. No motion.')


def variants(frames,evidence):
    """Use original calibrated rays, with each corruption starting from a fresh copy."""
    rgb,z,valid = views = tuple(optic.window.Window(a) for a in frames)
    ref = optic.chart.datum(*views,36)
    u,d = np.meshgrid(np.arange(-44,45),np.arange(155,-1,-1))
    x,y = ref.pixels(u+2,d)
    color = rgb[y,x]
    skin,rim,blade = optic.chart.face(color),optic.wall.wall(color),optic.metal(color)
    edge = 155-skin.argmax(0)
    width = 155-(skin|rim).argmax(0)-edge
    check(not evidence or optic.identify(*views,ref)==evidence,'changed mixed columns')
    x,y = x-optic.window.ORIGIN[1],y-optic.window.ORIGIN[0]
    check(0<=x.min()<=x.max()<frames[1].shape[1] and 0<=y.min()<=y.max()<frames[1].shape[0],
          'unmeasured stress rays')
    foreground = blade & (u>=-18)&(u<=-10)&(d>=88)&(d<=100)
    fg = np.flatnonzero(foreground & frames[2][y,x])
    check(len(fg)>0,'missing blade sample')
    pick = np.unravel_index(fg[len(fg)//2],x.shape)
    origin = y[pick],x[pick]
    yield 'reference',frames,0
    for key in (*ALL[1:],*(MASK if evidence else ())):
        a,b,c = arrays = tuple(v.copy() for v in frames)
        if key=='right_depth':
            selected = (u>=32)&rim&c[y,x]
            check(selected.sum()>=48,'unmeasured right bank')
            b[y[selected],x[selected]] += .001
        elif key=='missing_skin':
            selected = (u>=16)&(u<=20)&(d<=edge-5)&(d>=edge-9)
            check(selected.sum()==25 and skin[selected].all(),'unseen skin')
            i,j = y[selected],x[selected]
            a[i,j],b[i,j],c[i,j] = 0,0.,False
        elif key=='extra_blade':
            selected = (u>=2)&(u<=10)&(d>=76)&(d<=120)
            i,j = y[selected],x[selected]
            a[i,j],b[i,j],c[i,j] = a[origin],b[origin],True
        else:
            for item in evidence:
                local = (u==item['column'])&(d>edge)&(d<=edge+width)
                selected = local&blade
                i,j = y[selected],x[selected]
                if key=='invalid_metal':
                    b[i,j],c[i,j] = 0.,False
                else:
                    w = local&rim
                    b[i,j] = np.median(b[y[w],x[w]])
        changed = int(((b!=frames[1])|(a!=frames[0]).any(axis=2)).sum())
        check(changed>0 and np.array_equal(b>0.,c) and np.isfinite(b).all(),'empty corruption')
        for v in arrays:
            v.flags.writeable = False
        yield key,arrays,changed


def measure(reader,arrays,changed):
    reader.reset()
    frame = eyes.capture(reader,arrays)
    m = frame['result']
    check(m['bound'] and m['digest']==original.optics.fingerprint(arrays),'unbound stress view')
    return dict(digest=m['digest'],changed=changed,ms=frame['ms'],mask=m['evidence'],
                equal=m['baseline']==m['candidate'],
                positive={k:m[k].get('entrance') is not None for k in METHODS})


def predict(pin):
    cfg = plan(pin)
    groups = read(BASE/'start.json')['groups']
    source_rows = read(BASE/'scores.json')['rows']
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    rows = {}
    with patch.dict(original.host.packet.VIEWS,work=original.window.VIEW),optic.channel(original.archive.constants()) as reader:
        for h,aliases in groups.items():
            arrays = original.frame(DATA/aliases[0],'advanced',h)
            for a in arrays:
                a.flags.writeable = False
            evidence = source_rows[h]['result']['evidence']
            rows[h] = {k:measure(reader,v,n) for k,v,n in variants(arrays,evidence)}
            if len(rows)%40==0:
                print('paired controls',len(rows),flush=True)
    check(plan(pin)==cfg,'modified method')
    emit(OUT/'predictions.json',dict(rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows,prior):
    check(list(rows)==list(prior),'missing samples')
    results = {}
    for h,group in rows.items():
        m = prior[h]['result']
        check(tuple(group)==(*ALL,*(MASK if m['evidence'] else ())) and
              len({v['digest'] for v in group.values()})==len(group),'missing or repeated stress test')
        ref = group['reference']
        check(ref['digest']==m['digest'] and ref['mask']==m['evidence'] and
              ref['equal']==(m['candidate'] is None) and ref['positive']=={
                  k:(m[k] or m['baseline']).get('entrance') is not None for k in METHODS},'reference mismatch')
        for key,v in group.items():
            a,b = (v['positive'][k] for k in METHODS)
            check((v['changed']==0 if key=='reference' else v['changed']>0) and v['ms']>0.
                  and (not v['equal'] or a==b),'inconsistent comparison')
            r = results.setdefault(key,dict(samples=0,baseline=0,candidate=0,extra=0,mask=0,different=0))
            r['samples'] += 1
            r['baseline'] += a
            r['candidate'] += b
            r['extra'] += int(b and not a)
            r['mask'] += bool(v['mask'])
            r['different'] += int(not v['equal'])
    negative = [results[k] for k in ALL[1:]]
    return dict(results=results,negative=sum(r['samples'] for r in negative),
                false_positive=sum(r['candidate'] for r in negative),
                original_false=sum(r['baseline'] for r in negative),
                ablation_failures=sum(results[k]['different']+results[k]['mask'] for k in MASK),
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    start = read(OUT/'start.json')
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and start==plan(PIN)
          and not (OUT/'scores.json').exists(),'changed control experiment')
    data = read(OUT/'predictions.json')
    prior = read(BASE/'scores.json')['rows']
    report = summarize(data['rows'],prior)
    # Rebuild each modified frame independently from its source, never from a previous variant.
    groups = read(BASE/'start.json')['groups']
    with patch.dict(original.host.packet.VIEWS,work=original.window.VIEW):
        for h,group in data['rows'].items():
            arrays = original.frame(DATA/groups[h][0],'advanced',h)
            for a in arrays:
                a.flags.writeable = False
            for k,v,n in variants(arrays,prior[h]['result']['evidence']):
                check(group[k]['digest']==original.optics.fingerprint(v)
                      and group[k]['changed']==n,'unreproducible image')
    check(plan(PIN)==start and lock(OUT)==read(OUT/'lock.json'),'changed source')
    emit(OUT/'scores.json',data)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json'),parent=PIN))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply input seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
