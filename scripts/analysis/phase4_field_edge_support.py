"""How much of the fixed edge can a larger lateral measurement window recover?"""
from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_pairs_comparison as paired
from phase4_field_pairs_comparison import ROOT,HOME,DATA,check,read,sha,emit,view,path
from phase4_second_replay import lock
import phase4_work_chart_v2 as chart
import phase4_entry_occlusion_worker as worker

ID = 'phase4_field_edge_support_v1'
OUT = DATA/ID
GROUPS = ((paired.previous.ID,view.ID,path.ID),(paired.trial.ID,paired.ID,paired.FOLLOW))


def plan(pin):
    p = HOME/paired.FOLLOW/'comparison.json'
    check(sha(p)==pin,'changed comparison')
    worker_data = HOME/worker.ID
    check(sha(worker_data/'summary.json')==read(paired.trial.SPEC)['worker'] and
          sha(worker_data/'scores.json')==read(worker_data/'summary.json')['scores'],'different reader')
    files = [p,Path(__file__),Path(chart.__file__),Path(view.__file__),Path(paired.__file__),
             Path(worker.__file__),worker_data/'summary.json']
    for trial,field,work in GROUPS:
        t,f,w = [HOME/n for n in (trial,field,work)]
        summary = read(f/'summary.json')
        report = read(w/'summary.json')
        check(sha(t/'lock.json')==read(f/'start.json')['physical'] and
              sha(f/'summary.json')==report['parent'] and sha(f/'scores.json')==summary['scores']
              and sha(w/'scores.json')==report['scores'],'unbound view cohort')
        files.extend((t/'lock.json',f/'start.json',f/'summary.json',w/'summary.json'))
    return dict(id=ID,source=pin,authority=False,qualification=False,independent_trials=0,
        inputs={v.relative_to(ROOT).as_posix():sha(v) for v in files},
        design='Post hoc on both paired batches. Check recorded first opening and arrival replies '
        'against the exact preregistered optical outputs. Use every original native 1920 x 1440 WORK image '
        'at the locked second return. Measure valid sheet pixels in the original seven rows inward '
        'from the fitted fixed edge. Compare the old -238..142 columns with -380..380 on the same '
        'rays. All face support must be interior to the search. Count span using any valid pixel and '
        'at least five of seven. The original 360 pixel minimum remains unchanged. Larger coverage '
        'alone cannot certify a target. Do not combine duplicated frames or count them as independent.')


def extent(cols,ok):
    used = ok.any(axis=0)
    strong = (ok.sum(axis=0)>=5)
    def interval(mask):
        x = cols[mask]
        if len(x)==0:
            return None
        return [int(x[0]),int(x[-1]),int(x[-1]-x[0])]
    return dict(any=interval(used),strong=interval(strong),coverage=float(ok.mean()))


def measure(frames):
    rgb,z,valid = frames
    try:
        ref = chart.datum(*frames,36)
    except chart.Unreadable:
        return None
    cols = np.arange(-380,381)
    u,d = np.meshgrid(cols,np.arange(1,8))
    x,y = ref.pixels(u,d)
    check(0<=x.min()<=x.max()<z.shape[1] and 0<=y.min()<=y.max()<z.shape[0],'unmeasured edge')
    ok = chart.face(rgb[y,x])&valid[y,x]&np.isfinite(z[y,x])
    check(not ok[:,[0,-1]].any(),'clipped measurement')
    original = (cols>=-238)&(cols<=142)
    try:
        chart.far_axis(*frames,ref)
        axis = True
    except chart.Unreadable:
        axis = False
    return dict(original=extent(cols[original],ok[:,original]),wide=extent(cols,ok),axis=axis)


def receipts():
    rows = {}
    for n in view.SLOTS:
        pair = []
        for group,_,_ in GROUPS:
            files = read(HOME/group/'lock.json')
            f = DATA/group/n/'run.json'
            check(sha(f)==files[n+'/run.json'],'unbound opening')
            record = read(f)
            pair.append({tag:record[tag]['call']['result'] for tag in ('open','advanced')})
        a,b = [d['advanced'] for d in pair]
        rows[n] = dict(outputs={k:[worker.fingerprint(d[k]) for d in pair] for k in pair[0]},
            differing_fields=sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k)))
    return rows


def verify_replies(replies):
    controls = read(HOME/worker.ID/'scores.json')['rows']
    before,after = [read(HOME/g/'lock.json') for g,_,_ in GROUPS]
    check(list(replies)==list(view.SLOTS),'incomplete optical checks')
    changed = []
    for n,r in replies.items():
        key = n+'/advanced.npz'
        check(before[key]==after[key],'unpaired exposure')
        comparison = controls[before[key]]
        check(r['outputs']=={k:v['outputs'] for k,v in comparison.items()} and
              before[n+'/open.npz']==after[n+'/open.npz']==comparison['open']['file'] and
              len(set(r['outputs']['open']))==1,'unmatched worker output')
        keys = r['differing_fields']
        check(bool(keys)==(len(set(r['outputs']['advanced']))>1)
              and set(keys).issubset({'entrance','failed_at'}),'non-surface change')
        if keys:
            changed.append(n)
    return changed


def predict(pin):
    start = plan(pin)
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    rows = {}
    for i,(trial,field,_) in enumerate(GROUPS):
        source = read(HOME/field/'scores.json')['rows']
        files = read(HOME/trial/'lock.json')
        batch = rows[trial] = {}
        for n,seq in source.items():
            actual = batch[n] = {}
            for key,group in seq.items():
                if group['native'] is None:
                    continue
                with paired.cohort() if i else nullcontext():
                    arrays = view.image(n,key,'native',files)
                digest = view.camera.optics.fingerprint(arrays)
                check(digest==group['native']['digest'],'changed full WORK')
                actual[key] = dict(digest=digest,edge=measure(arrays))
    check(start==plan(pin),'changed evidence')
    emit(OUT/'predictions.json',dict(rows=rows,replies=receipts()))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows,replies):
    check(list(rows)==[x[0] for x in GROUPS],'missing batch')
    results = {}
    digests = {}
    for trial,field,work in GROUPS:
        data = rows[trial]
        source = read(HOME/field/'scores.json')['rows']
        plans = read(HOME/work/'scores.json')['rows']
        check(list(data)==list(source)==list(view.SLOTS),'changed population')
        post = {}
        count = 0
        for n,seq in data.items():
            check(list(seq)==[k for k,r in source[n].items() if r['native'] is not None],'lost native view')
            for key,r in seq.items():
                e = r['edge']
                h = r['digest']
                check(h==source[n][key]['native']['digest']==plans[n][key]['native']['result']['digest']
                      and digests.setdefault(h,e)==e,'inconsistent image history')
                count += 1
                if e:
                    a,b = e['original'],e['wide']
                    for w in (a,b):
                        check(0.<=w['coverage']<=1.,'bad coverage')
                        for part in ('any','strong'):
                            x = w[part]
                            if x is not None:
                                check(x[1]-x[0]==x[2] and 0<=x[2]<=760,'invalid interval')
                        if w['strong']:
                            check(w['any'][0]<=w['strong'][0]<=w['strong'][1]<=w['any'][1],'bad support')
                    check(not e['axis'] or a['coverage']>.82 and a['any'][2]>=360,'unsupported direction')
                    check(not a['any'] or b['any'][0]<=a['any'][0]<=a['any'][1]<=b['any'][1],
                          'lost original evidence')
                if key==view.KEYS[-1]:
                    post[n] = dict(axis=e['axis'] if e else False,
                        narrow=e['original']['any'][2] if e and e['original']['any'] else None,
                        broad=e['wide']['any'][2] if e and e['wide']['any'] else None,
                        proposal=plans[n][key]['native']['proposal']['eligible'])
        results[trial] = dict(images=count,missing=12-count,post=post)
    return dict(results=results,distinct=len(digests),changed_arrivals=verify_replies(replies),
                independent_trials=0,authority=False,qualification=False)


def score(pin):
    start = read(OUT/'start.json')
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and
          start==plan(start['source']) and not (OUT/'scores.json').exists(),'changed comparison')
    d = read(OUT/'predictions.json')
    check(d['replies']==receipts(),'changed arrival records')
    result = summarize(**d)
    emit(OUT/'scores.json',d)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json'),parent=start['source']))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply receipt')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
