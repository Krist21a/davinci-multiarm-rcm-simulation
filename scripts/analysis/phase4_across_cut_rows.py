"""Localize disagreement between two reference epochs on exactly the measured material rows."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_approach_resume_v1 as run
import phase4_approach_resume_audit as audit
from phase4_return_projection import physical
from phase4_fourth_return_transfer import ROOT,HOME,DATA,read,sha,emit,check,lock,SLOTS,image,evidence
from phase4_approach_resume import END,RETURNS,ANCHORS,APPROACH,live,envelope

ID = 'phase4_across_cut_rows_v1'
OUT = DATA/ID
PARENT = 'fadfb5073e605381afd16685ce9873d697f5c8d0c10b2a503dd1a31b019bf07c'
PHYSICAL = 'f0587867c93c0ab92ba597bd561834f73a3cfc9076c418266203f3fd2ccdfafb'
VISION = '5bb335cdb1bcf525c14b9cb62decced75c132f70335f1e3e9bd4e08a60ebfe77'
LOADED = 'arrival'
PARK = RETURNS[-1]
BASES = (LOADED,END,*RETURNS,*ANCHORS)
TICKS = (619,620,623,638)
SCHEDULE = dict(zip(SLOTS,(0,0,4,3),strict=True))


def plan():
    p = run.OUT
    check(sha(p/'lock.json')==sha(HOME/run.ID/'lock.json')==PHYSICAL and
          sha(p/'dual/summary.json')==sha(HOME/run.ID/'dual/summary.json')==PARENT and
          sha(p/'dual/lock.json')==VISION==read(p/'dual/summary.json')['lock'] and
          read(p/'dual/lock.json')==lock(p/'dual') and read(p/'chain/lock.json')==lock(p/'chain') and
          read(p/'dual/start.json')['chain']==sha(p/'chain/lock.json') and
          read(p/'dual/start.json')['physical']==PHYSICAL,'changed evidence')
    files = [Path(__file__),*(Path(m.__file__) for m in (run,audit,physical,run.history,live,envelope,
             envelope.rim,envelope.surface,live.optics.support.primary))]
    return dict(id=ID,parent=PARENT,physical=PHYSICAL,optical=VISION,schedule=SCHEDULE,
        authority=False,qualification=False,independent_trials=0,
        inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        design='Retrospective diagnosis after the standard material checks. Use all seven eligible '
        'observations and retain both early refusals. Split third arrival to current at third park. '
        'Decompose each signed length change into endpoint contributions exactly before taking '
        'medians. Preserve the same rows and the two observed methods. Compare every baseline with '
        'the corresponding measured material rows only after optical lock. Check a recent stationary '
        'edge reference at open and arrival without affecting the original veto or trajectories.')


def segment(a,b):
    """Split length change between two ends using (|u|^2-|v|^2)/(|u|+|v|)."""
    a,b = (np.asarray(x,float) for x in (a,b))
    check(a.shape==b.shape and a.shape in ((3,2,3),(4,2,3)) and np.isfinite([a,b]).all(),'bad stations')
    u,v = [x[:,1]-x[:,0] for x in (a,b)]
    m,n = [np.linalg.norm(x,axis=1) for x in (u,v)]
    check(min(m.min(),n.min())>0.,'degenerate chord')
    axis = (u+v)/(m+n)[:,None]
    outer = 1000.*np.sum((b[:,0]-a[:,0])*axis,axis=1)
    inner = 1000.*np.sum((a[:,1]-b[:,1])*axis,axis=1)
    delta = 1000.*m-1000.*n
    check(np.allclose(outer+inner,delta,atol=1.e-10,rtol=0.),'non-additive stations')
    return dict(outer_mm=outer.tolist(),inner_mm=inner.tolist(),change_mm=delta.tolist(),
                median_mm=float(np.median(delta)))


def split(points):
    segments = {k:segment(points[k],points['now']) for k in BASES}
    jump = segment(points[END],points[PARK])
    check(np.allclose(np.array(jump['change_mm'])+segments[PARK]['change_mm'],
                      segments[END]['change_mm'],atol=1.e-10,rtol=0.),'unmatched rows across cut')
    return dict(segments,jump=jump)


def predict(cfg):
    p = run.OUT
    files = read(p/'lock.json')
    paired = read(p/'dual/predictions.json')
    chain = read(p/'chain/predictions.json')
    rows = {}
    for n,count in SCHEDULE.items():
        d = read(evidence(p/n,files,'run.json'))
        log = rows[n] = {}
        check([k for k in APPROACH if k in paired[n]]==list(APPROACH[:count]),'wrong stage')
        if not count:
            continue
        a = d['observations'][LOADED]['call']['result']
        earlier,current = (chain[n]['cycles'][k]['hold'] for k in ('2','3'))
        def frame(k):
            return image(p/n,files,k,d[k]['digest'])
        stationary = [frame(j) for j in APPROACH[:2]]
        for i,k in enumerate(APPROACH[:count]):
            proof = paired[n][k]['history_check']
            check(proof==current[k]['history_check'] and d[k]['steps']==TICKS[i]
                  and proof['result']['available'],'unmatched exposure')
            measured = proof['result']
            selected = measured['rows']
            refs = {LOADED:current[k]['initial_reply'],**{j:earlier[j]['reply']['current'] for j in (END,*RETURNS)},
                    **{j:current[j]['reply']['current'] for j in ANCHORS}}
            source = proof['extra'] or proof['shadow']['rim_check']
            methods = {}
            for method,now in [('fixed',measured['current']),('transport',source['local']['current'])]:
                if now is None:
                    continue
                widths = {j:live.optics.support.primary.span(v,now) for j,v in refs.items()}
                check(all(w['rows']==selected and w['pair']==[1,14] for w in widths.values())
                      and (method!='fixed' or widths==measured['widths']),'changed measurement')
                optical = {j:np.asarray(v['facts']['xyz'])[np.asarray(selected)-4][:,[0,2]]
                           for j,v in dict(refs,now=now).items()}
                parts = split(optical)
                check(all(abs(parts[j]['median_mm']-w['e_out_mm'])<1.e-10 for j,w in widths.items()),
                      'wrong optical decomposition')
                methods[method] = dict(parts=parts,widths=widths)
            recent = None
            if i>=2:
                check(all(d[j]['consumed'] for j in APPROACH[:2]) and
                      d[APPROACH[0]]['q']==d[APPROACH[1]]['q'],'unconfirmed stage')
                now = frame(k)
                rim = envelope.observe(stationary,now,a)
                normal = envelope.surface.observe(stationary,now,a)
                check(rim['images']==[d[j]['digest'] for j in (*APPROACH[:2],k)],'different pair')
                recent = dict(ids=rim['images'],accepted=envelope.verify(rim,normal),votes=rim['votes'])
            log[k] = dict(tick=d[k]['steps'],rows=selected,images=paired[n][k]['view']['images'][-2:],
                          original=proof['accepted'],near=proof['stable'],recent=recent,methods=methods)
    check(plan()==cfg,'changed optical inputs')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(rows):
    p = run.OUT
    files = read(p/'lock.json')
    for n,items in rows.items():
        if not items:
            continue
        d = read(evidence(p/n,files,'run.json'))
        with np.load(evidence(p/n,files,'support.npz'),allow_pickle=False) as z:
            nodes = z['nodes']
        for k,r in items.items():
            check(r['images']==[d[j]['digest'] for j in (k,'dual_'+k)] and r['tick']==d[k]['steps'],
                  'unmatched observation')
            times = {LOADED:144,**{j:d[j]['steps'] for j in BASES[1:]},'now':r['tick']}
            points = {j:nodes[t-1,r['rows']][:,[1,14]] for j,t in times.items()}
            r['actual'] = split(points)
            r['times'] = times
            for m in r['methods'].values():
                m['scores'] = {j:physical.grade(w,nodes[times[j]-1],nodes[r['tick']-1])
                               for j,w in m['widths'].items()}
                check(all(abs(v['width_deficit_mm']-r['actual'][j]['median_mm'])<1.e-10
                          for j,v in m['scores'].items()),'mismatched material rows')
    return rows


def summarize(rows):
    check(list(rows)==list(SCHEDULE),'incomplete batch')
    stats = {}
    all_rows = []
    for n,batch in rows.items():
        check(list(batch)==list(APPROACH[:SCHEDULE[n]]) and [x['tick'] for x in batch.values()]
              ==list(TICKS[:SCHEDULE[n]]),'missing position')
        all_rows.extend(batch.values())
    for name in ('fixed','transport'):
        a = [v['methods'][name] for v in all_rows if name in v['methods']]
        stats[name] = {}
        for j in BASES:
            seq = [m['scores'][j] for m in a]
            stats[name][j] = dict(n=len(seq),mismatches=sum(not v['agrees'] for v in seq),
                adverse=sum(v['action']!='in_band' for v in seq),
                mae_mm=float(np.mean([abs(v['error_mm']) for v in seq])) if seq else None)
    late = [v for v in all_rows if v['recent']]
    return dict(methods=stats,late=len(late),near=sum(v['near'] for v in late),
                recent=sum(v['recent']['accepted'] for v in late),attempts=len(rows),exposures=len(all_rows),
                authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unsealed or repeated score')
    rows = grade(read(OUT/'predictions.json'))
    s = summarize(rows)
    check(plan()==cfg and read(OUT/'lock.json')==lock(OUT),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(cfg,sys.argv[2])
