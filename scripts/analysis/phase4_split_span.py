"""After visual and mechanical locks, decompose apparent false pulls on asymmetric returns."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_cross_view_directions as studies
from phase4_cross_view_directions import HOME,DATA,SLOTS,SINGLE,DOUBLE,OLDER,TICKS,sha,check,read,emit
from phase4_split_direction import WIDTH,direction
import phase4_side_span as span

ID = 'phase4_split_span_v1'
OUT = DATA/ID
CURRENT = 'phase4_split_view_v1'
PINS = {SINGLE:studies.PINS[SINGLE],DOUBLE:studies.PINS[DOUBLE],CURRENT:'b77b1acdfc2e33e2e6208b1f00b2b8ff46050c500950ad5f1a60b2a20b86bc6b'}
PAIRS = dict(left=[1,14],right=[9,22],outer=[1,22])
ROWS = [4,5,6,7]


def plan():
    for batch,pin in PINS.items():
        p = HOME/batch/'field'
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==pin and s['scores']==sha(p/'scores.json')
              and s['physical']==sha(p.parent/'lock.json') and s['verified']==4,'invalid physical batch')
    opt = HOME/OLDER
    check(sha(opt/'summary.json')==studies.PINS[OLDER] and
          read(opt/'summary.json')['scores']==sha(opt/'scores.json'),'invalid optical history')
    return dict(id=ID,inputs=PINS,older=studies.PINS[OLDER],columns=PAIRS,rows=ROWS,width=WIDTH,
                ticks=list(TICKS[1:]),code=sha(Path(__file__)),geometry=sha(Path(span.__file__)),
                source=sha(Path(studies.__file__)),policy=sha(Path(span.policy.__file__)),
                design='Diagnostic after observing four false requests in the new sample. Keep all '
                '16 post-origin states per batch. Verify exact geometry and optical identities, '
                'compare the original left, mirrored right and full spans using the original gate. '
                'Audit each false positive and false negative against the two independent comparison '
                'spans without changing the label. From the stationary 354 state project actual '
                'columns 1,12,14 onto each row-specific chord and compare their contributions with '
                'the optical jaw and right lip. No proxy for slip, no action or gate replacement.')


def decompose(a,b):
    # Difference of squared lengths divided by their sum is the exact finite length difference.
    x,y = [p[ROWS,14]-p[ROWS,1] for p in (a,b)]
    den = np.linalg.norm(x,axis=1)+np.linalg.norm(y,axis=1)
    check(np.isfinite(den).all() and min(den)>.001,'degenerate material chord')
    axis = (x+y)/den[:,None]
    def displacement(col):
        return 1000.*np.sum((b[ROWS,col]-a[ROWS,col])*axis,axis=1)
    outer,lip,inner = [displacement(col) for col in (1,12,14)]
    observed = 1000.*(np.linalg.norm(x,axis=1)-np.linalg.norm(y,axis=1))
    check(np.allclose(outer-inner,observed,rtol=0.,atol=1.e-10),'unclosed chord decomposition')
    return dict(c1=outer.tolist(),c12=lip.tolist(),c14=inner.tolist(),change=observed.tolist())


def one(batch,name,row,frames):
    folder = DATA/batch
    files = read(HOME/batch/'lock.json')
    key = name+'/support.npz'
    check(sha(folder/'lock.json')==sha(HOME/batch/'lock.json') and sha(folder/key)==files[key]
          and row['verified'] and [f['tick'] for f in frames]==list(TICKS),'unbound trajectory')
    with np.load(folder/key,allow_pickle=False) as z:
        nodes = z['nodes']
    check(nodes.shape==(383,14,24,3) and np.isfinite(nodes).all(),'unverified grid')
    output = []
    f = row['field']
    for v,shot,arms in zip(frames[1:],f['hd'][1:],f['material'][1:],strict=True):
        t = v['tick']
        pair = nodes[[143,t-1]]
        check(t==shot['tick']==arms['tick'] and sha256(pair.tobytes()).hexdigest()==v['history'],
              'different mechanical history')
        widths = {k:span.measure(pair[0],pair[1],ROWS,cols) for k,cols in PAIRS.items()}
        check(dict(widths['left'],rows=ROWS)==v['reference'] and widths['left']==shot['reference']['original']
              and widths['outer']==shot['reference']['outer'],'changed material action')
        method = v['methods'][WIDTH]
        def movement(frame):
            return np.array([frame['jaw'],frame['change']['right_mm']],float)
        change = movement(v)-movement(frames[0])
        check(np.isfinite(change).all() and method['mm'] is not None and
              abs(method['mm']-frames[0]['methods'][WIDTH]['mm']-change[0]+change[1])<1.e-8,
              'unexpected optical absence or shift')
        output.append(dict(tick=t,history=v['history'],widths=widths,reading=method,
           tcp_mm=arms['tcp_mm'],jaw_mm=float(change[0]),lip_mm=float(change[1]),
           displacement=decompose(nodes[353],pair[1])))
    return output


def summarize(rows):
    check(list(rows)==list(PINS),'missing comparison')
    results = {}
    for batch,cases in rows.items():
        check(list(cases)==list(SLOTS) and all([v['tick'] for v in path]==list(TICKS[1:])
              for path in cases.values()),'lost observation')
        items = [v for path in cases.values() for v in path]
        counts = dict(n=len(items),distinct=len({v['history'] for v in items}),false=[],missed=0,
                      disagreement=0,opposite=0)
        for n,path in cases.items():
            for v in path:
                measures = v['widths']
                check(list(measures)==list(PAIRS) and len(v['tcp_mm'])==2 and all(
                    m['action']==span.policy.expected_action(m['mm'],m['mad'])
                    for m in [*measures.values(),v['reading']]),'changed measurement')
                expected,right,outer = [measures[k]['action']=='would_pull' for k in PAIRS]
                got = v['reading']['action']=='would_pull'
                counts['missed'] += int(expected and not got)
                counts['disagreement'] += int(expected!=outer)
                counts['opposite'] += int(expected!=right)
                a = {k:np.asarray(x) for k,x in v['displacement'].items()}
                check(all(vv.shape==(4,) and np.isfinite(vv).all() for vv in a.values())
                      and np.allclose(a['c1']-a['c14'],a['change'],rtol=0.,atol=1.e-10),
                      'changed material contributions')
                if got and not expected:
                    counts['false'].append(dict(slot=n,tick=v['tick'],right=right,outer=outer,
                        motion=[direction(x) for x in v['tcp_mm']],
                        medians={k:float(np.median(x)) for k,x in a.items()},
                        lip_mm=v['lip_mm'],jaw_mm=v['jaw_mm']))
        counts['false_right_and_outer'] = sum(s['right'] and s['outer'] for s in counts['false'])
        results[batch] = counts
    return dict(batches=results,post_hoc=True,authority=False,qualification=False,new_trials=0)


def run():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    older = read(HOME/OLDER/'scores.json')[SINGLE]
    rows = {}
    for batch in PINS:
        data = read(HOME/batch/'field/scores.json')
        rows[batch] = {n:one(batch,n,row,older[n]['frames'] if batch==SINGLE else row['field']['bank'])
                       for n,row in data.items()}
    check(cfg==plan(),'changed sources')
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,scores=sha(OUT/'scores.json'),protocol=sha(OUT/'start.json')))
    for k,r in report['batches'].items():
        print(k,len(r['false']),r['false_right_and_outer'],r['missed'],r['disagreement'],r['opposite'])
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    run()
