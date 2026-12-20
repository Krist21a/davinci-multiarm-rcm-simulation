"""Does a change of measured site accompany the change in observed connectivity? No control."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_surface_coordinates as skin
import phase4_site_change as eye
import phase4_reciprocal_chords_audit as prior
from phase4_reciprocal_chords_audit import (run,ROOT,HOME,DATA,read,sha,emit,check,lock,SLOTS,
                                            image,evidence,ORDINARY,END,AFTER,APPROACH)
from phase4_material_transport import local,project,K
from phase4_plain_read import face
from phase4_across_cut_rows import PARK,RETURNS
from phase4_dual_confirmation_audit import material

ID = 'phase4_site_change_v1'
OUT = DATA/ID
PINS = {skin.ID:'4bca964e4d320ea2a70b397afe97b8744359e1654588b564beaa1366b6eb5c41',prior.ID:'aba20a99e5f8fad243a2a925a94f52b88e62a9aa4e41fa63e693f30c18a6a1e5'}
POST = RETURNS[0]


def plan():
    for m in (skin,prior):
        p = m.OUT
        check(sha(p/'summary.json')==PINS[m.ID]==sha(HOME/m.ID/'summary.json') and
              lock(p)==read(p/'lock.json') and sha(p/'lock.json')==read(p/'summary.json')['lock']
              and read(p/'start.json')==m.plan(),'changed observations')
    files = [Path(__file__),*(Path(m.__file__) for m in (eye,prior,skin,local,material,run.history.rays))]
    return dict(id=ID,parents=PINS,slots=prior.plan()['slots'],authority=False,qualification=False,
        independent_trials=0,inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        design='Retrospective. After viewing two shared-history site shifts, compare median endpoint '
        'movement and all-row limits, using existing tolerances. Evaluate pre-cut to park, paired '
        'returns and both returns to every available fourth frame. Include ordinary controls and '
        'post-closure cases. Missing current rows remain missing. Keep the actual widths, including '
        'the loaded test, separate from optical site motion. Also check the original 66 image '
        'centres and intrinsics. Compare local stability and both material baselines only after lock. '
        'No proposal to override support or authorize movement.')


def compare(before,now):
    rows = now['measurement']['rows']
    if not set(rows)<=set(before['measurement']['rows']) or not 3<=len(rows)<=4:
        return None
    ids = np.asarray(rows)-4
    return eye.motion(*(run.history.rays.points(v)[ids] for v in (before,now)))


def observe(g,n,slots,pixels):
    p = DATA/g
    files = read(p/'lock.json')
    d = read(evidence(p/n,files,'run.json'))
    if not slots:
        check(not pixels and END not in d,'wrong early refusal')
        return {}
    seen = {k:d['cycles']['2']['hold'][k]['reply']['current'] for k in (END,POST,PARK)}
    for k,t in slots.items():
        event = d['cycles']['3']['hold'][k]
        check(d[k]['steps']==t,'wrong tick')
        seen[k] = event['history_check']['result']['current'] if g==run.ID else event['reply']['current']
    raw = {}
    for k,x in pixels.items():
        focal = d[k]['shutter']['during']
        check(x['image']==d[k]['digest'] and x['tick']==d[k]['steps'] and
              abs(focal['width']/(2.*np.tan(focal['angle']/2.))-K[0])<1.e-6 and
              [focal['width'],focal['height']]==list(2.*K[2:]+1.),'wrong focal calibration')
        rgb,z,valid = image(p/n,files,k,x['image'])
        tissue,tool = face(rgb),local.metal(rgb)
        raw[k] = []
        for v in np.asarray(x['xyz']).reshape(-1,3):
            a,b = np.rint(project(v)).astype(int)
            raw[k].append(dict(uv=[int(a),int(b)],face=bool(tissue[b,a]),metal=bool(tool[b,a]),
                               valid=bool(valid[b,a]),depth_mm=float(1000.*z[b,a]),fit_mm=float(1000.*v[2])))
    return dict(jump=compare(seen[END],seen[PARK]),repeat=compare(seen[POST],seen[PARK]),pixels=raw,
                checks={k:{j:compare(seen[j],seen[k]) for j in RETURNS} for k in slots})


def predict(cfg):
    coords = read(skin.OUT/'predictions.json')
    rows = {g:{n:observe(g,n,t,coords[n] if g==run.ID else {}) for n,t in cases.items()}
            for g,cases in cfg['slots'].items()}
    check(plan()==cfg,'changed optics')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(cfg,rows):
    check(sha(skin.OUT/'scores.json')==read(skin.OUT/'summary.json')['scores'],'changed surface')
    points = read(skin.OUT/'scores.json')
    for g,batch in rows.items():
        files = read(DATA/g/'lock.json')
        for n,r in batch.items():
            if not r:
                continue
            with np.load(evidence(DATA/g/n,files,'support.npz'),allow_pickle=False) as f:
                nodes = f['nodes']
            d = read(evidence(DATA/g/n,files,'run.json'))
            r['spans'] = {k:{j:material.spans(nodes[t-1],nodes[i-1]) for j,t in
                [('arrival',144),(POST,d[POST]['steps']),(PARK,d[PARK]['steps'])]}
                for k,i in cfg['slots'][g][n].items()}
            for k,items in r['pixels'].items():
                for a,b in zip(items,points[n][k]['hits'],strict=True):
                    a['skin_mm'] = b['skin_mm']
    return rows


def summarize(rows,slots):
    check(list(rows)==list(slots),'incomplete comparison')
    groups = dict(ordinary=[],post=[],advanced=[],stopped=[])
    stats = {}
    pixels = []
    for g,b in rows.items():
        check(list(b)==list(SLOTS),'dropped slot')
        seq = [v for v in b.values() if v]
        def count(k):
            valid = [r[k] for r in seq if r[k]]
            return dict(n=len(seq),available=len(valid),stable=sum(y['stable'] for y in valid),
                        every=sum(y['every'] for y in valid))
        stats[g] = dict(jump=count('jump'),repeat=count('repeat'))
        for n,r in b.items():
            check(list(r.get('checks',{}))==list(slots[g][n]),'missing observation')
            if not r:
                continue
            pixels.extend(a for frame in r['pixels'].values() for a in frame)
            for k,v in r['checks'].items():
                if g==run.ID:
                    name = 'stopped' if k==list(r['checks'])[-1] else 'advanced'
                else:
                    name = 'post' if k in AFTER else 'ordinary'
                check(list(v)==list(RETURNS),'missing return')
                checks = [r['repeat'],*v.values()]
                ok = all(checks)
                adverse = any(a['action']!='in_band' for y in r['spans'][k].values() for a in y.values())
                groups[name].append(dict(available=ok,stable=ok and all(q['stable'] for q in checks),
                     every=ok and all(q['every'] for q in checks),adverse=adverse))
    totals = {}
    for k,v in groups.items():
        totals[k] = dict(n=len(v),**{j:sum(x[j] for x in v) for j in ('available','stable','every','adverse')},
            adverse_stable=sum(x['stable'] and x['adverse'] for x in v),
            adverse_every=sum(x['every'] and x['adverse'] for x in v))
    check(len(pixels)==66,'incomplete centre audit')
    summary = dict(n=len(pixels),valid_face=sum(p['face'] and not p['metal'] and p['valid'] for p in pixels),
        **{j:float(np.median([abs(p['depth_mm']-p[j]) for p in pixels])) for j in ('fit_mm','skin_mm')})
    return dict(epochs=stats,groups=totals,pixels=summary,authority=False,qualification=False,
                independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and
          read(OUT/'start.json')==cfg and not (OUT/'scores.json').exists(),'unsealed or repeated')
    rows = grade(cfg,read(OUT/'predictions.json'))
    s = summarize(rows,cfg['slots'])
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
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
