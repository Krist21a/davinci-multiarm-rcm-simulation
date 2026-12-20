"""Passive alternate reference on the stationary fourth confirmation, with fresh depths only."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_rim_resume_v1 as run
import phase4_rim_resume_audit as audit
from phase4_rim_resume import (optics,previous,fixed,prior,END,POST,PARK,RETURNS,identities,
                               envelope,decision,signed)
from phase4_dual_confirmation_audit import ROOT,HOME,DATA,read,sha,emit,check,lock,SLOTS,material,image,evidence

ID = 'phase4_rim_pair_v1'
OUT = DATA/ID
RAW = '3b3cff390ea8aee136b47003bdabd544cf43c1fd4f23fef44a6224c395e59116'
PRIMARY = 'defa81243a3f6b8c21543940d63f95b73fd24a96233639c4a7a73f6195a0d29b'
OPTICAL = '3511ea1c6e13f21c55d1f75b23fa6f4803cc1b3939a1a8680e8c3bf30396349a'
NEAR,CONFIRM = run.live.TAGS[:2]
METHODS = ('pooled','fixed')
KEYS = ('arrival',END,POST,PARK,NEAR)


def plan():
    p = run.OUT
    check(sha(p/'lock.json')==RAW and sha(p/'recovery/lock.json')==PRIMARY and
          sha(p/'dual/lock.json')==OPTICAL and read(p/'dual/lock.json')==lock(p/'dual') and
          read(p/'dual/start.json')['physical']==RAW and read(p/'dual/start.json')['recovery']==PRIMARY
          and read(p/'chain/lock.json')==lock(p/'chain') and
          read(p/'dual/start.json')['chain']==sha(p/'chain/lock.json') and
          sha(run.SPEC)==run.PIN and read(p/'registration.json')['binding']['dual_confirmation']==read(run.SPEC),
          'unverified motion or optical inputs')
    modules = (run,run.live,audit,previous,fixed,prior,optics,optics.eye,optics.eye.jaw,optics.agreement,
               optics.peak,optics.support,optics.support.primary,envelope,material)
    files = (Path(__file__),run.SPEC,*(Path(m.__file__) for m in modules))
    return dict(id=ID,slots=list(SLOTS),physical=RAW,primary=PRIMARY,wide=OPTICAL,authority=False,
                qualification=False,independent_trials=0,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='Retrospective diagnosis of the only two fourth confirmations. Retain both earlier '
                'stops. Preserve the original and loaded-reference failures. Require an approved near '
                'view at the identical joint state, freshly confirmed surface and both stationary '
                'wide checks. Compare two hypotheses: pooled transport from that view or zero '
                'tangential transport. Re-intersect all normals in both directions using new depths. '
                'No changing the reader grid, row count, guards or spread limits. Compare each '
                'reconstruction to all five baselines. Require both reconstructions and mutual '
                'agreement at each target, with no loaded or post-return material violations before '
                'considering a separate perturbation test. This sample never grants motion.')


def zero(near,current,ref,direct,rows,normal):
    """Zero tangent motion still requires a unique forward and reverse surface intersection."""
    stations = []
    for r in rows:
        i = r-4
        a,b = optics.points(ref)[i]
        before = optics.length(a,b)
        match = optics.eye.align(near,current,a,np.zeros(3),normal)
        mm = None
        if match['accepted']:
            size = optics.length(np.array(match['forward']['xyz']),optics.points(direct)[i,1])
            if before is not None and size is not None:
                mm = [before-size]
        stations.append(dict(row=r,match=match,mm=mm))
    summary = optics.eye.reduce_rows(stations)
    here = None
    if summary['normal']:
        here = optics.combine([(near,ref)],direct,stations)[0]
    return dict(stations=stations,summary=summary,current=here,accepted=bool(here),authority=False)


def verify(observation,refs,rows):
    here = observation['current']
    if here is None:
        return dict(agreed={},widths={},accepted=False)
    points = optics.points(here)
    widths = {k:optics.support.primary.span(ref,here) for k,ref in refs.items()}
    agreed = {k:optics.agreement.agreed(optics.points(refs[k]),points,rows) for k in (POST,PARK,NEAR)}
    visible = optics.support.source.sensor.visibility.inspect(here)['good']
    aligned = all(a is not None and b is not None and np.linalg.norm(np.array(a)-b)<=1.
                  for ref in refs.values() for r in rows for a,b in [(ref['points'][r-4],here['points'][r-4])])
    ok = bool(observation['accepted'] and visible and aligned and all(agreed.values()) and
              all(t['action']=='in_band' and t['rows']==rows for t in widths.values()))
    return dict(agreed=agreed,widths=widths,visible=visible,aligned=aligned,accepted=ok)


def collision(local):
    rows = []
    for r in local['stations']:
        hit = r['match']['forward']
        result = dict(row=r['row'],hit=bool(hit),accepted=r['match']['accepted'])
        if hit:
            x = np.asarray(hit['xyz'])
            result.update(native=optics.eye.project(x).tolist(),reader=optics.ray(x).tolist())
        rows.append(result)
    return rows


def measure(n,files,sequence,paired):
    folder = run.OUT/n
    d = read(evidence(folder,files,'run.json'))
    if CONFIRM not in d:
        check(NEAR not in d and not d.get('rim_evidence'),'unreported earlier approach')
        return dict(reached=False)
    previous.confirmed(d)
    signed.verified(d)
    source = sequence['cycles']['2']['hold']
    fourth = sequence['cycles']['3']['hold']
    near,old = (fourth[k] for k in (NEAR,CONFIRM))
    log = d['rim_evidence']
    check(list(log)==[NEAR] and log[NEAR]['accepted'] and paired[NEAR]['rim_pair']['accepted']
          and near['timing']['functional'] and near['rim_check']['accepted'] and not old['timing']['functional']
          and d[NEAR]['consumed'] and not d[CONFIRM]['consumed'] and prior.missing(old)
          and d[NEAR]['q']==d[CONFIRM]['q'] and d[NEAR]['jaws']==d[CONFIRM]['jaws']
          and d[NEAR]['steps']+1==d[CONFIRM]['steps']==604 and abs(d[CONFIRM]['stamp']-d[NEAR]['stamp']-.05)<1.e-7
          and all(paired[k]['rim_check']==fourth[k]['rim_check']==d['cycles']['3']['hold'][k]['rim_check']
                  for k in (NEAR,CONFIRM)),'different stationary observations')
    a = d['observations']['arrival']['call']['result']
    last = d['dual_evidence'][d['recovery']['observed'][-1]]['wide']
    keys = (END,POST,PARK,NEAR,CONFIRM,'second_park','split_wide_0',last,
            *('dual_'+j for j in (POST,PARK,NEAR,CONFIRM)))
    frames = {k:image(folder,files,k,d[k]['digest']) for k in keys}
    loaded = image(folder,files,'arrival',a['digest'])
    check(identities(loaded)==(a['digest'],old['ids'][0]) and all(
          identities(frames[k])==(d[k]['digest'],fourth[k]['ids'][1]) for k in (NEAR,CONFIRM)),
          'unmatched reader identities')
    refs = {'arrival':old['initial_reply'],**{k:source[k]['reply']['current'] for k in (END,POST,PARK)},
            NEAR:near['reply']['current']}
    u,v = np.asarray(a['u']),np.asarray(a['v'])
    direct = old['supplement']['direct']
    rows = refs[NEAR]['measurement']['rows']
    early = frames[NEAR]
    now = frames[CONFIRM]
    pooled = optics.observe([(early,refs[NEAR]),(frames[END],refs[END])],now,direct,u,v)
    check(pooled['images']==[d[k]['digest'] for k in (NEAR,END,CONFIRM)] and pooled['rows']==rows,
          'changed approach references')
    static = zero(early,now,refs[NEAR],direct,rows,np.cross(u,v))
    methods = {k:dict(result=test,checks=verify(test,refs,rows))
               for k,test in zip(METHODS,(pooled,static),strict=True)}
    agree = bool(all(t['current'] for t in (pooled,static)) and
                 optics.agreement.agreed(*(optics.points(t['current']) for t in (pooled,static)),rows))
    models = read(run.SPEC)['return_models']
    pair = fixed.measure_pair(d,frames,loaded,CONFIRM,models)
    motion = {k:optics.peak.observe(frames['dual_'+k],frames['dual_'+CONFIRM],u)
              for k in (POST,PARK,NEAR)}
    check(audit.base.content(pair['view'])==audit.base.content(paired[CONFIRM]['view']) and all(
          t['images']==[d['dual_'+k]['digest'],d['dual_'+CONFIRM]['digest']] for k,t in motion.items()),
          'different simultaneous observations')
    record = dict(pair=pair,stationary={k:motion[k] for k in RETURNS},authority=False)
    wide = decision(record,signed.reconstruct(d)) and motion[NEAR]['bracket']
    proof = old['rim_check']
    stable = envelope.verify(proof['rim'],proof['normal'])
    ok = bool(agree and wide and stable and all(m['checks']['accepted'] for m in methods.values()))
    return dict(reached=True,rows=rows,images=pooled['images'],methods=methods,agreed=agree,wide=wide,
                surface=stable,accepted=ok,original={k:collision(fourth[k]['rim_check']['local'])
                for k in (NEAR,CONFIRM)},motion=motion,pair=pair,authority=False)

def predict(cfg):
    files = read(run.OUT/'lock.json')
    seq = read(run.OUT/'chain/predictions.json')
    paired = read(run.OUT/'dual/predictions.json')
    check(list(seq)==list(paired)==list(SLOTS),'different replay population')
    with run.bound(),run.trial.optics(),run.trial.route.development(),run.trial.candidate.development():
        rows = {n:measure(n,files,seq[n],paired[n]) for n in SLOTS}
    check(plan()==cfg,'different inputs')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing control')
    states = set()
    reached = passed = wrong = 0
    modes = {k:0 for k in METHODS}
    for n,r in rows.items():
        if not r['reached']:
            check(r==dict(reached=False) and n in SLOTS[:2],'omitted approach')
            continue
        reached += 1
        states.add(r['geometry'])
        ok = r['surface'] and r['wide'] and r['agreed']
        check(n in SLOTS[2:] and list(r['methods'])==list(METHODS) and len(set(r['images']))==3
              and list(r['actual'])==['arrival',POST,PARK,NEAR] and len(r['rows'])>=3
              and not r['authority'],'unverified comparison')
        for k,item in r['methods'].items():
            approved = item['checks']['accepted']
            if approved:
                check(item['result']['accepted'] and item['result']['summary']['distinct'] and
                      item['checks']['visible'] and item['checks']['aligned'] and
                      list(item['checks']['widths'])==list(KEYS) and all(item['checks']['agreed'].values())
                      and all(v['rows']==r['rows'] and v['action']=='in_band'
                              for v in item['checks']['widths'].values()),'incomplete agreement')
            modes[k] += int(approved)
            ok = ok and approved
        check(r['accepted']==ok,'invalid combined result')
        passed += int(ok)
        wrong += int(ok and not all(audit.in_band(t) for t in r['actual'].values()))
    return dict(reached=reached,histories=len(states),modes=modes,passed=passed,errors=wrong,
                screen=bool(reached==passed==2 and wrong==0),authority=False,qualification=False,
                independent_trials=0)


def score(cfg,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unsealed prediction')
    ref = run.OUT/'dual'
    report = read(ref/'summary.json')
    check(sha(ref/'summary.json')==sha(HOME/run.ID/'dual/summary.json') and
          report['scores']==sha(ref/'scores.json') and report['lock']==OPTICAL and
          report['rim_matched']==4 and report['rim_verified']==2 and not report['rim_errors'],
          'unverified independent replay')
    official = read(ref/'scores.json')
    rows = read(OUT/'predictions.json')
    files = read(run.OUT/'lock.json')
    for n,item in rows.items():
        result = official[n]
        if not item['reached']:
            check(result['closures']==2 and not result['rim'],'wrong early stop')
            continue
        row = result['rows'][-1]
        with np.load(evidence(run.OUT/n,files,'support.npz'),allow_pickle=False) as f:
            nodes = f['nodes']
        actual = {k:material.spans(nodes[t-1],nodes[-1]) for k,t in
                  zip(('arrival',POST,PARK,NEAR),(144,587,588,603),strict=True)}
        check(len(nodes)==result['steps']==row['tick']==604 and row['tag']==CONFIRM and
              row['loaded']==actual['arrival'] and result['closures']==3 and row['local']=='missing'
              and item['images'][-1]==row['images'][0],'different fourth confirmation')
        item.update(actual=actual,geometry=row['geometry'])
    summary = summarize(rows)
    check(plan()==cfg and read(OUT/'lock.json')==lock(OUT),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json'),dual=sha(ref/'summary.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(cfg,sys.argv[2])
