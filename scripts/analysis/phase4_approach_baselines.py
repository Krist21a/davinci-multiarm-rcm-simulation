"""Retrospective test of two observation baselines around a cutter-only approach."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_stationary_resume_v1 as run
import phase4_stationary_resume_audit as audit
import phase4_stationary_rays_audit as prior
from phase4_stationary_rays_audit import (ORDINARY,RAW,eye,ROOT,HOME,DATA,read,sha,emit,check,lock,SLOTS,
                                          material,image,evidence,identities,END,POST,PARK,NEAR,CONFIRM)

ID = 'phase4_approach_baselines_v1'
OUT = DATA/ID
PRIMARY = '64a990138c75d7c85c82b4a707a600f69e8df6122c462e0765cd14bec73aa592'
OPTICAL = 'ea11ba0a842368f84b5a953fc52230108f7228fcc0431e5aaa29756ca85c4663'
SOURCE = '51d23813fb08c70e0f196f648d596a15f24f830748d5852a733fb92e1da6605e'
PARENT = 'bea9ffef7e278bd8666e7f9b62e89d3cc31cf2860875f443e96267465c5c214a'
live = run.live
STAGE,SETTLED = live.TAGS[2:]
AFTER = live.bridge.chain.tags(3)[6:]
BASES = {'return':(POST,PARK),'approach':(NEAR,CONFIRM)}


def schedule():
    return {ORDINARY:{n:{STAGE:494,SETTLED:495,AFTER[0]:566,AFTER[1]:567} for n in SLOTS},
            run.ID:{n:({STAGE:619} if n in SLOTS[2:] else {}) for n in SLOTS}}


def plan():
    p = run.OUT
    check(sha(p/'lock.json')==SOURCE and sha(p/'recovery/lock.json')==PRIMARY
          and sha(p/'dual/lock.json')==OPTICAL and read(p/'dual/lock.json')==lock(p/'dual')
          and read(p/'dual/start.json')['physical']==SOURCE and read(p/'dual/start.json')['recovery']==PRIMARY
          and read(p/'chain/lock.json')==lock(p/'chain') and
          read(p/'dual/start.json')['chain']==sha(p/'chain/lock.json') and sha(run.SPEC)==run.PIN,
          'different optical or physical evidence')
    check(sha(prior.OUT/'summary.json')==PARENT==sha(HOME/prior.ID/'summary.json') and
          read(prior.OUT/'lock.json')==lock(prior.OUT) and sha(DATA/ORDINARY/'lock.json')==RAW[ORDINARY],
          'changed reference')
    files = [Path(__file__),run.SPEC,*(Path(m.__file__) for m in (prior,eye,eye.tracking,eye.tracking.local,
             run,run.stationary,live,live.previous,live.fixed,live.optics,live.optics.peak,
             live.envelope,live.envelope.surface,live.envelope.rim,audit,material))]
    return dict(id=ID,primary=PRIMARY,physical=SOURCE,optical=OPTICAL,parent=PARENT,slots=schedule(),
                authority=False,qualification=False,independent_trials=0,
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='Passive only. Keep the old boundary test in full. Compare the same threshold '
                'and estimator against the nearer confirmed pair before cutter-only motion. No change '
                'to the observed width or pixel gates. Re-measure every ray separately from each near '
                'anchor using only current depth and compare to loading, arrival, both returns and both '
                'near observations. Require identical rows, distinct sites, mutual match, stationary '
                'wide shafts versus all four references, retained recovery verification, no post-cut '
                'edge acceptances with the shorter baseline and no adverse approvals on the two '
                'candidates. Include all ordinary stage and settled controls and both early stops. '
                'Do not treat a passed retrospective screen as authorization for movement.')


def observe(g,n,slots,paired):
    folder = DATA/g/n
    files = read(folder.parent/'lock.json')
    d = read(evidence(folder,files,'run.json'))
    if not slots:
        check(NEAR not in d and STAGE not in d,'unexpected advancement')
        return {}
    a = d['observations']['arrival']['call']['result']
    def frame(k):
        return image(folder,files,k,d[k]['digest'])
    frames = {k:frame(k) for k in (POST,PARK,NEAR,CONFIRM)}
    held = d['cycles']['3']['hold']
    third = d['cycles']['2']['hold']
    refs = {'arrival':d['hold']['arrival']['reply'],**{k:third[k]['reply']['current'] for k in (END,POST,PARK)},
            **{k:held[k]['reply']['current'] for k in (NEAR,CONFIRM)}}
    check(d[NEAR]['steps']+1==d[CONFIRM]['steps']==slots[STAGE]-15 and d[NEAR]['q']==d[CONFIRM]['q']
          and d[CONFIRM]['q']!=d[STAGE]['q'] and all(d[k]['consumed'] for k in frames)
          and a['bound'] and a['observed'],'different cutter approach')
    rows = {}
    for k,t in slots.items():
        curr = frames[k] = frame(k)
        check(d[k]['steps']==t and identities(curr)==(d[k]['digest'],held[k]['ids'][1]),'unbound observation')
        levels = {}
        for name,keys in BASES.items():
            sources = [frames[j] for j in keys]
            bound = live.envelope.observe(sources,curr,a)
            normal = live.envelope.surface.observe(sources,curr,a)
            ok = live.envelope.verify(bound,normal)
            check(bound['images']==[d[j]['digest'] for j in (*keys,k)],'unexpected source')
            levels[name] = dict(bound=bound,normal=normal,stable=ok)
        candidates = {}
        agree = False
        if k not in AFTER:
            event = held[k]
            for j in (NEAR,CONFIRM):
                first = {x:y for x,y in refs.items() if x!=j}
                first[j] = refs[j]
                test = eye.observe(frames[j],curr,first,event['supplement']['direct'])
                check(test['images']==[d[j]['digest'],d[k]['digest']],'changed ray reference')
                candidates[j] = test
            x,y = candidates.values()
            agree = bool(x['accepted'] and y['accepted'] and x['rows']==y['rows'] and
                         live.optics.agreement.agreed(eye.points(x['current']),eye.points(y['current']),x['rows']))
        wide = None
        if g==run.ID:
            live.previous.confirmed(d)
            live.signed.verified(d)
            check(k==STAGE and not d[k]['consumed'] and live.prior.missing(held[k])
                  and list(d['rim_evidence'])==[NEAR,CONFIRM] and all(paired[j]['rim_pair']['accepted']
                      for j in (NEAR,CONFIRM)) and levels['return']['bound']==paired[k]['rim_check']['rim']
                  and levels['return']['normal']==paired[k]['rim_check']['normal'],'unmatched primary')
            last = d['dual_evidence'][d['recovery']['observed'][-1]]['wide']
            names = ('second_park','split_wide_0',last,*('dual_'+j for j in (POST,PARK,NEAR,CONFIRM,k)))
            frames.update({j:frame(j) for j in names})
            loaded = image(folder,files,'arrival',a['digest'])
            pair = live.fixed.measure_pair(d,frames,loaded,k,read(run.SPEC)['return_models'])
            tests = {j:live.optics.peak.observe(frames['dual_'+j],frames['dual_'+k],np.array(a['u']))
                     for j in (POST,PARK,NEAR,CONFIRM)}
            check(audit.base.content(pair['view'])==audit.base.content(paired[k]['view']) and all(
                  r['images']==[d['dual_'+j]['digest'],d['dual_'+k]['digest']] for j,r in tests.items()),
                  'unbound wide comparison')
            record = dict(pair=pair,stationary={j:tests[j] for j in (POST,PARK)},authority=False)
            ok = live.decision(record,live.signed.reconstruct(d)) and all(r['bracket'] for r in tests.values())
            wide = dict(accepted=bool(ok),pair=pair,tests=tests)
        rows[k] = dict(levels=levels,candidates=candidates,agree=agree,wide=wide,tick=t,
                       qualified=False,authority=False)
    return rows


def predict(cfg):
    paired = read(run.OUT/'dual/predictions.json')
    rows = {}
    with run.bound(),run.trial.optics(),run.trial.route.development(),run.trial.candidate.development():
        for g,cohort in cfg['slots'].items():
            rows[g] = {n:observe(g,n,slots,paired[n]) for n,slots in cohort.items()}
    check(plan()==cfg,'changed inputs')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,seq):
    if not seq:
        return {}
    p = DATA/g
    files = read(p/'lock.json')
    d = read(evidence(p/n,files,'run.json'))
    with np.load(evidence(p/n,files,'support.npz'),allow_pickle=False) as f:
        nodes,tcp = f['nodes'],f['tcp']
    for k,r in seq.items():
        i = r['tick']-1
        ids = {'arrival':143,**{j:d[j]['steps']-1 for j in (POST,PARK,NEAR,CONFIRM)}}
        r['material'] = {j:material.spans(nodes[t],nodes[i]) for j,t in ids.items()}
        r['fixed'] = bool(np.array_equal(tcp[ids[NEAR]:i+1],np.broadcast_to(tcp[i],tcp[ids[NEAR]:i+1].shape)))
        r['history'] = sha256(nodes[[*ids.values(),i]].tobytes()).hexdigest()
    return seq


def summarize(rows):
    slots = schedule()
    check(list(rows)==list(slots),'missing cohort')
    groups = {k:[] for k in ('ordinary','after_cut','candidate')}
    for g,batch in rows.items():
        check(list(batch)==list(slots[g]),'missing attempt')
        for n,seq in batch.items():
            check(list(seq)==list(slots[g][n]),'missing comparison')
            for k,v in seq.items():
                check(v['tick']==slots[g][n][k] and list(v['levels'])==list(BASES) and not v['authority']
                      and not v['qualified'] and (v['wide'] is None)==(g==ORDINARY)
                      and all(x['stable']==live.envelope.verify(x['bound'],x['normal'])
                              for x in v['levels'].values()),'changed boundary or time')
                if k not in AFTER:
                    x,y = v['candidates'].values()
                    check(list(v['candidates'])==[NEAR,CONFIRM] and v['agree']==bool(
                        x['accepted'] and y['accepted'] and x['rows']==y['rows'] and live.optics.agreement.agreed(
                            eye.points(x['current']),eye.points(y['current']),x['rows'])),'different reconstruction')
                else:
                    check(not v['candidates'] and not v['agree'],'post-cut extension')
                groups['after_cut' if k in AFTER else 'ordinary' if g==ORDINARY else 'candidate'].append(v)
    stats = {}
    for k,records in groups.items():
        bad = lambda v:not all(audit.in_band(x) for x in v['material'].values())
        approved = [v for v in records if v['agree'] and v['levels']['approach']['stable']
                    and v['wide'] and v['wide']['accepted']]
        stats[k] = dict(n=len(records),histories=len({v['history'] for v in records}),adverse=sum(map(bad,records)),
                        fixed=sum(v['fixed'] for v in records),original=sum(v['levels']['return']['stable'] for v in records),
                        closer=sum(v['levels']['approach']['stable'] for v in records),rays=sum(v['agree'] for v in records),
                        joint=len(approved),errors=sum(map(bad,approved)))
    ok = stats['candidate']['joint']==2 and not stats['candidate']['errors'] and not stats['after_cut']['closer']
    return dict(groups=stats,screen=ok,authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unsealed prediction')
    q = run.OUT/'dual'
    check(sha(q/'summary.json')==sha(HOME/run.ID/'dual/summary.json') and
          read(q/'summary.json')['bearing_matched']==4 and read(q/'summary.json')['lock']==OPTICAL,
          'unverified matched motions')
    rows = {g:{n:grade(g,n,v) for n,v in batch.items()}
            for g,batch in read(OUT/'predictions.json').items()}
    summary = summarize(rows)
    check(plan()==cfg and read(OUT/'lock.json')==lock(OUT),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,dual=sha(q/'summary.json'),lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(cfg,sys.argv[2])
