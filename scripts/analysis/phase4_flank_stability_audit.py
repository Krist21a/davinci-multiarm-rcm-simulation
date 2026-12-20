"""Fixed-ray side surface measurements across occluded and unobstructed unmarked returns."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_fourth_return_transfer as parent
import phase4_flank_stability as eye
import phase4_bank_extension_audit as bank
from phase4_fourth_return_transfer import (run,dual,POST,PARK,NEXT,evidence,SLOTS,ROOT,HOME,DATA,read,sha,
                                          emit,check,lock,material,image,optics)

ID = 'phase4_flank_stability_v1'
OUT = DATA/ID
PARENT = '0730730ff208f40b96d5e0850772ccb70a486091b4932a82ce4df23562a79e78'
BANK = 'bd5ffb4dbcbccfdd828556f3c53bfdf75d30654403977ad8941911a798afffb2'
RAW = {'phase4_visual_resume_v16':'293d23bdd418691822045e41b5ee1e09b38b07bb785d09696b6412b30cfe3fa0',
       'phase4_third_fixture_v3':'18ca62f2a4859d23f1d261a884f3e2abdbb4ba44ca55ec9c0052877b974b4fdc',
       'phase4_third_crossover_v1':'d1971d9ec3eddbd0103413705c9bab578ff2b88bdc5e85dde34e9c7c6bb8ab5d',
       'phase4_return_feedback_v1':'a7044aafbf5be75c1ff13b49729a71e490d957f556b0faada761decab8195b97',
       'phase4_return_feedback_v2':'8626de5e2f014d9bed3380ab036d3b83420e208fc37d2aa8ce20994da331e141',
       run.ID:parent.RAW}
ORDINARY,NO_WIDE,*PAIRED,CANDIDATE = RAW
TAGS = dual.session.bridge.chain.tags(3)
PROBES = (NO_WIDE,*PAIRED)


def schedule():
    slots = {}
    for g in RAW:
        if g==ORDINARY:
            times = dict(zip(TAGS,(478,479,494,495,498,513,566,567),strict=True))
        elif g==CANDIDATE:
            times = {NEXT:603}
        else:
            times = {'third_fixture_middle':469} if 'feedback' in g else {}
            times['third_fixture'] = 475
        slots[g] = {n:times if g!=CANDIDATE or n in SLOTS[2:] else {} for n in SLOTS}
    return slots


def plan():
    for module,pin in ((parent,PARENT),(bank,BANK)):
        p = module.OUT
        r = read(p/'summary.json')
        check(sha(p/'summary.json')==pin==sha(HOME/module.ID/'summary.json')
              and r['lock']==sha(p/'lock.json') and read(p/'lock.json')==lock(p)
              and r['scores']==sha(p/'scores.json')==sha(HOME/module.ID/'scores.json'),'changed source')
    for g,pin in RAW.items():
        check(sha(DATA/g/'lock.json')==pin==sha(HOME/g/'lock.json'),'different cohort')
    files = [Path(__file__),*(Path(x.__file__) for x in (parent,eye,eye.local,bank,dual,material,
             optics,optics.peak,run.local,run.local.witness,run.local.signed))]
    return dict(id=ID,parent=PARENT,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        raw=RAW,slots=schedule(),authority=False,qualification=False,independent_trials=0,
        design='Two pre-cut references. Keep all native rays in both eroded front masks in the same '
        'nominal cell, between three and seven transverse pitches on each side and rows four to seven. '
        'At least twelve independent pixels per cell. Three shared rows with an inner and outer cell '
        'in each side required in both comparisons. Any tile with median axial or normal shift over '
        '0.12 mm or MAD over 0.15 mm vetoes. Score both components, together and with synchronous '
        'wide shaft stationarity. Keep all unpaired cases as optically incomplete. Include changed '
        'topology as an excluded control. Only screen transfer before any cut after confirmed return. '
        'For both target observations require the original pooled local checks, agreement with both '
        'returns and original signed wide constraints. Reject screen on any false joint acceptance. '
        'No certainty from stable depth alone or hidden right material. No motion or revised thresholds.')


def witness(g,n,k,d,a):
    if g in PAIRED:
        obs = read(bank.OUT/'predictions.json')[g][n][k]['observation']
        check(obs['ids']==[d[t]['digest'] for j in (PARK,k) for t in (j,bank.WIDE[j])],'unpaired reference')
        return dict(stationary=optics.peak.screen(obs['wide'],np.array(a['u']))['bracket'])
    if g!=CANDIDATE:
        return None
    p = read(parent.OUT/'predictions.json')[n]
    wide = p['wide']
    history = run.local.signed.reconstruct(d)
    run.local.confirmed(d)
    check(p['missing'] and p['local']['images'][-1]==d[k]['digest'] and
          wide['view']['images'][-2:]==[d[k]['digest'],d['dual_'+k]['digest']] and
          all(v['images']==[d[t]['digest'],d[k]['digest']] for t,v in p['checks'].items()),
          'changed occlusion inputs')
    value = wide['view']
    quiet = value['uncertainty']['labels']['combined']=='quiet' or run.local.witness.recheck(history,value)
    return dict(stationary=bool(wide['movement']['bracket'] and all(x['stationary']['bracket']
                for x in p['checks'].values())),local=bool(p['local']['accepted'] and
                all(v['accepted'] for v in p['checks'].values())),wide=quiet)


def observe(g,n,seq):
    folder = DATA/g/n
    files = read(folder.parent/'lock.json')
    d = read(evidence(folder,files,'run.json'))
    if not seq:
        check(NEXT not in d and POST not in d,'missing target')
        return {}
    a = d['observations']['arrival']['call']['result']
    check(a['digest']==d['observations']['arrival']['digest'] and a['bound'] and a['observed']
          and d[POST]['steps']+1==d[PARK]['steps']==(588 if g==CANDIDATE else 463),'unbound return')
    def frame(k):
        return image(folder,files,k,d[k]['digest'])
    refs = [frame(j) for j in (POST,PARK)]
    rows = {}
    for k,t in seq.items():
        rec = eye.observe(refs,frame(k),a)
        check(d[k]['steps']==t and rec['images']==[d[j]['digest'] for j in (POST,PARK,k)],'unbound image')
        rows[k] = dict(rec,witness=witness(g,n,k,d,a))
    return rows


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    rows = {}
    for g,cohort in cfg['slots'].items():
        rows[g] = {n:observe(g,n,s) for n,s in cohort.items()}
        print('read',g,flush=True)
    check(plan()==cfg,'changed optical inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,seq):
    if not seq:
        return seq
    p = DATA/g
    files = read(p/'lock.json')
    d = read(evidence(p/n,files,'run.json'))
    park = d[PARK]['steps']-1
    with np.load(evidence(p/n,files,'support.npz'),allow_pickle=False) as z:
        nodes = z['nodes']
    for k,x in seq.items():
        t = d[k]['steps']-1
        x.update(tick=t+1,relative=material.spans(nodes[park],nodes[t]),loaded=material.spans(nodes[143],nodes[t]),
                 history=sha256(nodes[[143,park-1,park,t]].tobytes()).hexdigest())
    return seq


def summarize(data):
    slots = schedule()
    check(list(data)==list(slots),'missing cohort')
    groups = {k:[] for k in ('ordinary','after_cut','challenge','paired_challenge','candidate')}
    for g,batch in data.items():
        check(list(batch)==list(slots[g]),'missing trial')
        for n,seq in batch.items():
            check(list(seq)==list(slots[g][n]),'missing exposure')
            for k,x in seq.items():
                w = x['witness']
                tests = x['comparisons']
                check(x['tick']==slots[g][n][k] and not x['authority'] and len(tests)==2 and
                      len(set(x['images']))==3 and (w is None)==(g in (NO_WIDE,ORDINARY)) and
                      list(x['loaded'])==list(x['relative'])==list(material.STATIONS) and
                      all(s['verdict']==eye.evaluate(s['tiles']) for s in tests),'changed input')
                common = sorted(set.intersection(*(set(x['verdict']['common']) for x in tests)))
                votes = {j:len(common)>=3 and all(t['verdict']['tests'][j] for t in tests) for j in eye.LEVELS}
                check(x['common']==common and x['stable']==all(votes.values()),'wrong shared measurement')
                votes.update(both=x['stable'],stationary=bool(w and w['stationary']),
                             joint=bool(x['stable'] and w and all(w.values())))
                labels = [gkey for gkey,ok in [('ordinary',g==ORDINARY and k in TAGS[:6]),
                          ('after_cut',g==ORDINARY and k in TAGS[6:]),('challenge',g in PROBES),
                          ('paired_challenge',g in PAIRED),('candidate',g==CANDIDATE)] if ok]
                for label in labels:
                    groups[label].append((x,votes))
    report = {}
    for k,group in groups.items():
        bad = lambda x,f:any(z['action']!='in_band' for z in x[f].values())
        metrics = {}
        for v in (*eye.LEVELS,'both','stationary','joint'):
            selected = [x for x,tests in group if tests[v]]
            metrics[v] = dict(positive=len(selected),false_loaded=sum(bad(x,'loaded') for x in selected),
                               false_relative=sum(bad(x,'relative') for x in selected))
        report[k] = dict(n=len(group),coverage=sum(len(x['common'])>=3 for x,v in group),
            images=len({tuple(x['images']) for x,v in group}),histories=len({x['history'] for x,v in group}),
            adverse=sum(bad(x,'loaded') for x,v in group),metrics=metrics)
    ok = (report['candidate']['metrics']['joint']['positive']==2 and all(
          report[g]['metrics']['joint']['false_loaded']==report[g]['metrics']['joint']['false_relative']==0
          for g in ('candidate','paired_challenge')))
    return dict(groups=report,screen=ok,authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unverified observations')
    rows = {g:{n:grade(g,n,v) for n,v in group.items()}
            for g,group in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    check(plan()==cfg and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(cfg,sys.argv[2])
