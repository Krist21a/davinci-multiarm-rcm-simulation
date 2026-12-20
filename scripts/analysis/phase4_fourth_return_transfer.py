"""Passive transfer test at the first fourth-stroke image. Never produce actuator commands."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_pooled_resume_v2 as run
import phase4_pooled_return_audit as previous
from phase4_pooled_resume_audit import dual,base,POST,PARK,END,evidence
from phase4_dual_confirmation_audit import ROOT,HOME,DATA,read,sha,emit,check,lock,SLOTS,material,image
from phase4_pooled_identity import identities,measure_pair,prior,optics

ID = 'phase4_fourth_return_transfer_v1'
OUT = DATA/ID
RAW = 'b2f07f6d2f6c7c10b392cd7bd117c9831089fcc2b78c8707a18dd746c8991c59'
VISION = 'cc6cf7007b7938b662aa206af888fbe1a1a59efeb3609845996028bce91d0184'
PARENT = 'dde95c342efae3562164ce0c2f20cd9889006d07faa1a1bc695c50eb7772b2e7'
NEXT = 'fourth_near'


def plan():
    p = run.OUT
    q = p/'recovery'
    check(sha(p/'lock.json')==RAW and sha(q/'lock.json')==VISION and lock(q)==read(q/'lock.json')
          and read(q/'start.json')['physical']==RAW and read(q/'start.json')['chain']==sha(p/'chain/lock.json')
          and lock(p/'chain')==read(p/'chain/lock.json') and sha(run.SPEC)==run.PIN and
          read(p/'registration.json')['binding']['dual_confirmation']==read(run.SPEC),
          'different physical or optical history')
    check(sha(previous.OUT/'summary.json')==PARENT==sha(HOME/previous.ID/'summary.json')
          and read(previous.OUT/'lock.json')==lock(previous.OUT) and
          sha(previous.OUT/'lock.json')==read(previous.OUT/'summary.json')['lock'],'unverified development screen')
    modules = (run,run.local,run.fixed,prior,optics,optics.eye,optics.agreement,optics.peak,optics.bank,
               optics.support,optics.support.primary,material,dual)
    files = (Path(__file__),run.SPEC,*(Path(m.__file__) for m in modules))
    return dict(id=ID,physical=RAW,vision=VISION,parent=PARENT,slots=list(SLOTS),qualification=False,
                independent_trials=0,authority=False,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='No new motion. Include all four slots and explicitly retain the two early stops. '
                'At a completely missing fourth near exposure require both actual closed return confirmations. '
                'Reapply the frozen pooled local and synchronous wide estimators without fitting. Require '
                'the identical loaded and pre-cut checks, plus the same rows, in-band 3D spans and one-pixel '
                'identity against EACH post-cut frame. Independently check whether the two jaws remain '
                'stationary against BOTH co-timed wide return images. Record disagreements. Verify all '
                'three material spans only after predictions are sealed. No authority from repeated samples.')


def measure(name,files,chain):
    p = run.OUT/name
    d = read(evidence(p,files,'run.json'))
    if NEXT not in d:
        check('3' not in d['cycles'] and 'pooled_evidence' not in d,'unreported approach')
        return dict(reached=False)
    run.local.confirmed(d)
    a = d['observations']['arrival']['call']['result']
    h = chain['cycles']['2']['hold']
    event = chain['cycles']['3']['hold'][NEXT]
    original = d['cycles']['3']['hold'][NEXT]
    keys = (END,POST,PARK,NEXT)
    check(not d[NEXT]['consumed'] and prior.active.core(original)==prior.active.core(event)
          and [d[k]['steps'] for k in keys]==[534,587,588,603] and
          all(h[k]['reply']==d['cycles']['2']['hold'][k]['reply'] and h[k]['timing']['functional']
              for k in keys[:-1]),'unverified primary chain')
    if not prior.missing(event):
        return dict(reached=True,missing=False,accepted=False)
    last = d['dual_evidence'][d['recovery']['observed'][-1]]['wide']
    frames = {k:image(p,files,k,d[k]['digest']) for k in (
        *keys,'second_park','split_wide_0',last,*('dual_'+j for j in keys[1:]))}
    loaded = image(p,files,'arrival',a['digest'])
    check(identities(loaded)==(a['digest'],event['ids'][0]) and
          identities(frames[NEXT])==(d[NEXT]['digest'],event['ids'][1]),'wrong measurement frame')
    anchor = event['initial_reply']
    arrived = h[END]['reply']['current']
    direct = event['supplement']['direct']
    u,v = np.asarray(a['u']),np.asarray(a['v'])
    loc = optics.observe([(loaded,anchor),(frames[END],arrived)],frames[NEXT],direct,u,v)
    wide = measure_pair(d,frames,loaded,NEXT,read(run.SPEC)['return_models'])
    supports = {}
    for k in (POST,PARK):
        prev = h[k]['reply']['current']
        stationary = optics.peak.observe(frames['dual_'+k],frames['dual_'+NEXT],u)
        span = None
        agreed = False
        if loc['current']:
            span = optics.support.primary.span(prev,loc['current'])
            agreed = optics.agreement.agreed(optics.points(prev),optics.points(loc['current']),loc['rows'])
        accepted = bool(stationary['bracket'] and agreed and span and span['action']=='in_band'
                        and span['rows']==loc['rows'])
        supports[k] = dict(images=[d[k]['digest'],d[NEXT]['digest']],stationary=stationary,span=span,
                           agreed=agreed,accepted=accepted)
    both = all(t['accepted'] for t in supports.values())
    return dict(reached=True,missing=True,local=loc,wide=wide,checks=supports,
                visible=direct['facts']['by_column'],accepted=bool(loc['accepted'] and wide['accepted'] and both))


def predict(cfg):
    files = read(run.OUT/'lock.json')
    data = read(run.OUT/'chain/predictions.json')
    check(list(data)==list(SLOTS),'missing replay')
    with run.bound(),run.trial.optics(),run.trial.route.development(),run.trial.candidate.development():
        results = {n:measure(n,files,data[n]) for n in SLOTS}
    check(plan()==cfg,'changed optical inputs')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',results)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==list(SLOTS),'different slots')
    count = accepted = false = 0
    images,states = set(),set()
    for item in rows.values():
        if not item['reached']:
            check(item==dict(reached=False),'substitution for an earlier refusal')
            continue
        count += 1
        states.add(item['geometry'])
        images.add(tuple(item['images']))
        check(item['missing'] and list(item['checks'])==[POST,PARK] and
              item['local']['images'][-1]==item['images'][0] and item['wide']['bank']['ids'][-2:]==item['images']
              and not item['local']['authority'] and not item['wide']['authority'],'unbound evidence')
        for result in item['checks'].values():
            span = result['span']
            check(result['images'][-1]==item['images'][0] and
                  result['stationary']['images'][-1]==item['images'][1] and
                  result['accepted']==bool(result['stationary']['bracket'] and result['agreed'] and span and
                  span['action']=='in_band' and span['rows']==item['local']['rows']),'changed return comparison')
        ok = item['local']['accepted'] and item['wide']['accepted'] and all(
            x['accepted'] for x in item['checks'].values())
        check(ok==item['accepted'] and list(item['actual'])==list(material.STATIONS),'changed acceptance')
        accepted += ok
        false += int(ok and any(v['action']!='in_band' for v in item['actual'].values()))
    return dict(n=len(rows),reached=count,distinct_pairs=len(images),states=len(states),positive=accepted,
                false=false,authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unsealed prediction')
    ref = run.OUT/'dual'
    report = read(ref/'summary.json')
    check(sha(ref/'summary.json')==sha(HOME/run.ID/'dual/summary.json') and
          report['scores']==sha(ref/'scores.json') and report['lock']==sha(ref/'lock.json')
          and read(ref/'lock.json')==lock(ref) and report['return_progress'],'unverified independent replay')
    official = read(ref/'scores.json')
    rows = read(OUT/'predictions.json')
    files = read(run.OUT/'lock.json')
    for n,item in rows.items():
        result = official[n]
        if not item['reached']:
            check(result['closures']==2 and not result['pooled'],'wrong early stop')
            continue
        row = result['rows'][-1]
        with np.load(evidence(run.OUT/n,files,'support.npz'),allow_pickle=False) as z:
            nodes = z['nodes']
        actual = material.spans(nodes[143],nodes[-1])
        check(len(nodes)==result['steps']==row['tick']==603 and row['tag']==NEXT and
              row['loaded']==actual and result['closures']==3 and row['local']=='missing' and
              base.content(item['wide']['view'])==base.content(read(ref/'predictions.json')[n][NEXT]['view']),
              'different fourth approach')
        item.update(actual=actual,images=row['images'],geometry=row['geometry'])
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
