"""Replay the closed-stage HD check on both real refusals and withheld challenge pictures.

This offline experiment can recommend a stationary reinspection. No input to a controller.
"""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_return_memory_audit as memory
import phase4_stage_support_audit as support
import phase4_support_refusal as diagnostic
import phase4_occluded_support as detector
from phase4_return_memory_audit import DATA,HOME,ROOT,sha,read,check,emit,lock,dual,SLOTS,LARGE
from phase4_stage_support_audit import exp,stationary,HD,WIDE,TICKS

ID = 'phase4_stage_conflict_v1'
OUT = DATA/ID
GROUP = exp.ID
PINS = {support.ID:'bc35a628c0a06c04d687ff43fa11fd8b30691fc6dfacb507fe4b6588ad0c86bd',
        memory.ID:'e035240f7b12fe10068e276544f28804ce232334b52f62999f28e48ad2699d1c',
        GROUP+'/fixture':support.PRIOR[GROUP+'/fixture'],LARGE+'/dual':memory.PINS[LARGE+'/dual']}


def plan():
    for k,pin in PINS.items():
        p = HOME/k
        report = read(p/'summary.json')
        root = DATA/k
        if k==memory.ID:
            root = root/'paired'
        check(sha(p/'summary.json')==pin and report['lock']==sha(root/'lock.json')
              and read(root/'lock.json')==lock(root)
              and sha(root/'start.json')==sha(p/('start.json' if k!=memory.ID else 'paired/start.json')),
              'different visual input')
    check(sha(memory.OUT/'lock.json')==read(HOME/memory.ID/'summary.json')['history_pin']
          and read(memory.OUT/'lock.json')==lock(memory.OUT)
          and all(sha(DATA/g/'lock.json')==read(HOME/g/h/'start.json')['physical']
                  for g,h in ((GROUP,'fixture'),(LARGE,'dual')))
          and read(exp.SPEC)['radii']==read(memory.LENS)['radii'],'different input or interval')
    modules = (support,stationary,stationary.eye,memory,diagnostic,detector,exp.adjacent,exp.wall,exp.wall.single)
    files = [Path(__file__),exp.wall.single.WORKER,*(Path(m.__file__) for m in modules)]
    return dict(id=ID,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        sources=PINS,radii=read(exp.SPEC)['radii'],authority=False,qualification=False,
        design='Retrospective, parent outcomes known. Require exact reconstruction of four successful '
        'closed stage checks and both actual large-relaxation refusals including all measurement '
        'branches. Treat the eight challenge pairs as alternative current HD images, each with its '
        'own original third-confirm reference, never a changed zero. Compare the HD verdict, '
        'same-instant local plus bilateral interval, and the additional calibrated contour history. '
        'A missing selected span with surface conflict, no veto or dispersion, and independent '
        'agreement can only mark a stationary reinspection, never a movement. Preserve hard stops. '
        'Count missing views, false reviews and repeated states. No threshold tuning or new trial.')


def propose(accepted,reason,agree):
    if any(type(x) is not bool for x in (accepted,agree)):
        raise ValueError('invalid review decision')
    return bool(not accepted and reason=='surface_conflict' and agree)


def evidence(event):
    primary = event['timing']['functional']
    x = diagnostic.describe(event)
    if 'supplement' in event:
        previous = diagnostic.branch(event['supplement']['spans']['previous']['measurement'])
        if previous['action'] not in ('missing','in_band'):
            x['cause'] = 'previous_alarm'
        x['previous'] = previous
    return dict(x,accepted=primary,ids=event['ids'])


def repeat(ask,group,n,files):
    folder = DATA/group/n
    d = read(dual.evidence(folder,files,'run.json'))
    def image(tag):
        item = d['observations'][tag] if tag=='arrival' else d[tag]
        return dual.image(folder,files,tag,item['digest'])
    origin,loaded = exp.adjacent.PRIMARY(ask,None,image('arrival'))
    check(loaded['reply']==d['hold']['arrival']['reply'],'different reference')
    prior = image('third_confirm')
    prev = detector.source.select(prior[:2],detector.source.axes(detector.CHOICE))
    result = []
    for tag in (HD if group==GROUP else HD[:1]):
        _,_,event = detector.read(ask,origin,prev,image(tag),True)
        if tag==HD[0]:
            old = d['cycles']['2']['hold'][tag]
            ignore = ('timing','original','prior_timing')
            def branches(v):
                return {k:q for k,q in v.items() if k not in ignore}
            check(branches(old)==branches(event) and old['timing']['functional']==event['timing']['functional']
                  and old['timing']['functional']==(group==GROUP),'unreproduced actual refusal or support')
        wide = WIDE[HD.index(tag)] if group==GROUP else 'dual_'+tag
        check(d[tag]['stamp']==d[wide]['stamp'] and d[tag]['steps']==d[wide]['steps']
              and d['third_confirm']['steps']<d[tag]['steps'],'unsynchronized image')
        result.append(dict(evidence(event),tick=d[tag]['steps'],tag=tag,hd=d[tag]['digest'],
            wide=d[wide]['digest'],prior=d['third_confirm']['digest'],historical=tag==HD[0]))
    return result


def assess(row,view,local,outline,history,radii):
    ids = view['images']
    check(not row['authority'] and not view['authority'] and view['missing']==4
          and len(ids)==len(set(ids))==5 and ids[3:]==[row['hd'],row['wide']]
          and row['prior'] not in ids and type(outline) is bool and type(history) is bool
          and (not history or outline),'unbound or stale review')
    v = stationary.assess(view['measurements'],local,radii)
    now = v['consistent']['joint']
    tests = dict(local=v['consistent']['local'],interval=now,outline=now and outline,
                 history=now and history)
    return dict(row,tests=tests,negatives=v['negative_controls'],
        recheck={k:propose(row['accepted'],row['cause'],x) for k,x in tests.items()})


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    motion = read(support.OUT/'predictions.json')['rows'][GROUP]
    active = read(memory.OUT/'predictions.json')['series'][LARGE]
    views = read(exp.REPORT/'predictions.json')
    prior = read(DATA/LARGE/'dual/predictions.json')
    hd = exp.hd
    rows = {}
    with (exp.wall.development(),patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        for g,names in ((GROUP,SLOTS),(LARGE,SLOTS[2:])):
            records = rows[g] = {}
            files = read(DATA/g/'lock.json')
            for n in names:
                seq = records[n] = repeat(ask,g,n,files)
                if g==GROUP:
                    for i,(r,v) in enumerate(zip(seq[1:],motion[n],strict=True),1):
                        check(v['tick']==r['tick']==TICKS[i] and v['wide'][1]==r['wide']
                              and v['hd'][1]==r['hd'],'unpaired challenge')
                        view = views[n]['frames'][r['tag']]['view']
                        prefix = [x['sides'] for x in motion[n][:i]]
                        z = memory.eye.observe(prefix,v['local'],view['uncertainty']['labels']['combined'])
                        check(z['tests']['current']==v['tests']['combined'],'different contour')
                        seq[i] = assess(r,view,v['local'],z['tests']['current'],z['tests']['outward'],cfg['radii'])
                        check(seq[i]['tests']['outline']==v['tests']['conservative'],'different interval')
                else:
                    v = active[n][-1]
                    view = prior[n][HD[0]]['view']
                    check(v['images']==view['images'] and v['tick']==seq[0]['tick']==515,'different stop')
                    seq[0] = assess(seq[0],view,v['local'],v['tests']['current'],
                                    v['tests']['outward'],cfg['radii'])
    check(cfg==plan(),'changed evidence')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--predict',action='store_true',required=True)
    parser.parse_args()
    predict()
