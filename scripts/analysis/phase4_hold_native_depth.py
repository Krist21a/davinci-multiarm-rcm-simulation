"""Assess native-ray depth recovery without dropping, fusing or relabelling acquired images."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_hold_dropout as previous
import phase4_occluded_support as original
import phase4_hold_alignment as grid
import phase4_inner_depth as optical
from phase4_early_wall_replay import replay,sensor
from phase4_hold_dropout import (ROOT,HOME,DATA,load_slot,chain,TRIALS,SLOTS,lock,read,sha,emit,
                                 check,width,TAGS,ROWS)
from phase4_hold_adjacent import source,CHOICE,span

ID = 'phase4_hold_native_depth_v2'
OUT = DATA/ID
PIN = 'ec0452e6094963a1e7f7c7e61be65ed639b62b7e70faddad224d4def2a5ca784'
K = np.array(grid.worker.intrinsics(CHOICE),np.float32)
AXES = source.axes(CHOICE)


def plan():
    root = HOME/previous.ID
    check(sha(root/'summary.json')==PIN and read(root/'start.json')==previous.plan()
          and sha(root/'scores.json')==read(root/'summary.json')['scores'],'changed cohort')
    modules = (optical,original,grid,grid.worker,source,previous,original.primary,replay,chain.chain,
               sys.modules[optical.face.__module__],sys.modules[optical.station_depth.__module__])
    files = [Path(__file__),*[Path(m.__file__) for m in modules],root/'summary.json',root/'scores.json']
    return dict(id=ID,trials=TRIALS,slots=SLOTS,tags=TAGS,previous=PIN,
        interrupted='fd570eab5f94f85c752fd8e7a36a7b3489786899ada6331cfb26b69bced4f49e',
        correction='Read adjacent exposure names from chain_control. V1 stopped at its first '
                   'supplement without writing any estimates or scores.',
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Development after V10 and deletion study. Use every supplementary direct inner '
               'observation on the original active WORK exposures in V2-V10. Keep the four optical '
               'contour centres, observed outer motion, time, exposure, old vetoes and anchors. '
               'Only consider a single missing inner depth with all visible points on surface, '
               'exactly one lift lost, four measured outer points and an accepted three-row '
               'supplement. Never override an alarm. Require a full native disk two HD pixels in '
               'radius. Use disjoint checkerboard inverse-depth planes with the original central '
               'ray held out. Both must pass the original 3 mm centre check and agree to one '
               'sensor noise sigma (0.5 mm). Hold out each present inner depth in turn on complete '
               'direct spans. Failures remain unavailable. Recompute the original four optical '
               'vetoes, score all four independently on the exact resulting rows. Require a '
               'successful corroborated replacement for each natural depth loss and no added '
               'wrong accepts in the withheld tests. No action, new exposure or rescoring of '
               'historic attempts. Count coverage, optical refusals and geometry failures separately.')


def readings(extra):
    return dict(initial=extra['spans']['initial']['measurement'],
                previous=extra['spans']['previous']['measurement'],
                cross=extra['cross'],independent=extra['independent'])


def trial(packet,event,i):
    extra = event['supplement']
    direct = extra['direct']
    q = direct['points'][i]
    record = dict(row=ROWS[i])
    if q is None:
        return record
    u,v = np.rint(q).astype(int)
    yy,xx = AXES
    if not (0<=u<xx.size and 0<=v<yy.size):
        return record
    centre = int(xx[0,u]),int(yy[v,0])
    native = optical.measure(packet,q,K,grid.SCALE,centre)
    if not native:
        return record
    facts = direct['facts']
    xyz = np.array(facts['xyz'])
    xyz[i,2] = native['xyz']
    check(np.all(xyz[:,2,2]>0.),'incomplete recovery')
    updated = dict(facts,xyz=xyz.tolist(),by_column=[int(x) for x in (xyz[:,:,2]>0).sum(0)],
                   lifted=int((xyz[:,:,2]>0).sum()),pairs=dict(facts['pairs'],**{'1-14':4}))
    changed = dict(direct,facts=updated)
    changed['measurement'] = span(changed,changed)
    test = original.verify(dict(event,timing=event['prior_timing']),changed)
    measures = readings(test)
    ok = bool(extra['accepted'] and test['accepted'] and
              all(m['rows']==ROWS and m['action']=='in_band' for m in measures.values()))
    record.update(native=native,accepted=ok,measures=measures)
    return record


def predict_one(name,slot):
    folder,files,d,_ = load_slot(name,slot)
    out = {}
    for n,c in d.get('cycles',{}).items():
        for tag,event in c['hold'].items():
            extra = event.get('supplement')
            if tag not in TAGS or not extra:
                continue
            direct = extra['direct']
            f = direct['facts']
            check(original.verify(dict(event,timing=event['prior_timing']),direct)==extra,
                  'different original supplementation')
            prior = chain.chain.adjacent(int(n),chain.tags(int(n)).index(tag))
            row = out[tag] = dict(ids=event['ids'],prior=prior,baseline=readings(extra),tests=[],mode='other')
            if not extra['accepted'] or f['by_column'][0]!=4:
                continue
            if f['by_column'][2]==4:
                indices = list(range(4))
                row['mode'] = 'withheld'
            elif (f['by_column'][2]==3 and f['visible']==f['on_sheet']==f['lifted']+1
                  and len(extra['spans']['initial']['measurement']['rows'])==3):
                indices = [i for i,r in enumerate(f['xyz']) if r[2][2]==0.]
                row['mode'] = 'missing'
            else:
                continue
            with patch.dict(replay.old.host.packet.VIEWS,work=sensor.window.VIEW):
                packet = replay.old.frame(folder,tag,files[slot+'/'+tag+'.npz'])
            check(replay.old.optics.fingerprint(packet)==d[tag]['digest'],'changed native image')
            for x in packet:
                x.flags.writeable = False
            row['tests'] = [trial(packet,event,i) for i in indices]
    return out


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    rows = {s+'/'+k:predict_one(s,k) for s in TRIALS for k in SLOTS}
    check(info==plan(),'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,case):
    name,slot = key.split('/')
    folder,files,d,_ = load_slot(name,slot)
    held = read(HOME/name/'resume/scores.json')[slot]['hold']
    check(set(case)=={k for k,v in held.items() if k in TAGS and 'extra' in v},'missing direct view')
    check(sha(folder/'support.npz')==files[slot+'/support.npz'],'changed support')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        xyz = z['nodes']
    out = {}
    for tag,row in case.items():
        def compare(ms):
            return {k:width.grade(m,xyz[d[row['prior']]['steps']-1 if k=='previous' else 143],
                                 xyz[d[tag]['steps']-1]) for k,m in ms.items()}
        saved = held[tag]['extra']
        check(held[tag]['ids']==row['ids'] and compare(row['baseline'])==saved['checks'],
              'changed original geometric check')
        tests = []
        for t in row['tests']:
            result = dict(row=t['row'],measured='native' in t,accepted=t.get('accepted',False))
            if result['measured']:
                result.update(t['native'])
                checks = compare(t['measures'])
                result['agree'] = {k:bool(v and v['agrees']) for k,v in checks.items()}
                result['rows'] = t['measures']['initial']['rows']
                result['primary'] = checks['initial']
            tests.append(result)
        out[tag] = dict(mode=row['mode'],original=saved['verified'],tests=tests)
    return out


def summarize(rows):
    check(list(rows)==[s+'/'+k for s in TRIALS for k in SLOTS],'missing attempt')
    items = [r for case in rows.values() for r in case.values()]
    result = {}
    for mode,count in (('missing',1),('withheld',4),('other',0)):
        group = [r for r in items if r['mode']==mode]
        check(all(len(r['tests'])==count for r in group),'changed comparison')
        tests = [t for r in group for t in r['tests']]
        for t in tests:
            check(not t['accepted'] or t['measured'] and t['rows']==ROWS and len(t['agree'])==4,
                  'unverified replacement')
            if t['measured']:
                a,b = t['depths']
                check(abs(a-b)<=.0005 and max(abs(v-t['raw']) for v in (a,b))<=.003,
                      'changed centre veto')
        bad = sum(t['accepted'] and not all(t['agree'].values()) for t in tests)
        result[mode] = dict(frames=len(group),tests=len(tests),measured=sum(t['measured'] for t in tests),
                            accepted=sum(t['accepted'] for t in tests),incorrect=bad,
                            original_failures=sum(not r['original'] for r in group))
    a,b = result['missing'],result['withheld']
    check(sum(g['frames'] for g in result.values())==len(items),'unknown group')
    passed = bool(a['accepted']==a['tests']>0 and b['accepted']>0 and not a['incorrect'] and not b['incorrect'])
    return dict(slots=len(rows),supplements=len(items),groups=result,passed=passed,
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed study')
    cases = {k:grade(k,v) for k,v in read(OUT/'predictions.json').items()}
    report = summarize(cases)
    emit(OUT/'scores.json',cases)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
