"""Pair opposite histories only after both optical studies and independent scoring."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_direction_pair_v1 as exp
from run_phase4_direction_pair_v1 import SLOTS,DATA,HOME,sha,read,check,emit,ROOT
import phase4_direction_pair_audit as audit
from phase4_direction_pair_audit import vision

ID = exp.STUDY
OUT = DATA/ID
ARMS = ('high','low')
TIMES = (374,382)


def study(arm,pin):
    exp.configure(arm)
    root = exp.OUT
    field = root/'field'
    summary = read(field/'summary.json')
    check(sha(field/'summary.json')==pin==sha(HOME/exp.ID/'field/summary.json') and
          sha(field/'scores.json')==summary['scores']==sha(HOME/exp.ID/'field/scores.json')
          and sha(root/'lock.json')==summary['physical']==sha(HOME/exp.ID/'lock.json')
          and read(root/'lock.json')==exp.seal() and exp.registration()==read(root/'registration.json')
          and sha(field/'lock.json')==summary['lock'] and audit.separation.lock(field)==read(field/'lock.json')
          and audit.setup(exp,summary['physical'])==read(field/'start.json'),'different study or image lock')
    rows = read(field/'scores.json')
    with patch.object(audit.prior,'trial',exp.live):
        current = audit.summarize(rows)
    check(all(summary[k]==v for k,v in current.items()),'changed physical summary')
    return rows


def endpoint(f,t):
    x = next((v for v in f['direction'] if v['tick']==t),None)
    if not x:
        return None
    return {k:x[k] for k in ('tick','images','geometry','mm','truth','estimate','fresh','stationary',
            'repeat','label','miss','local','right_inward_mm','loaded')}


def pair(a,b):
    first,second = a['field'],b['field']
    same = {k:first[k]==second[k] for k in ('state','images','origin','prepared')}
    histories = {}
    for arm,item in zip(ARMS,(a,b),strict=True):
        f = item['field']
        histories[arm] = dict(verified=item['verified'],closures=item['closures'],steps=item['support']['steps'],
            cut=item['damage']['lost'],reason=item['error'],error_mm=f['error_mm'],
            readings=[endpoint(f,t) for t in (354,366,*TIMES)])
    return dict(same=same,origin=first['origin'],prepared=first['prepared'],paths=histories)


def classify(p):
    """Report both the original unresolved state and any new quiet classifications."""
    frames = p['readings']
    present = [q for q in frames if q]
    check(present==frames[:len(present)] and (not p['verified'] or len(frames)==len(present)==4
          and p['steps']==383 and p['cut']==10 and p['closures']==2) and max(p['error_mm'])<=.01,
          'changed observation sequence')
    cfg = read(exp.SPEC)
    replay = vision.causal([(v['images'],v['estimate']) for v in present],cfg['radii'],cfg['limits_mm'])
    for x,v in zip(present,replay,strict=True):
        band = (v['repeat'] or v['fresh'])['bounds']
        check(all(x[k]==z for k,z in v.items()) and x['miss']==bool(band and not band[0]<=x['mm']<=band[1])
              and (x['truth']=='dispersion' or x['truth']==vision.interval.direction(x['mm'])),
              'invalid signed classification')
    values = present[2:]
    ready = len(values)==2 and all(x['label']=='quiet' for x in values)
    good = ready and all(x['truth']=='quiet' for x in values)
    local = good and all(x['local']=='in_band' for x in values)
    added = bool(good and any(x['fresh']['original']!='quiet' for x in values))
    return dict(ready=ready,good=good,added=added,local=local,eligible=bool(added and local and p['verified']))


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing matched slot')
    counts = {}
    matched = 0
    readings,contacts = [],[]
    for i,(name,row) in enumerate(rows.items()):
        check(set(row['same'])=={'state','images','origin','prepared'} and list(row['paths'])==list(ARMS),
              'incomplete comparison')
        same = all(row['same'].values())
        valid = same and all(x['verified'] for x in row['paths'].values())
        matched += valid
        result = counts[name] = {k:classify(q) for k,q in row['paths'].items()}
        goal = .15 if i%2 else .10
        for arm,path in row['paths'].items():
            for x in path['readings'][2:]:
                if x:
                    check(abs(x['right_inward_mm']-goal)<=.01,'wrong right grasper endpoint')
                    readings.append(x)
        if not valid:
            continue
        for j,t in enumerate(TIMES,2):
            a,b = [x['readings'][j] for x in row['paths'].values()]
            check(a['tick']==b['tick']==t and a['images']!=b['images'] and
                  abs(a['right_inward_mm']-b['right_inward_mm'])<=.02,'unpaired end views')
            u,v = (r['estimate'][vision.interval.PRIMARY] for r in (a,b))
            comparable = u is not None and v is not None and abs(u-v)<=.01
            different = {a['truth'],b['truth']}=={'inward','quiet'}
            contacts.append(dict(slot=name,tick=t,similar=comparable,crossing=different,
                             gap_mm=b['mm']-a['mm'],contrast=comparable and different))
    states = len({v['prepared'] for v in rows.values()})
    trials = [r for result in counts.values() for r in result.values()]
    new = [x for x in readings if x['fresh']['original']=='unresolved' and x['label']=='quiet']
    direct = [x for x in readings if x['fresh']['original']=='unresolved' and x['fresh']['agreement']]
    false = sum(x['truth']!='quiet' for x in new)
    misses = sum(x['miss'] for x in readings)
    contrasts = sum(c['contrast'] for c in contacts)
    added = sum(x['added'] for x in trials)
    eligible = sum(x['eligible'] for x in trials)
    return dict(matched=matched,origins=len({x['origin'] for x in rows.values()}),states=states,
         simulation_steps=sum(p['steps'] for x in rows.values() for p in x['paths'].values()),
         endpoint_frames=len(readings),unique_endpoint_states=len({x['geometry'] for x in readings}),
         actual_quiet=sum(x['truth']=='quiet' for x in readings),
         actual_inward=sum(x['truth']=='inward' for x in readings),
         similar=sum(x['similar'] for x in contacts),crossings=sum(x['crossing'] for x in contacts),
         contrasts=contrasts,comparisons=contacts,observations=counts,unresolved=sum(
             x['fresh']['original']=='unresolved' for x in readings),
         direct=len(direct),direct_false=sum(x['truth']!='quiet' for x in direct),
         fresh=sum(x['fresh']['added'] for x in readings),new_quiet=len(new),false_new=false,
         missed=misses,added_pairs=added,both_local=eligible,
         useful=bool(matched==states==4 and contrasts and not false and not misses and added),
         authority=False,qualification=False,autonomous_recoveries=0,full_cuts=0)


def run(high,low):
    check(not OUT.exists(),'used comparison directory')
    pins = dict(high=high,low=low)
    cfg = dict(id=ID,inputs=pins,protocol=exp.PIN,reader=sha(Path(vision.__file__)),
               program=sha(Path(__file__)),audit=sha(Path(audit.__file__)))
    a,b = [study(k,pins[k]) for k in ARMS]
    rows = {name:pair(a[name],b[name]) for name in SLOTS}
    report = summarize(rows)
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,start=sha(OUT/'start.json'),scores=sha(OUT/'scores.json')))
    print({k:v for k,v in report.items() if k not in ('observations','comparisons')},flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ARMS:
        parser.add_argument('--'+name,required=True)
    args = parser.parse_args()
    run(args.high,args.low)
