"""Check a closed start adjustment that preserves the measured distal endpoint."""
from contextlib import chdir
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_visual_chain_v8 as exp
import phase4_chain_distal_audit as audit
import phase4_terminal_budget_replay as study
import phase4_common_frame_replay as first
import phase4_joint_restage as local
from phase4_chain_replay import chain,old,lock
from run_phase4_visual_chain_v8 import ROOT,HOME,DATA,read,sha,emit,check,SLOTS

ID = 'phase4_joint_restage_v1'
OUT = DATA/ID
BASE = HOME/exp.ID/'chain'
PIN = 'f8691ec352ee6cfade0b756494fc6194f8beaf1e23de077802ff1368a1bb9ff5'


def registration():
    status = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and sha(BASE/'lock.json')==status['lock']
          and sha(BASE/'scores.json')==status['scores'] and sha(BASE.parent/'lock.json')==status['physical'],
          'different history')
    evidence = HOME/first.ID
    earlier = read(evidence/'summary.json')
    check(sha(evidence/'summary.json')=='2ba7262970a5de0c4fea6819a084174753aa318c16c260ddc557c38870da2307'
          and read(evidence/'start.json')==first.registration() and earlier==dict(
          first.summarize(read(evidence/'scores.json')),scores=sha(evidence/'scores.json'),lock=sha(evidence/'lock.json'))
          and not earlier['passed'],'changed terminal diagnostic')
    modules = (local,local.current,local.prior,local.planner.budget,first,local.common,study,audit,audit.replay,study.native,chain)
    files = [Path(__file__),*(Path(m.__file__) for m in modules)]
    return dict(id=ID,parent=PIN,slots=SLOTS,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Known V8 fourth near views only. Preserve every earlier feasible proposal exactly. '
               'Only if none of the three measured bases yields a feasible placement, construct one '
               'orthonormal basis from all three, retain both front positions and the original three '
               'orientation vetoes. Only in this branch take the entire travel reduction before opening. Freeze proposals before applying the native '
               'blade at step 473. Require all starts intact, all sweeps aligned with positive clearance '
               'and exactly nine rows. Also report offsets of plus and minus 0.05 mm. No acquisition, '
               'interpolation of staged views, actual motion, new closure, retries or qualification.')


def predict():
    plan = registration()
    model,limits,protocol = exp.first.reach.constants()
    batch,_,_,frames = audit.replay.verify(exp,read(BASE/'summary.json')['lock'])
    rows = {}
    for name in SLOTS:
        d = read(exp.OUT/name/'run.json')
        cycle = d['cycles']['3']
        keys = chain.tags(3)[:2]
        check(d['fourth']['accepted'] and all(d[k]['consumed'] and cycle['hold'][k]['timing']['functional']
              and frames[name]['cycles']['3']['images'][k]['result']==cycle['images'][k]['result'] for k in keys),
              'unverified near observations')
        args = 3,batch['station'],model,limits,protocol,batch['binding']['settings']
        truncated = dict(d,cycles=dict(d['cycles']))
        truncated['cycles']['3'] = dict(approach=cycle['approach'],images={k:cycle['images'][k] for k in keys})
        try:
            original = local.prior.near(truncated,*args)
        except ValueError as exc:
            check(str(exc)=='no feasible shared blade direction' and 'near' not in cycle,'different refusal')
            original = None
        value = local.near(truncated,*args)
        check(original is None or original==value==cycle['near'],'changed feasible motion')
        rows[name] = dict(candidate=value['candidates'][-1],budget=value['budget'],
                          fallback=original is None,clearance_mm=value['min_clearance_mm'],digests=value['digests'])
    check(plan==registration(),'changed optical proposal')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==SLOTS,'missing return')
    for item in rows.values():
        tests = item['tests']
        check([r['offset_mm'] for r in tests]==list(study.OFFSETS) and all(
              r['exact']==(r['lost']==18 and r['prefix']==r['farthest']==r['partial']==9 and not r['off_centre'])
              for r in tests) and .2<=item['travel_mm']<item['budget']['limit_mm']<=2.
              and item['clearance_mm']>=.40 and item['budget']['mode']==('restage' if item['fallback'] else 'split')
              and (not item['fallback'] or item['budget']['setback_mm']==0.)
              and item['robust']==(sum(t['exact'] for t in tests[1:]) if item['passed'] else 0)
              and item['passed']==bool(item['intact'] and item['aligned'] and item['room_mm']>0 and tests[0]['exact'])
              and item['fallback']==(item['basis']=='joint'),'inconsistent common direction')
    done = sum(r['passed'] for r in rows.values())
    return dict(slots=len(rows),passed=done==len(rows),exact=done,fallback=sum(r['fallback'] for r in rows.values()),
                displaced=sum(r['robust'] for r in rows.values()),new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'changed proposal')
    audit.replay.verify(exp,read(BASE/'summary.json')['lock'])
    model,runtime = exp.first.reach.constants()[0],old.stage.native.LuaRuntime()
    rows = {}
    with chdir(OUT):
        for name,item in read(OUT/'predictions.json').items():
            result = study.assess(exp.OUT/name,dict(proposed=item),runtime,model)['proposed']
            rows[name] = dict(result,basis=item['candidate']['basis'],fallback=item['fallback'])
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
        score(sys.argv[2])
