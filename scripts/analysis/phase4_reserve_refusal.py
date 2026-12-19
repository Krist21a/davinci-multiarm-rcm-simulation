"""Prove that the first reserve implementation stopped before any new action, without success credit."""
import argparse
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_right_reserve_v1 as exp
from run_phase4_right_reserve_v1 import OUT,ROOT,SLOTS,read,check,sha,emit
import phase4_right_reserve_audit as review


def refusal(name,files):
    def get(k):
        return read(review.evidence(OUT/name,files,k+'.json'))
    d,r = get('run'),get('result')
    p = review.prefix(exp,name,d)
    rec = d['recovery']
    shot = d['recovery_2']
    authorized = d['dual_evidence']['recovery_2']['accepted']
    reason = 'expired reserve or extra travel' if authorized else 'insufficient optical span'
    check(p['matched'] and p['additional_steps']==0 and len(r['monitor'])==rec['steps']==464
          and not rec['complete'] and not d['cycles'] and not d['released'] and d['closures']==2
          and r['outcome']=='rejected' and not r['passed'] and r['error']==reason
          and len(r['moves'])==13 and len(rec['events'])==26 and len(rec['increments'])==108
          and rec['failed']==authorized==shot['consumed']==('reserve' in rec)
          and all(x['failures']==x['collision_blocks']==0 and x['max_drift_m']<=.0005 for x in r['rcm'])
          and r['dedicated']['exited'] and r['dedicated']['ports_free'],'unmatched rejection')
    def accumulate(pairs):
        # Reproduce the two chronological += operations, not a compensated summation.
        total = 0.
        for x in pairs[::2]:
            total += x['step_m']
        return total
    waypoint = accumulate(rec['events'])
    actuator = accumulate(rec['increments'])
    if authorized:
        check(shot['decision']['transition']=='RECOVER_TENSION' and 0.<abs(waypoint-actuator)<1.e-12
              and rec['reserve']['completed']==0 and rec['reserve']['applied_m']==[0.,0.],
              'not an exact-equality refusal')
    return dict(prefix=p,authorized=authorized,error=reason,difference_m=waypoint-actuator,
                commanded_pairs=0,steps=464,closures=2,released=False)


def run(pin):
    files = read(OUT/'lock.json')
    check(sha(OUT/'lock.json')==pin and exp.seal()==files and exp.registration()==read(OUT/'registration.json'),
          'changed V1 acquisition')
    rows = {n:refusal(n,files) for n in SLOTS}
    target = OUT/'refusal'
    target.mkdir(exist_ok=False)
    emit(target/'scores.json',rows)
    sources = [Path(m.__file__) for m in (review,review.paired,review.clocks)]
    emit(target/'summary.json',dict(physical=pin,scores=sha(target/'scores.json'),matched=len(rows),
         steps=sum(x['steps'] for x in rows.values()),authorized=sum(x['authorized'] for x in rows.values()),
         new_commands=0,verified_cuts=0,qualification=False,independent_trials=0,
         inputs={p.relative_to(ROOT).as_posix():sha(p) for p in [Path(__file__),*sources]}))
    print('seal',sha(target/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--physical',required=True)
    run(parser.parse_args().physical)
