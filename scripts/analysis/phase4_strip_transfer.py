"""Check whether new shutter observations support the frozen visibility hypothesis."""
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_common_strip_audit as baseline
from phase4_common_strip_audit import HOME,ROOT,DATA,read,sha,emit,check,lock,SLOTS,eye
import run_phase4_optical_bursts_v2 as live
import phase4_burst_receipts as receipts

ID = 'phase4_strip_transfer_v1'
PIN = 'eb8f2eddca9539f3d50ee4fe41e630d3fbe0e7931e12630be1a0da721202a8cd'
OUT = DATA/ID


def plan():
    info = read(HOME/baseline.ID/'summary.json')
    cfg = read(HOME/baseline.ID/'start.json')
    check(sha(HOME/baseline.ID/'summary.json')==PIN==sha(baseline.OUT/'summary.json')
          and info['scores']==sha(HOME/baseline.ID/'scores.json')==sha(baseline.OUT/'scores.json')
          and info['lock']==sha(baseline.OUT/'lock.json') and lock(baseline.OUT)==read(baseline.OUT/'lock.json')
          and sha(live.SPEC)==live.PIN and all(sha(ROOT/k)==v for k,v in cfg['inputs'].items()),
          'different optical band study')
    paths = [Path(__file__),live.SPEC,live.AUDITOR,Path(live.__file__),Path(receipts.__file__)]
    return dict(id=ID,reference=PIN,live=live.PIN,offsets=list(eye.OFFSETS),
                inputs={**cfg['inputs'],**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}},
                authority=False,qualification=False,independent_trials=0,
                design='Transfer unchanged witness to all available paired observations in all four '
                'newly timed trials. Test for metal on originally missing centre rays. Require '
                'original and simultaneous wide gates. Do not override any veto, even if wrong. '
                'Freeze before physical verification. Count unsupported double misses and distinguish '
                'a physical overstretch from a local optical rejection on the final image. '
                'Separate repeated initial pairs from measurements after motion.')


def register(pin):
    cfg = plan()
    check(pin==PIN and not (live.REPORT/'scores.json').exists(),'late registration')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    print('seal',sha(OUT/'start.json'),flush=True)


def verify():
    p = live.REPORT
    cfg = read(p/'start.json')
    check(read(OUT/'start.json')==plan() and lock(p)==read(p/'lock.json')
          and cfg['physical']==sha(live.OUT/'lock.json') and cfg['id']==live.ID,
          'different optical acquisition')
    return sha(p/'lock.json')


def predict(pin):
    check(verify()==pin and not (live.REPORT/'scores.json').exists(),'changed or graded images')
    rows = baseline.live_rows(live.ID)
    check(verify()==pin and not (live.REPORT/'scores.json').exists(),'optical separation lost')
    emit(OUT/'predictions.json',dict(witness=pin,records=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows,actual):
    check(list(actual)==list(SLOTS) and all(r['group']==live.ID for r in rows),'wrong cohort')
    by_slot = {}
    for n in SLOTS:
        slot = actual[n]
        seq = [r for r in rows if r['slot']==n]
        obs = slot['observation']
        check(slot['verified'] and len(seq)==len(obs['observations']) and
              [r['index'] for r in seq]==list(range(len(seq))),'missing exposure')
        for a,r in zip(obs['observations'],seq,strict=True):
            eye_row = r['observation']
            check(slot['spans'][str(r['tick'])]==r['spans'] and a['images']==eye_row['images'] and
                  eye_row['hd']==a['hd']['action'] and eye_row['reference']['guarded']['action']==
                  a['transverse']['action'],'changed measured widths')
        last = seq[-1]['observation']
        by_slot[n] = dict(tick=seq[-1]['tick'],end=obs['end'],hd=last['hd'],wide=last['wide'],
            metal_rows=[x[0] for x in last['reasons'] if x[2]=='metal'],candidate=last['decision']['candidate'],
            physical=[v['action'] for v in seq[-1]['spans'].values()])
    with patch.object(baseline,'LIVE',live.ID):
        counts = {k:baseline.summarize([r for r in rows if (r['index']>=2)==later])['results']['burst']
                  for k,later in (('initial',False),('after_motion',True))}
    return dict(results=counts,terminal=by_slot,authority=False,qualification=False,independent_trials=0)


def score(pin):
    raw = read(OUT/'predictions.json')
    p = HOME/live.ID/'audit'
    s = read(p/'summary.json')
    def validate():
        check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT) and
              verify()==s['lock']==raw['witness'] and sha(p/'summary.json')==sha(live.REPORT/'summary.json')
              and s['scores']==sha(p/'scores.json')==sha(live.REPORT/'scores.json')
              and s['scorer']==sha(Path(receipts.__file__)) and not (OUT/'scores.json').exists(),
              'unverified live scores')
    validate()
    rows = baseline.physical(raw['records'])
    result = summarize(rows,read(p/'scores.json'))
    validate()
    emit(OUT/'scores.json',dict(witness=raw['witness'],records=rows))
    emit(OUT/'summary.json',dict(result,verification=sha(p/'summary.json'),lock=pin,scores=sha(OUT/'scores.json')))
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    operations = {'--register':register,'--predict':predict,'--score':score}
    check(len(sys.argv)==3 and sys.argv[1] in operations,'expected input seal')
    operations[sys.argv[1]](sys.argv[2])
