"""Confirm the single-pass worker matches both the untouched opening and sealed arrival candidate."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_entry_occlusion_negatives as controls
from phase4_entry_occlusion_negatives import ROOT,HOME,DATA,BASE,check,read,sha,emit,eyes,original,lock
import phase4_masked_arrival as reader

ID = 'phase4_entry_occlusion_worker_v1'
OUT = DATA/ID
PIN = '4151055981152ea8c5f8c3c1c9ec4e87ef6b9db93edb11bb5d06f3fecf80d8d6'


def fingerprint(item):
    return sha256(json.dumps(item,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def plan(pin):
    q = HOME/controls.ID
    s = read(q/'summary.json')
    check(sha(q/'summary.json')==pin==PIN and s['parent']==controls.PIN and s['scores']==sha(q/'scores.json')
          and s['lock']==sha(q/'lock.json') and read(q/'start.json')==controls.plan(controls.PIN)
          and s['negative']==702 and s['false_positive']==s['ablation_failures']==0,'unverified stress controls')
    g = read(BASE/'summary.json')['results']
    check(g['remaining']['gain']>0 and g['all']['matched']==g['all']['samples'] and
          g['all']['candidate_false']==g['all']['refused']==0,'regression on archived arrivals')
    files = [Path(__file__),Path(reader.__file__),Path(reader.pool.__file__),reader.pool.PROFILE]
    return dict(id=ID,source=pin,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        authority=False,qualification=False,independent_trials=0,
        design='Same 234 representatives as the mixed-column comparison. Two isolated optical workers '
        'each see the same real open and advanced image in sequence, then reset. Require exact match '
        'between baseline and candidate on every initial opening, and exact baseline and candidate '
        'matches to the frozen two-reader comparison on every arrival. Preserve refusal reasons, '
        'digests and timers. No motion. All comparisons required before a paired simulation.')


def predict(pin):
    cfg = plan(pin)
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    groups = read(BASE/'start.json')['groups']
    rows = {}
    constants = original.archive.constants()
    with (patch.dict(original.host.packet.VIEWS,work=original.window.VIEW),
          reader.pool.channel(constants) as old,reader.channel(constants) as new):
        for h,aliases in groups.items():
            group,n = aliases[0].split('/')
            files = read(HOME/group/'lock.json')
            old.reset()
            new.reset()
            pair = rows[h] = {}
            for tag in ('open','advanced'):
                pin_image = files[n+'/'+tag+'.npz']
                arrays = original.frame(DATA/group/n,tag,pin_image)
                for a in arrays:
                    a.flags.writeable = False
                digest = original.optics.fingerprint(arrays)
                shots = [eyes.capture(cam,arrays) for cam in (old,new)]
                check(all(x['result']['digest']==digest for x in shots),'unbound optical input')
                pair[tag] = dict(file=pin_image,digest=digest,outputs=[fingerprint(x['result']) for x in shots],
                                 times=[x['ms'] for x in shots],bound=[x['result']['bound'] for x in shots])
            if len(rows)%40==0:
                print('checked',len(rows),flush=True)
    check(cfg==plan(pin),'changed worker')
    emit(OUT/'predictions.json',dict(rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    orig = read(BASE/'scores.json')['rows']
    groups = read(BASE/'start.json')['groups']
    check(list(rows)==list(orig)==list(groups),'omitted arrival')
    errors = []
    counts = [0,0]
    for h,pair in rows.items():
        group,n = groups[h][0].split('/')
        rec = read(HOME/group/'lock.json')
        check(list(pair)==['open','advanced'] and pair['advanced']['file']==h
              and pair['open']['file']==rec[n+'/open.npz'] and
              pair['open']['digest']!=pair['advanced']['digest'],'wrong pair')
        item = orig[h]['result']
        old = dict(item['baseline'],bound=True,digest=item['digest'])
        new = dict(old,**(item['candidate'] or {}))
        for tag,r in pair.items():
            check(len(r['times'])==len(r['bound'])==len(r['outputs'])==2 and min(r['times'])>0.,
                  'wrong worker count')
            for i,v in enumerate(r['times']):
                counts[i] += v<=200.
            match = (r['outputs'][0]==r['outputs'][1] if tag=='open' else
                     r['digest']==item['digest'] and r['outputs']==list(map(fingerprint,(old,new))))
            if not (all(r['bound']) and match):
                errors.append([h,tag])
    return dict(samples=len(rows),pairs=2*len(rows),timely_200_ms=counts,errors=errors,
                passed=not errors,authority=False,qualification=False,independent_trials=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and
          read(OUT/'start.json')==plan(PIN) and not (OUT/'scores.json').exists(),'unbound worker study')
    data = read(OUT/'predictions.json')
    s = summarize(data['rows'])
    emit(OUT/'scores.json',data)
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json'),parent=PIN))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply sealed protocol')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
