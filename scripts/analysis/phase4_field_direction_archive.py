"""Compare unchanged remote orientation rules on all archived V1-V16 recovery pairs."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_direction as study
from phase4_field_direction import (ROOT,HOME,DATA,SLOTS,read,sha,check,emit,lock,verified_file,
                                    parent,trial,axis,path,direction,MODES)
import phase4_recovery_reentry as images
import phase4_resume_timeline as clock

ID = 'phase4_field_direction_archive_v1'
OUT = DATA/ID
GROUPS = dict(zip(('phase4_visual_resume_v'+str(i) for i in range(1,17)),(
    '538c90b4c600fcb86eebd96e9d9ad53a491c58d4b127ef844770bc9ae2147718',
    'df5df799dc5e3e5e0ea4a1e0c586ac844531c45aaf2ee43232abe0df52a257bb',
    'b4b3b19b1d7ccad5d00f1eff61f6df58b4727a2f791cd251a3314db1975b263b',
    '3247893cfa81a5305928b91e2387da205aa3e54cbe89ff8adff454b0b1782c57',
    '90934119b5a093660df3db25870673dc2d2a92abb65503024e3d5842bd83b22e',
    'b475b758515ce45376f1d3273ff8466355a3c54bceaf91aa8bdd940382d73afc',
    '40b6e39404213ccec3f6b1b954a9bf6c60aebcb988006355eb7e55e96b61943e',
    '432c9cbcbda934f9968cc9483663a77a30f5a1e53ce2278051f39b7691dc145d',
    '099f4c4d83de26f9faba978d0725c269a8ab9d8444336a5d2d72dac746faea99',
    '12cb0577635198a69fa45f11b0dd577bc23efdaea3e678cb7216630342234996',
    '4a5688f62889c7b7cf249837637a91cc471c5c04ba9ec5a1a18a2b17525ac520',
    '5de1feab17c9c79fafa1c8e2af187bc8f420d85e8d5de9f7614ebcaf3dd7dae7',
    'ad26a32e47e850425f9772177962c5d92f31da793df6a01d13de47e16e733e1d',
    'a9a09d0f25a7e2c52f54b3ec6f4d6db7814b503d9d9057f1dbd49c7ecc17666b',
    'defb0dcc8206d101f199c763ee20921c820102600a72990aa01b5333e3dc2c4e',
    '51d3d98b42f9056a2dd7f3c2ee90c7fbe03385f040a5d6c3cb4238e0d1677818',
),strict=True))
KEYS = [g+'/'+n for g in GROUPS for n in SLOTS]


def plan(pin):
    work = HOME/study.ID
    check(sha(work/'summary.json')==pin and read(work/'summary.json')['lock']==sha(work/'lock.json')
          and read(work/'lock.json')['start']==sha(work/'start.json')
          and all(sha(ROOT/k)==v for k,v in read(work/'start.json')['inputs'].items()),'changed methods')
    for g,h in GROUPS.items():
        folder = HOME/g
        r = folder/'resume'
        s = read(r/'summary.json')
        check(sha(r/'summary.json')==h and sha(r/'scores.json')==s['scores']
              and sha(r/'lock.json')==s['lock'] and sha(folder/'lock.json')==s['physical']
              and sha(folder/'registration.json')==read(folder/'lock.json')['registration.json']
              and sha(DATA/g/'lock.json')==s['physical'],'changed recovery evidence')
    files = [Path(__file__),*(Path(m.__file__) for m in (study,axis,parent,clock,images,images.live.sensor,
             images.live.eyes,images.live.eyes.work,images.live.eyes.window))]
    return dict(id=ID,source=pin,groups=GROUPS,inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        authority=False,qualification=False,independent_trials=0,
        design='Use every V1-V16 recovery slot, including stops. Replay the two native window '
        'images from consecutive stationary steps 358 and 359 after return to the original '
        'camera. Use the same three orientation rules without any parameter changes. '
        'No proposal on missing images or prior rejections. Freeze all estimates before reading '
        'nodes. Score all 16 closed poses on both material snapshots. Count paired gains, losses '
        'and false plans. Report duplicate optical pairs and repeated mechanical states separately. '
        'This is transfer to archived window exposures, not new trials under occlusion.')


def observe(g,n,worker,model,limits):
    folder = DATA/g
    files = read(folder/'lock.json')
    d = read(verified_file(folder,n,files,'run.json'))
    rec = d.get('resume',{})
    if not rec.get('complete'):
        check(not all(k in d and d[k].get('consumed') for k in clock.PARK),'lost complete pair')
        return None
    station = read(HOME/g/'registration.json')['station']
    rows = [d[k] for k in clock.PARK]
    check([r['steps'] for r in rows]==[358,359] and rec['tick']==359
          and d['third']['accepted'] and d['third']['verdict']['prefix']==5
          and d['third']['verdict']['status']=='BELOW_CERT'
          and rec['digests']==[r['digest'] for r in rows] and rec['serial']==20
          and rec['source']==d['third']['work']['digest'] and rec['sensor']==d['third']['sensor']
          and [r['shutter']['serial'] for r in rows]==[1,2] and
          all(r['shutter']['sensor']==rec['sensor'] and r['shutter']['role']=='resume'
              and r['main_serial']==20 and r['q']==d['third']['work']['q']
              and r['jaws']==d['third']['work']['jaws'] for r in rows),'unconfirmed pause')
    frames = []
    for key,row in zip(clock.PARK,rows,strict=True):
        arrays = images.photo(folder/n,files,key,row['digest'])
        worker.reset()
        shot = images.live.eyes.capture(worker,arrays)
        m = rec['images'][key]['result']
        check(all(shot['result'][k]==m[k] for k in ('digest','bound','jaw','tip_m','chart','landmark','front_m')),
              'different optical reading')
        frames.append(shot)
    ref = direction.adjustment.reference.reference(d['observations']['settled'],station)
    reason = None
    try:
        base = path.approach(frames,rows,station,model,limits)
    except ValueError as exc:
        base,reason = None,str(exc)
    if base and base['repeat_mm']>.40:
        base,reason = None,'target disagreement'
    results = {k:axis.candidate(frames,rows,station,ref,model,limits,base,k) for k in MODES}
    return dict(digests=rec['digests'],reference=ref['digest'],start=rows[1]['q'],refusal=reason,candidates=results)


def predict(pin):
    cfg = plan(pin)
    check(not OUT.exists(),'existing comparison')
    model,limits = trial.first.reach.constants()[:2]
    with images.live.sensor.channel(*trial.first.archive.constants()) as reader:
        rows = {key:observe(*key.split('/'),reader,model,limits) for key in KEYS}
    check(cfg==plan(pin),'changed evidence')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',dict(rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def review(key,row,model):
    if row is None:
        return None
    g,n = key.split('/')
    f = verified_file(DATA/g,n,read(HOME/g/'lock.json'),'support.npz')
    with np.load(f,allow_pickle=False) as z:
        nodes,u,v = z['nodes'][357:359],z['u'],z['v']
    check(len(nodes)==2,'missing material state')
    digest = sha256(b''.join(np.ascontiguousarray(a).tobytes() for a in (nodes,u,v))).hexdigest()
    tests = {}
    for k,c in row['candidates'].items():
        tests[k] = [parent.certify(c,np.asarray(row['start']),model,x[5,11:13].mean(0),u,v) for x in nodes]
    return dict(material=digest,tests=tests)


def summarize(rows,reviews):
    check(list(rows)==list(reviews)==KEYS and all((r is None)==(reviews[n] is None) for n,r in rows.items()),
          'missing archival slot')
    pairs = {n:r for n,r in rows.items() if r is not None}
    seen = set()
    for n,row in pairs.items():
        ids = tuple(row['digests'])
        check(len(ids)==2 and len(set((*ids,row['reference'])))==3 and
              list(row['candidates'])==list(reviews[n]['tests'])==list(MODES),'different pair')
        seen.add(ids)
    results = {}
    for mode in MODES:
        valid,wrong,refused = [],[],[]
        for n,r in pairs.items():
            item = r['candidates'][mode]
            checks = reviews[n]['tests'][mode]
            check(len(checks)==2,'one-sided estimate')
            ok = all([parent.check_path(x,item['eligible']) for x in checks])
            if item['eligible']:
                base = r['candidates']['latest']
                check(base['eligible'] and r['refusal'] is None and
                      item['target']==base['target'] and 0.<=item['angles']['spread_deg']<=2.
                      and item['min_clearance_mm']>=.40 and 0.<item['travel_mm']<13.,'different target')
                (valid if ok else wrong).append(n)
            else:
                check('reason' in item and 'goal' not in item,'unsupported rejection')
                refused.append(n)
        initial = results.get('latest',{}).get('verified',valid)
        results[mode] = dict(verified=valid,refused=refused,false_plan=wrong,
            lost=[n for n in initial if n not in valid],gained=[n for n in valid if n not in initial])
    return dict(slots=len(rows),pairs=len(pairs),missing=len(rows)-len(pairs),unique_images=len(seen),
        unique_material=len({r['material'] for r in reviews.values() if r}),results=results,
        independent_trials=0,authority=False,qualification=False,complete_cuts=0,active_recovery=0)


def score(pin):
    def verify():
        start = read(OUT/'start.json')
        check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
              and start==plan(start['source']) and not (OUT/'scores.json').exists(),'changed estimates')
        return start['source']
    source = verify()
    rows = read(OUT/'predictions.json')['rows']
    model = trial.first.reach.constants()[0]
    reviews = {n:review(n,r,model) for n,r in rows.items()}
    report = summarize(rows,reviews)
    check(verify()==source,'changed parent')
    emit(OUT/'scores.json',dict(rows=rows,reviews=reviews))
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json'),parent=source))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
