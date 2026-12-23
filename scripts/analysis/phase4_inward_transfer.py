"""Count unrepeated image tuples across the other second-park archives, including stops."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_bilateral_inward_audit as original
from phase4_bilateral_inward_audit import (HOME,DATA,ROOT,SLOTS,check,read,sha,emit,lock,spans,
                                             live,reader,SOURCES,eye)
from phase4_reacquire_audit import frame,wide

ID = 'phase4_inward_transfer_v1'
OUT = DATA/ID
PIN = '9f717f389a01932dff05eea5c53c4f9e63c969a249c3eff953db4ab905cdd77a'
PINS = {
    'phase4_approach_resume_v1': 'f0587867c93c0ab92ba597bd561834f73a3cfc9076c418266203f3fd2ccdfafb',
    'phase4_confirmed_rows_v1': 'cd1d91654e632c8daa4179d60141beb69178f517bd17d0f7ec67e6873a233e84',
    'phase4_dual_confirmation_v2': 'd085fa7b5ab54ab5a2fa1cf777b649bc2c1f307a708a49c668cb4e4b17b85264',
    'phase4_normal_resume_v1': 'eac6049890b3ae849f689e0ec4d267b7aec842d2ec7555f19171f3832f396c79',
    'phase4_open_registered_v1': 'ffaf22b9456d84fec926e73f1a0bf3e9cf1a71b70c2a933fde8d072fce55330a',
    'phase4_open_sync_v1': '7a6b0aa659fc3824d1798a0da3b362d1f2cfe843ed934d889de4627e6183096f',
    'phase4_optical_bursts_v1': 'd7675557e3dda240ec35d66af42e598fa584c4620aaf7cb1322abee4b1fa3d09',
    'phase4_passive_resume_v1': '398763a33f7a5f7c256af439e381f08b07b39da225d826e6930df8ae87ab5f67',
    'phase4_pooled_resume_v1': '1cafd854abc5e8504f18ec825a449708087a6431099f566851cd3411749be72b',
    'phase4_pooled_resume_v2': 'b2f07f6d2f6c7c10b392cd7bd117c9831089fcc2b78c8707a18dd746c8991c59',
    'phase4_right_lead_v1': '49b5b3b5da791f670be2544589d47ca04c96da2ad43391d8bf703a16b0fa118a',
    'phase4_right_reserve_v1': '610c7f335b55f6b1a4382402f2dd2d4e14d3ab7399e20d866c2e44d4476ae6f4',
    'phase4_right_reserve_v3': '0dda28583e97f1c05d9f2ddb5252d90e58149d6bd45bf275d77e6920a6d751b1',
    'phase4_rim_resume_v1': '3b3cff390ea8aee136b47003bdabd544cf43c1fd4f23fef44a6224c395e59116',
    'phase4_signed_reserve_v1': '997a1e62c2a34d3985b8820ffe5a5855ff32f64b7d2a8a98195585ab1a6068ab',
    'phase4_sites_resume_v1': '2dd1293a1bf6de851e973b3087d42fad44d6303baa5b9ca690c75ee8b4f090a3',
    'phase4_stationary_resume_v1': '51d23813fb08c70e0f196f648d596a15f24f830748d5852a733fb92e1da6605e',
    'phase4_surface_resume_v2': '40b5dfe1a0be253a4b20939d3cfffcc3f523b7da1bdaa746bde1e784ff7c28ed',
    'phase4_uneven_views_v1': '79b83869a36f59f36f90899d7e34234809aa6ba63bb9d99a9afd4775a683467c'
}


def plan(pin):
    p = HOME/original.ID
    s = read(p/'summary.json')
    check(pin==PIN==sha(p/'summary.json')==sha(original.OUT/'summary.json')
          and s['further_validation'] and sha(p/'scores.json')==s['scores']==sha(original.OUT/'scores.json')
          and lock(original.OUT)==read(original.OUT/'lock.json') and sha(original.OUT/'lock.json')==s['lock'],
          'different source')
    for g,h in PINS.items():
        check(sha(HOME/g/'lock.json')==h==sha(DATA/g/'lock.json'),'changed archive '+g)
    files = dict(read(p/'start.json')['inputs'])
    for f in (Path(__file__),Path(original.__file__),Path(wide.__file__),Path(live.task.dual.reader.__file__),
              ROOT/'scripts/analysis/phase4_reacquire_audit.py'):
        files[f.relative_to(ROOT).as_posix()] = sha(f)
    check(all(sha(ROOT/k)==v for k,v in files.items()),'different observations')
    return dict(id=ID,source=PIN,groups=PINS,inputs=files,authority=False,qualification=False,independent_trials=0,
          design='Retrospective transfer, no refit. Freeze all 19 remaining archive groups containing '
          'support, recovery and split-wide records. Exclude already studied five-image inputs '
          'by pixel digest. Read each distinct new input once including interrupted runs. '
          'Retain all repeated occurrences for physical checks. Report inconsistent grades per '
          'image set, distinct geometry, true and false bilateral inward votes for each frozen '
          'method. A mixed label is not evidence for a positive recommendation. Count the four '
          'stale V1 snapshots in the diagnostic only. No motion, restart or qualification.')


def previous():
    return {tuple(r['images']) for r in read(HOME/original.ID/'scores.json')['records'] if len(r['images'])==5}


def schedule():
    known = previous()
    queue,counts = {},{}
    for g in PINS:
        files = read(HOME/g/'lock.json')
        count = counts[g] = dict(pairs=0,missing=0,prior=0,unseen=0)
        for n in SLOTS:
            p = DATA/g/n/'run.json'
            check(sha(p)==files[n+'/run.json'],'wrong run index')
            d = read(p)
            for i in range(8):
                hd,k = 'recovery_'+str(i),live.task.dual.key(i+1)
                if n+'/'+hd+'.npz' not in files:
                    continue
                names = ('arrival','second_park','split_wide_0',hd,k)
                if not all(n+'/'+v+'.npz' in files for v in names):
                    count['missing'] += 1
                    continue
                ids = tuple([d['observations']['arrival']['digest']]+[d[t]['digest'] for t in names[1:]])
                check(len(set(ids))==5 and d[k]['hd']==hd and d[k]['paired_digest']==ids[3]
                      and d['split_wide_0']['paired_digest']==ids[1],'unpaired exposure')
                count['pairs'] += 1
                if ids in known:
                    count['prior'] += 1
                    continue
                count['unseen'] += 1
                queue.setdefault(ids,[]).append(dict(group=g,slot=n,index=i,tick=d[hd]['steps']))
    return counts,queue


def observe(ids,items):
    item = items[0]
    g,n,i = (item[k] for k in ('group','slot','index'))
    p = DATA/g/n
    files = read(HOME/g/'lock.json')
    d = read(p/'run.json')
    axis = d['observations']['arrival']['call']['result']
    ref = d['hold']['arrival']['reply']
    frames = [frame(p,files,d,'arrival'),frame(p,files,d,'second_park'),wide.load(p,files,'split_wide_0'),
              frame(p,files,d,'recovery_'+str(i)),wide.load(p,files,live.task.dual.key(i+1))]
    view = live.task.dual.read_pair(axis,ref,frames,reader.calibration()[1])
    check(tuple(view['images'])==ids,'different image stream')
    patches = reader.native.measure(reader.native.surface(frames[1]),reader.native.surface(frames[3]),axis['u'])
    channels = {k:view['measurements'][k] for k in SOURCES}
    return dict(images=list(ids),occurrences=items,native=patches,channels=channels,
                prediction=eye.inward(patches,channels))


def predict(pin):
    cfg = plan(pin)
    counts,queue = schedule()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    rows = [observe(ids,items) for ids,items in queue.items()]
    check(cfg==plan(pin) and (counts,queue)==schedule(),'changed dataset')
    emit(OUT/'predictions.json',dict(counts=counts,records=rows))
    emit(OUT/'lock.json',lock(OUT))
    print(len(rows),'new inputs',flush=True)
    print('seal',sha(OUT/'lock.json'),flush=True)


def physical(item):
    g,n,t = (item[k] for k in ('group','slot','tick'))
    p = DATA/g/n/'support.npz'
    check(sha(p)==read(HOME/g/'lock.json')[n+'/support.npz'],'different state')
    with np.load(p,allow_pickle=False) as f:
        x = f['nodes'][[143,t-1]]
    return dict(state=sha256(x.tobytes()).hexdigest(),spans=spans(*x))


def summarize(data,truth):
    counts,rows = data['counts'],data['records']
    seen = previous()
    grades,states = [],set()
    check(list(counts)==list(PINS) and sum(c['unseen'] for c in counts.values())==
          sum(len(x['occurrences']) for x in rows) and
          all(c['pairs']==c['prior']+c['unseen'] for c in counts.values()),'wrong counts')
    mixed = 0
    for x,q in zip(rows,truth,strict=True):
        ids = tuple(x['images'])
        check(len(set(ids))==5 and ids not in seen and len(q)==len(x['occurrences'])>0
              and eye.inward(x['native'],x['channels'])==x['prediction'],'reused input')
        seen.add(ids)
        labels = {tuple(a['action'] for a in v['spans'].values()) for v in q}
        states.update(y['state'] for y in q)
        mixed += int(len(labels)>1)
        grades.append(labels=={('would_pull',)*3})
    table = {}
    for name in eye.METHODS:
        votes = [x['prediction']['votes'][name] for x in rows]
        hit = sum(a and b for a,b in zip(votes,grades,strict=True))
        table[name] = dict(hit=hit,false=sum(votes)-hit,miss=sum(grades)-hit)
    old = {r['state'] for r in read(HOME/original.ID/'scores.json')['records']}
    return dict(pairs=sum(c['pairs'] for c in counts.values()),missing=sum(c['missing'] for c in counts.values()),
                prior=sum(c['prior'] for c in counts.values()),unique=len(rows),states=len(states),
                new_states=len(states-old),mixed=mixed,inward=sum(grades),results=table,
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    data = read(OUT/'predictions.json')
    def verify():
        check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT) and
              plan(PIN)==read(OUT/'start.json') and not (OUT/'scores.json').exists(),'changed or repeated')
    verify()
    counts,queue = schedule()
    check(counts==data['counts'] and list(queue.items())==[(tuple(r['images']),r['occurrences'])
          for r in data['records']],'different inputs')
    truth = [[physical(item) for item in r['occurrences']] for r in data['records']]
    result = summarize(data,truth)
    verify()
    emit(OUT/'scores.json',dict(data,truth=truth))
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'expected input seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
