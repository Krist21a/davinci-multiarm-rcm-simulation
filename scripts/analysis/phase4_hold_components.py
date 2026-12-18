"""Attribute width variation to the two measured sight lines and depths at each shutter."""
from collections import defaultdict
from hashlib import sha256
from math import comb
from pathlib import Path
import sys

import numpy as np

import phase4_post_third_span as parent
from phase4_post_third_span import (ROOT,HOME,DATA,read,sha,check,emit,lock,TRIALS,SLOTS,KEYS,
                                    load_slot,compare)

ID = 'phase4_hold_components_v1'
OUT = DATA/ID
GROUP = HOME/parent.ID
PIN = 'a463cc0ecaebec8c699c838b0f2f005a1a174aefbd528546a9c88980d2d7c185'
LABELS = [t+'_'+p+'_'+v for t in ('reference','current') for p in ('outer','inner')
          for v in ('ray','depth')]
BITS = (np.arange(256)[:,None]>>np.arange(8))&1


def plan():
    s = read(GROUP/'summary.json')
    check(sha(GROUP/'summary.json')==PIN and s['scores']==sha(GROUP/'scores.json')
          and read(GROUP/'start.json')==parent.plan() and s['views']==65,'changed span evidence')
    files = [Path(__file__),Path(parent.__file__),GROUP/'summary.json',GROUP/'start.json',GROUP/'scores.json']
    return dict(id=ID,trials=TRIALS,slots=SLOTS,keys=KEYS,labels=LABELS,
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='All V2-V13 recorded third returns, no missing or refused observations dropped. '
               'Within each mount and shutter, exclude the entire trajectory and construct a '
               'componentwise median of the remaining measured rays and depths. Reconstruct the '
               'width change at all 256 combinations of observed vs median values, grouped by '
               'time, station and signal across all four rows. Exact Shapley attribution of the '
               'observed deviation from that optical comparison. Seal before inspecting physical '
               'state, verify identical node histories at the reference and return within each '
               'group, and separate the remaining group offset from the eight contributions. '
               'Correlated, post-hoc sensitivity only, no future or repeated frame enters control.')


def parts(xyz):
    x = np.asarray(xyz,float)
    check(x.shape==(2,2,4,3) and np.isfinite(x).all() and np.all(x[...,2]>0.),'invalid optical points')
    return np.concatenate([x[...,:2]/x[...,2:],x[...,2:]],axis=-1)


def widths(values):
    x = np.array(values,dtype=float,copy=True)
    x[...,:2] *= x[...,2:]
    return 1000.*np.linalg.norm(x[...,0,:,:]-x[...,1,:,:],axis=-1)


def attribute(x,others):
    check(len(others)>=2,'insufficient repeats')
    centre = np.median(np.asarray(others),axis=0)
    bits = BITS.reshape(-1,2,2,2)
    selected = np.where(bits[:,:,:,None,[0,0,1]],x,centre)
    w = widths(selected)
    delta = np.median(w[:,0]-w[:,1],axis=1)
    weights = np.array([1./(8*comb(7,n)) for n in range(8)])
    phi = []
    for i in range(8):
        a = np.flatnonzero(BITS[:,i]==0)
        phi.append(float(weights[BITS[a].sum(1)]@(delta[a+(1<<i)]-delta[a])))
    check(abs(sum(phi)+delta[0]-delta[-1])<1.e-9,'contributions do not sum')
    return dict(estimated=float(delta[-1]),typical=float(delta[0]),components=phi,
                others=len(others),min_mm=float(delta.min()),max_mm=float(delta.max()))


def observe():
    groups = defaultdict(dict)
    rows = {}
    for name in TRIALS:
        for slot in SLOTS:
            k = name+'/'+slot
            _,_,d,_ = load_slot(name,slot)
            out = rows[k] = {}
            events = d['cycles'].get('2',{}).get('hold',{})
            for tag in KEYS:
                if tag not in events:
                    continue
                event = events[tag]
                reply = event['reply']
                m = reply['current']['measurement']
                check(m['rows']==[4,5,6,7] and m['pair']==[1,14] and
                      event['ids'][0]==d['hold']['arrival']['ids'][0],'different anchors')
                x = parts([np.asarray(r['facts']['xyz'])[:,[0,2]].transpose(1,0,2)
                           for r in (reply,reply['current'])])
                check(np.allclose(widths(x),[m['ref_mm'],m['cur_mm']],atol=1.e-9,rtol=0.),
                      'changed optical width')
                groups[slot,tag][k] = x
                out[tag] = dict(ids=event['ids'],tick=d[tag]['steps'],measure=m)
    for (slot,tag),group in groups.items():
        for k,x in group.items():
            item = rows[k][tag]
            item['optical'] = attribute(x,[a for n,a in group.items() if n!=k])
            check(abs(item['optical']['estimated']-item['measure']['e_out_mm'])<1.e-9,
                  'different measured change')
    return rows


def predict():
    start = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    rows = observe()
    check(start==plan(),'source change')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(key,entries,baseline):
    check(list(entries)==list(baseline),'missing view')
    out = {}
    if not entries:
        return out
    folder,files,d,_ = load_slot(*key.split('/'))
    check(sha(folder/'support.npz')==files[folder.name+'/support.npz'],'changed physical history')
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        nodes = z['nodes']
    for tag,item in entries.items():
        pair = nodes[[143,item['tick']-1]]
        points = compare(item['measure'],*pair)
        original = baseline[tag]
        check(points==original['physical'] and original['tick']==item['tick']
              and d['cycles']['2']['hold'][tag]['ids']==item['ids'],'unbound sample')
        out[tag] = dict(item['optical'],accepted=original['accepted'],ids=item['ids'],
                        geometry=sha256(pair.tobytes()).hexdigest(),material=points['width_deficit_mm'])
    return out


def summarize(rows):
    baseline = read(GROUP/'scores.json')
    check(list(rows)==list(baseline),'missing trial')
    groups = defaultdict(list)
    values = []
    for k,items in rows.items():
        check(list(items)==list(baseline[k]),'missing reading')
        for tag,r in items.items():
            b = baseline[k][tag]
            check(abs(r['estimated']-b['estimate_mm'])<1.e-9 and r['accepted']==b['accepted']
                  and r['material']==b['physical']['width_deficit_mm'] and len(r['components'])==8
                  and abs(sum(r['components'])+r['typical']-r['estimated'])<1.e-9
                  and r['min_mm']<=r['estimated']<=r['max_mm'],'unverified sensitivity')
            groups[k.split('/')[1]+'/'+tag].append(r)
            values.append(r)
    for group in groups.values():
        check(len(set(r['geometry'] for r in group))==1 and len(set(r['ids'][1] for r in group))==len(group)
              and all(r['others']==len(group)-1 for r in group),'different mechanics or repeated shot')

    def stats(views):
        z = np.asarray([r['components'] for r in views])
        def rms(a):
            return float(np.sqrt(np.mean(a*a)))
        return dict(n=len(views),mean_abs_mm=np.mean(abs(z),axis=0).tolist(),
                    ray_rms_mm=rms(z[:,::2].sum(1)),depth_rms_mm=rms(z[:,1::2].sum(1)),
                    observed_mae_mm=float(np.mean([abs(r['estimated']-r['material']) for r in views])),
                    typical_mae_mm=float(np.mean([abs(r['typical']-r['material']) for r in views])))
    return dict(slots=len(rows),groups=len(groups),unique_states=len({v['geometry'] for v in values}),
                all_views=stats(values),refused=stats([r for r in values if not r['accepted']]),
                by_group={k:stats(v) for k,v in groups.items()},labels=LABELS,
                authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed optical components')
    data = read(OUT/'predictions.json')
    check(data==observe(),'unreproduced components')
    known = read(GROUP/'scores.json')
    rows = {k:grade(k,v,known[k]) for k,v in data.items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report['all_views'],report['refused'],sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
