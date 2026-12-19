"""Cross-stage test of wide-view immobility. Never infer support from a stationary instrument."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

import phase4_static_retry_audit as test
from phase4_static_retry_audit import DATA,ROOT,HOME,dual,check,sha,read,emit,lock,eye,previous

ID = 'phase4_stationarity_transfer_v1'
OUT = DATA/ID
SOURCE = 'phase4_stage_support_v2'
PEAK = 'phase4_stationary_peaks_v1'
FRESH = test.ID+'/review_v2'
PINS = {SOURCE:'bc35a628c0a06c04d687ff43fa11fd8b30691fc6dfacb507fe4b6588ad0c86bd',
        PEAK:'4ad6fdca6527eb72312f86cf8d333a89b84e0ec58b69978f1de3b7383a5007d2',FRESH:'a0ac415213ad1ff96d751547329adfa587dca87d526c6a9a3580c58779642849'}
METHODS = ('center','bracket')
STAGE = 'phase4_stage_views_v1'


def plan():
    for group,pin in PINS.items():
        p = HOME/group
        check(sha(p/'summary.json')==pin==sha(DATA/group/'summary.json') and
              read(p/'summary.json')['scores']==sha(p/'scores.json')==sha(DATA/group/'scores.json'),
              'unbound historical evidence')
    archive = read(HOME/SOURCE/'scores.json')
    groups = list(archive)[:-1]
    check(len(groups)==8 and list(archive)[-1]==STAGE,'unexpected dataset')
    pairs = {g:{n:[dict(tick=x['tick'],ids=x['wide']) for x in seq] for n,seq in archive[g].items()}
             for g in groups}
    pins = {g:sha(HOME/g/'lock.json') for g in pairs}
    check(sum(len(q) for group in pairs.values() for q in group.values())==104 and
          all(sha(DATA/g/'lock.json')==v for g,v in pins.items()),'wrong cohort')
    paths = [Path(__file__),*(Path(m.__file__) for m in (test,previous,dual,eye.peak,
             eye.peak.change,eye.peak.shaft))]
    return dict(id=ID,parents=PINS,pairs=pairs,physical=pins,methods=list(METHODS),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Before running the stillness readers on eight archived groups, compare both fixed methods '
        'without tuning. Previously scored positions and support, unseen here for peak transfer. Obtain '
        '104 original wide pairs and report duplicate pairs separately. Physical motion is evaluated '
        'after optical seal. Use the original fixture readback accuracy of 0.01 mm to distinguish a '
        'fixed endpoint from nonzero net movement. Also report displaced-then-returned tools separately. '
        'No movement inference from missing features. Recalculate the fresh right-only comparison and '
        'the two previous peak batches separately as seen development sets. A candidate for stationary '
        'review must retain both fresh original starts, reject all four fresh disturbances, reject every '
        'net displacement above readback accuracy in the eight groups, and cover a majority of truly '
        'fixed records. Never turn a stationary result into a support or cut authorization.',
        pose_accuracy_mm=.01,authority=False,qualification=False,independent_trials=0)


def observe(group,n,schedule):
    root = DATA/group/n
    files = read(root.parent/'lock.json')
    d = read(dual.evidence(root,files,'run.json'))
    axes = d['observations']['arrival']['call']['result']
    check(axes['bound'] and axes['observed'] and axes['digest']==d['observations']['arrival']['digest'],
          'unverified optical frame')
    def view(digest):
        (name,) = [k for k,q in d.items() if isinstance(q,dict) and q.get('digest')==digest]
        packet = d[name]
        check(packet['sha256']==files[n+'/'+name+'.npz'] and packet['before']==packet['after'],
              'unverified exposure')
        tick = packet.get('instant',packet)
        return tick.get('tick',tick.get('steps')),dual.image(root,files,name,digest)
    t,base = view(schedule[0]['ids'][0])
    rows = []
    for x in schedule:
        tick,now = view(x['ids'][1])
        check(x['ids'][0]==schedule[0]['ids'][0] and t<tick==x['tick'],'wrong reference')
        witness = eye.peak.observe(base,now,np.asarray(axes['u'],float))
        check(witness['images']==x['ids'],'changed optical inputs')
        rows.append(dict(x,origin=t,witness=witness))
    return rows


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    rows = {}
    for g,cases in spec['pairs'].items():
        rows[g] = {n:observe(g,n,schedule) for n,schedule in cases.items()}
        print('replayed',g,flush=True)
    check(plan()==spec,'changed replay')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def category(displacement,excursion):
    check(0.<=displacement<=excursion and np.isfinite(excursion),'invalid motion')
    return 'moved' if displacement>.01 else 'returned' if excursion>.01 else 'fixed'


def measurement(x):
    q = x['witness']
    a = eye.peak.screen(q['pairs'],np.asarray(q['axis']))
    check(q['negative_controls']==4 and q['ms']>0. and x['ids']==q['images'] and
          all(q[k]==v for k,v in a.items()) and not a['authority'],'changed peak estimate')
    return {k:q[k] for k in METHODS}


def physical(group,n,seq,archive):
    root = DATA/group/n
    files = read(root.parent/'lock.json')
    with np.load(dual.evidence(root,files,'support.npz'),allow_pickle=False) as packet:
        poses,u = packet['tcp'],packet['u']
    rows = []
    for x,y in zip(seq,archive,strict=True):
        j,t = x['origin']-1,x['tick']-1
        delta = (poses[j:t+1,:,:,3]-poses[j,:,:,3])*1000.
        dist = np.linalg.norm(delta,axis=2)
        arms = (delta[-1]@u)*[1.,-1.]
        check(y['tick']==t+1 and y['wide']==x['ids'] and np.allclose(y['arms'],arms,atol=1.e-6,rtol=0.),
              'different physical endpoint')
        peak,end = float(dist.max()),float(dist[-1].max())
        rows.append(dict(x,history=sha256(poses[j:t+1].tobytes()).hexdigest(),arms=arms.tolist(),
                    excursion=peak,displacement=end,state=category(end,peak),tests=measurement(x),
                    support=y['reference']))
    return rows


def metrics(rows):
    groups = {}
    for kind in ('fixed','moved','returned'):
        selection = [x for x in rows if x['state']==kind]
        groups[kind] = dict(n=len(selection),**{k:sum(x['tests'][k] for x in selection) for k in METHODS},
              abnormal_support=sum(not x['support'] for x in selection),
              bracket_with_abnormal_support=sum(not x['support'] and x['tests']['bracket'] for x in selection))
    return dict(groups,n=len(rows),unique_pairs=len({tuple(x['ids']) for x in rows}),
           distinct_paths=len({x['history'] for x in rows}),
           missing=sum(any(not s['observed'] for s in x['witness']['sides'].values()) for x in rows),
           within_200_ms=sum(x['witness']['ms']<=200. for x in rows))


def seen():
    old = read(HOME/PEAK/'scores.json')
    new = read(HOME/FRESH/'scores.json')
    result = {}
    for name,groups in (('old',[old[STAGE]]),('recovered',[g for k,g in old.items() if k!=STAGE])):
        rows = [(x['group']=='hold' or x['tick']==515,x['observation']) for g in groups
                for seq in g.values() for x in seq]
        result[name] = {k:dict(fixed=sum(a and b[k] for a,b in rows),moving=sum(not a and b[k] for a,b in rows),
                          n_fixed=sum(a for a,b in rows),n_moving=sum(not a for a,b in rows)) for k in METHODS}
    fresh = [x for q in new.values() for x in q['rows']]
    result['fresh'] = {}
    for k in METHODS:
        def positive(x):
            return all(s['peaks'][k] for s in x['shots'])
        result['fresh'][k] = dict(fixed=sum(x['tick']==515 and positive(x) for x in fresh),
                 moving=sum(x['tick']!=515 and positive(x) for x in fresh),
                 n_fixed=sum(x['tick']==515 for x in fresh),n_moving=sum(x['tick']!=515 for x in fresh))
    return result


def summarize(rows,spec):
    check(list(rows)==list(spec['pairs']) and spec['pose_accuracy_mm']==.01,'wrong motion cohort')
    flat = []
    groups = {}
    for g,cases in rows.items():
        check(list(cases)==list(spec['pairs'][g]),'wrong trial order')
        for n,seq in cases.items():
            for x,y in zip(seq,spec['pairs'][g][n],strict=True):
                check(x['tests']==measurement(x) and x['ids']==y['ids'] and x['tick']==y['tick']
                      and x['state']==category(x['displacement'],x['excursion'])
                      and max(map(abs,x['arms']))<=x['displacement']+1.e-6,'changed comparison')
        subset = [x for seq in cases.values() for x in seq]
        groups[g] = metrics(subset)
        flat.extend(subset)
    totals = metrics(flat)
    existing = seen()
    unique = {}
    for x in flat:
        key = tuple(x['ids'])
        check(key not in unique or unique[key]['tests']==x['tests'],'duplicate disagrees')
        unique.setdefault(key,x)
    good = {k:existing['fresh'][k]['fixed']==2 and existing['fresh'][k]['moving']==0
            and totals['moved']['n']>0 and totals['moved'][k]==0 and totals['fixed'][k]*2>totals['fixed']['n']
            for k in METHODS}
    return dict(groups=groups,totals=totals,unique=metrics(list(unique.values())),development=existing,
                candidate=good,negative_controls=len(flat)*4,authority=False,qualification=False,
                independent_trials=0,autonomous_completions=0)


def score(pin):
    spec = plan()
    check(read(OUT/'start.json')==spec and sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed optical inputs')
    archive = read(HOME/SOURCE/'scores.json')
    pred = read(OUT/'predictions.json')
    rows = {g:{n:physical(g,n,seq,archive[g][n]) for n,seq in group.items()} for g,group in pred.items()}
    result = summarize(rows,spec)
    check(plan()==spec and lock(OUT)==read(OUT/'lock.json'),'changed data')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict',action='store_true')
    mode.add_argument('--score')
    args = parser.parse_args()
    predict() if args.predict else score(args.score)
