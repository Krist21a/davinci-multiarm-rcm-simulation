"""Pair native optical uncertainty with independent jaw motion before physical scoring."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_corner_depth_audit as prior
from phase4_corner_depth_audit import ROOT,HOME,DATA,read,sha,check,emit,lock,TARGET,SLOTS
import phase4_bilateral_warning as warning
import phase4_signed_reserve as fixed
import phase4_pull_cadence as material

ID = 'phase4_bilateral_warning_v1'
OUT = DATA/ID
HISTORY = 'phase4_global_change_v1'
EXTRA = {
    'phase4_direction_high_v1':'3f4d7b335ce2d9e0f33eb30fea438336780af030757161e9d8749d757946d92c',
    'phase4_direction_low_v1':'0be86177299cd243896838e7148c5e2243d35a6f5bc6f4de95d80ad80d3d82e7',
    'phase4_reversal_high_v1':'592f51c4b5478f93100cad7fa019590549d6fdc563e9b3a26967d760fad5b340',
    'phase4_reversal_low_v1':'31fb2fa8a8105ca754cbdaeb4fc088d5381a1ceaccdcac0f10f521dcd3284611'}
INPUTS = {prior.ID:'40b527b5703551b3500ed45d9f3f591614eae37efa7e99372d58f71eafee1c95',
          HISTORY:'93a608f3177c5b1103b85d6373dd95c678ab0e90b2fb2c5bb47bd1a2246fdcb6',
          TARGET+'/dual':'beb1800fe3ffbde7f809240d55bbe39db2970b061b99c483edfcb6e78a293074',
          **{k+'/field':v for k,v in EXTRA.items()}}
METHODS = ('recorded','paired','bilateral','returning')
UNKNOWN = warning.UNKNOWN


def plan():
    prior.plan()
    for path,pin in INPUTS.items():
        a,b = HOME/path,DATA/path
        s = read(a/'summary.json')
        check(sha(a/'summary.json')==pin==sha(b/'summary.json') and
              sha(a/'lock.json')==s['lock']==sha(b/'lock.json') and read(a/'lock.json')==lock(b),
              'changed paired input')
        if path.endswith('/field'):
            check(sha(a.parent/'lock.json')==s['physical']==sha(b.parent/'lock.json'),'changed controls')
    paths = [Path(__file__),*(Path(m.__file__) for m in (warning,warning.signed,warning.signed.interval,
             prior,prior.eye,material,fixed)),ROOT/'scripts/vision/phase4_approach_interval_reader.py']
    return dict(id=ID,observations=INPUTS,controls=EXTRA,methods=list(METHODS),
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                radii=fixed.RADII,limits=fixed.LIMITS,authority=False,qualification=False,independent_trials=0,
                design='Retrospective shadow test following the local false quiets. Pair the 138 '
                'archived local forecasts with same-exposure separation and add all 80 HD observations '
                'of the four opposing approach cohorts. Keep missing wide exposures unknown. '
                'No new calibration. Use existing separation masks, radii and causal signed return rule. '
                'Evaluate independent primary jaw widening above 0.12 mm against each loaded local '
                'width. An alert never authorizes motion and does not measure slip. Compare recorded '
                'local classification, all joint readings, then also require Euclidean agreement and '
                'both primary sides separately, then restrict to a decreasing return after inward. '
                'Every non-missing prediction requires full optical concurrence. Check left, right '
                'and full widths versus loading and full width versus park. Count any contradiction '
                'as failure, including all repeated frames. Report unpaired, target conflicts, lost '
                'correct labels and duplicate states. A new shadow trial needs both target conflicts '
                'diagnosed correctly, no incorrect decisions, and no losses on prior correct two-view '
                'classifications. No control path, HD veto override or resumption.')


def pack(local,pair,channels):
    methods = local['prediction']['methods']
    return dict(images=local['images'],pair=pair,local=local['recorded'],transverse=local['transverse'],
                joint=methods['joint']['label'],spatial=methods['spatial']['label'],
                channels=None if pair is None else {k:channels[k] for k in warning.SOURCES})


def combine(group,seq,views):
    samples = []
    if group==TARGET:
        for i,item in enumerate(seq):
            d = views['recovery_'+str(i)]['view']
            check(not d['authority'] and d['missing']==4,'different wide process')
            samples.append(pack(item,d['images'],d['measurements']))
    else:
        ids,obs = views['images'],views['observations']
        check(not views['authority'] and len(ids)==3+2*len(obs) and len(obs)<=len(seq)
              and views['unpaired']==['recovery_'+str(i) for i in range(len(obs),len(seq))],
              'missing scheduled evidence')
        for i,item in enumerate(seq):
            if i<len(obs):
                check(obs[i]['missing']==4,'lost masking check')
                samples.append(pack(item,ids[:3]+ids[3+2*i:5+2*i],obs[i]['results']))
            else:
                samples.append(pack(item,None,None))
    return dict(samples=samples,decisions=warning.evidence(samples,fixed.RADII,fixed.LIMITS))


def predict(cfg):
    local,legacy,dual = (read(DATA/x/'predictions.json') for x in (prior.ID,HISTORY,TARGET+'/dual'))
    records = {}
    for group in [*prior.PINS,*EXTRA]:
        batch = records[group] = {}
        if group in EXTRA:
            p = DATA/group
            f = read(HOME/group/'lock.json')
            raw = read(p/'field/predictions.json')
        for name in SLOTS:
            if group in EXTRA:
                seq = prior.optical(p/name,f,raw[name]['hd'])
                views = raw[name]['separation']
            else:
                seq = local[group][name]
                views = dual[name] if group==TARGET else legacy[group][name]
            batch[name] = combine(group,seq,views)
    check(cfg==plan(),'changed cohort')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(records):
    rows = []
    for group,batch in records.items():
        p = HOME/group
        folder = p/('field' if group in EXTRA else prior.PINS[group][0])
        s = read(folder/'summary.json')
        check(sha(folder/'scores.json')==s['scores'] and sha(p/'lock.json')==s['physical'],'changed witness')
        witness = read(folder/'scores.json')
        manifest = read(p/'lock.json')
        for slot,r in batch.items():
            check(r['decisions']==warning.evidence(r['samples'],fixed.RADII,fixed.LIMITS),'changed evidence')
            key = slot+'/support.npz'
            path = DATA/group/key
            check(sha(path)==manifest[key],'changed material')
            with np.load(path,allow_pickle=False) as a:
                nodes = a['nodes']
            check(sha(path)==manifest[key] and nodes.shape[1:]==(14,24,3),'incomplete support')
            shots = witness[slot]['field']['hd'] if folder.name=='field' else witness[slot]['recovery']['shots']
            for i,(sample,decision,shot) in enumerate(zip(r['samples'],r['decisions'],shots,strict=True)):
                t = shot['tick']
                check(353<t<=len(nodes) and (folder.name!='field' or shot['digest']==sample['images'][1])
                      and manifest[slot+'/recovery_'+str(i)+'.npz']==sha(DATA/group/slot/('recovery_'+str(i)+'.npz')),
                      'unmatched image')
                start,park,current = nodes[143],nodes[352],nodes[t-1]
                geometry = sha256(np.stack((start,park,current)).tobytes()).hexdigest()
                spans = material.spans(start,current)
                spans['change'] = material.spans(park,current)['full']
                rows.append(dict(group=group,slot=slot,tick=t,geometry=geometry,
                                 values={k:v['mm'] for k,v in spans.items()},
                                 labels={k:v['action'] for k,v in spans.items()},
                                 sample=sample,decision=decision))
    return rows


def summarize(rows):
    check(len(rows)==218 and list(dict.fromkeys(x['group'] for x in rows))==[*prior.PINS,*EXTRA],
          'missing cohort')
    for group in [*prior.PINS,*EXTRA]:
        for slot in SLOTS:
            seq = [x for x in rows if x['group']==group and x['slot']==slot]
            check(seq and [x['tick'] for x in seq]==sorted({x['tick'] for x in seq}) and
                  warning.evidence([x['sample'] for x in seq],fixed.RADII,fixed.LIMITS)==
                  [x['decision'] for x in seq],'missing, stale or changed views')
    paired = [x for x in rows if x['decision'] is not None]
    alerts = {}
    for j,side in enumerate(('left','right')):
        wanted = [x for x in paired if x['labels'][side]=='overstretch_veto']
        detected = [x for x in paired if x['decision']['warnings'][j]]
        correct = [x for x in detected if x in wanted]
        alerts[side] = dict(positive=len(wanted),found=len(correct),false_alerts=len(detected)-len(correct),
                            distinct_positive=len({x['geometry'] for x in wanted}),
                            unknown=sum(x['decision']['warnings'][j] is None for x in paired))
    result = {}
    def matches(row,method):
        return set(row['labels'].values())=={row['decision'][method]}
    for method in METHODS:
        valid = [x for x in paired if x['decision'][method]!=UNKNOWN]
        failures = [x for x in valid if not matches(x,method)]
        lost = sum(matches(x,'recorded') and not matches(x,method) for x in paired)
        target = [x for x in paired if x['group']==TARGET and x['slot'] in ('probe_0_0','probe_1_0')
                  and x['tick']==(464 if x['slot']=='probe_0_0' else 483)]
        check(len(target)==2,'missing targets')
        result[method] = dict(correct=len(valid)-len(failures),errors=len(failures),
            lost=lost,unknown=len(paired)-len(valid),material=len({x['geometry'] for x in valid}),
            false_quiet=sum(x['decision'][method]=='in_band' for x in failures),
            wrong_pull=sum(x['decision'][method]=='would_pull' for x in failures),
            additional_controls=sum(x['group'] in EXTRA for x in valid),
            extra_errors=sum(x['group'] in EXTRA for x in failures),
            targets=[dict(slot=x['slot'],tick=x['tick'],label=x['decision'][method],
                          correct=matches(x,method),values=x['values']) for x in target],
            eligible=not failures and not lost and all(matches(x,method) for x in target))
    return dict(observations=len(rows),paired=len(paired),unpaired=len(rows)-len(paired),
                unique_material=len({x['geometry'] for x in paired}),
                unique_images=len({tuple(x['sample']['pair']) for x in paired}),
                alerts=alerts,results=result,candidates=[k for k,v in result.items() if v['eligible']],
                authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed or repeated')
    rows = grade(read(OUT/'predictions.json'))
    result = summarize(rows)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
    emit(OUT/'scores.json',dict(records=rows))
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(cfg,sys.argv[2])
