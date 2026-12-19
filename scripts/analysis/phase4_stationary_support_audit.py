"""Re-test a stationary support hypothesis against original pairs and all fresh synchronized checks."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
import phase4_stationary_support as eye
import phase4_third_fixture_optics as reader
import phase4_global_change_audit as prior
from phase4_global_change_audit import ROOT,HOME,DATA,SLOTS,read,sha,emit,check,lock,NEW
import phase4_jaw_origin_audit as jaw

ID = 'phase4_stationary_support_v1'
OUT = DATA/ID
LIVE = 'phase4_dual_confirmation_v1'
LOCAL = 'phase4_visible_strip_v1'
PINS = {prior.ID:'93a608f3177c5b1103b85d6373dd95c678ab0e90b2fb2c5bb47bd1a2246fdcb6',
        NEW:'0d43596af1c4249abc36f5171eaf872d2a88577f51448d103e0909d993e486c9',LOCAL:'7a68ef109a171d2fbb52ae307eca41dada7550ec4c09f1f7313eccdc63d42cbd'}
PROTOCOL = ROOT/'config/task'/(LIVE+'.json')
PIN = '270c793fbd415686fc2b232a62651b46697c70b5f1affedf2b9d8c6e77cb95d9'


def directory(group):
    return HOME/group/'fixture' if group==NEW else HOME/group


def plan():
    check(sha(PROTOCOL)==PIN,'different motion protocol')
    for k,pin in PINS.items():
        folder = directory(k)
        check(sha(folder/'summary.json')==pin and sha(folder/'scores.json')==read(folder/'summary.json')['scores'],
              'unverified historical pairs')
    paths = [PROTOCOL,Path(__file__),*(Path(m.__file__) for m in (
            eye,eye.uncertainty,reader,reader.jaw,reader.strip,reader.depth,prior,jaw,prior.material))]
    return dict(id=ID,parents=PINS,active=LIVE,radii=read(PROTOCOL)['radii'],
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},methods=list(eye.METHODS),
        design='Post-hoc development diagnostic. Retain every synchronized view from all 104 existing '
        'pairs and every co-timed recovery, closed approach and closed return of the four matched runs. '
        'Treat the five calibration cohorts as development. The other cohorts and prior stops have '
        'already been inspected. Do not call this qualification. Local hypothesis requires a common '
        'three-row support and normal jaw-axis and visible-strip transverse readings. Full-width test '
        'uses only frozen radii and simultaneous motion. Joint requires both and all six individual '
        'side readings quiet to exclude canceling motion. Test missing branches. Independently grade '
        'all three loaded chords and park-relative full change. For the fresh runs also check each '
        'physical arm relative to its parked pose. Report false stationary evidence, nondecisions, '
        'paired confirmability, and eligibility at the third-stage stops. No new action or veto override.')


def assess(pair,local,radii):
    verdict = eye.evidence(pair,local,radii)
    # The original aperture limits still apply. No negative control may appear stationary.
    for k in eye.LOCAL:
        missing = dict(local)
        missing[k] = dict(rows=[],mm=None,mad=None,action='missing')
        check(not eye.evidence(pair,missing,radii)['consistent']['joint'],'missing local evidence accepted')
    for k in eye.uncertainty.SOURCES:
        for i in (0,1):
            incomplete = dict(pair)
            sides = list(pair[k]['sides'])
            sides[i] = None
            incomplete[k] = dict(sides=sides,mm=None,state='unresolved')
            check(not eye.evidence(incomplete,local,radii)['consistent']['joint'],'missing arm accepted')
    return dict(verdict,local=local,negative_controls=8)


def historical(radii):
    archive = {k:read(directory(k)/'scores.json') for k in PINS}
    outputs = {}
    for group,cases in archive[prior.ID].items():
        result = outputs[group] = {}
        for name,record in cases.items():
            views = result[name] = []
            for j,row in enumerate(record['frames']):
                ids = [record['images'][0],record['images'][3+2*j]]
                if group==NEW:
                    entry = archive[NEW][name]['views']['third_fixture']
                    check(ids==entry['images'] and row['tick']==475,'changed third-park pair')
                else:
                    q = archive[LOCAL][group][name]
                    candidates = [(n,f) for n,f in enumerate(q['frames']) if f['tick']==row['tick']]
                    (index,entry), = candidates
                    check(ids==[q['images'][0],q['images'][index+1]],'different image alignment')
                local = {k:entry['methods'][k] for k in eye.LOCAL}
                views.append(dict(tick=row['tick'],images=ids,**assess(row['results'],local,radii)))
    return outputs


def start():
    setup = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',setup)
    emit(OUT/'predictions.json',historical(setup['radii']))
    check(setup==plan(),'changed analysis')
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def local_pair(root,files,d,tag):
    ref = d['observations']['arrival']['call']['result']
    arrays = dict(axes=np.array([ref['u'],ref['v']]),half=np.asarray(ref['half_mm']))
    for i,name in enumerate(('arrival',tag)):
        rgb,depth,valid,stations = jaw.load(root,files,d,name)
        if i:
            stations = stations.copy()
            stations[:,0] = 0.
        for k,x in zip(reader.jaw.FIELDS,(rgb,depth,valid,stations),strict=True):
            arrays[k+'_'+str(i)] = x
    buf = BytesIO()
    np.savez(buf,**arrays)
    proc = subprocess.run([sys.executable,'-I','-B',str(Path(reader.__file__).resolve())],
                          input=buf.getvalue(),capture_output=True,timeout=120)
    check(proc.returncode==0,proc.stderr[-720:].decode(errors='replace'))
    result = json.loads(proc.stdout)
    check(result['images']==[ref['digest'],d[tag]['digest']] and not result['authority'] and
          result['negatives']==2,'different current shutter')
    return {k:result['methods'][k] for k in eye.LOCAL}


def live_setup(pin):
    folder = DATA/LIVE
    dual = folder/'dual'
    check(sha(dual/'lock.json')==pin and read(dual/'lock.json')==lock(dual)
          and read(dual/'start.json')['physical']==sha(folder/'lock.json')
          and read(dual/'start.json')['config']==read(PROTOCOL)
          and read(OUT/'start.json')==plan() and read(OUT/'lock.json')==lock(OUT),'changed visual seal')
    return dict(parent=sha(OUT/'lock.json'),dual=pin,physical=sha(folder/'lock.json'),id=LIVE)


def predict(pin):
    folder = DATA/LIVE
    out = OUT/'paired'
    cfg = live_setup(pin)
    check(not (folder/'recovery/scores.json').exists(),'previous mechanical comparison')
    out.mkdir(exist_ok=False)
    emit(out/'start.json',cfg)
    data = read(folder/'dual/predictions.json')
    files = read(folder/'lock.json')
    rows = {}
    for name,obs in data.items():
        p = folder/name
        check(sha(p/'run.json')==files[name+'/run.json'],'different source')
        d = read(p/'run.json')
        rows[name] = []
        for k,v in obs.items():
            local = local_pair(p,files,d,k)
            t = v['view']
            ids = t['images']
            check(ids[3]==d[k]['digest'] and ids[4]==d[v['wide']]['digest'],'wrong sensor pair')
            rows[name].append(dict(tag=k,tick=d[k]['steps'],images=[ids[0],ids[3]],
                              **assess(t['measurements'],local,read(PROTOCOL)['radii'])))
        print('observed',name,len(rows[name]),flush=True)
    check(live_setup(pin)==cfg,'changed inputs')
    emit(out/'predictions.json',rows)
    emit(out/'lock.json',lock(out))
    print('seal',sha(out/'lock.json'),flush=True)


def validate(x,relative,absolute,arms=None):
    check(not x['authority'] and x['negative_controls']==8 and list(x['consistent'])==list(eye.METHODS)
          and x['consistent']['joint']==(all(x['consistent'][k] for k in ('width','local')) and
                                        x['stationary']),'wrong optical hypothesis')
    expected = dict(full_change=relative['full']['action']=='in_band',
                    **{k:v['action']=='in_band' for k,v in absolute.items()})
    if arms is not None:
        check(np.isfinite(arms).all() and len(arms)==2,'invalid actual motion')
        expected['arms'] = all(abs(v)<=.12 for v in arms)
    return dict(x,required=expected,reference=all(expected.values()))


def stats(rows):
    n = sum(x['reference'] for x in rows)
    metrics = {}
    for method in eye.METHODS:
        accepted = [x for x in rows if x['consistent'][method]]
        correct = sum(x['reference'] for x in accepted)
        metrics[method] = dict(consistent=len(accepted),true=correct,false=len(accepted)-correct,missed=n-correct)
    return dict(n=len(rows),normal=n,non_normal=len(rows)-n,metrics=metrics,
                negative_controls=sum(x['negative_controls'] for x in rows))


def summarize(rows):
    check(list(rows)==[*prior.GROUPS,NEW,LIVE] and all(list(r)==list(SLOTS) for r in rows.values()),
          'missing series')
    def flatten(groups):
        return [x for k in groups for vs in rows[k].values() for x in vs]
    hist = flatten([*prior.GROUPS,NEW])
    fresh = flatten([LIVE])
    stage = [x for x in fresh if x['tag']=='third_stage']
    confirmations = [v[-2:] for items in rows[LIVE].values()
                     if (v:=[x for x in items if x['tag'].startswith('recovery_')]) and
                     len(v)>=2 and v[-1]['transition']=='COMPLETE']
    for seq in confirmations:
        check(seq[0]['tick']+1==seq[1]['tick'] and seq[0]['transition']=='CONFIRM_SECOND_READ',
              'different confirmation')
    check(len(hist)==104,'wrong paired population')
    return dict(groups={k:stats(flatten([k])) for k in rows},history=stats(hist),live=stats(fresh),
        stage=stats(stage),confirmations=len(confirmations),
        consistent_confirmations=sum(all(x['consistent']['joint'] and x['reference'] for x in seq)
                                     for seq in confirmations),
        independent_trials=0,authority=False,qualification=False,autonomous_completions=0)


def score(pin,paired):
    folder = OUT/'paired'
    live = DATA/LIVE/'dual'
    setup = read(folder/'start.json')
    check(setup==live_setup(setup['dual']) and sha(folder/'lock.json')==pin
          and read(folder/'lock.json')==lock(folder) and sha(live/'summary.json')==paired
          and sha(live/'scores.json')==read(live/'summary.json')['scores']
          and read(live/'summary.json')['lock']==setup['dual'] and not (OUT/'scores.json').exists(),
          'unverified inputs')
    previous = read(OUT/'predictions.json')
    reference = read(directory(prior.ID)/'scores.json')
    check(previous==historical(read(PROTOCOL)['radii']),'changed comparison')
    records = {}
    for group,table in previous.items():
        records[group] = {}
        for name,items in table.items():
            frames = reference[group][name]['frames']
            records[group][name] = [validate(x,y['relative'],y['absolute'])
                                    for x,y in zip(items,frames,strict=True)]
    records[LIVE] = {}
    actual = read(live/'scores.json')
    for name,entries in read(folder/'predictions.json').items():
        observed = actual[name]['rows']
        verified = records[LIVE][name] = []
        for x,y in zip(entries,observed,strict=True):
            check(x['tag']==y['tag'] and x['tick']==y['tick'] and x['images'][1]==y['images'][0],
                  'different late measurement')
            v = validate(x,y['relative'],y['loaded'],y['inward_mm'])
            verified.append(dict(v,transition=y.get('transition'),baseline=y['local']))
    report = summarize(records)
    check(live_setup(setup['dual'])==setup and read(folder/'lock.json')==lock(folder),'changed evidence')
    emit(OUT/'scores.json',records)
    emit(OUT/'summary.json',dict(report,lock=sha(OUT/'lock.json'),fresh=pin,paired=paired,
                               scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--start',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score',nargs=2)
    args = parser.parse_args()
    if args.start:
        start()
    elif args.predict:
        predict(args.predict)
    else:
        score(*args.score)
