"""Paired optical border estimates from sealed unmarked closed WORK exposures. No control."""
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import run_phase4_review_pipeline as live
from run_phase4_review_pipeline import HOME,DATA,read,sha,emit,check,SLOTS
import phase4_closed_stage as original
import phase4_span_plane as sensor

ID = 'phase4_span_plane_v1'
OUT = DATA/ID
PINS = {
    "phase4_first_open_v1": "8a660db678252ad14cbf2007a1b39674b1c755fdfd5b67aeeb583a7b88b5de76",
    "phase4_station_open_v1": "c4205f520f71b60b08ed50e5f0d657f04e94615efa9f83b76cd30fd74f157e30",
    "phase4_first_advance_v2": "d1b0c7e9480eac4de57ae5599a60eb64f2b01c5f67f774875a36ca6c2e0d18af",
    "phase4_first_bite_v1": "93f21f60d11df9084ed73f740ab5f9fbd47cb0e41eefd0e6bc86833f31076884",
    "phase4_first_review_v1": "e635b7517bac608e6382432016888793304aaebaa8953d467522175e2d9356b6",
    "phase4_first_review_v2": "938a688a18d7ca2d6ac0248a4cd5c1ecfa97c9fc1bcc5f11beab4dc7d44958d9",
    "phase4_review_pipeline_v1": "d1ab1074a69ea43a4619f491567cec573fba95f80910e512fefbb0c86a88a54a"
}
TAGS = list(live.gate.PREFIX)
audit = live.prior.grade.audit


def registration():
    sources = read(HOME/live.ID/'registration.json')['acquisition_sources'].copy()
    paths = [Path(__file__),Path(sensor.__file__),Path(original.__file__),Path(sensor.stage.__file__),
             Path(sensor.fixed.__file__),Path(sensor.work.__file__),Path(sensor.window.__file__)]
    for k,pin in PINS.items():
        archive = HOME/k
        report = read(archive/'audit/summary.json')
        check(sha(archive/'audit/summary.json')==pin==sha(DATA/k/'audit/summary.json')
              and report['physical']==sha(DATA/k/'lock.json')==sha(archive/'lock.json')
              and report['scores']==sha(archive/'audit/scores.json') and
              report['lock']==sha(archive/'audit/lock.json'),'changed archived control')
        paths.extend(archive/f for f in ('lock.json','audit/summary.json','audit/scores.json','audit/lock.json'))
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'different reader or record')
    return dict(id=ID,sources=sources,controls=PINS,slots=SLOTS,order=TAGS,
                method='Existing development data only. Compare the native control and one affine depth '
                       'fit to each 7x16 ray patch on the two visible borders at six levels, independently. '
                       'Same pixels, exact original centre ray. At least 72 unique valid rays after '
                       'deduplication, original >85% support and spread <1.5 mm, <1.5 mm fit scatter '
                       'and <=0.35 mm change from measured median. Keep the original control even if '
                       'the fit refuses. Read each archived image exactly once in isolation. '
                       'Never supply previous frame values, actions, steps or structure to the estimator.',
                gates='All six older 4x8 series plus every observed closed image in the pipeline study. '
                      'Reproduce every original packet and preserve the native refusal count. Compare '
                      'each against the first optical reference in its own series. Require all fitted '
                      'distances to meet the original visible drift limits (absolute median 0.12 mm, '
                      'MAD 0.15 mm, worst point 0.40 mm) and all observations <=200 ms. '
                      'Challenge the same shift veto on each returned measurement by translating '
                      'either bank by +/-0.65 mm in camera depth against itself. All four injected '
                      'changes per measurement must stop. Synthetic coordinate controls only. No '
                      'mechanical slip detection claim, no override, no new motion or independent trial.',
                authority=False,qualification=False,new_families=0)


def manifest(study,name):
    folder = DATA/study/name
    lock = read(folder.parent/'lock.json')
    check(lock[name+'/run.json']==sha(folder/'run.json'),'changed frame ledger')
    log = read(folder/'run.json')
    tags = list(log['observations'])
    check(list(log['captures'])==tags==TAGS[:len(tags)] and tags and
          (study==live.ID or tags==TAGS),'missing archived WORK')
    return folder,lock,log


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    predictions = {}
    with (patch.dict(audit.host.packet.VIEWS,work=sensor.window.VIEW),
          sensor.channel(audit.archive.constants()) as reader):
        for study in PINS:
            group = predictions[study] = {}
            for name in SLOTS:
                folder,lock,log = manifest(study,name)
                rows = group[name] = {}
                reader.reset()
                for tag,meta in log['captures'].items():
                    pin = lock[name+'/'+tag+'.npz']
                    check(pin==meta['sha256'],'wrong frame')
                    arrays = audit.frame(folder,tag,pin)
                    start = perf_counter_ns()
                    call = reader.read(arrays)
                    packet = call['result']
                    control = live.entry.wall.route(packet)
                    elapsed = (perf_counter_ns()-start)*1.e-6
                    rows[tag] = dict(digest=packet['digest'],control=control,ms=elapsed,
                                     late=call['late'],span=packet.get('span'))
            print('processed',study,flush=True)
    check(plan==registration(),'changed analysis')
    emit(OUT/'predictions.json',predictions)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def drift(a,b):
    if a is None or b is None:
        return None
    x,y = (np.asarray(v,dtype=float)*1000. for v in (a,b))
    check(x.shape==y.shape==(2,6,3) and np.isfinite([x,y]).all(),'bad coordinate')
    change = np.linalg.norm(x[0]-x[1],axis=1)-np.linalg.norm(y[0]-y[1],axis=1)
    median = float(np.median(change))
    mad = float(np.median(abs(change-median)))
    distances = np.linalg.norm(y-x,axis=2)
    side,level = map(int,np.unravel_index(distances.argmax(),distances.shape))
    try:
        verified = original.shift(a,b)
    except ValueError:
        verified = None
    return dict(median_mm=median,mad_mm=mad,worst_mm=float(distances.max()),side=side,
                level=level,depth_change_mm=float(y[side,level,2]-x[side,level,2]),ok=verified is not None)


def inject(points):
    if points is None:
        return 0
    refused = 0
    for side in (0,1):
        for offset in (-.00065,.00065):
            moved = np.asarray(points,dtype=float).copy()
            moved[side,:,2] += offset
            refused += int(not drift(points,moved)['ok'])
    return refused


def compare(rows,log):
    check(list(rows)==list(log['observations']) and len({v['digest'] for v in rows.values()})==len(rows),
          'swapped exposures')
    ref = rows['reference']
    def fitted(row):
        return row['span']['borders'] if row['span'] else None
    result = {}
    for tag,row in rows.items():
        control = row['control']
        original_row = log['observations'][tag]
        matched = (control==original_row['call']['result'] and control.get('bound') is True
                   and row['digest']==original_row['digest']==control['digest'])
        earlier = drift(ref['control'].get('borders'),control.get('borders'))
        now = drift(fitted(ref),fitted(row))
        quality = row['span']['quality'] if row['span'] else []
        result[tag] = dict(matched=matched,ms=row['ms'],timely=not row['late'] and 0.<row['ms']<=200.,
                           original=earlier,fitted=now,controls=inject(fitted(row)),
                           refusal=original_row.get('refusal'),accepted=original_row['consumed'],
                           min_samples=min((q['n'] for q in quality),default=None),
                           max_change_mm=max((abs(q['change_mm']) for q in quality),default=None))
    return result


def summary(groups):
    check(list(groups)==list(PINS) and all(list(v)==SLOTS for v in groups.values()),'incomplete batches')
    series = [seq for name,group in groups.items() for seq in group.values()]
    check(all(list(s)==TAGS[:len(s)] and s for s in series) and all(len(s)==8 for s in series[:-4]),
          'incomplete archived order')
    flat = [v for seq in series for v in seq.values()]
    result = dict(episodes=len(series),frames=len(flat),matched=sum(r['matched'] for r in flat),
                  timely=sum(r['timely'] for r in flat),max_ms=max(r['ms'] for r in flat),
                  controls=sum(r['controls'] for r in flat),authority=False,qualification=False,new_families=0)
    for key in ('original','fitted'):
        available = [r[key] for r in flat if r[key] is not None]
        result[key] = dict(available=len(available),ok=sum(r['ok'] for r in available),
                           worst_mm=max((r['worst_mm'] for r in available),default=None))
    n = len(flat)
    result['passed'] = (result['timely']==result['matched']==result['fitted']['ok']==n
                        and result['controls']==4*n)
    return result


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and registration()==read(OUT/'start.json'),'changed predictions')
    predictions = read(OUT/'predictions.json')
    scores = {k:{name:compare(rows,manifest(k,name)[2]) for name,rows in group.items()}
              for k,group in predictions.items()}
    stats = summary(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print(stats,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
