"""Calibrate once on older wide images, then check bilateral projected distances on passive stops."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_wide_curve_replay as control
from phase4_wide_curve_replay import ROOT,rig,sha,read,require,KEYS,prior,summarize
from phase4_native_gap_replay import emit,RECORD,optics,load,observation
import phase4_wide_axis as axis

ID = 'phase4_wide_axis_v1'
OUT = rig.DATA/ID
HOME = ROOT/'validation/task'/control.ID
PIN = '8ea6930edfa3ca9aae1e7cebb4cb944ec95aeee46e2fe1784e100816cc9c1551'
STATION = ROOT/'validation/task/phase4_station_v1/registration.json'
RAW = rig.OLD/'phase4-station01'
STATION_PIN = 'ed8baff1de4c299dc4e5ade709e7dbd62fa030d4d5d4ee99387aa3b3b33f3a5f'


def registration():
    proof = read(HOME/'summary.json')
    require(sha(STATION)==STATION_PIN and sha(HOME/'summary.json')==PIN==sha(control.OUT/'summary.json')
            and sha(HOME/'lock.json')==proof['lock'] and sha(HOME/'scores.json')==proof['scores']
            and sha(HOME/'start.json')==read(HOME/'lock.json')['start'] and proof['surface_passed']
            and proof['accurate']==8 and not proof['passed'],'changed curved comparison')
    with patch.multiple(prior,sensor=control.sensor,registration=control.registration,OUT=control.OUT):
        prior.verified(proof['lock'])
    sources = [Path(__file__),Path(axis.__file__),Path(control.__file__),STATION,
               *(HOME/k for k in ('start.json','lock.json','summary.json','scores.json'))]
    previous = read(HOME/'start.json')
    frames = {n:r['views'][0]['views'][0] for n,r in read(STATION)['ledger'].items()}
    require(list(frames)==prior.paired.NAMES and all(f['pose']==[0,4.5,.088]
            and f['K']==list(prior.trial.host.K) and sha(RAW/n/'station'/f['file'])==f['sha256']
            for n,f in frames.items()),'invalid station camera')
    return dict(id=ID,prior=PIN,slots=rig.NAMES,keys=KEYS,station=frames,
                sources=dict(previous['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in sources}),
                criteria=previous['criteria'],scope=previous['scope'],design=previous['design'],
                method='Post-hoc development using the same 40 inspected frames. Before reading those images '
                       'fit one inverse-depth slope and far edge per uncut native pilot wide exposure, take '
                       'the median of the four coefficients. No labels, per-slot parameters or tuning. '
                       'All current wide detections must reproduce the curved reader exactly. Project '
                       'each bank onto the one fixed optical axis, with <=1 mm disagreement against its '
                       'own measured 3D chord. Preserve both original raw estimates and refusals. The new '
                       'projected lengths and derived distances must independently pass all the same range '
                       'and 0.45 mm consistency gates. Measure every stop independently of earlier failures. '
                       'Require matching external camera calibration for every image. Timings include '
                       'new worker, hashes and projection but exclude disk checks, capture and mechanics. '
                       'No authority. No replacement for the original wide reader.')


def calibrate(plan):
    rows = []
    for name,ref in plan['station'].items():
        path = RAW/name/'station'/ref['file']
        require(sha(path)==ref['sha256'],'changed calibration pixels')
        with np.load(path,allow_pickle=False) as z:
            values = (z['rgb'],z['native_independent'],z['independent_valid'])
        rows.append(axis.fit(values))
    return dict(samples=rows,axis=axis.calibration(rows))


def measure(first,call,coeff):
    if first is None:
        try:
            result = axis.measurement(call['result'],coeff)
            length = [b['length_mm'] for b in result['measurement']['banks']]
            return dict(origin=result['surface']=='CONTINUOUS' and all(10.5<x<12. for x in length)
                        and abs(length[0]-length[1])<=.45,banks_mm=None,length_mm=length)
        except axis.Unreadable:
            return dict(origin=False,banks_mm=None,length_mm=None)
    try:
        values = axis.progress(first['result'],call['result'],coeff)
        data = axis.measurement(call['result'],coeff)
        return dict(origin=False,banks_mm=values,length_mm=[b['length_mm'] for b in data['measurement']['banks']])
    except axis.Unreadable:
        return dict(origin=False,banks_mm=None,length_mm=None)


def acquire():
    start = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    fit = calibrate(start)
    emit(OUT/'calibration.json',fit)
    records = read(RECORD/'start.json')['frames']
    files = {'calibration.json':sha(OUT/'calibration.json')}
    reference = next(iter(start['station'].values()))
    with axis.curve.channel() as camera:
        for name in rig.NAMES:
            old = read(control.OUT/(name+'.json'))
            rows = {}
            first = None
            for key in KEYS:
                meta = records[name][key]
                require(all(np.allclose(meta['cam_'+k],reference[k],atol=1.e-9,rtol=0.) for k in ('R','t')),
                        'different station')
                arrays = load(name,key,meta)
                camera.reset()
                start_ns = perf_counter_ns()
                call = observation(camera,arrays)
                value = measure(first,call,fit['axis'])
                call['elapsed_ms'] = (perf_counter_ns()-start_ns)*1.e-6
                rgb,z,valid = arrays
                keep = valid&(z<=.17)
                camera.reset()
                bad = observation(camera,(rgb,np.where(keep,z,np.float32(0)),keep))
                require(old[key]['call']['result']==call['result'] and old[key]['adverse']['result']==bad['result']
                        and old[key]['wide']==optics.fingerprint(arrays[:2]) and old[key]['stamp']==meta['stamp'],
                        'new optical decision')
                rows[key] = dict(call=call,adverse=bad,stamp=meta['stamp'],wide=old[key]['wide'],projection=value)
                if first is None:
                    first = call
            dest = OUT/(name+'.json')
            emit(dest,rows)
            files[dest.name] = sha(dest)
        a,b = [load(name,k,records[name][k]) for k in KEYS[:2]]
        camera.reset()
        require(camera.read(a)['result']['bound'] and not camera.read(a)['result']['bound']
                and not camera.read(b)['result']['bound'],'stale input')
        camera.reset()
        require(camera.read(b)['result']['bound'],'reset failed')
    require(start==registration(),'changed evidence')
    emit(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files,repeat_refused=True,reset=True))
    print('seal',sha(OUT/'lock.json'),flush=True)


def verify(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json')==pin and sha(OUT/'start.json')==lock['start']
            and read(OUT/'start.json')==registration() and lock['repeat_refused'] and lock['reset']
            and list(lock['files'])==['calibration.json']+[n+'.json' for n in rig.NAMES]
            and all(sha(OUT/p)==v for p,v in lock['files'].items())
            and calibrate(read(OUT/'start.json'))==read(OUT/'calibration.json'),'changed measurements')


def score(pin):
    verify(pin)
    labels = read(RECORD/'scores.json')
    coeff = read(OUT/'calibration.json')['axis']
    report = {}
    for name in rig.NAMES:
        rows = read(OUT/(name+'.json'))
        first = rows[KEYS[0]]['call']
        for i,item in enumerate(rows.values()):
            require(item['projection']==measure(first if i else None,item['call'],coeff),'altered projection')
        # Bind only the distance function. Keep the complete original surface and adverse controls.
        with patch.object(prior.sensor,'progress',lambda a,b:axis.progress(a,b,coeff)):
            values = prior.evaluate(rows,labels[name]['reviews'])
        for v,item in zip(values,rows.values(),strict=True):
            require(v['banks_mm']==item['projection']['banks_mm'],'changed scoring output')
            v['projection'] = item['projection']
        report[name] = values
    stats = summarize(report)
    verify(pin)
    emit(OUT/'scores.json',report)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print(stats,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--lock')
    args = parser.parse_args()
    if args.lock:
        score(args.lock)
    else:
        acquire()
