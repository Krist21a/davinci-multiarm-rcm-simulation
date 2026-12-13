"""First-shot reference diagnostic after a protected physical change of mount."""
import argparse
from pathlib import Path
import traceback

import numpy as np

import phase4_station_check as station
from phase4_station_check import ROOT, CUT, load, require, emit, pf, sha
import run_phase4_tilt_screen as screen

MODES = ('original_correlated_dropout','native_independent')


def verify(root,build):
    reg = load(root/'registration.json')
    require(reg == screen.registration(build), 'changed fixture inputs')
    records = {}
    for key, job in reg['probes'].items():
        d = root/key
        r = load(d/'result.json')
        require(r['batch_sha256'] == sha(root/'registration.json') and
                sha(d/'run.json') == r['run_sha256'], 'unbound trial')
        info = dict(angle_deg=job['angle_deg'],outcome=r['outcome'],error=r.get('error'),
                    result_sha256=sha(d/'result.json'),physical=False)
        records[key] = info
        if r['outcome']!='completed':
            continue
        data = load(d/'run.json')
        frame = data['frame']
        require(r['phase']=='complete' and data['closures']==0 and r['tissue']['torn']==0
                and r['tissue']['cut']==0 and not r['tissue']['cut_events']
                and all(x['collision_blocks']==x['failures']==0 and x['max_drift_m']<=.0005
                        for x in r['rcm'])
                and load(d/'final.json') == load(d/'uncut.json')
                and sha(d/'final.json') == r['final_sha256']
                and sha(d/'support.npz') == r['support_sha256']
                and sha(d/frame['file']) == frame['sha256'] and frame['seed']==job['seed']
                and all(all(h['state']=='stable' for h in m['health'].values()) for m in r['monitor'])
                and all(not any(r['checkpoints']['release_'+str(i)]['counts'].values()) for i in range(5)),
                'unqualified physical trial')
        with np.load(d/'support.npz',allow_pickle=False) as z:
            require(len(z['nodes']) == len(r['monitor']) and len(z['nodes'])>=128
                    and screen.joint.digest(z['nodes'], z['tcp'],z['u'],z['v'],128)==r['preload_sha256'],
                    'load receipt drift')
        info.update(physical=True, frame=frame, steps=len(r['monitor']))
    files = [Path(__file__),Path(station.__file__),ROOT/'scripts/learn/phase4_wide_check.py',pf.TH,*pf.SRC]
    return dict(inputs=sha(root/'registration.json'),modes=MODES,records=records,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def run(root,build,out):
    reg = verify(root,build)
    require(load(pf.TH)['threshold']==CUT,'threshold drift')
    out.mkdir(parents=True,exist_ok=False)
    emit(out/'registration.json',reg)
    result = dict(registration=sha(out/'registration.json'),rows={})
    try:
        if any(q['physical'] for q in reg['records'].values()):
            with pf.run.__globals__['channel']() as p:
                for name,r in reg['records'].items():
                    if not r['physical']:
                        continue
                    rows = result['rows'][name] = {}
                    for mode in MODES:
                        series = station.packets(root/name,[dict(views=[r['frame']])],0,mode)
                        rows[mode] = pf.old.pair(p,series,CUT)[0]
                        print(name,mode,rows[mode]['reply']['action'],rows[mode]['elapsed_ms'])
    except Exception:
        result['error'] = traceback.format_exc()
        raise
    finally:
        emit(out/'read.json',result)
    emit(out/'summary.json',dict(read_sha256=sha(out/'read.json'), new_families=0,closures=0,
         cases=[dict(angle_deg=r['angle_deg'],physical=r['physical'],outcome=r['outcome'],error=r['error'],
                     reference={mode:bool(row['committed'] and row['elapsed_ms']<=200)
                                for mode,row in result['rows'].get(k,{}).items()})
                for k,r in reg['records'].items()]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('build',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    run(a.root,a.build,a.out)
