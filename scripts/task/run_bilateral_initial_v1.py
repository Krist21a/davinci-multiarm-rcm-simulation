"""Uncut 128-step PSM1 placement pilot with the existing bilateral simulator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import numpy as np

import run_bilateral_continuous_v1 as parent
from run_bilateral_continuous_v1 import ROOT, base, check, live
from run_bilateral_last_unload_v1 import PILOT

SPEC = ROOT/'config/task/bilateral_initial_v1.json'
REFERENCE = PILOT.with_name('summary.json')


def baseline():
    study = base.load(SPEC)
    previous = base.load(REFERENCE)
    batch = parent.manifest(PILOT)
    check(base.sha256(REFERENCE) == study['parent_sha256'] and previous['id'] == study['parent']
          and previous['evidence_verified'] and previous['batch_sha256'] == parent.digest(batch),
          'changed Phase 2.9 reference')
    return batch


def manifest():
    spec = base.load(SPEC)
    batch = baseline()
    slots = {'nominal':dict(source='nominal', family='control', offset_mm=0.)}
    for key, group in spec['families'].items():
        for j, offset in enumerate(group['offsets_mm']):
            for i, name in enumerate(group['source']):
                check(abs(offset) <= .30 and name.startswith('t'), 'pilot outside study')
                slots[f'{key}_{j}_{i}'] = dict(source=name, family=key, offset_mm=offset)
    check(len(slots) == 12, 'missing pilot slots')
    batch['cases'] = {k:batch['cases'][s['source']] for k,s in slots.items()}
    batch['offsets'] = {k:batch['offsets'][s['source']] for k,s in slots.items()}
    batch.update(initial_study=spec, placements=slots, stage='uncut',
                 initial_pins={p.name:base.sha256(p) for p in (SPEC,Path(__file__))})
    return batch


def prepare(args, name, batch):
    a = copy(args)
    a.out, a.challenge = args.out/name, name
    a.case, a.variant = 'nominal', 'transverse_hinge_v1'
    plan, cfg, saved, _ = base.prepare(a)
    r = live.registration(a, saved)
    check(r['hashes'] == batch['prior']['parent']['parent']['previous']['sources'], 'changed task inputs')
    grip, recovery = parent.settings(batch, name)
    placement = batch['placements'][name]
    grip['arms']['psm1']['shift_mm'] = round(1.4+placement['offset_mm'], 9)
    if batch['stage'] == 'uncut':
        recovery['scenarios'] = {name:None}
    r.update(grip=grip, recovery=recovery, placement=placement, stage_id=batch['stage'],
             batch_sha256=base.sha256(args.out/'registration.json'), slot=batch['cases'][name],
             outcome='pending', adaptation=batch['prior']['adaptation'],
             setup=dict(steps=[], probes=[], actions=[]), support_step_mm=batch['study']['limited_step_mm'])
    a.out.mkdir(exist_ok=False)
    base.write(a.out/'protocol.json', r)
    return a,plan,cfg,r


def uncut(w, plan, report):
    trial = parent.Trial(w, plan, report)
    try:
        trial.load()
        report['inward'] = w.u.tolist()
        report['origins'] = {a:trial.target(a,0.).tolist() for a in parent.cut.SIDES}
        w.on_step = None
        check(trial.port.ready() and len(trial.raw)==128 and not trial.port.closures, 'wrong preload length')
        trial.phase('release')
        trial.aperture(trial.grip['open_rad'])
        for k,f in enumerate((None,.75,.50,.25,0.)):
            if f is not None:
                trial.edges_pose(f)
            if f == 0.:
                w.steps(10)
            edges = trial.sample('release_'+str(k),False,0)
            check(trial.port.ready() and np.array_equal(edges,trial.initial), 'movement or damage on release')
        trial.phase('complete')
    finally:
        w.hold()
        for kind,frames in [('setup',trial.extra),('support',trial.raw)]:
            if frames:
                nodes,tcp = zip(*frames)
                path = w.args.out/(kind+'.npz')
                np.savez_compressed(path,nodes=nodes,tcp=tcp,u=w.u,v=w.v)
                report[kind+'_sha256'] = base.sha256(path)
        if trial.frames:
            path = w.args.out/'centre.npz'
            np.savez_compressed(path,centre=np.asarray(trial.frames),rest=w.cutline_rest_m)
            report['centre_sha256'] = base.sha256(path)
        if w.sheet_origin is not None:
            with w.truth.purpose('scoring'):
                base.write(w.args.out/'final.json',w.call('tissueConstraints'))
                report['tissue'] = w.truth.tissue_stats()
            report.update(truth=w.truth.reads_by_purpose,rcm=w.call('getRCMStats'))


def worker(port, jobs):
    # This child uses the frozen simulator launcher and failure logger. The only
    # replacement is the uncut task body. No parent source or scene is edited.
    original = parent.run_trial
    try:
        parent.run_trial = uncut
        return parent.worker(port,jobs)
    finally:
        parent.run_trial = original


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    base.add_arguments(p)
    p.set_defaults(host='127.0.0.1',port=24780)
    p.add_argument('--workers',type=int,choices=range(1,5),default=1)
    p.add_argument('--launch-simulator',type=Path,default=Path(
        r'C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe'))
    p.add_argument('--out',type=Path,required=True)
    return p


def collect(args, batch, task):
    ports = range(args.port,args.port+args.workers)
    check(args.host in ('127.0.0.1','localhost') and set(ports)<=set(range(24780,24784)), 'local ports')
    check(args.launch_simulator.is_file() and str(args.stage_dir.resolve()).isascii(), 'simulator or staging')
    check(not any(live.grip.lane.listening(p+n) for p in ports for n in (0,20)), 'port occupied')
    args.stage_dir.mkdir(parents=True,exist_ok=True)
    args.out.mkdir(parents=True,exist_ok=False)
    base.write(args.out/'registration.json',batch)
    jobs = [prepare(args,n,batch) for n in batch['cases']]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(task,port,jobs[i::args.workers]) for i,port in enumerate(ports)]
        results = {n:v for f in futures for n,v in f.result().items()}
    base.write(args.out/'outcomes.json',results)
    check(results.keys()==batch['cases'].keys() and 'infrastructure_error' not in results.values(),
          'incomplete collection')


if __name__ == '__main__':
    collect(parser().parse_args(),manifest(),worker)
