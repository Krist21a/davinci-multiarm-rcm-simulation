"""Use the independently compared host decoder on the same three physical camera roles."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import run_phase4_role_stream as live
from run_phase4_role_stream import (ROOT,HOME,DATA,ROLES,SLOTS,check,sha,read,emit,pilot,registry,
                                    first,old,order,camera,Calibrated,expected,CAL,REPLAY)
import phase4_sensor_decode_replay as trial
from phase4_sensor_decode_replay import direct
import phase4_role_stream as audit

ID = 'phase4_role_borrowed_v1'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'observer'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '6621449909d9a3244f588d11b6a17fd50a861aa51cff5a52557a755fc3ce226e'
PROOF = HOME/trial.ID


def registration():
    cfg = read(SPEC)
    batch = live.registration()
    original = batch['sweep']
    start = trial.registration()
    evidence = read(PROOF/'summary.json')
    history = read(trial.PRIOR/'observer/summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149860
          and all(cfg[k]==v for k,v in original.items() if k not in ('id','seed_base'))
          and cfg['stream']==start['prior'] and cfg['decode']==sha(PROOF/'summary.json')
          and start==read(PROOF/'start.json') and evidence['lock']==sha(PROOF/'lock.json')
          and evidence['scores']==sha(PROOF/'scores.json') and read(PROOF/'lock.json')['start']==sha(PROOF/'start.json')
          and evidence['passed'] and evidence['groups']['narrow']['pairs']==4
          and all(g['exact']==2*g['pairs'] for g in evidence['groups'].values())
          and abs(history['profiles']['narrow']['median_ms']-225.1319)<1.e-8
          and read(live.OUT/'registration.json')==batch,'different comparison')
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping seeds')
    files = [PROOF/(k+'.json') for k in ('start','lock','scores','summary')]
    check(all(sha(trial.OUT/p.name)==sha(p) for p in files)
          and all(sha(trial.OUT/k)==v for k,v in read(PROOF/'lock.json')['files'].items()),'changed proof')
    sources = batch['acquisition_sources']
    sources.update(start['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files+[SPEC,Path(__file__)]})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'changed sources')
    batch.update(stage=ID,sweep=cfg,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=cfg['seed_base']))
    return batch


class Fields(tuple):
    def __new__(cls,fields,page):
        check(isinstance(page,direct.Borrowed) and page.active is not None,'missing active page')
        obj = super().__new__(cls,fields)
        obj.page = page
        return obj


class Reader(camera.Reader):
    def capture(self,cam,stamp,role):
        raw,reply = super().capture(cam,stamp,role)
        return Fields(raw,self.buffers[role]),reply


def work(pool,raw,draw):
    converted = direct.convert(pool,'work',raw,draw)
    # Wait for both consumers of the page. The original WORK caller still validates the returned packet.
    converted[-1].result()
    raw.page.release(raw)
    return converted


def expose(w,tag,index,kind,stamp,seed):
    start = perf_counter_ns()
    noise = [ROLES.index(tag),('wide','narrow').index(kind)]
    with ThreadPoolExecutor(max_workers=1) as pool:
        rng = np.random.default_rng(np.random.SeedSequence([seed,index],spawn_key=noise))
        draw = first.host.Draw(pool,rng,kind)
        requested = perf_counter_ns()
        raw,receipt = w.receiver.auxiliary(w.cam,stamp,tag,index,kind)
        sent = perf_counter_ns()
        converted = direct.convert(pool,kind,raw,draw)
        decoded = perf_counter_ns()
        arrays,digest = direct.finish(kind,converted)
        w.receiver.buffers[kind].release(raw)
    end = perf_counter_ns()
    times = (start,requested,sent,decoded,end)
    return arrays,dict(file=f'{index:02}_{tag}_{kind}.npz',noise=noise,digest=digest,shutter=receipt,
                       acquisition_ms=(end-start)*1.e-6,parts_ns=[b-a for a,b in zip(times,times[1:])])


def worker(port,jobs):
    with (patch.object(live,'SPEC',SPEC),patch.multiple(camera,Reader=Reader,expose=expose),
          patch.object(first.local,'Buffer',direct.Borrowed),patch.object(first.host,'convert',work)):
        return live.worker(port,jobs)


def seal():
    with patch.object(live,'OUT',OUT):
        return live.seal()


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    if args.predict or args.score:
        audit.run(sys.modules[__name__],args.predict or args.score,args.score is not None)
        raise SystemExit(0)
    check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
    batch = registration()
    if args.check:
        print('verified',ID,len(batch['acquisition_sources']),flush=True)
    else:
        pilot.collect(args,batch,worker)
        check(read(OUT/'registration.json')==registration(),'changed setup')
        emit(OUT/'lock.json',seal())
        print('seal',sha(OUT/'lock.json'),flush=True)
