"""Sequential image-only readers on paired passive exposures. No structural arrays or commands."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','learn','vision')]
import phase4_dual_review_replay as paired
from phase4_dual_review_replay import host, frozen, fsm, optics, Veto, sha, read, emit
import run_phase4_triplet as rig
import phase4_work_witness as witness
import phase4_work_gauge_replay as old
from phase4_work_gauge_replay import archive, gauge, require

RAW = rig.OUT
OUT = RAW/'analysis'
ANCHOR = host.ARCHIVE/'phase4_work_gauge_v1/summary.json'
SCHEDULE = [('entry',0,'000_work'),('review',0,'001_review')]
for i in range(4):
    SCHEDULE.extend([('check',i,f'aux/{3*i:03d}_work'),('open',i,f'{2*i+2:03d}_work'),
                     ('post',i+1,f'aux/{3*i+1:03d}_work'),('park',i+1,f'aux/{3*i+2:03d}_work'),
                     ('review',i+1,f'{2*i+3:03d}_review')])


def metadata(folder):
    log = read(folder/'run.json')
    wide = read(folder/'wide/wide.json')
    expected = {f'{i:03d}_review':f'{2*i+1:03d}_review' for i in range(5)}
    require(wide['pairs'] == expected and list(wide['captures']) == list(expected)
            and list(log['captures']) == old.legacy.MAIN
            and list(log['aux']['captures']) == [Path(k).name for k in old.legacy.AUX],
            'missing frames')
    refs = dict(log['captures'])
    refs.update({'aux/'+k:v for k,v in log['aux']['captures'].items()})
    refs.update({'wide/'+k:v for k,v in wide['captures'].items()})
    previous = -1.
    for kind,i,key in SCHEDULE:
        item = refs[key]
        require(item['stamp'] > previous and item['role'] == ('review' if kind=='review' else 'work'),
                'non-chronological exposures')
        previous = item['stamp']
        if kind == 'review':
            pair = refs[f'wide/{i:03d}_review']
            require(all(pair[k] == item[k] for k in ('cam_R','cam_t','stamp','role'))
                    and abs(pair['focal']-host.K[2]) < 1.e-8
                    and abs(item['focal']-1280/np.tan(np.deg2rad(10))) < 1.e-8, 'unpaired optics')
    return {k:{field:v[field] for field in ('role','stamp','sha256','cam_R','cam_t','focal')}
            for k,v in refs.items()}


def registration():
    require(read(RAW/'registration.json') == rig.registration() and
            read(RAW/'outcomes.json') == {k:'completed' for k in rig.NAMES}
            and sha(ANCHOR) == '05ee4d9a83e67e510972eb77a385befef53df8a7d69c7d6238cf034c48b6521f'
            and read(ANCHOR)['passed'], 'wrong capture or prior gauge')
    host.parameters()
    archive.constants()
    modules = [rig, paired, host, host.packet, host.projected, host.projected.bridge, host.projected.pixels,
               optics, fsm, frozen, witness, old, archive, gauge, gauge.work, gauge.sensor, gauge.sensor.first,
               sys.modules[Veto.__module__]]
    files = [Path(__file__),Path(__file__).with_name('phase4_triplet_score.py'),
             Path(archive.damage.__file__),Path(old.legacy.__file__),Path(optics.wall.__file__),
             ANCHOR,host.CALIBRATION,host.PROOF,archive.previous.V1/'fit.json',
             archive.CHART/'registration.json',ROOT/'scripts/learn/s2c_online_perception_v3_6.py',
             ROOT/'scripts/learn/s2u3b1_slit_reader_v5_1.py',
             *(Path(m.__file__) for m in modules)]
    return dict(id=rig.ID,acquisition=sha(RAW/'registration.json'),protocol=read(rig.SPEC),
                order=[list(x) for x in SCHEDULE],sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                binding='Isolated WORK and narrow workers reset once per history. Fresh frozen wide worker '
                'per slot. Use the registered first-shot reconciliation on each available review, retaining '
                'only accepted optical history across scripted mechanical moves. Never call advance or '
                'withdraw. First refusal or endpoint ends wide. Diagnostic WORK and narrow streams continue '
                'to the last stored exposure, including file hashes of unused wide frames. Judge partial '
                'recognition by the locked classifier head and require no candidate. Check the interval '
                'midpoint against both fresh WORK readings on every supported full state. No motion timing.',
                receipts={name:{f:sha(RAW/name/f) for f in ('run.json','wide/wide.json','result.json')}
                          for name in rig.NAMES},frames={name:metadata(RAW/name) for name in rig.NAMES})


def read_image(reader, arrays):
    start = perf_counter_ns()
    call = reader.read(arrays)
    call['ready_ms'] = (perf_counter_ns()-start)*1.e-6
    return call


class Diagnostic:
    """Photo-only checks across recorded stops. No controller or synthetic move between them."""
    def __init__(self, pipe, models, selection):
        self.pipe, self.models, self.selection = pipe, models, selection
        self.previous = None
        self.stopped = False

    def review(self, tick, i, io, meta, pair, hashes, call):
        if self.stopped:
            return dict(invoked=False, accepted=False)
        self.stopped = True
        token = (i,tick)
        pose = dict(R=np.asarray(meta['cam_R']),t=np.asarray(meta['cam_t']))
        row = host.wide_read(self.pipe,io,token,i==0,pose)
        row['post_bite_mm'] = pair.post.mm if pair and pair.post else None
        gate = Veto(self.models,self.selection)
        if self.previous:
            gate.last = self.previous.last
            gate.history = self.previous.history.copy()
            gate.seen = self.previous.seen.copy()
        result = dict(invoked=True,accepted=False,row=row,committed=False)
        try:
            fsm.check(pair is not None,'missing fresh WORK')
            work = dict(tag='closed_secondary' if i else 'entrance_work_ref',
                        tick=tick-1,closures=i,mm=pair.parked.mm)
            reading = gate.reconcile(row,work,row['post_bite_mm'],i,token,*hashes,call)
            fsm.check(not pair.conflict(reading.primary),'independent WORK disagreement')
            self.previous = gate
            result.update(accepted=True,upper_mm=reading.upper)
            self.stopped = reading.status == 'TARGET_CERT'
        except fsm.Stop as exc:
            result.update(refusal=str(exc))
        if i == 0:
            ack = self.pipe.request(dict(commit=result['accepted'],tick=tick,state='READ'))
            require(ack['committed'] is result['accepted'],'wrong wide commitment')
            result['committed'] = ack['committed']
        return result


def predict(folder, refs, work, narrow, dry):
    work.reset()
    narrow.reset()
    history = witness.WorkHistory()
    records = {}
    for tick,(kind,i,key) in enumerate(SCHEDULE):
        meta = refs[key]
        stamp = meta['stamp']
        arrays = paired.load(folder,key,meta)
        digest = optics.fingerprint(arrays)
        record = records[key] = dict(digest=digest,stamp=stamp,issue=None)
        if kind != 'review':
            call = read_image(work,arrays)
            record.update(call=call,mm=None)
            try:
                fsm.check(call['ready_ms']<=200.,'missed work deadline')
                value = history.observe(kind,i,stamp,digest,call)
                if value:
                    record.update(mm=value.mm)
            except (fsm.Stop,ValueError,KeyError,IndexError,ArithmeticError,TypeError) as exc:
                history.phase = 'stopped'
                record.update(issue=str(exc))
        else:
            wide_key = f'wide/{i:03d}_review'
            wide = paired.load(folder,wide_key,refs[wide_key])
            hashes = (optics.fingerprint(wide),digest)
            pair = None
            try:
                pair = history.consume(i,stamp,*hashes)
            except fsm.Stop as exc:
                record.update(issue=str(exc))
            call = read_image(narrow,arrays)
            outcome = dry.review(tick,i,wide,refs[wide_key],pair,hashes,call)
            record.update(call=call,wide_digest=hashes[0],wide_key=wide_key,
                          witness=asdict(pair) if pair else None,wide=outcome)
    return records


def acquire():
    start = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    models, selection = host.parameters()
    files = {}
    with gauge.channel(*archive.constants(),False) as work, host.projected.channel(models,selection) as narrow:
        for name in rig.NAMES:
            pipe = frozen.Pipe(0)
            try:
                pipe.start()
                dry = Diagnostic(pipe,models,selection)
                records = predict(RAW/name,start['frames'][name],work,narrow,dry)
                path = OUT/(name+'.json')
                emit(path,records)
                files[path.name] = sha(path)
                print('sealed',name,flush=True)
            finally:
                pipe.close()
    require(start == registration(),'source drift')
    emit(OUT/'lock.json',dict(files=files,start=sha(OUT/'start.json')))
    print('lock',sha(OUT/'lock.json'),flush=True)


def verify(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json') == pin and sha(OUT/'start.json') == lock['start']
            and registration() == read(OUT/'start.json')
            and list(lock['files']) == [n+'.json' for n in rig.NAMES]
            and all(sha(OUT/p)==h for p,h in lock['files'].items()),'changed triplet evidence')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    if args.check:
        print(registration()['acquisition'])
    else:
        acquire()
