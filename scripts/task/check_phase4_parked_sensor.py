"""Stopped-scene transport study only. No cutting, motion, model inference or fixture."""
from hashlib import sha256
from pathlib import Path
import math
import shutil
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_field_step_v2 as field
import phase4_parked_sensor as sensor
from run_phase4_field_step_v2 import ROOT,HOME,DATA,RESIDENT,live,pilot,check,sha,read,emit

ID = 'phase4_parked_sensor_v1'
OUT = DATA/(ID+'_install')
SOURCE = HOME/'phase4_parked_aperture_v1'
PIN = '6f1b2944d5cd9c146f26fb782ad45312d65507992ca8ebe2685540ec2b7556b9'
ORDER = (sensor.WINDOW,sensor.NATIVE)*2


def plan():
    old = read(HOME/field.ID/'registration.json')
    check(sha(SOURCE/'summary.json')==PIN and sha(SOURCE/'scores.json')==read(SOURCE/'summary.json')['scores']
          and sha(HOME/field.ID/'registration.json')==read(HOME/field.ID/'lock.json')['registration.json']
          and sha256(live.script()).hexdigest()==old['shutter'],'unverified optics')
    files = [Path(__file__),*(Path(m.__file__) for m in
             (field,live,RESIDENT,sensor,sensor.packet,sensor.crop,live.base.base,live.base.base.base))]
    return dict(id=ID,source=PIN,shutter=old['shutter'],module=old['module'],
        inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        order=[list(p) for p in ORDER],authority=False,qualification=False,independent_trials=0,
        design='Stopped simulator only. Two alternating cycles of native WORK window and full '
        'reference, restoring the resident review after every exposure. Verify pixel buffers, '
        'unchanged time, child surface, head pose and decoder. Allow background in this '
        'transport test. No RGB or depth persistence. No perception, motion or trajectory credit.')


def summarize(rows,proof):
    check(len(rows)==len(ORDER) and proof['exited'],'incomplete renders')
    initial = rows[0]['initial']
    check(initial['head']==proof['cam'] and initial['target']==proof['handles']['wide'] and
          sensor.matches(initial['lens'],sensor.REVIEW),'unbound initial state')
    for i,(row,v) in enumerate(zip(rows,ORDER,strict=True)):
        d = row['during']
        check(row['initial']==initial==row['final']==dict(d,lens=initial['lens'])
              and sensor.matches(d['lens'],(*v[:2],math.radians(v[2])))
              and row['stopped'] and row['digest'] is None and row['entropy']==[0,0,i]
              and row['stream']==(1936 if v==sensor.NATIVE else 1122)
              and 0<=row['valid']<=v[0]*v[1] and row['clock']==sensor.assess(True,row['clock']['ms']),
              'invalid exposure receipt')
    return dict(restored=len(rows),within_200_ms=sum(r['clock']['timely_200_ms'] for r in rows),
                native_pixels=[v[0]*v[1] for v in ORDER],trajectories=0,authority=False,
                qualification=False,independent_trials=0)


def run(args):
    check(args.check and args.host=='127.0.0.1' and args.port==24780 and args.workers==1
          and args.out.resolve()==DATA/ID and args.stage_dir.resolve()==DATA/(ID+'_stage')
          and not OUT.exists() and shutil.disk_usage(DATA).free>5<<30,'wrong stopped test')
    batch = plan()
    rows = []
    def install(sim,head,handle):
        handles = live.install(sim,head,handle)
        original = dict(sensor.packet.VIEWS)
        for i,view in enumerate(ORDER):
            image,r = sensor.render(sim,handles['wide'],head,view,[0,0,i],stopped=True)
            check(image is None and sensor.packet.VIEWS==original,'leaked stopped data')
            rows.append(r)
        return handles
    with patch.multiple(RESIDENT,ID=ID,script=live.script,install=install):
        RESIDENT.installation(args,batch)
    proof = read(OUT/'check.json')
    check(proof['start']==sha(OUT/'registration.json') and read(OUT/'registration.json')==batch==plan()
          and sha(OUT/'combined.lua')==proof['script']==batch['shutter'],'different stopped setup')
    report = summarize(rows,proof)
    emit(OUT/'renders.json',dict(rows=rows))
    emit(OUT/'summary.json',dict(report,installation=sha(OUT/'check.json'),renders=sha(OUT/'renders.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = pilot.parser()
    parser.add_argument('--check',action='store_true',required=True)
    run(parser.parse_args())
