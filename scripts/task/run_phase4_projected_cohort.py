"""Run only the separately registered cohort with a small, resident supervisor."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
ID = 'phase4_projected_qualification_v3'
RUN = 'phase4_projected_run_v3'
HOME = ROOT/'validation/task'/ID
PLAN = HOME/'schedule.json'
SOURCE = Path(__file__).with_name('phase4_projected_cohort.py')
PART = 'qualification'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def paths(root,build,height):
    return ['--out',str(root/ID),'--data-root',str(root),'--workers','4',
            '--stage-dir',str(root/('p4_optics_v3_stage')),
            '--training',str(root/'phase4_narrow_development_v3/analysis'),
            '--evaluation',str(root/'phase4_narrow_evaluation_v4/analysis'),
            '--earlier',str(root/'phase4_narrow_qualification_v1/analysis/audit'),
            '--dictionary',str(root/'phase4_medial_pilot_v1/dictionary'),
            '--pilot-dir',str(root/'phase4_projected_pilot_v1/pilot'),
            '--development',str(root/'phase4_projected_development_v1'),
            '--build',str(build.resolve(strict=True)),'--height',str(height.resolve(strict=True))]


def verify(pin):
    plan = json.loads(PLAN.read_bytes())
    if (sha(PLAN) != pin or plan['protocol']['id'] != ID or
            any(sha(ROOT/p) != h for p,h in plan['sources'].items()) or
            any(plan['sources'][p.relative_to(ROOT).as_posix()] != sha(p) for p in (SOURCE,Path(__file__)))):
        raise ValueError('registration or source drift')


def run(args):
    root = args.data_root.resolve(strict=True)
    out = root/RUN
    common = paths(root,args.build,args.height)
    verify(args.pin)
    if root.drive.upper() != 'F:' or not str(root).isascii() or any(p.exists() for p in (
            root/ID,root/('p4_optics_v3_stage'),out,HOME/'summary.json',HOME/'lock.json',HOME/'audit.json')):
        raise ValueError('new F volume destinations required')
    out.mkdir(exist_ok=False)
    with (out/'start.json').open('x',encoding='utf8') as f:
        json.dump(dict(schedule=args.pin,driver=sha(Path(__file__)),concurrency=2),f)
    def event(action,phase,**values):
        row = dict(time_ns=time.time_ns(),part=PART,action=action,phase=phase,**values)
        with (out/'events.jsonl').open('a',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n')
        print(row,flush=True)
    for action in ('verify','acquire','predict','audit'):
        verify(args.pin)
        event(action,'started')
        cmd = [sys.executable,'-B',str(SOURCE),action,*common,'--pin',args.pin]
        with (out/(PART+'-'+action+'.log')).open('xb') as stream:
            p = subprocess.run(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        if p.returncode:
            event(action,'error',code=p.returncode)
            return p.returncode
        event(action,'finished',schedule=args.pin)
    event('gate','finished',receipt=sha(HOME/'summary.json'))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pin',required=True)
    for flag in ('data-root','build','height'):
        parser.add_argument('--'+flag,type=Path,required=True)
    raise SystemExit(run(parser.parse_args()))
