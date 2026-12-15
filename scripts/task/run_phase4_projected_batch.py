"""Run the once-only projected experiment, stopping at each failed or incomplete gate.

Use scripts/project.py sim-python. All trajectory data and logs stay on the data
volume. Only compact receipts, model coefficients and the schedules enter the repo.
The driver does not read raw optical or structural labels before prediction locking.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import phase4_projected_qualification as qualification
from phase4_projected_qualification import ROOT,check,read,sha,development,experiment,pilot

PARTS = tuple(development.PARTS)+(qualification.PART,)
RUN_ID = 'phase4_projected_run_v1'


def gate(summary,part,pin):
    check(part in PARTS and summary['stage']==part and summary['schedule']==pin
          and not summary['online'],'wrong result')
    if not summary['passed'] or not summary['physical_coverage'] or summary['status']!='PASS':
        return False
    n = dict(train=48,calibration=16,evaluation=32,qualification=300)[part]
    pairs = 100 if part==qualification.PART else n
    m = summary['mechanical']
    check(summary['qualification']==(part==qualification.PART) and m['families']==n
          and summary['counts']==dict(PARTIAL=[n]*4,FULL=[pairs]*4)
          and len(summary['group_bytes'])==n and m['episodes']==4*(n+pairs)
          and m['pairs']==4*pairs and m['loads_ok'] and m['support_steps']==672*m['episodes']
          and len(summary['minimum_mm'])==4 and all(x>=.001 for x in summary['minimum_mm']),
          'incomplete physical denominator')
    if part in ('train','calibration'):
        check(summary['ready'] and summary['models'],'missing model')
    else:
        check(len(summary['bands'])==4 and all(b['passed'] for b in summary['bands']),'band failure')
    return True


def copy_receipt(source,dest,pin):
    check(not dest.exists() and sha(source)==pin,'existing receipt or changed record')
    with dest.open('xb') as stream:
        stream.write(source.read_bytes())
    check(sha(dest)==pin,'changed receipt')


def freeze(folder,home,part,pin):
    report = folder/'summary.json'
    digest = sha(report)
    data = read(report)
    lock = folder/'pred/lock.json'
    scores = folder/'audit/audit.json'
    audit = read(scores)
    check(data['scoring']==sha(scores) and data['predictions']==sha(lock)==audit['lock']
          and data['acquisition']==sha(folder/'finish.json') and data['schedule']==pin==audit['schedule']
          and audit['part']==part==data['stage'] and audit['files'].keys()==read(lock)['files'].keys()
          and all(audit[k]==data[k] for k in ('mechanical','physical_coverage','counts')),
          'unsealed result')
    name = 'summary.json' if part==qualification.PART else part+'-summary.json'
    copy_receipt(report,home/name,digest)
    if part==qualification.PART:
        copy_receipt(lock,home/'lock.json',data['predictions'])
        copy_receipt(scores,home/'audit.json',data['scoring'])
    return digest,gate(data,part,pin)


def run(args):
    root = args.data_root.resolve(strict=True)
    stage = args.stage_dir.resolve()
    out = root/RUN_ID
    dev = root/development.ID
    final = root/qualification.ID
    check(root.drive.upper()=='F:' and stage.is_relative_to(root) and str(stage).isascii()
          and not any(p.exists() for p in (out,dev,final,qualification.PLAN)),'non-fresh data destination')
    check(sha(development.PLAN)==args.pin and
          read(experiment.HOME/'summary.json')['passed'],'missing pilot or development registration')
    check(sha(qualification.SPEC)==args.qualification_spec and
          sha(Path(qualification.__file__))==args.qualification_source,'qualification protocol changed')
    out.mkdir(exist_ok=False)
    common = ['--data-root',str(root),'--stage-dir',str(stage),'--workers','4',
              '--training',str(root/'phase4_narrow_development_v3/analysis'),
              '--evaluation',str(root/'phase4_narrow_evaluation_v4/analysis'),
              '--earlier',str(root/'phase4_narrow_qualification_v1/analysis/audit'),
              '--dictionary',str(root/'phase4_medial_pilot_v1/dictionary'),
              '--pilot-dir',str(root/experiment.ID/'pilot'),
              '--build',str(args.build.resolve(strict=True)),'--height',str(args.height.resolve(strict=True))]
    pilot.put(out/'start.json',dict(development=args.pin,driver=sha(Path(__file__)),
                                  qualification_protocol=args.qualification_spec,
                                  qualification_code=args.qualification_source,parts=list(PARTS)))
    events = out/'events.jsonl'

    def event(part,action,**details):
        record = dict(time_ns=time.time_ns(),part=part,action=action,**details)
        with events.open('a',encoding='utf8',newline='\n') as stream:
            stream.write(json.dumps(record,allow_nan=False)+'\n')
        print(part,action,details,flush=True)

    for part in PARTS:
        is_final = part==qualification.PART
        module = qualification if is_final else development
        folder = final if is_final else dev
        extra = ['--development',str(dev)] if is_final else ['--part',part]
        pin = None if is_final else args.pin
        actions = (['register'] if is_final else [])+['verify','acquire','predict','audit']
        for action in actions:
            check(sha(development.PLAN)==args.pin and sha(qualification.SPEC)==args.qualification_spec
                  and sha(Path(qualification.__file__))==args.qualification_source,'protocol drift')
            if pin is not None:
                check(sha(module.PLAN)==pin and
                      all(sha(ROOT/p)==h for p,h in read(module.PLAN)['sources'].items()),'source drift')
            cmd = [sys.executable,'-B',str(Path(module.__file__).resolve()),action,'--out',str(folder),
                   *common,*extra]
            if pin is not None:
                cmd.extend(['--pin',pin])
            log = out/(part+'-'+action+'.log')
            event(part,action,phase='started')
            with log.open('xb') as stdout:
                result = subprocess.run(cmd,cwd=ROOT,stdout=stdout,stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL,check=False)
            if result.returncode!=0:
                event(part,action,phase='error',code=result.returncode)
                return 1
            if action=='register':
                pin = sha(module.PLAN)
            event(part,action,phase='finished',schedule=pin)
        try:
            digest,passed = freeze(folder/part,module.HOME,part,pin)
        except Exception as exc:
            event(part,'gate',phase='error',reason=type(exc).__name__)
            raise
        event(part,'gate',passed=passed,receipt=digest)
        if not passed:
            return 2
    return 0


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('data-root','stage-dir','build','height'):
        parser.add_argument('--'+flag,required=True,type=Path)
    for flag in ('pin','qualification-spec','qualification-source'):
        parser.add_argument('--'+flag,required=True)
    raise SystemExit(run(parser.parse_args()))
