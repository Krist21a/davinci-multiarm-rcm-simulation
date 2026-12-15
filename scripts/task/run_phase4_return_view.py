"""Independent headless reproduction of the prior fixture with one extra WORK read per return."""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
import time
from unittest.mock import patch

import numpy as np

import run_phase4_work_capture_v2 as prior
from run_phase4_work_capture_v2 import ROOT, base, check, parent, pilot

ID = 'phase4_return_view_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
DATA = Path('F:/davinci_m5_learn')
VIEWS = DATA/'phase4_preflight_20261213/raw/phase4-work02'
HISTORY = ROOT/'validation/task/phase4_work_transfer_v2/summary.json'
REACH = ROOT/'validation/task/phase4_optical_reach_v1'
PORTS = (24784,24804)
lane = parent.joint.optics.lane
sha,read,write = base.sha256,base.load,base.write
SLOTS = ['view_'+str(i) for i in range(8)]


def registration():
    spec = read(SPEC)
    check(spec['id']==ID and (spec['port'],spec['ws'])==PORTS and spec['slots']==SLOTS
          and sha(VIEWS/'registration.json')==spec['prior'] and sha(REACH/'summary.json')==spec['failed']
          and sha(REACH/'drift.json')==spec['drift'] and not read(REACH/'summary.json')['passed']
          and sha(HISTORY)=='bd70de09de508c398b0a81d4739428278034d3bf6ec2055c6e41cc13fa5fbb0a',
          'unbound experiment')
    batch = prior.registration()
    check(batch==read(VIEWS/'registration.json') and list(batch['cases'])==SLOTS,'changed fixture')
    slots = read(HISTORY)['slots']
    check([s['name'] for s in slots]==SLOTS and all(s['passed'] for s in slots),'wrong originals')
    for item in slots:
        root = VIEWS/item['name']
        check(sha(root/'run.json')==item['run_sha256'] and sha(root/'result.json')==item['result_sha256'],
              'changed original')
    files = (SPEC,Path(__file__),HISTORY,Path(prior.__file__),Path(pilot.__file__),
             Path(parent.sensor.__file__),Path(parent.__file__),Path(parent.joint.__file__))
    return dict(protocol=spec,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files}),batch


def free():
    # Count completed groups only. Do not inspect pending images, predictions or labels.
    d = DATA/'phase4_projected_development_v1/evaluation'
    n = min(32,len(list(d.glob('family_*/acquired.json'))))
    return shutil.disk_usage(DATA).free-(12*1024+17*(1600+(32-n)*8))*1024**2


@contextmanager
def isolated(exe,port,logfile):
    """Use a separate settings folder and a distinct, local RPC/WebSocket pair."""
    check(port==PORTS[0] and not any(lane.listening(p) for p in PORTS),'return camera ports busy')
    env = dict(os.environ,COPPELIASIM_USER_SETTINGS_FOLDER_SUFFIX='_phase4_return_view_v1')
    with Path(logfile).open('xb') as log:
        proc = subprocess.Popen([str(exe),'-h',f'-GzmqRemoteApi.rpcPort={port}',
                                 f'-GwsRemoteApi.port={PORTS[1]}'],stdin=subprocess.PIPE,
                                stdout=log,stderr=subprocess.STDOUT,env=env)
        record = dict(pid=proc.pid,ports=list(PORTS),exited=False,ports_free=False)
        try:
            stop = time.monotonic()+120.
            while not lane.listening(port):
                check(proc.poll() is None and time.monotonic()<stop,'camera reproduction startup failed')
                time.sleep(.5)
            check(proc.poll() is None,'unexpected simulator exit')
            yield record
        finally:
            try:
                if proc.poll() is None:
                    proc.terminate()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=12)
            finally:
                proc.stdin.close()
                record.update(exited=proc.poll() is not None,ports_free=not any(lane.listening(p) for p in PORTS))
                check(record['exited'] and record['ports_free'],'incomplete cleanup')


class ReturnTrial(prior.Trial):
    def handoff(self,data):
        w,port = self.w,self.port
        seed = read(SPEC)['seed_base']+SLOTS.index(w.args.challenge)
        rng = np.random.default_rng(seed)
        folder = w.args.out/'return'
        (folder/'scoring').mkdir(parents=True)
        added = data['return'] = dict(captures={},scoring_sidecars={},seed=seed)
        original = port._fixed_view
        sensor = read(parent.pairs.SPEC)

        def observe_return(key):
            answer = original(key)
            if key=='work':
                index = len(added['captures'])
                check(index<4 and len(data['captures'])==2*(index+1) and len(self.r['moves'])==4*index+1
                      and port.closed() and port.safe(),'unexpected camera return')
                with patch.object(w.args,'out',folder):
                    parent.sensor.capture(self,added,'work',rng,sensor)
            return answer

        with patch.object(port,'_fixed_view',observe_return):
            super().handoff(data)
        check(len(added['captures'])==4,'incomplete return exposures')


def validate_logs(log,original):
    check({k:v for k,v in log.items() if k!='return'}==original and len(log['captures'])==10
          and len(log['aux']['captures'])==12 and log['closures']==4 and not log['authorized'],
          'changed mechanical history or original exposure')
    added = log['return']
    check(list(added['captures'])==list(added['scoring_sidecars'])==[f'{i:03}_work' for i in range(4)],
          'incomplete new views')
    for i,m in enumerate(added['captures'].values()):
        review = log['captures'][f'{2*i+1:03}_review']
        before = log['aux']['captures'][f'{3*i:03}_work']
        check(review['stamp']<m['stamp']<before['stamp'] and m['closed'] and m['role']=='work'
              and m['cam_R']==before['cam_R'] and m['cam_t']==before['cam_t'],'misplaced new shot')


def duplicates(folder,original,log):
    copies = []
    for key in ('','aux'):
        part = log[key] if key else log
        for name,meta in part['captures'].items():
            for relative,pin in [(Path(key)/(name+'.npz'),meta['sha256']),
                                 (Path(key)/'scoring'/(name+'.npz'),part['scoring_sidecars'][name]['sha256'])]:
                path,ref = folder/relative,original/relative
                check(path.resolve()==path and ref.resolve()==ref and path.is_relative_to(folder)
                      and ref.is_relative_to(original) and not path.samefile(ref)
                      and path.stat().st_size==ref.stat().st_size and sha(path)==sha(ref)==pin,
                      'nonidentical duplicate or invalid storage path')
                copies.append((path,ref,pin))
    check(len(copies)==len({path for path,_,_ in copies})==44,'missing duplicates')
    return copies


def seal(out,name):
    folder,original = out/name,VIEWS/name
    check(name in SLOTS and out==DATA/ID and folder.resolve()==folder and original.resolve()==original,
          'outside study')
    result = read(folder/'result.json')
    old = read(original/'result.json')
    log = read(folder/'run.json')
    validate_logs(log,read(original/'run.json'))
    check(result['passed'] and result['outcome']=='completed' and result['dedicated']['exited']
          and result['dedicated']['ports_free'] and sha(folder/'run.json')==result['run_sha256']
          and all(result[k]==old[k] for k in ('physics_sha256','controller_sha256','preload_sha256','moves'))
          and all(sha(folder/file)==result[k]==old[k]==sha(original/file)
                  for k,file in [('support_sha256','support.npz'),('final_sha256','final.json')]),
          'changed support trajectory, motion or endpoint')
    for key,m in log['return']['captures'].items():
        check(sha(folder/'return'/(key+'.npz'))==m['sha256'] and
              sha(folder/'return/scoring'/(key+'.npz'))==log['return']['scoring_sidecars'][key]['sha256'],
              'unbound return frame')
    copies = duplicates(folder,original,log)
    cert = dict(name=name,run=sha(folder/'run.json'),result=sha(folder/'result.json'),
                reference=sha(original/'run.json'),originals={p.relative_to(folder).as_posix():h for p,_,h in copies})
    write(folder/'matched.json',cert)
    for path,ref,pin in copies:
        check(path.resolve()==path and path.is_relative_to(folder) and ref.resolve()==ref and
              sha(path)==sha(ref)==pin,'duplicate changed since verification')
        path.unlink()
    return sha(folder/'matched.json')


def run(args):
    root = args.out.resolve()
    check(args.host=='127.0.0.1' and args.workers==1 and args.port==PORTS[0]
          and args.launch_simulator.is_file() and root==DATA/ID and not root.exists()
          and args.stage_dir.resolve()==DATA/'phase4_return_view_stage_v1'
          and not args.stage_dir.exists(),'dedicated fresh output required')
    start,batch = registration()
    check(free()>420*1024**2 and not any(lane.listening(p) for p in PORTS),'storage or ports unavailable')
    root.mkdir(exist_ok=False)
    args.stage_dir.mkdir(exist_ok=False)
    with (root/'registration.json').open('xb') as stream:
        stream.write((VIEWS/'registration.json').read_bytes())
    check(sha(root/'registration.json')==start['protocol']['prior'],'wrong registration')
    write(root/'start.json',start)
    matched = {}
    for name in SLOTS:
        check(free()>420*1024**2 and all(sha(ROOT/p)==h for p,h in start['sources'].items())
              and sha(root/'registration.json')==start['protocol']['prior'],'space reserve or source drift')
        job = pilot.prepare(args,name,batch)
        with patch.object(lane,'dedicated',isolated),patch.object(prior,'Trial',ReturnTrial):
            result = prior.worker(args.port,[job])
        check(result=={name:'completed'},'incomplete mechanical case')
        matched[name] = seal(root,name)
        print('matched',name,matched[name],'surplus MiB',round(free()/1024**2),flush=True)
    write(root/'finish.json',dict(start=sha(root/'start.json'),matched=matched))
    print('finish',sha(root/'finish.json'),flush=True)


if __name__=='__main__':
    run(pilot.parser().parse_args())
