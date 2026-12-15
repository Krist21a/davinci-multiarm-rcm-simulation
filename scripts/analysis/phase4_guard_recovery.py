"""Resolve the extra read function explicitly. Preserve the first refusal and all measured clocks."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import phase4_guard_work as original
from phase4_guard_work import (trial,entry,native,OUT,HOME,read,sha,write,SLOTS,require as ensure)
import simtools

LANE = trial.base.prior
SNAP = trial.monitor.snapshot.LUA
MARK = '-- Software RCM controller for the endoscope task scene'
SCENE = trial.ROOT/'scenes/davinci_si_articulated_verified.ttt'
SCENE_PIN = '8bff1b9e5af8c98a969d8ba6d6c2ea722c3e8070540439edeb84e27eda81c8d7'
LOCK = 'f48410e1fe8ab710ee2841ee63013b0c1178baca8688165e3f621f6f8dfa8591'
FIRST = OUT/'audit'
PROOF = OUT/'source_check'
AUDIT = OUT/'verified'
INTERRUPTED = {
    'start.json':'148e3215a09451cee2ed0fa5a5f7e72bc5e01ad652890e7c5bd1357f527477c5',
    'optical/view_5.json':'95cf0544c367c34a92f9e40e3348fe8c35705468113023db24e9b0b2f0718514',
    'optical/view_7.json':'aae7c8bb682d330a131e39aa297673ec9f56cf1ecb758cde37a751adea8f0dd1',
    'estimates/view_5.json':'a4b4ec8fb5c0f7c5726e04c126d061c150c26297d75a7a7db2045227bdd23b8a',
    'estimates/view_7.json':'5f979c6a1e71a7af5d5daa34c90a94981895d754cbf89635b5e3af88f3cd06ab',
}


def digest(source):
    return sha256(source.encode('utf8')).hexdigest()


def reconstruct(prefix):
    ensure(prefix.count('\n') == 3 and prefix.endswith('\n') and MARK not in prefix,
           'invalid scene prefix')
    source = simtools.refreshed_controller_source(prefix+MARK,tissue=True)
    ensure(digest(source) == trial.base.CUT.grip.bend.NATIVE,'wrong native controller')
    stock = trial.monitor.plain.stage(source,'stock')
    suffix = SNAP.read_text(encoding='ascii')
    ensure('phase4Snapshot' not in stock and suffix.count('function phase4Snapshot(') == 1,
           'wrong monitor staging')
    return dict(native=digest(source),original=digest(stock),snapshot=sha(SNAP),
                monitored=digest(stock+'\n'+suffix))


def inspect_scene(args):
    ensure(sha(SCENE) == SCENE_PIN and args.host == '127.0.0.1' and args.port == trial.base.PORTS[0]
           and args.workers == 1 and args.out.resolve() == PROOF and PROOF == PROOF.resolve()
           and args.stage_dir.resolve() == PROOF and not PROOF.exists()
           and trial.base.fixture.capacity() > 160.,'invalid source verification')
    ensure(sha(OUT/'shadow-lock.json') == LOCK and
           sha(SNAP) == read(OUT/'start.json')['sources'][SNAP.relative_to(trial.ROOT).as_posix()],
           'wrong observation source')
    PROOF.mkdir(exist_ok=False)
    with (TemporaryDirectory(dir=PROOF) as stage,
          LANE.isolated(args.launch_simulator,args.port,PROOF/'simulator.log') as instance):
        args.stage_dir = Path(stage)
        client,sim = LANE.base.connect(args)
        try:
            simtools.load_scene(client,sim,args,SCENE,'cut_task.ttt')
            ensure(sim.getSimulationState() == sim.simulation_stopped,'unexpected motion')
            code = sim.getStringProperty(simtools.aliases(sim)['RCMController'],'code').replace('\r\n','\n')
            head,found,_ = code.partition(MARK)
            ensure(found and sim.getSimulationState() == sim.simulation_stopped,'missing prefix')
        finally:
            client.socket.close(linger=0)
            client.context.term()
    ensure(sha(SCENE) == SCENE_PIN and instance['exited'] and instance['ports_free'],'source changed')
    proof = reconstruct(head)
    write(PROOF/'proof.json',dict(scene=SCENE_PIN,prefix=head,script=sha(Path(__file__)),
          simtools=sha(Path(simtools.__file__)),lock=LOCK,instance=instance,controllers=proof))
    print('stopped verification',sha(PROOF/'proof.json'),len(head),proof)


def verify_proof(proof):
    ensure(proof['scene'] == SCENE_PIN == sha(SCENE) and proof['instance']['ports_free']
           and proof['instance']['exited'] and proof['lock'] == LOCK
           and proof['script'] == sha(Path(__file__)) and proof['simtools'] == sha(Path(simtools.__file__))
           and proof['controllers'] == reconstruct(proof['prefix']),'unbound scene source')
    return proof['controllers']


def check_transition(old,new,versions):
    ensure(old['controller_sha256'] == old['physics_sha256'] == versions['original']
           and new['controller_sha256'] == new['physics_sha256'] == versions['monitored'],
           'unauthorized controller change')
    expected = deepcopy(old['truth'])
    expected['contact_monitor']['snapshot'] = 763+9
    expected['grasp_signal_and_safety_monitor']['tissue_stats'] += 9
    for field in ('nodes','cut_length','cut_line_tension'):
        expected['tension_until_m6'][field] += 9
    ensure(new['truth'] == expected,'different mechanical queries')
    skip = {'physics_sha256','controller_sha256','dedicated','truth','run_sha256'}
    ensure(set(old) == set(new) and all(old[k] == new[k] for k in old.keys()-skip),
           'changed trajectory or checkpoint')


def support(folder,slot,registered):
    """Keep the old scene check on its original input, prove the unique derived script on the repeat."""
    previous = native.OUT/slot
    before = read(native.HOME/'finish.json')['slots'][slot]
    ensure(entry.fixture.verify_slot(folder,slot) == registered and folder == OUT/slot,
           'unbound monitored record')
    frame,stats = original_support(previous,slot,before)
    versions = verify_proof(read(PROOF/'proof.json'))
    result = read(folder/'result.json')
    check_transition(read(previous/'result.json'),result,versions)
    ensure(registered['preload'] == before['preload'] and registered['support'] == before['support'],
           'changed preload or step history')
    with np.load(folder/'support.npz',allow_pickle=False) as f:
        actual = entry.projection.orthogonal([f['u'],f['v'],np.cross(f['u'],f['v'])])
        nodes,tcp = f['nodes'],f['tcp']
    ensure(len(nodes) == len(tcp) == 891 and np.array_equal(frame,actual)
           and entry.fixture.parent.joint.digest(nodes,tcp,*actual[:2],128) == registered['preload']
           and entry.verify_support(result,nodes,actual) == stats,'changed physical audit')
    return actual,stats


original_support = entry.support


def registration(pin):
    ensure(pin == LOCK and INTERRUPTED == {p.relative_to(FIRST).as_posix():sha(p)
           for p in FIRST.rglob('*') if p.is_file()},'changed interrupted analysis')
    start = initial_registration(pin)
    ensure(start == read(FIRST/'start.json'),'different optics, code or observations')
    versions = verify_proof(read(PROOF/'proof.json'))
    for slot in SLOTS:
        with trial.base.first.layout():
            support(OUT/slot,slot,read(OUT/'finish.json')['slots'][slot])
    return dict(**start,interrupted=INTERRUPTED,proof=sha(PROOF/'proof.json'),
                controllers=versions,recovery=sha(Path(__file__)))


initial_registration = original.registration


def score():
    paths = dict(AUDIT=AUDIT,OPTICAL=AUDIT/'optical',ESTIMATES=AUDIT/'estimates')
    with (patch.multiple(original,registration=registration,**paths),patch.object(entry,'support',support)):
        original.score(LOCK)
    ensure(all(sha(AUDIT/p) == h for p,h in INTERRUPTED.items() if p != 'start.json'),
           'replayed measurements changed')
    print('verified unchanged exposure replay',sha(AUDIT/'summary.json'))


if __name__ == '__main__':
    parser = trial.base.pilot.parser()
    parser.add_argument('action',choices=('source','verify'))
    args = parser.parse_args()
    if args.action == 'source':
        inspect_scene(args)
    else:
        ensure(args.out.resolve() == AUDIT and not AUDIT.exists(),'wrong recovery destination')
        score()
