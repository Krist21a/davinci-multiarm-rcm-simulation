"""Read-only Q5 entrance diagnostic on the four known native P1 archives. No simulator."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','learn','vision')]
import phase4_dual_review as host
import phase4_work_sequence_replay as sequence
import run_stage2_s2c_closed_loop_v3_6 as frozen
from phase4_review_veto import fsm,check,optics,Veto,deadline

ID = 'phase4_dual_review_v1'
PILOT = host.ARCHIVE/'phase4_projection_v1/live.json'
WIDE = host.ARCHIVE/'phase4_wide_v1/registration.json'
NAMES = ['probe_0_0','probe_1_0','probe_2_1','probe_3_1']


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def emit(p,obj):
    with p.open('x',encoding='utf8',newline='\n') as output:
        json.dump(obj,output,allow_nan=False,indent=2)
        output.write('\n')


def verify(root):
    check(sha(PILOT) == '4875a7edb872ce9aacff98214a95153660995f1844e9bf3c960caf35231af58a'
          and sha(WIDE) == '0f080f7cfaa8e910f23f872418bf3473eb51286277cbdc7df23bbe71049c29aa',
          'changed pilot receipts')
    pilot = read(PILOT)
    check(pilot['exact'] and [x['name'] for x in pilot['comparisons']] == NAMES
          and sha(root/'registration.json') == pilot['registration_sha256'],'changed pilot order')
    pairs = {}
    for ref in pilot['comparisons']:
        name = ref['name']
        d = root/name
        check(sha(d/'result.json') == ref['result_sha256'] and
              sha(d/'run.json') == read(d/'result.json')['run_sha256'],'bad acquisition receipt')
        log = read(d/'run.json')['captures']
        views = read(d/'wide/wide.json')['captures']
        w,a,b = log['000_work'],log['001_review'],views['000_review']
        check(views == read(WIDE)['sensors'][name] and w['stamp'] < a['stamp']
              and all(a[k] == b[k] for k in ('stamp','cam_R','cam_t'))
              and all(x['closed'] is True for x in (w,a,b))
              and w['role'] == 'work' and a['role'] == b['role'] == 'review'
              and abs(b['focal']-host.K[2]) < 1.e-8
              and abs(a['focal']-1280/math.tan(math.radians(10))) < 1.e-8,'unpaired pilot')
        pairs[name] = {'000_work':w,'001_review':a,'wide/000_review':b}
        for key,meta in pairs[name].items():
            check(sha(d/(key+'.npz')) == meta['sha256'],'changed pilot image')
    return pairs


def register(root):
    host.parameters()
    files = [PILOT,WIDE,Path(__file__),host.CALIBRATION,host.PROOF,Path(host.__file__),
             Path(frozen.__file__),Path(fsm.__file__),Path(sys.modules[Veto.__module__].__file__),
             Path(sequence.optics.__file__),Path(host.projected.__file__),Path(optics.__file__),
             Path(host.packet.__file__),Path(host.projected.bridge.__file__),
             ROOT/'scripts/learn/s2c_online_perception_v3_6.py']
    return dict(id=ID,scope='Known development images only. No actuator, new family or online timing claim.',
                criterion='One uncut entrance per named pilot in order. All four require an independently '
                          'measured closed WORK at prefix zero, native wide UNCUT and projected UNCUT, '
                          'each read within 200 ms and the paired interlock passing. No retries or promotion. '
                          'Use archive order as worker ticks only. Always discard the dry reference. '
                          'A refused wide view must never continue. Record failures individually.',
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},pairs=verify(root))


def load(folder,key,meta):
    path = folder/(key+'.npz')
    check(sha(path) == meta['sha256'],'changed after registration')
    with np.load(path,allow_pickle=False) as z:
        check(set(z.files) == {'rgb','depth','valid'},'unexpected keys')
        inputs = tuple(np.ascontiguousarray(z[k]) for k in ('rgb','depth','valid'))
    if key.startswith('wide/'):
        rgb,depth,valid = inputs
        check(rgb.shape == (960,1280,3) and depth.shape == valid.shape == (960,1280)
              and rgb.dtype == np.uint8 and depth.dtype == np.float32 and valid.dtype == bool
              and np.isfinite(depth).all() and np.array_equal(depth > 0,valid) and valid.any()
              and depth.min() >= 0. and depth.max() <= host.K[-1],'invalid wide packet')
        return rgb,depth
    return host.packet.packet(meta['role'],inputs)


def run_one(folder,pair,work,narrow,pipe,models,selection):
    io = {k:load(folder,k,v) for k,v in pair.items()}
    work.reset()
    narrow.reset()
    initial = work.read(io['000_work'])
    result = initial['result']
    mark = result.get('landmark')
    measured = bool(not initial['late'] and result.get('bound') is True and result.get('jaw') == 'closed'
                    and result.get('mode') == 'measured' and mark and mark.get('cross_checked') is False
                    and type(mark['prefix']) is int and mark['prefix'] == 0)
    meta = pair['wide/000_review']
    pose = dict(R=np.asarray(meta['cam_R']),t=np.asarray(meta['cam_t']))
    # Fresh process per pilot. Only the ordering is encoded by these local ticks.
    token = (0,1)
    row = host.wide_read(pipe,io['wide/000_review'],token,True,pose)
    row['post_bite_mm'] = None
    receipt = pipe.request(dict(commit=False,tick=1,state='READ'))
    check(receipt['committed'] is False,'diagnostic committed a reference')
    start = perf_counter_ns()
    call = narrow.read(io['001_review'])
    call['ready_ms'] = (perf_counter_ns()-start)*1.e-6
    obs = call['result']
    secondary = dict(tag='entrance_work_ref',tick=0,closures=0,mm=0. if measured else None)
    gate = Veto(models,selection)
    failure = None
    try:
        deadline(initial['ms'])
        gate.reconcile(row,secondary,None,0,token,optics.fingerprint(io['wide/000_review']),
                       optics.fingerprint(io['001_review']),call)
    except fsm.Stop as exc:
        failure = str(exc)
    check(failure is None or gate.phase != 'advance','continued after a veto')
    return dict(work_measured=measured,work_ms=initial['ms'],wide=row['action'],wide_reason=row['reason'],
                wide_ms=row['ready_to_reply_ms'],narrow=obs['decision'],narrow_ms=call['ready_ms'],
                narrow_bound=obs['bound'],committed=receipt['committed'],veto=failure,passed=failure is None)


def main(root,out):
    out.mkdir(parents=True,exist_ok=False)
    reg = register(root)
    emit(out/'start.json',reg)
    models,selection = host.parameters()
    rows = {}
    with sequence.optics.channel(*sequence.archive.constants()) as work,host.projected.channel(models,selection) as narrow:
        for name,pair in reg['pairs'].items():
            pipe = frozen.Pipe(0)
            try:
                pipe.start()
                rows[name] = run_one(root/name,pair,work,narrow,pipe,models,selection)
                emit(out/(name+'.json'),rows[name])
                print(name,rows[name],flush=True)
            finally:
                pipe.close()
    check(reg == register(root),'changed sources or inputs during replay')
    passed = list(rows) == NAMES and all(row['passed'] for row in rows.values())
    emit(out/'summary.json',dict(start=sha(out/'start.json'),rows=rows,passed=passed,
                                 online=False,motion_authority=False,new_families=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    main(args.root,args.out)
