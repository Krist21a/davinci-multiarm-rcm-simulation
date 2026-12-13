"""Frozen first-closure diagnostic. No simulation commands or controller changes."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

import verify_phase3_bilateral_vision as audit
from verify_phase3_bilateral_vision import base, camera, check, cut, optics, write

ROOT = optics.ROOT
sys.path.insert(0, str(ROOT/'scripts/tests'))
from test_lua_safety import LuaRuntime

SPEC = ROOT/'config/task/phase3_first_sweep_v1.json'
TISSUE = ROOT/'src/tissue/tissue.lua'


def aligned(fk, q, limits):
    """Compute the pose without access to any material positions or damage."""
    pose = fk.pose(q)
    pivot = fk.blade_local()[0][0]
    angle = np.arctan2(pivot[0], -pivot[2])
    c, s = np.cos(angle), np.sin(angle)
    x, z = pose[:, 0], pose[:, 2]
    answer = cut.grip.tool_pose.solve(fk.pose, q, limits, pose[:, 3], s*x+c*z, c*x-s*z,
                                      yaw_col=0, tol_p=1e-6, tol_axis=.0001)
    target = answer['q']
    check(answer['converged'] and np.max(np.abs(target[:2])) <= 3
          and np.all((limits[0] <= target) & (target <= limits[1]))
          and np.linalg.norm(fk.pose(target)[:, 3]-pose[:, 3]) <= 1e-6, 'pose-only IK refused')
    return target, float(np.rad2deg(angle))


def lua_numbers(array):
    a = np.asarray(array, dtype=float)
    check(np.isfinite(a).all(), 'nonfinite geometry')
    if a.ndim == 0:
        return repr(float(a))
    return '{'+','.join(lua_numbers(v) for v in a)+'}'


def sweep(runtime, fk, pose, xyz, uncut):
    """Run the canonical Lua cutter and unsupported-face release on a snapshot."""
    check(xyz.shape == (14, 24, 3), 'unexpected snapshot geometry')
    rot, tip = pose[:, :3], pose[:, 3]
    joints = [(rot@p+tip, rot@a) for p, a in fk.blade_local()]
    positions = lua_numbers([tip, joints[0][0], joints[1][0]])
    axes = lua_numbers([j[1] for j in joints])
    nodes = lua_numbers(xyz.reshape(-1, 3))
    with TemporaryDirectory(prefix='phase3_', dir='.') as folder:
        out = Path(folder)/'edges.txt'
        # Only the simulator API and the mesh display are stubbed. The
        # production tissueCreate and tissueCut functions build and cut the
        # same transverse-hinge constraint network, in their original order.
        source = TISSUE.read_text(encoding='utf8')+f"""
local pos,axis={positions},{axes}
arms={{{{arm='psm2',tcp=1,grip={{2,3}}}}}}
hasInstrumentCapability=function() return true end
sim={{handle_world=-1,
    getObjectPosition=function(h) return pos[h] end,
    getObjectMatrix=function(h)
        local a=axis[h-1]
        return {{0,0,a[1],0,0,0,a[2],0,0,0,a[3],0}}
    end,
    getSimulationTime=function() return 0 end}}
render=function() end
tissueCreate({{origin={{0,0,0}},u={{1,0,0}},v={{0,1,0}},nu=24,nv=14,
    spacing=.001,cut_radius=.0003,seam_mode='surface'}})
T.x={nodes}
tissueCut(1,.5,0)
local out=assert(io.open('{out.parent.name}/edges.txt','w'))
for _,s in ipairs(T.springs) do
    out:write(s.a-1,' ',s.b-1,' ',s.alive and 1 or 0,'\\n')
end
out:close()
"""
        runtime.run(source)
        table = np.loadtxt(out, dtype=int)
    original = np.asarray(uncut, dtype=int).reshape(-1, 3)
    lookup = {tuple(sorted((a, b))): alive for a, b, alive in table}
    check(len(lookup) == len(original) == len(table) and np.all(original[:, 2] == 1), 'wrong topology')
    return np.array([[a, b, lookup[tuple(sorted((a, b)))]] for a, b, _ in original]).ravel()


def evaluate(runtime, fk, pose, xyz, uncut, u, v):
    edges = sweep(runtime, fk, pose, xyz, uncut)
    state = base.DamageBaseline(uncut).score(edges.tolist())
    line = -pose[:, :3]@fk.blade_local()[0][0]
    entry = xyz[0, 11:13].mean(0)
    tip = pose[:, 3]
    crossing = tip+line*((entry-tip)@v)/(line@v)
    lost = sorted(sorted((int(a), int(b))) for a, b, alive in edges.reshape(-1, 3) if not alive)
    goal = sorted([i, i+d] for i in (11, 35, 59) for d in (1, 25))
    return edges, dict(entry_lateral_mm=float(1000*(crossing-entry)@u), lost=lost,
                       off_centre=len(audit.off_centre(edges)), prefix=state['prefix_rows'],
                       partial=state['farthest_partial_row_end'], exact_three=lost == goal)


def score(root, row, fk, runtime):
    folder = root/row['mode']/row['name']
    data = base.load(optics.verify(folder/'run.json', row['run_sha256']))
    record = base.load(optics.verify(folder/'result.json', row['result_sha256']))
    name = '005_work'
    check(data['closures'] == 1 and list(data['captures'])[-1] == name
          and not data['captures'][name]['closed'], 'not the last open pre-closure frame')
    with camera.file_for(folder, name, data['captures'][name]) as raw:
        q = raw['q']
    target, angle = aligned(fk, q, np.asarray(data['tool_limits']))
    with camera.file_for(folder, name, data['scoring_sidecars'][name], True) as side:
        xyz = side['nodes_world']
        check(side['simulation_time_s'].item() == record['tissue']['cut_events'][0]['t']
              and np.array_equal(q, side['q']) and np.linalg.norm(fk.pose(q)[:, 3]-side['tcp_world']) < 1e-5,
              'unbound closure snapshot')
    with np.load(optics.verify(folder/'support.npz', record['support_sha256']), allow_pickle=False) as z:
        u, v = z['u'], z['v']
    uncut = base.load(optics.verify(folder/'uncut.json', data['uncut_sha256']))
    edges, observed = evaluate(runtime, fk, fk.pose(q), xyz, uncut, u, v)
    check(np.array_equal(edges, base.load(optics.verify(folder/'final.json', record['final_sha256']))),
          'Lua replay does not match the observed cut')
    _, candidate = evaluate(runtime, fk, fk.pose(target), xyz, uncut, u, v)
    return dict(name=row['name'], mode=row['mode'], run_sha256=row['run_sha256'], angle_deg=angle,
                original=observed, aligned=candidate)


def verify(root, out):
    spec = base.load(SPEC)
    check(base.sha256(root/'registration.json') == spec['source_registration_sha256']
          and base.sha256(TISSUE) == spec['tissue_sha256'], 'source mismatch')
    out.mkdir(parents=True, exist_ok=False)
    write(out/'registration.json', dict(plan=spec, sources={p.name: base.sha256(p) for p in
          (SPEC, Path(__file__), Path(audit.__file__), TISSUE, ROOT/'scripts/tests/test_lua_safety.py')}))
    history = audit.verify(root)
    fk, runtime = camera.model(), LuaRuntime()
    cases = [score(root, row, fk, runtime) for row in history['cases']]
    result = dict(id=spec['id'], registration_sha256=base.sha256(out/'registration.json'), cases=cases,
                  replayed=len(cases), exact_three=sum(r['aligned']['exact_three'] for r in cases))
    write(out/'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root, args.out)
    print('Replay', result['replayed'], 'aligned exact first cuts', result['exact_three'])
