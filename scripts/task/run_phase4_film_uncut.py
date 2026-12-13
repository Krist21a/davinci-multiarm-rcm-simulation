"""Unprinted tapered cross-section. No change to the bond or blade physics."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
from unittest.mock import patch

import run_phase4_snapshot as snap
import run_phase4_uncut as uncut
from run_phase4_uncut import ROOT,base,check,plain,pilot

FILM = ROOT/'src/tissue/phase4_film.lua'
SPEC = ROOT/'config/task/phase4_film_uncut_v1.json'
EVIDENCE = ROOT/'validation/task'


def taper(source):
    code = plain.replace(source,'local function render()',FILM.read_text(encoding='ascii')+'\nlocal function render()')
    code = plain.replace(code,'local half=vmul(guideAxis,T.layer/2)',
                         "assert(T.nu==24 and T.nv==14 and T.layer>=.000100)")
    code = plain.replace(code,'local offset=T.offsets[k] or half',
                         '''local h=filmThickness(k,T.layer)
            assert(not T.offsets[k] or h==T.layer,'contact outside grip tab')
            local offset=T.offsets[k] or vmul(guideAxis,h/2)''')
    return plain.replace(code,'                        inside[k]=true',
                         '''                        assert(edgeColumn(k)<=5,'admission outside grip tab')
                        inside[k]=true''')


def registration(build):
    batch = uncut.registration()
    spec = base.load(SPEC)
    gate = EVIDENCE/'phase4_snapshot_v1/live.json'
    prior = EVIDENCE/'phase4_range_v1/summary.json'
    check(base.sha256(gate)==spec['snapshot'] and base.load(gate)['exact']
          and base.sha256(prior)==spec['range'] and not any(r['passed'] for r in base.load(prior)['scores'].values())
          and spec['sides']==['control','film'] and spec['full_edge_columns']==6
          and spec['thin_from_edge_column']==9 and spec['film_m']==.0001, 'unregistered cross-section')
    batch.update(stage=spec['id'],cross_section=spec,build=snap.fast.approved(build))
    files = [FILM,Path(__file__),SPEC,gate,prior,snap.LUA,Path(snap.__file__),Path(snap.fast.__file__),
             ROOT/'scripts/analysis/verify_phase4_film.py',ROOT/'scripts/tests/test_phase4_film.py']
    for p in files:
        batch['mechanical_sources'][p.relative_to(ROOT).as_posix()] = base.sha256(p)
    return batch


class Closed(snap.SnapshotWorld):
    def call(self,name,*args):
        if name=='setGrip' and args[0]==self.index[self.cutter]:
            raise ValueError('cutter disabled in film preflight')
        return super().call(name,*args)


def worker(port,jobs):
    a = jobs[0][0]
    group = a.out.parent.parent.name
    check(group==a.group and a.out.parent.name=='stock','wrong cross-section')
    native = plain.stage
    def stage(code, specimen):
        original = native(code,specimen)
        return taper(original) if group=='film' else original
    with patch.object(plain,'stage',stage),patch.object(uncut,'UncutWorld',Closed):
        return uncut.worker(port,jobs)


def launch(a, reg):
    pilot.collect(a,dict(reg,specimen='stock'),worker)


if __name__ == '__main__':
    p = pilot.parser()
    p.add_argument('--build',type=Path,required=True)
    args = p.parse_args()
    check(args.port==24780 and args.workers==4,'dedicated lanes')
    batch = registration(args.build)
    args.out.mkdir(parents=True,exist_ok=False)
    base.write(args.out/'registration.json',batch)
    with ProcessPoolExecutor(2) as pool:
        futures = []
        for i,group in enumerate(batch['cross_section']['sides']):
            a = copy(args)
            a.group,a.workers,a.port,a.out = group,2,args.port+2*i,args.out/group/'stock'
            futures.append(pool.submit(launch,a,batch))
        for f in futures:
            f.result()
