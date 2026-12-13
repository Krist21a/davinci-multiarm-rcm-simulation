"""Offline fixed command preflight only. Do not attach a feedback policy to the replay."""
from pathlib import Path
import shutil
from time import perf_counter
from unittest.mock import patch

import run_phase4_snapshot as snap
from run_phase4_snapshot import ROOT,base,check,pairs,pilot,plain
import phase4_height as height

SPEC = ROOT/'config/task/phase4_height_replay_v1.json'
PROOF = ROOT/'validation/task/phase4_height_v1'


def approved(directory):
    reg = base.load(PROOF/'registration.json')
    result = base.load(PROOF/'summary.json')
    check(result['exact'] and result['comparisons']==10008
          and result['registration_sha256']==base.sha256(PROOF/'registration.json')
          and reg==base.load(directory/'registration.json') and result==base.load(directory/'summary.json')
          and all(base.sha256(ROOT/f)==pin for f,pin in reg['sources'].items())
          and base.sha256(directory/height.DLL)==result['dll_sha256'],'unverified height kernel')
    return result


def registration(build,second):
    plan = snap.registration(build)
    cfg = base.load(SPEC)
    prior = ROOT/'validation/task/phase4_snapshot_v1/live.json'
    check(base.sha256(prior)==cfg['snapshot'] and base.load(prior)['exact'],'unverified monitor')
    plan.update(stage=cfg['id'],height=approved(second),speed_plan=cfg)
    for p in (SPEC,prior,Path(__file__),PROOF/'registration.json',PROOF/'summary.json',
              ROOT/'scripts/analysis/verify_phase4_height_replay.py'):
        plan['acquisition_sources'][p.relative_to(ROOT).as_posix()]=base.sha256(p)
    return plan


def defer(code):
    code = plain.replace(code,'local function tissueStep()', '''local redraw=0
function phase4HoldDisplay(steps)
    assert(redraw==0 and steps>=1 and steps<=30)
    redraw=steps
    return true
end
local function tissueStep()''')
    return plain.replace(code,'    releaseUnsupported()\n    render()\nend\n\nfunction tissueStats()',
                         '''    releaseUnsupported()
    if redraw>0 then redraw=redraw-1 end
    if redraw==0 then render() end
end

function tissueStats()''')


class FixedWorld(snap.SnapshotWorld):
    def start(self):
        native = plain.stage
        parent = self.args.height
        dll = (self.args.stage_dir/height.DLL).resolve()
        check(not dll.exists(),'unexpected staging file')
        shutil.copyfile(parent/height.DLL,dll)
        check(base.sha256(dll)==approved(parent)['dll_sha256'],'staging mismatch')
        def improved(code,kind):
            return defer(height.stage(native(code,kind),dll))
        with patch.object(plain,'stage',improved):
            super().start()

    def steps(self,n):
        # Draw at every hold boundary. Never defer through a command, a
        # shutter, setup, unexpected callback or a feedback intervention.
        handler = self.on_step
        trial = getattr(handler,'__self__',None)
        if n>1 and trial is not None and trial.r['mode']=='fixed' and handler==trial.watch:
            check(self.call('phase4HoldDisplay',n) is True,'redraw schedule refused')
        return super().steps(n)


def worker(port,jobs):
    t = perf_counter()
    original = pairs.joint.episode
    def measured(w,plan,r,data):
        try:
            original(w,plan,r,data)
        finally:
            base.write(w.args.out/'timing.json',w.timing_summary())
    with patch.object(plain,'PlainWorld',FixedWorld),patch.object(pairs.joint,'episode',measured):
        result = pairs.worker(port,jobs)
    print('elapsed',port,perf_counter()-t,flush=True)
    return result


if __name__=='__main__':
    p = pilot.parser()
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--height',type=Path,required=True)
    a = p.parse_args()
    pilot.collect(a,registration(a.build,a.height),worker)
