"""Run the same four slots with the native closed-frame receipt bound in every worker."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import run_phase4_surface_resume_v1 as trial
from run_phase4_surface_resume_v1 import ROOT,DATA,HOME,read,sha,check,surface
from phase4_surface_resume import FIRST,SECOND,START,END,signed,eye,witness,active

ID = 'phase4_surface_resume_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'c1274a0ef982504a61ea006291ef99c649db3f0350e75a5bcfc2385a4203973f'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
PRIOR_SPEC,PRIOR_PIN = trial.SPEC,trial.PIN
REGISTER,WORKER = trial.registration,trial.worker


def receipt(d,hd):
    shot = d[hd]
    optical = d['cycles']['2']['images'][hd]['result']
    closed = hd in (FIRST,SECOND)
    check(hd in (FIRST,SECOND,START,END) and shot['consumed'] and optical['bound']
          and optical['jaw']==('closed' if closed else 'open') and optical['digest']==shot['digest'],
          'unbound blade observation')
    if not closed:
        check(shot['decision']['digest']==shot['digest'] and shot['decision']['encoder_mm']<=.40,
              'unverified open placement')
    return optical['digest']


def evidence(d,images,loaded,hd,direct,radii):
    """The fresh HD and wide exposures are primary. Passive noise repeats never enter a vote."""
    signed.verified(d)
    check(radii==signed.RADII and hd in (FIRST,SECOND,START,END),'unregistered support check')
    last = d['recovery']['observed'][-1]
    wide = 'dual_'+hd
    a = d['observations']['arrival']
    held = d['cycles']['2']['hold'][hd]
    check(d[wide]['paired_digest']==d[hd]['digest']==receipt(d,hd) and d[hd]['consumed']
          and d[wide]['steps']==d[hd]['steps'] and d[wide]['stamp']==d[hd]['stamp']
          and held['timing']['functional'] and held['ids'][1]==eye.source.sensor.optics.fingerprint(
              eye.reference(images,hd)),'mismatched current pair')
    value = eye.witness(a['call']['result'],d['hold']['arrival']['reply'],loaded,active.origin_frames(d,images),
                        (images[hd],images[wide]),direct,radii)
    keys = ('second_park',active.dual.key(0),last,d['dual_evidence'][last]['wide'],hd,wide)
    check(value['images']==[a['digest'],*(d[k]['digest'] for k in keys)],'reused primary camera')
    proof = witness.verify_wide(value['report'],value['movement'],signed.reconstruct(d))
    return dict(value,check=proof)


def registration():
    cfg = read(SPEC)
    check(sha(PRIOR_SPEC)==PRIOR_PIN and sha(SPEC)==PIN and cfg==dict(read(PRIOR_SPEC),id=ID,
          receipt_amendment=cfg['receipt_amendment']),'different study')
    batch = REGISTER()
    for path in (Path(__file__),PRIOR_SPEC):
        key = path.relative_to(ROOT).as_posix()
        check(batch['acquisition_sources'].setdefault(key,sha(path))==sha(path),'changed receipt source')
    return batch


@contextmanager
def bound():
    with (patch.multiple(trial,ID=ID,SPEC=SPEC,PIN=PIN,OUT=OUT,STAGE=STAGE,LUA=LUA,REPORT=REPORT,
                         worker=worker,registration=registration),patch.object(surface,'evidence',evidence)):
        yield


def worker(port,jobs):
    with bound():
        check(trial.OUT==OUT and surface.evidence is evidence,'incorrect child process binding')
        return WORKER(port,jobs)


def run(args):
    with bound():
        trial.run(args)


if __name__=='__main__':
    parser = trial.pilot.parser()
    parser.description = __doc__
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--collect')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    mode.add_argument('--observe')
    mode.add_argument('--compare')
    run(parser.parse_args())
