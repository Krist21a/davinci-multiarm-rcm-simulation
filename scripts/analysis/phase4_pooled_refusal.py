"""Independent prefix and original-image audit of the first pooled-return integration stop."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_pooled_resume_v1 as run
from phase4_pooled_resume_audit import dual,evidence,check,read,sha,ROOT,END,POST
from phase4_pooled_identity import identities
from phase4_dual_confirmation_audit import emit,SLOTS

OUT = run.OUT/'refusal'
BASE = run.normal


def compare(name,old,fresh):
    a,b = BASE.OUT/name,run.OUT/name
    def pair(path):
        return [read(evidence(p,f,path)) for p,f in ((a,old),(b,fresh))]
    previous,current = pair('run.json')
    ref,res = pair('result.json')
    t = len(res['monitor'])
    early = END not in current
    check(t==(len(ref['monitor']) if early else 534) and res['error']==(
          ref['error'] if early else 'unverified pre-cut reference') and POST not in current
          and 'pooled_evidence' not in current and res['dedicated']['exited'] and res['dedicated']['ports_free'],
          'different refusal or missing shutdown')
    files = [k for k in fresh if k.startswith(name+'/') and k.endswith('.npz')
             and not Path(k).name.startswith(('psm1_','psm3_')) and Path(k).name!='support.npz']
    images = [k for k in files if old.get(k)==fresh[k] and sha(BASE.OUT/k)==old[k] and sha(run.OUT/k)==fresh[k]]
    with (np.load(evidence(a,old,'support.npz'),allow_pickle=False) as x,
          np.load(evidence(b,fresh,'support.npz'),allow_pickle=False) as y):
        same = {k:np.array_equal(x[k][:t],y[k]) and len(y[k])==t for k in ('nodes','tcp')}
    same.update(pixels=files==images and len(files)>0,contacts=res['monitor']==ref['monitor'][:t],
                tracking=res['tracking']==ref['tracking'][:t],motion=res['moves']==ref['moves'][:len(res['moves'])],
                recovery=previous['recovery']['events']==current['recovery']['events'],
                decisions=previous['return_checks']==current['return_checks'])
    check(all(same.values()),'changed common prefix '+str((same,set(files)-set(images))))
    out = dict(tick=t,error=res['error'],paired=same,images=len(files),earlier=early)
    if not early:
        arr = current['observations']['arrival']['digest']
        end = current[END]['digest']
        frames = [dual.image(b,fresh,k,v) for k,v in (('arrival',arr),(END,end))]
        pairs = [identities(f) for f in frames]
        active = current['cycles']['2']
        baseline = previous['cycles']['2']['hold'][END]['normal_check']
        check(END not in active['hold'] and not current[END]['consumed'] and len(active['actions'])==4
              and active['actions']==previous['cycles']['2']['actions'][:4] and
              [x[0] for x in pairs]==[arr,end]==[baseline['images'][0],baseline['images'][-1]]
              and [x[1] for x in pairs]==baseline['ids'] and baseline['usable'] and
              all(x!=y for x,y in pairs),'unexplained image mismatch')
        out.update(native=[x[0] for x in pairs],tracking=[x[1] for x in pairs])
    return out


def verify(pin):
    files = read(run.OUT/'lock.json')
    old = read(BASE.OUT/'lock.json')
    check(pin==sha(run.OUT/'lock.json') and files==run.trial.live.seal(run.OUT,run.LUA)
          and sha(BASE.OUT/'lock.json')==sha(BASE.HOME/BASE.ID/'lock.json')
          and sha(run.SPEC)==run.PIN,'changed source')
    with run.bound(),run.trial.optics(),run.trial.route.development(),run.trial.candidate.development():
        rows = {n:compare(n,old,files) for n in SLOTS}
    check(sum(x['earlier'] for x in rows.values())==2,'unexpected stops')
    report = dict(physical=pin,reference=sha(BASE.OUT/'lock.json'),attempts=len(rows),qualification=False,
                  inputs={p.relative_to(ROOT).as_posix():sha(p) for p in (Path(__file__),Path(run.__file__),
                          Path(run.local.__file__),Path(sys.modules[identities.__module__].__file__),run.SPEC)},
                  paired_steps=sum(x['tick'] for x in rows.values()),paired_images=sum(x['images'] for x in rows.values()),
                  integration_stops=2,authority=False,independent_trials=0)
    OUT.mkdir(exist_ok=False)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==2,'physical seal required')
    verify(sys.argv[1])
