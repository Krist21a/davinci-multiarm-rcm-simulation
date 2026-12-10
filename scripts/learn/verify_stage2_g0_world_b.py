"""Fresh scene vs fresh scene, byte-exact, all simulator steps (not just shutters)."""
import os
from pathlib import Path
import subprocess

import stage2_world_b_protocol_v1 as cfg


def frozen():
    files=[cfg.ROOT/os.fsdecode(s) for s in subprocess.check_output(['git','ls-files','-z'],cwd=cfg.ROOT).split(b'\0') if s]
    files.extend(p for d in cfg.OUT.parent.glob('s2a*_offline_v1') for p in d.rglob('*') if p.is_file())
    for d in ('scripts/task','src/tissue','config/task'):
        files.extend(p for p in (cfg.ROOT/d).glob('*') if p.is_file() and 'markerless_stage2_hinge_v1' not in p.name)
    # Even a checksum is a read. Closed split manifests stay outside the
    # byte inventory; the write guard and tracked-status check protect them.
    return {p.relative_to(cfg.ROOT).as_posix():cfg.sha(p) for p in sorted(set(files))
            if not set(s.lower() for s in p.parts)&{'d_train','d_val','d_cal','h1_holdout','h2_confirm'}}


def main():
    cfg.locks()
    from stage2_world_b_capture import check,run
    p=cfg.read(cfg.PROTO);check(p['status']=='DRAFT_PENDING_USER_SIGNATURE','signature state')
    check(all(cfg.sha(cfg.ROOT/n)==h for n,h in p['parent_sha256'].items()),'parent drift')
    if cfg.OUT.exists():
        check(all(x.name=='startup_empty_table_v1' and x.is_dir() for x in cfg.OUT.iterdir()),'existing evidence directory')
    else:
        cfg.OUT.mkdir(exist_ok=False)
    cfg.put(cfg.OUT/'preflight.json',dict(protocol_sha256=cfg.sha(cfg.PROTO),status=p['status'],protocol=p,
        frozen=frozen(),initial_dirty=subprocess.check_output(['git','status','--short','--untracked-files=no'],cwd=cfg.ROOT).decode(),
        study_sources={n:cfg.sha(cfg.ROOT/n) for n in cfg.NAMES if (cfg.ROOT/n).is_file()}))
    cases={}
    for j,case in enumerate(('nominal','relax_large','view_bias')):
        runs=[];hashes=[]
        for i,printed in enumerate((True,False)):
            r=run(case,.0001,printed,True,24830+2*j+i)
            path=cfg.OUT/(case+('_printed' if printed else '_markerless')+'_g0.json')
            cfg.put(path,r);runs.append(r);hashes.append(cfg.sha(path))
            print(case,'printed' if printed else 'markerless',r.get('steps'),r['error'],r['port_free'],flush=True)
            if not r['completed'] or not r['port_free'] or not r['simulator_exited']:
                break
        checks={};detail={}
        if len(runs)==2:
            a,b=runs
            checks.update(terminal=all(r['completed'] and r['error'] is None and r['closures']==4 for r in runs),
                no_residual=all(r['port_free'] and r['simulator_exited'] for r in runs),
                same_joints=a.get('joint_names')==b.get('joint_names'),
                commands=bool(a.get('commands')) and a['commands']==b.get('commands'),
                step_count=a.get('steps',0)>0 and a['steps']==b.get('steps'))
            for k in ('step','phase','t','nodes_sha256','edges_sha256','joints_sha256','rcm_sha256'):
                pairs=list(zip(a.get('step_trace',[]),b.get('step_trace',[])))
                bad=[(x['step'],x['phase']) for x,y in pairs if x[k]!=y[k]]
                checks[k]=bool(pairs) and checks['step_count'] and not bad
                detail[k]=dict(exact=len(pairs)-len(bad),compared=len(pairs),first_mismatch=bad[:1])
            checks['historical_checkpoints']=all(r.get('milestones') and all(x['archive_equal'] for x in r['milestones']) for r in runs)
        cases[case]=dict(passed=len(runs)==2 and bool(checks) and all(checks.values()),checks=checks,per_step=detail,
            steps=[r.get('steps') for r in runs],archive_points=[len(r.get('milestones',[])) for r in runs],run_sha256=hashes,
            errors=[r['error'] for r in runs],port_free=all(r['port_free'] for r in runs))
        if not cases[case]['passed']:
            break
    ok=len(cases)==3 and all(x['passed'] for x in cases.values())
    cfg.put(cfg.OUT/'g0_world_b.json',dict(protocol_sha256=cfg.sha(cfg.PROTO),cases=cases,passed=ok,
        port_free=all(c['port_free'] for c in cases.values()),hard_stop_unless_passed=True))
    return ok


if __name__=='__main__':
    raise SystemExit(0 if main() else 1)
