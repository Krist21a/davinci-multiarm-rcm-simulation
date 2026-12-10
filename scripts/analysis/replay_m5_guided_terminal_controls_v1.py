"""Read archived optical controls before opening the structural seam labels."""
import argparse
from pathlib import Path

import numpy as np

from replay_cell_v2 import ROOT, depths, digest, load, material_state, write
from m5_guided_bank_corridor_v2 import measure


SPEC = ROOT/'config/task/m5_guided_terminal_controls_v1.json'
SUFFIX = 'm5_guided_terminal_controls_v1_'


def capture_rows(run):
    return [r for r in run.get('events', []) if r['event']=='diagnostic_final_capture']


def predict(folder, frames):
    plan = load(SPEC)
    reg = folder/'registration.json'
    sources = (Path(__file__).resolve(),
               *(ROOT/'scripts/vision'/f for f in ('m5_guided_bank_corridor_v2.py',
                  'm5_guided_bank_corridor_v1.py','ruler_readout.py','cell_certificate_v1.py')),
               *(ROOT/'scripts/analysis'/f for f in ('replay_cell_v2.py','cell_v2_controls.py')),
               ROOT/'scripts/task/seam_topology.py')
    if any(digest(ROOT/k)!=sha for k,sha in plan['pins'].items()):
        raise ValueError('registered source changed')
    predictions = dict(protocol_sha256=digest(SPEC),registration_sha256=digest(reg),
                       sources={p.relative_to(ROOT).as_posix():digest(p) for p in sources},
                       results={})
    if any(digest(ROOT/k)!=sha for k,sha in load(reg)['sources'].items()):
        raise ValueError('acquisition source changed')
    for case in plan['cases']:
        path = folder/(case+'.json')
        row = dict(report_sha256=digest(path) if path.is_file() else None, frames={})
        predictions['results'][case] = row
        if not path.is_file():
            continue
        run = load(path)
        if run['registration_sha256']!=predictions['registration_sha256'] or run['case']!=case:
            raise ValueError('report does not belong to registered trial')
        captures = capture_rows(run)
        if len(captures)>1:
            raise ValueError('excess captures for a trial')
        if not captures:
            continue
        capture = captures[0]
        for tag,key,sha_key in (('blocked','pre_file','pre_sha256'),('cleared','file','sha256')):
            file = frames/(SUFFIX+case)/capture[key]
            if capture[key]!=file.name or digest(file)!=capture[sha_key]:
                raise ValueError('saved camera exposure pin changed')
            with np.load(file,allow_pickle=False) as f:
                z = f['depth']
                if z.shape!=(1920,2560) or abs(f['hfov_rad'].item()-np.deg2rad(20))>1e-6:
                    raise ValueError('unregistered camera optics')
                rgb,far = f['rgb'],f['far'].item()
                variants = [dict(sigma=s,**measure(rgb,d,far=far,sigma=s)) for s,d in depths(z)]
            row['frames'][tag] = dict(sha256=capture[sha_key],variants=variants)
    write(folder/'predictions.json',predictions)


def score(folder):
    plan = load(SPEC)
    p = folder/'predictions.json'
    pred = load(p)
    if (pred['protocol_sha256']!=digest(SPEC) or pred['registration_sha256']!=digest(folder/'registration.json')
            or any(digest(ROOT/k)!=sha for k,sha in pred['sources'].items())
            or set(pred['results'])!=set(plan['cases'])):
        raise ValueError('prediction sources changed')
    rows = []
    for case,cap in plan['cases'].items():
        source = pred['results'][case]
        if source['report_sha256'] is None:
            rows.append(dict(case=case,cap_m=cap,captured=False,reason='not run',qualified=False))
            continue
        path = folder/(case+'.json')
        if digest(path)!=source['report_sha256']:
            raise ValueError('raw report changed after prediction')
        r = load(path)
        events = r.get('events', [])
        cuts = [e for e in events if e['event']=='closure']
        reacq = [e['tick'] for e in events if e['event']=='post_closure_reacquired']
        moves = [e for e in events if e['event']=='diagnostic_final_advance_request']
        backoffs = [e for e in events if e['event']=='routine_post_bite_backoff']
        captures = capture_rows(r)
        lengths = [x['cut_length_m'] for x in r['observations']]
        row = dict(case=case,cap_m=cap,captured=bool(captures),reason=r.get('error') or r.get('reason'),
                   closures=[e['tick'] for e in cuts],reacquired=reacq,
                   peak_m=max(lengths,default=None),closed=r.get('actual_closed'),ready=r.get('actual_ready'),
                   qualified=False)
        rows.append(row)
        if not captures:
            continue
        capture, = captures
        fname = capture['structure_file']
        if fname!=case+'_structure.npz' or digest(folder/fname)!=capture['structure_sha256']:
            raise ValueError('unsealed structure')
        with np.load(folder/fname,allow_pickle=False) as s:
            before,after = s['before_edges'],s['after_edges']
        same = np.array_equal(before,after)
        state = material_state(after)
        mm = state['prefix_rows']
        verified = bool(not r['error'] and not r['cleanup_error'] and r['actual_closed'] and not r['actual_ready']
                        and lengths and lengths[0]==0 and max(lengths)<=.010+1e-12
                        and abs(lengths[-1]-mm*.001)<=1e-12 and same and state['farthest_row_end']<=10
                        and not any(s['faults'] or s['torn'] for s in r['observations'])
                        and len(cuts)==len(reacq)==len(backoffs)==3 and all(e['accepted'] for e in backoffs)
                        and all(e['direct_front'] and e['scissors_valid'] and 0<=e['fix_age']<=6
                                for e in cuts)
                        and all(e['tick']<reacq[i]<(cuts[i+1]['tick'] if i<2 else capture['tick'])
                                for i,e in enumerate(cuts))
                        and len(moves)==1 and moves[0]['fixed_cap_m']==cap)
        expected = ('BELOW',8) if mm==8 else ('TARGET',mm) if mm in (9,10) else None
        final = source['frames']['cleared']
        if final['sha256']!=capture['sha256']:
            raise ValueError('prediction does not match cleared exposure')
        variants = [dict(sigma=x['sigma'],verdict=x['verdict'],prefix_mm=x['prefix_mm'],why=x['reason'])
                    for x in final['variants']]
        correct = bool(expected and all((x['verdict'],x['prefix_mm'])==expected for x in variants))
        row.update(actual_mm=mm,farthest_row_end_mm=state['farthest_row_end'],structure_unchanged=bool(same),
                   optical=variants,mechanics_verified=verified,qualified=verified and correct)
    covered = sorted({r['actual_mm'] for r in rows if r['qualified']})
    decision = dict(predictions_sha256=digest(p),qualified_coverage_mm=covered,passed=covered==[8,9,10],
                    authorizes_motion=False,rows=rows)
    write(folder/'decision.json',decision)
    print(decision,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--frames',type=Path)
    a = p.parse_args()
    if a.stage=='predict':
        if a.frames is None:
            p.error('--frames required')
        predict(a.folder,a.frames)
    else:
        score(a.folder)


if __name__=='__main__':
    main()
