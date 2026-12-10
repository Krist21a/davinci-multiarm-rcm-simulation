"""Attribute diagnostic traces only to byte- and trajectory-matched failures."""
import argparse
from collections import Counter
from pathlib import Path

from replay_cell_v2 import ROOT, digest, load, write

ID = 'm5_guided_disturbance_fault_trace_v1'
MATRIX = 'm5_guided_benchmark_v2_disturbances_v1'
SPEC = ROOT/f'config/task/{ID}.json'
REF = ROOT/'validation/task'/MATRIX
PREFIX = 'fault_trace_'


def event_rows(r,name):
    return [e for e in r['events'] if e['event']==name]


def trace_rows(r,name):
    return event_rows(r,PREFIX+name)


def verify_file(folder,name,sha):
    f = folder/name
    if f.name!=name or digest(f)!=sha:
        raise ValueError(f'archive identity changed: {f}')


def verify_case(out,frames,registration,plan,case):
    ref_path,new_path = REF/(case+'.json'),out/(case+'.json')
    ref,r = load(ref_path),load(new_path)
    if r['registration_sha256']!=registration:
        raise ValueError(f'{case}: unregistered run')
    if r['error'] or r['cleanup_error']:
        raise ValueError(f'{case}: instrumentation run failed at runtime')
    for k in ('config','observations','log','transitions','ticks',
              'controller_sha256','truth_purposes','actual_closed','actual_ready','final_state',
              'reason','attempts_camera','structure_sha256'):
        if r[k]!=ref[k]:
            raise ValueError(f'{case}: diagnostic changed {k}')
    if [e for e in r['events'] if not e['event'].startswith(PREFIX)]!=ref['events']:
        raise ValueError(f'{case}: diagnostic changed control events')
    for report,local,case_frames in ((ref,REF,frames/(MATRIX+'_'+case)),(r,out,frames/(ID+'_'+case))):
        verify_file(local,report['structure_file'],report['structure_sha256'])
        for name in ('guided_prefix_review','retained_coded_exposure',PREFIX+'working_frame'):
            for e in event_rows(report,name):
                verify_file(case_frames,e['file'],e.get('frame_sha256') or e['sha256'])
    if [e['tick'] for e in trace_rows(r,'working_frame')]!=plan['working_frame_ticks'][case]:
        raise ValueError(f'{case}: missing or additional working exposures')
    return r


def classify_solve_events(r):
    """Pair each solver output with only the corresponding seed and in-solver FK trace."""
    seed,fk = None,[]
    rows = []
    for e in r['events']:
        name = e['event']
        if name==PREFIX+'seed':
            if seed is not None:
                raise ValueError('unfinished solve trace')
            seed = e
        elif name==PREFIX+'fk_refused' and e['in_solve']:
            fk.append(e)
        elif name==PREFIX+'solve':
            if seed is None or seed['tick']!=e['tick'] or any(x['tick']!=e['tick'] for x in fk):
                raise ValueError('solve lacks same-tick seed/result')
            result = e['result']
            if result is None:
                stage = 'fk_refused' if fk else 'missing_seed' if not seed['valid'] else 'unknown'
            else:
                stage = 'solved' if result['converged'] else 'not_converged'
            rows.append(dict(tick=e['tick'],stage=stage,target_m=e['target_m'],
                             seed_q=seed['q'],result=result,fk_refusals=[x['result'] for x in fk]))
            seed,fk = None,[]
    if seed is not None or fk:
        raise ValueError('unfinished solve trace')
    return rows


def noise_summary(r):
    align = [e for e in event_rows(r,'predicted_view') if e['phase']=='align'
             and e['selected_m'] is None and e['tick']>=34]
    ticks = [e['tick'] for e in align]
    if len(set(ticks))!=len(ticks):
        raise ValueError('ambiguous alignment tick')
    solves = [a for a in classify_solve_events(r) if a['tick'] in ticks]
    if Counter(a['tick'] for a in solves)!=Counter({e['tick']:len(e['candidates']) for e in align}):
        raise ValueError('alignment candidates not accounted for')
    return dict(alignment_ticks=ticks,solver_stages=dict(Counter(s['stage'] for s in solves)),
                never_visibly_scored=sum(c['clear'] is None for e in align for c in e['candidates']),
                recorded_candidates=solves,
                frame_estimates=[e for e in trace_rows(r,'estimate') if e['tick'] in (30,31,34,43)])


def slip_summary(r):
    transition = next((t for t in r['log'] if t.get('frm')=='ALIGN' and t.get('to')=='CUT'),None)
    if transition is None:
        raise ValueError('matched slip run never entered CUT')
    pre = transition['world_tick']
    clear = next(t for t in r['log'] if t.get('frm')=='CUT' and t.get('to')=='CLEAR_VIEW'
                 and t['world_tick']>pre)
    lost = clear['world_tick']
    forwarded = [a for a in event_rows(r,'predicted_view') if a['tick']>=pre and a['phase']=='advance']
    solves = [a for a in classify_solve_events(r) if a['tick']>=lost]
    return dict(aligned_tick=pre,front_loss_tick=lost,forward_candidates=forwarded,
                forward_reserve_events=[a for a in event_rows(r,'advance_reserve') if a['tick']>=pre],
                frame_estimates=[e for e in trace_rows(r,'estimate') if e['tick']>=pre],
                clear_commands=trace_rows(r,'clear'),clear_solves=solves,
                guarded_tool_commands=[a for a in trace_rows(r,'tool_command') if a['tick']>=pre])


def relax_summary(r):
    injected = event_rows(r,'relax')
    inject = min(e['tick'] for e in injected)
    first_clear = next(e['world_tick'] for e in r['log'] if e.get('to')=='CLEAR_VIEW')
    return dict(first_setup_clear_tick=first_clear,injection_tick=inject,loss_preceded_injection=first_clear<inject,
                confirmed_front_after_injection=[o['tick'] for o in r['observations']
                                                 if o['tick']>=inject and o['cut_site_visible']])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=Path,required=True)
    a = p.parse_args()
    plan = load(SPEC)
    if any(digest(REF/(k+'.json'))!=v for k,v in plan['pins'].items()):
        raise ValueError('source disturbance result changed')
    lock = a.out/'registration.json'
    reg = load(lock)
    if reg['policy']!=ID or any(digest(ROOT/k)!=v for k,v in reg['sources'].items()):
        raise ValueError('unregistered fault traces')
    sha = digest(lock)
    noise,slip = (verify_case(a.out,a.frames,sha,plan,c) for c in plan['windows'])
    result = dict(registration_sha256=sha,source_sha256=digest(Path(__file__)),control_trace_matched=True,
                  noise=noise_summary(noise),slip=slip_summary(slip),relax=relax_summary(load(REF/'relax.json')),
                  authorizes_motion=False,changes_prior_acceptance=False)
    write(a.out/'diagnosis.json',result)
    print('Noise stage counts:',result['noise']['solver_stages'])
    print('Slip:',result['slip'])
    print('Relax:',result['relax'])


if __name__=='__main__':
    main()
