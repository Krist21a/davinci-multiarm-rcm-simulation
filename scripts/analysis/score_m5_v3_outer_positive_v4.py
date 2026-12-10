"""Independently replay the registered v4 positives and final material evidence."""
import argparse
import json
from pathlib import Path

from audit_m5_v3_optics_attribution_v1 import ROOT, digest, load, verified
from score_m5_v3_outer_positive_v3 import examine, verdict
from seam_topology import material_state


PLAN = ROOT/'config/task/m5_v3_positive_outer_v4.json'
REQUIRED = [('BELOW',3),('BELOW',5),('BELOW',7),('TARGET',9)]


def score(folder,case,plan):
    optical,run = examine(folder,case,plan)
    seal = load(folder/'registration.json')
    for path in (PLAN,Path(__file__).resolve(),ROOT/plan['controller']):
        verified(path,seal['sources'][path.relative_to(ROOT).as_posix()])
    truth = run.get('truth_reads_by_purpose',{})
    if 'untagged' in truth:
        raise ValueError('untagged truth in live trace')
    structure = edges_sha = None
    if run.get('final_constraints_sha256'):
        edges_sha = run['final_constraints_sha256']
        structure = material_state(load(verified(folder/'final_constraints.json',edges_sha)))
        recorded = json.loads(json.dumps(structure))
        if recorded!=run.get('final_structure'):
            raise ValueError('independent material replay differed')
    goal = plan['cases'][case]
    result = verdict(optical,dict(run,final_structure=structure))
    sequence = [(x['verdict'],x['prefix_mm']) for x in optical['receipts']]
    expected = REQUIRED+[('TARGET',10)] if goal==10 else REQUIRED
    faces = None if structure is None else list(structure['faces'][goal-1])
    accepted_moves = bool(run['moves']) and all(m['accepted'] for m in run['moves'])
    result.update(required_sequence_passed=sequence==expected,
                  closure_count_passed=run.get('closures')==len(expected),
                  both_terminal_faces_cut=faces==[False,False],terminal_faces_intact=faces,
                  final_constraints_sha256=edges_sha,all_moves_accepted=accepted_moves,
                  failure=run.get('failure'),cleanup_error=run.get('cleanup_error'),
                  scoring_error=run.get('scoring_error'))
    result['passed'] &= (result['required_sequence_passed'] and result['closure_count_passed']
                         and result['both_terminal_faces_cut'] and accepted_moves)
    return result,run['run_id']


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=Path,required=True)
    args = parser.parse_args()
    plan = load(PLAN)
    cases = {}
    ids = set()
    for case in plan['cases']:
        cases[case],run_id = score(args.batch/case,case,plan)
        ids.add(run_id)
    if len(ids)!=2:
        raise ValueError('expected two independently started cases')
    result = dict(plan_sha256=digest(PLAN),scorer_sha256=digest(Path(__file__)),
                  cases=cases,passed=all(r['passed'] for r in cases.values()),authorizes_disturbances=False)
    with (args.batch/'decision.json').open('x',encoding='utf-8',newline='\n') as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write('\n')
    print({case:(r['state'],r['passed'],r['reason']) for case,r in cases.items()},flush=True)
