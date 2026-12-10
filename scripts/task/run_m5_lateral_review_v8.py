"""Acquire one guarded lateral ECM review with the unmodified retained print."""
import argparse
import json
from pathlib import Path

import run_same_bite as parent
from run_cut_task import REPO, add_arguments
from run_m5_endpoint_review_v4 import ACTIVE, PARENT, RESERVE, SPEC as REVIEW
from run_m5_retained_print_v7 import PRINT, RetainedFSM, RetainedWorld, SPEC as RETAINED

SPEC = REPO/'config/task/m5_lateral_review_v8.json'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_arguments(ap)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--evidence-out', required=True, type=Path)
    args = ap.parse_args()
    plan = json.loads(SPEC.read_bytes())
    args.targets = json.loads(ACTIVE.read_bytes())['recovery_targets']
    args.review_target = plan['review_target']
    if args.review_target != [-4.5, 4.5, .08] or args.review_target != args.targets[1] or REPO/plan['parent'] != RETAINED:
        raise ValueError('unregistered lateral review')
    args.reserve_m = json.loads(RESERVE.read_bytes())['advance_reserve_m']
    if args.reserve_m != .00015:
        raise ValueError('unregistered advance reserve')
    args.case = 'nominal'
    args.capture = None
    args.evidence_out.mkdir(exist_ok=False)
    files = (SPEC, RETAINED, PRINT, REVIEW, RESERVE, PARENT, Path(__file__).resolve(),
             *(Path(__file__).resolve().with_name(n) for n in ('run_m5_retained_print_v7.py',
               'run_m5_endpoint_review_v4.py', 'run_m5_sweep_reserve_v3.py', 'run_m5_guarded_post_bite_v2.py',
               'm5_guarded_post_bite_v2.py')), *(REPO/'scripts/vision'/n for n in (
               'm5_local_endpoint_v2.py', 'm5_local_endpoint_v3.py', 'row9_terminal.py')),
             REPO/'scripts/learn/tip_marker_gate_dev.py')
    return parent.run(args, world_class=RetainedWorld, fsm_class=RetainedFSM, active_spec=ACTIVE,
                      policy='lateral_review_v8', extra_sources=files)


if __name__ == '__main__':
    raise SystemExit(main())
