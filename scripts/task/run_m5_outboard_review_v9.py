"""Acquire one guarded opposed camera view with physically separated bank stations."""
import argparse
import hashlib
import json
from pathlib import Path

import run_same_bite as parent
from run_cut_task import REPO, add_arguments
from run_m5_endpoint_review_v4 import ACTIVE, PARENT, RESERVE, SPEC as REVIEW
from run_m5_retained_print_v7 import NATIVE, RetainedFSM, RetainedWorld, SPEC as RETAINED

SPEC = REPO/'config/task/m5_outboard_review_v9.json'
PRINT = REPO/'src/tissue/retained_print_outboard_v9.lua'
STUDY = REPO/'config/task/m5b_ecm_view_study_v1.json'


class OutboardWorld(RetainedWorld):
    def start(self):
        if self.controller_sha256 != NATIVE:
            raise ValueError('unregistered native controller')
        s = self.sim
        source = s.getStringProperty(self.ctrl, 'code').replace('\r\n', '\n')+'\n'+PRINT.read_text(encoding='utf-8')
        s.setStringProperty(self.ctrl, 'code', source)
        if s.getStringProperty(self.ctrl, 'code').replace('\r\n', '\n') != source:
            raise ValueError('outboard print staging mismatch')
        self.controller_sha256 = hashlib.sha256(source.encode()).hexdigest()
        super(RetainedWorld, self).start()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_arguments(ap)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--evidence-out', required=True, type=Path)
    args = ap.parse_args()
    plan = json.loads(SPEC.read_bytes())
    args.targets = json.loads(ACTIVE.read_bytes())['recovery_targets']
    args.review_target = plan['review_target']
    if (args.review_target != [4.5, -4.5, .08] or REPO/plan['parent'] != RETAINED
            or args.review_target != json.loads(STUDY.read_bytes())['candidates_deg_deg_m'][6]):
        raise ValueError('unregistered opposed review')
    args.reserve_m = json.loads(RESERVE.read_bytes())['advance_reserve_m']
    if args.reserve_m != .00015:
        raise ValueError('unregistered advance reserve')
    args.case = 'nominal'
    args.capture = None
    args.evidence_out.mkdir(exist_ok=False)
    files = (SPEC, RETAINED, PRINT, STUDY, REVIEW, RESERVE, PARENT, Path(__file__).resolve(),
             *(Path(__file__).resolve().with_name(n) for n in ('run_m5_retained_print_v7.py',
               'run_m5_endpoint_review_v4.py', 'run_m5_sweep_reserve_v3.py', 'run_m5_guarded_post_bite_v2.py',
               'm5_guarded_post_bite_v2.py')), *(REPO/'scripts/vision'/n for n in (
               'm5_local_endpoint_v2.py', 'm5_local_endpoint_v3.py', 'row9_terminal.py')),
             REPO/'scripts/learn/tip_marker_gate_dev.py')
    return parent.run(args, world_class=OutboardWorld, fsm_class=RetainedFSM, active_spec=ACTIVE,
                      policy='outboard_review_v9', extra_sources=files)


if __name__ == '__main__':
    raise SystemExit(main())
