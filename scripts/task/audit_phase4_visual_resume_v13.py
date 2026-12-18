"""Audit the sealed V13 data as a baseline replication, without the ineffective outer override."""
from unittest.mock import patch

import run_phase4_visual_resume_v13 as exp
import phase4_cross_audit as audit
import phase4_reference_route as route


def run(args):
    exp.check(args.workers==1 and args.out.resolve()==exp.OUT and args.stage_dir.resolve()==exp.STAGE,
              'wrong directories')
    exp.check(route.paths()['v13']==['phase4_paused_review_worker.py']*2
              and exp.sha(exp.OUT/'lock.json')=='44dd922b07e52c0ad68a4da7594716adfdc0215bccbc591ed0a4068d98421dbf',
              'not the original V13 baseline')
    # Recompute the original registration with its actual raster dependency. Both inner
    # channels still select the paused reader. Keep the original audit and all its checks.
    with (exp.approach.development(),exp.heading.development(),exp.live.development(),
          exp.wall.development(),exp.stage.development(),exp.adaptive.development()):
        if args.predict:
            audit.predict(exp,args.predict)
        else:
            with patch.object(exp.live.span.baseline,'near',exp.adaptive.near):
                audit.score(exp,args.score)


if __name__=='__main__':
    parser = exp.pilot.parser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict')
    mode.add_argument('--score')
    run(parser.parse_args())
