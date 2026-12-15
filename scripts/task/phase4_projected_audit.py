"""Bind the original displacement checker before installing the mixed-load hook.

Only the audit dispatch changes. Both archived measurement functions and all
thresholds remain in their registered files. No re-acquisition or re-prediction.
"""
from pathlib import Path
from unittest.mock import patch

import phase4_projected_pilot as experiment
from phase4_projected_pilot import pilot,sha,read,check

BASE_MEASURE = pilot.measured
MIXED_MEASURE = experiment.measured
RECOVERY = experiment.HOME/'audit-recovery.json'


def measured(tcp,u,v,job):
    # inspect() has already bound its local hook. The original mixed checker
    # must delegate to the base implementation, never to its own hook.
    with patch.object(pilot,'measured',BASE_MEASURE):
        return MIXED_MEASURE(tcp,u,v,job)


def execute(a,reg,plan,part,model,prior,score):
    if a.action!='audit':
        return experiment.execute(a,reg,plan,part,model,prior,score)
    with patch.object(experiment,'measured',measured):
        return experiment.execute(a,reg,plan,part,model,prior,score)


if __name__=='__main__':
    args = experiment.parser().parse_args()
    note = read(RECOVERY)
    folder = args.out/'pilot'
    check(args.action=='audit' and note['schedule']==args.pin==sha(experiment.PLAN)
          and note['adapter']==sha(Path(__file__)) and note['lock']==sha(folder/'pred/lock.json')
          and note['acquisition']==sha(folder/'finish.json') and not (folder/'summary.json').exists()
          and not (folder/'audit').exists(),'unregistered recovery')
    roster = experiment.register(args)
    history = experiment.history(args)
    execute(args,roster,experiment.PLAN,'pilot',None,history,pilot.pilot_result)
