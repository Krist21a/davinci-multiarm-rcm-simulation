"""Re-evaluate the identical known frames with the shifted far-edge support."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_work_chart_check as initial
from phase4_work_chart_check import ROOT,require,read,sha
import phase4_work_chart_v2 as revision

PREVIOUS = ROOT/'validation/task/phase4_work_chart_v1'
prior_registration = initial.setup


def setup(root):
    r = prior_registration(root)
    summary = read(PREVIOUS/'summary.json')
    require(sha(PREVIOUS/'summary.json')=='9628336fbd7e624d632d2a0a56e987b34a14b04bde5736ec0ce6a3580773fb06'
            and not summary['passed'] and summary['lock']==sha(PREVIOUS/'lock.json')
            and all(sha(PREVIOUS/k)==h for k,h in read(PREVIOUS/'lock.json').items()),'changed prior')
    for p in (PREVIOUS/'summary.json',Path(__file__),ROOT/'scripts/vision/phase4_work_chart.py'):
        r['sources'][p.relative_to(ROOT).as_posix()] = sha(p)
    r['revision'] = 'Same archived frames, hypotheses and thresholds. Shift the 381-column support 48 px left.'
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    with patch.object(initial,'chart',revision),patch.object(initial,'setup',setup):
        (initial.predict if a.stage=='predict' else initial.score)(a.root,a.out)
