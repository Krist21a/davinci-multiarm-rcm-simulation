"""Repeat the registered last-placement comparison with the geometric bisector fallback."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import phase4_blade_span_replay as prior
import phase4_blade_bisector as local
from phase4_blade_span_replay import ROOT,HOME,DATA,read,sha,check,lock,chain

ID = 'phase4_blade_span_v2'
OUT = DATA/ID
ORIGINAL = prior.registration
ASSESS = prior.assess
SUMMARY = prior.summarize
PREVIOUS = HOME/prior.ID
PIN = '5812c6e42b9a4e56cf3643d0e403ecb31f9eb493622acea52c043a826fe5dcfc'


def registration():
    plan = ORIGINAL()
    report = read(PREVIOUS/'summary.json')
    check(sha(PREVIOUS/'summary.json')==PIN and report['lock']==sha(PREVIOUS/'lock.json')
          and report['scores']==sha(PREVIOUS/'scores.json') and not report['passed']
          and plan==read(PREVIOUS/'start.json'),'changed span comparison')
    files = (Path(__file__),Path(local.__file__),Path(local.bisector.__file__),PREVIOUS/'summary.json')
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(plan,id=ID,modes=list(local.MODES),previous=PIN,
        design=plan['design']+' Retain the unchanged V9 comparison and the two intact-centre options only. '
          'For those options only, on the specific failed common-direction test after all separate '
          'bases fail, evaluate the physical angle bisector in the same optical frame. Repeat all '
          'original tests. Every previously generated candidate must give identical sweep results. '
          'Require all nominal eligible near states. No independent sample or motion credit.')


def assess(folder,record,runtime,model):
    result = ASSESS(folder,record,runtime,model)
    for mode,item in result.items():
        item['bisector'] = record[mode].get('candidate',{}).get('bisector',False)
    return result


def summarize(rows):
    with patch.object(prior,'local',local):
        report = SUMMARY(rows)
    previous = read(PREVIOUS/'scores.json')
    counts = dict.fromkeys(local.MODES,0)
    for key,row in rows.items():
        check(bool(row)==bool(previous[key]),'different eligible population')
        for mode,item in row.items():
            previous_item = previous[key][mode]
            if item['bisector']:
                check(mode!='original' and item['basis']=='joint'
                      and previous_item['error']=='no shared direction at joint estimate',
                      'unjustified angular fallback')
                counts[mode] += 1
            else:
                check(item==dict(previous_item,bisector=False),'unrelated change to original plan')
    return dict(report,bisectors=counts)


@contextmanager
def study():
    # ORIGINAL obtains the registered v1 options from the module globals.
    def setup():
        with patch.multiple(prior,ID=PREVIOUS.name,local=local.previous):
            return registration()
    with patch.multiple(prior,ID=ID,OUT=OUT,local=local,registration=setup,assess=assess,summarize=summarize):
        yield


if __name__=='__main__':
    with study():
        if sys.argv[1:]==['--predict']:
            prior.predict()
        else:
            check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
            prior.score(sys.argv[2])
