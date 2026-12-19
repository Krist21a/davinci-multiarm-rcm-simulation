"""Use this entry point for independent --predict and --score on both sealed series."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
import run_phase4_return_views_v1 as run
from run_phase4_return_views_v1 import sha,read,check,live,audit

SETUP = audit.setup


def evaluation(name):
    run.select(name)
    # The collector calls the bank fixture "parent". The inherited chain verifier needs
    # the original inward camera channel under this attribute. Do not mutate the collector.
    exp = SimpleNamespace(**vars(run))
    exp.parent = run.parent.parent
    check(callable(exp.parent.channel) and exp.parent_run is run.parent and exp.previous is run.parent.previous
          and exp.OUT.name==name and exp.ID==name,'incorrect inherited channel')
    return exp


def setup(exp,pin):
    return dict(SETUP(exp,pin),adapter=sha(Path(__file__)),channel=sha(Path(exp.parent.__file__)),
                correction='Bind exp.parent to the inward camera reader as in the original bank trial.',
                series=exp.ID,orders=[list(o) for o in run.orders(exp.ID)])


def review(name,predict,score):
    exp = evaluation(name)
    check(read(exp.OUT/'registration.json')==run.registration() and read(exp.OUT/'lock.json')==exp.seal(),
          'changed acquisition')
    with patch.object(live,'ORDERS',run.orders(name)),patch.object(audit,'setup',setup):
        if predict:
            check(not score and not (exp.OUT/'field').exists(),'repeated or mixed replay')
            audit.predict(exp,predict)
        else:
            check(score and not (exp.OUT/'field/scores.json').exists(),'repeated scoring')
            audit.score(exp,score)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name',choices=run.IDS)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    review(args.name,args.predict,args.score)
