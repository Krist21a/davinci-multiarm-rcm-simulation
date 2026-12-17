"""Check the live review ID and its archived representation against the same shutter."""
from contextlib import contextmanager
from unittest.mock import patch

import phase4_bank_review as previous
from phase4_bank_review import (chain,check,session,current,script,seal,MODE,prepare,rim,use,WORKER,
                                optical,prior)

ORIGINAL = previous.near


def canonical(pair):
    verdict = pair['verdict']
    token = verdict['token']
    check(pair['accepted'] is True and type(token) in (tuple,list) and len(token)==2
          and all(type(k) is int for k in token) and type(pair['token']) is list
          and all(type(k) is int for k in pair['token']) and list(token)==pair['token']==[3,29]
          and pair['work']['closures']==3 and pair['work']['tick']==28,
          'invalid terminal approach receipt')
    # Copy just the serialized planning input. The live veto and saved review stay untouched.
    return dict(pair,verdict=dict(verdict,token=list(token)))


def near(d,n,*args):
    if n==3:
        d = dict(d,fourth=canonical(d['fourth']))
    return ORIGINAL(d,n,*args)


@contextmanager
def development():
    with previous.development(),patch.object(chain,'near',near):
        yield


def worker(out,lua,port,jobs):
    with patch.object(prior,'near',near):
        return previous.worker(out,lua,port,jobs)
