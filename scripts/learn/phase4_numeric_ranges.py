"""Bind explicit inclusive noise ranges as well as the pre-existing public stream ledger."""
import re

import phase4_seed_ledger as ledger
from phase4_families import ROOT, require

HISTORY = ROOT/'validation/task/phase4_narrow_development_v1'
REVIEW = ROOT/'validation/task/phase4_joint_review_v1'
HISTORIC = '7582402ff06da0944120aebf4fc593d9b44581182289d769e752c4f1b5290a66'
STOP = 'b1c2577280042b31967fc17da9373e9a0035d39e292c420c6b8df1f8e3e5444e'
LOCK = '35130dc3ac033df5015c373ef336df6390b6fc2da69c81df2516b5ac27cbd425'
REVIEW_SPEC = ROOT/'config/task/phase4_joint_review_v1.json'
REVIEW_PIN = 'f910cf2efcd4efa172d225cbd686f1c887ba867243cdc80b12995b7f7fca0f4a'


def explicit(files):
    """Use only public metadata already enumerated by the ledger, never holdout files."""
    found = {}
    for key,pin in files.items():
        path = ROOT/key
        require(path.is_relative_to(ROOT/'config') and ledger.digest(path)==pin,'changed metadata')
        obj = ledger.read(path)
        if not isinstance(obj,dict):
            continue
        value = obj.get('range')
        if not isinstance(value,str) or '..' not in value:
            continue
        match = re.fullmatch(r'([0-9]+)\.\.([0-9]+)',value)
        require(match is not None,'ambiguous range')
        lo,hi = map(int,match.groups())
        require(lo<=hi,'negative range')
        found[key] = (lo,hi+1)
    return found


def validate(start,size,seeds,spans,ranges):
    """The just-registered public seed_base and n must be the only reservation."""
    require(type(start) is int and type(size) is int and size>0 and start>=0,'invalid stream')
    interval = start,start+size
    require(spans.count(interval)==1 and seeds.intersection(range(*interval))=={start}
            and all(b<=start or a>=start+size for a,b in spans if (a,b)!=interval),
            'overlapping public stream')
    require(all(b<=start or a>=start+size for a,b in ranges.values()),'overlapping explicit range')


def check_registration(spec):
    seeds,spans,_,files = ledger.inventory()
    key = spec.relative_to(ROOT).as_posix()
    require(files[key]==ledger.digest(spec),'unregistered source')
    cfg = ledger.read(spec)
    ranges = explicit(files)
    validate(cfg['seed_base'],cfg['n'],seeds,spans,ranges)
    return {k:files[k] for k in ranges}


def quarantine():
    """This development conflict is real. Retain both original reservations and both outcomes."""
    files = [HISTORY/'schedule.json',HISTORY/'stop.json',REVIEW/'lock.json',REVIEW_SPEC]
    require([ledger.digest(p) for p in files]==[HISTORIC,STOP,LOCK,REVIEW_PIN],'different evidence')
    plan,stop,lock,spec = map(ledger.read,files)
    reg = REVIEW/'registration.json'
    require(lock['registration.json']==ledger.digest(reg) and ledger.read(reg)['binding']==spec
            and stop['schedule']==HISTORIC and stop['earlier'][0]['family']==0
            and stop['earlier'][0]['acquired'] and not stop['qualified'],'unverified history')
    ids = list(range(spec['seed_base'],spec['seed_base']+spec['n']))
    rows = [r for r in plan['jobs'] if r['seed'] in ids]
    require(len(plan['jobs'])==768 and [r['seed'] for r in rows]==ids==list(range(4150000,4150004))
            and all(r['family']==0 and r['split']=='train' for r in rows)
            and all(slot+'/run.json' in lock for slot in spec['slots']),'unbound conflict')
    return dict(occupied=ids,previous_family=0,previous_split='train',stage=spec['id'],
                independent=False,qualification=False,history=HISTORIC,stop=STOP,review=LOCK)
