"""Compare matched optical branches against sealed simulation scores. No motion interface."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

import phase4_stage_conflict_cross as study
from phase4_stage_conflict_cross import (DATA,HOME,OUT,read,sha,check,lock,emit,GROUP,LARGE,
                                          ORIGINAL,first,memory,support,dual,SLOTS)
from phase4_pull_cadence import spans

TESTS = ('local','interval','outline','history')


def verify(row):
    check(row['ids']==row['alternate']['ids'] and len(set(row['ids']))==2
          and len(set([row['prior'],row['hd'],row['wide']]))==3,'mismatched image')
    for item in (row,row['alternate']):
        check(not item['authority'] and type(item['accepted']) is bool,'control action or missing reader')
        if 'tests' in row:
            tests = row['tests']
            check(tuple(tests)==TESTS and row['negatives']==8 and list(tests.values())==
                  sorted(tests.values(),reverse=True) and item['recheck']=={
                      k:first.propose(item['accepted'],item['cause'],x) for k,x in tests.items()},
                  'invalid review or inconsistent tests')


def grade(rows):
    for k in first.PINS:
        p = HOME/k
        check(sha(p/'scores.json')==read(p/'summary.json')['scores'],'different score')
    fixture = read(HOME/GROUP/'fixture/scores.json')
    active = read(HOME/memory.ID/'scores.json')['rows'][LARGE]
    for g,cases in rows.items():
        files = read(DATA/g/'lock.json')
        for n,seq in cases.items():
            start = 389 if g==GROUP else 352
            with np.load(dual.evidence(DATA/g/n,files,'support.npz'),allow_pickle=False) as z:
                nodes,tcp,u = (z[k] for k in ('nodes','tcp','u'))
            for i,row in enumerate(seq):
                verify(row)
                j = row['tick']-1
                if g==GROUP:
                    truth = fixture[n]['rows'][i]
                    ids = truth['images']
                else:
                    truth = active[n][-1]
                    ids = truth['images'][3:]
                check(ids==[row['hd'],row['wide']] and truth['tick']==j+1,'different image or time')
                state = sha256(nodes[[143,start,j]].tobytes()).hexdigest()
                row['state'] = state
                if 'tests' not in row:
                    check(i==0 and j==start and row['accepted'],'absent original check')
                    continue
                loaded = spans(nodes[143],nodes[j])
                relative = spans(nodes[start],nodes[j])
                arms = 1000.*((tcp[j,:,:,3]-tcp[start,:,:,3])@u)*[1.,-1.]
                normal = bool(all(abs(v)<=.12 for v in arms)
                              and all(x['action']=='in_band' for x in (*loaded.values(),relative['full'])))
                check(np.allclose(arms,truth['arms'],atol=1.e-8,rtol=0.) and normal==truth['reference']
                      and truth['target']==dual.LABEL[relative['full']['action']]
                      and (g==GROUP or state==truth['history']),'different physical target')
                row.update(reference=normal,arms=arms.tolist(),loaded={k:v['mm'] for k,v in loaded.items()},
                           relative=relative['full']['mm'])


def metrics(seq):
    def count(values):
        normal = sum(x['reference'] for x in seq)
        correct = sum(x['reference'] and ok for x,ok in zip(seq,values,strict=True))
        return dict(normal=correct,abnormal=sum(values)-correct,missed=normal-correct)
    def method(reader):
        branch = [x if ORIGINAL[x['group']]==reader else x['alternate'] for x in seq]
        return dict(accepted=count([v['accepted'] for v in branch]),
                    conflicts=sum(v['cause']=='surface_conflict' for v in branch),
                    recheck={k:count([v['recheck'][k] for v in branch]) for k in TESTS})
    return dict(n=len(seq),normal=sum(x['reference'] for x in seq),
                unique_states=len({x['state'] for x in seq}),methods={k:method(k) for k in ('base','calibrated')},
                secondary={k:count([v['tests'][k] for v in seq]) for k in TESTS})


def summarize(rows):
    check(list(rows)==[GROUP,LARGE] and list(rows[GROUP])==list(SLOTS)
          and list(rows[LARGE])==list(SLOTS[2:]),'different population')
    pool = []
    anchors = []
    for g,cases in rows.items():
        for seq in cases.values():
            check([x['tick'] for x in seq]==(list(first.TICKS) if g==GROUP else [515]),'changed timeline')
            for i,x in enumerate(seq):
                verify(x)
                check(x['historical']==(i==0) and ('reference' in x)==('tests' in x)==(g==LARGE or i!=0)
                      and (i or x['accepted']==(g==GROUP)),'invalid historical record')
                (anchors if 'tests' not in x else pool).append(dict(x,group=g))
    check(len(pool)==10 and len(anchors)==4 and len({x['hd'] for x in pool})==10,'changed comparison')
    return dict(challenges=metrics([x for x in pool if x['group']==GROUP]),
                refusals=metrics([x for x in pool if x['group']==LARGE]),
                actual_replayed=6,anchors_kept_by_alternate=sum(x['alternate']['accepted'] for x in anchors),
                negative_controls=sum(x['negatives'] for x in pool),readings=2*(len(pool)+len(anchors)),
                changed=sum(x['accepted']!=x['alternate']['accepted'] for x in pool+anchors),
                authority=False,qualification=False,new_trajectories=0,autonomous_completions=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==study.plan() and not (OUT/'scores.json').exists(),'unsealed estimates')
    rows = read(OUT/'predictions.json')
    grade(rows)
    report = summarize(rows)
    check(read(OUT/'lock.json')==lock(OUT),'changed optical results')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,scores=sha(OUT/'scores.json'),lock=pin,scorer=sha(Path(__file__))))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    score(sys.argv[1])
