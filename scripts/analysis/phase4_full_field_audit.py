"""Independently check each change to full field and its restoration at the same instant."""
from types import FunctionType

import phase4_view_audit as previous
import phase4_full_field as session
from phase4_view_audit import replay,predict,chain,check


def field(d,r,observed,files,folder,model,condition,nodes,tcp):
    result = previous.field(d,r,observed,files,folder,model,condition,nodes,tcp)
    changes = d.get('field',{}).get('lens',[])
    check(len(observed)<=len(changes)<=len(observed)+int(not r['passed']),'unmatched optical switches')
    for key,change in zip(observed,changes):
        row = d[key]
        proof = row['before']
        check(change['start']==row['instant']['stamp'] and change['restored'] is True
              and session.matches(change['original'],session.REVIEW)
              and session.matches(change['wide'],session.FIELD)
              and change['wide']==[*proof['size'],proof['angle']]
              and session.matches(change['final'],tuple(change['original'])),'changed field or lens')
    result['restored'] = sum(c.get('restored') is True for c in changes)
    return result


def summarize(rows,batch):
    for row in rows.values():
        obs = row['field']
        check(obs['restored']>=len(obs['shots']) and (not obs['complete'] or obs['restored']==3),
              'missing optical restoration')
    return dict(previous.summarize(rows,batch),restored=sum(r['field']['restored'] for r in rows.values()))


def score(exp,pin):
    method = previous.score
    bindings = dict(method.__globals__,session=session,field=field,summarize=summarize,__file__=__file__)
    return FunctionType(method.__code__,bindings,method.__name__)(exp,pin)
