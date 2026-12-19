"""Non-actuating stillness and local support evidence for two co-timed fresh pairs."""
import numpy as np

import phase4_recovered_observer as observer
import phase4_stationary_peaks as peak
import phase4_support_refusal as diagnosis

require = observer.require


def original(event):
    info = diagnosis.describe(event)
    if 'supplement' in event:
        previous = diagnosis.branch(event['supplement']['spans']['previous']['measurement'])
        if previous['action'] not in ('missing','in_band'):
            info['cause'] = 'previous_alarm'
        info['previous'] = previous
    return dict(info,accepted=event['timing']['functional'],ids=event['ids'])


def eligible(info):
    # The old decision remains recorded. Only a conflict on the independent surface
    # measurement may lead to an advisory reinspection. No permission to continue.
    b = info['branches']
    status = {k:x['action'] for k,x in b.items()}
    return bool(not info['accepted'] and not info['authority'] and info['cause']=='surface_conflict'
                and status.get('tracked')=='in_band' and status.get('surface')=='would_pull'
                and status.get('selected')=='missing' and status.get('initial')=='missing'
                and status.get('anchored')=='missing' and all(v in ('in_band','missing') for k,v in
                    status.items() if k!='surface') and info['previous']['action'] in ('in_band','missing'))


def evidence(report,peaks,info,radii):
    result = observer.decide(report['local'],report['pairs'],radii)
    pair = report['pairs']['restart']
    require(all(report[k]==v for k,v in result.items()) and not peaks['authority']
            and peaks['negative_controls']==4 and peaks['images']==[pair['images'][2],pair['images'][4]]
            and all(pair['measurements']['wide_'+k]['sides']==[peaks['pairs'][side][k]['mm']
                for side in peak.shaft.SIDES] for k in peak.FEATURES))
    check = peak.screen(peaks['pairs'],np.asarray(peaks['axis']))
    require(all(peaks[k]==v for k,v in check.items()))
    quiet = result['tests']['both']
    return dict(hd=pair['images'][3],wide=pair['images'][4],anchors=[*report['pairs']['park']['images'][:3],
                *pair['images'][1:3]],original=info,joint=quiet,center=peaks['center'],
                stationary=quiet and peaks['center'],authority=False)


def compare(first,shots):
    require(len(shots)==2)
    all_views = [first,*shots]
    ids = first['anchors']+[x[k] for x in all_views for k in ('hd','wide')]
    require(len(ids)==len(set(ids))==11 and all(x['anchors']==first['anchors'] and not x['authority']
            and not x['original']['authority'] and x['stationary']==(x['joint'] and x['center'])
            for x in all_views) and len({x['original']['ids'][1] for x in all_views})==3
            and len({x['original']['ids'][0] for x in all_views})==1)
    usable = eligible(first['original']) and all(eligible(x['original']) or
             (x['original']['accepted'] and x['original']['branches']['selected']['action']=='in_band'
              and all(z['action'] in ('missing','in_band') for z in x['original']['branches'].values())
              and x['original'].get('previous',{}).get('action') in (None,'missing','in_band')) for x in shots)
    def both(k):
        return all(x[k] for x in shots)
    return dict(original=first['original']['accepted'],trigger=eligible(first['original']),
                concordant=usable,joint=both('joint'),center=both('center'),stationary=both('stationary'),
                recheck=bool(usable and all(x['stationary'] for x in all_views)),authority=False)
