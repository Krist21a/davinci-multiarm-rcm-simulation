"""Explain a refused optical check from its measured branches, without granting an action."""
from math import isfinite

ACTIONS = ('missing','dispersion','would_pull','overstretch_veto','in_band')


def branch(m):
    action = m['action']
    if action not in ACTIONS:
        raise ValueError('unknown measurement')
    if action=='missing':
        if (m['usable'] is not False or m.get('e_out_mm') is not None
                or m.get('MAD_out_mm') is not None):
            raise ValueError('inconsistent absence')
        return dict(action=action,mm=None)
    a,b = m['e_out_mm'],m['MAD_out_mm']
    if not all(type(v) in (int,float) and isfinite(v) for v in (a,b)) or b<0.:
        raise ValueError('invalid optical value')
    label = ('dispersion' if b>.15 else 'overstretch_veto' if a<-.12 else
             'would_pull' if a>.12 else 'in_band')
    if (label!=action or m['usable'] is not (label!='dispersion')
            or len(set(m['rows']))<3):
        raise ValueError('contradictory optical value')
    return dict(action=label,mm=a)


def classify(values):
    # Only compare measurements made against the same loaded reference. The previous
    # frame defines a correspondence, never a second zero of material width.
    if values['selected']['action']=='overstretch_veto':
        return 'overstretch_veto'
    actions = {v['action'] for v in values.values()}
    if 'overstretch_veto' in actions:
        return 'branch_overstretch'
    if 'dispersion' in actions:
        return 'dispersion'
    if {'in_band','would_pull'}<=actions:
        return 'transverse_conflict' if 'transverse' in values else 'surface_conflict'
    if actions=={'missing'}:
        return 'missing_only'
    return 'unresolved'


def describe(event):
    current = event['reply']['current']
    values = dict(selected=branch(current['measurement']))
    if 'transverse' in current:
        values.update(hd=branch(current['baseline']['measurement']),
                      transverse=branch(current['transverse']['result']['guarded']))
    if 'initial_reply' in event:
        values['initial'] = branch(event['initial_reply']['current']['measurement'])
    if 'adjacent' in event:
        values['anchored'] = branch(event['adjacent']['anchored']['measurement'])
    if 'supplement' in event:
        s = event['supplement']
        values.update(surface=branch(s['independent']),tracked=branch(s['spans']['initial']['measurement']),
                      cross=branch(s['cross']))
    return dict(branches=values,cause=classify(values),authority=False)
