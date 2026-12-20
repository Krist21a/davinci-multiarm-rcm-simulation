"""Count decisions and distinct simultaneous evidence separately. Archived development scores only."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parents[2]/'validation/task'
GROUPS = ('dual_confirmation_v2','confirmed_rows_v1','open_sync_v1','open_registered_v1','right_lead_v1',
          'right_reserve_v3','signed_reserve_v1','surface_resume_v2','normal_resume_v1')
SLOTS = tuple('probe_'+str(i)+'_0' for i in range(4))
SUPPORT = 'support refused at '


def require(condition):
    if not condition:
        raise ValueError('unverified paired stop record')


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def group(path):
    def records(name):
        p = path/name
        s = read(p/'summary.json')
        require(s['scores']==digest(p/'scores.json') and s['lock']==digest(p/'lock.json') and
                read(p/'lock.json')['start']==digest(p/'start.json') and s['attempts']==4)
        data = read(p/'scores.json')
        require(tuple(data)==SLOTS)
        return s,data
    recovery,a = records('recovery')
    dual,b = records('dual')
    require(dual['recovery_pin']==digest(path/'recovery/summary.json') and
            recovery['physical']==digest(path/'lock.json') and recovery['steps']==dual['steps'])
    return {n:record(a[n],b[n]) for n in SLOTS}


def reason(error,action,mode):
    if error=='insufficient optical span' and mode=='conflict':
        return 'conflicting_readings'
    if error=='overstretch after active recovery' and action=='overstretch_veto':
        return 'recovery_veto'
    if error=='uncertain or conflicting dual view before motion':
        return 'wide_rejection'
    if error and error.startswith(SUPPORT):
        return {'missing':'missing_support','would_pull':'pull_requested',
                'overstretch_veto':'support_veto','dispersion':'dispersion'}.get(action,'other_support')
    return 'other'


def record(a,b):
    """Never substitute the preceding wide frame for an absent observation at the actual stop."""
    t = b['steps']
    require(t==a['support']['steps'] and a['error']==b['error'] and a['verified']==b['verified'] and
            a['damage']['lost']==b['lost'] and a['closures']==b['closures'] and
            all(x['tick']<=t for x in b['rows']))
    error = b['error'] or ''
    shot = a['recovery']['shots'][-1]
    stage,local,mode = None,None,None
    if error.startswith(SUPPORT):
        stage = error[len(SUPPORT):]
        local = a['hold'][stage]['action']
    elif shot['tick']==t:
        stage = 'recovery_'+str(len(a['recovery']['shots'])-1)
        local,mode = shot['measured']['action'],shot['mode']
    label = reason(error,local,mode)
    if b['verified']:
        require(b['withdrawn'] and b['released'] and b['lost']==18 and not b['off_axis'])
        label = 'complete'
    out = dict(tick=t,stage=stage,category=label,local=local,paired=False,original=error,lost=b['lost'])
    if mode:
        out.update(hd=shot['hd']['action'],transverse=(shot.get('transverse') or {}).get('action'))
    if label=='conflicting_readings':
        require(local=='missing' and out['hd']!=out['transverse'] and out['transverse'] is not None)
    pairs = [r for r in b['rows'] if r['tick']==t and r['tag']==stage]
    if not pairs:
        return out
    require(len(pairs)==1)
    q = pairs[0]
    require(local==q['local'] and len(set(q['images']))==2 and len(q['geometry'])==64 and
            set(q['loaded'])=={'left','right','full'})
    material = {k:x['action'] for k,x in q['loaded'].items()}
    return dict(out,paired=True,images=q['images'],geometry=q['geometry'],material=material)


def summarize(data):
    observations = defaultdict(list)
    for batch in data.values():
        require(tuple(batch)==SLOTS)
        for item in batch.values():
            observations[item['category']].append(item)
    report = {}
    for k,items in observations.items():
        paired = [x for x in items if x['paired']]
        report[k] = dict(count=len(items),paired=len(paired),
            image_pairs=len({tuple(x['images']) for x in paired}),
            material_snapshots=len({x['geometry'] for x in paired}),
            all_in_band=sum(all(y=='in_band' for y in x['material'].values()) for x in paired))
    return report


def inspect(groups=GROUPS):
    require(len(set(groups))==len(groups) and all(g and g.replace('_','').isalnum() for g in groups))
    return {g:group(HOME/('phase4_'+g)) for g in groups}


if __name__=='__main__':
    groups = (*GROUPS,*sys.argv[1:])
    print(json.dumps(summarize(inspect(groups)),indent=2))
