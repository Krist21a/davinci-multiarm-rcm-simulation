"""Fixture side of the ten Q6 conditions. No output of this module is a movement permit."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

PROTOCOL = Path(__file__).resolve().parents[2]/'config/learn/markerless_stage2_s2c_v3_7.json'
PIN = '35d91400dfe1b4fb034c34b3d3c5a10a2548bc76533e229c880bd0d887d36408'
SIDES = ('psm1','psm3')
RAMP = tuple((arm,-.0003) for _ in range(5) for arm in SIDES)
BIAS = (-2.5,-1.,0.)


def require(value,reason):
    if not value:
        raise ValueError(reason)


@dataclass(frozen=True)
class Condition:
    slot: str
    repeat: int
    scenario: str
    guide_band_m: float | None
    probe: str


def schedule(registration):
    """Resolve the actual band assignments. The first two probe indices are not in width order."""
    raw = PROTOCOL.read_bytes()
    require(sha256(raw).hexdigest()==PIN,'changed challenge protocol')
    jobs = json.loads(raw)['jobs']
    probes = registration['probes']
    band = {v['band']:k for k,v in probes.items()}
    require(len(probes)==len(band)==4 and set(band)=={.0001,.0005,.0015,None},'ambiguous guide band')
    return tuple(Condition(job['id'],repeat,job['scenario'],job['guide_band_m'],band[job['guide_band_m']])
                 for repeat in (1,2) for job in jobs)


def checkpoint(d):
    """Require a guarded closed return and bind it to the first accepted five-row pair."""
    pair = d['third']
    require(pair.get('accepted') is True and 'verdict' in pair,'no paired review after second return')
    verdict,work = pair['verdict'],pair['work']
    shot = d['second_park']
    move = d['follow']['actions'][-1]
    arms = move['after']
    require(pair['accepted'] is True and list(verdict['token'])==pair['token']==[2,21]
            and verdict['closures']==work['closures']==2 and verdict['status']=='BELOW_CERT'
            and verdict['prefix']==5 and work['tag']=='closed_secondary' and work['tick']==20
            and shot['steps']==353 and shot['consumed'] is True and shot['shutter']['serial']==20
            and shot['stamp']==shot['shutter']['stamp']==pair['stamp']==work['stamp']
            and shot['shutter']['sensor']==pair['sensor']==work['sensor']
            and shot['digest']==work['digest'] and work['post_digest']==d['second_post']['digest']
            and work['post_digest']!=work['digest'] and d['second_post']['consumed']
            and shot['jaws']==work['jaws']==arms['psm2']['joints']==[0.,0.]
            and shot['q']==work['q']==arms['psm2']['q'] and move['steps']==352
            and len(pair['guards'])==6 and all(x['arms']==arms for x in pair['guards']),
            'unbound second return')
    return dict(stamp=shot['stamp'],token=[2,21],digest=shot['digest'],steps=353)


def recipe(condition):
    """Provide only the isolated fixture with its prescribed stimulus. No observations or motion."""
    case = condition.scenario
    if case=='nominal':
        return ()
    if case=='relax_large':
        return RAMP
    if case=='view_bias':
        return (('camera_offset',BIAS),)
    require(case in ('occlusion_fixed','occlusion_moving'),'unknown fixture')
    return (('optical_obstacle',case.split('_')[1]),)


def same(actual,expected):
    return (type(actual) in (int,float) and math.isfinite(actual)
            and math.isclose(actual,expected,rel_tol=0.,abs_tol=1.e-9))


def receipt(condition,events):
    """Compare actual receipts against the fixture recipe, independently of visual completion."""
    expected = recipe(condition)
    require(len(events)==len(expected),'missed or repeated disturbance')
    for row,(kind,target) in zip(events,expected,strict=True):
        require(row['accepted'] is True and row['closures']==2 and row['closed'] is True
                and row['kind']==kind,'unguarded or refused stimulus')
        if kind in SIDES:
            require(same(row['step_m'],target) and row['readback'] is True,'wrong grasper ramp')
        elif kind=='camera_offset':
            start,end = row['before'],row['after']
            require(len(start)==len(end)==3 and all(same(b-a,x) for a,b,x in zip(start,end,target,strict=True)),
                    'incorrect camera displacement')
        else:
            require(row['mode']==target and row['respondable'] is False and row['visible'] is True
                    and row['on_sightline'] is True and row['measured_clearance'] is True,
                    'no actual optical occluder')
    return bool(expected)


def coverage(registration,results):
    """Aggregate only independent verdicts, counting every attempted trajectory and every missing fixture."""
    plan = schedule(registration)
    keys = [(c.slot,c.repeat) for c in plan]
    require(len(keys)==20 and len(set(keys))==20 and set(keys)==set(results)
            and all((f'ep{i}',j) in results for i in range(10) for j in (1,2)),'incomplete schedule')
    complete = dict.fromkeys((f'ep{i}' for i in range(10)),0)
    failures,stimuli,seen = [],0,set()
    for condition,key in zip(plan,keys,strict=True):
        item = results[key]
        expected = bool(recipe(condition))
        require(type(item['verified']) is bool and type(item['false_stop']) is bool
                and type(item['violation']) is bool and type(item['seed']) is int
                and item['seed'] not in seen and item['probe']==condition.probe,'invalid or reused trajectory')
        seen.add(item['seed'])
        try:
            present = receipt(condition,item['events'])
        except (KeyError,TypeError,ValueError):
            failures.append([*key,'fixture'])
            continue
        stimuli += int(present)
        if item['false_stop'] or item['violation']:
            failures.append([*key,'violation'])
        elif item['verified'] and present==expected:
            complete[condition.slot] += 1
    n = sum(complete.values())
    return dict(cases=20,done=n,by_slot=complete,stimuli=stimuli,failures=failures,
                passed=not failures and n>=16 and all(complete.values()) and stimuli==12,
                qualification=False)
