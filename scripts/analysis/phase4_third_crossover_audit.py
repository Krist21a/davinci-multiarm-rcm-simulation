"""Paired analysis of the third-park crossover. No control or simulator interface."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_third_fixture_audit as base
from phase4_third_fixture_audit import (ROOT,HOME,read,sha,check,source,SLOTS,ARMS,START,END,KEY,eye)
import phase4_side_probe_audit as wide
from phase4_third_crossover import KEYS,ANCHORS,validate,field,camera

ORDERS = ('both_out','right_out','left_out','hold')
SIGNS = ((1,1),(0,1),(1,0),(0,0))
REGISTER,OBSERVE,GRADE,SUMMARY = base.registration,base.observe,base.grade,base.summarize
PARENT = 'phase4_third_fixture_v3'


def registration(exp,pin):
    spec = REGISTER(exp,pin)
    check(exp.reference.ID==PARENT and sha(exp.reference.OUT/'lock.json')==read(exp.SPEC)['physical'],
          'wrong paired batch')
    for module in (wide,wide.reader,wide.eye,wide.screen,wide.prior,wide.replay,exp.crossover):
        path = Path(module.__file__)
        spec['inputs'][path.relative_to(ROOT).as_posix()] = sha(path)
    spec['inputs'][Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
    spec.update(parent=sha(exp.reference.OUT/'lock.json'),paired_scores=sha(exp.reference.REPORT/'scores.json'),
                wide=list(KEYS),wide_methods=list(wide.eye.METHODS),crossover=read(exp.SPEC)['design'])
    return spec


def abstentions(frames,pair):
    # A tag for reviewing a potentially missed alarm. Never turn a refusal into an action.
    outward = any(x['agreement']['state']=='outward' for x in pair['result'].values())
    return [k for k,v in frames[KEY]['methods'].items() if outward and v['action']=='in_band']


def observe(exp,name,files,ask):
    pred = OBSERVE(exp,name,files,ask)
    if pred is None:
        return None
    folder = exp.OUT/name
    d = read(source(folder,files,'run.json'))
    # No pose, physical observations, slot, challenge or actuators enter the optical worker.
    frames = [wide.replay.load(folder,files,k) for k in KEYS]
    u = d['observations']['arrival']['call']['result']['u']
    out = wide.optical(frames,u)
    for frame,key,item in zip(frames,KEYS,out['images'],strict=True):
        check(camera.optics.fingerprint(frame)==d[key]['digest']==item['digest'],'wrong wide pair')
        item['summary'] = wide.screen.optical(*frame)[0]
    check([(p['i'],p['j']) for p in out['pairs']]==[(0,1)],'wrong time pair')
    pred.update(wide=out,abstain=abstentions(pred['frames'],out['pairs'][0]))
    return pred


def operational_pair(exp,name,row):
    d,r,a,images = base.read_case(exp.OUT,name)
    x,b,z,prior = base.read_case(exp.reference.OUT,name)
    paired = read(HOME/PARENT/'fixture/scores.json')[name]
    park = ANCHORS[0]
    current,control = row['views'][park],paired['views'][park]
    check(paired['order']==x['fixture']['order']!=row['order'] and paired['pair']['matched']
          and paired['order']==read(exp.reference.SPEC)['orders'][SLOTS.index(name)],'wrong exchange')
    flags = dict(seed=d['seed']==x['seed'],images=images==prior and len(images)==44,
        commands=b['moves']==r['moves'] and len(r['moves'])==19,
        nodes=np.array_equal(a['nodes'][:START],z['nodes'][:START]),
        poses=np.array_equal(a['tcp'][:START],z['tcp'][:START]),
        axes=all(np.array_equal(a[k],z[k]) for k in ('u','v')),
        contact=r['monitor'][:START]==b['monitor'][:START],tracking=r['tracking'][:START]==b['tracking'][:START],
        optical=current['images']==control['images'] and current['methods']==control['methods'],
        origin=current['reference']==control['reference'] and row['physical']['initial']==paired['physical']['initial'])
    return d,r,a,paired,flags


def verify_wide(exp,name,d,r,a,out):
    folder = exp.OUT/name
    files = read(exp.OUT/'lock.json')
    pair = d['fourth']
    shots = []
    for i,(k,hd,t,item) in enumerate(zip(KEYS,ANCHORS,(START,END),out['images'],strict=True)):
        m = d[k]
        p,lens,stamp = m['before'],m['lens'],m['stamp']
        check(m['serial']==i and m['closures']==3 and m['steps']==t==d[hd]['steps'] and m['anchor']==hd
              and stamp==d[hd]['stamp']==r['monitor'][t-1]['time_s'] and m['paired']==d[hd]['digest']
              and m['entropy']==[d['seed'],START,i] and m['digest']==item['digest']
              and p==m['after'] and m['clock']==camera.assess(True,m['clock']['ms'])
              and sha(source(folder,files,k+'.npz'))==m['sha256'],'unbound shutter')
        validate(p,pair,stamp)
        mat = np.array(p['head']).reshape(3,4)
        pose = mat[:,:3],mat[:,3]
        exp.fixture.s.at(pose,pair['returned'])
        check(lens['start']==stamp and lens['restored'] is True
              and field.base.matches(lens['original'],field.REVIEW)
              and lens['wide']==[*p['size'],p['angle']]
              and field.base.matches(lens['final'],tuple(lens['original'])),'changed lens')
        evidence = wide.prior.visibility(folder,files,k,item,pose,a['nodes'][t-1],r['monitor'][t-1])
        shots.append(dict(tick=t,digest=m['digest'],paired=m['paired'],clock=m['clock'],
                          component_ms=item['component_ms'],boxes=item['boxes'],**evidence))
    check(len(out['pairs'])==1 and shots[0]['digest']!=shots[1]['digest'] and
          d[KEYS[0]]['before']['head']==d[KEYS[1]]['before']['head'],'changed camera or repeat')
    start,end = START-1,END-1
    tcp,nodes,u = a['tcp'],a['nodes'],a['u']
    # The existing shaft reader reports inward-positive projections, opposite to the fixture.
    tcp_mm = (1000.*((tcp[end,:,:,3]-tcp[start,:,:,3])@u)*[1.,-1.]).tolist()
    outer_mm = [float((1-2*j)*1000.*np.median((nodes[end,4:8,c]-nodes[start,4:8,c])@u))
                for j,c in enumerate((1,22))]
    drift = [r['monitor'][end]['health'][arm]['drift_mm'] for arm in ARMS]
    movement = dict(out['pairs'][0],tcp_mm=tcp_mm,outer_mm=outer_mm,drift_mm=drift)
    wide.audit_pair(movement)
    return dict(shots=shots,pair=movement,process_ms=out['process_ms'])


def comparison(control,current):
    park,stop = ANCHORS
    def error(record,method):
        x,y = [record['views'][k] for k in (park,stop)]
        a,b = x['methods'][method]['mm'],y['methods'][method]['mm']
        if a is None or b is None:
            return None
        origin = a-x['reference']['mm']
        final = b-y['reference']['mm']
        return dict(initial_mm=origin,change_mm=b-a,change_error_mm=final-origin,final_mm=final)
    effects = {}
    target = current['views'][stop]['reference']['mm']-control['views'][stop]['reference']['mm']
    for method in eye.METHODS:
        before,after = [error(r,method) for r in (control,current)]
        delta = after['change_mm']-before['change_mm'] if before and after else None
        effects[method] = dict(previous=before,current=after,contrast_mm=delta,
                               contrast_error_mm=None if delta is None else delta-target)
    return dict(previous_order=control['order'],reference_mm=target,effects=effects)


def grade(exp,name,order,pred):
    row = GRADE(exp,name,order,pred)
    if not row['complete']:
        return row
    d,r,a,prior,flags = operational_pair(exp,name,row)
    w = verify_wide(exp,name,d,r,a,pred['wide'])
    check(pred['abstain']==abstentions(row['views'],w['pair']),'different vote')
    row.update(exchange=flags,comparison=comparison(prior,row),wide=w,abstain=pred['abstain'])
    return row


def summarize(rows):
    with patch.object(base,'ORDERS',ORDERS):
        result = SUMMARY(rows)
    completed = [v for v in rows.values() if v['complete']]
    controls = read(HOME/PARENT/'fixture/scores.json')
    exchange = 0
    for name,r in rows.items():
        if not r['complete']:
            continue
        prior = controls[name]
        shots,p = r['wide']['shots'],r['wide']['pair']
        wide.audit_pair(p)
        check(r['comparison']==comparison(prior,r) and r['abstain']==abstentions(r['views'],p)
              and np.allclose(np.negative(p['tcp_mm']),r['physical']['samples'][-1]['mm'],atol=1.e-8,rtol=0.)
              and [s['tick'] for s in shots]==[START,END] and (p['i'],p['j'])==(0,1)
              and [s['paired'] for s in shots]==[r['views'][k]['images'][1] for k in ANCHORS]
              and len({s['digest'] for s in shots})==2 and set(r['exchange'])==
              {'seed','images','commands','nodes','poses','axes','contact','tracking','optical','origin'},
              'invalid crossover result')
        exchange += int(all(r['exchange'].values()))
    pairs = [x['wide']['pair'] for x in completed]
    shots = [s for x in completed for s in x['wide']['shots']]
    screening = {}
    for method in eye.METHODS:
        alarms = [x for x in completed if method in x['abstain']]
        false_clear = [x for x in completed if x['views'][KEY]['methods'][method]['action']=='in_band'
                       and x['views'][KEY]['reference']['action']=='overstretch_veto']
        screening[method] = dict(false_normal=len(false_clear),abstained=len(alarms),
              unnecessary=sum(x['views'][KEY]['reference']['action']=='in_band' for x in alarms),
              residual=sum(method not in x['abstain'] for x in false_clear))
    result.update(exchanged=exchange,crossover_passed=result['fixture_passed'] and exchange==4,
        wide=dict(frames=len(shots),comparisons=len(pairs),negative_controls=sum(p['missing'] for p in pairs),
            right_possible=sum(wide.screen.possible(s['psm3']) for s in shots),
            left_possible=sum(wide.screen.possible(s['psm1']) for s in shots),
            capture_200_ms=sum(s['clock']['timely_200_ms'] for s in shots),
            compare_200_ms=sum(p['read_ms']<=200. for p in pairs),
            metrics={m:wide.statistics(pairs,m) for m in wide.eye.METHODS}),
        screening=screening)
    return result


@contextmanager
def crossover():
    with patch.multiple(base,registration=registration,observe=observe,grade=grade,summarize=summarize,
                        ORDERS=ORDERS,SIGNS=SIGNS):
        yield


def predict(exp,pin):
    with crossover():
        base.predict(exp,pin)


def score(exp,pin):
    with crossover():
        base.score(exp,pin)
