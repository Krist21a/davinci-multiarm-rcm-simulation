"""Optical transfer to three completed physical archives. Never issues motion or endpoint decisions."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import phase4_open_convergence_replay as opened
from phase4_open_convergence_replay import ROOT, read, sha, require, trial
from phase4_open_surface_replay import prior, archive, legacy, write
import phase4_camera_archive as native
import phase4_work_metrology as optics
import verify_phase4_plain_pairs as physical

ID = 'phase4_position_transfer_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
HOME = ROOT/'validation/task'/ID
OPEN = HOME.parent/'phase4_open_convergence_transfer_v1'
SEQUENCE = HOME.parent/'phase4_work_sequence_v1'
CLOSED = HOME.parent/'phase4_closed_sections_v1'
FAMILIES = [f'family_{i:03d}' for i in range(4)]
SLOTS = [f'probe_{i}_{j}' for i in range(4) for j in range(2)]
FRAMES = legacy.MAIN
packet = optics.sequence.packet
review = optics.sequence.review
LIMIT = .05
SHIFTS = (.025,.05,.075,.10)


def sources():
    plan = read(SPEC)
    require(plan['id']==ID and len(plan['historical'])==3,'wrong plan')
    files = [SPEC,Path(__file__),Path(optics.__file__),Path(packet.__file__),Path(review.__file__),
             Path(native.__file__),Path(physical.__file__),Path(opened.__file__),
             Path(prior.__file__),Path(legacy.__file__),Path(archive.damage.__file__)]
    for study,home in [('open',OPEN),('sequence',SEQUENCE),('closed',CLOSED)]:
        doc = read(home/'summary.json')
        require(sha(home/'summary.json')==plan[study] and doc['passed'] and not doc['online']
                and sha(home/'lock.json')==doc['lock'] and sha(home/'scores.json')==doc['scores']
                and sha(home/'start.json')==read(home/'lock.json')['start'],'prerequisite changed')
        files.extend(home/(x+'.json') for x in ('summary','lock','scores','start'))
    require(opened.sources()==read(OPEN/'start.json')['sources'],'changed open channel')
    for name,pin in plan['historical'].items():
        home = HOME.parent/name
        require(sha(home/'summary.json')==pin and sha(home/'start.json')==read(home/'lock.json')['start']
                and read(home/'start.json')['codec']==sha(Path(native.__file__)),'historical hash drift')
        files.extend(home/(k+'.json') for k in ('plan','start','lock','summary'))
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def inventory(base):
    plan = read(SPEC)
    index = {}
    for name in plan['historical']:
        root = base/name
        old = HOME.parent/name
        start = read(old/'start.json')
        previous = sha(root/'plan.json')
        require(previous==start['plan']==sha(old/'plan.json') and sha(root/'finish.json')==start['finish']
                and list(start['sensors'])==FAMILIES,'archive drift')
        groups = index[name] = {}
        for i,family in enumerate(FAMILIES):
            acquired = root/family/'acquired.json'
            meta = read(acquired)
            require(meta['complete'] and meta['family']==i and meta['previous']==previous
                    and list(start['sensors'][family])==[s+'/'+k for s in SLOTS for k in FRAMES],
                    'incomplete chain')
            previous = groups[family] = sha(acquired)
        require(read(root/'finish.json')==dict(plan=start['plan'],chain=previous),'bad finish')
    return dict(protocol=plan,sources=sources(),groups=index,slots=SLOTS,exposures=FRAMES)


def capture(session,role,i,image):
    if session.failed:
        return dict(issue='blocked')
    rgb,depth,valid = image
    packed = np.ascontiguousarray(rgb[::-1])[::-1],depth,valid
    start = perf_counter_ns()
    try:
        call = session.read(role,i,packed)
    except (ValueError,KeyError,TimeoutError,EOFError,OSError,TypeError) as exc:
        session.failed = True
        return dict(issue=type(exc).__name__,ms=(perf_counter_ns()-start)*1.e-6)
    elapsed = (perf_counter_ns()-start)*1.e-6
    if not call['bound'] or elapsed>200.:
        session.failed = True
        return dict(issue='late' if elapsed>200. else 'refused',ms=elapsed)
    result = call['observation']
    require(result['digest']==optics.work.bridge.optics.fingerprint(image),'camera binding mismatch')
    return dict(issue=None,ms=elapsed,reader_ms=call['reader_ms'],result=result)


def predict(base,out):
    start = inventory(base)
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    files = {}
    with optics.channel(*archive.constants()) as work_cam,review.channel() as review_cam:
        session = packet.Session(work_cam,review_cam)
        for name in start['groups']:
            photos = read(HOME.parent/name/'start.json')['sensors']
            records = {}
            for family in FAMILIES:
                folder = base/name/family
                for slot in SLOTS:
                    session.reset()
                    calls = records[family+'/'+slot] = {}
                    for i,key in enumerate(FRAMES):
                        location = slot+'/'+key
                        pin = photos[family][location]
                        image = native.exposure(folder/(location+'.npz'),pin)
                        role = key.split('_')[-1]
                        calls[key] = dict(sha256=pin,**capture(session,role,i,image))
                print('processed',name,family,flush=True)
            file = out/(name+'.json')
            write(file,records)
            files[name] = sha(file)
    write(out/'lock.json',dict(start=sha(out/'start.json'),files=files))
    print('lock',sha(out/'lock.json'),flush=True)


def verify(base,out,pin):
    start = inventory(base)
    lock = read(out/'lock.json')
    require(sha(out/'lock.json')==pin and sha(out/'start.json')==lock['start']
            and read(out/'start.json')==start and list(lock['files'])==list(start['groups'])
            and all(sha(out/(n+'.json'))==p for n,p in lock['files'].items()),'invalid joint lock')
    return start


def displacement(vector,axes,offset):
    """Express the measured distance from a setting in its local sheet frame."""
    frame = np.asarray(axes,dtype=float)
    require(frame.shape==(3,3) and np.isfinite(frame).all()
            and np.allclose(frame@frame.T,np.eye(3),atol=1.e-6,rtol=0.)
            and np.linalg.det(frame)>.999 and np.shape(vector)==(3,) and np.isfinite(vector).all()
            and offset in (.10,.36,.50),'invalid displacement')
    return frame@vector-[0.,offset,0.]


def distance(v):
    return float(np.linalg.norm(v))


def sensitivity(rows):
    """Re-score changed requests, never count them as additional observations."""
    result = {}
    for amount in SHIFTS:
        counts = dict(match=0,reject=0,false_match=0,false_rejection=0,missing=0,excluded=0,bad_exclusion=0)
        for x in rows:
            if 'visual' not in x:
                counts['missing'] += 6
                continue
            for direction in np.vstack([np.eye(3),-np.eye(3)]):
                change = amount*direction
                actual = distance(x['physical']-change)<LIMIT
                measured = distance(x['visual']-change)
                match = measured<LIMIT
                key = ('match' if actual else 'false_match') if match else (
                    'false_rejection' if actual else 'reject')
                counts[key] += 1
                if measured-LIMIT>=LIMIT:
                    counts['excluded'] += 1
                    counts['bad_exclusion'] += int(actual)
        result[str(amount)] = counts
    return result


def compare(result,tcp,nodes,axes,station,offset,other=None):
    actual = 1000.*(.5*(nodes[station-1,11]+nodes[station,12])-tcp)
    measured = result['material']
    physical_vector = displacement(actual,axes,offset)
    visual_vector = displacement(measured['vector_mm'],measured['axes'],offset)
    row = dict(physical=physical_vector.tolist(),visual=visual_vector.tolist(),
               actual_match=distance(physical_vector)<LIMIT,visual_match=distance(visual_vector)<LIMIT)
    if other is not None:
        require(station==9 and {offset,other}=={.36,.50},'not an opposite setting')
        physical_swap = distance(displacement(actual,axes,other))
        visual_swap = distance(displacement(measured['vector_mm'],measured['axes'],other))
        row.update(swapped_mm=visual_swap,actual_swapped_mm=physical_swap,
                   swap_ok=visual_swap>=LIMIT and physical_swap>=LIMIT)
    return row


def episode(root,slot,meta,episode,calls,pins,offset,opposite,seen):
    folder = root/slot
    log = read(folder/'run.json')
    report = read(folder/'result.json')
    require(list(calls)==list(log['captures'])==FRAMES and log['closures']==4
            and sha(folder/'run.json')==meta['files'][slot+'/run.json']==episode['run_sha256']
            and sha(folder/'result.json')==meta['files'][slot+'/result.json']==episode['result_sha256']
            and sha(folder/'support.npz')==report['support_sha256'],'changed records')
    with np.load(folder/'support.npz',allow_pickle=False) as raw:
        basis = np.stack([raw['u'],raw['v'],np.cross(raw['u'],raw['v'])])
    stamps = [log['captures'][key]['stamp'] for key in FRAMES]
    require(np.all(np.diff(stamps)>0),'out of order')
    rows = []
    for i,key in enumerate(FRAMES):
        rec = calls[key]
        role = 'review' if i%2 else ('open' if i else 'closed')
        pin = rec['sha256']
        require(pin==pins[slot+'/'+key],'wrong photo')
        jaw,tcp,nodes,side = legacy.labels(folder,log,key,pin)
        if i==0:
            baseline = archive.damage.DamageBaseline(side['edges'])
        label = physical.endpoint(baseline.score(side['edges']))
        state,prefix = label
        axes = basis@np.array(log['captures'][key]['cam_R'])
        if role=='review':
            original = episode['reviews'][i//2]
            require(key==original['key'] and list(label)==original['actual'],'wrong structural review')
        elif role=='open':
            require(jaw=='open' and prefix==(0,3,5,7)[i//2-1] and state in ('UNCUT','FULL'),
                    'wrong pre-bite posture')
        else:
            require(label==('UNCUT',0) and jaw=='closed','wrong entry posture')
        row = dict(key=key,role=role,issue=rec['issue'],state=state,prefix=prefix,ms=rec.get('ms'),ok=False)
        rows.append(row)
        if rec['issue'] is not None:
            continue
        result = rec['result']
        require(result['bound'] and 0.<=rec['reader_ms']<=rec['ms']<=200.
                and result['digest'] not in seen,'unbound, late or duplicate exposure')
        seen.add(result['digest'])
        if role=='review':
            row['ok'] = (result['prefix']==prefix and result['wall']==state
                         and result['head']=='unknown' and not result['candidate']
                         and result['decision']==('UNCUT' if i==1 else 'UNKNOWN'))
        elif role=='closed':
            errors = prior.measure(slot,key,rec,tcp,nodes,axes[:2],0)
            if errors['correct'] and result['mode']=='measured':
                row['errors_mm'] = {k:errors[k+'_mm'] for k in ('tip','target','vector')}
                row['ok'] = max(row['errors_mm'].values())<LIMIT
        elif result['jaw']=='open' and result['mode']=='open':
            station = prefix+(2 if prefix else 3)
            setting = offset if station==9 else .10
            m = opened.measure(slot,key,rec,tcp,nodes,axes[1],station,setting)
            geometry = compare(result,tcp,nodes,axes,station,setting,opposite if station==9 else None)
            require(abs(distance(geometry['physical'])-m['actual_residual_mm'])<1.e-7
                    and abs(distance(geometry['visual'])-m['measured_residual_mm'])<1.e-7,'changed frame')
            row.update(geometry,station=station,setting_mm=setting,axial_mm=m['measured_mm'],
                       errors_mm=m['errors_mm'],section_ok=m['correct'],geometry_ok=m['passed'],
                       ok=m['passed'] and rows[-2]['ok'] and geometry['actual_match']
                          and geometry['visual_match'] and geometry.get('swap_ok',True))
    return rows


def evaluate(base,name,records,seen):
    old = HOME.parent/name
    pins = read(old/'start.json')['sensors']
    reference = read(old/'summary.json')
    require(reference['passed'] and not reference['online'] and not reference['qualification']
            and reference['lock']==sha(old/'lock.json') and len(reference['groups'])==4
            and list(records)==[n+'/'+s for n in FAMILIES for s in SLOTS],'bad historical denominator')
    results = {}
    for family,h in zip(FAMILIES,reference['groups'],strict=True):
        root = base/name/family
        meta = read(root/'acquired.json')
        require(h['acquired']==sha(root/'acquired.json') and h['family']==meta['family'] and h['passed']
                and sha(root/'registration.json')==meta['files']['registration.json']
                and len(h['pairs'])==4 and all(p['matched'] and p['fk_mm']<=.15 for p in h['pairs']),
                'unverified physical pairing')
        jobs = read(root/'registration.json')['probes']
        episodes = {e['name']:e for e in h['episodes']}
        require(list(jobs)==SLOTS and set(episodes)==set(SLOTS),'missing trajectory')
        for i,slot in enumerate(SLOTS):
            other = SLOTS[i^1]
            require(jobs[slot]['band']==jobs[other]['band']
                    and {jobs[slot]['offset_mm'],jobs[other]['offset_mm']}=={.36,.50}
                    and {episodes[slot]['actual'],episodes[other]['actual']}=={'PARTIAL','FULL'}
                    and episodes[slot]['through_three_sha256']==episodes[other]['through_three_sha256'],
                    'wrong pair')
            key = family+'/'+slot
            results[key] = episode(root,slot,meta,episodes[slot],records[key],pins[family],
                                    jobs[slot]['offset_mm'],jobs[other]['offset_mm'],seen)
    return results


def summarize(episodes):
    rows = sum(episodes.values(),[])
    require(len(episodes)==32 and all([x['key'] for x in v]==FRAMES for v in episodes.values()),
            'missing shutters')
    counts = {}
    for role,n in [('closed',32),('open',128),('review',160)]:
        items = [x for x in rows if x['role']==role]
        require(len(items)==n,'wrong role denominator')
        times = [x['ms'] for x in items if x['ms'] is not None]
        counts[role] = dict(n=n,bound=sum(x['issue'] is None for x in items),ok=sum(x['ok'] for x in items),
                            timing=archive.timing(times) if times else None)
    work = [x for x in rows if x['role']=='open']
    final = [x for x in work if x['key']=='008_work']
    require(len(final)==32,'lost terminal comparisons')
    swaps = [x for x in final if 'swapped_mm' in x]
    active = [x for x in work if 'visual' in x]
    return dict(roles=counts,geometry=sum(x.get('geometry_ok',False) for x in work),
                original=dict(actual=sum(x['actual_match'] for x in active),measured=sum(x['visual_match'] for x in active),
                              max_actual_mm=max((distance(x['physical']) for x in active),default=None),
                              max_measured_mm=max((distance(x['visual']) for x in active),default=None)),
                swapped=dict(n=32,correct=sum(x['swap_ok'] for x in swaps),
                             false_match=sum(x['swapped_mm']<LIMIT for x in swaps),
                             missing=32-len(swaps),min_actual_mm=min((x['actual_swapped_mm'] for x in swaps),default=None),
                             min_measured_mm=min((x['swapped_mm'] for x in swaps),default=None)),
                passed=all(x['ok'] for x in rows))


def score(base,out,pin):
    start = verify(base,out,pin)
    rows,stats,seen = {},{},set()
    for name in start['groups']:
        rows[name] = evaluate(base,name,read(out/(name+'.json')),seen)
        stats[name] = summarize(rows[name])
        print(name,stats[name]['passed'],stats[name]['geometry'],stats[name]['swapped'],flush=True)
    views = [x for sets in rows.values() for sequence in sets.values() for x in sequence if x['role']=='open']
    require(len(views)==384 and sha(out/'lock.json')==pin,'bad final denominator')
    write(out/'scores.json',rows)
    passed = all(x['passed'] for x in stats.values()) and len(seen)==960
    report = dict(lock=pin,scores=sha(out/'scores.json'),archives=stats,digests=len(seen),
                  sensitivity=sensitivity(views),passed=passed,posthoc=True,online=False,
                  qualification=False,new_families=0,closure_authority=False)
    write(out/'summary.json',report)
    print('summary',sha(out/'summary.json'),passed,len(seen),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    for key in ('base','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    if args.action=='predict':
        predict(args.base,args.out)
    else:
        score(args.base,args.out,args.pin)
