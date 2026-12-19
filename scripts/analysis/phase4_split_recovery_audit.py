"""Seal both sets of optical outputs before grading the paired recovery and its direction."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

import phase4_bank_transport_audit as bank
from phase4_bank_transport_audit import read,emit,sha,check,lock,SLOTS
import phase4_split_span as span
import phase4_split_direction as fusion
import phase4_recovery_texture as reader
import phase4_shaft_range_audit as screen
from phase4_split_recovery import KEYS,packet,camera

METHODS = ('wide9','split9','wide24','split24')
HISTORY = '3559f9077da95b82ab892f13df934a24507f36ca57346c4487b4357b227bc67d'


def plan(exp,pin):
    root = exp.OUT
    q = root/'recovery'
    cfg = read(exp.SPEC)
    check(exp.registration()==read(root/'registration.json') and read(root/'lock.json')==exp.seal()
          and pin==sha(q/'lock.json') and read(q/'lock.json')==exp.independent.replay.lock(q)
          and read(q/'start.json')['physical']==sha(root/'lock.json')
          and cfg['radii']==list(reader.RADII) and cfg['origin']==353,'unsealed optical replay')
    modules = (bank,bank.eye,bank.eye.aperture,bank.eye.aperture.direct,bank.eye.prior,bank.eye.local,
               reader,reader.eye,fusion,span,span.span,screen,screen.reader)
    paths = [Path(__file__),*[Path(m.__file__) for m in modules],exp.ROOT/'scripts/vision/phase4_left_motion.py']
    return dict(id=exp.ID,physical=sha(root/'lock.json'),recovery=pin,protocol=cfg,methods=list(METHODS),
                previous_hd=HISTORY,
                cases=list(SLOTS),sources={v.relative_to(exp.ROOT).as_posix():sha(v) for v in paths})


def paired_keys(d):
    keys = d['recovery']['observed']
    check(1<=len(keys)<=5 and keys==['recovery_'+str(i) for i in range(len(keys))],
          'invalid number or order of recovery exposures')
    names = list(KEYS[:1+len(keys)])
    check([k for k in d if k.startswith('split_wide_')]==names
          and [d[k]['hd'] for k in names]==['second_park',*keys[:4]],'missing or extra wide view')
    return names,keys


def observe(folder,files):
    name = folder.name
    check(sha(folder/'run.json')==files[name+'/run.json'],'changed optical source')
    d = read(folder/'run.json')
    names,keys = paired_keys(d)
    with patch.multiple(bank,history=lambda *_:(folder,d,files),
                        tags=lambda *_:['arrival','second_park',*keys]):
        hd = bank.observe(folder.parent.name,name)
    ref = d['observations']['arrival']['call']['result']
    check(ref['bound'] and ref['observed'] and ref['digest']==hd['images'][0],'unbound optical axis')
    arrays = dict(axis=np.asarray(ref['u'],float))
    for i,k in enumerate(names):
        path = folder/(k+'.npz')
        check(sha(path)==files[name+'/'+path.name]==d[k]['sha256'],'changed wide frame')
        with np.load(path,allow_pickle=False) as f:
            check(f.files==['rgb','depth','valid'],'nonoptical field')
            for item in f.files:
                arrays[f'{item}_{i}'] = f[item]
    buf = BytesIO()
    np.savez(buf,**arrays)
    job = subprocess.run([sys.executable,'-I','-B',str(Path(reader.__file__).resolve())],
                         input=buf.getvalue(),capture_output=True,timeout=120)
    check(job.returncode==0,job.stderr[-1000:].decode(errors='replace'))
    wide = json.loads(job.stdout)
    check(wide['images']==[d[k]['digest'] for k in names] and wide['u']==ref['u']
          and len(set(wide['images']+hd['images']))==len(names)+len(keys)+2,'changed wide pairing')
    results = estimates(wide,[0.]+[s['jaw'] for s in hd['steps']])
    return dict(hd=hd,wide=wide,estimates=results)


def estimates(wide,jaws):
    n = len(wide['images'])
    links = reader.pairs(n)
    check(n==min(5,len(jaws)) and len(jaws)<=6 and jaws[0]==0.
          and list(wide['results'])==['9','24'],'bad time series')
    output = [dict(i=i,j=j) for i,j in links]
    for radius,items in wide['results'].items():
        check([(p['i'],p['j']) for p in items['pairs']]==links and len(items['controls'])==4,
              'missing direct comparison or control')
        for p in items['controls']+items['pairs']:
            check(len(p['readings'])==2,'missing instrument')
            for v in p['readings']:
                screen.validate(dict(v,ms=p['ms']))
        check(all(v['mm'] is None for p in items['controls'] for v in p['readings']),
              'blank input accepted')
        for row,p in zip(output,items['pairs'],strict=True):
            samples = {k:dict(texture=v) for k,v in zip(fusion.SIDES,p['readings'],strict=True)}
            est = fusion.estimate(samples,jaws[row['i']],jaws[row['j']])
            for method in ('wide','split'):
                row[method+radius] = dict(mm=est[method+'_mm'],direction=est[method])
    return output


def predict(exp,pin):
    p = exp.OUT/'views'
    check(not p.exists() and not (exp.OUT/'recovery/scores.json').exists(),'already graded or read')
    spec = plan(exp,pin)
    p.mkdir(exist_ok=False)
    emit(p/'start.json',spec)
    files = read(exp.OUT/'lock.json')
    rows = {n:observe(exp.OUT/n,files) for n in SLOTS}
    check(plan(exp,pin)==spec,'different observer')
    emit(p/'predictions.json',rows)
    emit(p/'lock.json',lock(p))
    print('seal',sha(p/'lock.json'),flush=True)


def requests(log):
    # The independent controller audit validates the clocks. Wall time is not a motor command.
    items = []
    for key in log['recovery']['observed']:
        row = log[key]
        decision = {k:v for k,v in row.get('decision',{}).items() if k not in ('clock','all_timely_200_ms')}
        items.append((row['steps'],row['consumed'],decision))
    return items


def paired(exp,name,files,d,r,nodes,tcp):
    parent = exp.paired
    old = read(exp.HOME/parent.ID/'lock.json')
    a = parent.OUT/name
    for k in ('run.json','result.json','support.npz'):
        check(sha(a/k)==old[name+'/'+k],'changed matched history')
    x,y = read(a/'run.json'),read(a/'result.json')
    with np.load(a/'support.npz',allow_pickle=False) as z:
        flags = dict(tcp=np.array_equal(tcp,z['tcp']),nodes=np.array_equal(nodes,z['nodes']))
    def images(index):
        return {k:v for k,v in index.items() if k.startswith(name+'/') and k.endswith('.npz')
                and not Path(k).name.startswith(('psm1_','psm3_'))
                and Path(k).stem not in (*KEYS,'support','setup')}
    originals = images(old)
    check(originals and all(sha(parent.OUT/k)==v for k,v in originals.items()),'changed control images')
    flags.update(optics=originals==images(files),seed=x['seed']==d['seed'],steps=len(y['monitor'])==len(nodes),
        monitoring=y['monitor']==r['monitor'],tracking=y['tracking']==r['tracking'],
        commands=y['moves']==r['moves'],increments=x['recovery']['increments']==d['recovery']['increments'],
        events=x['recovery']['events']==d['recovery']['events'],requests=requests(x)==requests(d),
        readings=exp.evaluation.decisions(x)==exp.evaluation.decisions(d),
        outcome=(x['closures'],y['outcome'],y['error'])==(d['closures'],r['outcome'],r['error']))
    return dict(flags=flags,matched=all(flags.values()),steps=len(nodes),images=len(originals),stop=r['error'])


def shutters(d,r,pred):
    names,keys = paired_keys(d)
    pair = d['third']
    hd,wide = pred['hd'],pred['wide']
    check(hd['images']==[bank.record(d,k)['digest'] for k in ('arrival','second_park',*keys)]
          and len(hd['steps'])==len(keys) and wide['images']==[d[k]['digest'] for k in names]
          and wide['u']==d['observations']['arrival']['call']['result']['u']
          and pred['estimates']==estimates(wide,[0.]+[s['jaw'] for s in hd['steps']]),
          'unbound registration or vision')
    ticks = []
    for i,k in enumerate(names):
        v = d[k]
        at = camera.feedback.Exposure(**dict(v['instant'],ecm=tuple(v['instant']['ecm'])))
        h = d[v['hd']]
        check(v['paired_digest']==hd['images'][i+1]==h['digest'] and i==v['serial'] and at.epoch==0
              and at.ecm==packet.HOME and at.sensor==pair['sensor'] and at.tick==h['steps']
              and at.stamp==h['stamp']==r['monitor'][at.tick-1]['time_s'] and v['before']==v['after']
              and abs(at.stamp-pair['stamp']-.05*(at.tick-353))<1.e-7 and v['entropy']==[d['seed'],353,i]
              and v['clock']==camera.assess(True,v['clock']['ms']),'unpaired or stale shutter')
        pose = camera.check_proof(v['before'],at,pair['render_targets']['wide'])
        lens = v['lens']
        check(packet.s.station(pose)==pair['returned']==d['station_audit'] and lens['start']==at.stamp
              and lens['restored'] is True and packet.base.matches(lens['original'],packet.REVIEW)
              and packet.base.matches(lens['wide'],packet.FIELD)
              and lens['wide']==[*v['before']['size'],v['before']['angle']]
              and packet.base.matches(lens['final'],tuple(lens['original'])),'camera changed')
        ticks.append(at.tick)
    check(ticks[0]==353 and all(b>a for a,b in zip(ticks,ticks[1:])),'unordered exposures')
    return ticks


def evaluate(exp,name,files,pred,scored):
    folder = exp.OUT/name
    d,r = read(folder/'run.json'),read(folder/'result.json')
    ticks = shutters(d,r,pred)
    with np.load(folder/'support.npz',allow_pickle=False) as z:
        nodes,tcp,u = z['nodes'],z['tcp'],z['u']
    proof = paired(exp,name,files,d,r,nodes,tcp)
    rec = scored['recovery']
    check(len(nodes)==scored['support']['steps'] and d['closures']==scored['closures']
          and rec['events']==d['recovery']['events'] and rec['increments']==d['recovery']['increments']
          and rec['end']==d['recovery']['steps'] and r['error']==scored['error']
          and np.array_equal(d['recovery']['axis'],u),'unverified original motion')
    pairs = []
    for row in pred['estimates']:
        a,b = ticks[row['i']]-1,ticks[row['j']]-1
        actual = 1000.*((tcp[b,:,:,3]-tcp[a,:,:,3])@u)*[1.,-1.]
        outer = [float((1-2*k)*1000.*np.median((nodes[b,4:8,c]-nodes[a,4:8,c])@u))
                 for k,c in enumerate((1,22))]
        pairs.append(dict(row,first=a+1,last=b+1,tcp=actual.tolist(),outer=outer))
    past = exp.HOME/'phase4_bank_transfer_v1'
    check(sha(past/'summary.json')==HISTORY and sha(past/'scores.json')==read(past/'summary.json')['scores'],
          'unverified prior HD observations')
    old_frames = {x['key']:x for x in read(past/'scores.json')[exp.paired.ID][name]}
    widths = []
    for key,step,old in zip(d['recovery']['observed'],pred['hd']['steps'],rec['shots'],strict=True):
        t = d[key]['steps']
        check(t==old['tick'] and step['negatives']==2 and 0.<step['ms']<1.e5,'invalid HD exposure')
        material = {k:span.span.measure(nodes[143],nodes[t-1],span.ROWS,cols) for k,cols in span.PAIRS.items()}
        x = step['widths'][fusion.WIDTH]
        rows = x['rows']
        check(set(rows)<=set(span.ROWS) and len(rows)==len(set(rows)),'wrong support rows')
        visible = span.span.measure(nodes[143],nodes[t-1],rows,span.PAIRS['left']) if len(rows)>=3 else None
        history = sha256(nodes[[143,t-1]].tobytes()).hexdigest()
        prior = old_frames.get(key)
        repeated = bool(prior and prior['tick']==t and prior['history']==history)
        reproduced = bool(repeated and prior['methods'][fusion.WIDTH]==x
                          and prior['methods']['recorded']['action']==old['measured']['action'])
        widths.append(dict(tick=t,original=old['measured']['action'],candidate=x,visible=visible,
            material=material,jaw=step['jaw'],change=step['change'],ms=step['ms'],
            history=history,repeated=repeated,reproduced=reproduced))
    return dict(proof=proof,ticks=ticks,pairs=pairs,widths=widths,injected=rec['injected'],
                control_negatives=sum(len(v['controls'])*2 for v in pred['wide']['results'].values()),
                hd_negatives=sum(s['negatives'] for s in pred['hd']['steps']))


def directions(rows,method,ref):
    details = []
    for row in rows:
        expected = [fusion.direction(x) for x in row[ref]]
        obs = row[method]
        check(len(obs['mm'])==len(expected)==2 and np.isfinite(row[ref]).all()
              and [fusion.direction(x) for x in obs['mm']]==obs['direction'],'invalid scored direction')
        details.append((expected,obs['direction']))
    sides = [item for a,b in details for item in zip(a,b,strict=True)]
    errors = [abs(x-y) for r in rows for x,y in zip(r[ref],r[method]['mm'],strict=True) if y is not None]
    def counts(state):
        values = [(a,b) for a,b in details if a==[state,state]]
        return dict(n=len(values),joint=sum(a==b for a,b in values))
    return dict(n=len(rows),joint=sum(a==b for a,b in details),measured=len(errors),
        mae_mm=float(np.mean(errors)) if errors else None,missing=sum(b==fusion.UNKNOWN for a,b in sides),
        wrong=sum(b not in (fusion.UNKNOWN,a) for a,b in sides),
        left=sum(a[0]==b[0] for a,b in details),right=sum(a[1]==b[1] for a,b in details),
        quiet=counts('quiet'),inward=counts('inward'),outward=counts('outward'))


def width_score(widths,source):
    actions = [(s['material']['left']['action'],s['original'] if source=='original' else s['candidate']['action'])
               for s in widths]
    return dict(n=len(actions),correct=sum(a==b for a,b in actions),
        absent=sum(b in ('missing','dispersion') for a,b in actions),
        false_pull=sum(a!='would_pull' and b=='would_pull' for a,b in actions),
        true_pull=sum(a==b=='would_pull' for a,b in actions),needed=sum(a=='would_pull' for a,b in actions),
        false_clear=sum(a!='in_band' and b=='in_band' for a,b in actions),
        false_veto=sum(a!='overstretch_veto' and b=='overstretch_veto' for a,b in actions),
        overstretch=sum(a=='overstretch_veto' for a,b in actions))


def summarize(rows):
    check(list(rows)==list(SLOTS) and [r['injected'] for r in rows.values()]==[False,True]*2,'wrong cases')
    all_pairs,all_widths = [],[]
    for row in rows.values():
        ticks = row['ticks']
        proof = row['proof']
        check(ticks==[353]+[v['tick'] for v in row['widths'][:4]] and proof['matched']==all(proof['flags'].values())
              and row['control_negatives']==16 and row['hd_negatives']==2*len(row['widths'])
              and [(v['i'],v['j']) for v in row['pairs']]==reader.pairs(len(ticks))
              and all([p['first'],p['last']]==[ticks[p['i']],ticks[p['j']]] for p in row['pairs']),
              'invalid evidence or missing pair')
        all_pairs.extend(row['pairs'])
        all_widths.extend(row['widths'])
    groups = dict(park=[p for p in all_pairs if p['i']==0],adjacent=[p for p in all_pairs if p['i']+1==p['j']])
    summary = {k:{ref:{m:directions(v,m,ref) for m in METHODS} for ref in ('tcp','outer')}
               for k,v in groups.items()}
    matched = sum(r['proof']['matched'] for r in rows.values())
    complete = (matched==4 and [len(r['widths']) for r in rows.values()]==[2,4,2,5]
                and all(s['repeated'] and s['reproduced'] for s in all_widths))
    selected = [v['tcp']['split24'] for v in summary.values()]
    eligible = complete and all(r['joint']==r['n'] for r in selected)
    return dict(attempts=4,matched=matched,independent_trials=0,complete_pairing=complete,
        steps=sum(r['proof']['steps'] for r in rows.values()),original_images=sum(r['proof']['images'] for r in rows.values()),
        wide=sum(len(r['ticks']) for r in rows.values()),hd=len(all_widths),unique_pairs=len(all_pairs),
        direction=summary,width={k:width_score(all_widths,k) for k in ('original','candidate')},
        span_disagreement={k:sum(v['material']['left']['action']!=v['material'][k]['action']
              for v in all_widths) for k in ('right','outer')},
        repeated=sum(v['repeated'] for v in all_widths),reproduced=sum(v['reproduced'] for v in all_widths),
        wide_controls=sum(r['control_negatives'] for r in rows.values()),hd_controls=2*len(all_widths),
        hd_median_ms=float(np.median([s['ms'] for s in all_widths])),
        hd_200_ms=sum(s['ms']<=200. for s in all_widths),direction_eligible=eligible,
        authority=False,qualification=False)


def score(exp,pin):
    p,q = exp.OUT/'views',exp.OUT/'recovery'
    start = read(p/'start.json')
    check(pin==sha(p/'lock.json') and lock(p)==read(p/'lock.json') and plan(exp,start['recovery'])==start,
          'unsealed optical results')
    observed = read(p/'predictions.json')
    scored = read(q/'scores.json')
    files = read(exp.OUT/'lock.json')
    batch = read(exp.OUT/'registration.json')
    check(list(observed)==list(scored)==list(SLOTS) and read(q/'summary.json')==
          dict(exp.evaluation.summarize(scored,batch),physical=start['physical'],lock=start['recovery'],
               scores=sha(q/'scores.json'),scorer=sha(Path(exp.independent.__file__)),
               timing=sha(Path(exp.independent.timing.__file__))),'unverified original controller')
    rows = {n:evaluate(exp,n,files,observed[n],scored[n]) for n in SLOTS}
    report = summarize(rows)
    check(lock(p)==read(p/'lock.json') and plan(exp,start['recovery'])==start,'changed study inputs')
    emit(p/'scores.json',rows)
    emit(p/'summary.json',dict(report,physical=start['physical'],lock=pin,scores=sha(p/'scores.json'),
                               original=sha(q/'summary.json')))
    print('matched',report['matched'],'direction',report['direction_eligible'],flush=True)
    print('seal',sha(p/'summary.json'),flush=True)
