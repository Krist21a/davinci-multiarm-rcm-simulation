"""Independent optics, paired V16 history and contact audit at the closed third stage."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

import phase4_third_fixture_audit as base
from phase4_third_fixture_audit import (source,eye,ROOT,HOME,read,sha,emit,check,lock,SLOTS,old,
                                       ARMS,lab,spans,checked_arms)
from phase4_stage_views import (START,END,TICKS,HD,WIDE,SIGNS,ORDERS,wide)
import phase4_dual_confirmation_audit as dual
import phase4_stationary_support_audit as stationary
from phase4_left_motion import direction

SIDES = ('left','right')
METHODS = dual.session.reader.interval.SOURCES


def registration(exp,pin):
    cfg = read(exp.SPEC)
    check(sha(exp.OUT/'lock.json')==pin and read(exp.OUT/'lock.json')==exp.seal()
          and read(exp.OUT/'registration.json')==exp.registration() and cfg['orders']==list(ORDERS)
          and sha(exp.previous.OUT/'lock.json')==sha(HOME/exp.previous.ID/'lock.json'),
          'different paired experiment')
    reader = dual.session.reader
    paths = [Path(__file__),exp.wall.single.WORKER,*(Path(m.__file__) for m in
              (base,exp.probe,exp.wall.single,eye,eye.jaw,eye.depth,eye.strip,old,dual,dual.session,
               reader,reader.change,reader.interval,stationary,stationary.eye,wide,wide.field,wide.camera))]
    return dict(id=exp.ID,physical=pin,protocol=sha(exp.SPEC),baseline=sha(exp.previous.OUT/'lock.json'),
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                config=cfg,methods=list(METHODS),slots=list(SLOTS))


def observe(exp,name,files,ask):
    folder = exp.OUT/name
    d = read(source(folder,files,'run.json'))
    if not d.get('fixture',{}).get('complete'):
        return None
    origin = d['observations']['arrival']
    info = origin['call']['result']
    check(info['bound'] and info['observed'] and info['digest']==origin['digest']
          and origin['steps']==144 and [d[k]['steps'] for k in HD]==list(TICKS),
          'changed image clocks')
    def frame(tag):
        digest = origin['digest'] if tag=='arrival' else d[tag]['digest']
        return dual.image(folder,files,tag,digest)
    # No slot, disturbance, motor pose or mechanical state is sent to a reader.
    base = frame('arrival')
    reference,loaded = exp.adjacent.PRIMARY(ask,None,base)
    check(loaded['reply']==d['hold']['arrival']['reply'] and
          loaded['ids']==d['hold']['arrival']['ids'],'different loaded anchor')
    refs = [base,frame(HD[0]),frame(WIDE[0])]
    radii = read(exp.SPEC)['radii']
    rows = {}
    for i,(tag,aux) in enumerate(zip(HD,WIDE,strict=True)):
        image = refs[1] if i==0 else frame(tag)
        _,result = exp.adjacent.PRIMARY(ask,reference,image)
        check(result['ids'][0]==loaded['ids'][0] and result['reply']['facts']==loaded['reply']['facts'],
              'different anchor')
        data = dict(axes=np.array([info['u'],info['v']],float),half=np.array(info['half_mm']))
        for j,(sample,r) in enumerate(((base,loaded['reply']),(image,result['reply']['current']))):
            stations = old.landmarks(r).copy()
            if j:
                stations[:,0] = 0.
            for key,x in zip(eye.jaw.FIELDS,(*sample,stations),strict=True):
                data[key+'_'+str(j)] = x
        buf = BytesIO()
        np.savez(buf,**data)
        worker = subprocess.run([sys.executable,'-I','-B',str(Path(eye.__file__).resolve())],
            input=buf.getvalue(),capture_output=True,timeout=120)
        check(worker.returncode==0,worker.stderr[-640:].decode(errors='replace'))
        values = json.loads(worker.stdout)
        check(not values['authority'] and values['negatives']==2 and
              values['images']==[origin['digest'],d[tag]['digest']] and
              list(values['methods'])==list(eye.METHODS),'different optical stream')
        local = {m:values['methods'][m] for m in stationary.eye.LOCAL}
        row = rows[tag] = dict(hd=values,local=local,primary=result,wide=d[aux]['digest'])
        if i:
            view = dual.session.read_pair(info,loaded['reply'],[*refs,image,frame(aux)],radii)
            row.update(view=view,evidence=stationary.assess(view['measurements'],local,radii))
    return dict(loaded=loaded,frames=rows)


def predict(exp,pin):
    spec = registration(exp,pin)
    out = exp.REPORT
    out.mkdir(exist_ok=False)
    emit(out/'start.json',spec)
    files = read(exp.OUT/'lock.json')
    hd = exp.hd
    with (exp.wall.development(),patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        calls = {}
        for k in SLOTS:
            calls[k] = observe(exp,k,files,ask)
            print('optics',k,calls[k] is not None,flush=True)
    check(pin==sha(exp.OUT/'lock.json') and read(exp.OUT/'lock.json')==exp.seal(),'changed inputs')
    emit(out/'predictions.json',calls)
    emit(out/'lock.json',lock(out))
    print('seal',sha(out/'lock.json'),flush=True)


def edge_audit(uncut,final,result):
    a,b = (np.asarray(x,dtype=int).reshape(-1,3) for x in (uncut,final))
    check(a.shape==b.shape==(1219,3) and np.array_equal(a[:,:2],b[:,:2])
          and (a[:,2]==1).all() and np.isin(b[:,2],[0,1]).all(),'different sheet')
    edges = [sorted(map(int,q)) for q in b[b[:,2]==0,:2]]
    expected = [[24*j+11,24*j+11+k] for j in range(5) for k in (1,25)]
    check(sorted(edges)==sorted(expected),'off-centre or missing connection')
    t = result['tissue']
    check(not t['torn'] and t['cut']+t['seam_releases']==10 and len(t['cut_events'])==2 and
          sum(x['constraints'] for x in t['cut_events'])==t['cut'] and
          all(x['arm']=='psm2' and x['constraints']>0 and abs(x['from_angle']-.5)<1.e-6
              and abs(x['to_angle'])<1.e-6 for x in t['cut_events']),'unexplained damage')
    for k,n in zip(('visual_bite','visual_second_park','visual_third_stage','stage_fixture_closed'),
                   (3,5,5,5),strict=True):
        cp = result['checkpoints'][k]
        check(cp['edges']==dict(prefix_rows=n,farthest_row_end=n,farthest_partial_row_end=n,
              newly_dead_edges=2*n) and not cp['stats']['torn'],'incorrect cut history')
    return sorted(edges)



def prefix(exp,name,d,r,arrays,images):
    x,b,a,old_images = base.read_case(exp.previous.OUT,name)
    prior = read(HOME/exp.previous.ID/'resume/scores.json')[name]
    check(prior['verified'] and prior['released'] and sha(exp.previous.OUT/'lock.json')==
          sha(HOME/exp.previous.ID/'lock.json'),'baseline no longer verified')
    extra = {k+'.npz' for k in WIDE+HD[1:]}
    check(extra.issubset(images),'missing photographs')
    images = {k:v for k,v in images.items() if k not in extra}
    later = {'sweep/'+item['file'] for item in x['fourth']['frames'].values()}
    later.update(k+'.npz' for k,v in x.items() if k.startswith('third_') and isinstance(v,dict)
                 and v.get('steps',0)>START and 'digest' in v)
    check(x['fourth']['stamp']==x['third_park']['stamp']>x['third_stage']['stamp'] and
          later=={'sweep/03_park_wide.npz','sweep/03_park_narrow.npz','third_settled.npz',
                  'third_open.npz','third_arrival.npz','third_post.npz','third_park.npz'}
          and later.issubset(old_images),'unverified post-stage exposure')
    old_images = {k:v for k,v in old_images.items() if k not in later}
    c,y = d['cycles']['2'],x['cycles']['2']
    flags = dict(seed=x['seed']==d['seed'],images=images==old_images and len(images)==37,
        controller=r['physics_sha256']==r['controller_sha256']==b['physics_sha256']==b['controller_sha256'],
        axes=all(np.array_equal(a[k],arrays[k]) for k in ('u','v')),
        nodes=np.array_equal(a['nodes'][:START],arrays['nodes'][:START]),
        tcp=np.array_equal(a['tcp'][:START],arrays['tcp'][:START]),
        support=r['monitor'][:START]==b['monitor'][:START],tracking=r['tracking'][:START]==b['tracking'][:START],
        commands=bool(r['moves']) and r['moves']==b['moves'][:len(r['moves'])],
        cycle=c['actions']==y['actions'][:2] and len(c['actions'])==2,
        pairs=d['pair']['accepted'] and d['pair']['token']==x['pair']['token']==[0,4] and
              all(d[k]['accepted'] and x[k]['verdict']==d[k]['verdict'] for k in ('second','third')),
        observations=list(c['hold'])==list(y['hold'])[:3] and list(x['hold'])==list(d['hold'])
              and all(v[k]['reply']==w[k]['reply'] for v,w in
                      ((d['hold'],x['hold']),(c['hold'],y['hold'])) for k in v))
    diff = sorted(k for k in images.keys()|old_images.keys() if images.get(k)!=old_images.get(k))
    return dict(steps=START,seed=d['seed'],flags=flags,matched=all(flags.values()),
                images=len(images),different=diff,commands=len(r['moves']))


def physical(exp,name,d,r,arrays,order):
    cfg = d['fixture']
    events = cfg['events']
    verify = d['third']
    parked = d['cycles']['2']['actions'][-1]['after']
    shutter = d[HD[-1]]
    check(cfg['complete'] and cfg['order']==order and not cfg['authority'] and len(events)==6
          and d['closures']==2 and d['closed'] and not d['ready'] and not d['returned'] and not d['released']
          and 'withdrawal' not in d and list(d['cycles'])==['2'] and verify['accepted']
          and 'reserve' not in d['cycles']['2'] and 'third_open' not in d and 'third_settled' not in d
          and verify['verdict']['prefix']==5 and verify['token']==[2,21]
          and d[HD[0]]['consumed'] and d[HD[0]]['steps']==START and shutter['steps']==END
          and d[HD[0]]['shutter']['serial']==23 and d[HD[0]]['jaws']==[0.,0.]
          and abs(shutter['stamp']-d[HD[0]]['stamp']-.6)<1.e-7,'unexpected trial or timing')
    files = read(exp.OUT/'lock.json')
    root = exp.OUT/name
    edges = edge_audit(*(read(source(root,files,k+'.json')) for k in ('uncut','final')),r)
    nodes,tcp,u,v = (arrays[k] for k in ('nodes','tcp','u','v'))
    initial = tcp[START-1]
    check(r['outcome']=='completed' and r['dedicated']['exited'] and r['dedicated']['ports_free']
          and all(a['failures']==a['collision_blocks']==0 and a['max_drift_m']<=.0005 for a in r['rcm'])
          and len(r['monitor'])==len(r['tracking'])==len(tcp)==len(nodes)==END and
          r['effective_grip']['layer_m']==.000575 and np.allclose(cfg['initial'],initial,atol=1.e-7,rtol=0.)
          and np.allclose(cfg['axis'],u,atol=1.e-9,rtol=0.) and abs(u@u-1.)<1.e-7,
          'incomplete or unverified physical evidence')
    signs = np.asarray(SIGNS[ORDERS.index(order)])
    recorded = r['checkpoints']['closed']['contacts']
    ids = {a:[c['node'] for c in recorded[a]] for a in ARMS}
    origins = {a:np.array([c['local_xyz'] for c in recorded[a]]) for a in ARMS}
    kept = {a:set(r['monitor'][START-1]['health'][a]['retained']) for a in ARMS}
    samples = []
    prior = parked
    for i,event in enumerate(events):
        j = START+2*i
        pos = signs*((i+1)*.000025)
        check(event['start']==j and event['end']==j+2 and event['before']==prior
              and event['accepted']==list(ARMS) and event['readback']
              and np.allclose(pos,event['target_m'],atol=1.e-15,rtol=0.) and
              all(np.allclose(event['after'][a]['q'],event['q'][k],rtol=0.,atol=1.e-6)
                  for k,a in enumerate(ARMS)),'unbound position')
        prior = event['after']
        checked_arms(prior,parked)
        if i==2:
            check(prior==d[HD[1]]['arms'],'changed before middle image')
        for t in (j,j+1):
            m = r['monitor'][t]
            xyz,pose = nodes[t],tcp[t]
            q = pose[:,:,3]-initial[:,:,3]
            mm = 1000.*((q@u)*[-1.,1.])
            error = np.linalg.norm(q-np.outer(pos*[-1.,1.],u),axis=1)
            check((error<=1.e-5).all() and (np.sum(pose[:,:,1:3]*initial[:,:,1:3],axis=1)>.9999).all()
                  and m['step_before']==t and m['closures']==r['tracking'][t]['closures']==2,
                  'incorrect executed posture')
            if t==j+1:
                check(np.allclose(event['proof']['displacement_mm'],mm,rtol=0.,atol=1.e-4),
                      'inconsistent feedback')
            deep = lab.policy.supports(xyz,m['contacts'],u,v,.000575)
            row = dict(tick=t+1,mm=mm.tolist(),error_mm=(1000.*error).tolist())
            for k,a in enumerate(ARMS):
                mapped = (xyz.reshape(-1,3)-pose[k,:,3])@pose[k,:,:3]
                contacts = m['contacts'][a]
                live = [c['node'] for c in contacts]
                check(len(live)==len(set(live)) and all(np.linalg.norm(mapped[c['node']]-c['local_xyz'])
                      <1.e-7 for c in contacts),'unbound active contact')
                kept[a].intersection_update(live)
                delta = mapped[ids[a]]-origins[a]
                slip = float(1000.*np.median(np.linalg.norm(delta[:,[0,2]],axis=1)))
                health = m['health'][a]
                check(slip<.15 and abs(slip-health['drift_mm'])<1.e-6 and health['state']=='stable'
                      and len(kept[a])>=3 and sorted(kept[a])==sorted(health['retained'])
                      and len(deep[a])>=2 and health['deepest_mm']>=2.5,'lost grasp or slip')
                row[a] = dict(kept=len(kept[a]),deep=len(deep[a]),drift_mm=slip,deepest_mm=health['deepest_mm'])
            samples.append(row)
    check(prior==shutter['arms'],'changed before image')
    return dict(edges=edges,samples=samples,initial=spans(nodes[143],nodes[START-1]),
                final=spans(nodes[143],nodes[-1]),capture_ms=shutter['capture_ms'])


def classify(view,judgment,relative,loaded,arms):
    label = dual.LABEL[relative['full']['action']]
    predicted = view['uncertainty']['labels']['combined']
    validation = stationary.validate(judgment,relative,loaded,arms)
    sides = [direction(x) for x in arms]
    votes = {k:[direction(x) for x in view['measurements'][k]['sides']] for k in METHODS}
    correct = {k:[a==b for a,b in zip(pair,sides,strict=True)] for k,pair in votes.items()}
    return dict(target=label,label=predicted,correct=label==predicted,expected=sides,votes=votes,
                correct_sides=correct,reference=validation['reference'],required=validation['required'],
                consistent=validation['consistent'],individual=judgment['stationary'])


def grade(exp,name,order,pred):
    f = exp.OUT/name
    files = read(exp.OUT/'lock.json')
    trial = read(source(f,files,'result.json'))
    if pred is None:
        check(trial['outcome']!='completed','missing final challenge')
        return dict(order=order,complete=False,error=trial.get('error'),steps=len(trial.get('monitor',[])))
    d,r,a,images = base.read_case(exp.OUT,name)
    pair = prefix(exp,name,d,r,a,images)
    evidence = physical(exp,name,d,r,a,order)
    origin = d['observations']['arrival']['digest']
    nodes,tcp,u = a['nodes'],a['tcp'],a['u']
    verify = d['third']
    seen = [origin]
    rows = []
    check(list(pred['frames'])==list(HD),'wrong frame set')
    for i,(tag,key,tick) in enumerate(zip(HD,WIDE,TICKS,strict=True)):
        x = pred['frames'][tag]
        hd,z = d[tag],d[key]
        p,lens,stamp = z['before'],z['lens'],z['stamp']
        ids = [hd['digest'],z['digest']]
        check(z['serial']==i and z['closures']==2 and z['steps']==tick==hd['steps'] and z['anchor']==tag
              and stamp==hd['stamp']==r['monitor'][tick-1]['time_s'] and z['paired']==hd['digest']
              and abs(stamp-d[HD[0]]['stamp']-.05*(tick-START))<1.e-7
              and z['entropy']==[d['seed'],wide.fixture.START,i] and z['digest']==x['wide']
              and p==z['after'] and z['clock']==wide.camera.assess(True,z['clock']['ms'])
              and sha(source(f,files,key+'.npz'))==z['sha256'] and sha(source(f,files,tag+'.npz'))==hd['sha256']
              and hd['shutter']['stamp']==stamp and hd['shutter']['sensor']==verify['sensor'],
              'unbound dual shutters')
        if i:
            check(hd['shutter']==dict(sensor=verify['sensor'],stamp=stamp,serial=5+i,
                  role='support',entropy=[d['seed'],353,5+i]) and hd['capture_ms']>0.,
                  'unregistered supplemental HD')
            exp.fixture.lens.validate(hd['lens'],stamp)
        wide.validate(p,verify,stamp)
        mat = np.asarray(p['head']).reshape(3,4)
        exp.fixture.s.at((mat[:,:3],mat[:,3]),verify['returned'])
        check(lens['start']==stamp and lens['restored'] is True
              and wide.field.base.matches(lens['original'],wide.field.REVIEW)
              and wide.field.base.matches(lens['wide'],wide.field.FIELD)
              and lens['wide']==[*p['size'],p['angle']]
              and wide.field.base.matches(lens['final'],tuple(lens['original'])),'changed lens')
        check(x['hd']['images']==[origin,ids[0]] and x['hd']['negatives']==2 and not x['hd']['authority']
              and all(x['hd']['methods'][m]==measurement for m,measurement in x['local'].items())
              and x['primary']['ids'][0]==pred['loaded']['ids'][0] and x['hd']['ms']>0.
              and len(set(seen+ids))==len(seen)+2,'unverified local observations')
        seen.extend(ids)
        loaded = spans(nodes[143],nodes[tick-1])
        entry = dict(tick=tick,images=ids,local=x['local'],loaded=loaded,wide_ms=z['clock']['ms'],
                     local_ms=x['hd']['ms'],primary=x['primary']['reply']['current']['measurement']['action'])
        if i:
            v,j = x['view'],x['evidence']
            check(v['images']==seen[:3]+ids and not v['authority'] and v['missing']==4 and
                  j==stationary.assess(v['measurements'],x['local'],read(exp.SPEC)['radii'])
                  and v['uncertainty']==dual.session.reader.interval.screen(
                  {k:v['measurements'][k]['mm'] for k in METHODS},read(exp.SPEC)['radii']),
                  'different optical decision')
            relative = spans(nodes[START-1],nodes[tick-1])
            arms = (1000.*((tcp[tick-1,:,:,3]-tcp[START-1,:,:,3])@u)*[1.,-1.]).tolist()
            entry.update(relative=relative,arms=arms,readings=v['measurements'],uncertainty=v['uncertainty'],
                         read_ms=v['ms'],**classify(v,j,relative,loaded,arms))
        rows.append(entry)
    return dict(order=order,complete=True,steps=len(nodes),pair=pair,physical=evidence,rows=rows)


def metrics(rows):
    return dict(n=len(rows),correct=sum(r['correct'] for r in rows),
        unresolved=sum(r['label']=='unresolved' for r in rows),
        false_quiet=sum(r['label']=='quiet' and r['target']!='quiet' for r in rows),
        shifting_quiet_width=sum(r['target']=='quiet' and not r['required']['arms'] for r in rows),
        moving=sum(sum(v!='quiet' for v in r['expected']) for r in rows),
        tools={k:dict(correct=sum(sum(r['correct_sides'][k]) for r in rows),
                      moving_correct=sum(sum(v!='quiet' and m for v,m in zip(r['expected'],r['correct_sides'][k],
                          strict=True)) for r in rows),
                      missed=sum(sum(v!='quiet' and w=='quiet' for v,w in zip(r['expected'],r['votes'][k],
                          strict=True)) for r in rows)) for k in METHODS},
        methods={m:dict(correct=sum(r['reference']==r['consistent'][m] for r in rows),
                        false_quiet=sum(not r['reference'] and r['consistent'][m] for r in rows),
                        missed=sum(r['reference'] and not r['consistent'][m] for r in rows))
                 for m in stationary.eye.METHODS},
        within_200_ms=sum(r['read_ms']<=200. for r in rows))


def summarize(rows):
    check(list(rows)==list(SLOTS) and [v['order'] for v in rows.values()]==list(ORDERS),'missing challenge')
    done = [r for r in rows.values() if r['complete']]
    for r in done:
        pair = r['pair']
        check(r['steps']==END and pair['matched']==all(pair['flags'].values()) and
              len(r['physical']['edges'])==10 and len(r['physical']['samples'])==12 and
              [v['tick'] for v in r['rows']]==list(TICKS) and
              len({k for v in r['rows'] for k in v['images']})==6,'invalid physical record')
        for i,sample in enumerate(r['physical']['samples'],START+1):
            check(sample['tick']==i and all(sample[k]['kept']>=3 and sample[k]['deep']>=2 and
                  0.<=sample[k]['drift_mm']<.15 and sample[k]['deepest_mm']>=2.5 for k in ARMS),
                  'unverified support record')
        for idx,x in enumerate(r['rows'][1:],1):
            snap = r['physical']['samples'][idx*6-1]
            check(x['tick']==snap['tick'] and np.allclose(x['arms'],-np.asarray(snap['mm']),rtol=0.,atol=1.e-8)
                  and x['target']==dual.LABEL[x['relative']['full']['action']]
                  and x['label']==x['uncertainty']['labels']['combined']
                  and x['required']['full_change']==(x['relative']['full']['action']=='in_band')
                  and all(x['required'][k]==(v['action']=='in_band') for k,v in x['loaded'].items())
                  and all(x['votes'][k]==[direction(v) for v in x['readings'][k]['sides']] for k in METHODS)
                  and x['correct']==(x['label']==x['target']) and x['expected']==[direction(v) for v in x['arms']]
                  and x['reference']==all(x['required'].values()) and x['required']['arms']==all(
                      abs(v)<=.12 for v in x['arms']) and x['consistent']['joint']==(
                      x['individual'] and x['consistent']['local'] and x['consistent']['width'])
                  and all(x['correct_sides'][k]==[a==direction(b) for a,b in zip(
                      x['expected'],x['readings'][k]['sides'],strict=True)] for k in METHODS),
                  'different decision or reference')
    changes = [x for r in done for x in r['rows'][1:]]
    samples = [s[a] for r in done for s in r['physical']['samples'] for a in ARMS]
    paired = sum(r['pair']['matched'] for r in done)
    report = metrics(changes)
    return dict(attempts=len(rows),complete=len(done),matched=paired,comparisons=report,
        middle=metrics([r['rows'][1] for r in done]),endpoints=metrics([r['rows'][2] for r in done]),
        steps=sum(r['steps'] for r in rows.values()),verified_bites=2*len(done),
        min_deep=min((v['deep'] for v in samples),default=None),
        min_retained=min((v['kept'] for v in samples),default=None),
        min_deepest_mm=min((v['deepest_mm'] for v in samples),default=None),
        worst_slip_mm=max((v['drift_mm'] for v in samples),default=None),
        negative_controls=6*len(done)+12*len(changes),
        screen_passed=paired==4 and report['correct']==report['methods']['joint']['correct']==8 and
                      report['tools'][METHODS[0]]['correct']==16,
        authority=False,autonomous_completions=0,qualification=False,independent_trials=0)


def score(exp,pin):
    report = exp.REPORT
    spec = read(report/'start.json')
    check(sha(report/'lock.json')==pin and read(report/'lock.json')==lock(report) and
          spec==registration(exp,spec['physical']) and not (report/'scores.json').exists(),
          'different evaluation')
    data = read(report/'predictions.json')
    check(list(data)==list(SLOTS),'different slots')
    rows = {name:grade(exp,name,order,data[name]) for name,order in zip(SLOTS,ORDERS,strict=True)}
    result = summarize(rows)
    check(read(report/'lock.json')==lock(report) and exp.seal()==read(exp.OUT/'lock.json'),'changed evidence')
    emit(report/'scores.json',rows)
    emit(report/'summary.json',dict(result,lock=pin,scores=sha(report/'scores.json'),physical=spec['physical']))
    print('seal',sha(report/'summary.json'),flush=True)
