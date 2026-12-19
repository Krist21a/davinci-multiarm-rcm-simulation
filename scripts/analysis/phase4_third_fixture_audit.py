"""Fresh optical challenge replay with a separately sealed prefix and post-lock mechanical audit."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_third_fixture_optics as eye
import phase4_inner_surface_audit as previous
from phase4_inner_surface_audit import ROOT,HOME,DATA,read,sha,emit,check,SLOTS,old,lock,policy,parent
from phase4_pull_cadence import lab,spans,ARMS

START,END = 463,475
KEY = 'third_fixture'
NAMES = ('arrival','third_park',KEY)
ORDERS = ('hold','left_out','right_out','both_out')
SIGNS = ((0,0),(1,0),(0,1),(1,1))


def source(folder,files,k):
    path = folder/k
    check(sha(path)==files[folder.name+'/'+k],'unsealed evidence')
    return path


def registration(exp,pin):
    root = exp.OUT
    check(sha(root/'lock.json')==pin and read(root/'lock.json')==exp.seal() and
          read(root/'registration.json')==exp.registration() and
          read(exp.SPEC)['orders']==list(ORDERS),'different acquisition')
    sources = [Path(__file__),Path(eye.__file__),exp.wall.single.WORKER,Path(exp.wall.single.__file__)]
    return dict(id=exp.ID,physical=pin,protocol=sha(exp.SPEC),baseline=sha(exp.previous.OUT/'lock.json'),
        methods=list(eye.METHODS),orders=list(ORDERS),slots=list(SLOTS),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        design='Use the sealed V16 first three strokes as the paired control. Require exact pre-stimulus '
               'node, grasper, motion, contact and input image matches. Recompute the visual loaded '
               'anchor from raw pixels with the frozen HD reader. Retain the direct branch without '
               'adjacent rescue. Use the two raw frame pairs separately. Seal before opening material '
               'records. Evaluate seven frozen readouts using all four and actual supported rows. '
               'Do not call an unknown or refusal correct. Include every attempt. No new permission.')


def observe(exp,name,files,ask):
    folder = exp.OUT/name
    d = read(source(folder,files,'run.json'))
    if not d.get('fixture',{}).get('complete'):
        return None
    origin = d['observations']['arrival']
    info = origin['call']['result']
    check(info['bound'] and info['observed'] and info['digest']==origin['digest']
          and origin['steps']==144 and d['third_park']['steps']==START and d[KEY]['steps']==END,
          'changed image clocks')
    def frame(tag):
        path = source(folder,files,tag+'.npz')
        with np.load(path,allow_pickle=False) as view:
            check(view.files==['rgb','depth','valid'],'extra sensor field')
            f = tuple(view[key] for key in view.files)
        for x in f:
            x.flags.writeable = False
        check(eye.jaw.fingerprint(f)==parent.record(d,tag)['digest'],'different frame')
        return f
    base = frame('arrival')
    reference,loaded = exp.adjacent.PRIMARY(ask,None,base)
    check(loaded['reply']==d['hold']['arrival']['reply'] and
          loaded['ids']==d['hold']['arrival']['ids'],'different loaded anchor')
    rows = {}
    for tag in NAMES[1:]:
        image = frame(tag)
        _,result = exp.adjacent.PRIMARY(ask,reference,image)
        check(result['ids'][0]==loaded['ids'][0] and result['reply']['facts']==loaded['reply']['facts'],
              'different anchor')
        data = dict(axes=np.array([info['u'],info['v']],float),half=np.array(info['half_mm']))
        for i,(sample,r) in enumerate(((base,loaded['reply']),(image,result['reply']['current']))):
            for key,x in zip(eye.jaw.FIELDS,(*sample,old.landmarks(r)),strict=True):
                data[key+'_'+str(i)] = x
        buf = BytesIO()
        np.savez(buf,**data)
        worker = subprocess.run([sys.executable,'-I','-B',str(Path(eye.__file__).resolve())],
            input=buf.getvalue(),capture_output=True,timeout=120)
        check(worker.returncode==0,worker.stderr[-640:].decode(errors='replace'))
        values = json.loads(worker.stdout)
        check(not values['authority'] and values['negatives']==2 and
              values['images']==[origin['digest'],d[tag]['digest']] and
              list(values['methods'])==list(eye.METHODS),'different optical stream')
        rows[tag] = dict(values,hd=result)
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
        calls = {k:observe(exp,k,files,ask) for k in SLOTS}
    check(pin==sha(exp.OUT/'lock.json') and read(exp.OUT/'lock.json')==exp.seal(),'changed inputs')
    emit(out/'predictions.json',calls)
    emit(out/'lock.json',lock(out))
    print('seal',sha(out/'lock.json'),flush=True)


def edge_audit(uncut,final,result):
    a,b = (np.asarray(x,dtype=int).reshape(-1,3) for x in (uncut,final))
    check(a.shape==b.shape==(1219,3) and np.array_equal(a[:,:2],b[:,:2])
          and (a[:,2]==1).all() and np.isin(b[:,2],[0,1]).all(),'different sheet')
    edges = [sorted(map(int,q)) for q in b[b[:,2]==0,:2]]
    expected = [[24*j+11,24*j+11+k] for j in range(7) for k in (1,25)]
    check(sorted(edges)==sorted(expected),'off-centre or missing connection')
    t = result['tissue']
    check(not t['torn'] and t['cut']+t['seam_releases']==14 and len(t['cut_events'])==3 and
          sum(x['constraints'] for x in t['cut_events'])==t['cut'] and
          all(x['arm']=='psm2' and x['constraints']>0 and abs(x['from_angle']-.5)<1.e-6
              and abs(x['to_angle'])<1.e-6 for x in t['cut_events']),'unexplained damage')
    for k,n in zip(('visual_bite','visual_second_park','visual_third_park','third_fixture_closed'),
                   (3,5,7,7),strict=True):
        cp = result['checkpoints'][k]
        check(cp['edges']==dict(prefix_rows=n,farthest_row_end=n,farthest_partial_row_end=n,
              newly_dead_edges=2*n) and not cp['stats']['torn'],'incorrect cut history')
    return sorted(edges)


def read_case(root,name):
    files = read(root/'lock.json')
    folder = root/name
    def item(k):
        return source(folder,files,k)
    d,r = read(item('run.json')),read(item('result.json'))
    check(sha(item('run.json'))==r['run_sha256'] and sha(item('support.npz'))==r['support_sha256'],
          'broken receipts')
    with np.load(item('support.npz'),allow_pickle=False) as f:
        arrays = {k:f[k] for k in ('nodes','tcp','u','v')}
    # Include every archived optical exposure through the fourth review (after bite three).
    images = {}
    for path,pin in files.items():
        if not (path.startswith(name+'/') and path.endswith('.npz')):
            continue
        k = path.split('/',1)[1]
        if k.startswith(('psm','fourth_',KEY,'sweep/04_park_')) or k=='support.npz':
            continue
        images[k] = sha(item(k))
    return d,r,arrays,images


def prefix(exp,name,d,r,arrays,images):
    x,b,a,old_images = read_case(exp.previous.OUT,name)
    prior = read(HOME/exp.previous.ID/'resume/scores.json')[name]
    check(prior['verified'] and prior['released'] and sha(exp.previous.OUT/'lock.json')==
          sha(HOME/exp.previous.ID/'lock.json'),'baseline no longer verified')
    # Images are compared by file digest. The controller was independently replayed in V16.
    flags = dict(seed=x['seed']==d['seed'],images=images==old_images,
        controller=r['physics_sha256']==r['controller_sha256']==b['physics_sha256']==b['controller_sha256'],
        axes=all(np.array_equal(a[k],arrays[k]) for k in ('u','v')),
        nodes=np.array_equal(a['nodes'][:START],arrays['nodes'][:START]),
        tcp=np.array_equal(a['tcp'][:START],arrays['tcp'][:START]),
        support=r['monitor'][:START]==b['monitor'][:START],tracking=r['tracking'][:START]==b['tracking'][:START],
        commands=bool(r['moves']) and r['moves']==b['moves'][:len(r['moves'])],
        cycle=d['cycles']['2']['actions']==x['cycles']['2']['actions'],
        pairs=d['pair']['accepted'] and d['pair']['token']==x['pair']['token']==[0,4] and
              all(d[k]['accepted'] and x[k]['verdict']==d[k]['verdict'] for k in ('second','third','fourth')),
        observations=all(list(v)==list(w) and all(v[k]['reply']==w[k]['reply'] for k in v)
             for v,w in ((d['hold'],x['hold']),(d['cycles']['2']['hold'],x['cycles']['2']['hold']))))
    diff = sorted(k for k in images.keys()|old_images.keys() if images.get(k)!=old_images.get(k))
    return dict(steps=START,seed=d['seed'],flags=flags,matched=all(flags.values()),
                images=len(images),different=diff,commands=len(r['moves']))


def checked_arms(now,park):
    check(now['psm2']==park['psm2'] and all(now[a][k]==park[a][k] for a in ARMS for k in ('jaw','joints')),
          'cutter or jaws changed')


def physical(exp,name,d,r,arrays,order):
    cfg = d['fixture']
    events = cfg['events']
    verify = d['fourth']
    parked = verify['guards'][-1]['arms']
    shutter = d[KEY]
    check(cfg['complete'] and cfg['order']==order and not cfg['authority'] and len(events)==6
          and d['closures']==3 and d['closed'] and not d['ready'] and not d['returned'] and not d['released']
          and 'withdrawal' not in d and list(d['cycles'])==['2'] and verify['accepted']
          and verify['verdict']['prefix']==7 and verify['token']==[3,29]
          and d['third_park']['steps']==START and shutter['steps']==END
          and abs(shutter['stamp']-verify['stamp']-.6)<1.e-7 and
          shutter['shutter']==dict(sensor=verify['sensor'],stamp=shutter['stamp'],serial=1,role='support',
                                   entropy=[d['seed'],353,1]),'unexpected trial or timing')
    exp.fixture.lens.validate(shutter['lens'],shutter['stamp'])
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
        for t in (j,j+1):
            m = r['monitor'][t]
            xyz,pose = nodes[t],tcp[t]
            q = pose[:,:,3]-initial[:,:,3]
            mm = 1000.*((q@u)*[-1.,1.])
            error = np.linalg.norm(q-np.outer(pos*[-1.,1.],u),axis=1)
            check((error<=1.e-5).all() and (np.sum(pose[:,:,1:3]*initial[:,:,1:3],axis=1)>.9999).all()
                  and m['step_before']==t and m['closures']==r['tracking'][t]['closures']==3,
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

def grade(exp,name,order,pred):
    root = exp.OUT
    trial = read(source(root/name,read(root/'lock.json'),'result.json'))
    if pred is None:
        check(trial['outcome']!='completed','missing final challenge')
        return dict(order=order,complete=False,error=trial.get('error'),steps=len(trial.get('monitor',[])))
    d,r,a,images = read_case(root,name)
    pair = prefix(exp,name,d,r,a,images)
    evidence = physical(exp,name,d,r,a,order)
    rows = {}
    for tag,t in zip(NAMES[1:],(START,END),strict=True):
        m = pred['frames'][tag]
        check(m['images']==[d['observations']['arrival']['digest'],d[tag]['digest']] and
              list(m['methods'])==list(eye.METHODS) and m['negatives']==2 and not m['authority']
              and 0.<m['ms'] and m['hd']['ids'][0]==pred['loaded']['ids'][0],'wrong sensor pair')
        delta,history = old.material(a['nodes'],t)
        same = {}
        for key,v in m['methods'].items():
            parent.validate(v)
            same[key] = policy(np.where(np.isin(np.arange(4,8),v['rows']),delta,np.nan))
        ref = policy(delta)
        measured = evidence['initial' if t==START else 'final']['left']
        check(ref['action']==measured['action'] and abs(ref['mm']-measured['mm'])<1.e-8,
              'different chord convention')
        rows[tag] = dict(images=m['images'],ms=m['ms'],hd_ms=m['hd']['timing']['ms'],
                         negatives=m['negatives'],methods=m['methods'],same=same,reference=ref,history=history)
    frozen = {}
    for study in (previous,previous.prior):
        prior = read(HOME/study.ID/'scores.json')[exp.previous.ID][name]['frames']
        frozen.update(next(v['methods'] for v in prior if v['key']=='third_park'))
    replay = rows['third_park']['methods']
    pair['replayed'] = {m:replay[m]==frozen[m] for m in eye.METHODS}
    return dict(order=order,complete=True,steps=len(a['nodes']),pair=pair,physical=evidence,views=rows)


def summarize(rows):
    check(list(rows)==list(SLOTS) and [x['order'] for x in rows.values()]==list(ORDERS),'missing attempt')
    done = [r for r in rows.values() if r['complete']]
    verified = covered = 0
    samples = []
    for r in done:
        p,q = r['pair'],r['physical']
        check(p['matched']==all(p['flags'].values()) and p['steps']==START and r['steps']==END
              and [t['tick'] for t in q['samples']]==list(range(START+1,END+1))
              and len(q['edges'])==14 and list(r['views'])==list(NAMES[1:]),'changed receipts')
        samples.extend(q['samples'])
        goal = 'in_band' if r['order']=='hold' else 'overstretch_veto'
        complete = all(v['action']==goal for v in q['final'].values())
        verified += int(p['matched'] and all(p['replayed'].values()))
        covered += int(p['matched'] and all(p['replayed'].values()) and complete)
        for m in r['views'].values():
            check(m['negatives']==2 and list(m['methods'])==list(m['same'])==list(eye.METHODS)
                  and len(set(m['images']))==2,'missing prediction or negative')
    screens = {}
    for tag in NAMES[1:]:
        frames = [r['views'][tag] for r in done]
        classes = [v['reference']['action'] for v in frames]
        screens[tag] = dict(n=len(frames),distinct=len({f['history'] for f in frames}),
            normal=classes.count('in_band'),over=classes.count('overstretch_veto'),
            metrics={m:parent.metrics(frames,m) for m in eye.METHODS},
            within_200_ms=sum(x['ms']<=200. for x in frames),ms=[x['ms'] for x in frames],
            hd_ms=[x['hd_ms'] for x in frames])
    def extreme(key,fn):
        return fn((t[a][key] for t in samples for a in ARMS),default=None)
    return dict(attempts=len(rows),complete=len(done),paired=verified,coverage=covered,fixture_passed=covered==4,
        closures=len(done)*3,
        steps=sum(r['steps'] for r in rows.values()),samples=len(samples),min_kept=extreme('kept',min),
        min_deep=extreme('deep',min),min_deepest_mm=extreme('deepest_mm',min),
        worst_slip_mm=extreme('drift_mm',max),negatives=sum(f['negatives'] for r in done for f in r['views'].values()),
        screens=screens,authority=False,autonomous_completions=0,qualification=False,independent_trials=0)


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
