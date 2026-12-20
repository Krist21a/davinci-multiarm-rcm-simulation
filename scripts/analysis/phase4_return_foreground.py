"""Reconstruct terminal aperture vetoes on sealed native shutters, then ray-test the sheet."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','vision','learn','tests','build')]
import phase4_terminal_bank_projection as base
import phase4_return_foreground_worker as reader
import phase4_wide_foreground as sheet
from phase4_terminal_bank_projection import ROOT,DATA,HOME,SLOTS,exp,fields,paired,read,sha,emit,check,lock

ID = 'phase4_return_foreground_v1'
OUT = DATA/ID
CURRENT = 'phase4_passive_resume_v1'
NORMAL = 'phase4_visual_resume_v16'
PARTIAL = 'phase4_visual_chain_v10'
PINS = {CURRENT:('dual','323b6fcc2f2ccee0c6c8858e2a951eb9587d173fc918fba505973d039cfe1599'),
        NORMAL:('resume','51d3d98b42f9056a2dd7f3c2ee90c7fbe03385f040a5d6c3cb4238e0d1677818'),
        PARTIAL:('chain','9f4b3f0c49b123122b4c2087a2d44b98018c80f8326e77a268ba5399907b8cc8')}
PREVIOUS = '692ba2d773f2552ae693721d013751bdb35d8ebc62b29398c1b32e4ebc78b9ad'
INDEX = reader.SETTINGS.index(reader.PRIMARY)
WINDOW = fields.WINDOW


def plan():
    p = HOME/base.ID
    summary = read(p/'summary.json')
    check(sha(p/'summary.json')==PREVIOUS and sha(p/'scores.json')==summary['scores'] and
          sha(p/'lock.json')==summary['lock'] and sha(base.SOURCE/'summary.json')==base.PIN and
          sha(base.SOURCE/'scores.json')==read(base.SOURCE/'summary.json')['scores'],'changed archive')
    inputs = [Path(__file__),*(Path(m.__file__) for m in (base,reader,reader.source,reader.source.study,
              reader.source.study.grid,reader.prior,reader.projection,reader.projection.aperture,
              reader.projection.bank,fields,fields.worker,WINDOW,sheet,sheet.prior,sheet.surface,
              sheet.worker,fields.old,exp.sensor)),*(ROOT/'scripts/learn'/f for f in
              ('s2u3b1_slit_reader_v5_1.py','s1b_reader_v4_1.py','phase4_bank_route_worker.py',
               's2q3_refdiag_tap_v1.py','phase4_wide_reference_worker.py','phase4_vertical_tie_worker.py'))]
    pins,keys = {},[]
    for name,(section,pin) in PINS.items():
        root = DATA/name
        src = HOME/name
        pins[name] = sha(root/'lock.json')
        check(pins[name]==sha(src/'lock.json') and sha(src/section/'summary.json')==pin and
              sha(src/section/'scores.json')==read(src/section/'summary.json')['scores'],'different trial')
        files = read(root/'lock.json')
        for n in SLOTS:
            path = n+'/run.json'
            check(files[path]==sha(root/path),'unbound input')
            if 'fifth' in read(root/path):
                keys.extend([name+'/'+n+'/'+k for k in ('fourth','fifth')])
    pilots = [k for k in read(p/'scores.json') if k.startswith('pilot/')]
    check(len(keys)==16 and len(pilots)==8 and len(reader.SETTINGS)==17,'missing exposures')
    return dict(id=ID,archive=PREVIOUS,pins=pins,keys=keys+pilots,studies={k:v[1] for k,v in PINS.items()},
                fields=list(map(list,reader.SETTINGS)),primary=INDEX,
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in inputs},
                design='Diagnostic after seeing the current veto and a historical 17-edge example. '
                'All available fourth and fifth wides from three fixed collections and eight pilot '
                'endpoints. Same 17 published optical settings. Never select the best setting per image. '
                'Check the unchanged deployed field and keep all apertures, including unknowns. '
                'Freeze every optically vetoed pixel and its raw depth before accessing the meshes. '
                'For each terminal live image compare the union of veto rays across these live images '
                'on the two skins and exposed sides. As a sensitivity check change only the last two '
                'seam flags with all vertices fixed. No causal claim about the resulting deformation. '
                'No online feedback, release, changes to visibility, or new trials.')


def packets():
    for name in PINS:
        root = DATA/name
        files = read(root/'lock.json')
        with patch.object(exp.sensor,'OUT',root),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS):
            for n in SLOTS:
                folder = root/n
                d = read(folder/'run.json')
                if 'fifth' not in d:
                    continue
                def grab(tag,role,i):
                    return exp.sensor.load(folder,role,i,'wide',d[tag]['frames'],files)[:2]
                ref = grab('pair','arrival',1)
                for i,k in enumerate(('fourth','fifth'),3):
                    pic = grab(k,'park',i)
                    check(paired.host.optics.fingerprint(pic)==d[k]['wide_hash'],'different wide image')
                    yield name+'/'+n+'/'+k,[ref,pic]
    for key,(ref,post,_) in fields.old.sources():
        if key.startswith('pilot/'):
            yield key,[ref,post]


def inspect(value,z):
    a = value['aperture']
    if a['sampled']:
        counts = sheet.prior.aperture(a,z,.20)
        selected = [p for p,v in zip(a['pixels'],a['returns'],strict=True)
                    if 0.<v<=max(a['levels'])+.002]
        check(a['blocked']==selected and counts['veto']==len(selected),'changed depth veto')
    check((a['reason']==reader.VETO)==bool(a.get('blocked')) and
          (not value['accepted'] or a['sampled'] and a['reason'] is None),'unsafe replay')
    return dict(reason=a['reason'],accepted=value['accepted'],blocked=a.get('blocked',[]))


def predict():
    cfg = plan()
    rows = {}
    sensor = fields.prior.base.trial.sensor
    with sensor.channel(sensor.ADAPTER.v.optical.PY,Path(reader.__file__)) as ask:
        for key,pair in packets():
            pin = list(map(paired.host.optics.fingerprint,pair))
            results = ask(WINDOW.FOCAL,pair)['after']
            check(key not in rows and [r['field'] for r in results]==cfg['fields']
                  and pin==list(map(paired.host.optics.fingerprint,pair)),'unbound shutter')
            target = results[INDEX]
            rows[key] = dict(pins=pin,fields=[inspect(v,pair[1][1]) for v in results],
                             aperture=target['aperture'],proof=target['proof'])
            print('read',key,flush=True)
    check(cfg==plan() and list(rows)==cfg['keys'],'unbound predictions')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)

SEAM = [[24*i+11,24*i+j] for i in range(9) for j in (12,36)]


def changed(x,y):
    """Descriptive depth contrast, keeping missed rays distinct from finite depth."""
    if x[1] is None or y[1] is None:
        return x[1]!=y[1]
    return abs(x[1]-y[1])>2.


def geometry(key,pixels,z):
    name,n,tag = key.split('/')
    root = DATA/name
    files = read(root/'lock.json')
    def source(k):
        p = root/n/k
        check(sha(p)==files[n+'/'+k],'unbound material record')
        return p
    d,a = (read(source(k+'.json')) for k in ('run','result'))
    u,f = [np.asarray(read(source(k+'.json'))).reshape(-1,3) for k in ('uncut','final')]
    check(np.array_equal(u[:,:2],f[:,:2]) and (u[:,2]==1).all() and np.isin(f[:,2],[0,1]).all(),
          'changed mesh indices')
    lost = f[f[:,2]==0,:2].tolist()
    t = d['fourth_park']['steps']-1
    review = d[tag]
    view = review['wide']
    cp = a['checkpoints']['visual_fourth_park']
    check(lost in (SEAM[:17],SEAM) and len(lost)==cp['edges']['newly_dead_edges'] and
          len(lost)==sum(v['constraints'] for v in a['tissue']['cut_events']) and
          len(a['tissue']['cut_events'])==cp['closures']==4 and not a['tissue']['torn'] and
          d['fourth_park']['stamp']==cp['t']==review['stamp']==a['monitor'][t]['time_s'] and
          review['cam_R']==view['R'] and review['cam_t']==view['t'] and
          view['focal']==WINDOW.FOCAL==sheet.window.FOCAL,'unmatched view or last cut')
    with np.load(source('support.npz'),allow_pickle=False) as data:
        points = sheet.vertices(data['nodes'][t],[data['u'],data['v']],a['effective_grip']['layer_m'],
                                a['monitor'][t]['contacts'],data['tcp'][t])
    camera = (points-view['t'])@view['R']
    # Every triangle affected by either final seam link is in these two adjacent cells.
    ids = np.array([179,180,203,204,227,228])
    uv = 255.5-WINDOW.FOCAL*camera[:,:2]/camera[:,2,None]
    block = uv[np.r_[ids,ids+sheet.N]]
    x0,y0 = np.floor(block.min(0)).astype(int)-1
    x1,y1 = np.ceil(block.max(0)).astype(int)+1
    check(0<x0<x1<511 and 0<y0<y1<511,'missing local projection')
    region = [(x,y) for y in range(y0,y1+1) for x in range(x0,x1+1)]
    rays = [(x+dx,y+dy) for x,y in pixels for dy in (-.5,0.,.5) for dx in (-.5,0.,.5)]
    alternatives = (SEAM,SEAM[:-1],SEAM[:-2]+SEAM[-1:])
    meshes = [sheet.topology(s)[0] for s in alternatives]
    index = alternatives.index(lost)
    all_hits = [sheet.cast(camera,m,region+rays) for m in meshes]
    counts = [sum(changed(x,y) for x,y in zip(all_hits[0][:len(region)],h[:len(region)],strict=True))
              for h in all_hits[1:]]
    hits = [v[len(region):] for v in all_hits]
    records = []
    for i,(x,y) in enumerate(pixels):
        j = i*9+4
        kind,mm = hits[index][j]
        value = float(z[y,x])*1000.
        records.append(dict(xy=[x,y],kind=kind,depth_mm=value,sheet_mm=mm,
            error_mm=value-mm if mm is not None else None,
            footprint=dict(Counter(k for k,_ in hits[index][j-4:j+5])),
            sensitive=[changed(hits[0][j],row[j]) for row in hits[1:]]))
    return dict(lost=len(lost),tick=t+1,region=len(region),contrast=counts,rays=records,
                wide=view['action'],reason=view.get('head_reason'),narrow=review['narrow']['result']['decision'],
                accepted=review['accepted'])


def grade(rows):
    pilots = read(base.SOURCE/'scores.json')
    control = read(HOME/base.ID/'scores.json')
    pixels = sorted({tuple(p) for k,v in rows.items() if k.endswith('/fifth')
                     for p in v['fields'][INDEX]['blocked']})
    for key,pair in packets():
        row = rows[key]
        check(row['pins']==list(map(paired.host.optics.fingerprint,pair)),'changed exposure')
        if key in pilots:
            check(key.startswith('pilot/') and row['pins']==control[key]['digests'] and
                  row['proof']['accepted']==control[key]['proof']['accepted'],'different archived reader')
            row['group'] = 'full' if pilots[key]['full'] else 'partial'
        elif key.endswith('/fourth'):
            name,n,_ = key.split('/')
            d = read(DATA/name/n/'run.json')
            check(d['fourth']['accepted'] and d['fourth']['narrow']['result']['prefix']==7,'wrong control')
            row['group'] = 'earlier'
        else:
            row['mesh'] = v = geometry(key,pixels,pair[1][1])
            row['group'] = 'full' if v['lost']==18 else 'partial'
    return rows


def summarize(rows,cfg):
    check(list(rows)==cfg['keys'] and cfg['primary']==INDEX and cfg['fields']==list(map(list,reader.SETTINGS)),
          'unregistered group')
    live = {k:v for k,v in rows.items() if k.endswith('/fifth')}
    pixels = sorted({tuple(p) for v in live.values() for p in v['fields'][INDEX]['blocked']})
    groups = {}
    for key,row in rows.items():
        fields_ = row['fields']
        a = row['aperture']
        original = fields_[INDEX]
        check(len(fields_)==len(reader.SETTINGS) and all((v['reason']==reader.VETO)==bool(v['blocked'])
              and not (v['accepted'] and v['blocked']) for v in fields_) and
              original['accepted']==base.inside(row['proof']) and a['reason']==original['reason'] and
              a.get('blocked',[])==original['blocked'],'changed aperture or field')
        if key in live:
            g = row['mesh']
            check(g['lost'] in (17,18) and row['group']==('full' if g['lost']==18 else 'partial') and
                  [tuple(x['xy']) for x in g['rays']]==pixels and len(g['contrast'])==2 and
                  all(0<=n<=g['region'] for n in g['contrast']) and all(sum(x['footprint'].values())==9
                  and len(x['sensitive'])==2 for x in g['rays']),'invalid material reconstruction')
            check(bool(original['blocked'])==(g['reason']=='aperture:'+reader.VETO) and
                  (not g['accepted'] or g['wide']=='TARGET_CERT' and g['narrow']=='TARGET_CANDIDATE')
                  and (not key.startswith((CURRENT,NORMAL)) or original['accepted']==g['accepted']),
                  'different deployed veto')
            for x in g['rays']:
                if x['xy'] in original['blocked']:
                    j = a['pixels'].index(x['xy'])
                    check(0.<x['depth_mm']==1000.*a['returns'][j] and a['returns'][j]<=max(a['levels'])+.002,
                          'unmatched triggering depth')
        kind = row['group']
        groups.setdefault(kind,[]).append(fields_)
    check(len(live)==8 and {k:len(v) for k,v in groups.items()}==dict(full=11,partial=5,earlier=8),
          'unregistered controls')
    counts = {k:[sum(x[i]['accepted'] for x in v) for i in range(len(reader.SETTINGS))]
              for k,v in groups.items()}
    trials = {k:dict(accepted=sum(x['accepted'] for x in v['fields']),
              veto=sum(bool(x['blocked']) for x in v['fields']),blocked=v['fields'][INDEX]['blocked'],
              lost=v['mesh']['lost'],contrast=v['mesh']['contrast']) for k,v in live.items()}
    return dict(shots=len(rows),live=trials,primary={k:v[INDEX] for k,v in counts.items()},
                counts=counts,universal=[i for i in range(len(reader.SETTINGS)) if counts['full'][i]==11
                and not counts['partial'][i] and not counts['earlier'][i]],authority=False,
                qualification=False,new_trials=0)


def score(pin):
    cfg = plan()
    check(read(OUT/'start.json')==cfg and sha(OUT/'lock.json')==pin and
          read(OUT/'lock.json')==lock(OUT) and not (OUT/'scores.json').exists(),'changed prediction')
    rows = grade(read(OUT/'predictions.json'))
    report = summarize(rows,cfg)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed evidence')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
