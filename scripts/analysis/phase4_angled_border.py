"""Preserve the incomplete third rehearsal and compare real entry images without new action."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_relax_probe_v3 as exp
import phase4_grasp_border as border
import phase4_span_control as span
from run_phase4_relax_probe_v3 import HOME,DATA,ROOT,SLOTS,read,sha,emit,check,first,previous

ID = 'phase4_angled_border_v1'
OUT = DATA/ID
INSTALL = '20ccb7744588d69b578db6d5d86bfa6880a8df3d51cbd87eaae7349e87e71762'
PARENT = 'ec9fade10d534e9b48b40b565349ff5413ba413d0f87d716867d48e5729f49e5'
ORDER = ('reference','stage','arrival','confirm','near','verify','adjusted','settled')


def inventory():
    files = [exp.OUT/k for k in ('outcomes.json','registration.json','combined.lua')]
    for key in SLOTS:
        folder = exp.OUT/key
        files.extend(p for p in sorted(folder.rglob('*')) if p.is_file() and p.suffix in ('.json','.npz'))
    return {f.relative_to(exp.OUT).as_posix():sha(f) for f in files}


def registration():
    installation = DATA/(exp.ID+'_install')/'check.json'
    plan = read(exp.OUT/'registration.json')
    check(sha(installation)==INSTALL and read(installation)['exited'] and
          read(installation)['start']==sha(exp.OUT/'registration.json') and
          read(installation)['script']==plan['shutter']==sha(exp.OUT/'combined.lua') and
          not (exp.OUT/'lock.json').exists() and plan==exp.registration(),'changed incomplete rehearsal')
    parent = HOME/previous.ID
    check(sha(parent/'recovery/summary.json')==PARENT and
          sha(parent/'lock.json')==read(parent/'recovery/summary.json')['physical'],'changed control')
    files = [Path(__file__),Path(border.__file__),Path(border.stage.__file__),Path(border.original.__file__),
             Path(span.__file__),Path(span.depth.__file__)]
    return dict(id=ID,interrupted=exp.ID,install=INSTALL,parent=PARENT,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                protocol='Retain three optical refusals and one infrastructure failure. Compare all 32 '
                         'closed entry frames from the previous batch with the identical optical reader '
                         'except for per-row edge sampling where metal crossed the fixed patch. '
                         'Require exact prior responses. Recover only the three saved rejected exposures. '
                         'No substitute for the missing frame, no motion, completion or disturbance credit.')


def inspect(folder,tag,raw,record,reader):
    f = folder/(tag+'.npz')
    check(sha(f)==raw[folder.name+'/'+f.name]==record['captures'][tag]['sha256'],'unbound frame')
    with np.load(f,allow_pickle=False) as data:
        image = tuple(data[k] for k in ('rgb','depth','valid'))
    for a in image:
        a.flags.writeable = False
    old = record['observations'][tag]['call']['result']
    packet = reader.read(image)['result']
    native = exp.entry.wall.route(packet)
    new = span.replace_borders(native,packet['span'])
    check(old['digest']==new['digest']==record['observations'][tag]['digest'],'changed frame')
    views = [border.window.Window(a) for a in image]
    axis = border.stage.datum(*views,36)
    patches = []
    edges = border.visible_span(*views,axis,patches)
    check(new['observed'] and new['bound'] and np.array_equal(native['borders'],edges),'unverified optical data')
    return dict(tag=tag,digest=new['digest'],prior=old['bound'],same=old==new,changes=patches,
                observed=new['observed'],wall_samples=new['samples'],length_mm=new['length_mm'])


def compare(raw):
    parent = read(HOME/previous.ID/'lock.json')
    rows = {}
    with border.channel(first.archive.constants()) as reader:
        for i,key in enumerate(SLOTS):
            folder = previous.OUT/key
            check(sha(folder/'run.json')==parent[key+'/run.json'],'unbound control')
            d = read(folder/'run.json')
            reader.reset()
            control = [inspect(folder,tag,parent,d,reader) for tag in ORDER]
            folder = exp.OUT/key
            r,d = read(folder/'result.json'),read(folder/'run.json')
            check(d['seed']==4241096+i and r['run_sha256']==sha(folder/'run.json')
                  and r['dedicated']['exited'] and r['dedicated']['ports_free']
                  and d['closures']==0 and not d.get('authorized')
                  and r['outcome']==read(exp.OUT/'outcomes.json')[key],'changed failed attempt')
            row = rows[key] = dict(control=control,seed=d['seed'],outcome=r['outcome'],error=r['error'],
                                   observed=list(d['observations']),captured=list(d['captures']),proposal=None)
            if r['outcome']=='infrastructure_error':
                check(not row['captured'] and not (folder/'reference.npz').exists(),'unexpected saved input')
                continue
            reader.reset()
            row['proposal'] = inspect(folder,'reference',raw,d,reader)
    return rows


def summary(rows):
    check(list(rows)==list(SLOTS),'missing case')
    passes = []
    for i,(key,row) in enumerate(rows.items()):
        check(row['seed']==4241096+i and [x['tag'] for x in row['control']]==list(ORDER)
              and all(x['prior'] and x['same'] and not x['changes'] and x['observed'] for x in row['control']),
              'different previous response')
        item = row['proposal']
        if i==1:
            check(row['outcome']=='infrastructure_error' and not row['captured'] and item is None,
                  'incomplete case assigned a measurement')
        else:
            check(row['outcome']=='rejected' and row['error']=='unavailable entry surface'
                  and row['captured']==row['observed']==['reference'] and not item['prior'] and not item['same']
                  and item['observed'] and item['wall_samples']>=24 and 10.5<item['length_mm']<12.
                  and item['changes'] and all(v['before']<=.85*v['total']<v['after']<=v['total']==112
                                                for v in item['changes']),'invalid change')
            passes.append(key)
    return dict(original_frames=32,unchanged=32,readable_first_frames=passes,interrupted=SLOTS[1],
                online_completed=0,complete_batch=False,online_recoveries=0,qualification=False)


if __name__=='__main__':
    plan,raw = registration(),inventory()
    rows = compare(raw)
    report = summary(rows)
    check(inventory()==raw,'changed input')
    OUT.mkdir(exist_ok=False)
    for name,data in [('start',plan),('inventory',raw),('frames',rows)]:
        emit(OUT/(name+'.json'),data)
    emit(OUT/'summary.json',dict(report,**{k:sha(OUT/(k+'.json')) for k in ('inventory','start','frames')}))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)
