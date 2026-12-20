"""Retrospective calibration transfer on visible tool displacement, never on tissue status."""
from pathlib import Path
from statistics import median
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_uneven_reader as eye
import phase4_shaft_transfer as old
from phase4_span_partition import ROOT,HOME,DATA,trial,SLOTS,read,sha,emit,check,lock

ID = 'phase4_uneven_transfer_v2'
ORIGINAL = '2e942a3b041af311894bfdd558de7bc2d97393065a7dac3b5f4e4a94f4a6900a'
FORECAST = '8040be0223d8a1eff16383909930e37808738e949eec14deeba9b25fd48c2fa2'
OUT = DATA/ID
NEW = 'phase4_uneven_views_v1/audit'
HISTORY = 'phase4_bilateral_warning_v1'
REF = trial.ID+'/recovery'
PREVIOUS = 'phase4_bank_extension_v1'
PINS = {NEW:'d9677a5916ebdea0cef2ead01e63a0b4be1f6c7456c7c510132dbccae57dd7a9',
        HISTORY:'82316dc713f81a2199793b7eede724ac051fd9f2d5e27182fb3e268e8836118d',
        REF:'5a1d96911d6075d0dad216b81623fc2e89e5cadca7d74967caf4d397f3f01f34',
        PREVIOUS:'bd5ffb4dbcbccfdd828556f3c53bfdf75d30654403977ad8941911a798afffb2'}
METHODS = ('texture','outline','midpoint','median','small_motion')
GROUPS = ('uneven','return_439','return_464','return_end')


def plan():
    p = DATA/'phase4_uneven_transfer_v1'
    check(sha(p/'lock.json')==ORIGINAL and lock(p)==read(p/'lock.json') and
          sha(p/'predictions.json')==FORECAST and not (p/'scores.json').exists(),
          'changed first forecast')
    for group,pin in PINS.items():
        p = HOME/group
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==pin==sha(DATA/group/'summary.json') and s['scores']==sha(p/'scores.json')
              and s['lock']==sha(p/'lock.json') and read(p/'lock.json')['start']==sha(p/'start.json')
              and lock(DATA/group)==read(p/'lock.json'),'different archive')
    files = [Path(__file__),Path(eye.__file__),Path(old.__file__),ROOT/'scripts/vision/phase4_bilateral_warning.py']
    return dict(id=ID,sources=PINS,inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
                previous=ORIGINAL,forecast=FORECAST,change='v1 stopped before scoring at a slot lookup. '
                'Use the slot list from the existing comparison. Require identical predictions.',
                groups=list(GROUPS),methods=list(METHODS),authority=False,qualification=False,independent_trials=0,
                design='Post hoc after seeing the new measurements. Keep the original four 1.5 mm '
                'reference pairs for gains and exclude them from scoring. Keep both new frames and '
                'all later observations of the four former symmetric returns. Count both hands and '
                'retain duplicates. Compare texture, outline, midpoint and median including HD left '
                'if available, and extrapolation of the original small-motion texture curve. Compare '
                'finite metric estimates even near zero, without changing the optical motion gates. '
                'Evaluate the unpadded range of features against the measured TCP, and repeatability '
                'versus absolute error. A substitute would need lower aggregate MAE and no worse MAE '
                'or worst error in any subgroup, maximum error 0.12 mm. No fitting on the new set.')


def estimate(channels,gains,models):
    eye.measure(channels)
    left = channels['jaw_texture']['sides'][0]
    out = []
    for j in (0,1):
        raw = channels['wide_texture']['sides'][j]
        edge = channels['wide_outline']['sides'][j]
        check(old.number(raw) and old.number(edge),'missing wide evidence')
        a,b = raw*gains['wide_texture'][j],edge*gains['wide_outline'][j]
        values = [a,b]+([left] if j==0 and left is not None else [])
        out.append(dict(readings=dict(texture=a,outline=b,midpoint=(a+b)/2.,median=median(values),
            small_motion=old.project(raw,models['wide_texture'][j],'monotone')),
            bounds=[min(values),max(values)],features=len(values)))
    return out


def observations():
    cfg = read(HOME/NEW/'start.json')['calibration']
    models = read(HOME/PREVIOUS/'start.json')['models']
    archive = read(DATA/HISTORY/'predictions.json')[trial.ID]
    fresh = read(DATA/NEW/'predictions.json')
    train = [x['samples'][0] for x in archive.values()]
    check(eye.gains([x['channels'] for x in train])==cfg['gains'] and cfg['images']==[x['pair'] for x in train]
          and list(archive)==list(fresh),'changed gains')
    rows = []
    def save(group,n,index,ids,channels):
        check(len(set(ids))==len(ids)==5 and ids not in cfg['images'],'reused calibration')
        rows.append(dict(group=group,slot=n,index=index,images=ids,
                         sides=estimate(channels,cfg['gains'],models)))
    for n,d in fresh.items():
        check(d['status']=='read' and len(d['samples'])==2,'incomplete stationary pair')
        for i,x in enumerate(d['samples']):
            save('uneven',n,i,x['images'],x['channels'])
    for n,d in archive.items():
        for i,x in enumerate(d['samples'][1:],1):
            save(GROUPS[min(i,3)],n,i,x['pair'],x['channels'])
    return dict(rows=rows)


def predict(cfg):
    records = observations()
    check(cfg==plan(),'changed inputs')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',records)
    check(sha(OUT/'predictions.json')==FORECAST,'modified optical estimates')
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(records):
    fresh = read(HOME/NEW/'scores.json')
    ref = read(HOME/REF/'scores.json')
    for r in records['rows']:
        n,i = r['slot'],r['index']
        if r['group']=='uneven':
            row = fresh[n]
            check(row['verified'] and row['observation']['samples'][i]['images']==r['images'],'wrong view')
            r.update(tick=414+i,actual=row['actual_mm'])
        else:
            d = ref[n]['recovery']
            t = d['shots'][i]['tick']
            end = [e for e in d['events'] if e['end']<t][-2:]
            check(t==(414,439,464,483,484)[i] and [x['kind'] for x in end]==['psm1','psm3']
                  and all(x['readback'] and x['accepted'] and x['end']==min(t,483)-1 for x in end),
                  'unverified historical readback')
            r.update(tick=t,actual=[-e['net_mm'] for e in end])
    return records


def summarize(records):
    rows = records['rows']
    check(len({tuple(r['images']) for r in rows})==len(rows)==21 and
          [sum(x['group']==k for x in rows) for k in GROUPS]==[8,4,4,5],'wrong population')
    variations = []
    for name in SLOTS:
        a,b = [r for r in rows if r['slot']==name and r['group']=='uneven']
        check([a['tick'],b['tick']]==[414,415] and a['actual']==b['actual'] and
              a['images'][:3]==b['images'][:3],'missing repeat')
        variations.extend(abs(x['readings']['texture']-y['readings']['texture'])
                          for x,y in zip(a['sides'],b['sides'],strict=True))
    report = {}
    for group in (*GROUPS,'all'):
        pairs = [(x,y) for r in rows if group=='all' or r['group']==group
                 for x,y in zip(r['sides'],r['actual'],strict=True)]
        stats = {}
        for m in METHODS:
            errors = [abs(x['readings'][m]-v) for x,v in pairs]
            stats[m] = dict(mae_mm=sum(errors)/len(errors),max_mm=max(errors),outside=sum(y>.12 for y in errors))
        covered = sum(x['bounds'][0]<=y<=x['bounds'][1] for x,y in pairs)
        report[group] = dict(count=len(pairs),covered=covered,stats=stats)
    stats = report['all']['stats']
    better = [m for m in METHODS if stats[m]['mae_mm']<stats['texture']['mae_mm'] and
              stats[m]['max_mm']<=.12 and all(r['stats'][m][k]<=r['stats']['texture'][k]
              for r in report.values() for k in ('mae_mm','max_mm'))]
    return dict(groups=report,repeat_max_mm=max(variations),substitutes=better,
                authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists() and observations()==read(OUT/'predictions.json'),
          'changed estimates')
    records = grade(read(OUT/'predictions.json'))
    report = summarize(records)
    check(cfg==plan() and read(OUT/'lock.json')==lock(OUT),'changed sources')
    emit(OUT/'scores.json',records)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(cfg,sys.argv[2])
