"""Fixed photometric footprint screen on four old unmarked P1 trajectories. No control."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import phase4_wide_roll as roll
from phase4_wide_roll import station,ROOT,PRIOR,require,sha,load,emit,pf,CUT
import phase4_coaxial as optics

WIDTHS = (0.,*optics.WIDTHS)
MODE = 'native_independent'
BASE = ROOT/'validation/task/phase4_wide_roll_v1'
WITNESS = 'fc2f59d555b9e3a7232add4c05959bfb6eb18d54976775323955c6211f239082'


def views(root,name,rec):
    folder = root/name
    result = load(folder/'result.json')
    require(sha(folder/'result.json') == rec['result_sha256']
            and result['run_sha256'] == sha(folder/'run.json'),'changed trajectory')
    frames = load(folder/'run.json')['captures']
    sequence = []
    for i,row in enumerate(rec['views']):
        key = row['key']
        shot = frames[key]
        primary = row['views'][0]
        optics.aligned(primary,row['stamp'],shot)
        require(key == f'{2*i+1:03d}_review' and sha(folder/(key+'.npz')) == shot['sha256'],
                'mispaired detail image')
        sequence.append(dict(key=key,narrow=shot['sha256'],wide=primary['sha256'],stamp=row['stamp']))
    require(len(sequence) == 5 and all(x['stamp'] < y['stamp'] for x,y in zip(sequence,sequence[1:])),
            'missing or repeated pair')
    return sequence


def registration(root):
    parent = roll.registration(root)
    require(sha(BASE/'summary.json') == WITNESS and load(BASE/'summary.json')['lock'] == sha(BASE/'lock.json')
            and load(BASE/'lock.json')['registration'] == sha(BASE/'registration.json')
            and parent == load(BASE/'registration.json'),'different original optics')
    reg = load(PRIOR)
    files = (Path(__file__),Path(optics.__file__),Path(roll.__file__),BASE/'summary.json',
             BASE/'lock.json',BASE/'registration.json')
    return dict(station=roll.PIN,mode=MODE,widths=WIDTHS,ranges=roll.RANGES,
                pairs={n:views(root,n,r) for n,r in reg['ledger'].items()},
                sources=dict(parent['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}),
                scope='Known P1 station 0, true paired unmarked apertures at a common instant and pose. '
                'No evaluation or training data, fitting, new mechanics, motion or qualification. '
                'Only RGB inside the inner 320 x 240 measured wide rays changes. One precomputed separable '
                'box response per setting over 20 degree measured colour pixels. Width in wide pixel units. '
                'Zero width means the original wide RGB. Use all four trajectories at all widths. '
                'Native wide noisy depth and validity are unchanged in the main comparison. In a separate '
                'diagnostic only apply the prior fixed 150 mm global range, no selective edits or depth fusion. '
                'First-shot READ reset per trajectory. No retry or alternative reference. Optical latency '
                'includes RGB integration and optional global range, excludes loading, rendering and archiving.',
                criterion=parent['criterion']+' Keep both ranges separate. Only full range is primary. '
                'Checker must reproduce all original zero-width action and accuracy counts. '
                'Compare the native and integrated colour only, never replace or combine authorizations.')


def inputs(root,reg):
    ledger = load(PRIOR)['ledger']
    for name,pairs in reg['pairs'].items():
        data = station.packets(root/name/'station',ledger[name]['views'],0,MODE)
        frames = []
        for (meta,im,z),pair in zip(data,pairs,strict=True):
            path = root/name/(pair['key']+'.npz')
            require(sha(path) == pair['narrow'] and meta['sha256'] == pair['wide'],'changed pair')
            with np.load(path,allow_pickle=False) as f:
                require(set(f.files) == {'rgb','depth','valid'},'unexpected optical fields')
                narrow = f['rgb']
            for a in (im,z,narrow):
                a.flags.writeable = False
            frames.append((meta,im,z,narrow))
        yield name,frames


def optical(frame,response,far):
    meta,im,z,narrow = frame
    start = perf_counter_ns()
    require(far in roll.RANGES and meta['K'][3] == .3 and z.shape == optics.WIDE
            and z.dtype == np.float32,'unregistered camera')
    rgb = im if response is None else response.integrate(im,narrow)
    depth = z if far == .3 else np.where(z>far,np.float32(0),z)
    packet = (dict(meta,K=[*meta['K'][:3],far]),rgb,depth)
    return packet,(perf_counter_ns()-start)*1.e-6


def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()


def label(width,far):
    return f'w{round(width*100):03d}_range{round(far*1000)}.json'


def assess(out,probes):
    lock = load(out/'lock.json')
    reg = load(out/'registration.json')
    require(sha(out/'registration.json') == lock['registration']
            and list(lock['files']) == [label(w,f) for w in WIDTHS for f in roll.RANGES],'incomplete grid')
    scores = {}
    depths,colors = {},{}
    for width in WIDTHS:
        for far in roll.RANGES:
            key = label(width,far)
            require(sha(out/key) == lock['files'][key],'changed optical output')
            rows = load(out/key)
            require(list(rows) == list(reg['pairs']),'wrong trajectories')
            for name,seq in rows.items():
                for j,(r,pair) in enumerate(zip(seq,reg['pairs'][name],strict=True)):
                    require(r['sha'] == pair['wide'] and r['narrow'] == pair['narrow']
                            and r['reply']['tick'] == j+1 and r['reply']['state'] == 'READ'
                            and depths.setdefault((name,j,far),r['depth']) == r['depth']
                            and colors.setdefault((name,j,width),r['color']) == r['color'],
                            'misaligned input or modified depth')
            scores[key] = roll.score(rows,probes)
            scores[key]['max_ms'] = max(r['elapsed_ms']+r['remap_ms'] for seq in rows.values() for r in seq)
            if width == 0:
                old = load(BASE/'summary.json')['scores'][f'0_{MODE}_{round(1000*far)}.json']
                require(all(scores[key][k] == old[k] for k in
                            ('refs','below','accurate','clean','partial','refusals')),'failed baseline')
    return dict(lock=sha(out/'lock.json'),scores=scores,passed=[k for k,v in scores.items() if v['passed']],
                primary=[k for k,v in scores.items() if v['passed'] and k.endswith('range300.json')],
                new_families=0,motion_authority=False,online=False)


def run(root,out):
    reg = registration(root)
    out.mkdir(exist_ok=False)
    emit(out/'registration.json',reg)
    bound = dict(inputs(root,reg))
    files = {}
    with pf.run.__globals__['channel']() as pipe:
        for width in WIDTHS:
            response = optics.Response.build(width) if width else None
            for far in roll.RANGES:
                rows = {}
                for name,frames in bound.items():
                    packets,times = zip(*(optical(frame,response,far) for frame in frames),strict=True)
                    seq = pf.old.pair(pipe,packets,CUT)
                    for row,ms,(_,im,z),pair in zip(seq,times,packets,reg['pairs'][name],strict=True):
                        row.update(remap_ms=ms,color=digest(im),depth=digest(z),narrow=pair['narrow'])
                    rows[name] = seq
                path = out/label(width,far)
                emit(path,rows)
                files[path.name] = sha(path)
            print('sealed width',width,flush=True)
    require(reg == registration(root),'changed registration')
    emit(out/'lock.json',dict(registration=sha(out/'registration.json'),files=files))
    summary = assess(out,load(root/'registration.json')['probes'])
    emit(out/'summary.json',summary)
    print(sha(out/'summary.json'),summary['primary'],summary['passed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    if args.check:
        print('verified',len(registration(args.root)['pairs']))
    else:
        run(args.root,args.out)
