"""Continue from the sealed off-axis file after the first pilot failed before inference."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import phase4_open_surface_replay as trial
from phase4_open_surface_replay import ROOT, read, write, sha, require, pilot, prior, camera, archive, FRAMES

INITIAL = {'start.json':'e06acecc00bf35b322ba502a76dc46612f8741510ebe15aaa6d5118b6939c65b',
           'off_axis.json':'f08393fd73af473738d4371b5722599346d2af342b47e293a222c4c8b022a2c7'}


def correction():
    files = [Path(__file__),Path(trial.__file__),Path(pilot.data.__file__)]
    return dict(initial=INITIAL,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                interruption='First pilot 002_work failed archive validation before reaching optical reader.',
                repair='Reconstruct 000_work for the WORK delta chain. Never pass it to the open reader. '
                       'Retain all sealed off-axis calls. Same source images, camera, scoring and thresholds.')


def shutters(seq,fetch):
    for key in pilot.data.SHOTS:
        if key not in pilot.FRAMES:
            seq.step(key)
            continue
        raw,pin = fetch(key)
        image = seq.decode(raw,key,pin)
        if key[:-4] in FRAMES:
            yield key[:-4],image,pin


def resume(base,views,out):
    start,groups = trial.registration(base,views)
    require({x.name for x in out.iterdir()}==set(INITIAL) and read(out/'start.json')==start
            and all(sha(out/k)==v for k,v in INITIAL.items()),'not the archived interruption')
    write(out/'recovery.json',correction())
    files = {prior.off:INITIAL['off_axis.json']}
    with camera.channel(*archive.constants()) as reader:
        for name,families in groups.items():
            bg = pilot.data.dictionary(base/name/'dictionary')
            results = {}
            for family,row in families.items():
                folder = base/name/'pilot'/family
                doc = read(folder/'acquired.json')
                require(sha(folder/'camera.zip')==doc['camera'],'camera changed')
                with ZipFile(folder/'camera.zip') as z:
                    for slot,job in row['jobs'].items():
                        reader.reset()
                        seq = pilot.data.Sequence(bg,job['seed'])
                        def fetch(key):
                            path = slot+'/'+key
                            return z.read(path),doc['frames'][path]
                        calls = results[family+'/'+slot] = {}
                        for key,image,pin in shutters(seq,fetch):
                            calls[key] = prior.exposure(reader,image,pin)
                        require(list(calls)==FRAMES,'missing open frame')
            dest = out/(name+'.json')
            write(dest,results)
            files[name] = sha(dest)
            print('sealed',name,flush=True)
    require(all(sha(out/k)==v for k,v in INITIAL.items()),'changed prior file')
    write(out/'lock.json',dict(start=INITIAL['start.json'],files=files,recovery=sha(out/'recovery.json')))
    print('lock',sha(out/'lock.json'),flush=True)


def score(base,views,out,pin):
    lock = read(out/'lock.json')
    require(sha(out/'lock.json')==pin and lock['recovery']==sha(out/'recovery.json')
            and read(out/'recovery.json')==correction() and all(sha(out/k)==v for k,v in INITIAL.items()),
            'changed recovery')
    trial.score(base,views,out,pin)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('resume','score'))
    for key in ('base','views','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    if args.action=='resume':
        resume(args.base,args.views,args.out)
    else:
        score(args.base,args.views,args.out,args.pin)
