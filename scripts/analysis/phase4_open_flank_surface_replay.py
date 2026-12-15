"""Replay all open exposures with broader depth support and the unchanged scorer."""
import argparse
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import phase4_open_flank_surface_fit as fit
from phase4_open_flank_surface_fit import HOME, ROOT, read, sha, require, trial, recovery
from phase4_open_surface_replay import write, prior, archive, pilot, FRAMES, legacy
import phase4_open_flank_surface_channel as camera

ORIGINAL = trial.registration


def sources():
    camera.calibration()
    require(read(HOME/'start.json')==fit.registration()
            and sha(HOME/'start.json')==read(HOME/'fit.json')['start'],'changed intercept')
    files = [Path(__file__),Path(camera.__file__),HOME/'fit.json',HOME/'start.json',
             Path(trial.__file__),Path(recovery.__file__)]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def registration(base,views):
    start,groups = ORIGINAL(base,views)
    require(start==read(fit.FAILED/'start.json'),'changed inputs')
    return dict(previous=start,sources=sources(),fit=camera.PIN),groups


def pilots(root,families,reader):
    bg = pilot.data.dictionary(root/'dictionary')
    results = {}
    for family,row in families.items():
        folder = root/'pilot'/family
        doc = read(folder/'acquired.json')
        require(sha(folder/'camera.zip')==doc['camera'],'changed camera')
        with ZipFile(folder/'camera.zip') as z:
            for slot,job in row['jobs'].items():
                reader.reset()
                seq = pilot.data.Sequence(bg,job['seed'])
                def fetch(key):
                    path = slot+'/'+key
                    return z.read(path),doc['frames'][path]
                frames = recovery.shutters(seq,fetch)
                calls = {k:prior.exposure(reader,image,pin) for k,image,pin in frames}
                require(list(calls)==FRAMES,'incomplete historical slot')
                results[family+'/'+slot] = calls
    return results


def predict(base,views,out):
    start,groups = registration(base,views)
    out.mkdir(exist_ok=False)
    write(out/'start.json',start)
    history = read(archive.PROOF/'predictions.json')
    files = {}
    with camera.channel(*archive.constants()) as reader:
        for name in trial.NAMES:
            if name==prior.off:
                results = {}
                for slot,refs in history.items():
                    reader.reset()
                    calls = results[slot] = {}
                    for key in FRAMES:
                        path = views/slot/(key+'.npz')
                        pin = refs[key]['sha256']
                        require(sha(path)==pin,'unbound view')
                        calls[key] = prior.exposure(reader,legacy.sensor(path),pin)
            else:
                results = pilots(base/name,groups[name],reader)
            dest = out/(name+'.json')
            write(dest,results)
            files[name] = sha(dest)
            print('sealed',name,flush=True)
    write(out/'lock.json',dict(start=sha(out/'start.json'),files=files))
    print('lock',sha(out/'lock.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    for key in ('base','views','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    if args.action=='predict':
        predict(args.base,args.views,args.out)
    else:
        with patch.object(trial,'registration',registration):
            trial.score(args.base,args.views,args.out,args.pin)
