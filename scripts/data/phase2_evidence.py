"""Pack original marked runs once per byte stream or restore a single registered panel."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT/'config/data/phase2_evidence_v1.json'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(ok, why):
    if not ok:
        raise ValueError(why)


def panel(folder):
    reg = read(folder/'registration.json')
    name = reg['plan']['id']
    require(re.fullmatch('phase2_[a-z0-9_]+', name), 'unexpected study name')
    summary = read(ROOT/'validation/task'/name/'summary.json')
    require(summary['id'] == name and sha(folder/'registration.json') == summary['batch_sha256'],
            'registration differs from registered inputs')
    runs = {r['name']: r['run_sha256'] for r in summary['cases']}
    require(read(folder/'outcomes.json') == runs and set(runs) == set(reg['plan']['cases']), 'different cases')
    members = {'registration.json': summary['batch_sha256'], 'outcomes.json': sha(folder/'outcomes.json')}
    for slot, pin in runs.items():
        require(re.fullmatch('[a-z0-9_]+', slot), 'unexpected slot name')
        raw = folder/slot/'run.json'
        require(sha(raw) == pin, 'mismatched run')
        record = read(raw)
        members[slot+'/run.json'] = pin
        for k in ('uncut', 'final'):
            members[f'{slot}/{k}.json'] = record[k+'_sha256']
        for k in ('captures', 'scoring_sidecars', 'review_sidecars'):
            for frame, item in record[k].items():
                require(re.fullmatch('[0-9]{3}_(work|review)', frame), 'unexpected frame')
                path = ('scoring/' if k != 'captures' else '')+frame+'.npz'
                require(item['file'] == path, 'unexpected sidecar path')
                members[slot+'/'+path] = item['sha256']
    return name, members


def pack(folders, archive, index):
    panels, blobs = {}, {}
    for folder in folders:
        name, members = panel(folder)
        require(name not in panels, 'repeated panel')
        panels[name] = members
        for item, pin in members.items():
            src = folder/item
            require(sha(src) == pin and not src.is_symlink(), 'file differs from receipt')
            if src.suffix == '.json':
                require(not re.search(r'[A-Za-z]:[/\\]|[/\\]Users[/\\]', src.read_text(encoding='utf8')),
                        'unexpected local path in public record')
            blobs.setdefault(pin, src)
    with zipfile.ZipFile(archive, 'x') as out:
        for key, src in sorted(blobs.items()):
            data = src.read_bytes()
            require(hashlib.sha256(data).hexdigest() == key, 'file changed during packing')
            info = zipfile.ZipInfo(key)
            info.compress_type = zipfile.ZIP_DEFLATED if src.suffix == '.json' else zipfile.ZIP_STORED
            out.writestr(info, data)
    result = dict(archive_sha256=sha(archive), unique_streams=len(blobs), panels=panels)
    with index.open('x', encoding='utf-8', newline='\n') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    return result


def restore(archive, study, destination, index=INDEX):
    spec = read(index)
    require(sha(archive) == spec['archive_sha256'], 'wrong archive')
    require(study in spec['panels'], 'unregistered study')
    files = spec['panels'][study]
    for name, pin in files.items():
        require(re.fullmatch(r'(?:[a-z0-9_]+/){0,2}[a-z0-9_]+\.(?:json|npz)', name)
                and re.fullmatch('[a-f0-9]{64}', pin), 'unsafe index')
    with zipfile.ZipFile(archive) as bundle:
        keys = {pin for panel_files in spec['panels'].values() for pin in panel_files.values()}
        require(len(bundle.infolist()) == len(keys) == spec['unique_streams'] and
                keys == set(bundle.namelist()), 'unexpected archive members')
        destination.mkdir(parents=True, exist_ok=False)
        for name, pin in files.items():
            target = destination/name
            target.parent.mkdir(parents=True, exist_ok=True)
            require(target.resolve().is_relative_to(destination.resolve()), 'outside output directory')
            data = bundle.read(pin)
            require(hashlib.sha256(data).hexdigest() == pin, 'payload mismatch')
            with target.open('xb') as output:
                output.write(data)
    return len(files)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('pack')
    create.add_argument('archive', type=Path)
    create.add_argument('folders', type=Path, nargs='+')
    create.add_argument('--index', type=Path, required=True)
    extract = commands.add_parser('restore')
    extract.add_argument('archive', type=Path)
    extract.add_argument('study')
    extract.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'pack':
        print('Unique streams', pack(args.folders, args.archive, args.index)['unique_streams'])
    else:
        print('Restored files', restore(args.archive, args.study, args.out))
