"""Reversible storage for the closed, first narrow development evaluation. No removal."""
import argparse
from pathlib import Path
import shutil

import phase4_training_archive as storage
from phase4_training_archive import check,hashed,read,save,version,safe,delta,process,decode,encode,SLOTS

ROOT = Path(__file__).resolve().parents[2]
STUDY = 'phase4_narrow_evaluation_v4'
PUBLIC = ROOT/'validation/task'/STUDY
SUMMARY = '815ec984645ba2a057924598b73f4d118141edd39e81be34cbb4da74b8076204'
FINISH = '4f47025cc6820d8b69ac7794b4e7c22506fa8a044232a5b56913a678519e5ebe'
FORMAT = 'phase4_narrow_v4_evaluation_delta_1'
FAMILIES = [f'family_{i:03d}' for i in range(100,132)]


def index(study):
    check(study.name == STUDY,'wrong evaluation')
    summary = read(PUBLIC/'summary.json',SUMMARY)
    finish = read(study/'finish.json',FINISH)
    start = read(study/'start.json',finish['start'])
    lock = read(study/'analysis/pred/lock.json',summary['predictions'])
    audit = read(study/'analysis/audit/audit.json',summary['scoring'])
    check(summary['passed'] and not summary['qualification'] and not summary['online']
          and audit['lock'] == summary['predictions'] and lock['complete'] and audit['physical_coverage']
          and summary['schedule'] == start['schedule'] == audit['schedule'] == hashed(PUBLIC/'schedule.json')
          and list(lock['files']) == list(audit['files']) == FAMILIES,'unsealed evaluation')
    previous = summary['schedule']
    rows = {}
    for name in FAMILIES:
        group = safe(study,'evaluation/'+name)
        grade = read(study/'analysis/audit'/(name+'.json'),audit['files'][name])
        pred = read(study/'analysis/pred'/(name+'.json'),lock['files'][name])
        record = read(group/'acquired.json',grade['acquired'])
        check(record['complete'] and record['previous'] == previous and
              record['split'] == grade['split'] == 'evaluation' and record['family'] == int(name[-3:])
              and record['schedule'] == grade['schedule'] == summary['schedule']
              and grade['predictions'] == lock['files'][name] and list(pred) == SLOTS,'broken chain')
        previous = grade['acquired']
        reg = read(group/'registration.json',record['files']['registration.json'])
        check(reg['split'] == 'evaluation' and list(reg['probes']) == SLOTS,'wrong slot')
        for slot,entry in zip(SLOTS,grade['episodes'],strict=True):
            pin = record['files'][slot+'/run.json']
            check(entry['name'] == slot and pin == entry['run_sha256'],'unbound episode')
            run = read(safe(group,slot+'/run.json'),pin)
            files = {}
            for shot in delta.SHOTS:
                key = shot[:-4]
                path = safe(group,slot+'/'+shot)
                h = run['captures'][key]['sha256']
                check(pred[slot][key]['sha256'] == h and path.is_file(),'unbound exposure')
                files[shot] = dict(original=h,size=path.stat().st_size)
            rows[name+'/'+slot] = dict(seed=reg['probes'][slot]['seed'],files=files)
    check(previous == finish['chain'] == summary['acquisition'] and len(rows) == 256,'broken finish')
    return rows


def plan():
    return dict(format=FORMAT,receipt=SUMMARY,finish=FINISH,sources=dict(storage.sources(),
                **{Path(__file__).name:hashed(Path(__file__))}),dictionary=delta.DICTIONARY,runtime=version())


def pack(args):
    study = args.study.resolve(strict=True)
    archive = args.archive.resolve()
    refs = args.dictionary.resolve(strict=True)
    check(archive.drive.upper() == study.drive.upper() == 'F:' and not archive.is_relative_to(study)
          and not archive.is_relative_to(refs) and shutil.disk_usage(archive.parent).free > 17*2**30,
          'need separate F drive archive with working space')
    rows = index(study)
    archive.mkdir(exist_ok=False)
    (archive/'episodes').mkdir()
    (archive/'dictionary').mkdir()
    protocol = plan()
    for folder,target,items in ((Path(__file__).parent,archive,protocol['sources']),
                                (refs,archive/'dictionary',delta.DICTIONARY)):
        for name,h in items.items():
            shutil.copyfile(folder/name,target/name)
            check(hashed(target/name) == h,'unverified dependency')
    pin = save(archive/'plan.json',protocol)
    bg = delta.dictionary(archive/'dictionary')
    def one(key,row):
        check(shutil.disk_usage(archive).free >= 13*2**30,'reserve reached')
        return encode(study/'evaluation',archive,bg,key,row)
    episodes = process(rows,args.workers,one)
    doc = dict(plan=pin,original_bytes=sum(v['size'] for r in rows.values() for v in r['files'].values()),
               packed_bytes=sum(r['size'] for r in episodes.values()),episodes=episodes)
    print('manifest',save(archive/'manifest.json',doc),doc['original_bytes'],doc['packed_bytes'],flush=True)


def checked(archive,pin):
    doc = read(archive/'manifest.json',pin)
    protocol = read(archive/'plan.json',doc['plan'])
    check(protocol == plan() and all(hashed(archive/k) == h for k,h in protocol['sources'].items()),
          'runtime or decoder mismatch')
    rows = doc['episodes']
    check(list(rows) == [g+'/'+s for g in FAMILIES for s in SLOTS]
          and all(list(row['files']) == delta.SHOTS for row in rows.values())
          and doc['original_bytes'] == sum(v['size'] for r in rows.values() for v in r['files'].values())
          and doc['packed_bytes'] == sum(r['size'] for r in rows.values()),'unexpected inventory')
    return doc


def unpack(args):
    archive = args.archive.resolve(strict=True)
    doc = checked(archive,args.pin)
    rows = doc['episodes']
    bg = delta.dictionary(archive/'dictionary')
    source = dest = None
    if args.action == 'verify':
        study = args.study.resolve(strict=True)
        original = index(study)
        check(list(rows) == list(original) and all(r['seed'] == original[k]['seed'] and
              all(dict(size=t['size'],original=t['original']) == original[k]['files'][f]
                  for f,t in r['files'].items()) for k,r in rows.items()),'input change')
        source = study/'evaluation'
    else:
        dest = args.dest.resolve()
        check(not dest.is_relative_to(archive) and not archive.is_relative_to(dest),'overlapping restore')
        if args.episode:
            rows = {args.episode:rows[args.episode]}
        dest.mkdir(parents=True,exist_ok=True)
    results = process(rows,args.workers,lambda k,r:decode(archive,bg,k,r,source,dest))
    if source:
        proof = dict(manifest=args.pin,receipt=SUMMARY,episodes=len(rows),frames=len(rows)*10,
                     original_bytes=doc['original_bytes'],packed_bytes=doc['packed_bytes'],exact_npz_bytes=True)
        print('verified',save(archive/'verified.json',proof),flush=True)
    else:
        print('restored',sum(results.values()),'checked',10*len(rows),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action',required=True)
    for action in ('pack','verify','restore'):
        p = commands.add_parser(action)
        p.add_argument('--archive',type=Path,required=True)
        p.add_argument('--workers',type=int,default=2)
        if action != 'restore':
            p.add_argument('--study',type=Path,required=True)
        if action != 'pack':
            p.add_argument('--pin',required=True)
        if action == 'pack':
            p.add_argument('--dictionary',type=Path,required=True)
        if action == 'restore':
            p.add_argument('--dest',type=Path,required=True)
            p.add_argument('--episode')
    args = parser.parse_args()
    (pack if args.action == 'pack' else unpack)(args)
