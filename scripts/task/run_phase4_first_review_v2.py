"""Guard the original optical setup and the current intact or fractured display separately."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_phase4_first_review as parent
from run_phase4_first_review import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,registry,pilot,
    bind,sensor,lens,first,sync,KINDS,at,camera,receipt,gate,entry,inspect,session,original,bite,
    arrival,optical,script,post_receipt,single_session,review,World,Reader,MODE)
import phase4_first_review_surface as grade

ID = 'phase4_first_review_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '39960c0434861baddbcac3ff2861c11a38635c5fb2f217898068e357bb50c250'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
REPORT = OUT/'audit'
LUA = OUT/'combined.lua'


def registration():
    cfg = read(SPEC)
    batch = parent.registration()
    base = HOME/parent.ID
    report = read(base/'audit/summary.json')
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['seed_base']==4149970
          and batch==read(base/'registration.json') and cfg['prior_stops']==sha(base/'audit/summary.json')
          and report['physical']==sha(base/'lock.json') and report['lock']==sha(base/'audit/lock.json')
          and report['scores']==sha(base/'audit/scores.json') and not report['passed']
          and report['second_pairs']==report['retraced']==0
          and all(cfg[k]==v for k,v in batch['binding'].items() if k not in ('id','seed_base')),
          'changed protocol or prior stops')
    files = [SPEC,Path(__file__),Path(grade.__file__),ROOT/'src/tissue/bilateral_cut_rim_v1.lua',
             ROOT/'src/tissue/tissue.lua',ROOT/'src/tissue/bilateral_contact_v1.lua']
    for key in ('registration','lock','audit/start','audit/lock','audit/scores','audit/summary'):
        item = base/(key+'.json')
        check(sha(item)==sha(parent.OUT/item.relative_to(base)),'changed archived refusal')
        files.append(item)
    seeds,spans,_,_ = registry.inventory()
    span = cfg['seed_base'],cfg['seed_base']+len(SLOTS)
    check(spans.count(span)==1 and seeds.intersection(range(*span))=={span[0]}
          and all(b<=span[0] or a>=span[1] for a,b in spans if (a,b)!=span),'overlapping noise')
    batch['acquisition_sources'].update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    batch.update(stage=ID,binding=cfg,closed_stage=dict(batch['closed_stage'],id=ID,seed_base=span[0]))
    return batch


class Trial(parent.Trial):
    def close_once(self):
        # Retain both real readings. The first is used through closure and for the audit.
        # All inherited checks after closure compare against the observed stationary cut mesh.
        before = self.r['plain']
        try:
            super().close_once()
        finally:
            self.r['plain'] = before

    def return_closed(self):
        check(self.w.bitten and self.port.closures==1 and self.port.closed() and self.port.safe()
              and self.data['bite']['issued'] and self.data['bite']['steps']==len(self.raw)==203
              and 'post_plain' not in self.r,'missing unique post-closure snapshot')
        actual = self.w.audit_plain()
        grade.static(self.r['plain'],actual)
        self.r['post_plain'] = actual
        self.r['plain'] = actual
        super().return_closed()


def worker(port,jobs):
    with patch.multiple(parent,Trial=Trial,OUT=OUT,LUA=LUA):
        return parent.worker(port,jobs)


def seal():
    with patch.multiple(parent,OUT=OUT,LUA=LUA):
        return parent.seal()


if __name__=='__main__':
    parser = pilot.parser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    args = parser.parse_args()
    check(args.workers==1 and args.out.resolve()==OUT and args.stage_dir.resolve()==STAGE,'wrong batch')
    exp = sys.modules[__name__]
    if args.predict:
        grade.predict(exp,args.predict)
    elif args.score:
        grade.score(exp,args.score)
    else:
        check(not OUT.exists() and not STAGE.exists() and shutil.disk_usage(DATA).free>5<<30,'fresh F directories')
        batch = registration()
        if args.check:
            print('verified',ID,len(batch['acquisition_sources']),flush=True)
        else:
            pilot.collect(args,batch,worker)
            check(read(OUT/'registration.json')==registration(),'changed setup')
            emit(OUT/'lock.json',seal())
            print('seal',sha(OUT/'lock.json'),flush=True)
