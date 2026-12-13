"""Run a bounded rehearsal or the four-bite marked bilateral task."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_phase3_five_rows_v2 as earlier
from run_phase3_five_rows_v2 import ROOT, align, base, check, five, live, optics, pilot, preview, wall

STOP = 'fourth closure inhibited'


def registration(path):
    batch, refs = earlier.registration()
    spec = base.load(path)
    count = spec['closures']
    check(count in (2, 3, 4) and list(spec['screens']) == ['3', '5', '7'][:count-1]
          and spec['modes'] in (['fixed'], ['fixed', 'feedback']), 'unsupported schedule')
    settings = {}
    files = [path.resolve(), Path(__file__)]
    for prefix, ref in spec['screens'].items():
        link = ROOT/ref['summary']
        result = base.load(optics.verify(link, ref['sha256']))
        source = link.with_name('registration.json')
        reg = base.load(optics.verify(source, result['registration_sha256']))
        files.extend([link, source])
        for k, pin in reg['sources'].items():
            optics.verify(ROOT/k, pin)
        check(reg['plan']['prefix'] == int(prefix) and result['passing']
              and result['selected'] == result['passing'][0]
              and [c['name'] for c in result['cases']] == list(batch['cases']), 'no common optical plan')
        for row in result['cases']:
            chosen = next(c for c in row['candidates'] if [c['angle_deg'], c['fraction']] == result['selected'])
            check(chosen['exact'] and chosen['alignment']['admissible'], 'unsupported development choice')
            if prefix == '3':
                batch['second_targets'][row['name']] = chosen['q']
        settings[prefix] = result['selected']
    batch.update(stage=spec['id'], series=spec, settings=settings, selected=settings['3'],
                 series_sources={p.relative_to(ROOT).as_posix(): base.sha256(p) for p in files})
    return batch, refs


class World(earlier.World):
    def corrected(self):
        return 0 < self.io.closures < self.io.study['closures']

    def propose(self, frame, limits, prefix, amount):
        allowed = self.io.report['clearances'][-1]['allowed_m']
        bounded = align.amount_from_frame(frame, self.model, prefix, allowed)
        check(abs(amount-bounded) < 1e-12 and prefix == 2*self.io.closures+1,
              'unbound optical displacement')
        return align.plan(frame, self.model, limits, prefix, bounded, *self.io.settings[str(prefix)])


class Port(five.Port):
    def cut(self):
        if self.closures < 2:
            return super().cut()
        check(self.closures < self.study['closures'], five.STOP if self.closures == 2 else STOP)
        data, key = self.report, self.optics.phase
        m = data['captures'][key]
        check(self.safe() and not self.closed() and not m['closed'] and key in data['open_guards']
              and m['work_prefix'] == 2*self.closures+1 and m['tick'] == self.optics.tick
              and m['moves'] == len(data['moves']) and data['moves'][-1]['accepted']
              and np.allclose(self.q(), data['moves'][-1]['q'], atol=1e-6, rtol=0), 'unbound open exposure')
        return preview.BasePort.cut(self)

    def log_receipt(self, prior, val, n):
        if self.closures <= 2:
            return super().log_receipt(prior, val, n)
        preview.BasePort.log_receipt(self, prior, val, n)
        expected = 2*self.closures+1
        check(self.closures <= self.study['closures'] and not self.alt and self.closed() and self.stationary()
              and (prior, val, n) == (expected-2, 'TARGET' if expected == 9 else 'BELOW', expected),
              'continuous optical review refused')


def worker(port, jobs):
    batch, refs = registration(jobs[0][0].protocol)
    path = jobs[0][0].out.parent/'registration.json'
    mode = base.load(path)['mode']
    check(mode in batch['series']['modes'] and base.sha256(path) == optics.digest(dict(batch, mode=mode)),
          'changed registration')
    class RegisteredPort(Port):
        study, settings = batch['series'], batch['settings']
    with patch.object(five, 'evaluate', wall.evaluate), preview.install(
            batch, refs, RegisteredPort, World, five.receipt):
        return live.third.worker(port, jobs)


def main():
    p = pilot.parser()
    p.add_argument('--protocol', type=Path, required=True)
    args = p.parse_args()
    batch, _ = registration(args.protocol)
    root = args.out
    modes = batch['series']['modes']
    if len(modes) > 1:
        root.mkdir(parents=True, exist_ok=False)
        base.write(root/'registration.json', batch)
    for mode in modes:
        args.out = root/mode if len(modes) > 1 else root
        pilot.collect(args, dict(batch, mode=mode), worker)


if __name__ == '__main__':
    main()
