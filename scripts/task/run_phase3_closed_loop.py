"""Opt-in four-bite trial with a primary visual permit for the closed return."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_phase3_controlled as control
from run_phase3_controlled import ROOT, base, check, optics, series
import phase3_terminal_reserve as terminal

parent = control.registration


def registration(path):
    batch, refs = parent(path)
    spec = batch['series']
    link = ROOT/spec['screens']['7']['summary']
    result = base.load(link)
    plan = base.load(link.with_name('registration.json'))['plan']
    prior = ROOT/plan['prior']
    evidence = base.load(optics.verify(prior, plan['prior_sha256']))
    check(spec['closures'] == 4 and base.sha256(Path(terminal.__file__)) == plan['planner_sha256']
          and evidence['confirmed'] == 4 and all(r['matched'] and r['triggers'] for r in evidence['pairs'])
          and all(c['progress'] == [0, 3, 5, 7] and c['gates']['optical_limit']
                  and c['gates']['optical_feedback'] for c in evidence['cases']), 'unverified rehearsals')
    check([r['name'] for r in result['feedback']] == list(batch['cases']), 'missing feedback input')
    for row in result['feedback']:
        item = next(c for c in row['candidates'] if [c['angle_deg'], c['fraction']] == result['selected'])
        check(item['exact'] and item['alignment']['admissible'], 'failed feedback reserve')
    for p in (Path(__file__), Path(terminal.__file__), prior):
        batch['series_sources'][p.relative_to(ROOT).as_posix()] = base.sha256(p)
    return batch, refs


def fresh(data, key):
    if not data['trace'] or key not in data['captures'] or list(data['captures'])[-1] != key:
        return False
    meta, last, log = data['captures'][key], data['trace'][-1], data['receipts']
    earlier = [entry for name, entry in log.items() if name != key]
    return bool(key.endswith('_review') and meta['closed'] and not meta['alternate'] and not meta['shutter']
                and meta['sigma'] == 0 and meta['ecm'] == [0., 4.5, .088] and meta['fov_deg'] == 20
                and meta['closures'] == last['bites'] == 4 and last['state'] == 'READ' and last['prefix'] == 7
                and last['tick']+1 == meta['tick'] == len(data['captures'])
                and meta['moves'] == len(data['moves']) and data['moves'][-1]['closed']
                and all(m['accepted'] for m in data['moves'])
                and all(np.allclose(q, data['entrance_q'], atol=1e-6, rtol=0)
                        for q in [meta['q'], data['moves'][-1]['q']])
                and [(r['verdict'], r['prefix'], r['alternate']) for r in earlier]
                == [('UNCUT', 0, False), ('BELOW', 3, False), ('BELOW', 5, False), ('BELOW', 7, False)])


class Port(series.Port):
    def log_receipt(self, prior, val, n):
        if self.closures == 4:
            key = self.optics.phase
            check(fresh(self.report, key) and self.optics.tick == self.report['captures'][key]['tick'],
                  'missing primary return')
        super().log_receipt(prior, val, n)
        if self.closures == 4:
            self.report['permit_sha256'] = self.report['captures'][key]['sha256']

    def move(self, q):
        if np.allclose(q, self.ready_q, atol=1e-6, rtol=0):
            key = self.optics.phase
            check(self.closures == 4 and self.closed() and fresh(self.report, key)
                  and self.report.get('permit_sha256') == self.report['captures'][key]['sha256'],
                  'missing final primary permit')
        return super().move(q)


def worker(port, jobs):
    with patch.object(series, 'Port', Port), patch.object(control, 'registration', registration), \
            patch.object(terminal.align, 'plan', terminal.plan):
        return control.worker(port, jobs)


def launch(args, batch, mode):
    series.pilot.collect(args, dict(batch, mode=mode), worker)


if __name__ == '__main__':
    with patch.object(control, 'registration', registration), patch.object(control, 'launch', launch):
        control.main()
