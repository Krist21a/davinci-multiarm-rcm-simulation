"""Replay all closed waypoints, fresh open plans, return trails and primary decisions."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_approach as run
from run_phase3_approach import align, base, check, optics, path_reader, series
import verify_phase3_series as audit
from verify_phase3_series import camera, command, first


def approach(folder, key, meta, limits, fk, distance):
    with camera.file_for(folder, key, meta) as f:
        g, _ = camera.parent.observe(f['rgb'], f['depth'], float(f['focal']), float(f['far']),
                                     0., meta['work_prefix'])
        axis = align.unit(f['cam_R']@g.direction)
        target = f['cam_R']@g.front+f['cam_t']-distance*axis
        result = camera.parent.v7.ik.solve(fk.pose, f['q'], limits, target, axis,
                                          align.unit(f['cam_R']@g.opening), axis_col=2, yaw_col=0)
    check(result['converged'] and np.max(np.abs(result['q'][:2])) <= 3., 'approach IK')
    return result['q']


def trajectory(folder, data, work, fk, ref, batch, guards):
    views = first.preview.rebuild(folder, dict(data, clearances=data['clearances'][:2]), fk, work)
    check(views == ref['views'] and data['matched_preview'] == ref['run_sha256']
          and optics.digest(data['moves'][:3]) == ref['moves_sha256']
          and all(data['captures'][key]['sha256'] == pin for key, pin in ref['frames'].items()), 'first preview')
    moves, limits = data['moves'], np.asarray(data['tool_limits'])
    checks = {c['tick']: c for c in data['clearances']}
    check(len(checks) == len(data['clearances']), 'duplicate clearance')
    waypoints, trail, accepted = {}, [], []
    pending = None
    cursor = reviews = corrected = 0
    for key, meta in data['captures'].items():
        if key in data['receipts']:
            if meta['closures']:
                check(meta['closures'] == reviews+1 and len(trail) >= 3, 'missing reversal trail')
                for q in reversed(trail[:-1]):
                    command(moves[cursor], q, True)
                    cursor += 1
                trail = trail[:1]
                reviews += 1
            check(cursor == meta['moves'] and meta['closed'] and not meta['alternate'], 'misordered review')
            continue
        w, n = work[key], meta['work_prefix']
        check(cursor == meta['moves'] and (not cursor or
              np.allclose(moves[cursor-1]['q'], w['q'], atol=1e-6, rtol=0)), 'work pose disagreement')
        guard = checks.pop(meta['tick'], None)
        if guard is not None:
            check(w['valid'] and meta['closed'] == guard['closed'], 'missing optical exposure')
            corrected += int(meta['applied'] and w['delta'] > 0)
            if meta['closed']:
                check(pending is None and len(trail) >= 2, 'repeated or unguarded advance')
                pending = key
                if cursor < len(moves):
                    trail.append(moves[cursor]['q'])
                    cursor += 1
            else:
                check(pending is not None, 'missing closed frame')
                if str(n) in batch['settings']:
                    guards.append(audit.check_advance(folder, data, work, fk, n, pending, key,
                                                      batch['settings'][str(n)]))
                    accepted.append(pending)
                    if n == 3:
                        command(moves[cursor-1], batch['second_targets'][folder.name], False)
                elif n:
                    check(n == 2*batch['series']['closures']+1, 'unknown approach')
                    audit.original_moves(dict(data, clearances=data['clearances'][n-1:n+1],
                                              state='ALIGN'), work, fk)
                pending = None
        elif meta['closed'] and w['valid'] and cursor < len(moves):
            if not trail:
                distance = .005
            elif n >= 6 and len(trail) == 1:
                distance = .002
            else:
                distance = .001*batch['series']['approach_mm'].get(str(n), 1.)
                if str(n) in batch['series']['approach_mm']:
                    waypoints[key] = distance
            goal = approach(folder, key, meta, limits, fk, distance)
            command(moves[cursor], goal, True)
            trail.append(goal)
            cursor += 1
    if data['state'] == 'DONE':
        command(moves[cursor], data['ready_q'], True)
        cursor += 1
        check(reviews == 4 and len(accepted) == 3 and pending is None, 'missing guarded closure')
    check(not checks and cursor == len(moves) and accepted == list(data.get('advances', {}))
          and waypoints == data.get('approaches', {}), 'unbound waypoints')
    return corrected


def verify(root, path):
    with patch.object(series, 'registration', run.registration), patch.object(audit, 'trajectory', trajectory), \
            patch.object(series.wall, 'transverse', path_reader.spanning_path):
        result = audit.verify(root, path)
    result['approach_verifier_sha256'] = base.sha256(Path(__file__))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    base.write(args.out, verify(args.root, args.protocol))
