"""Offline native blade replay starting from the measured pre-bite topology."""
import numpy as np

import phase3_first_sweep as initial
from phase3_first_sweep import check, base, optics


class Topology:
    def __init__(self, runtime, edges):
        self.runtime = runtime
        self.edges = np.asarray(edges).reshape(-1, 3)
        check(np.isin(self.edges[:, 2], (0, 1)).all(), 'invalid alive bit')

    def run(self, source):
        # The original harness constructs a fresh surface. Restore dead springs by
        # material identity before calling the unchanged production tissueCut.
        dead = [(int(min(a, b)), int(max(a, b))) for a, b, alive in self.edges if not alive]
        entries = ','.join(f'[{a*1000+b}]=true' for a, b in dead)
        restore = f"""
local dead={{{entries}}}
local restored=0
for _,s in ipairs(T.springs) do
    local a,b=math.min(s.a,s.b)-1,math.max(s.a,s.b)-1
    if dead[a*1000+b] then s.alive=false restored=restored+1 end
end
assert(restored=={len(dead)})
"""
        tag = '\ntissueCut(1,.5,0)\n'
        check(source.count(tag) == 1, 'changed replay harness')
        self.runtime.run(source.replace(tag, restore+tag))


def sweep(runtime, fk, pose, nodes, edges):
    original = np.asarray(edges, dtype=int).reshape(-1, 3).copy()
    original[:, 2] = 1
    return initial.sweep(Topology(runtime, edges), fk, pose, nodes, original)


def exact(edges, rows):
    expected = sorted((11+24*j, 11+24*j+d) for j in range(rows) for d in (1, 25))
    lost = sorted((min(int(a), int(b)), max(int(a), int(b)))
                  for a, b, active in np.asarray(edges).reshape(-1, 3) if not active)
    return lost == expected


def describe(edges, baseline):
    record = baseline.score(np.asarray(edges).ravel().tolist())
    return dict(prefix=record['prefix_rows'], farthest=record['farthest_row_end'],
                partial=record['farthest_partial_row_end'], lost=record['newly_dead_edges'],
                off_centre=initial.audit.off_centre(edges))
