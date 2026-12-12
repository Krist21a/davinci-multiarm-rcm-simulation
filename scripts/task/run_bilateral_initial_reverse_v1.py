"""Negative along-edge offsets for the still-intermittent thin entry family."""
from pathlib import Path

import run_bilateral_initial_v1 as pilot


def manifest():
    first = pilot.manifest()
    batch = pilot.baseline()
    offsets = [-.05, -.10, -.15]
    name = first['initial_study']['families']['thin']['source'][0]
    slots = dict(nominal=first['placements']['nominal'])
    for j, offset in enumerate(offsets):
        slots[f'reverse_{j}'] = dict(source=name, family='thin', offset_mm=offset)
    spec = dict(first['initial_study'], id='bilateral_initial_reverse_v1',
                families={'thin':dict(source=[name], offsets_mm=offsets)},
                reason='The three positive shifts lost a second point in 122 of 128 preload steps. '
                       'Study the negative direction separately using all original pilot criteria.')
    batch['cases'] = {k:batch['cases'][s['source']] for k,s in slots.items()}
    batch['offsets'] = {k:batch['offsets'][s['source']] for k,s in slots.items()}
    batch.update(initial_study=spec, placements=slots, stage='uncut',
                 first_registration=pilot.parent.digest(first),
                 initial_pins={**first['initial_pins'], Path(__file__).name:pilot.base.sha256(Path(__file__))})
    return batch


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(),manifest(),pilot.worker)
