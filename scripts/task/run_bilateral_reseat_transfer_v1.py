"""A separate, pre-registered test of correction transfer at the D approach depth."""
from pathlib import Path

import run_bilateral_reseat_v1 as main
from run_bilateral_reseat_v1 import base, check, pilot

REPEAT = 'test_d_minus'
PAIR = ('transfer_g_plus', 'transfer_g_minus')
SPEC = dict(id='bilateral_reseat_transfer_v1', layer_mm=.585, friction=.48, depth_mm=3.50, slip_mm=.395,
            protocol=[
                'Separate exploratory transfer check after observing no reposition at the four new entries. '
                'Do not modify or pool with the 32 primary slots. Freeze the same controller and limits. '
                'Change layer, friction and dose at the original D depth. Use the same two slip directions, '
                'a fresh nominal and a D-minus repeat. Do not force a retry or score an unused fallback as a rescue.',
                'Require both control trajectories and original primary results to reproduce the main evaluation. '
                'Report actual initial and reclosed deep points, intervention count, both windows, recovery, '
                'primary alarm and release. Count transfer of the correction only if both signs require an '
                'observed correction, have identical setup and pre-injection trajectories, and complete both '
                'windows with a slip signal, four cuts, all original guards and release. Retain every failure.'
            ])


def manifest():
    batch = main.manifest()
    comparison = main.parent.digest(batch)
    names = ('nominal', REPEAT)
    for key in ('cases', 'offsets', 'placements'):
        batch[key] = {name: batch[key][name] for name in names}
    for name, sign in zip(PAIR, (1, -1)):
        layer = SPEC['layer_mm']*.001
        batch['cases'][name] = dict(fault='slip', layer_m=layer, friction=SPEC['friction'],
                                    depth_mm=SPEC['depth_mm'], offset_v_mm=sign*SPEC['slip_mm'])
        batch['offsets'][name] = batch['offsets']['nominal']
        check(layer >= .00055, 'transfer layer outside original deep offset region')
        delta = main.previous.shift(layer, SPEC['depth_mm'], batch['selected_mm'])
        batch['placements'][name] = dict(source=name, offset_mm=delta)
    batch.update(stage='transfer', transfer=SPEC, comparison_sha256=comparison,
                 transfer_sha256=base.sha256(Path(__file__)))
    return batch


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), manifest(), main.worker)
