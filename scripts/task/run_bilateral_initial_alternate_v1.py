"""Separate matched diagnostic of the second-ranked deep placement, development only."""
from pathlib import Path

import run_bilateral_initial_cut_v1 as main
from run_bilateral_initial_cut_v1 import base, check, pilot

MINUS = 't50_f40_d360_minus'
PLUS = 't50_f40_d360_plus'
SPEC = dict(id='bilateral_initial_alternate_v1', source='bilateral_initial_cut_v1',
            development_pair=[PLUS, MINUS], offset_mm=-.30, protocol=[
                'Retain the original Phase 2.10 results. Never pool these four observations with that screen. '
                'Repeat nominal and the unchanged negative stop. Require both raw support hashes, the rejection '
                'phase and the stop displacement to match. Separate instances, no other development or holdout inputs.',
                'Use only the second-ranked qualifying deep placement in the uncut pilot, -0.30 mm instead of '
                '-0.25 mm. Repeat both signs of the 0.50 mm, friction 0.40, depth 3.60 mm pair. Change nothing '
                'else. Require identical preparation through step 285 within the pair, verify both grip windows, '
                'the intervening support, contact mechanics, release and all original motion and damage limits.',
                'The diagnostic target requires both directions to complete both windows and release with a '
                'verified slip signal. Also retain the original primary alarm outcome. Keep failures in place.'
            ])


def runner_up(rows):
    ranked = []
    for offset in (-.20, -.25, -.30, .15):
        pair = [r for r in rows if r['family'] == 'deep' and r['offset_mm'] == offset]
        check(len(pair) == 2 and {r['source'] for r in pair} == {MINUS, 't70_f40_d360_minus'},
              'missing eligibility evidence')
        if all(r['qualified'] for r in pair):
            worst = min(r['hold']['psm1']['second_margin_mm'] for r in pair)
            ranked.append((worst, -abs(offset), offset))
    check(len(ranked) >= 2, 'no runner-up')
    return sorted(ranked, reverse=True)[1][-1]


def manifest():
    batch = main.manifest()
    batch['comparison_sha256'] = main.parent.digest(batch)
    check(runner_up(base.load(main.RESULTS/'pilot.json')['cases']) == SPEC['offset_mm'], 'different rank')
    batch.update(stage='alternate', diagnostic=SPEC, diagnostic_sha256=base.sha256(Path(__file__)))
    sources = {'nominal': 'nominal', 'unchanged': MINUS, PLUS: PLUS, MINUS: MINUS}
    for key in ('cases', 'offsets'):
        batch[key] = {name:batch[key][source] for name,source in sources.items()}
    slots = {}
    for name, source in sources.items():
        slot = batch['placements'][source]
        slots[name] = dict(slot, offset_mm=SPEC['offset_mm']) if name in (PLUS, MINUS) else slot
    batch['placements'] = slots
    return batch


if __name__ == '__main__':
    pilot.collect(pilot.parser().parse_args(), manifest(), main.worker)
