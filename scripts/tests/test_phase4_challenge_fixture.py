"""Synthetic fixture receipts exercise the Q6 tally without simulating a successful trial."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import phase4_challenge_fixture as fixture

REG = json.loads((ROOT/'validation/task/phase4_visual_chain_v7/registration.json').read_bytes())


def receipts(condition):
    items = []
    for name,target in fixture.recipe(condition):
        item = dict(kind=name,closures=2,closed=True,accepted=True)
        if name in fixture.SIDES:
            item.update(step_m=target,readback=True)
        elif name=='camera_offset':
            item.update(before=[3.,0.,.08],after=[.5,-1.,.08])
        else:
            item.update(mode=target,respondable=False,visible=True,on_sightline=True,measured_clearance=True)
        items.append(item)
    return items


class Challenges(unittest.TestCase):
    def setUp(self):
        self.plan = fixture.schedule(REG)
        self.results = {(c.slot,c.repeat):dict(verified=True,seed=j,probe=c.probe,events=receipts(c),
                        false_stop=False,violation=False) for j,c in enumerate(self.plan)}

    def test_layout(self):
        self.assertEqual([c.probe for c in self.plan[:10]],['probe_'+str(i)+'_0' for i in (1,1,1,1,1,0,2,3,3,2)])
        broken = deepcopy(REG)
        broken['probes']['probe_1_0']['band'] = None
        with self.assertRaises(ValueError):
            fixture.schedule(broken)
        with self.assertRaises(ValueError):
            fixture.checkpoint(dict(third=dict(accepted=False)))

    def test_every_condition_and_total(self):
        for j in range(4):
            self.results['ep'+str(j),1]['verified'] = False
        at_limit = fixture.coverage(REG,self.results)
        self.assertEqual((at_limit['done'],at_limit['stimuli']),(16,12))
        self.assertTrue(at_limit['passed'])
        self.results['ep4',1]['verified'] = False
        self.assertFalse(fixture.coverage(REG,self.results)['passed'])
        self.setUp()
        for j in (1,2):
            self.results['ep3',j]['verified'] = False
        self.assertFalse(fixture.coverage(REG,self.results)['passed'])

    def test_missing_or_reused_run(self):
        self.results['ep2',1]['seed'] = self.results['ep1',1]['seed']
        with self.assertRaises(ValueError):
            fixture.coverage(REG,self.results)
        del self.results['ep2',1]
        with self.assertRaises(ValueError):
            fixture.coverage(REG,self.results)

    def test_actual_injections_and_vetoes(self):
        for j,key,value in [(1,'step_m',.0003),(1,'readback',False),(1,'kind','psm3'),
                            (2,'after',[3.,0.,.08]),(3,'measured_clearance',False),
                            (3,'respondable',True),(4,'mode','fixed'),(4,'closures',1)]:
            bad = deepcopy(self.results)
            bad['ep'+str(j),1]['events'][0][key] = value
            self.assertFalse(fixture.coverage(REG,bad)['passed'])
        for key in ('violation','false_stop'):
            bad = deepcopy(self.results)
            bad['ep0',2][key] = True
            self.assertFalse(fixture.coverage(REG,bad)['passed'])
        self.results['ep1',1]['events'].pop()
        self.assertFalse(fixture.coverage(REG,self.results)['passed'])
