"""Stationary confirmation never reuses a depth or revokes a veto."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_repeat_screen as study
from phase4_repeat_screen import read,sha,HOME,primary,optical


def stationary():
    a,b,c,d = [x*64 for x in 'abcd']
    def view(count):
        xyz = np.zeros((4,4,3))
        xyz[:count,0,2] = xyz[:,2,2] = .14
        xyz[:count,0,1] = np.arange(count)*.0004
        xyz[:,2,1] = np.arange(4)*.0004
        xyz[:,2,0] = .012
        item = dict(facts=dict(xyz=xyz.tolist(),by_column=[count,0,4,0],visible=8,
                    lifted=count+4,on_sheet=count+4,pairs={'1-22':0,'1-14':count,'9-22':0},
                    sheet_pixels=1000,surface_pixels=1100),points=[[40.,22.+i] for i in range(4)])
        return dict(item,measurement=primary.span(item,item))
    def path(ids,count):
        now = view(count)
        return dict(ids=ids,accepted=count>=3,anchored=deepcopy(now),
                    reply=dict(view(4),current=now,alignment=study.CHOICE))
    first = dict(ids=[c,b],timing=dict(functional=True),adjacent=path([a,b],4),
                 initial_reply=path([c,b],1)['reply'],reply=path([a,b],4)['reply'])
    second = dict(ids=[c,d],timing=dict(functional=False),adjacent=path([b,d],1),
                  initial_reply=path([c,d],1)['reply'],reply=path([b,d],1)['reply'])
    shot = dict(view(1),alignment=study.CHOICE,current=None)
    second['supplement'] = optical.original.verify(second,shot)
    return first,second,path([a,d],4)


class Stationary(unittest.TestCase):
    def test_only_missing_and_never_after_a_veto(self):
        first,second,again = stationary()
        self.assertTrue(optical.proof(first,second,again))
        for k in study.CONTROLS:
            with self.subTest(k=k):
                self.assertTrue(study.negative(first,second,again,k))
        for action in ('in_band','overstretch_veto','would_pull','dispersion'):
            for target in ('initial','previous','independent','cross'):
                with self.subTest(action=action,target=target):
                    x = deepcopy(second)
                    z = x['supplement']
                    m = z[target] if target in z else z['spans'][target]['measurement']
                    m['action'] = action
                    self.assertFalse(optical.authorized(first,x))

    def test_mismatched_ray_identity_and_small_stationary_drift(self):
        first,second,again = stationary()
        for shift,acceptable in ((.00005,True),(.0003,False)):
            path = deepcopy(again)
            m = path['reply']['current']
            for row in m['facts']['xyz']:
                for j in (0,2):
                    row[j][1] += shift
            m['measurement'] = primary.span(path['reply'],m)
            path['anchored'] = deepcopy(m)
            self.assertEqual(optical.proof(first,second,path),acceptable)
        first['adjacent']['ids'][1] = second['ids'][1]
        with self.assertRaises(ValueError):
            optical.proof(first,second,again)

    def test_scope_and_exposure_order(self):
        first,second,again = stationary()
        with optical.development() as reader:
            self.assertIs(reader,optical.original.read)
            self.assertIs(reader,optical.terminal.MEASURE)
            for i in (0,2,4,6,8,10,12,14):
                with (patch.object(optical,'READ',side_effect=[(None,None,first),(None,None,second)]),
                      patch.object(optical.source.sensor.optics,'fingerprint',return_value=first['ids'][1]),
                      patch.object(primary,'bridge',return_value=again) as bridge):
                    reader(None,None,None,None,True)
                    _,_,event = reader(None,None,None,None,True)
                    self.assertEqual(bridge.call_count,int(i in (0,8)))
                    self.assertEqual(event['timing']['functional'],i in (0,8))
            with patch.object(optical,'READ',return_value=(None,None,first)),self.assertRaises(ValueError):
                reader(None,None,None,None,True)
        self.assertIs(optical.original.read,optical.READ)
        self.assertIs(optical.terminal.MEASURE,optical.READ)

    def test_sealed_screen(self):
        p = HOME/study.ID
        rows = read(p/'scores.json')
        self.assertEqual(read(p/'start.json'),study.plan())
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertEqual(sha(p/'lock.json'),'c7a7181bfda01c23ffe8a55b0038cab1561f85e63e73d0a28a682c5c03b449e5')
        self.assertEqual(sha(p/'summary.json'),'54505b2a8c6524c478a10cb44923ab750bb2cf0d9309c61c9356db2ebb954d78')
        report = study.summarize(rows)
        self.assertEqual(read(p/'summary.json'),dict(report,scores=sha(p/'scores.json'),lock=sha(p/'lock.json')))
        self.assertEqual(report['earlier']['pairs'],36)
        self.assertEqual(report['earlier']['added'],0)
        self.assertEqual(report['total']['correct'],1)
        self.assertTrue(report['eligible'] and not report['authority'] and not report['qualification'])
        value = rows[study.KEYS[-1]]['2']['second']
        value['rejected']['veto'] = False
        self.assertFalse(study.summarize(rows)['eligible'])
        value['rejected']['veto'] = True
        value['material']['staged_first']['agrees'] = False
        self.assertFalse(study.summarize(rows)['eligible'])


if __name__=='__main__':
    unittest.main()
