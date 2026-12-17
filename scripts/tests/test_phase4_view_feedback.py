"""Use the signed optical steering algorithm on synthetic sheet, tool and foreground views."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_view_feedback as feedback

RIG = dict(axis_home=[0,0,1],transverse_x=[1,0,0],transverse_y=[0,1,0],rcm_world=[0,0,-.08])
START = feedback.Exposure(18.,360,0,11,(3.,0.,.08),True,True,2)


def frame(dx=0.,tool=True,obstacle=False):
    center = np.array([640.+dx,480.])
    tips = center+np.array([[40,-50],[44,-53],[46,-49],[48,-52]])
    return dict(center=center.tolist(),tool_uv=tips.tolist() if tool else None,shape=[1280,960],depth=.12,
                bank_bounds=[(center-20).tolist(),(center+20).tolist()],
                bounds=[(center-60).tolist(),(center+60).tolist()],
                objects=[([674.,405.],[718.,449.],.035)] if obstacle else [])


def later(at,**changes):
    return replace(at,stamp=at.stamp+.05,tick=at.tick+1,**changes)


def move(target,at):
    return later(at,epoch=at.epoch+1,ecm=tuple(target))


def read(item,view,key):
    at = later(item.last)
    return item.read(key*64,view,np.eye(3),np.zeros(3),at,at,201.)


class CameraControl(unittest.TestCase):
    def start(self,bias=True):
        item = feedback.Feedback(RIG,frame(),'0'*64,START)
        item.begin(move((.5,-1.,.08),START) if bias else START)
        return item

    def test_tracking_and_new_confirmation(self):
        item = self.start()
        req = read(item,frame(-45.),'1')
        self.assertEqual(req['request']['mode'],'tracking')
        self.assertFalse(req['clock']['timely_200_ms'])
        self.assertTrue(req['clock']['functional'])
        item.execute(req,item.last,move)
        self.assertEqual(item.moves,1)
        self.assertFalse(item.done)
        self.assertEqual(read(item,frame(),'2')['transition'],'VIEW_CONFIRMED')
        self.assertTrue(item.done)
        with self.assertRaises(ValueError):
            item.execute(req,item.last,move)

    def test_parallax_and_recall(self):
        item = self.start(False)
        req = read(item,frame(tool=False,obstacle=True),'1')
        self.assertEqual(req['request']['mode'],'parallax')
        self.assertLess(req['clearance_px'],10.)
        item.execute(req,item.last,move)
        with self.assertRaises(ValueError):
            read(item,frame(tool=False),'2')
        with self.assertRaises(ValueError):
            read(item,frame(),'3')

    def test_guard_and_rate(self):
        item = self.start()
        for n in '123':
            req = read(item,frame(-45.),n)
            self.assertLessEqual(np.linalg.norm(req['request']['delta_deg']),1.25+1.e-9)
            item.execute(req,item.last,move)
        with self.assertRaises(ValueError):
            read(item,frame(-45.),'4')
        for mutate in (dict(parked=False),dict(sensor=22),dict(closed=False),dict(epoch=42),dict(ecm=START.ecm)):
            item = self.start()
            req = read(item,frame(-45.),'1')
            with self.assertRaises(ValueError):
                item.execute(req,item.last,lambda q,at:replace(move(q,at),**mutate))
            self.assertFalse(item.done)

    def test_unbiased_or_stale(self):
        item = self.start(False)
        self.assertEqual(read(item,frame(),'1')['transition'],'VIEW_CONFIRMED')
        self.assertEqual(item.moves,0)
        for change in (dict(depth=0.),dict(shape=[1152,1088]),dict(center=[-2,44])):
            with self.assertRaises(ValueError):
                read(self.start(),dict(frame(),**change),'1')
        with self.assertRaises(ValueError):
            read(self.start(),frame(),'0')

    def test_unrecorded_motion_or_swapped_request(self):
        item = feedback.Feedback(RIG,frame(),'0'*64,START)
        with self.assertRaises(ValueError):
            item.begin(replace(START,ecm=(.5,-1.,.08)))
        item = self.start()
        req = read(item,frame(-45.),'1')
        with self.assertRaises(ValueError):
            item.execute(dict(req,target=list(START.ecm)),item.last,move)
        with self.assertRaises(ValueError):
            item.execute(req,item.last,move)


if __name__=='__main__':
    unittest.main()
