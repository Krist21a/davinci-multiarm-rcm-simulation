"""Offline checks. Run with python -B -m unittest discover -s scripts/teleop."""
import unittest

import numpy as np

from controls import Keys, assistance, camera_step, key_name, manual


class KeyboardTests(unittest.TestCase):
    def setUp(self):
        self.keys = Keys()
        self.keys.enable()
        self.tap('space')

    def tap(self, key):
        self.keys.press(key)
        self.keys.release(key)

    def test_windows_codes(self):
        self.assertEqual([key_name(i) for i in (87, 73, 16, 27, 9, 116, 38, 50, 0)],
                         ['w', 'i', 'shift', 'escape', 'tab', 'f5', 'up', '2', None])

    def test_two_hands_release_independently(self):
        self.keys.press('w')
        self.keys.press('o')
        self.assertEqual(self.keys.poll().held, {'w', 'o'})
        self.keys.release('w')
        self.assertEqual(self.keys.poll().held, {'o'})
        self.keys.release('o')
        self.assertFalse(self.keys.poll().held)

    def test_short_tap_between_steps(self):
        self.tap('e')
        self.assertEqual(self.keys.poll().held, {'e'})
        self.assertFalse(self.keys.poll().held)

    def test_open_close_never_repeats(self):
        for _ in range(20):
            self.keys.press('h')
        self.assertEqual(self.keys.poll().events, ('h',))
        self.keys.press('h')
        self.assertFalse(self.keys.poll().events)

    def test_stop_cancels_earlier_goal(self):
        for k in '21f0':
            self.tap(k)
        self.assertEqual(self.keys.poll().events, ('f', '0'))

    def test_focus_loss_drops_queue(self):
        self.keys.press('w')
        self.tap('h')
        self.tap('2')
        self.keys.blur()
        self.tap('o')
        self.assertTrue(self.keys.poll().paused)
        self.tap('space')
        cmd = self.keys.poll()
        self.assertFalse(cmd.paused or cmd.held or cmd.events)

    def test_escape_and_reset(self):
        self.tap('f5')
        self.assertFalse(self.keys.poll().reset)
        self.tap('escape')
        self.tap('f5')
        self.assertTrue(self.keys.poll().reset)
        self.assertFalse(self.keys.poll().reset)
        self.tap('space')
        self.assertTrue(self.keys.poll().paused)


class MotionTests(unittest.TestCase):
    def motion(self, k, left=True, wrist=False, holding=False):
        return manual(set(k), left, wrist, holding, np.eye(3), np.eye(3)[:,2], -np.eye(3)[:,0])

    def test_projection_sign_and_opposition(self):
        for k,left,vec in [('d', True, [-1,0,0]), ('w', True, [0,1,0]),
                           ('l', False, [-1,0,0]), ('i', False, [0,1,0]),
                           ('o', False, [0,0,1]), ('u', False, [0,0,-1]),
                           ('ad', True, [0,0,0])]:
            np.testing.assert_allclose(self.motion(k,left)[0], .0004*np.array(vec))

    def test_screen_rotates_with_camera(self):
        rot = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        dp, _ = manual({'w'}, True, False, False, rot, rot[:,2], rot[:,0])
        np.testing.assert_allclose(dp, [-.0004,0,0])

    def test_bounded_diagonal_and_fine_gain(self):
        self.assertAlmostEqual(np.linalg.norm(self.motion('wea')[0]), .0004)
        self.assertAlmostEqual(np.linalg.norm(self.motion(['w','shift'])[0]), .0001)
        self.assertAlmostEqual(np.linalg.norm(self.motion('w',holding=True)[0]), .0001)
        np.testing.assert_allclose(self.motion('r')[0], -self.motion('t')[0])

    def test_roll_and_pitch(self):
        self.assertGreater(self.motion('e',wrist=True)[1][0], 0)
        self.assertLess(self.motion('k',False,True)[1][1], 0)
        np.testing.assert_allclose(self.motion('o',False,True)[0], np.zeros(3))

    def test_ecm_deadband_and_bounds(self):
        q = [0., 5.95, .08]
        limits = np.array([6.,6.])
        self.assertIsNone(camera_step([0,1],q,limits,1600))
        yaw,pitch,z = camera_step([160,-160],q,limits,1600)
        self.assertLess(yaw,0)
        self.assertEqual((pitch,z), (6.,.08))


class PolicyTests(unittest.TestCase):
    def test_goals(self):
        for goal,left,right,expected in [
            ('off',True,False,'hold'), ('grip',False,False,'approach'),
            ('auto',False,True,'wait'), ('auto',True,False,'approach'),
            ('release',True,True,'release'), ('release',False,False,'retreat')]:
            self.assertEqual(assistance(goal,left,right,.05,.04,.25,4),expected)

    def test_traction_is_bounded(self):
        for strain,budget,expected in [(0.,0,'budget'), (.01,1,'pull'), (.04,4,'hold'),
                                       (.26,4,'stop'), (float('nan'),4,'stop')]:
            self.assertEqual(assistance('auto',True,True,strain,.04,.25,budget),expected)
