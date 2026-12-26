"""Geometry and command-line checks that do not need the GPU extra."""

import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

from davinci_rcm import cli
from davinci_rcm.sim.backend import SensorObservation
from davinci_rcm.sim.chole.lens import ScopeResponse, glass_map
from davinci_rcm.sim.chole.membrane import BUNDLES, ROWS, Membrane
from davinci_rcm.sim.chole.serosa import NU, NV, detail
from davinci_rcm.sim.chole.tissue import template


class CholeTests(unittest.TestCase):
    def test_episode_geometry_and_joint_calibration(self):
        from dataclasses import replace
        from davinci_rcm.sim.chole.distal import rotation
        from davinci_rcm.sim.chole.robot import Dock, HOME
        from davinci_rcm.sim.chole.task import prepare

        for kit in ("hook", "scissors"):
            lab = Dock(kit)
            rig, case, material = prepare(kit, lab.rig, 17)
            again, replica, duplicate = prepare(kit, lab.rig, 17)
            other, changed, _ = prepare(kit, lab.rig, 18)
            self.assertEqual(case, replica)
            for key in ("scale", "yaw", "shift", "gain", "lamp"):
                self.assertNotEqual(getattr(case, key), getattr(changed, key))
            bent = replace(case, bonds_seed=case.bonds_seed + 1)
            np.testing.assert_allclose(case.organ(HOME[[0, 2]]), bent.organ(HOME[[0, 2]]))
            self.assertGreater(np.ptp(case.organ(template()["top"]) - bent.organ(template()["top"])), .1)
            for i, q in enumerate(rig.initial):
                np.testing.assert_array_equal(q, again.initial[i])
                self.assertGreater(np.linalg.norm(q - other.initial[i]), 1e-5)
                world = lab.fk(i, q)
                local = rig.fk(i, q)
                np.testing.assert_allclose(rotation(case.yaw) @ local.tip + case.shift, world.tip, atol=1e-7)
                np.testing.assert_allclose(rotation(case.yaw) @ local.basis, world.basis, atol=1e-7)
                self.assertLess(rig.drift(i, local), 1e-9)
            np.testing.assert_array_equal(material["x"], duplicate["x"])
            self.assertFalse(np.allclose(material["x"], template()["x"]))
            self.assertGreater(material["vol"].min(), 0.)
            a, b, c, e = material["x"][material["t"]].transpose(1, 0, 2)
            f = np.stack((b - a, c - a, e - a), axis=2) @ material["B"]
            self.assertLess(np.max(np.abs(f - np.eye(3))), 1e-4)
            self.assertAlmostEqual(material["vol"].sum() / template()["vol"].sum(), np.prod(case.scale), places=5)
            n = len(material["rest"])
            np.testing.assert_array_equal(case.bonds(n), replica.bonds(n))
            self.assertGreater(np.std(case.bonds(n)[:, 0] / changed.bonds(n)[:, 0]), .02)

    def test_local_lift_extension_and_support_are_jointly_required(self):
        from types import SimpleNamespace
        from davinci_rcm.sim.chole.task import OUTWARD, Traction

        data = template()
        coupling = Traction(data)
        n = len(data["top"])
        body = SimpleNamespace(data=data, mask=np.zeros(n, int), edge=data["top"].astype(float).copy(),
                               attachment=data["bottom"], elastic=np.full(n, .09), strength=np.ones(n),
                               stiffness=np.ones(n),
                               p=data["x"] + 3 * OUTWARD, hold=np.zeros(len(data["x"]), int))
        body.hold[0], body.hold[-1] = 1, 3
        coupling.evaluate(body)
        self.assertFalse(coupling.ready.any())
        body.edge[:100] += 2 * OUTWARD
        body.elastic[5] = 0.
        body.mask[7] = 1
        coupling.evaluate(body)
        self.assertEqual(coupling.ready.sum(), 98)
        self.assertFalse(coupling.ready[[5, 7, 100]].any())
        body.hold[-1] = 0
        coupling.evaluate(body)
        self.assertFalse(coupling.ready.any())
        before = coupling.forces(body, body.p)
        body.mask[:] = 1
        np.testing.assert_array_equal(coupling.forces(body, body.p), 0)
        self.assertLess(np.mean(before @ OUTWARD), 0.)

    def test_curved_scissors_pin_edge_and_contact_share_frames(self):
        from davinci_rcm.sim.chole import shears
        from davinci_rcm.sim.chole.contact import probes
        from davinci_rcm.sim.chole.hardware import transforms
        from davinci_rcm.sim.chole.robot import Dock

        d = Dock("scissors")
        poses = [d.fk(i, q) for i, q in enumerate(d.initial)]
        jaws = d.default_jaws.copy()
        self.assertAlmostEqual(d.rig.tools["420179"]["kinematics"]["jaw_hinge_offset_m"] * 1000,
                               shears.HINGE)
        for pitch in (-79.9, 0, 79.9):
            for yaw in (-79.9, 0, 79.9):
                q = d.initial[1].copy()
                q[3:] = np.deg2rad([pitch - yaw, pitch, yaw])
                p = poses[1] = d.fk(1, q)
                for opening in (0.0, 0.17, shears.OPEN, 1.396):
                    jaws[1] = opening
                    tr = transforms(poses, d.codes, jaws).transpose(0, 2, 1)
                    pin = np.r_[shears.PIN, 1.0]
                    tips = shears.tips(p, jaws[1])
                    for i, mat in enumerate(tr[8:10]):
                        np.testing.assert_allclose(mat @ pin, tr[7] @ pin, atol=5e-6)
                        bevel = mat[:3] @ np.r_[shears.edges()[i, -1], 1.0]
                        np.testing.assert_allclose(bevel, tips[i], atol=5e-6)
                    proxy = probes(poses, jaws, d.codes).reshape(-1, 8)
                    blades = proxy[proxy[:, 7] == 1][1:]
                    self.assertEqual(len(blades), 6)
                    for i, cap in enumerate(blades[2::3]):
                        self.assertLess(np.linalg.norm(tips[i] - cap[4:7]), cap[3])

    def test_scissors_stroke_and_rcm_wrist_compensation(self):
        from davinci_rcm.sim.chole import shears
        from davinci_rcm.sim.chole.robot import Dock

        for start, end in ((shears.OPEN, 0.0), (0.0, shears.OPEN), (0.22, 0.0), (1.396, 0.03)):
            a = np.r_[start, shears.stroke(start, end)]
            self.assertEqual(a[-1], end)
            self.assertLessEqual(np.max(np.abs(np.diff(a))), shears.MAX_STEP)
            self.assertTrue(np.all(np.diff(a) * (end - start) > 0))
            if start > end:
                travel = np.diff([shears.front(v) for v in a])
                self.assertTrue(np.all(travel >= 0))
                self.assertLess(np.max(travel), 0.61)
        for kit in ("hook", "scissors"):
            d = Dock(kit)
            for i in (0, 1):
                p = d.fk(i, d.initial[i])
                for inc in np.eye(3) * np.deg2rad(0.3):
                    q = d.pivot_action(i, d.initial[i], inc)
                    self.assertIsNotNone(q)
                    after = d.fk(i, q)
                    self.assertLess(np.linalg.norm(p.tip - after.tip), 1.0e-5)
                    self.assertLess(d.drift(i, after), 1e-9)
                    self.assertGreater(np.linalg.norm(p.basis - after.basis), 1e-3)
                self.assertIsNone(d.pivot_action(i, d.initial[i], np.array([0.0, 2.0, 0.0])))

    def test_shell_has_two_closed_oriented_boundaries(self):
        from davinci_rcm.sim.chole.lumen import fan, volume

        data = template()
        x = data["x"].astype(float)
        inner, outer = data["inner"], data["outer"]
        np.testing.assert_array_equal(np.unique(data["t"]), np.arange(len(x)))
        self.assertEqual(np.intersect1d(inner, outer).size, 0)
        self.assertFalse(data["exterior"][inner].any())
        for faces in (inner, outer):
            self.assertGreater(volume(x, faces), 0)
            edges = np.vstack([faces[:, [i, (i + 1) % 3]] for i in range(3)])
            forward = edges[:, 0] * len(x) + edges[:, 1]
            reverse = edges[:, 1] * len(x) + edges[:, 0]
            np.testing.assert_array_equal(np.sort(forward), np.unique(reverse))
            moved = x[:, [1, 2, 0]] + [21.5, -9.2, 8.3]
            self.assertAlmostEqual(volume(moved, faces), volume(x, faces), places=7)
        self.assertAlmostEqual(volume(x, outer) - volume(x, inner), data["vol"].sum(), delta=1e-4)

        offset, edges = fan(inner, len(x))
        for i in np.unique(inner)[::29]:
            a, b = (x[edges[offset[i]:offset[i + 1]]] - x[i]).transpose(1, 0, 2)
            gradient = np.cross(a, b).sum(0) / 6
            dx = np.array([0.12, -0.13, 0.21])
            y = x.copy()
            y[i] += dx
            self.assertAlmostEqual(volume(y, inner) - volume(x, inner), gradient @ dx, places=7)

    def test_finite_reserve_responds_to_aperture_compression_and_pressure(self):
        from davinci_rcm.sim.chole.lumen import Lumen

        site = 82 * NV + 40

        def emitted(area, load=0.0, deficit=0.0):
            chamber = Lumen(template())
            for _ in range(7):
                chamber.advance({site: area}, deficit, [0.0, load], 0.0)
            return chamber.capacity - chamber.left

        self.assertEqual(emitted(0, 1.5), 0)
        self.assertLess(emitted(0.9), emitted(3.0))
        self.assertLess(emitted(3.0), emitted(3.0, 1.4))
        self.assertLess(emitted(3.0), emitted(3.0, deficit=5.0))
        self.assertGreater(emitted(0.045), 0)

    def test_multi_outlet_budget_and_rest_determinants(self):
        from davinci_rcm.sim.chole.lumen import Lumen, BILE, volume

        data = template()
        start = data["B"].copy()
        chamber = Lumen(data)
        a, b = 82 * NV + 40, 114 * NV
        sent = {a: 0, b: 0}
        for _ in range(140):
            packets = chamber.advance({a: 2.25, b: 0.75}, 0.0, [0.0, 0.0], 0.0)
            for key, amount in packets.items():
                sent[key] += amount
            self.assertAlmostEqual(chamber.relaxed, BILE * sum(sent.values()), places=7)
        self.assertEqual(sum(sent.values()), chamber.capacity)
        self.assertAlmostEqual(sent[b], 0.25 * chamber.capacity, delta=1)
        self.assertEqual(chamber.advance({a: 3.0}, -0.2, [1.2, 1.3], 1.0), {})
        self.assertEqual((chamber.pressure, chamber.left, chamber.rate), (0, 0, 0))
        np.testing.assert_array_equal(start, data["B"])
        # Independent of the solver's internal reference-volume accumulator.
        volumes = 1.0 / (6.0 * np.linalg.det(chamber.inverse))
        initial = 1.0 / (6.0 * np.linalg.det(start.astype(float)))
        self.assertGreater((volumes / initial).min(), 0.59)
        self.assertLess(np.count_nonzero(volumes != initial), len(initial) // 2)
        self.assertAlmostEqual(float(np.sum(initial - volumes)), 0.0, delta=1e-4)
        for faces in (data["inner"], data["outer"]):
            swept = volume(data["x"], faces) - volume(chamber.rest, faces)
            self.assertAlmostEqual(swept, chamber.capacity * BILE, delta=1e-5)

    def test_oblique_links_open_local_slits_before_anchor_failure(self):
        from davinci_rcm.sim.chole.membrane import crosslinks

        fabric = crosslinks(template())
        self.assertEqual(fabric.shape, ((BUNDLES - 1) * ROWS, 4))
        np.testing.assert_array_equal(fabric, crosslinks(template()))
        self.assertTrue((fabric[:, 2:] > 0).all())
        sheet = Membrane()
        mask = np.zeros(ROWS * BUNDLES, "i4")
        cracks = np.zeros((len(mask), 4), "f4")
        state = np.zeros(len(fabric))
        state[sheet.ends[0, 18]] = -1
        state[sheet.ends[1, 17]] = -3
        sheet.advance(mask, cracks, state, fabric)
        missing = (~sheet.faces).sum((2, 3, 4))
        self.assertEqual(np.count_nonzero(missing), 2)
        self.assertGreater(min(missing[0, 18], missing[1, 17]), 0)
        self.assertLess(missing.max(), 12)
        state.fill(0)
        sheet.advance(mask, cracks, state, fabric)
        self.assertEqual(sheet.removed, missing.sum())

    def test_wound_replaces_only_clipped_faces_and_merges_overlaps(self):
        from davinci_rcm.sim.chole.mesh import unit
        from davinci_rcm.sim.chole.wound import Wound, triangles

        skin = template()["skin"]
        du, dv = np.gradient(skin.reshape(NU, NV, 3), axis=(0, 1))
        normals = unit(np.cross(du, dv).reshape(-1, 3))
        coat = np.ones((len(skin), 4), "f4")
        tip = np.array([0.17, 0.26, 0.29])
        w = Wound()
        index = 82 * NV + 40
        w.cut(skin, index, tip)
        w.update(skin, normals, coat)
        first = w.area
        self.assertGreater(first, 1.0)
        w.cut(skin, index, tip)
        self.assertEqual(w.revision, 1)
        w.cut(skin, index + 2, tip)
        w.update(skin, normals, coat)
        self.assertGreater(w.area, first)
        self.assertLess(w.area, first * 2)
        self.assertEqual(set(w.areas), {index, index + 2})
        self.assertAlmostEqual(sum(w.areas.values()), w.area)
        self.assertEqual(len(w.contact), len(w.faces) - len(w.floor))
        self.assertFalse((w.band[w.contact[:, :3]] == 5).all(1).any())

        def boundary(faces):
            pairs = np.concatenate([faces[:, [k, (k + 1) % 3]] for k in range(3)])
            edges, count = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
            self.assertLessEqual(count.max(), 2)
            return edges[count == 1]

        # All five rings and the lining are stitched. Only the old patch
        # boundary is free, with exactly the original material coordinates.
        free = boundary(w.faces)
        np.testing.assert_array_equal(w.band[free], 0)
        np.testing.assert_array_equal(w.xyz[free], skin[w.a[free]])
        expected = boundary(triangles()[w.removed])
        np.testing.assert_array_equal(np.unique(np.sort(w.a[free], axis=1), axis=0), expected)
        p, q, r = w.xyz[w.faces].transpose(1, 0, 2)
        self.assertGreater(np.linalg.norm(np.cross(q - p, r - p), axis=1).min(), 1e-9)
        area = w.area
        w.update(1.5 * skin + 2, normals, coat)
        self.assertAlmostEqual(w.area / area, 2.25, places=4)

    def test_wound_rings_match_at_periodic_seam_and_stop_before_caps(self):
        from davinci_rcm.sim.chole.wound import Wound

        w = Wound()
        skin = template()["skin"]
        tip = np.array([0.12, -0.45, 0.31])
        w.cut(skin, 114 * NV, tip)
        normals = np.tile([0.0, 0.0, -1.0], (len(skin), 1))
        w.update(skin, normals, np.ones((len(skin), 4)))
        np.testing.assert_array_equal(w.level[::NV], w.level[NV - 1 :: NV])
        np.testing.assert_array_equal(w.owner[::NV], w.owner[NV - 1 :: NV])
        self.assertEqual(set(w.areas), {114 * NV})
        u, v = w.uv[w.source].T
        for band in range(1, 6):
            rows = []
            for end in (0, 1):
                idx = np.flatnonzero((w.band == band) & (v == end))
                self.assertGreaterEqual(len(idx), 2)
                rows.append(w.xyz[idx[np.argsort(u[idx])]])
            np.testing.assert_allclose(*rows, atol=2.0e-5)
        w.cut(skin, 0, tip, crush=True)
        w.cut(skin, len(skin) - 1, tip, crush=True)
        self.assertTrue((w.level.reshape(NU, NV)[[0, 1, -2, -1]] > 0).all())

    def test_opening_tracks_local_tangent_and_wraps_at_wall_seam(self):
        from davinci_rcm.sim.chole.injury import SIZE, incision

        skin = template()["skin"]
        index = (NU // 2) * NV
        wall = np.zeros((SIZE, SIZE, 4), "u1")
        incision(wall, skin, index, skin[index + NV] - skin[index - NV])
        y, x = np.nonzero(wall[..., 3])
        self.assertGreater(np.ptp(x), 2 * np.ptp((y + SIZE // 2) % SIZE))
        self.assertTrue(wall[0, :, 3].any() and wall[-1, :, 3].any())
        before = wall.copy()
        incision(wall, skin, index, skin[index + 1] - skin[index + NV - 2])
        self.assertTrue(np.all(wall >= before))
        self.assertGreater(np.count_nonzero(wall > before), 8)
        self.assertFalse(wall[..., :3].any())

    def test_mobile_stains_follow_tool_gravity_with_separate_material_maps(self):
        from davinci_rcm.sim.chole.reaction import Transfer

        slots = np.tile(np.eye(4), (16, 1, 1))
        slots[4, :3, :3] = np.diag([-1, 1, -1])
        film = Transfer()
        film.stamp(3, np.array([[0.1, 15, 0.2]]), (0.9, 0.6, 0.7, 0.8))
        film.atlas[4] = film.atlas[3]
        film.sites[4] = film.sites[3]
        initial = film.atlas.copy()
        for _ in range(12):
            film.drain(slots)
        np.testing.assert_array_equal(film.atlas[..., [0, 3]], initial[..., [0, 3]])
        np.testing.assert_allclose(film.atlas.sum((1, 2)), initial.sum((1, 2)), rtol=3e-6)
        np.testing.assert_allclose(film.atlas.max((1, 2)), film.sites)
        moment = (film.atlas - initial).sum(2) * np.arange(48)[None, :, None]
        drift = moment.sum(1)
        self.assertLess(drift[3, 2], drift[3, 1])
        self.assertLess(drift[3, 1], 0.0)
        np.testing.assert_allclose(drift[3], -drift[4], atol=0.0001)

    def test_focus_tracks_first_visible_tissue_and_holds_when_empty(self):
        def target(z):
            return np.array([(x * z, y * z, z) for x in (-0.12, 0, 0.12) for y in (-0.08, 0, 0.08)])

        lens = ScopeResponse()
        lens.meter(np.vstack((target(170), target(120))), 44, False)
        self.assertAlmostEqual(lens.focus_mm, 120.0)
        lens.meter(np.vstack((target(80), target(-60))), 44, False)
        self.assertLess(lens.focus_mm, 120.0)
        self.assertLessEqual(1000.0 / lens.focus_mm - 1000.0 / 120, 0.140001)
        for _ in range(90):
            lens.meter(target(80), 44, False)
        self.assertAlmostEqual(lens.focus_mm, 80.0, delta=0.21)
        stopped = lens.focus_mm
        lens.meter(target(-30), 44, True)
        self.assertEqual(lens.focus_mm, stopped)
        self.assertGreater(lens.haze, 0.0)

    def test_liver_folds_clear_insertions_and_match_the_contact_grid(self):
        from davinci_rcm.sim.chole.anatomy import capsule_folds
        from davinci_rcm.sim.chole.tissue import field

        d = template()
        x, y, z = d["bottom"].T
        np.testing.assert_array_equal(capsule_folds(x, y), 0)
        np.testing.assert_allclose(z, field(x, y) + 0.1, atol=1e-5)
        x, y = np.mgrid[-46:47, -10:22]
        self.assertLess(capsule_folds(x, y).min(), -2.0)
        np.testing.assert_allclose(d["height"][160 + 2 * x, 160 + 2 * y], field(x, y), atol=1e-5)

    def test_insertions_are_local_normalized_and_distinguish_failure_modes(self):
        from davinci_rcm.sim.chole.plate import ORIGIN, RESOLUTION, Plate, stroma

        plate = Plate()
        self.assertEqual(stroma().shape, (576, 1056, 4))
        self.assertTrue(np.all(stroma().std(axis=(0, 1)) > 2))
        self.assertFalse(plate.sink.any())
        self.assertEqual(plate.fraction, 0.0)
        self.assertTrue((plate.weights.getnnz(axis=0) > 0).all())
        m = np.zeros(BUNDLES * ROWS, "i4")
        m[0] = 2
        m[-1] = 1
        plate.advance(m, m == 1)
        y, x = np.nonzero(plate.atlas[..., 2])
        points = (np.column_stack((x, y)) + 0.5) / RESOLUTION + ORIGIN
        self.assertGreater(len(points), 10)
        self.assertLess(np.linalg.norm(points - template()["bottom"][0, :2], axis=1).max(), 10)
        self.assertFalse(np.any(plate.atlas[..., 2] * plate.atlas[..., 3]))
        np.testing.assert_array_equal(plate.atlas[..., 1], plate.atlas[..., 2:].sum(axis=2))
        old = plate.atlas.copy()
        m[1:-1] = 1
        plate.advance(m, m == 1)
        self.assertTrue(np.all(plate.atlas >= old))
        self.assertAlmostEqual(plate.fraction, 1.0, places=6)
        self.assertGreater(plate.sink.max(), 0.1)
        self.assertLess(plate.sink.max(), 0.351)
        other = Plate()
        self.assertFalse(other.atlas[..., 1:].any())
        other.advance(m, m == 1)
        np.testing.assert_array_equal(other.atlas, plate.atlas)
        np.testing.assert_array_equal(other.sink, plate.sink)

    def test_bevel_finish_keeps_tooth_mesh_and_rigid_slots(self):
        from davinci_rcm.sim.chole.hardware import hardware
        from davinci_rcm.sim.chole.materials import tools

        codes = ("049", "183", "093")
        for raw, processed in zip(hardware(codes), tools(codes), strict=True):
            v, faces = raw
            a, ids = processed
            np.testing.assert_array_equal(faces, ids)
            np.testing.assert_array_equal(v[:, (0, 1, 2, 8, 10)], a[:, (0, 1, 2, 8, 10)])
            np.testing.assert_allclose(np.linalg.norm(a[:, 3:6], axis=1), 1.0, atol=1.0e-4)
            self.assertLess(a[:, 9].min(), 0.85)
            self.assertGreater(a[:, 11].max(), 0.5)
            self.assertTrue(np.all((a[:, (9, 11)] >= 0.0) & (a[:, (9, 11)] <= 1.0)))

    def test_contact_crests_follow_both_rails_and_skip_voids(self):
        from davinci_rcm.sim.chole.bite import profiles

        for first in ("049", "172"):
            surfaces = profiles((first, "183", "093")).reshape(4, 288, 161, 4)
            for leaf in surfaces:
                inner, _, _, crown = leaf.transpose(2, 0, 1)
                solid = inner > -7.0
                np.testing.assert_array_equal(crown[~solid], 0.0)
                self.assertTrue(np.all((0.0 <= crown) & (crown <= 1.0)))
                self.assertGreater(np.count_nonzero(crown > 0.43), 500)
                self.assertLess(np.mean(inner[crown > 0.43]), np.mean(inner[solid & (crown == 0)]))

    def test_breathing_is_smooth_asymmetric_and_bounded(self):
        from davinci_rcm.sim.chole.tissue import respiration

        z = np.array([respiration(i) for i in range(144 * 6)])
        self.assertEqual(z[0], 0.0)
        self.assertGreaterEqual(z.min(), 0.0)
        self.assertLess(z.max(), 0.61)
        self.assertLess(np.abs(np.diff(z)).max(), 0.018)
        first, second = z[:144], z[144:288]
        self.assertGreater(first.max(), 0.5)
        self.assertLess(first.argmax(), 65)
        self.assertGreater(np.max(abs(first - second)), 0.01)

    def test_readback_reuses_only_full_immutable_buffers(self):
        rgb_bytes = bytes(range(18))
        depth_bytes = np.arange(6, dtype="f4").tobytes()
        rgb = np.ndarray((2, 3, 3), dtype="u1", buffer=rgb_bytes)
        z = np.ndarray((2, 3), dtype="f4", buffer=depth_bytes)
        joints = np.zeros(48)
        view = SensorObservation(rgb, z, joints)
        self.assertIs(view.rgb.base, rgb_bytes)
        self.assertIs(view.depth_m.base, depth_bytes)
        self.assertIsNot(view.rgb, rgb)
        for arr in (view.rgb, view.depth_m, view.joint_positions):
            with self.assertRaises(ValueError):
                arr.flags.writeable = True
        # A caller can reset flags or edit an underlying bytearray later.
        mutable = bytearray(rgb_bytes)
        p = np.ndarray(rgb.shape, dtype="u1", buffer=mutable)
        p.flags.writeable = False
        cropped = SensorObservation(p, z[:, ::-1], joints)
        mutable[0] = 255
        joints[1] = 4
        self.assertEqual(cropped.rgb[0, 0, 0], 0)
        self.assertEqual(cropped.joint_positions[1], 0)
        np.testing.assert_array_equal(cropped.depth_m, z[:, ::-1])
        larger = bytes([9]) + rgb_bytes
        part = np.ndarray(rgb.shape, dtype="u1", buffer=larger, offset=1)
        np.testing.assert_array_equal(SensorObservation(part, z, joints).rgb, rgb)

    def test_invalid_readbacks_still_rejected(self):
        for value in (-0.01, -np.inf, np.inf, np.nan):
            depth = np.array([[0.1, value]], dtype="f4")
            with self.subTest(value=value), self.assertRaises(ValueError):
                SensorObservation(np.zeros((1, 2, 3), "u1"), depth, np.zeros(48))
        with self.assertRaises(ValueError):
            SensorObservation(np.zeros((1, 2, 3), "u1"), np.ones((1, 2), "f4"), np.array([np.nan]))

    def test_scope_evaporation_and_exposure(self):
        lens = ScopeResponse()
        for _ in range(30):
            lens.step(1.0, False)
        self.assertEqual((lens.haze, lens.film, lens.gain), (0.0, 0.0, 1.0))
        lens.step(2.0, True)
        self.assertTrue(0.78 < lens.gain < 1.0)
        self.assertTrue(0 < lens.film < lens.haze < 1.0)
        for _ in range(80):
            lens.step(2.0, True)
        self.assertTrue(0.5 < lens.film < 1.0)
        for _ in range(60):
            lens.step(1.0, False)
        self.assertLess(lens.haze, 0.03)
        self.assertGreater(lens.film, 0.28)
        for _ in range(1100):
            lens.step(1.0, False)
        self.assertAlmostEqual(lens.gain, 1.0)
        self.assertEqual((lens.film, lens.haze, lens.drain), (0.0, 0.0, 0.0))

    def test_glass_relief_is_concentrated_near_rim(self):
        glass = glass_map()
        self.assertTrue(np.isfinite(glass).all())
        self.assertGreater(glass[..., 2].max(), 0.6)
        self.assertLess(glass[170:260, 310:440, 2].max(), 0.01)

    def test_optional_dependencies_and_backend_selection(self):
        for args, message in [
            (["--backend", "chole"], ".[chole]"),
            (["--kit", "hook"], "--backend chole"),
            (["--quality", "fast"], "--backend chole"),
            (["--seed", "0"], "--backend chole"),
            (["--fixed"], "--backend chole"),
            (["--backend", "chole", "--offline"], "local Web UI"),
        ]:
            with self.subTest(args=args), patch.object(cli, "find_spec", return_value=None):
                err = io.StringIO()
                with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
                    cli.main(["teleop", *args])
                self.assertEqual(stop.exception.code, 2)
                self.assertIn(message, err.getvalue())

    def test_embedded_surface_and_asset_loading(self):
        mesh = template()
        self.assertEqual(mesh["t"].shape, (3600, 4))
        self.assertGreater(mesh["vol"].min(), 0)
        self.assertEqual(len(mesh["rest"]), ROWS * BUNDLES)
        offset, fat = detail()
        self.assertEqual(fat.shape, (NU, NV))
        self.assertGreater(fat.max(), 0.8)
        grid = offset.reshape(NU, NV, 3)
        np.testing.assert_allclose(grid[:, 0], grid[:, -1], atol=1e-6)
        np.testing.assert_array_equal(grid[[0, -1]], 0.0)

    def test_cut_does_not_reconnect_neighboring_faces(self):
        sheet = Membrane()
        state = np.zeros(ROWS * BUNDLES, "i4")
        cracks = np.zeros((len(state), 4), "f4")
        i = sheet.ends[1, 12]
        state[i] = 1
        sheet.advance(state, cracks)
        self.assertFalse(sheet.faces[1, 11:13].any())
        self.assertTrue(sheet.faces[[0, 2]].all())
        survivors = sheet.faces.copy()
        state[i + ROWS] = 2
        sheet.advance(state, cracks)
        self.assertFalse((~survivors & sheet.faces).any())
        self.assertTrue(Membrane().faces.all())
