"""Offline integration checks using the real CUDA solver and real off-screen GL."""

import json
from pathlib import Path
from threading import Event
import tempfile
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from zipfile import ZipFile
import numpy as np
import h5py
from davinci_rcm.safety import Action, JawAction, control_context
from davinci_rcm.safety.truth import TruthReadInControl
from davinci_rcm.teleop.controls import Input
from .backend import CholeBackend, CholeScorer, Settings
from .console import Console
from .records import metadata, training, export, replay
from .robot import Dock, KITS, identify
from .tissue import template, field
from .trace import trace
from .web import workstation, Operator


class Verification(unittest.TestCase):
    def test_stretched_layer_thins_and_wets_again_across_seam(self):
        from .surface import wp, init, laminate, NU, NV

        device = init()
        wall = template()["skin"]
        rest = wp.array(wall, dtype=wp.vec3, device=device)
        expanded = wp.array(wall * 1.29, dtype=wp.vec3, device=device)
        state = wp.zeros(NU * NV, dtype=wp.vec4, device=device)
        pressure = wp.zeros(NU * NV, dtype=float, device=device)

        def advance(p):
            wp.launch(laminate, NU * NV, inputs=[p, rest, pressure, state], device=device)
            return state.numpy().reshape(NU, NV, 4)

        initial = advance(rest)
        np.testing.assert_allclose(initial[..., 2], 1.0)
        stressed = advance(expanded)
        self.assertLess(np.median(stressed[..., 2]), 0.7)
        self.assertGreater(np.median(stressed[..., 3]), 0.06)
        np.testing.assert_allclose(stressed[:, 0], stressed[:, -1], atol=1.0e-5)
        released = advance(rest)
        np.testing.assert_allclose(released[..., 2], 1.0)
        self.assertTrue(np.all(released[..., 3] <= stressed[..., 3]))
        self.assertGreater(np.median(released[..., 3]), 0.05)

    def test_drop_pair_across_ring_and_species_isolation(self):
        from .surface import wp, init
        from .mechanics import cohere

        device = init()
        p = np.zeros((64, 4), "f4")
        v = np.zeros_like(p)
        p[[63, 0, 1, 2], 0] = [0.0, 0.5, 0.43, 0.41]
        p[[63, 0, 1], 3] = 7
        v[[63, 0, 1, 2], 3] = [2, 2, 1, 2]
        impulse = wp.zeros(len(p), dtype=wp.vec3, device=device)
        inputs = [wp.array(a, dtype=wp.vec4, device=device) for a in (p, v)]
        wp.launch(cohere, len(p), inputs=[*inputs, impulse], device=device)
        delta = impulse.numpy()
        self.assertGreater(delta[-1, 0], 0.0)
        np.testing.assert_array_equal(delta[1:-1], 0.0)
        np.testing.assert_allclose(delta[0], -delta[-1], atol=1.0e-8)

    def test_bridge_pulls_only_attached_bile_and_never_rejoins(self):
        from .surface import wp, init
        from .mechanics import neck

        device = init()
        state = np.array([[1, 0, 0, 51], [1, 0, 0, 51], [3, 0, 0, 54], [1, 0, 0, 46]], "f4")
        velocity = wp.array([[0.1, 0, 0, k] for k in (2, 1, 2, 2)], dtype=wp.vec4, device=device)
        links = wp.full(4, 1, dtype=int, device=device)
        wall = wp.zeros(1, dtype=wp.vec3, device=device)

        def update():
            drops = wp.array(state, dtype=wp.vec4, device=device)
            impulse = wp.zeros(4, dtype=wp.vec3, device=device)
            wp.launch(neck, 4, inputs=[drops, velocity, impulse, links, wall], device=device)
            return impulse.numpy()

        pull = update()
        self.assertLess(pull[0, 0], 0.0)
        np.testing.assert_array_equal(pull[1:], 0.0)
        np.testing.assert_array_equal(links.numpy(), [1, 0, 0, 0])
        state[:, 0] = 0.8
        np.testing.assert_array_equal(update()[1:], 0.0)

    def test_impact_wave_damps_and_stops_at_dry_boundary(self):
        from .surface import wp, init, LOCAL
        from .mechanics import ripple

        device = init()
        hit = np.zeros((LOCAL, LOCAL, 2), "i4")
        hit[80, 80, 1] = 4
        layer = np.zeros_like(hit, "f4")
        layer[75:86, 75:86, 1] = 0.08
        count = wp.array(hit.ravel(), dtype=int, device=device)
        bed = wp.array(layer, dtype=wp.vec2, device=device)
        wave = wp.zeros((LOCAL, LOCAL), dtype=wp.vec2, device=device)
        nxt = wp.empty_like(wave)
        for i in range(60):
            wp.launch(ripple, (LOCAL, LOCAL), inputs=[count, bed, wave, nxt], device=device)
            wave, nxt = nxt, wave
            if i == 0:
                self.assertLess(wave.numpy()[80, 80, 0], -0.05)
                np.testing.assert_array_equal(count.numpy(), hit.ravel())
                count.zero_()
            if i == 2:
                self.assertNotEqual(wave.numpy()[81, 80, 0], 0.0)
            if i == 13:
                np.testing.assert_array_equal(wave.numpy()[layer[:, :, 1] == 0], 0.0)
        self.assertLess(abs(wave.numpy()).max(), 0.0001)
        np.testing.assert_array_equal(bed.numpy(), layer)

    def test_break_span_frozen_at_crossing_and_clock_advances_once(self):
        from .solver import Body
        from .mechanics import fracture_step

        body = Body(Dock("hook").codes)
        body.tool[:2] = body.attachment[17]
        body.tool[6, 0] = 1.0
        body.probe.assign(body.tool)

        def substep(active):
            body._launch(
                fracture_step, body.nf, body.X, body.g_x, body.g_gi, body.g_gw, body.g_top,
                body.roots, body.g_rest, body.status, body.probe, active, body.bonds,
                body.front, body.fracture, body.severed, body.captured, body.bend, body.exposed,
            )
            return body.severed.numpy()

        substep(1)
        self.assertEqual(body.status.numpy()[17], 0)
        body.exposed.fill_(1)
        first = substep(1)
        self.assertEqual(body.status.numpy()[17], 1)
        np.testing.assert_allclose(first[17, :3], body.edge[17] - body.attachment[17], atol=1.0e-6)
        body.roots.assign(body.attachment + np.array([0, 0, -2], "f4"))
        np.testing.assert_array_equal(substep(0)[17], first[17])
        second = substep(1)
        np.testing.assert_array_equal(second[17, :3], first[17, :3])
        self.assertEqual((first[17, 3], second[17, 3]), (1, 2))

    def test_crosslink_cut_and_loss_of_support_are_distinct_and_permanent(self):
        from .mechanics import shear
        from .solver import Body
        from .tissue import ROWS

        body = Body(Dock("hook").codes)
        i = 17
        j = i + ROWS
        a = body.attachment[i] + body.fabric[i, 0] * (body.edge[i] - body.attachment[i])
        b = body.attachment[j] + body.fabric[i, 1] * (body.edge[j] - body.attachment[j])
        body.tool[:2] = (a + b) * 0.5
        body.tool[6, 0] = 1.0
        body.probe.assign(body.tool)

        def run(active):
            body._launch(
                shear, len(body.fabric), body.X, body.g_x, body.g_gi, body.g_gw, body.g_top,
                body.roots, body.status, body.probe, active, body.weave, body.cross, body.bend, body.caught_cross,
                body.exposed,
            )
            return body.cross.numpy()

        self.assertEqual(run(0)[i, 3], 0.0)
        self.assertEqual(run(1)[i, 3], 0.0)
        body.exposed.fill_(1)
        self.assertEqual(run(1)[i, 3], -3.0)
        state = np.zeros(body.nf, "i4")
        state[-1] = 2
        body.status.assign(state)
        latest = run(0)
        self.assertEqual(latest[-1, 3], -2.0)
        self.assertEqual(latest[i, 3], -3.0)
        np.testing.assert_array_equal(latest[latest[:, 3] < 0, :3], 0)

    def test_asymmetric_serosa_stays_attached(self):
        from .serosa import detail, NU, NV

        shift, lipid = detail()
        offset = shift.reshape(NU, NV, 3)
        np.testing.assert_allclose(offset[:, 0], offset[:, -1], atol=1.0e-6)
        np.testing.assert_array_equal(offset[[0, -1]], 0.0)
        np.testing.assert_array_equal(lipid[[0, -1]], 0.0)
        self.assertGreater(lipid.max(), 0.8)
        self.assertGreater(np.std(lipid - lipid[::-1]), 0.1)
        self.assertGreater(np.linalg.norm(shift, axis=1).max(), 0.7)

    def test_sheet_crack_grows_without_skinning_over_a_gap(self):
        from .membrane import Membrane, ROWS, BUNDLES

        membrane = Membrane()
        status = np.zeros(ROWS * BUNDLES, "i4")
        cracks = np.zeros((len(status), 4), "f4")
        idx = membrane.ends[0, 7]
        status[idx] = 1
        cracks[idx, 0] = 0.4
        membrane.advance(status, cracks)
        self.assertFalse(membrane.faces[0, 6:8].any())
        self.assertTrue(membrane.faces[1:].all())
        first = membrane.faces.copy()
        status[idx + ROWS] = 2
        membrane.advance(status, cracks)
        self.assertFalse(np.any(membrane.faces & ~first))
        self.assertTrue(membrane.removed > 0)

    def test_heat_spreads_and_cools_without_erasing_damage(self):
        from .reaction import Heat

        slab = Heat((36, 24), True)
        for _ in range(9):
            slab.add(np.array([[18, 0]]), 0.8, direct=True)
            slab.step()
        self.assertGreater(slab.temperature[18, -1], 0.0)
        self.assertEqual(slab.temperature[0, 0], 0.0)
        old = slab.converted.copy()
        for _ in range(130):
            slab.step()
        self.assertTrue(slab.idle)
        self.assertEqual(slab.temperature.max(), 0.0)
        self.assertGreater(old[18, 0], 0.75)
        self.assertTrue((slab.converted >= old).all())
        self.assertLessEqual(slab.converted.max(), 1.0)

    def test_residue_stays_on_the_contacting_leaf(self):
        from .reaction import Transfer

        film = Transfer()
        film.stamp(3, np.array([[0.1, 15.0, 0.2]]), (0.9, 0.3, 0.1, 0.0))
        self.assertGreater(film.atlas[3].max(), 0.45)
        self.assertEqual(film.atlas[4:].max(), 0.0)
        self.assertEqual(film.atlas[:3].max(), 0.0)
        np.testing.assert_allclose(film.atlas.max(axis=(1, 2)), film.sites)

    def test_thermal_history_only_changes_on_ticks(self):
        b, s, _ = self.open()
        for j, _ in enumerate(trace(b, "release"), 1):
            if j == 138:
                break
        r = s.score()
        self.assertGreater(r["removed_faces"], 100)
        self.assertGreater(r["bed_conversion"], 0.0)
        self.assertLessEqual(r["bed_conversion"], 0.431)
        self.assertGreater(r["residue"][3], 0.32)
        self.assertGreater(r["bubbles"], 0)
        self.assertGreater(r["lens_film"], 0.3)
        self.assertGreater(r["haze"], 0.6)
        before = b.observe()
        # The energy pulse is consumed by step(). A subsequent release is
        # legal, so use an actual tool collision to exercise post-write veto.
        dock = Dock("hook")
        from .robot import HOME

        q = dock.solve(1, dock.initial[1], HOME[0] + [-1.84, 3.0, 2.48])
        self.assertTrue(b.apply_action(Action("psm2", q)).rolled_back)
        np.testing.assert_array_equal(before.rgb, b.observe().rgb)
        for k in (
            "tick",
            "jaw_bulge_mm",
            "airborne_mm3",
            "bridge_length_mm",
            "crown_mark",
            "pole_pallor",
            "respiration_mm",
            "removed_faces",
            "thermal_peak",
            "residue",
            "bubbles",
            "bed_conversion",
            "scope_gain",
            "focus_mm",
            "plate_exposure",
            "haze",
            "lens_film",
            "smoke",
        ):
            self.assertEqual(s.score()[k], r[k])
        b.reset()
        d = CholeScorer(b).score()
        self.assertEqual(d["plate_exposure"], 0.0)
        self.assertEqual((d["haze"], d["lens_film"], d["scope_gain"]), (0.0, 0.0, 1.0))
        self.assertEqual(
            d["removed_faces"] + d["thermal_peak"] + d["bed_conversion"] + sum(d["residue"]), 0.0
        )

    def test_sensor_history_is_independent_of_render_frequency(self):
        from .follow import trace as camera_trace

        b, _, _ = self.open()

        def run(dense):
            b.reset()
            s = CholeScorer(b)
            for j, _ in enumerate(camera_trace(b, "follow"), 1):
                if dense:
                    b.observe()
                if j == 105:
                    break
            state = s.score()
            metrics = (
                "lens_film", "haze", "scope_gain", "smoke", "focus_mm", "plate_exposure",
                "bridge_length_mm",
            )
            return b.observe(), [state[k] for k in metrics]

        dense, left = run(True)
        sparse, right = run(False)
        self.assertGreater(left[0], 0.1)
        np.testing.assert_allclose(left, right, atol=5.0e-6)
        np.testing.assert_allclose(dense.depth_m, sparse.depth_m, atol=1.0e-5)
        self.assertLess(np.abs(dense.rgb.astype(float) - sparse.rgb).mean(), 0.4)

    def test_shutter_sweeps_rgb_but_depth_samples_the_current_pose(self):
        from .render import Live

        # Use the same 18 degree optical angle as the bite regression clip.
        b = CholeBackend(Settings("hook", 640, 1, True, 18, randomize=False, fast=False))
        self.addCleanup(b.close)
        b.reset()
        s = CholeScorer(b)
        original = Live.render
        reference = []

        def compare(scene, body, poses, jaw, damage, cam, shutter):
            frozen = (poses, jaw, cam, body.skin, body.floor_map[:, :, 0].copy())
            reference.append(original(scene, body, poses, jaw, damage, cam, frozen))
            return original(scene, body, poses, jaw, damage, cam, shutter)

        changed = {}
        for j, _ in enumerate(trace(b, "bite"), 1):
            if j not in (15, 80, 96):
                continue
            with patch.object(Live, "render", compare):
                moving = b.observe()
            rgb, z = reference.pop()
            np.testing.assert_array_equal(z, moving.depth_m)
            changed[j] = np.count_nonzero(abs(moving.rgb.astype(int) - rgb) > 2)
            self.assertEqual(s.score()["tick"], j)
            if j == 96:
                break
        # Whole-frame pan, stationary grasp with respiration, local release.
        self.assertGreater(changed[15], 3 * changed[96])
        self.assertGreater(changed[96], max(12, 10 * changed[80]))

    def test_optical_focus_changes_rgb_without_biasing_axial_depth(self):
        from .lens import ScopeResponse

        b, s, im = self.open()
        self.assertTrue(100.0 < s.score()["focus_mm"] < 180.0)
        with patch.object(ScopeResponse, "meter", lambda obj, *args: setattr(obj, "focus_mm", 65.0)):
            blurred = b.reset()
        np.testing.assert_array_equal(im.depth_m, blurred.depth_m)
        self.assertGreater(np.mean(abs(im.rgb.astype(float) - blurred.rgb)), 0.35)
        np.testing.assert_array_equal(im.rgb, b.reset().rgb)

    def test_conservative_two_phase_film(self):
        from .surface import wp, init, ready, spread, LOCAL

        device = init()
        rng = np.random.default_rng(457)
        grain = wp.array(ready(), dtype=float, device=device)
        shape = (LOCAL, LOCAL)
        h = wp.array(rng.normal(0.0, 2.4, (321, 321)).astype("f4"), dtype=float, device=device)
        # Include both species on the boundary, exercising the no-flux faces.
        src = rng.lognormal(-4.0, 1.7, shape + (2,)).astype("f4")
        src[src < 0.09] = 0
        ref = src.sum(axis=(0, 1), dtype=np.float64)
        a = wp.array(src, dtype=wp.vec2, device=device)
        b = wp.empty_like(a)
        for i in range(120):
            wp.launch(spread, shape, inputs=[a, h, grain, b], device=device)
            a, b = b, a
        out = a.numpy()
        self.assertGreaterEqual(out.min(), 0.0)
        self.assertTrue(np.isfinite(out).all())
        self.assertGreater(np.abs(src - out).mean(), 0.001)
        np.testing.assert_allclose(out.sum(axis=(0, 1), dtype=np.float64), ref, rtol=2.0e-6)

    def test_window_rise_wraps_the_seam_and_stops_at_metal(self):
        from .surface import wp, init, NU, NV
        from .mechanics import extrusion

        device = init()
        count = NU * NV
        # A free strip bordered by loaded crests, including the duplicated seam.
        axes = np.zeros((16, 3), "f4")
        axes[5:8] = np.eye(3)
        profile = np.full((4, 288, 161, 4), -8.0, "f4")
        # One solid rail in front of x=0.2. The rest of this chart is open.
        profile[1, 25, 80] = (0.21, 0.86, 1.0, 1.0)
        p = np.tile([0.2, 12.0, 0.0], (count, 1)).astype("f4")
        p[11 * NV + 3, 1] = 11.0
        depth = np.ones((NU, NV), "f4")
        depth[:, [0, 3, 4, -1]] = 0.0
        actor = np.zeros(count, "i4")
        actor[11 * NV + 4] = 2
        rise = wp.zeros(count, dtype=float, device=device)
        pos = wp.array(p, dtype=wp.vec3, device=device)
        args = [
            pos, wp.full(count, wp.vec3(1.0, 0.0, 0.0), dtype=wp.vec3, device=device),
            wp.array(depth.ravel(), dtype=float, device=device),
            wp.ones(count, dtype=float, device=device),
            wp.array(actor, dtype=int, device=device),
            wp.array(axes, dtype=wp.vec3, device=device),
            wp.array(profile.reshape(-1, 4), dtype=wp.vec4, device=device),
            rise, wp.empty_like(pos),
        ]
        wp.launch(extrusion, count, inputs=args, device=device)
        h = rise.numpy().reshape(NU, NV)
        np.testing.assert_array_equal(h[:, 0], h[:, -1])
        np.testing.assert_array_equal(h[[0, -1]], 0.0)
        self.assertGreater(min(h[11, 0], h[10, 3], h[10, 4]), 0.1)
        np.testing.assert_array_equal(h[11, 3:5], 0.0)

    def test_folds_respect_teeth_caps_and_seam(self):
        from .surface import wp, init, buckle, NU, NV

        device = init()
        skin = template()["skin"].copy()
        normal = np.zeros_like(skin)
        normal[:, 2] = 1.0
        p = wp.array(skin, dtype=wp.vec3, device=device)
        n = wp.array(normal, dtype=wp.vec3, device=device)
        buf = wp.empty_like(p)

        def depth(pressure, free):
            g = wp.full(NU * NV, float(pressure), dtype=float, device=device)
            u = wp.full(2, float(free), dtype=float, device=device)
            wp.launch(buckle, NU * NV, inputs=[p, n, p, g, u, buf], device=device)
            return (buf.numpy() - skin).reshape(NU, NV, 3)

        held = depth(0, 0)
        relaxed = depth(0, 1)
        np.testing.assert_allclose(depth(1, 0), 0.0, atol=1.0e-7)
        np.testing.assert_allclose(held[:, 0], held[:, -1], atol=3.0e-5)
        np.testing.assert_allclose(held[[0, -1]], 0.0, atol=1.0e-7)
        self.assertGreater(np.abs(held - relaxed).max(), 0.08)
        self.assertLess(np.abs(relaxed).max(), 0.046)

    def test_downhill_meniscus_is_material_bound(self):
        from types import SimpleNamespace
        from .injury import path_on_wall, NU, NV

        pos = template()["skin"]
        body = SimpleNamespace(skin=pos, normals=np.zeros_like(pos))
        paths = [path_on_wall(body, NU // 2 * NV + c) for c in range(0, NV, 13)]
        self.assertGreater(max(map(len, paths)), 3)
        for path in paths:
            x = pos[path]
            self.assertLessEqual(np.linalg.norm(np.diff(x, axis=0), axis=1).sum(), 3.251)
            self.assertTrue(np.all(np.diff(x[:, 2] + 0.316 * x[:, 1]) < 0.0))
            self.assertEqual(len(path), len(set(path)))

    def test_shed_and_reset(self):
        b, s, _ = self.open()
        rows = [s.score() for _ in trace(b, "spill")]
        counts = [r["meniscus_mm3"] for r in rows]
        bursts = np.where(np.diff(counts) < -0.05)[0]
        span = np.array([r["bridge_length_mm"] for r in rows])
        onsets = np.flatnonzero(np.diff(np.sign(np.r_[0.0, span])) > 0)
        # A new neck may be born before the previous drop detaches.
        self.assertTrue(np.isin(onsets, bursts + 1).all())
        self.assertTrue((span[bursts + 1] > 0.0).all())
        self.assertGreater(max(t["bridge_count"] for t in rows), 1)
        self.assertGreater(span.max(), 2.0)
        self.assertEqual(span[-1], 0.0)
        self.assertTrue(all(span[j + 2] > span[j] for j in onsets))
        self.assertGreater(len(bursts), 4)
        self.assertGreater(len(set(np.diff(bursts))), 1)
        for r in rows:
            if sum(r["emitted_packets"]) == 0:
                continue
            self.assertGreaterEqual(r["meniscus_mm3"], 0.0)
            self.assertGreaterEqual(min(r["film_mm3"]), 0.0)
        b.reset()
        r = CholeScorer(b).score()
        self.assertEqual(r["active_drops"] + r["wall_film_mm3"] + r["meniscus_mm3"], 0.0)
        self.assertEqual(r["bridge_length_mm"] + sum(r["airborne_mm3"]), 0.0)
        self.assertEqual(r["reservoir_mm3"], rows[0]["reservoir_mm3"])
        self.assertEqual((r["pressure_ratio"], r["rest_loss_mm3"], r["bridge_count"]), (1, 0, 0))

    def open(self, kit="hook", practice=True):
        b = CholeBackend(Settings(kit, 480, 1, practice, randomize=False, fast=False))
        self.addCleanup(b.close)
        obs = b.reset()
        return b, CholeScorer(b), obs

    def test_compliant_projection_moves_only_the_cavity(self):
        from .surface import wp, init
        from .lumen import fan, volume
        from .mechanics import cavity_gradient, partial_sum, enclose

        device = init()
        data = template()
        inner = data["inner"]
        nodes = np.unique(inner)
        n = len(nodes)
        offset, edges = fan(inner, len(data["x"]))
        initial = volume(data["x"], inner)
        start = data["x"].copy()
        start[nodes] *= 1.001
        x = wp.array(start, dtype=wp.vec3, device=device)
        ids = wp.array(nodes, dtype=int, device=device)
        offsets = wp.array(offset, dtype=int, device=device)
        neighbours = wp.array(edges, dtype=wp.vec2i, device=device)
        grad = wp.zeros(n, dtype=wp.vec3, device=device)
        terms = wp.zeros(n, dtype=wp.vec2, device=device)
        sums = wp.zeros(32, dtype=wp.vec2, device=device)
        target = wp.array([initial], dtype=float, device=device)
        wp.launch(cavity_gradient, n, inputs=[x, ids, offsets, neighbours, grad, terms], device=device)
        wp.launch(partial_sum, len(sums), inputs=[terms, sums], device=device)
        wp.launch(enclose, n, inputs=[x, ids, grad, sums, target], device=device)
        end = x.numpy()
        np.testing.assert_array_equal(end[data["outer"]], start[data["outer"]])
        self.assertLess(abs(volume(end, inner) - initial), 0.1 * abs(volume(start, inner) - initial))
        self.assertLessEqual(np.linalg.norm(end - start, axis=1).max(), 0.04001)

    def test_tooth_stick_slip_wetting_and_excised_wall(self):
        from .surface import wp, init
        from .mechanics import tooth_drag

        device = init()
        p = wp.zeros(1, dtype=wp.vec3, device=device)
        axes = wp.array(np.vstack([np.zeros(3), np.eye(3)]), dtype=wp.vec3, device=device)
        raw = wp.array([[-0.9, 0.0, 0.0]], dtype=wp.vec3, device=device)
        leaf = wp.array([1], dtype=int, device=device)
        crest = wp.array([1.0], dtype=float, device=device)
        holes = wp.zeros(1, dtype=int, device=device)
        film = wp.zeros(1, dtype=float, device=device)
        anchor = wp.zeros(1, dtype=wp.vec4, device=device)
        traction = wp.zeros(1, dtype=wp.vec3, device=device)
        offset = wp.zeros(1, dtype=float, device=device)

        def slide(y):
            p.assign(np.array([[0, y, 0]], "f4"))
            inputs = [p, axes, raw, leaf, crest, holes, film, anchor, traction, offset]
            wp.launch(tooth_drag, 1, inputs=inputs, device=device)
            return float(offset.numpy()[0])

        self.assertEqual(slide(0), 0)
        self.assertAlmostEqual(slide(0.1), 0.1, places=6)
        dry = slide(1)
        self.assertAlmostEqual(dry, 0.29, places=6)
        self.assertGreater(anchor.numpy()[0, 3], 0)
        self.assertLess(traction.numpy()[0, 1], 0)
        film.fill_(0.06)
        self.assertTrue(0 < slide(2) < dry)
        holes.fill_(1)
        self.assertEqual(slide(3), 0)
        for item in (raw, leaf, crest, anchor, traction):
            np.testing.assert_array_equal(item.numpy(), 0)

    def test_template(self):
        t = template()
        self.assertEqual(t["t"].shape, (3600, 4))
        self.assertEqual(len(t["rest"]), 1088)
        self.assertGreater(t["vol"].min(), 0)
        x, y, z = t["skin"].T
        self.assertGreater((z - field(x, y)).min(), 0)
        cell = t["t"]
        faces = np.vstack([np.delete(cell, i, axis=1) for i in range(4)])
        incidence = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)[1]
        self.assertEqual(incidence.max(), 2)
        self.assertEqual((len(t["outer"]), len(t["inner"])), (1160, 760))
        self.assertEqual(np.sum(incidence == 1), len(t["outer"]) + len(t["inner"]))

    def test_blender_leaves(self):
        from .bite import atlas, surfaces, sample, frames
        from .hardware import sign, transforms

        self.assertEqual(len(atlas()), 6)
        for kit in ("hook", "scissors"):
            dock = Dock(kit)
            poses = [dock.fk(i, q) for i, q in enumerate(dock.initial)]
            jaws = dock.default_jaws
            matrices = transforms(poses, dock.codes, jaws).transpose(0, 2, 1)
            for i in (0, 2):
                code = dock.codes[i]
                for n in (1, 2):
                    j = int(sign(code, n) < 0)
                    leaf = surfaces(code)[j]
                    frame = frames(poses[i], jaws[i], code)[j]
                    tr = matrices[5 * i + 2 + n]
                    np.testing.assert_allclose(tr[:3, :3], frame[1:].T, atol=2.0e-6)
                    np.testing.assert_allclose(tr[:3, 3], frame[0], atol=3.0e-6)
                    opened = frames(poses[i], 0.52, code)[j]
                    dist, _ = sample(template()["skin"], opened, leaf, 2 * j - 1)
                    self.assertFalse(np.any(dist > 0))
                    hits = leaf[..., 0] > -7.0
                    self.assertTrue(np.all(leaf[..., 1][hits] >= leaf[..., 0][hits] - 1.0e-5))
                    if code == "172":
                        continue
                    # A void inside a row with solid flanking rails.
                    hole = (
                        ~hits
                        & np.maximum.accumulate(hits, axis=1)
                        & np.maximum.accumulate(hits[:, ::-1], axis=1)[:, ::-1]
                    )
                    y, z = np.nonzero(hole)
                    self.assertGreater(len(y), 300)
                    xyz = np.column_stack([np.full_like(y, 2 * j - 1), 10.0 + 0.04 * y, -3.2 + 0.04 * z])
                    gap, _ = sample(xyz @ frame[1:] + frame[0], frame, leaf, 2 * j - 1)
                    self.assertTrue(np.all(gap == -8.0))

    def test_two_sided_bite_and_recovery(self):
        b, s, _ = self.open()
        r = []
        for _, d, _ in trace(b, "bite"):
            self.assertTrue(d)
            r.append(s.score())
        self.assertGreater(min(r[79]["leaf_hits"]), 3)
        self.assertGreater(r[52]["tooth_shear_mm"][0], 0.1)
        self.assertEqual(r[95]["tooth_shear_mm"][0], 0)
        self.assertLessEqual(max(max(t["tooth_shear_mm"]) for t in r), 0.290001)
        self.assertGreater(r[79]["jaw_bulge_mm"][0], 0.18)
        self.assertLess(r[95]["jaw_bulge_mm"][0], 0.1)
        self.assertLess(r[-1]["jaw_bulge_mm"][0], 0.01)
        self.assertGreater(r[-1]["jaw_bulge_mm"][1], 0.18)
        self.assertLessEqual(max(max(t["jaw_bulge_mm"]) for t in r), 0.380001)
        self.assertGreater(r[79]["pole_depth_mm"][0], r[52]["pole_depth_mm"][0] + 0.04)
        self.assertLess(r[95]["pole_depth_mm"][0], 0.1)
        # After release the wall recovers its shape first. Optical marks
        # fade more slowly, while the opposite jaw stays engaged.
        self.assertGreater(r[95]["crown_mark"][0], 0.2)
        self.assertGreater(r[95]["pole_pallor"][0], r[95]["crown_mark"][0])
        self.assertLess(r[-1]["pole_pallor"][0], 0.05)
        self.assertLess(r[-1]["crown_mark"][0], 0.01)
        self.assertGreater(r[-1]["pole_pallor"][1], 0.9)
        self.assertGreater(r[95]["pole_depth_mm"][0], r[-1]["pole_depth_mm"][0])
        b.reset()
        fresh = CholeScorer(b).score()
        self.assertEqual(fresh["crown_mark"], (0.0, 0.0))
        self.assertEqual(fresh["jaw_bulge_mm"], (0.0, 0.0))
        self.assertEqual(fresh["pole_pallor"], (0.0, 0.0))
        self.assertEqual(fresh["respiration_mm"], 0.0)
        self.assertEqual(r[-1]["leaf_hits"][:2], (0, 0))
        self.assertGreater(r[-1]["pole_depth_mm"][1], 0.4)
        self.assertEqual(r[-1]["gallbladder_perforations"], 0)

    def test_parallel_pull_retains_bilateral_support_until_tear(self):
        # With the cavity, parallel traction still engages both left leaves
        # at the time of the first tear. Slip alone need not release a grip.
        b, s, _ = self.open()
        for _, d, _ in trace(b, "prior_pull"):
            r = s.score()
            self.assertGreaterEqual(min(r["leaf_hits"][:2]), 3)
            self.assertGreater(r["contacts"][0], 0)
        self.assertGreater(r["slip_events"], 0)
        self.assertGreater(r["min_det"], .2199)
        self.assertEqual(r["limited_substeps"], 0)
        self.assertTrue(b.reset_required and r["torn"] > 0 and not d.allowed)

    def test_unsupported_patch_releases(self):
        b, s, _ = self.open()
        rows = []
        for _, d, _ in trace(b, "spread_pull"):
            r = s.score()
            rows.append(r)
            for k in range(2):
                if len(rows) >= 3 and all(min(z["leaf_hits"][2 * k : 2 * k + 2]) < 3 for z in rows[-3:]):
                    self.assertEqual(r["contacts"][k], 0)
        # Require a real transition through both grace ticks. An already
        # open jaw, or a trajectory with no loss of support, cannot pass.
        lost = next(i for i, row in enumerate(rows) if min(row["leaf_hits"][:2]) < 3)
        self.assertGreater(lost, 0)
        self.assertTrue(all(min(t["leaf_hits"][:2]) < 3 for t in rows[lost:lost + 3]))
        self.assertGreater(min(t["contacts"][0] for t in rows[lost:lost + 2]), 0)
        self.assertEqual(rows[lost + 2]["contacts"][0], 0)
        self.assertTrue(all(t["contacts"][0] == 0 for t in rows[lost + 2:]))
        self.assertGreater(r["contacts"][1], 0)
        self.assertGreater(r["slip_events"], 0)
        self.assertEqual(r["limited_substeps"], 0)
        self.assertTrue(b.reset_required and r["torn"] > 0 and not d.allowed)

    def test_sweep_reaches_rim_but_passes_through_opening(self):
        from .surface import wp, init, NU, NV
        from .kernels import pierce, pierce_rim
        from .wound import Wound

        device = init()
        # A planar material chart isolates the hole from the rear wall.
        u, v = np.indices((NU, NV)).reshape(2, -1)
        skin = np.stack([u - NU // 2, v - NV // 2, 0 * v], axis=1).astype("f4") * 0.2
        w = Wound()
        w.cut(skin, NU // 2 * NV + NV // 2, np.array([1.0, 0.0, 0.0]))
        w.update(skin, np.tile([0.0, 0.0, 1.0], (len(skin), 1)), np.ones((len(skin), 4)))
        wall = wp.array(skin, dtype=wp.vec3, device=device)
        mask = wp.zeros(len(w.removed), dtype=int, device=device)
        rim = wp.array(w.xyz, dtype=wp.vec3, device=device)
        faces = wp.array(w.contact, dtype=wp.vec4i, device=device)
        hit = wp.zeros(1, dtype=int, device=device)

        def sweep(y, edge):
            tool = np.zeros((7, 3), "f4")
            tool[:2, 1] = y
            tool[:2, 2] = 0.9, -1.8
            probe = wp.array(tool, dtype=wp.vec3, device=device)
            hit.fill_(len(skin))
            wp.launch(pierce, len(w.removed) // 2, inputs=[wall, probe, hit, mask], device=device)
            if edge:
                wp.launch(pierce_rim, w.solid, inputs=[rim, faces, probe, hit], device=device)
            return hit.numpy()[0] < len(skin)

        self.assertTrue(sweep(0.0, False))
        mask.assign(w.removed.astype("i4"))
        self.assertFalse(sweep(0.0, True))
        self.assertFalse(sweep(0.38, False))
        self.assertTrue(sweep(0.38, True))
        self.assertTrue(sweep(1.2, False))

    def test_cutting_a_wet_patch_detaches_the_neck_and_conserves_film(self):
        from .lumen import BILE
        from .surface import Body
        from .tissue import NU, NV
        from .mechanics import runoff

        body = Body(Dock("hook").codes)
        i = 108 * NV + 31
        tip = np.array([0.17, 0.26, 0.29])
        body.wound.cut(body.skin, i - 6, tip)
        body.update_wound()
        self.assertGreaterEqual(body.wound.level[i], 0.0)
        body.coat(i, 7)
        body.emit(body.skin[i], 2, np.zeros((2, 3)), anchor=i)
        body.update_sheen()
        self.assertGreater(body.sheen.ravel()[i], 0.0)
        self.assertEqual(np.count_nonzero(body.links), 2)
        body.wound.cut(body.skin, i, tip)
        body.update_wound()
        body.update_sheen()
        self.assertEqual(np.count_nonzero(body.links), 0)
        self.assertEqual(np.count_nonzero(body.drops[:, 3]), 2)
        self.assertEqual(body.sheen.ravel()[i], 0.0)
        self.assertEqual(body.sent[1], 9)
        missing = body.holes.numpy() != 0
        self.assertGreater(missing.sum(), 0)
        body.wet.assign(body.runoff)
        for _ in range(5):
            for src, dst in ((body.wet, body.next_wet), (body.next_wet, body.wet)):
                body._launch(runoff, NU * (NV - 1), src, body.g_area, body.surface, body.holes, dst)
        wet = body.wet.numpy()
        np.testing.assert_array_equal(wet[missing], 0)
        self.assertAlmostEqual(float(wet.sum()), 7 * BILE, places=6)

    def test_opening_changes_depth_and_survives_rollback(self):
        from .render import Live

        b = CholeBackend(Settings("hook", 960, 1, True, 18, randomize=False, fast=False))
        self.addCleanup(b.close)
        b.reset()
        s = CholeScorer(b)
        for j, (_, decision, _) in enumerate(trace(b, "spill"), 1):
            self.assertTrue(decision)
            if j == 145:
                break
        # Encoder reads may have already drawn the wound. Render a control with the same pose,
        # illumination, pigments and particles, retaining the intact topology.
        original = Live.render
        intact = []

        def compare(scene, *args):
            scene.wall_ids.write(scene.wall_faces)
            scene.rim_count = scene.rim_revision = 0
            with patch.object(scene, "update_rim", lambda w: None):
                intact.append(original(scene, *args))
            return original(scene, *args)

        with patch.object(Live, "render", compare):
            before = b.observe()
        state = s.score()
        self.assertEqual(state["gallbladder_perforations"], 1)
        self.assertGreater(state["rim_faces"], 0)
        self.assertGreater(state["rim_depth_mm"], 1.0)
        self.assertGreater(state["aperture_mm2"], 0)
        dz = before.depth_m - intact[0][1]
        self.assertGreater(np.count_nonzero(dz > 1e-5), 50)
        self.assertGreater(np.count_nonzero(dz < -1e-5), 50)
        goal = Dock("hook")
        q = goal.solve(1, goal.initial[1], goal.fk(0, goal.initial[0]).tip)
        self.assertTrue(b.apply_action(Action("psm2", q)).rolled_back)
        after = b.observe()
        np.testing.assert_array_equal(before.depth_m, after.depth_m)
        np.testing.assert_array_equal(before.rgb, after.rgb)
        for key in (
            "tick", "aperture_mm2", "rim_faces", "gallbladder_perforations", "pressure_ratio",
            "reservoir_mm3", "rest_loss_mm3", "discharge_mm3_s", "crosslink_failures", "bridge_count",
            "cavity_volume_mm3", "cavity_target_mm3", "wall_volume_mm3", "rim_depth_mm", "tooth_shear_mm",
        ):
            self.assertEqual(s.score()[key], state[key])

    def test_drain_changes_the_cage_only_after_the_opening(self):
        from .solver import Body

        original = Body.drain

        def run(coupled):
            snapshots = {}

            def compare(body):
                packets = original(body)
                if not coupled and packets:
                    # Disable both feedback paths without suppressing emission.
                    body.g_B.assign(body.data["B"])
                    body.goal.fill_(body.lumen.initial)
                if body.frame in (108, 109, 145, 211):
                    snapshots[body.frame] = (
                        body.skin.copy(), body.lumen.actual, body.lumen.relaxed,
                        body.loss * float(body.data["vol"].sum()),
                    )
                return packets

            with patch.object(Body, "drain", compare), CholeBackend(Settings("hook", 480, 1, True, 18, randomize=False, fast=False)) as b:
                for _, decision, _ in trace(b, "spill"):
                    self.assertTrue(decision)
            return snapshots

        active, control = run(True), run(False)
        for j in (108, 109):
            np.testing.assert_array_equal(active[j][0], control[j][0])
        for j in (145, 211):
            skin, volume, drained, wall_delta = active[j]
            self.assertGreater(np.linalg.norm(skin - control[j][0], axis=1).max(), 0.25)
            self.assertAlmostEqual(control[j][1] - volume, drained, delta=0.4)
            self.assertAlmostEqual(wall_delta, control[j][3], delta=0.15)

    def test_film_budget(self):
        b, s, _ = self.open()
        rows = []
        for _, d, _ in trace(b, "spill"):
            self.assertTrue(d)
            rows.append(s.score())
        r = rows[-1]
        self.assertEqual(r["active_drops"], 0)
        self.assertEqual(r["emitted_packets"], (315, 190))
        self.assertEqual((r["pressure_ratio"], r["reservoir_mm3"], r["discharge_mm3_s"]), (0, 0, 0))
        reserve = rows[0]["reservoir_mm3"]
        from . import DT

        initial = prior = rows[0]["cavity_target_mm3"]
        for t in rows:
            self.assertAlmostEqual(reserve - t["reservoir_mm3"], t["discharge_mm3_s"] * DT)
            reserve = t["reservoir_mm3"]
            self.assertAlmostEqual(t["cavity_volume_mm3"], prior, delta=0.05)
            prior = t["cavity_target_mm3"]
            self.assertAlmostEqual(initial - prior, rows[0]["reservoir_mm3"] - reserve, places=7)
        self.assertAlmostEqual(r["cavity_volume_mm3"], initial - 11.305, delta=0.01)
        self.assertEqual(rows[0]["aperture_mm2"], 0.0)
        opened = [t for t in rows if t["gallbladder_perforations"]]
        self.assertGreater(np.ptp([t["rim_depth_mm"] for t in opened]), 0.01)
        self.assertGreater(opened[0]["discharge_mm3_s"], opened[37]["discharge_mm3_s"])
        self.assertGreater(np.ptp([t["aperture_mm2"] for t in opened]), 0.01)
        self.assertEqual({t["rim_faces"] for t in opened}, {r["rim_faces"]})
        for t in rows:
            tracked = np.add(t["film_mm3"], t["airborne_mm3"])
            tracked[1] += t["wall_film_mm3"]
            loss = rows[0]["reservoir_mm3"] - t["reservoir_mm3"]
            self.assertAlmostEqual(t["rest_loss_mm3"], loss, places=7)
            self.assertAlmostEqual(tracked[1] + t["meniscus_mm3"], loss, delta=5e-6)
            np.testing.assert_allclose(
                tracked, np.multiply(t["emitted_packets"], [0.046, 0.0595]), atol=5e-6, rtol=0.0
            )
        self.assertGreater(max(t["meniscus_mm3"] for t in rows), 0.2)
        self.assertGreater(r["wall_film_mm3"], 0.5)
        self.assertGreater(min(r["film_mm3"]), 0.5)
        np.testing.assert_allclose(
            np.add(r["film_mm3"], [0.0, r["wall_film_mm3"]]),
            np.multiply(r["emitted_packets"], [0.046, 0.0595]),
            rtol=1.0e-5,
        )
        self.assertTrue(b.step(32))
        np.testing.assert_allclose(s.score()["film_mm3"], r["film_mm3"], atol=0.00005)
        b.reset()
        reset = CholeScorer(b).score()
        self.assertEqual(reset["film_mm3"], (0.0, 0.0))
        self.assertEqual((reset["aperture_mm2"], reset["rim_faces"]), (0.0, 0))

    def test_kit_and_four_arm_fk(self):
        for kit in KITS:
            d = Dock(kit)
            self.assertEqual(identify(kit), tuple("420" + x for x in d.codes))
            self.assertEqual(len(d.encoders(d.initial, d.default_jaws)), 48)
            q, j = d.decode(d.encoders(d.initial, d.default_jaws))
            for i, p in enumerate(q):
                np.testing.assert_allclose(p, d.initial[i], atol=1e-10)
                pose = d.fk(i, p)
                self.assertLess(d.drift(i, pose), 1e-9)
                np.testing.assert_allclose(pose.basis.T @ pose.basis, np.eye(3), atol=1e-9)

    def test_atlas_alignment(self):
        from .atlas_shape import atlas
        from .structures import build
        from .vessels import vascular
        from .tissue import NU, NV
        from .mesh import LIVER
        from .anatomy import sac
        from .mesh import grid
        from .tissue import LIFT

        a = atlas()
        self.assertEqual(a["radius"].shape, (111, 144))
        self.assertTrue(np.all(a["radius"] > 0.0))
        self.assertAlmostEqual(np.linalg.det(a["basis"]), 1.0, places=8)
        t = template()
        u, v = grid(NU, NV)
        base = sac(u, (v - 0.5) * 2 * np.pi, LIFT).reshape(-1, 3)
        self.assertGreater(np.linalg.norm(t["skin"] - base, axis=1).mean(), 0.45)
        for key in ("skin", "relax"):
            surface = t[key].reshape(NU, NV, 3)
            np.testing.assert_allclose(surface[:, 0], surface[:, -1], atol=1.0e-5)
        liver = next(part for part in build()[0].data if part[0, 8] == LIVER)
        x, y, z = liver[liver[:, 7] > 0.075, :3].T
        valid = (abs(x) < 34) & (abs(y) < 31)
        np.testing.assert_allclose(z[valid], field(x[valid], y[valid]), atol=4.0e-4)
        self.assertEqual(len(vascular()), 2)

    def test_paired_unpowered_probe(self):
        from .pair import compare

        result = compare()
        self.assertEqual(result["n"], 212)
        self.assertGreater(result["peak_samples"], 2)
        self.assertGreater(result["min_J"], 0.22)

    def test_macro_contact_and_rollback(self):
        b = CholeBackend(Settings("hook", 640, 2, True, 26, randomize=False, fast=False))
        self.addCleanup(b.close)
        b.reset()
        s = CholeScorer(b)
        for j, (_, decision, _) in enumerate(trace(b, "contact"), 1):
            self.assertTrue(decision)
            if j == 45:
                self.assertGreater(s.score()["bed_indent_mm"], 0.25)
            if j == 153:
                a = s.score()
                self.assertGreater(a["wall_samples"][1], 0)
                self.assertIn("near_wall", b.advisories)
                self.assertLessEqual(a["wall_residual_mm"], .01)
                self.assertGreater(a["surface_indent_mm"], 0.4)
                before = b.observe()
                goal = Dock("hook")
                q = goal.solve(1, goal.initial[1], goal.fk(0, goal.initial[0]).tip)
                self.assertTrue(b.apply_action(Action("psm2", q)).rolled_back)
                after = b.observe()
                for field_name in (
                    "tick",
                    "bed_indent_mm",
                    "wall_samples",
                    "surface_indent_mm",
                    "gallbladder_perforations",
                ):
                    self.assertEqual(s.score()[field_name], a[field_name])
                np.testing.assert_array_equal(before.depth_m, after.depth_m)
                np.testing.assert_array_equal(before.rgb, after.rgb)
        a = s.score()
        self.assertEqual((a["liver_bleed_events"], a["gallbladder_perforations"], a["cut"]), (0, 0, 0))
        self.assertEqual(a["wall_samples"][1], 0)

    def test_continued_pressure_stops_at_moving_wall_and_allows_retreat(self):
        from .benchmark import press

        for kit in KITS:
            with self.subTest(kit=kit):
                r = press(kit)
                self.assertGreater(r["stopped_ticks"], 20)
                self.assertLess(abs(r["actual_mm"]), 2.)
                self.assertLess(abs(r["creep_last_20_mm"]), .2)
                self.assertLess(r["peak_residual_mm"], .05)
                self.assertGreater(r["retreat_mm"], 12.)
                self.assertGreater(r["peak_indent_mm"], .5)
                self.assertEqual((r["final_samples"], r["perforations"]), (0, 0))

    def test_slack_even_with_both_graspers_cannot_cut(self):
        from .benchmark import trial

        for kit in KITS:
            with self.subTest(kit=kit):
                row = trial(kit, "slack", None)
                self.assertEqual((row["cut"], row["torn"], row["vetoes"]), (0, 0, 0))
                self.assertEqual(row["frames"], 353 if kit == "hook" else 628)
                self.assertFalse(row["verified"])

    def test_seed_reproducibility_reset_and_fast_preset(self):
        cfg = Settings("scissors", 480, 2, True, 26, seed=11)
        with CholeBackend(cfg) as b:
            self.assertEqual(b.settings.ss, 1)
            first = b.observe()
            self.assertEqual(CholeScorer(b).score()["episode_seed"], 11)
            second = b.reset()
            seed = CholeScorer(b).score()["episode_seed"]
            self.assertNotEqual(seed, 11)
            self.assertFalse(np.array_equal(first.joint_positions, second.joint_positions))
            self.assertFalse(np.array_equal(first.depth_m, second.depth_m))
            with control_context():
                self.assertIsInstance(b.advisories, tuple)
                with self.assertRaises(TruthReadInControl):
                    CholeScorer(b)
        with CholeBackend(cfg) as b:
            np.testing.assert_array_equal(b.observe().rgb, first.rgb)
            np.testing.assert_array_equal(b.observe().depth_m, first.depth_m)
            np.testing.assert_array_equal(b.reset().joint_positions, second.joint_positions)
            self.assertEqual(CholeScorer(b).score()["episode_seed"], seed)

    def test_surface_unloads(self):
        b, s, _ = self.open(practice=False)
        for _ in trace(b, "grasp"):
            pass
        a = s.score()
        self.assertGreater(a["fold_relaxation"][0], 0.999)
        self.assertEqual(a["fold_relaxation"][1], 0.0)
        self.assertEqual(a["contacts"][0], 0)

    def test_truth_and_lifetime(self):
        b, s, o = self.open()
        with control_context():
            with self.assertRaises(TruthReadInControl):
                s.score()
            with self.assertRaises(TruthReadInControl):
                b.scoring_channel()
        with self.assertRaises(ValueError):
            o.rgb.flags.writeable = True
        b.reset()
        with self.assertRaises(RuntimeError):
            s.score()

    def test_collision_rollback(self):
        b, s, o = self.open()
        dock = Dock("hook")
        goal = dock.fk(0, dock.initial[0]).tip
        q = dock.solve(1, dock.initial[1], goal)
        before = s.score()
        d = b.apply_action(Action("psm2", q))
        self.assertTrue(d.rolled_back)
        self.assertEqual(d.code, "collision")
        after = s.score()
        for k in ("clock_s", "contacts_mm", "volume_error", "cut", "pose_bounds", "active_drops"):
            self.assertEqual(before[k], after[k])
        obs = b.observe()
        for k in ("rgb", "depth_m", "joint_positions"):
            np.testing.assert_array_equal(getattr(o, k), getattr(obs, k))
        self.assertTrue(b.step())
        self.assertEqual(s.score()["tick"], 1)

    def test_limit_and_no_support(self):
        b, s, o = self.open(practice=False)
        self.assertEqual(s.score()["contacts"], (0, 0))
        self.assertEqual(b.apply_action(JawAction("psm2", 0.0)).code, "weak_grasp")
        self.assertEqual(b.apply_action(Action("ecm", (0.0, 0.0, 0.1))).code, "joint_limit")
        self.assertEqual(b.apply_action(JawAction("psm2", 0.3)).code, "joint_limit")
        for a in ("psm1", "psm3"):
            self.assertTrue(b.apply_action(JawAction(a, 0.058)))
        self.assertTrue(b.step())
        self.assertEqual(s.score()["contacts"], (20, 20))

    def test_pending_release_rejected(self):
        b, s, o = self.open()
        self.assertTrue(b.apply_action(JawAction("psm2", 0.0)))
        bad = b.apply_action(JawAction("psm1", 0.7))
        self.assertTrue(bad.rolled_back)
        self.assertEqual(s.score()["contacts"], (20, 20))
        self.assertTrue(b.step())
        self.assertEqual(s.score()["cut"], 0)
        self.assertTrue(b.apply_action(JawAction("psm1", 0.7)))
        self.assertEqual(s.score()["contacts"][0], 0)

    def test_crush_and_persistence(self):
        b, s, o = self.open()
        self.assertTrue(b.apply_action(JawAction("psm1", 0.0)))
        self.assertTrue(b.step(3))
        a = s.score()
        self.assertEqual(a["gallbladder_perforations"], 1)
        self.assertGreater(a["aperture_mm2"], 0.0)
        self.assertGreater(a["rim_faces"], 0)
        self.assertGreater(a["meniscus_mm3"], 0.0)
        self.assertEqual(a["active_drops"], 0)
        self.assertGreater(a["wall_film_mm3"], 0.0)
        self.assertTrue(b.step(5))
        self.assertGreater(s.score()["active_drops"], 0)
        self.assertTrue(b.step(120))
        self.assertEqual(s.score()["gallbladder_perforations"], 1)
        self.assertEqual(s.score()["active_drops"], 0)
        self.assertFalse(s.score()["verified_done"])

    def test_thermal_injury(self):
        b, s, o = self.open()
        for _, d, _ in trace(b, "injury"):
            self.assertTrue(d)
        z = s.score()
        self.assertEqual(z["liver_bleed_events"], 1)
        self.assertGreater(z["heat_ticks"], 0)
        self.assertGreater(z["gallbladder_perforations"], 0)
        self.assertFalse(z["verified_done"])

    def test_vessel_latches(self):
        b, s, _ = self.open()
        for label, name in [("duct", "common_duct"), ("critical", "artery")]:
            if label == "critical":
                b.reset()
                s = CholeScorer(b)
            for _ in trace(b, label):
                pass
            a = s.score()
            self.assertIn(name, a["critical_structure_injury"])
            self.assertTrue(b.reset_required)
            self.assertEqual(b.step().code, "reset_required")
            self.assertEqual(b.apply_action(JawAction("psm1", 0.55)).code, "reset_required")
            self.assertEqual(s.score()["tick"], a["tick"])

    def test_slip_and_volume_barrier(self):
        b, s, _ = self.open()
        for _, d, _ in trace(b, "slip"):
            self.assertTrue(d)
        a = s.score()
        self.assertEqual(a["contacts"][0], 0)
        self.assertGreater(a["min_det"], 0.2199)
        self.assertGreater(a["projected_substeps"], 0)
        self.assertGreater(a["limited_substeps"], 0)
        self.assertGreater(a["slip_events"], 0)
        self.assertEqual(b.apply_action(JawAction("psm2", 0.0)).code, "weak_grasp")

    def test_tear_latches(self):
        b, s, _ = self.open()
        rows = []
        for _ in trace(b, "tear"):
            rows.append(s.score())
        self.assertGreater(max(t["yielded"] for t in rows[:-1]), 5)
        warnings = [r["tick"] for r in rows if r["tension_warning"]]
        slides = [r["tick"] for r in rows if r["slip_events"]]
        self.assertLess(warnings[0], slides[0])
        self.assertLess(slides[0], rows[-1]["tick"] - 5)
        self.assertFalse(any(r["torn"] or r["liver_bleed_events"] for r in rows[:-1]))
        self.assertGreater(rows[-2]["crosslink_failures"][0], 0)
        self.assertTrue((np.diff([t["crosslink_failures"] for t in rows], axis=0) >= 0).all())
        self.assertTrue(all(a["max_damage"] <= b["max_damage"] for a, b in zip(rows, rows[1:])))
        self.assertLess(rows[-1]["split_range"][1], 0.31)
        self.assertGreater(s.score()["torn"], 0)
        self.assertGreater(s.score()["plate_exposure"], 0.0)
        self.assertEqual(s.score()["dissection_ratio"], 0.0)
        self.assertGreater(s.score()["liver_bleed_events"], 0)
        self.assertTrue(b.reset_required)

    def test_hook_guarded_release(self):
        b, s, _ = self.open()
        checkpoints = {}
        for j, (_, d, _) in enumerate(trace(b, "release"), 1):
            self.assertTrue(d)
            if j in (72, 138, 200, 288):
                checkpoints[j] = s.score()
        self.assertEqual(checkpoints[72]["cut"], 0)
        self.assertEqual(checkpoints[72]["plate_exposure"], 0.0)
        self.assertTrue(0.0 < checkpoints[138]["plate_exposure"] < checkpoints[200]["plate_exposure"])
        self.assertAlmostEqual(checkpoints[288]["plate_exposure"], 1.0, places=6)
        self.assertLess(checkpoints[138]["cut"], checkpoints[200]["cut"])
        self.assertFalse(checkpoints[200]["verified_done"])
        self.assertTrue(checkpoints[288]["released"])
        self.assertFalse(checkpoints[288]["verified_done"])
        self.assertTrue(s.score()["verified_done"])
        lo, hi = s.score()["split_range"]
        self.assertGreater(hi - lo, 0.1)

    def test_sleeve_joint_sweep_in_gl(self):
        import moderngl
        from . import HERE
        from .camera import window
        from .hardware import hardware, transforms
        from .mesh import INSULATION

        # Capture actual vertex shader output, including the tight inside
        # corner where an interpolated tube can invert or leave a gap.
        src = (HERE / "live.vert").read_text(encoding="utf8")
        sleeve = src[src.index("vec3 sleeve("):src.index("void main()")]
        code = (
            "#version 330\nuniform mat4 m[3];in vec3 p;out vec3 v;\n"
            + sleeve
            + "void main(){mat3 f;v=sleeve(m[0],m[1],m[2],p,f);gl_Position=vec4(v,1.);}"
        )
        dock = Dock("scissors")
        poses = [dock.fk(i, q) for i, q in enumerate(dock.initial)]
        (data, _), _ = hardware(dock.codes)
        rings = data[data[:, 8] == INSULATION, :3].reshape(-1, 49, 3)
        end = np.argmax(rings[:, 0, 1]) + 1
        with window((64, 64), False) as (_, ctx):
            program = ctx.program(vertex_shader=code, varyings=["v"])
            vbo = ctx.buffer(rings.tobytes())
            dst = ctx.buffer(reserve=rings.nbytes)
            vao = ctx.simple_vertex_array(program, vbo, "p")
            for pitch in range(-80, 81, 10):
                for yaw in range(-80, 81, 10):
                    q = dock.initial[1].copy()
                    q[3:] = np.deg2rad([0.8 * pitch - 0.2 * yaw, pitch, yaw])
                    p = poses[1] = dock.fk(1, q)
                    tr = transforms(poses, dock.codes, dock.default_jaws)
                    program["m"].write(tr[[15, 6, 7]].tobytes())
                    vao.transform(dst, mode=moderngl.POINTS)
                    v = np.frombuffer(dst.read(), dtype="f4").reshape(rings.shape)[:end]
                    a, b, c, d = v[:-1, :-1], v[1:, :-1], v[1:, 1:], v[:-1, 1:]
                    u, w = np.cross(b - a, c - a), np.cross(c - a, d - a)
                    self.assertGreater(np.min((u * w).sum(-1)), 0)
                    self.assertLess(np.max(np.linalg.norm(v[:, 0] - v[:, -1], axis=1)), 1e-5)
                    ring = v[0] - p.pitch
                    radial = ring - np.outer(ring @ p.shaft[:, 2], p.shaft[:, 2])
                    self.assertLess(np.max(abs(np.linalg.norm(radial, axis=1) - 3.94)), 1e-5)
            self.assertEqual(ctx.error, "GL_NO_ERROR")
            for obj in (vao, vbo, dst, program):
                obj.release()

    def test_curved_blades_retain_then_slice_one_strand(self):
        from . import shears
        from .solver import Body
        from .mechanics import fracture_step
        from .mesh import unit

        body = Body(Dock("scissors").codes)
        body.exposed.fill_(1)
        i = 17
        a, b = body.attachment[i], body.edge[i]
        z = unit(b - a)
        x = unit(np.cross([0.0, 1.0, 0.0], z))
        y = np.cross(z, x)
        body.tool[3:6] = x, y, z
        r, depth, angle = shears.profile()[12]

        def contact(prior, opening, offset):
            body.tool[2] = 0.5 * (a + b) - x * offset - y * r - z * depth
            body.tool[6] = 2 if opening < prior else 0, prior, opening
            body.tool[7] = shears.front(prior), shears.front(opening), 1.0
            body.probe.assign(body.tool)
            body._launch(
                fracture_step, body.nf, body.X, body.g_x, body.g_gi, body.g_gw, body.g_top,
                body.roots, body.g_rest, body.status, body.probe, 1, body.bonds,
                body.front, body.fracture, body.severed, body.captured, body.bend, body.exposed,
            )
            return body.status.numpy()[i]

        # Opening past the strand, closing outside, holding steady, capturing
        # a strand and sliding clear must all leave the connection intact.
        self.assertEqual(contact(angle - 0.03, angle + 0.03, 0), 0)
        self.assertEqual(contact(angle + 0.03, angle - 0.03, 1.2), 0)
        self.assertEqual(contact(0.39, 0.39, 0.41), 0)
        self.assertEqual(contact(0.39, 0.32, 0.41), 0)
        self.assertGreater(np.linalg.norm(body.bend.numpy()[i, :3]), 0.015)
        self.assertEqual(contact(0.32, 0.26, 1.7), 0)
        self.assertEqual(body.captured.numpy()[i, 0], 0)
        self.assertEqual(contact(0.26, 0.20, 1.7), 0)
        self.assertEqual(contact(0.20, 0.26, 0), 0)
        self.assertEqual(contact(0.26, 0.20, 0), 1)
        self.assertAlmostEqual(body.fracture.numpy()[i, 0], 0.5, places=4)

    def test_scissors_closure_only(self):
        from . import shears

        b, s, _ = self.open("scissors")
        previous = shears.OPEN
        cut_frames, bites, jumps = [], 0, []
        n = 0
        for commands, d, _ in trace(b, "release"):
            self.assertTrue(d)
            z = s.score()
            self.assertEqual(z["bubbles"] + z["thermal_peak"] + z["residue"][3], 0.0)
            self.assertEqual(z["lens_film"] + z["haze"] + z["smoke"], 0.0)
            current = next((a.opening_rad for a in commands
                            if isinstance(a, JawAction) and a.arm == "psm2"), previous)
            jumps.append(abs(current - previous))
            if previous > 0 and current == 0:
                bites += 1
            if z["cut"] != n:
                self.assertGreater(shears.front(current), shears.front(previous))
                self.assertGreater(current, 0.0)
                cut_frames.append(z["tick"])
            previous = current
            n = z["cut"]
        self.assertLessEqual(max(jumps), shears.MAX_STEP)
        self.assertGreater(len(cut_frames), 2 * bites)
        self.assertEqual((bites, n, z["torn"]), (10, z["total"], 0))
        self.assertTrue(z["verified_done"])

    def test_scissor_stroke_veto_reverse_and_stop(self):
        from . import shears

        b, s, before = self.open("scissors")
        veto = b.apply_action(JawAction("psm2", 0.0))
        self.assertEqual(veto.code, "actuator_refused")
        self.assertTrue(veto.rolled_back)
        self.assertEqual(s.score()["tick"], 0)
        for key in ("rgb", "depth_m", "joint_positions"):
            np.testing.assert_array_equal(getattr(b.observe(), key), getattr(before, key))
        dock = Dock("scissors")
        # Rotation around a stationary TCP can still sweep the open tips.
        q = dock.pivot_action(1, dock.initial[1], [0.64, 0, 0])
        self.assertIsNotNone(q)
        veto = b.apply_action(Action("psm2", tuple(q)))
        self.assertEqual(veto.code, "actuator_refused")
        self.assertTrue(veto.rolled_back)
        np.testing.assert_array_equal(b.observe().joint_positions, before.joint_positions)
        c = Console(b)
        self.addCleanup(c.close)

        def step(*events, paused=False):
            c.tick(Input(events=events, paused=paused))
            self.assertTrue(c.last.allowed)
            return c.motion.dock.decode(c.obs.joint_positions)[1][1]

        self.assertLess(step("h"), shears.OPEN)
        for _ in range(5):
            a = step()
        self.assertGreater(step("h"), a)
        still = step(paused=True)
        self.assertAlmostEqual(still, step())
        for i in range(24):
            a = step("h") if i == 0 else step()
        self.assertEqual(a, 0.0)
        self.assertEqual(c.score["cut"], 0)

    def test_blur_disarms(self):
        k = Operator(True)
        k.enable()
        k.press("space")
        k.release("space")
        k.press("h")
        self.assertIn("h", k.poll().events)
        self.assertIn("h", k.poll().events)
        k.blur()
        self.assertTrue(k.poll().paused)
        k.press("space")
        self.assertNotIn("h", k.poll().events)

    def test_jpeg_cannot_block_or_replace_new_snapshot(self):
        from .web import Store

        store = Store()
        rgb = np.zeros((8, 480, 3), "u1")
        store.update({"rgb": rgb, "chole": {"tick": 1}})

        def encode(image, fmt):
            self.assertEqual(fmt, "JPEG")
            self.assertTrue(store._lock.acquire(blocking=False))
            store._lock.release()
            if image[0, 0, 0] == 0:
                store.update({"rgb": rgb + 1, "chole": {"tick": 2}})
                return b"first"
            return b"second"

        with patch("davinci_rcm.sim.chole.web._encode_image", side_effect=encode) as mock:
            self.assertEqual(store.frame_bytes()[0], b"first")
            self.assertEqual(store.frame_bytes()[0], b"second")
            self.assertEqual(store.frame_bytes()[0], b"second")
            self.assertEqual(mock.call_count, 2)
        state = store.state_dict()
        self.assertEqual((state["seq"], state["chole"]["tick"]), (2, 2))

    def test_trim_commands(self):
        cfg = Settings("hook", 480, 1, randomize=False, fast=False)
        with CholeBackend(cfg) as b:
            c = Console(b)
            try:

                def tap(k):
                    c.tick(Input(frozenset(["shift"]), (k,)))
                    return c.motion.dock.decode(c.obs.joint_positions)[1]

                self.assertAlmostEqual(tap("f")[0], 0.048)
                self.assertAlmostEqual(tap("g")[0], 0.058)
                self.assertAlmostEqual(tap("1")[2], 0.048)
                self.assertAlmostEqual(tap("3")[2], 0.058)
                self.assertFalse(c.motion.returning)
                self.assertEqual(c.score["gallbladder_perforations"], 0)
                for _ in range(6):
                    tap("f")
                self.assertEqual(c.score["gallbladder_perforations"], 1)
            finally:
                c.close()

    def test_web_and_streams(self):
        cfg = Settings("hook", 480, 1, True, 34, randomize=False, fast=False)
        b = CholeBackend(cfg)
        self.addCleanup(b.close)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as dest:
            c = Console(b, dest)
            try:
                with workstation(cfg, Event()) as web:
                    web.keys.enable()
                    web.update(c.display(), paused=True)
                    html = urlopen(web.url).read().decode()
                    self.assertIn("胆囊床剥离", html)
                    self.assertIn("Shift + F / G", html)
                    self.assertIn("Shift + 1 / 3", html)

                    def send(code, event="down", token=web.token):
                        data = json.dumps(dict(code=code, type=event)).encode()
                        request = Request(web.url + "api/key", data, headers={"X-Davinci-Token": token})
                        with urlopen(request) as r:
                            return r.read()

                    with self.assertRaises(HTTPError):
                        send("Space", token="bad")
                    send("Space")
                    initial = c.obs
                    for code in (
                        "KeyR",
                        "KeyL",
                        "KeyH",
                        "Digit2",
                        "ArrowUp",
                        "Digit5",
                        "Tab",
                        "KeyI",
                        "KeyF",
                        "KeyH",
                    ):
                        send(code)
                        c.tick(web.keys.poll())
                        send(code, "up")
                        web.update(c.display())
                    self.assertEqual(c.last.code, "weak_grasp")
                    self.assertEqual(json.load(urlopen(web.url + "api/state"))["chole"]["tick"], 10)
                    send("ShiftLeft")
                    send("KeyF")
                    adjust = web.keys.poll()
                    self.assertIn("shift", adjust.held)
                    self.assertIn("f", adjust.events)
                    send("KeyF", "up")
                    send("ShiftLeft", "up")
                    self.assertEqual(urlopen(web.url + "api/frame").read()[:2], b"\xff\xd8")
            finally:
                c.close()
            ep = c.saved[-1]
            self.assertEqual(metadata(ep)["steps"], 10)
            self.assertEqual(metadata(ep)["camera"]["fov_deg"], 34)
            self.assertEqual(metadata(ep)["scene_version"], "M15")
            self.assertFalse(metadata(ep)["randomize"])
            self.assertIsNone(metadata(ep)["episode_seed"])
            self.assertEqual(metadata(ep)["quality"], "high")
            with np.load(ep / "episode.npz") as z:
                self.assertEqual(z["eval_proximity_mm"].shape, (10, 2))
                self.assertEqual(z["eval_load_ratio"].shape, (10,))
                self.assertEqual(z["eval_contact_stops"].shape, (10,))
                self.assertEqual(z["eval_bed_indent_mm"].shape, (10,))
                self.assertEqual(z["eval_leaf_hits"].shape, (10, 4))
                self.assertEqual(z["eval_crown_mark"].shape, (10, 2))
                self.assertEqual(z["eval_pole_pallor"].shape, (10, 2))
                self.assertEqual(z["eval_respiration_mm"].shape, (10,))
                self.assertEqual(z["eval_film_mm3"].shape, (10, 2))
                self.assertEqual(z["eval_airborne_mm3"].shape, (10, 2))
                self.assertEqual(z["eval_bridge_length_mm"].shape, (10,))
                self.assertEqual(z["eval_crosslink_failures"].shape, (10, 3))
                for key in ("bridge_count", "pressure_ratio", "reservoir_mm3", "discharge_mm3_s", "rest_loss_mm3"):
                    self.assertEqual(z[f"eval_{key}"].shape, (10,))
                self.assertEqual(z["eval_jaw_bulge_mm"].shape, (10, 2))
                self.assertEqual(z["eval_tooth_shear_mm"].shape, (10, 2))
                for key in ("cavity_volume_mm3", "cavity_target_mm3", "wall_volume_mm3", "rim_depth_mm"):
                    self.assertEqual(z[f"eval_{key}"].shape, (10,))
                for key in ("eval_aperture_mm2", "eval_rim_faces"):
                    self.assertEqual(z[key].shape, (10,))
                    np.testing.assert_array_equal(z[key], 0)
                self.assertEqual(z["eval_residue"].shape, (10, 4))
                self.assertEqual(z["eval_thermal_peak"].shape, (10,))
                for key in ("eval_scope_gain", "eval_lens_film", "eval_haze", "eval_focus_mm", "eval_plate_exposure"):
                    self.assertEqual(z[key].shape, (10,))
                self.assertTrue((z["eval_focus_mm"] > 0.0).all())
                np.testing.assert_array_equal(z["eval_plate_exposure"], 0.0)
            original = ZipFile.open

            def checked(z, name, *args, **kw):
                if str(name).startswith("eval_"):
                    raise AssertionError(name)
                return original(z, name, *args, **kw)

            with patch.object(ZipFile, "open", checked):
                frames = list(training(ep))
            np.testing.assert_array_equal(frames[0]["obs_rgb"], initial.rgb)
            self.assertEqual(frames[2]["action"][-2], 1)
            self.assertEqual(len(frames), 10)
            self.assertFalse(frames[-1]["action_applied"][1])
            with h5py.File(export(ep, Path(dest) / "episode.h5")) as h, np.load(ep / "episode.npz") as z:
                self.assertEqual(set(h.keys()), set(z.files))
                for key in z.files:
                    actual = h[key][:]
                    if actual.dtype.kind == "S":
                        actual = actual.astype("U64")
                    np.testing.assert_array_equal(actual, z[key])
            replay(ep, Path(dest) / "replay.mp4")


if __name__ == "__main__":
    unittest.main(verbosity=2)
