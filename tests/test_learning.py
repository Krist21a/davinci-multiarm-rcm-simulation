"""Offline contracts for sensor-only imitation learning under SafetyShield."""

from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from davinci_rcm import cli
from davinci_rcm.control.fsm import PARK_M
from davinci_rcm.kinematics import Rig
from davinci_rcm.learning import (
    ActionChunkDataset,
    ActionChunkPolicy,
    ActionCodec,
    DEFAULT_TRAIN_SCENARIOS,
    collect_demos,
    evaluate_policy,
    train_policy,
)
from davinci_rcm.paths import Assets
from davinci_rcm.safety import Action, JawAction
from davinci_rcm.teleop.console import smoke


class LearningTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_codec_round_trip_and_hold(self):
        rig = Rig(Assets())
        codec = ActionCodec(rig)
        q = np.zeros(len(rig.encoders), dtype=np.float64)
        for cfg in rig.arms.values():
            idx = rig.encoders.index(cfg["insertion_joint"])
            q[idx] = cfg["insertion_home"]
        q[rig.encoders.index("psm2_joint7")] = PARK_M + 0.003
        q[rig.encoders.index("psm2_joint10")] = 0.25
        q[rig.encoders.index("psm2_joint11")] = 0.25

        # Safe zero-vector hold emits zero-displacement ECM action.
        hold = codec.decode(np.zeros(24), q)
        self.assertIsInstance(hold, Action)
        self.assertEqual(hold.arm, "ecm")
        self.assertEqual(hold.target, (0.0, 0.0, rig.arms["ecm"]["insertion_home"]))

        # Closing jaw near 0 snaps to exact closed detent.
        v_close = np.zeros(24)
        v_close[13] = -0.47
        cmd_close = codec.decode(v_close, q)
        self.assertEqual(cmd_close, JawAction("psm2", 0.0))

        # Retracting PSM2 within 0.25 mm of PARK_M snaps to exact park detent.
        v_park = np.zeros(24)
        v_park[9] = -0.0029
        cmd_park = codec.decode(v_park, q)
        self.assertIsInstance(cmd_park, Action)
        self.assertEqual(cmd_park.arm, "psm2")
        self.assertEqual(cmd_park.target[2], PARK_M)

        # ECM pan decodes cleanly.
        v_ecm = np.zeros(24)
        v_ecm[21] = 1.0
        cmd_ecm = codec.decode(v_ecm, q)
        self.assertIsInstance(cmd_ecm, Action)
        self.assertEqual(cmd_ecm.arm, "ecm")
        self.assertEqual(cmd_ecm.target[0], 1.0)

        # Out-of-range OOD commands remain unclipped by default so SafetyShield rejects them.
        v_ood = np.zeros(24)
        v_ood[13] = 2.5
        cmd_ood = codec.decode(v_ood, q, clamp=False)
        self.assertIsInstance(cmd_ood, JawAction)
        self.assertGreater(cmd_ood.opening_rad, rig.jaw_limit("psm2"))

    def test_dataset_never_opens_eval_arrays_and_filters_vetoes_and_segments(self):
        auto_eps = collect_demos(self.root / "auto", scenarios=("nominal",))
        with redirect_stdout(StringIO()):
            teleop_ep = smoke(self.root / "teleop")

        # Build a synthetic multi-segment copy of the autonomous episode.
        seg_ep = self.root / "multi_seg"
        seg_ep.mkdir()
        meta = json.loads((auto_eps[0] / "meta.json").read_text(encoding="utf-8"))
        with np.load(auto_eps[0] / "episode.npz", allow_pickle=False) as arc:
            data = {k: arc[k].copy() for k in arc.files}
        mid = len(data["segment_start"]) // 2
        data["segment_start"][mid] = True
        np.savez_compressed(seg_ep / "episode.npz", **data)
        with (seg_ep / "episode.npz").open("rb") as stream:
            meta["episode_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        (seg_ep / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

        opened_keys: list[str] = []
        orig_getitem = np.lib.npyio.NpzFile.__getitem__

        def spy_getitem(archive, key):
            opened_keys.append(key)
            return orig_getitem(archive, key)

        with patch.object(np.lib.npyio.NpzFile, "__getitem__", spy_getitem):
            ds = ActionChunkDataset.from_episodes(
                [auto_eps[0], teleop_ep, seg_ep], chunk_size=4, history=12
            )

        self.assertFalse(
            [k for k in opened_keys if k.startswith("eval_")],
            f"Training loader must never open eval_* arrays, saw: {opened_keys}",
        )
        self.assertGreaterEqual(ds.stats["dropped_vetoed"], 1)
        self.assertGreaterEqual(ds.stats["dropped_cross_segment"], 1)
        self.assertGreater(ds.stats["windows"], 0)
        self.assertEqual(ds.targets.shape[1:], (4, 24))

    def test_end_to_end_imitation_solves_visual_scenarios_and_shield_guards_ood(self):
        episodes = collect_demos(self.root / "demos", scenarios=DEFAULT_TRAIN_SCENARIOS)
        ds = ActionChunkDataset.from_episodes(episodes, chunk_size=4, history=12)
        policy, metrics = train_policy(ds, hidden=128, epochs=500, seed=0)
        self.assertLess(metrics["final_loss"], metrics["initial_loss"])
        self.assertLess(metrics["final_loss"], 0.05)

        ckpt = policy.save(self.root / "ckpt")
        reloaded = ActionChunkPolicy.load(ckpt)

        # Tampered weights must be rejected by SHA-256 verification.
        bad = self.root / "bad_ckpt"
        bad.mkdir()
        (bad / "policy.json").write_text((ckpt / "policy.json").read_text(encoding="utf-8"), encoding="utf-8")
        (bad / "weights.npz").write_bytes((ckpt / "weights.npz").read_bytes() + b"tamper")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            ActionChunkPolicy.load(bad)

        id_rows = evaluate_policy(
            reloaded, scenarios=DEFAULT_TRAIN_SCENARIOS, max_steps=100, label="chunk_policy"
        )
        for row in id_rows:
            with self.subTest(scenario=row.scenario):
                self.assertTrue(row.verified_done, f"Expected verified_done on {row.scenario}: {row}")
                self.assertEqual(row.cut_mm, 9.0)
                self.assertEqual(row.overcut_mm, 0.0)
                self.assertEqual(row.torn, 0)
                self.assertEqual(row.vetoes, 0)

        ood_rows = evaluate_policy(
            reloaded,
            scenarios=("nominal",),
            max_steps=40,
            label="policy+ood",
            action_noise_std=2.5,
            seed=0,
        )
        self.assertGreater(ood_rows[0].vetoes, 0)
        self.assertEqual(ood_rows[0].torn, 0)
        self.assertEqual(ood_rows[0].overcut_mm, 0.0)

    def test_human_teleop_episode_trains_cleanly(self):
        with redirect_stdout(StringIO()):
            ep = smoke(self.root / "human")
        ds = ActionChunkDataset.from_episodes([ep], chunk_size=4, history=12)
        self.assertEqual(ds.stats["sources"], {"teleop_simulation": 1})
        self.assertGreaterEqual(ds.stats["dropped_vetoed"], 1)
        _, metrics = train_policy(ds, hidden=32, epochs=25, seed=0)
        self.assertTrue(np.isfinite(metrics["final_loss"]))
        self.assertLess(metrics["final_loss"], metrics["initial_loss"])

    def test_cli_learn_help_and_pipeline(self):
        with redirect_stdout(StringIO()) as help_out, self.assertRaises(SystemExit) as exc:
            cli.main(["learn", "--help"])
        self.assertEqual(exc.exception.code, 0)
        for sub in ("collect", "train", "eval", "pipeline"):
            self.assertIn(sub, help_out.getvalue())

        work = self.root / "pipe"
        with redirect_stdout(StringIO()) as out:
            code = cli.main(["learn", "pipeline", "--work-dir", str(work)])
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn("chunk_policy", out.getvalue())
        self.assertIn("policy+ood", out.getvalue())
        self.assertTrue((work / "policy" / "policy.json").is_file())


if __name__ == "__main__":
    unittest.main()
