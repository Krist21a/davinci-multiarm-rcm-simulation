# da Vinci RCM · Four-arm simulation

[![Offline CI](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](pyproject.toml)
[![License MIT](https://img.shields.io/badge/License-MIT-147D70)](LICENSE)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25055325.svg)](https://doi.org/10.5281/zenodo.25055325)

A surgical robotics and embodied AI research platform for guarded control and demonstration capture. Two graspers tension a coupon, curved scissors advance along the cut, and an endoscope supplies RGB-D. Drive the arms from the keyboard or connect a policy to the same safety layer.

**[Live interactive replay](https://krist21a.github.io/davinci-multiarm-rcm-simulation/)**　·　[Download offline HTML](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/download/v0.10.0/three-arm-replay.html)　·　[34-second video](docs/media/marked-four-arm-replay.mp4)　·　[Quickstart](docs/QUICKSTART.md)　·　[中文](README.md)

| Four arms docked at the foot of the table | Bimanual control · legacy practice console |
| :---: | :---: |
| [![Three patient-side manipulators and an endoscope](docs/overview_si_instruments.png)](docs/overview_si_instruments.png) | [![Historical endoscope view, keyboard mapping and assistant arm controls](docs/media/teleop-console.png)](docs/TELEOP_AND_DATA.md) |

**Watch a regrasp.** Open the live replay (or the downloaded HTML) in a browser. Choose **H · 正向试拉纠偏** (forward pull), jump to **PSM1 卸载退出** (release), then choose **PSM3 侧面** (side view). Watch the other grasper hold the sheet. This [v0.10.0 replay](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v0.10.0) contains 8 mechanical cases, 109 key moments and 350 original images. The legacy console above used model-assisted overlays. Recorded v1 RGB frames contain no overlays or scores.

## First run in three minutes

Activate a Python 3.11+ virtual environment in a full checkout and pick a column. The Windows console needs Tk, CoppeliaSim, `COPPELIASIM_ROOT` pointing to its installation, and free ports 25670 and 25690. On Windows, prefer Python 3.13 for editable installs in non-ASCII paths.

<table>
<tr><th>Offline · no simulator</th><th>Interactive · CoppeliaSim + Windows</th></tr>
<tr><td valign="top"><pre>python -m pip install -e .
davinci doctor
davinci demo</pre></td><td valign="top"><pre>python -m pip install -e ".[sim]"
davinci doctor
davinci teleop --record recordings</pre></td></tr>
</table>

- **Autonomous control**　The default synthetic episode takes 32 decisions and reports `9.0/9.0 mm` with `verified_done=True`. Run `davinci demo --all-scenarios` to see `relax_large` exhaust its recovery budget and stop at 3 mm.
- **Keyboard capture**　Windows users can also run `StartTeleop.cmd --record recordings`. Space runs or pauses, F9 toggles recording and F5 starts a new episode while paused. Live CoppeliaSim integration is experimental. Live optical completion remains unverified.
- **Headless recording**　Start with an empty directory. The key sequence deliberately issues one command before adequate support so you can inspect the veto.

```sh
davinci teleop --offline --smoke --record samples
davinci replay samples/ep_0000 --contact-sheet samples/frames.png
davinci bench report
```

## From robot motion to policy data

| Capability | What the implementation checks |
| --- | --- |
| [Kinematics](davinci_rcm/kinematics/) | Software remote centers of motion constrain all four shafts. EndoWrist supports 6-DOF forward and inverse kinematics. Wrist and jaw mesh matching precedes the instrument capability check. |
| [SafetyShield](davinci_rcm/safety/) | Joint limits, RCM drift, collisions, grip and damage gate each write. Missing readings veto the request. A staged command can roll back before time advances. A hazardous physical step locks the backend until reset. |
| [Vision and contact](davinci_rcm/control/fsm.py) | A 14-state FSM requires fresh visual evidence to close the scissors. It handles occlusion, regrasp, handover and slack. Lua models bilateral mesh contact and slip. The offline demo uses a synthetic fixture. |
| [Demonstration data](davinci_rcm/teleop/) | Column streams keep recording memory bounded as episodes grow. Atomic NPZ publication includes a SHA-256 digest, per-arm commit masks and pause boundaries. Export to HDF5 or a JSONL index. |
| [Embodied API](davinci_rcm/env/cut.py) | `MultiArmCutEnv` provides Gym-style `reset/step/close` over an engine-independent `SimBackend`. Choose a synthetic task, a fake backend or CoppeliaSim. Online reward reflects safety vetoes. Independent scoring happens after the episode. |

### Can a visible cut line prove that the material separated?

The [hidden damage test](tests/test_env.py) runs the same commands twice. In the second run it clears the hidden broken-edge set while preserving the visible dye. RGB, depth and all 48 encoders match byte for byte. Rewards, termination flags and safety decisions match too. Only `score_episode()` distinguishes **9 mm verified** from **0 mm incomplete**.

Asking for structural scores inside `control_context()` raises `TruthReadInControl`. The training loader opens only `obs_*` and `action` arrays, leaving `eval_*` untouched. Environment commands are absolute targets for one arm. Recorded actions are 24-dimensional requested increments. Check the [action conventions](docs/TELEOP_AND_DATA.md) before training.

## Explore the code

The detailed guides are in Chinese. Each Python example runs independently without CoppeliaSim.

| Guide | Example |
| --- | --- |
| [Quickstart](docs/QUICKSTART.md) | [Commands and expected results](examples/README.md) |
| [Architecture, encoders and adapters](docs/ARCHITECTURE.md) | [01 · RCM and wrist kinematics](examples/01_rcm_kinematics.py) |
| [Teleoperation and data](docs/TELEOP_AND_DATA.md) | [02 · Record and verify an episode](examples/02_teleop_record.py) |
| [Research findings and scoring](docs/RESEARCH_FINDINGS.md) | [03 · Run the visual cut FSM](examples/03_fsm_autonomous_cut.py) |
| [Embodied environment and safety](docs/EMBODIED_ENV_AND_SAFETY.md) | [04 · A policy loop with a veto](examples/04_embodied_env_policy.py) |

## Evidence and reproduction

**Did steering and retraction improve completion?** The marked M7 benchmark verified 14 of 52 episodes. Across 12 disturbed pairs, the combined strategy had **0 wins, 11 ties and 1 loss** against fixed control. Nine ties were joint failures. `davinci bench report` verifies and aggregates the [sealed receipts](validation/task/m7_marked_hinge_v1/) without replaying raw RGB-D.

**Visibility limited markerless recovery.** All four reused development setups completed a four-cut loop. Under asymmetric slack, the right grasp region was hidden in all 212 frames and 0/4 runs met the double-confirmation criterion. These development results do not establish generalization. [Study details](docs/RESEARCH_FINDINGS.md)

> The task uses a non-anatomical PBD coupon. Model strain does not measure tissue force. [M3 anatomical localization remains blocked](config/task/fascia_benchmark.json). No clinical safety claim is made.

The research branch [`archive/research-2026`](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/tree/archive/research-2026) and tag [`research-archive-2026`](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/tree/research-archive-2026) identify `1f5da80f`. The archive preserves the legacy scripts and checks for 195 pinned inputs ([verification guide](docs/RESEARCH_FINDINGS.md#如何复核)). Krist Abra published the [marked replay dataset](https://doi.org/10.5281/zenodo.25055325) under CC BY 4.0.

## Attribution

Project code, robot CAD and the original needle driver use the [MIT license](LICENSE). Third-party assets retain their own terms. [BodyParts3D](models/anatomy/source_patient_manifest.json), © The Database Center for Life Science, is used under [CC BY 4.0](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html). Selected surfaces were rescaled and repositioned, including changes to leg pose. See the dVRK [instrument sources](models/meshes/instrument/dvrk/SOURCE.json) and [license](models/meshes/instrument/dvrk/LICENSE), [cannula sources](models/meshes/cannula/dvrk/SOURCE.json) and [license](models/meshes/cannula/dvrk/LICENSE). Joint limits reference numerical parameters from [sawIntuitiveResearchKit](https://github.com/jhu-dvrk/sawIntuitiveResearchKit) under the cisst license.
