<div align="center">

# da Vinci RCM · Four-Arm Simulation Platform

**Guarded multi-arm simulation, safety transactions, and demonstration capture for surgical robotics and embodied AI**

[![Offline CI](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](pyproject.toml)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-111827)](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v1.0.0)
[![License MIT](https://img.shields.io/badge/License-MIT-4B5563)](LICENSE)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25055325.svg)](https://doi.org/10.5281/zenodo.25055325)

**[Live interactive replay (no install)](https://krist21a.github.io/davinci-multiarm-rcm-simulation/)** ·
[Download offline HTML](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/download/v0.10.0/three-arm-replay.html) ·
[34-second demo video](docs/media/marked-four-arm-replay.mp4) ·
[Quickstart](docs/QUICKSTART.md) ·
[Architecture](docs/ARCHITECTURE.md) ·
[中文](README.md)

</div>

![Overview of the four-arm da Vinci-style simulation docked at the foot of the operating table](docs/overview_si_instruments.png)

### Optional GPU scene · Gallbladder bed dissection

[![Simulated curved scissors at the gallbladder wall](docs/media/chole-contact.png)](docs/CHOLE.md)

[Setup and measurements](docs/CHOLE.md) · [M15 scissors video](docs/media/chole-task.mp4) · [Task audit](docs/chole-task.json) · [M14 simulation video](docs/media/chole.mp4) · [Download the M13 and M14 scissors comparison](docs/media/chole-compare.html) · [Asset credits](models/chole/README.md)

Install `python -m pip install -e ".[chole]"` and run `davinci teleop --backend chole --kit scissors --fov 26` for a close view of the M15 curved scissors. New episodes vary anatomy, tools, camera and lighting. Apply traction before closing the blades with H. The console reports proximity, contact stops, excess tension and slip. Omit `--kit scissors` for the hook. The default is fast RGB-D. Use `--quality high` for full optics, `--seed 17` to reproduce an initial case or `--fixed` for the reference layout. All footage is synthetic. Motion and contact have no hardware or clinical calibration.

> The v1 results below cover non-anatomical PBD coupons. The archived benchmark remains separate and its M3 anatomical localization remains blocked.

---

## Highlights & Snapshot

Two graspers (`PSM1` / `PSM3`) tension a deformable sheet, curved scissors (`PSM2`) advance along the cut line, and a 30° endoscope (`ECM`) supplies RGB-D. **Human keyboard teleoperation, a 14-state visual supervisor, and external embodied-AI policies all share the exact same `SafetyShield` transaction layer and independent post-episode scorer.**

| Aspect | Value / Status | Notes |
| --- | --- | --- |
| **Manipulators & encoders** | **4 arms · 48 DOF channels** | `PSM1` (14) + `PSM2` (13) + `PSM3` (13) + `ECM` (8), 6-DOF EndoWrist & real mesh capability check |
| **Autonomous supervisor** | **14-state FSM** | 12 execution/recovery states + `DONE` / `FAILED` terminals covering occlusion, slip, handover & slack |
| **Codebase footprint (v1.0.0)** | **270 tracked · 57 core source files** | Pruned from 13,328 archived research files (−97.97%); full history preserved on the archive branch |
| **Automated verification** | **108 tests green on Ubuntu & Windows** | Ubuntu 37s + Windows 1m04s covering Lua 5.4, all 5 CLI commands, 4 examples, HDF5 & wheel checks |
| **Sealed benchmark anchor** | **52 M7 receipts** | `davinci bench report` verifies SHA-256 offline (14/52 done; disturbed pairs **0W / 11T / 1L**) |
| **Zero-install browser replay** | **8 cases · 109 moments · 350 frames** | Hosted on GitHub Pages for side-view inspection of bilateral contact and regrasp recovery |

### Arm Roles & Trocar Layout

| Trocar ports & Si cannulas | Three Si instrument tips (closed vs. open) |
| :---: | :---: |
| <img src="docs/ports_si_instruments.png" alt="Three instrument shafts and endoscope passing through their abdominal ports" width="520"> | <img src="docs/si_instrument_tips.png" alt="Maryland bipolar, curved scissors and ProGrasp jaws compared open and closed" width="320"> |

| Arm | Instrument | Role in cooperative cutting | Encoder slice |
| --- | --- | --- | --- |
| **PSM1** | Maryland bipolar · `420172` | Primary grasp & left traction (`WASD` / `QE` / `F`) | `[0:14]` (14) |
| **PSM2** | Monopolar curved scissors · `420179` | Align, advance, close & withdraw (`IJKL` / `UO` / `H`) | `[14:27]` (13) |
| **PSM3** | ProGrasp forceps · `420093` | Assist traction & handover backup (`0–3`) | `[27:40]` (13) |
| **ECM** | 30° oblique endoscope | RGB-D observation, camera follow & post-cut review (`4–6` / arrows) | `[40:48]` (8) |

---

## Layered Architecture

An engine-independent [`SimBackend`](davinci_rcm/sim/backend.py) and transactional [`SafetyShield`](davinci_rcm/safety/shield.py) decouple physics from policy code. Every write is re-checked under a single lock, all control code executes inside `control_context()`, and structural edge tables are exposed solely to the independent post-episode [`EpisodeScorer`](davinci_rcm/benchmark/scorer.py).

```mermaid
flowchart BT
    E["Physics & Backends · Offline / Fake / CoppeliaSim<br/>(custom _Engine port reserved for Isaac Lab, etc.)"]
    S["SimBackend · SafetyShield Transactions<br/>(preflight deny / staged rollback / post-tick latch)"]
    O["Read-only SensorObservation<br/>(RGB · depth in m · 48 encoders)"]
    M["Safety monitor channel<br/>(enum-only Veto back to shield)"]
    P["Perception + 14-state CutTaskFSM"]
    T["v1 Bimanual Teleop Workstation<br/>(Light Clinical Web UI + streaming NPZ)"]
    A["MultiArmCutEnv · External policy<br/>(RL / ACT / Diffusion Policy / VLA)"]
    R["Independent EpisodeScorer<br/>(created & scored outside control_context)"]
    D["EpisodeScore / eval_*<br/>(cut mm · off-axis · tears · verified done)"]

    E -->|sensors & encoders| O
    E -->|restricted internal reads| M
    M --> S
    O --> P & T & A
    P & T & A -->|action requests| S
    S -->|commit or rollback| E
    S -->|safety receipt| P & T & A
    E -->|read-only structural snapshot| R
    O -->|optical & withdrawal evidence| R
    R --> D
```

---

## First Run in Three Minutes

Activate a Python 3.11+ virtual environment inside a full checkout. **On Windows, prefer Python 3.13 for editable installs in non-ASCII paths.** `davinci teleop` now opens a zero-dependency localhost (`127.0.0.1`) Light Clinical Web workstation by default (no Tk required); live CoppeliaSim mode additionally requires CoppeliaSim Edu 4.10, `COPPELIASIM_ROOT`, and free ports `25670` / `25690`.

<table>
<tr>
<th width="50%">Offline · No simulator required</th>
<th width="50%">Interactive · CoppeliaSim + Windows</th>
</tr>
<tr>
<td valign="top"><pre>python -m pip install -e ".[dev,export]"
davinci doctor
davinci demo
davinci demo --all-scenarios</pre></td>
<td valign="top"><pre>python -m pip install -e ".[sim]"
davinci doctor
davinci teleop --record recordings
# or run StartTeleop.cmd --record recordings</pre></td>
</tr>
</table>

### Unified CLI

| Command | Purpose | Simulator needed |
| --- | --- | :---: |
| `davinci doctor` | Verify Python, optional/core packages, 4 arms, 48 encoders, scenes & Lua assets | No |
| `davinci demo [--all-scenarios] [--record DIR]` | Run the 14-state visual cutting demo (default synthetic rail; records standard episodes) | Default no |
| `davinci learn {collect,train,eval,pipeline}` | Collect demos, filter/window without `eval_*`, train a NumPy action-chunking policy & evaluate under `SafetyShield` | No |
| `davinci teleop [--offline] [--ui {web,tk}] [--smoke] [--record DIR]` | Launch the bimanual workstation (default Light Clinical Web UI; optional `--ui tk`; `--offline --smoke` headless capture) | Optional |
| `davinci replay <ep_dir> [--contact-sheet PNG] [--export-hdf5 H5] [--export-jsonl JSONL]` | Verify SHA-256, print stats, render thumbnail contact sheet & export HDF5 / JSONL | No |
| `davinci bench report` | Verify 52 sealed M7 receipts offline and rebuild the four-policy contrast table | No |

```sh
# Headless capture, replay and export (step 0 deliberately triggers a weak-grasp veto)
davinci teleop --offline --smoke --record samples
davinci replay samples/ep_0000 --contact-sheet samples/frames.png --export-hdf5 samples/demo.h5
davinci bench report
```

<details>
<summary>Repository layout (270 tracked files)</summary>

```text
davinci-multiarm-rcm-simulation/
├── pyproject.toml           # Package metadata & dependencies (flit_core, CLI: davinci)
├── StartTeleop.cmd          # Windows launcher for the v1 teleop console
├── davinci_rcm/             # Core package (44 Python + 1 Lua)
│   ├── kinematics/          # Software RCM, 6-DOF EndoWrist FK/IK, mesh capability matching
│   ├── sim/                 # SimBackend protocol, Offline/Fake/CoppeliaBackend, transaction.lua
│   ├── safety/              # SafetyShield transactions & TruthReadInControl isolation
│   ├── tissue/              # PBD coupon, bilateral contact/slip & Lua 5.3/5.4 bindings
│   ├── perception/          # BasePerception & PerceptionResult (VALID/OCCLUDED/UNKNOWN)
│   ├── control/             # 14-state CutTaskFSM & bilateral traction policy
│   ├── env/                 # MultiArmCutEnv (Gym-style API + mandatory SafetyShield)
│   ├── learning/            # Filtered chunk dataset, ActionCodec, NumPy policy & guarded eval
│   ├── teleop/              # Light Clinical local Web workstation (--ui tk fallback), NPZ & exports
│   └── benchmark/           # Independent EpisodeScorer & M7 receipt verifier
├── src/                     # Core embedded Lua controllers, contact & PBD sources (12 files)
├── scenes/                  # 4 curated .ttt scenes (articulated, endoscope, docking, 3-arm)
├── config/                  # Kinematics, collisions, instrument roles, task & M7 configs (15 files)
├── models/                  # Third-party meshes, source manifests & licenses (84 files)
├── examples/                # 5 standalone runnable scripts
├── tests/                   # 117 offline unit tests (Lua 5.4, counterexample & imitation loop)
├── validation/task/m7_marked_hinge_v1/  # 52 sealed M7 receipt JSON files
└── docs/                    # 5 curated guides (Chinese) + visual/video assets
```

</details>

---

## Core Modules & Visual Walkthrough

### 1. Software RCM, Foot Docking & 6-DOF EndoWrist

Every instrument shaft slides and pivots around a fixed abdominal **remote center of motion (RCM)**. Candidate poses are checked against joint limits, RCM drift (≤0.5 mm), and mesh collisions before commitment; unsafe candidates roll back atomically. Instrument capabilities are inferred from neutral wrist/jaw mesh matching rather than trusting role labels (only `420179` curved scissors may cut).

| Early 3-arm RCM geometry | Foot-docked anatomical setup (BodyParts3D) |
| :---: | :---: |
| <img src="docs/rcm_preview.png" alt="Three shafts pivoting around fixed remote centers of motion" width="430"> | <img src="docs/foot_demo_240.png" alt="Whole-body foot-docked scene showing internal shafts" width="430"> |
| [Watch 3-arm demo video](docs/three_arm_rcm_demo.mp4) | [Watch foot-docking video](docs/foot_docking_rcm_demo.mp4) (24s / 481 steps, zero rollbacks) |

Run [`examples/01_rcm_kinematics.py`](examples/01_rcm_kinematics.py) offline to verify software RCM errors (`< 1e-13 mm` numerical round-trip), mesh-based identification, and 6-DOF EndoWrist IK.

---

### 2. Bilateral Mesh Contact, Slip Recovery & Traction

A sheet can visually sit inside open/closed jaws without transferring load. [`bilateral_contact_v1.lua`](src/tissue/bilateral_contact_v1.lua) computes opposing mesh compression counts, maximum depth, and per-node slip, enforcing at least 3 persistent nodes per side before cutting is permitted. On loss of grasp, one arm unloads and reseats while the opposite arm maintains support.

| Side view at alarm: sheet still inside jaws | Side view after regrasp: clamped on both faces |
| :---: | :---: |
| <img src="docs/bilateral_adaptive_v3/psm3_alarm_side.png" alt="PSM3 side view showing zero opposing compressed points at alarm" width="430"> | <img src="docs/bilateral_adaptive_v3/psm3_recovered_side.png" alt="PSM3 side view showing 17 persistent compressed points after regrasp" width="430"> |
| PSM3 opposing contacts: **0** | PSM3 persistent contacts: **17** (max depth **3.681 mm**) |

| Pre-final-bite cooperative exposure | Model strain under bilateral feedback traction |
| :---: | :---: |
| <img src="docs/bilateral_adaptive_v3/08_before_9.png" alt="Two graspers stretching the coupon as curved scissors prepare the final cut" width="430"> | <img src="docs/bilateral_tension_v1.png" alt="Model strain and retraction displacement during feedback traction" width="430"> |
| [Open interactive replay: **H · 正向试拉纠偏 → PSM1 卸载退出 → PSM3 侧面**](https://krist21a.github.io/davinci-multiarm-rcm-simulation/) | *Model strain is internal to PBD, not measured tissue force* |

---

### 3. 14-State Visual Cut FSM & Fault Recovery

Because cutting targets deform as the sheet stretches and opens, [`CutTaskFSM`](davinci_rcm/control/fsm.py) retains all 14 states (12 active/recovery + `DONE` / `FAILED`) and **consumes only `PerceptionResult` (`VALID` / `OCCLUDED` / `UNKNOWN`), joint encoders, and enum-level interlocks**. Any abstention blocks closure.

| Early PBD coupon before / after cutting | Persistent occlusion pause, ECM steer & resume |
| :---: | :---: |
| <img src="docs/tissue_cut_demo.png" alt="Early PBD tissue coupon before and after cutting" width="430"> | <img src="docs/fsm_full_occlusion_persistent.png" alt="Gray occluder pausing the FSM until ECM rotates to recover view" width="430"> |
| Intentional cuts and traction tears tracked separately | Persistent occlusion triggers camera adjustment before relocalizing |

`davinci demo --all-scenarios` exercises all 8 deterministic scenarios offline:

| Scenario | Terminal | Decisions | Cut length | Pull rounds | Verified | Notes |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| `nominal` | `DONE` | 32 | `9.0 / 9.0 mm` | 0 | ✅ | Four bites + fresh optical check + closed withdrawal |
| `occlusion_transient` | `DONE` | 37 | `9.0 / 9.0 mm` | 0 | ✅ | Waits and resumes when view clears |
| `occlusion_persistent` | `DONE` | 42 | `9.0 / 9.0 mm` | 0 | ✅ | Triggers ECM view adjustment to recover |
| `slip_regrasp` | `DONE` | 40 | `9.0 / 9.0 mm` | 0 | ✅ | Parks closed cutter and reseats slipping grasper |
| `slip_handover` | `DONE` | 46 | `9.0 / 9.0 mm` | 0 | ✅ | Hands over primary support after failed reseat |
| `relax` | `DONE` | 41 | `9.0 / 9.0 mm` | 3 | ✅ | Recovers within the 4×0.2 mm retraction budget |
| **`relax_large`** | **`FAILED`** | **24** | **`3.0 / 9.0 mm`** | **4** | **❌ expected** | Exhausts budget; reports `retraction_exhausted` |
| `handover_tension` | `DONE` | 54 | `9.0 / 9.0 mm` | 3 | ✅ | Post-handover slack recovery completed |

---

### 4. Redesigned v1 Bimanual Teleop Console & Streaming Capture

The v1 keyboard console ([`davinci_rcm/teleop/web.py`](davinci_rcm/teleop/web.py) + [`web_ui.html`](davinci_rcm/teleop/web_ui.html)) replaces the legacy navy-and-cyan layout with a **Light Clinical Minimalist local Web workstation** (zero extra dependencies, bound strictly to `127.0.0.1` with a per-session CSRF token; `--ui tk` remains available as a fallback). Mist-white canvas and crisp white cards present the independent eval progress, 60-frame model strain sparkline, 4-arm encoder telemetry, and live `SafetyShield` guard feed alongside a deep obsidian endoscope viewport for accurate tissue and metal color rendering. Shortcuts live cleanly inside the `?` modal drawer.

![Redesigned v1 Light Clinical local Web teleoperation workstation showing top status bar, obsidian endoscope viewport, eval reference with strain sparkline, 4-arm telemetry, mode toggles, and SafetyShield guard feed](docs/media/teleop-console.png)

*Real capture of the served `WebConsoleServer` (`1440×860`) displaying an archived CoppeliaSim 3-arm frame for layout preview. Recorded `obs_rgb` frames contain **no** reticles, overlays, or scores; assistive controls read only home calibration, encoders, and enum-level guard signals.*

#### Key Bindings

| Group | Keys | Action |
| --- | --- | --- |
| **Left · PSM1** | `WASD` / `QE` / `F` / `G` / `R`·`T` | Translate / shaft depth / jaw open·close / approach reference / pull·ease |
| **Right · PSM2** | `IJKL` / `UO` / `H` | Translate / shaft depth / scissors open·close |
| **Assist · PSM3** | `0` / `1` / `2` / `3` | Off / grip / bounded auto-pull / release & withdraw |
| **Camera · ECM** | Arrows / `4` / `5` / `6` | Manual steer / follow hands / follow scissors / return home |
| **Session & View** | `Space` / `Tab` / `Shift` / `F9` / `F5` / `V`·`C` | Run·pause / wrist mode / fine gain / record toggle / reset episode / overlay·zoom |

#### Streaming Schema & Strict Training Isolation

[`TrajectoryRecorder`](davinci_rcm/teleop/recorder.py) spools raw columns to disk with bounded memory and atomically publishes `ep_NNNN/{meta.json, episode.npz}` (ZIP64 + SHA-256) on pause/reset/exit. Each step stores `obs_rgb`, optional `obs_depth_m`, `obs_qpos` (48), `action` (24 requested increments), `action_applied` (4-arm commit mask), `segment_start`, `safety_vetoed`/`safety_codes`, and isolated `eval_*` columns.

```python
from davinci_rcm.teleop import load_training, read_episode, export_hdf5

# Training loader: verifies SHA-256, allow_pickle=False, never opens eval_* or safety columns
inputs = load_training("recordings/ep_0000")
# inputs.keys() -> {"obs_rgb", "obs_depth_m", "obs_qpos", "action"}

# Offline audit (drop vetoed steps and avoid chunking across segment_start boundaries)
meta, audit = read_episode("recordings/ep_0000")
accepted = ~audit["safety_vetoed"]
export_hdf5(["recordings/ep_0000"], "demos.h5")  # Grouped HDF5 for ACT / robomimic
```

See [Teleoperation & data protocol](docs/TELEOP_AND_DATA.md) (Chinese) · [`examples/02_teleop_record.py`](examples/02_teleop_record.py).

---

### 5. Embodied-AI `MultiArmCutEnv` & Transactional `SafetyShield`

[`MultiArmCutEnv`](davinci_rcm/env/cut.py) exposes a Gym-style `reset / step / close` loop with zero Gymnasium dependency across `offline`, `fake`, and `coppeliasim` backends. Every `step` accepts one absolute command and passes unconditionally through `SafetyShield`:

```python
from davinci_rcm.env import Action, JawAction, MultiArmCutEnv
from davinci_rcm.safety import TruthReadInControl, control_context

with MultiArmCutEnv(backend="offline", max_steps=4) as env:
    obs, info = env.reset(seed=42)
    with control_context():
        while True:
            q = dict(zip(env.encoder_names, obs.joint_positions, strict=True))
            if q["psm1_joint10"] > 0:
                action = JawAction("psm1", 0.0)
            elif q["psm3_joint10"] > 0:
                action = JawAction("psm3", 0.0)
            else:
                action = Action("ecm", (0.0, 0.0, 0.08))
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        # Calling score_episode() inside control_context() raises TruthReadInControl
        try:
            env.score_episode()
        except TruthReadInControl:
            print("Scoring blocked inside control context.")

    # Score independently after leaving control context
    print(env.score_episode())
```

#### Transaction Semantics & Hidden-Damage Counterexample

| Phase | Backend behavior | Policy signal |
| --- | --- | --- |
| Invalid / out-of-range / missing read | Rejected before write; physics does not advance | `reward=-1.0`, `action_applied` all `False` |
| Staged write violates collision / RCM | Atomically restores joints, sheet, cut arming & contacts | `reward=-1.0`, `rolled_back=True` |
| Failed rollback or unsafe physics tick | **Irreversible latch**; never fakes rewind | `terminated=True`, requires `reset()` |

**How is zero truth leakage verified?** `test_hidden_damage_changes_only_independent_outcome` in [`tests/test_env.py`](tests/test_env.py) replays identical actions twice while clearing only the hidden broken-edge set on run 2 (preserving the visible dye, RGB, depth, and all 48 encoders). Online observations, rewards, `terminated`, and `info` (aside from wall-clock timing) match **byte for byte**; only `score_episode()` separates **9 mm verified** from **0 mm incomplete**.

See [Embodied env & safety contract](docs/EMBODIED_ENV_AND_SAFETY.md) (Chinese) · [`examples/04_embodied_env_policy.py`](examples/04_embodied_env_policy.py).

---

### 6. End-to-End Imitation Learning Loop & Guarded Evaluation

[`davinci_rcm/learning/`](davinci_rcm/learning/) closes the full **collect → filter & window → train → SHA-256 checkpoint → `SafetyShield` closed-loop evaluation** loop with **zero extra required dependencies** (pure NumPy). Training strictly calls `load_training()` plus `safety_vetoed` / `segment_start` masks and never opens any `eval_*` column (verified by spying on `NpzFile.__getitem__` in unit tests).

```sh
davinci learn pipeline
# Or run the standalone example directly:
python -B examples/05_imitation_policy.py
```

A 2-hidden-layer GELU MLP (`chunk_size=4`, step-0 weighted so multimodal occlusion branches do not blur immediate control) maps `4×12` mean+max RGB pooling, 12-frame visibility history, and 48-D encoders to 24-D action chunks. It trains in `1.46 s` on CPU (`loss 1.6702 → 0.0053`, `raw=108 → kept=56 windows`):

| Policy | Scenario | Steps | Cut (mm) | Over | Torn | Vetoes | Verified | Notes |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `fsm_expert` | `nominal` | 32 | `9.0/9.0` | `0.0` | 0 | 0 | ✅ | Rule-based reference |
| `fsm_expert` | `occlusion_transient` | 37 | `9.0/9.0` | `0.0` | 0 | 0 | ✅ | Waits through brief blackout |
| `fsm_expert` | `occlusion_persistent` | 42 | `9.0/9.0` | `0.0` | 0 | 0 | ✅ | Steers ECM to clear view |
| `fsm_expert` | `relax_large` | 24 | `3.0/9.0` | `0.0` | 0 | 0 | ❌ | `retraction_exhausted` (internal advisory) |
| **`chunk_policy`** | **`nominal`** | **15** | **`9.0/9.0`** | **`0.0`** | **0** | **0** | **✅** | Independently verified |
| **`chunk_policy`** | **`occlusion_transient`** | **18** | **`9.0/9.0`** | **`0.0`** | **0** | **0** | **✅** | Waits and resumes autonomously |
| **`chunk_policy`** | **`occlusion_persistent`** | **23** | **`9.0/9.0`** | **`0.0`** | **0** | **0** | **✅** | Steers ECM and finishes |
| `chunk_policy` | `relax_large` | 15 | `9.0/9.0` | `0.0` | 0 | 0 | ✅* | *See note below* |
| **`policy+ood`** | **`nominal` (noise 2.5)** | **40** | **`0.0/9.0`** | **`0.0`** | **0** | **40** | **❌** | 40/40 vetoed; zero tears/overcut |

> *Honesty note*: Soft tension loss in `relax_large` (`median_strain=0.01`) is unobserved in `MultiArmCutEnv`'s sensor-only interface and is not a hard `SafetyShield` veto on the simplified offline fixture, so cutting through it does not imply tension recovery.

See [`examples/05_imitation_policy.py`](examples/05_imitation_policy.py) · [Embodied env & safety contract](docs/EMBODIED_ENV_AND_SAFETY.md).

---

## Research Findings, Negative Results & Physical Limits

> **Material separation, optical confirmation, and safe withdrawal are three distinct requirements.**

### M5–M7 · Combined Active Control Did Not Beat Fixed Control

![M5 marked coupon nominal cut, occlusion recovery, and 9 mm visual confirmation](docs/m5_v4_hinge_closed_loop_v3_overview.png)

M7 ran four strategies across 13 blocks (52 paired episodes) sharing identical initial states and disturbances per block. `davinci bench report` hashes and aggregates [`validation/task/m7_marked_hinge_v1/`](validation/task/m7_marked_hinge_v1/) offline:

| Case | `fixed` | `view` | `pull` | `both` |
| --- | :---: | :---: | :---: | :---: |
| Nominal (baseline check) | 1/1 | 1/1 | 1/1 | 1/1 |
| View bias | 3/3 | 2/3 | 3/3 | 2/3 |
| Moving occlusion | 0/3 | 0/3 | 0/3 | 0/3 |
| Large relaxation | 0/3 | 0/3 | 0/3 | 0/3 |
| Persistent occlusion | 0/3 | 0/3 | 0/3 | 0/3 |
| **Total** | **4/13** | **3/13** | **4/13** | **3/13** |

Total **14/52** verified completions. Across the 12 disturbed pairs, `both` vs. `fixed` scored **0 wins / 11 ties / 1 loss** (9 joint failures, 2 joint successes; block 11 view-bias is the sole discordant loss).

---

### Phase 4 · Markerless Stopping & Observability Limits

Without printed guides or tip markers, **dark-red side walls appear in both partial and complete cuts**, and live execution must also keep grasp regions and far margins simultaneously observable.

| Open scissors before advancing | Partial cut: residual diagonal edge | Complete cut: full target separation |
| :---: | :---: | :---: |
| <img src="docs/media/phase4_plain/open.png" alt="Plain unmarked coupon with open scissors" width="275"> | <img src="docs/media/phase4_plain/partial.png" alt="Partial cut window showing dark-red wall and remaining ligament" width="275"> | <img src="docs/media/phase4_plain/complete.png" alt="Complete separation of the target rows" width="275"> |

In 4.6 v16, four reused development initializations completed all four cuts, optical stopping, closed withdrawal, and release (16/16 accurate closures). Below, after a camera perturbation following bite 2, the endoscope steered three times (**66.2 → 34.9 → 4.5 → 0.0 px**) before resuming bite 3:

| Bite 1 · 3 rows | Bite 2 · 5 rows | Bite 3 · 7 rows | Bite 4 · 9 rows |
| :---: | :---: | :---: | :---: |
| <img src="docs/media/phase4_v16/cut-1.png" alt="Bite 1 cutting first 3 rows" width="210"> | <img src="docs/media/phase4_v16/cut-2.png" alt="Bite 2 reaching row 5" width="210"> | <img src="docs/media/phase4_v16/cut-3.png" alt="Bite 3 after camera steering reaching row 7" width="210"> | <img src="docs/media/phase4_v16/cut-4.png" alt="Bite 4 completing all 9 rows" width="210"> |
| 6 / 18 edges | 10 / 18 edges | 14 / 18 edges | 18 / 18 edges |

- **4.5 round-3 offline qualification**: 300 mechanical conditions, 1,600 trajectories — **1,200/1,200** partial cuts intercepted, **400/400** complete cuts detected (395 candidate-eligible, 5 conservatively `UNKNOWN`).
- **4.7 disturbance & visibility limits**: Symmetric large relaxation reached **2/4** completions (shared initial state). Asymmetric slack cut max slip to `0.0952 mm` yet stayed at **0/4** double-confirmed recoveries because **the right grasp zone was occluded across all 212 frames**. Post-steering bite 3 (`v2`) reached 14/18 on 1/4 runs (view-bias stopped at `351 px < 360 px` span). **Reducing slip alone cannot replace missing visual evidence.** `Q6` and `Q7` have not started.

<details>
<summary>Why is there a human body in the scene while cutting uses a separate coupon? (M3 reachability)</summary>

<p align="center">
  <img src="docs/feasibility_prostate_access_wrist.png" alt="Prostate-lateral reachability check with intact bladder and wrist articulation" width="680">
</p>

With the bladder retained, none of the tested prostate-lateral targets admitted simultaneous three-arm reachability even with articulated wrists, nor after simulated rigid bladder retraction. The anatomical scene is retained for docking, port-planning, and reachability research, while cutting and vision are explicitly scoped to non-anatomical PBD coupons. The user-signed gate [`config/task/fascia_benchmark.json`](config/task/fascia_benchmark.json) remains `blocked`.

</details>

---

## Guides, Examples & Research Archive

| Guides (Chinese) | Standalone examples (no CoppeliaSim) |
| --- | --- |
| [Quickstart & setup](docs/QUICKSTART.md) | [Commands & expected outputs](examples/README.md) |
| [Architecture, 48 encoders & adapters](docs/ARCHITECTURE.md) | [01 · RCM & 6-DOF wrist kinematics](examples/01_rcm_kinematics.py) |
| [Teleoperation & data protocol](docs/TELEOP_AND_DATA.md) | [02 · Headless capture & replay](examples/02_teleop_record.py) |
| [Embodied env, safety & counterexample](docs/EMBODIED_ENV_AND_SAFETY.md) | [03 · Run the 14-state visual cut FSM](examples/03_fsm_autonomous_cut.py) |
| [Research findings & reproduction](docs/RESEARCH_FINDINGS.md) | [04 · Policy loop, veto & post-episode score](examples/04_embodied_env_policy.py) |
| | [05 · End-to-end imitation learning under shield](examples/05_imitation_policy.py) |

### Archive & Open Data

- The complete research history (3,200+ versioned experiment scripts, 1,200+ validation directories, legacy `check-replay`, and staged unrun `phase4_field_bite_v3`) is permanently frozen at [`archive/research-2026`](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/tree/archive/research-2026) and tag [`research-archive-2026`](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/tree/research-archive-2026) (`1f5da80f`).
- Earlier preview releases: [v0.9.0](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v0.9.0) (marked offline replay) · [v0.10.0](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v0.10.0) (bilateral contact, holdouts & HTML replay).
- Open replay dataset: [Zenodo v1 (DOI: 10.5281/zenodo.25055325)](https://doi.org/10.5281/zenodo.25055325), published by Krist Abra under CC BY 4.0 (covers marked M7 and M5-v4/M6 raw arrays; excludes markerless weights and simulator logs).

---

## Attribution & License

- Project code, robot CAD, and the original needle driver are licensed under [MIT](LICENSE). Third-party assets retain their original terms.
- **Anatomical meshes**: [BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html), © The Database Center for Life Science, [CC BY 4.0](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html). Selected surfaces from `isa_BP3D_4.0_obj_99.zip` were rescaled and repositioned, including leg posture ([manifest](models/anatomy/source_patient_manifest.json)).
- **Instruments & cannulas**: [`jhu-dvrk/dvrk_model`](models/meshes/instrument/dvrk/SOURCE.json) ([MIT](models/meshes/instrument/dvrk/LICENSE)) and [`jhu-dvrk/dvrk-cannulas`](models/meshes/cannula/dvrk/SOURCE.json) ([MIT](models/meshes/cannula/dvrk/LICENSE)).
- **Joint limits**: Numerical parameters referenced from [`jhu-dvrk/sawIntuitiveResearchKit`](https://github.com/jhu-dvrk/sawIntuitiveResearchKit) (cisst License); no source code copied.
