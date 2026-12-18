# Visual stopping and coordinated cutting in a four-arm robot simulation

[中文](README.md) · [Three-arm replay](docs/BILATERAL_DEMO_V2_zh.md) · [34-second demo](docs/media/marked-four-arm-replay.mp4) · [Setup and architecture](docs/GETTING_STARTED.md) · [Preview notes](docs/RELEASE_0_10_0.md) · [Zenodo dataset](https://doi.org/10.5281/zenodo.25055325)

Can an endoscopic image establish that a deformable sheet has been cut far enough? When the view is obstructed or the sheet slackens, does active camera motion or bilateral retraction help the robot finish? This repository provides a CoppeliaSim Edu 4.10 scene, archived observations and a scorer for those questions.

**Markerless development.** In [Phase 4.6, trial 15](docs/PHASE4_MARKERLESS_zh.md#调镜续切第十五版), all four runs reached row seven, three severed all 18 central connections and two completed closed withdrawal and bilateral release. All 15 executed strokes were exact. The 0.1 mm run stopped at the final optical check after cutting. The run without a guide stopped before stroke four. The sheet had no printed markers and the scissors carried no tracking sphere. [Trial 14](docs/PHASE4_MARKERLESS_zh.md#调镜续切第十四版) remains the baseline with three of four verified completions.

**Marked baseline.** The [Phase 3 nine-row trial](docs/PHASE3_CLOSED_LOOP_zh.md) passed in all four runs across two marked coupon preparations. Both graspers held the sheet during four visually guided cuts. A fresh optical decision authorized closed withdrawal before both graspers released. Fixed and feedback retraction each completed two of two runs.

![Three instrument arms and one endoscope arm in the simulation](docs/overview_si_instruments.png)

Two patient-side manipulators (PSM1 and PSM3) retract a synthetic sheet. PSM2 carries the scissors. The endoscopic camera manipulator (ECM) provides working and review views. Software remote-center-of-motion constraints, articulated wrists, collision checks and a task state machine govern motion.

**Research scope.** The test sheet uses position-based dynamics (PBD). Its strain is a model quantity. Anatomical placement remains unresolved. These runs establish no real-tissue, clinical or hardware performance.

## Reproduce the comparison

Start with [v0.10.0](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v0.10.0). Open the standalone `three-arm-replay.html` asset in a browser to inspect jaw contact and regrasp from several angles. The viewer uses Chinese labels.

- The [mechanical replay](docs/BILATERAL_DEMO_V2_zh.md) reproduced all eight known cases. In [four new trials](docs/BILATERAL_HOLDOUT_V1_zh.md), two stopped at preload because the sheet did not follow PSM3 far enough.
- The [marked visual controller](docs/PHASE2_VISUAL_zh.md) used a separate printed hinge fixture and passed six development runs with late views at 6, 7 and 8 mm. Integration with the opposed-jaw contact model remains open.

Use PowerShell in a checkout containing `scripts/project.py`. The examples assume `python` selects Python 3.13. If you already have the project environment, you can use `.\.venv\Scripts\python.exe` instead.

```powershell
python -B scripts/project.py check-replay
python -B scripts/project.py report
```

Both commands use only Git files and the standard library. The first checks the frozen source dependencies and receipts. The second reconstructs the table below. Expect 52 scored slots and 0 wins, 11 ties and 1 loss for the combined policy relative to fixed under disturbances.

To install the pinned offline dependencies and run the offline tests, use the following commands. Tests require Lua 5.4. The [setup guide](docs/GETTING_STARTED.md) explains missing-data skips, strict testing and simulator-specific paths.

```powershell
python -B scripts/project.py setup
python -B scripts/project.py test
```

For optical and structural rescoring, [restore one block](docs/GETTING_STARTED.md#replay) from the public M7 archive first. To preview the robot without Python, open [the articulated scene](scenes/davinci_si_articulated_verified.ttt) in CoppeliaSim and press Play. The archived trials have separate protocols.

## What the experiments show

- **Marked M5-v4.** The same controller completed five registered cases on the marked hinge specimen. Each received a fresh visual target, an independent 9 mm structural score and a closed return with no additional damage. There was one trial per case. [Matrix and limits](docs/M5_V4_HINGE_CLOSED_LOOP_V3.md)
- **Marked M6.** Version 2 passed two of five cases. Version 3 passed both of its registered cases, including one large-relaxation recovery with three bilateral traction updates. The schedules differ. [Development record](docs/M6_HINGE_DEV.md)
- **Marked M7.** Four policies shared a starting state and disturbance within each block. Fixed disables optional corrective camera and traction actions. A verified completion requires a visual target, structural agreement, the registered quality checks and a closed return. [Protocol](config/task/m7_marked_hinge_v1.json) · [Paired outcomes](docs/M7_MARKED_HINGE_V1.md) · [Audit](validation/task/m7_marked_hinge_v1/audit.json)

| Condition | Fixed | Active view | Active traction | Both |
| --- | ---: | ---: | ---: | ---: |
| Nominal identity check | 1/1 | 1/1 | 1/1 | 1/1 |
| View bias | 3/3 | 2/3 | 3/3 | 2/3 |
| Large relaxation | 0/3 | 0/3 | 0/3 | 0/3 |
| Persistent occlusion | 0/3 | 0/3 | 0/3 | 0/3 |
| Moving occlusion | 0/3 | 0/3 | 0/3 | 0/3 |

The table counts verified completions per scored slot. The nominal block is excluded from paired comparisons. All 14 issued targets agreed with the independent structure check. The three seeds varied disturbances on one specimen. This comparison found no completion advantage for the combined rule and does not establish general reliability. In a separate engineering check the [fixed interface](validation/task/marked_fixed_identity_v2/decision.json) matched 13/13 trajectories, including nine refusals.

**The original markerless Q3 evaluation did not pass.** The combined rule issued no targets on 128 partially cut endpoints. At the 0.5 mm guide setting, the detector alone called 2/32 partial endpoints complete and recognized only 23/32 complete endpoints, below the required 26/32. A separate optical check blocked both incorrect calls. Q4 remains pending. [Q3 decision](validation/task/markerless_stage2_v1/s2q3_development_read_v1/decision.json) · [Qualification criteria](docs/S2C_Q_PLAN.md)

The [Phase 4 development record](docs/PHASE4_MARKERLESS_zh.md) separates early mechanically aimed trials from later cuts guided by noisy RGB-D images. Joint encoders and mechanical interlocks remain active. The scorer checks mesh nodes and broken connections independently. These runs reuse four mechanical setups and confer no qualification credit. [Research comparisons](docs/PHASE4_RESEARCH_COMPARISON_zh.md)

**Subsequent marked studies.** No proposed camera action qualified on the [seven archived inputs](validation/task/phase31_v1_optical_screen/decision.json). In the [incomplete traction batch](validation/task/phase32_receipt_summary_v2.json), one trial reached 9 mm and returned, but exceeded the registered late error limit. Five slots were never run. These studies leave M7 unchanged.

## Data and attribution

The [v1 dataset](https://zenodo.org/records/25055325) by Krist Abra is available under CC BY 4.0 and contains marked M7 and M5-v4/M6 arrays. Markerless model weights and the later seven-frame analysis bundle are outside that release. See [archive checksums and citation](docs/MARKED_BENCH_V1.md).

The project code is [MIT licensed](LICENSE). BodyParts3D anatomy is credited to the Database Center for Life Science under [CC BY 4.0](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html). Instrument and cannula meshes retain their [dVRK model](models/meshes/instrument/dvrk/LICENSE) and [cannula](models/meshes/cannula/dvrk/LICENSE) licenses. Tool limits use numerical parameters from [sawIntuitiveResearchKit](https://github.com/jhu-dvrk/sawIntuitiveResearchKit). The [Chinese README](README.md) documents asset provenance.
