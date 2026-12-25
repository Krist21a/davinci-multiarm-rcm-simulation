# Four-arm RCM simulation

[中文](README.md) · [Runnable examples](examples/README.md) · [34-second marked replay](docs/media/marked-four-arm-replay.mp4)

Two graspers, articulated scissors and an endoscope share a guarded simulation backend. Drive them from the keyboard, record RGB-D demonstrations or connect a policy through `MultiArmCutEnv`. The controller sees sensors and encoders. A separate scorer checks structural damage after the episode.

![Four arms docked at the foot of the table](docs/overview_si_instruments.png)

## Try it offline

Use Python 3.11+ in a virtual environment at the repository root. Start with an empty recording directory. No simulator, GPU or research archive is needed.

```sh
python -m pip install -e ".[dev]"
davinci doctor
davinci demo --all-scenarios
davinci teleop --offline --smoke --record recordings
davinci replay recordings/ep_0000
davinci bench report
```

The synthetic demo retains an expected task failure in `relax_large`. The keyboard smoke test deliberately triggers a safety veto. For interactive practice on Windows, use `StartTeleop.cmd --offline`. Live CoppeliaSim integration requires the `sim` extra and a dedicated instance. Live optics remain unverified.

## Guides in Chinese

- [Quickstart](docs/QUICKSTART.md) covers installation, standalone wheel assets and private simulator ports.
- [Architecture](docs/ARCHITECTURE.md) maps 48 encoders, guarded writes and the engine adapter.
- [Teleoperation and data](docs/TELEOP_AND_DATA.md) describes the keyboard, episode schema, integrity checks and HDF5/JSONL exports.
- [Embodied API and safety](docs/EMBODIED_ENV_AND_SAFETY.md) covers absolute commands, rollback, irreversible faults and scoring isolation.
- [Research findings](docs/RESEARCH_FINDINGS.md) explains historical results and how to reproduce them.

The historical M7 study verified 14 of 52 runs. Across 12 disturbed pairs the joint strategy had 0 wins, 11 ties and 1 loss against fixed control. The task uses a non-anatomical PBD coupon. Model strain does not measure tissue force. M3 anatomical localization remains blocked. No clinical safety claim is made.

The research branch `archive/research-2026` and tag `research-archive-2026` identify commit `1f5da80f`. The [marked replay dataset](https://doi.org/10.5281/zenodo.25055325) by Krist Abra is available under CC BY 4.0.

## Attribution

Project code, robot CAD and the original needle driver use the [MIT license](LICENSE). Third-party assets retain their own terms. [BodyParts3D](models/anatomy/source_patient_manifest.json), © The Database Center for Life Science, is used under [CC BY 4.0](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html). Selected surfaces were rescaled and repositioned, including changes to leg pose. See the dVRK [instrument sources](models/meshes/instrument/dvrk/SOURCE.json) and [license](models/meshes/instrument/dvrk/LICENSE), [cannula sources](models/meshes/cannula/dvrk/SOURCE.json) and [license](models/meshes/cannula/dvrk/LICENSE). Joint limits reference numerical parameters from [sawIntuitiveResearchKit](https://github.com/jhu-dvrk/sawIntuitiveResearchKit) under the cisst license.
