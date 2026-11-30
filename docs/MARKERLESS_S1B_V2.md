# Stage 1 optical reader v2

Offline development on the non-anatomical sheet. Nothing in this run authorizes
control, a stop decision, H1 generation or D_val scoring.

## Data boundaries

- `diagnose_s1b_v1.py` fixes the first four D_train indices in each guide stratum.
  Raw depths, weak labels and projected mesh rows are diagnostic targets only.
  `s1b_diag_v1/diagnostic.json` contains raw counts, not just pooled percentages.
- `cache_s1b_v2.py` caches the unchanged decoded RGB-D exposure and weak targets
  once for each camera. RGB-FK tissue training uses RGB only (zero fourth channel).
  File hashes bind the caches to the source captures and the completed acquisition audit.
- `train_slit_lip_tracker_v2.py` consumes the loaded reference and subsequent
  images from all 320 D_train episodes. Each epoch covers all four domains; each
  checkpoint receipt reports separate losses and the exact number of pairs by domain.
- `calibrate_conformal_stage1_v2.py` has a D_cal-only entry point. It verifies the
  final checkpoint, fit registration and measurement code. It reports maximum
  absolute residual per non-abstained trajectory, all reasons for abstention,
  and either a radius or no interval. There is no fallback to v1 weights or raw depth.

## What changed

The native-resolution decoder uses reference/current features, 192- and 384-pixel
skip connections, Gaussian heat targets (sigma 2 px), balanced positive/background
heat loss, and positive **and** negative visibility supervision. The reference
chart uses explicit, visibility-supervised material stations 0, 4, 8 and 13 on
both banks; the network does not receive station coordinates at inference.
The observed cutter must corroborate the entry end. Stations require bank, scale
and order evidence; missing or disconnected intervals do not get stretched to
13 mm. The current chart uses bidirectional flows with the original 1.5 px cutoff.
RGB-D also requires local, nonzero measured bank depths and a measured deeper
aperture. Missing aperture depths are not filled in.

## Cutter detector

`replay_s1c_train_labels.py` attaches shaft and pitch transforms to 16 D_train
episodes only after byte-identical original frame files and matching terminal
states. `train_s1c_features_v1.py` fits on visible projected features and writes
separate supervision counts. The `420179` reader uses the existing CAD fitter and
abstention checks. Its in-sample interface counts are neither independent accuracy
estimates nor occlusion confirmation. Features without positive depth-corroborated
labels (notably the pitch pin in this batch) are not demonstrated.

## Reproduction

Run in order in PowerShell; output paths are intentionally single-use. Existing
evidence is not overwritten. The label replay and cutter fit are independent of
the S1-B cache, fit and calibration once the diagnostic is complete.

```powershell
.\.venv-learn\Scripts\python.exe scripts/learn/diagnose_s1b_v1.py
.\.venv-learn\Scripts\python.exe scripts/learn/cache_s1b_v2.py
.\.venv-learn\Scripts\python.exe scripts/learn/train_slit_lip_tracker_v2.py
.\.venv-learn\Scripts\python.exe scripts/learn/calibrate_conformal_stage1_v2.py

.\.venv\Scripts\python.exe scripts/learn/replay_s1c_train_labels.py
.\.venv-learn\Scripts\python.exe scripts/learn/train_s1c_features_v1.py
```
