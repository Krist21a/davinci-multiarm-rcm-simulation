# Gallbladder scene assets

BodyParts3D, © The Database Center for Life Science licensed under [CC Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). [Database license](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html).

The section profiles, surface relief and centerline in `hepatobiliary.npz` are adaptations of BodyParts3D release 4.0. See [manifest](manifest.json) for archive and object digests and modifications. The simulator applies local retraction, resampling and procedural remeshing. The other soft tissues are synthetic. Retain attribution and describe changes when redistributing derived views.

The distal meshes in `visuals.npz` come from [JHU dVRK](https://github.com/jhu-dvrk/dvrk_model/tree/90472a933995acaa88d84eb5c58aeee4cd17e9f3/meshes/instruments) under the [MIT license](LICENSE.dvrk). See [upstream information and disclaimer](https://github.com/jhu-dvrk/dvrk_model/blob/90472a933995acaa88d84eb5c58aeee4cd17e9f3/README.md) and [input digests and transforms](mesh_index.json). The [contact atlas](contact.json) records simulated inner and outer surfaces ray-cast from these visual meshes. It has no physical calibration.

`encoders.json` contains the 48 simulated setup readings for the virtual dock. No live robot connection or patient imagery is used.
