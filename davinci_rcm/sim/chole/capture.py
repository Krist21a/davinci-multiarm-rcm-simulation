"""Same train/eval split as M2, with optical settings and deformation telemetry."""

import json
import numpy as np
from davinci_rcm.teleop.schema import camera_info
from .records import Recorder as BaseRecorder
from . import SCENE_VERSION, resource

DEFORMATION = {
    k: ()
    for k in (
        "bed_indent_mm",
        "surface_indent_mm",
        "bed_lift_mm",
        "scope_gain",
        "focus_mm",
        "plate_exposure",
        "lens_film",
        "haze",
        "wall_film_mm3",
        "meniscus_mm3",
        "bridge_length_mm",
        "aperture_mm2",
        "rim_faces",
        "pressure_ratio",
        "reservoir_mm3",
        "discharge_mm3_s",
        "rest_loss_mm3",
        "rim_depth_mm",
        "cavity_volume_mm3",
        "cavity_target_mm3",
        "wall_volume_mm3",
        "max_damage",
        "yielded",
        "pool_height_mm",
    )
}
DEFORMATION.update(
    removed_faces=(), thermal_peak=(), bed_conversion=(), wall_conversion=(), bubbles=(), residue=(4,)
)
DEFORMATION.update(pole_depth_mm=(2,), leaf_hits=(4,), film_mm3=(2,), emitted_packets=(2,))
DEFORMATION.update(crown_mark=(2,), pole_pallor=(2,), respiration_mm=())
DEFORMATION.update(jaw_bulge_mm=(2,), airborne_mm3=(2,))
DEFORMATION.update(crosslink_failures=(3,), bridge_count=())
DEFORMATION.update(tooth_shear_mm=(2,))
DEFORMATION.update(exposed_fraction=(), lift_mm=(), lift_p10_mm=(), load_ratio=(),
                   contact_stops=(), travel_reduction=(), proximity_mm=(2,),
                   tension_warning=(), contact_limited=(), wall_residual_mm=(), bed_residual_mm=())


class Recorder(BaseRecorder):
    def __init__(self, root, backend, *, depth=True):
        super().__init__(root, backend, depth=depth)
        self.camera = camera_info(*self.cfg.size, fov_deg=self.cfg.fov_deg)
        self.extra.update({f"eval_{name}": (np.dtype("<f8"), shape) for name, shape in DEFORMATION.items()})

    def append(self, obs, vector, decision, score, applied, timestamp):
        before = self.steps
        super().append(obs, vector, decision, score, applied, timestamp)
        if self.steps == before:
            return
        try:
            for name in DEFORMATION:
                self._streams["eval_" + name].write(np.asarray(score[name], dtype="<f8").tobytes())
        except BaseException:
            self.abort()
            raise

    def _pack(self):
        super()._pack()
        path = self._stage / "meta.json"
        meta = json.loads(path.read_text(encoding="utf8"))
        atlas = json.loads(resource("manifest.json").read_text(encoding="utf8"))
        meta.update(
            scene_version=SCENE_VERSION,
            episode_seed=self.last_score["episode_seed"],
            randomize=self.cfg.randomize,
            quality="fast" if self.cfg.fast else "high",
            ss=self.cfg.ss,
            geometry_sha256=atlas["sha256"],
            attribution=atlas["credit"],
            jaw_atlas_sha256=json.loads(resource("contact.json").read_text())["sha256"],
            optics=("Single sample, shaded RGB and filmic mapping." if self.cfg.fast else
                    "Tissue focus, sleeve refraction and a finite shutter from adjacent ticks. RGB only."),
            simulation="XPBD bulk, viscoelastic tooth contact, fibre release and two-species capillary flow",
            depth_convention="Axial metres to opaque surface. Translucent film, fluid and plume excluded.",
        )
        path.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
        )
