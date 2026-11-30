"""Stage 1A (S1-A): Unprinted domain-randomized render twin, deterministic split stratification,
and dual-stream sensor corruption (stream_rgbd and stream_rgb_fk).

Protocol: config/learn/markerless_stage1_v1.json (REGISTERED).
Pure numpy/scipy offline rendering and simulation-twin config helper; no CoppeliaSim connection
at import time and zero modification to PBD mechanics or SimWorld control flow.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

LEARN_DIR = Path(__file__).resolve().parent
TASK_DIR = LEARN_DIR.parent / 'task'
REPO = LEARN_DIR.parents[1]
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from sim_world import SimWorld  # noqa: E402
from workspace import NU, NV  # noqa: E402

PROTOCOL_PATH = REPO / 'config' / 'learn' / 'markerless_stage1_v1.json'
GUIDE_STRATA = (0.0001, 0.0005, 0.0015, None)
ADVANCE_CHOICES = (0.002, 0.0025, 0.003, 0.0035, 0.004)
TARGET_CHOICES = (0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01)
TARGET_WEIGHTS = (1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0)
SCENARIO_CHOICES = ('nominal', 'occlusion_transient', 'slip_regrasp', 'relax')
SCENARIO_WEIGHTS = (4.0, 2.0, 1.0, 1.0)
ECM_ENVELOPE = dict(yaw=(-4.5, 4.5), pitch=(0.0, 4.5), insertion=(0.072, 0.088))
SPLIT_COUNTS = dict(D_train=320, D_cal=40, D_val=40, H1_holdout=100)


def _reject_nonfinite(constant):
    raise ValueError(f'non-finite JSON constant not allowed: {constant}')


def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def load_registered_protocol(path=PROTOCOL_PATH):
    """Load markerless_stage1_v1.json, verify REGISTERED status and all 8 parent SHA-256 digests."""
    raw = Path(path).read_bytes()
    proto = json.loads(raw.decode('utf-8'), parse_constant=_reject_nonfinite)
    if not isinstance(proto, dict) or not str(proto.get('status', '')).startswith('REGISTERED'):
        raise ValueError(f'protocol {path} must have REGISTERED status')
    refs = proto['references']
    checks = [
        (refs['scene'], refs['scene_sha256']),
        (refs['base_config'], refs['base_config_sha256']),
        (refs['tissue_lua'], refs['tissue_lua_sha256']),
        (refs['ground_truth_source'], refs['ground_truth_sha256']),
        ('config/learn/learned_perception_v1.json', refs['predecessors']['learned_perception_v1']),
        ('config/learn/visible_slit_weak_v1.json', refs['predecessors']['visible_slit_weak_v1']),
        ('config/learn/tip_marker_gate_confirm_v1.json', refs['predecessors']['tip_marker_gate_confirm_v1']),
        ('validation/task/m5_v4_hinge_closed_loop_v3/matrix.json',
         refs['predecessors']['m5_v4_hinge_closed_loop_v3_matrix']),
    ]
    mismatches = [rel for rel, expected in checks if sha256_file(REPO / rel) != expected]
    if mismatches:
        raise ValueError(f'protocol reference SHA-256 mismatch for: {mismatches}')
    return proto


def _split_seed(tag):
    return int.from_bytes(hashlib.sha256(tag.encode('utf-8')).digest()[:8], 'big')


def build_split_plan(proto=None):
    """Build deterministic episode-disjoint split plan with exact 25% guide_band_m strata."""
    counts = dict((proto or {}).get('splits_and_budget', {}).get('episode_counts', SPLIT_COUNTS))
    plan = {}
    for split, count in counts.items():
        if count % len(GUIDE_STRATA) != 0:
            raise ValueError(f'split {split} count {count} must be divisible by {len(GUIDE_STRATA)}')
        per_stratum = count // len(GUIDE_STRATA)
        strata = []
        for g in GUIDE_STRATA:
            strata.extend([g] * per_stratum)
        rng = np.random.default_rng(_split_seed(f'markerless_stage1_v1/strata/{split}'))
        perm = rng.permutation(count)
        plan[split] = [strata[int(i)] for i in perm]
    return plan


def sample_episode(split, index, proto=None, split_plan=None):
    """Deterministic per-episode parameters for (split, index) under markerless_stage1_v1."""
    plan = split_plan if split_plan is not None else build_split_plan(proto)
    if split not in plan:
        raise ValueError(f'unknown split {split!r}')
    if not (0 <= index < len(plan[split])):
        raise IndexError(f'episode index {index} out of range for split {split} (len={len(plan[split])})')
    seed = _split_seed(f'markerless_stage1_v1/{split}/{index}')
    rng = np.random.default_rng(seed)
    t_probs = np.asarray(TARGET_WEIGHTS, dtype=float)
    t_probs /= t_probs.sum()
    s_probs = np.asarray(SCENARIO_WEIGHTS, dtype=float)
    s_probs /= s_probs.sum()
    return dict(
        split=split,
        index=int(index),
        seed=int(seed),
        guide_band_m=plan[split][index],
        advance_m=float(rng.choice(ADVANCE_CHOICES)),
        target_length_m=float(rng.choice(TARGET_CHOICES, p=t_probs)),
        scenario=str(rng.choice(SCENARIO_CHOICES, p=s_probs)),
        yaw_deg=float(rng.uniform(*ECM_ENVELOPE['yaw'])),
        pitch_deg=float(rng.uniform(*ECM_ENVELOPE['pitch'])),
        insertion_m=float(rng.uniform(*ECM_ENVELOPE['insertion'])),
        appearance_seed=int(rng.integers(0, 2 ** 63)),
        rgbd_seed=int(rng.integers(0, 2 ** 63)),
        fk_seed=int(rng.integers(0, 2 ** 63)),
    )


def make_simworld_sheet_and_perception_cfg(guide_band_m):
    """Return validated (sheet_cfg, perception_cfg) for the unprinted Stage 1A twin."""
    sheet_cfg = {
        'seam_mode': 'surface',
        'ruler_print': False,
        'indexed_print': False,
    }
    if guide_band_m is not None:
        sheet_cfg['guide_band_m'] = float(guide_band_m)
    validated_sheet = SimWorld._check_sheet_cfg(sheet_cfg)
    perception_cfg = {
        'mode': 'shadow',
        'markers': False,
        'material_pattern': False,
        'exclude_tcp_marker': True,
    }
    return validated_sheet, perception_cfg


def _surface_triangles():
    """Return all 2*(NV-1)*(NU-1) triangles on the 14x24 surface-seam mesh with 0-based vertex IDs."""
    tris = []
    for j in range(NV - 1):
        for i in range(NU - 1):
            k00 = j * NU + i
            k10 = k00 + 1
            k01 = k00 + NU
            k11 = k01 + 1
            e00_10 = (min(k00, k10), max(k00, k10))
            e10_11 = (min(k10, k11), max(k10, k11))
            e00_11 = (min(k00, k11), max(k00, k11))
            e00_01 = (min(k00, k01), max(k00, k01))
            e01_11 = (min(k01, k11), max(k01, k11))
            tris.append(((k00, k10, k11), (e00_10, e10_11, e00_11)))
            tris.append(((k00, k11, k01), (e00_11, e01_11, e00_01)))
    return tris


_SURFACE_TRIS = _surface_triangles()
_NODE_UV_MAT = np.array([[float(i), float(j)] for j in range(NV) for i in range(NU)], dtype=np.float64)


def _bilinear_grid_noise(u, v, lattice, scale_u, scale_v):
    """Smooth periodic-free 2D value noise on material coordinates (u, v)."""
    gu = np.clip(u * scale_u, 0.0, lattice.shape[1] - 1.0001)
    gv = np.clip(v * scale_v, 0.0, lattice.shape[0] - 1.0001)
    iu = np.floor(gu).astype(np.int32)
    iv = np.floor(gv).astype(np.int32)
    fu = gu - iu
    fv = gv - iv
    su = fu * fu * (3.0 - 2.0 * fu)
    sv = fv * fv * (3.0 - 2.0 * fv)
    v00 = lattice[iv, iu]
    v10 = lattice[iv, iu + 1]
    v01 = lattice[iv + 1, iu]
    v11 = lattice[iv + 1, iu + 1]
    return (v00 * (1.0 - su) + v10 * su) * (1.0 - sv) + (v01 * (1.0 - su) + v11 * su) * sv


def render_unprinted_twin(rgb_raw, depth_raw, intr, cam_nodes, constraints, appearance_seed):
    """Render procedural unprinted tissue appearance onto visible sheet pixels only.

    Pixels occluded by nearer objects (e.g., instrument shaft, blades, or occluder spheres where
    depth_raw < z_tri - 0.0015) retain their exact rgb_raw bytes untouched.
    """
    rgb_raw = np.asarray(rgb_raw, dtype=np.uint8)
    depth_raw = np.asarray(depth_raw, dtype=np.float64)
    intr = np.asarray(intr, dtype=np.float64)
    cam_nodes = np.asarray(cam_nodes, dtype=np.float64)
    constraints = np.asarray(constraints, dtype=np.int64).reshape(-1, 3)
    H, W = rgb_raw.shape[:2]
    if depth_raw.shape != (H, W) or intr.shape != (4,) or cam_nodes.shape != (NV * NU, 3):
        raise ValueError('unexpected input shapes for render_unprinted_twin')

    w_i, h_i, f, far = float(intr[0]), float(intr[1]), float(intr[2]), float(intr[3])
    alive = {(int(min(a, b)), int(max(a, b))): bool(k) for a, b, k in constraints}

    z_nodes = cam_nodes[:, 2]
    safe_z = np.where(z_nodes > 1e-6, z_nodes, 1.0)
    uv_nodes = np.empty((NV * NU, 2), dtype=np.float64)
    uv_nodes[:, 0] = w_i * 0.5 - f * cam_nodes[:, 0] / safe_z
    uv_nodes[:, 1] = h_i * 0.5 - f * cam_nodes[:, 1] / safe_z

    z_buf = np.full((H, W), np.inf, dtype=np.float64)
    u_buf = np.zeros((H, W), dtype=np.float64)
    v_buf = np.zeros((H, W), dtype=np.float64)
    n_buf = np.zeros((H, W, 3), dtype=np.float64)
    hit_mask = np.zeros((H, W), dtype=bool)

    for (i0, i1, i2), (e0, e1, e2) in _SURFACE_TRIS:
        if not (alive.get(e0, False) and alive.get(e1, False) and alive.get(e2, False)):
            continue
        zt = z_nodes[[i0, i1, i2]]
        if not ((zt > 1e-4) & (zt < far)).all():
            continue
        uv = uv_nodes[[i0, i1, i2]]
        lo_x = max(0, int(math.floor(float(uv[:, 0].min()))))
        hi_x = min(W, int(math.ceil(float(uv[:, 0].max()))) + 1)
        lo_y = max(0, int(math.floor(float(uv[:, 1].min()))))
        hi_y = min(H, int(math.ceil(float(uv[:, 1].max()))) + 1)
        if hi_x <= lo_x or hi_y <= lo_y:
            continue
        vec1 = uv[1] - uv[0]
        vec2 = uv[2] - uv[0]
        det = vec1[0] * vec2[1] - vec1[1] * vec2[0]
        if abs(det) < 1e-9:
            continue

        yy, xx = np.ogrid[lo_y:hi_y, lo_x:hi_x]
        dx = xx + 0.5 - uv[0, 0]
        dy = yy + 0.5 - uv[0, 1]
        b = (dx * vec2[1] - dy * vec2[0]) / det
        c = (vec1[0] * dy - vec1[1] * dx) / det
        a = 1.0 - b - c
        inside = (a >= -1e-6) & (b >= -1e-6) & (c >= -1e-6)
        if not inside.any():
            continue

        inv_z = a / zt[0] + b / zt[1] + c / zt[2]
        z_tri = np.where(inside & (inv_z > 1e-9), 1.0 / np.maximum(inv_z, 1e-9), np.inf)
        z_sub = z_buf[lo_y:hi_y, lo_x:hi_x]
        better = inside & (z_tri < z_sub)
        if not better.any():
            continue

        p0, p1, p2 = cam_nodes[i0], cam_nodes[i1], cam_nodes[i2]
        n_tri = np.cross(p1 - p0, p2 - p0)
        n_norm = float(np.linalg.norm(n_tri))
        if n_norm < 1e-12:
            continue
        n_tri = n_tri / n_norm
        if float(n_tri @ ((p0 + p1 + p2) / 3.0)) > 0.0:
            n_tri = -n_tri

        m0, m1, m2 = _NODE_UV_MAT[i0], _NODE_UV_MAT[i1], _NODE_UV_MAT[i2]
        u_num = a * (m0[0] / zt[0]) + b * (m1[0] / zt[1]) + c * (m2[0] / zt[2])
        v_num = a * (m0[1] / zt[0]) + b * (m1[1] / zt[1]) + c * (m2[1] / zt[2])
        u_tri = u_num * z_tri
        v_tri = v_num * z_tri

        z_sub[better] = z_tri[better]
        u_buf[lo_y:hi_y, lo_x:hi_x][better] = u_tri[better]
        v_buf[lo_y:hi_y, lo_x:hi_x][better] = v_tri[better]
        n_buf[lo_y:hi_y, lo_x:hi_x][better] = n_tri
        hit_mask[lo_y:hi_y, lo_x:hi_x][better] = True

    tissue_vis = hit_mask & np.isfinite(depth_raw) & (np.abs(depth_raw - z_buf) <= 0.0015)
    out = rgb_raw.copy()
    if not tissue_vis.any():
        return out

    rng = np.random.default_rng(int(appearance_seed))
    ys, xs = np.nonzero(tissue_vis)
    um = u_buf[ys, xs]
    vm = v_buf[ys, xs]
    nm = n_buf[ys, xs]
    zm = z_buf[ys, xs]

    # Non-periodic multi-scale procedural mucosal texture strictly in Lagrangian coordinates (um, vm).
    base_albedo = np.array([
        0.78 + rng.uniform(-0.08, 0.08),
        0.37 + rng.uniform(-0.07, 0.07),
        0.43 + rng.uniform(-0.07, 0.07),
    ], dtype=np.float64)
    base_albedo = np.clip(base_albedo, 0.15, 0.92)

    lat_coarse = rng.uniform(-1.0, 1.0, size=(32, 48))
    lat_fine = rng.uniform(-1.0, 1.0, size=(64, 96))
    n_coarse = _bilinear_grid_noise(um, vm, lat_coarse, 1.8, 1.8)
    n_fine = _bilinear_grid_noise(um, vm, lat_fine, 3.6, 3.6)

    # Randomized-phase, randomized-orientation anisotropic fiber waves.
    fibers = np.zeros_like(um)
    for _ in range(4):
        theta = rng.uniform(0.0, math.pi)
        freq = rng.uniform(1.4, 4.2)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        amp = rng.uniform(0.04, 0.11)
        coord = um * math.cos(theta) + vm * math.sin(theta)
        fibers += amp * np.sin(freq * coord + phase)

    tex_scalar = 0.14 * n_coarse + 0.08 * n_fine + fibers
    albedo = base_albedo[None, :] * (1.0 + tex_scalar[:, None])
    albedo[:, 0] += 0.04 * n_coarse
    albedo[:, 1] -= 0.02 * fibers
    albedo = np.clip(albedo, 0.08, 0.95)

    # Coaxial endoscope Blinn-Phong diffuse + specular shading + headlight distance falloff + vignette.
    rx = (w_i * 0.5 - (xs + 0.5)) / f
    ry = (h_i * 0.5 - (ys + 0.5)) / f
    ray = np.column_stack((rx, ry, np.ones_like(rx)))
    ray_norm = np.linalg.norm(ray, axis=1, keepdims=True)
    light_dir = -ray / np.maximum(ray_norm, 1e-12)
    ndotl = np.clip(np.sum(nm * light_dir, axis=1), 0.0, 1.0)

    shininess = rng.uniform(14.0, 48.0)
    spec_strength = rng.uniform(0.08, 0.30)
    ambient = rng.uniform(0.20, 0.34)
    diffuse_gain = rng.uniform(0.65, 0.90)
    light_gain = rng.uniform(0.95, 1.18)
    atten_k = rng.uniform(12.0, 32.0)

    spec = spec_strength * (ndotl ** shininess)
    atten = light_gain / (1.0 + atten_k * (zm ** 2))

    # Subtle radial endoscopic vignette on rendered tissue pixels.
    nx = (xs + 0.5 - w_i * 0.5) / (w_i * 0.5)
    ny = (ys + 0.5 - h_i * 0.5) / (h_i * 0.5)
    r2 = nx * nx + ny * ny
    vignette = np.clip(1.0 - rng.uniform(0.05, 0.16) * r2, 0.72, 1.0)

    shaded = (albedo * (ambient + diffuse_gain * ndotl)[:, None] + spec[:, None]) * (atten * vignette)[:, None]
    shaded += rng.normal(0.0, 0.005, size=shaded.shape)
    out[ys, xs] = np.clip(np.rint(shaded * 255.0), 0.0, 255.0).astype(np.uint8)
    return out


def make_stream_rgbd(rgb, depth_raw, intr, sigma_m, seed):
    """Create stream_rgbd sample with correlated depth noise and observable stereo dropout masks."""
    rgb = np.asarray(rgb, dtype=np.uint8).copy()
    depth_raw = np.asarray(depth_raw, dtype=np.float64)
    intr = np.asarray(intr, dtype=np.float64)
    H, W = rgb.shape[:2]
    if depth_raw.shape != (H, W) or intr.shape != (4,):
        raise ValueError('unexpected shape in make_stream_rgbd')
    w_i, h_i, f, far = float(intr[0]), float(intr[1]), float(intr[2]), float(intr[3])
    rng = np.random.default_rng(int(seed))

    base_valid = np.isfinite(depth_raw) & (depth_raw > 0.0) & (depth_raw <= far)

    # Observable specular dropout (bright saturated lobes).
    specular_drop = np.min(rgb, axis=2) > 240

    # Observable depth discontinuity dropout (> 3 mm jump between adjacent pixels).
    safe_d = np.where(base_valid, depth_raw, 0.0)
    jump = np.zeros((H, W), dtype=bool)
    dx = np.abs(np.diff(safe_d, axis=1)) > 0.003
    dy = np.abs(np.diff(safe_d, axis=0)) > 0.003
    jump[:, :-1] |= dx
    jump[:, 1:] |= dx
    jump[:-1, :] |= dy
    jump[1:, :] |= dy

    # Observable grazing-angle (> 70 deg) dropout from unprojected depth surface normal.
    yy, xx = np.mgrid[0:H, 0:W]
    rx = (w_i * 0.5 - (xx + 0.5)) / f
    ry = (h_i * 0.5 - (yy + 0.5)) / f
    ray = np.stack((rx, ry, np.ones_like(rx)), axis=2)
    pts = ray * safe_d[:, :, None]

    dpx = np.zeros_like(pts)
    dpy = np.zeros_like(pts)
    dpx[:, 1:-1] = 0.5 * (pts[:, 2:] - pts[:, :-2])
    dpy[1:-1, :] = 0.5 * (pts[2:, :] - pts[:-2, :])
    surf_n = np.cross(dpx, dpy)
    surf_norm = np.linalg.norm(surf_n, axis=2)
    ray_norm = np.linalg.norm(ray, axis=2)
    cos_grazing = math.cos(math.radians(70.0))

    interior = np.zeros((H, W), dtype=bool)
    interior[1:-1, 1:-1] = (
        base_valid[1:-1, 1:-1]
        & base_valid[1:-1, :-2] & base_valid[1:-1, 2:]
        & base_valid[:-2, 1:-1] & base_valid[2:, 1:-1]
        & ~jump[1:-1, 1:-1]
    )
    cos_inc = np.abs(np.sum(surf_n * (-ray), axis=2)) / np.maximum(surf_norm * ray_norm, 1e-12)
    grazing_drop = interior & (surf_norm > 1e-12) & (cos_inc < cos_grazing)

    valid_mask = base_valid & ~specular_drop & ~jump & ~grazing_drop

    if sigma_m > 0.0:
        white = rng.normal(0.0, 1.0, size=(H, W))
        corr = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=(H, W)), sigma=1.5)
        corr_std = float(np.std(corr))
        if corr_std > 1e-12:
            corr = corr / corr_std
        mixed = 0.6 * white + 0.8 * corr
        mixed = mixed / max(float(np.std(mixed)), 1e-12)
        noisy = depth_raw + float(sigma_m) * mixed
    else:
        noisy = depth_raw.copy()

    depth_out = np.where(valid_mask, np.clip(noisy, 1e-5, far), 0.0).astype(np.float32)
    return rgb, depth_out, valid_mask


def _rodrigues(axis, angle_rad):
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    K = np.array([
        [0.0, -k[2], k[1]],
        [k[2], 0.0, -k[0]],
        [-k[1], k[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def make_stream_rgb_fk(rgb, intr, clean_tcp_M, clean_jaw_rad, seed):
    """Create stream_rgb_fk sample with cable-backlash-corrupted FK prior (never clean FK)."""
    rgb = np.asarray(rgb, dtype=np.uint8).copy()
    intr = np.asarray(intr, dtype=np.float64).copy()
    clean_tcp_M = np.asarray(clean_tcp_M, dtype=np.float64)
    if clean_tcp_M.shape != (4, 4) or not np.isfinite(clean_tcp_M).all():
        raise ValueError('clean_tcp_M must be a finite 4x4 homogeneous transform')
    R_clean = clean_tcp_M[:3, :3]
    if not np.allclose(R_clean.T @ R_clean, np.eye(3), atol=1e-5) or np.linalg.det(R_clean) <= 0.0:
        raise ValueError('clean_tcp_M rotation must belong to SO(3)')

    rng = np.random.default_rng(int(seed))
    dp = rng.uniform(-0.0025, 0.0025, size=3)

    axis = rng.normal(0.0, 1.0, size=3)
    while np.linalg.norm(axis) < 1e-9:
        axis = rng.normal(0.0, 1.0, size=3)
    dtheta_rad = math.radians(float(rng.uniform(-3.5, 3.5)))
    dR = _rodrigues(axis, dtheta_rad)

    djaw_rad = math.radians(float(rng.uniform(-2.0, 2.0)))

    M_noisy = np.eye(4, dtype=np.float64)
    M_noisy[:3, :3] = dR @ R_clean
    M_noisy[:3, 3] = clean_tcp_M[:3, 3] + dp
    return dict(
        rgb=rgb,
        intrinsics=intr,
        corrupted_tcp_M=M_noisy,
        corrupted_jaw_rad=float(clean_jaw_rad + djaw_rad),
    )
