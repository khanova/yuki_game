"""
High-Detail Sculpted & Rigged 3D Model of OTTO der Seehund (German North Sea Harbor Seal)!
Distinct BotW / Studio Ghibli anime companion silhouette:
- Authentic North Sea harbor seal (Phoca vitulina) proportions: sleeker & slightly longer than
  ultra-round Yuki, with a friendly dog-like muzzle ("See-Hund"!), expressive bushy brows,
  warm hazel-amber eyes, and dappled coastal taupe/sand coat speckled with dark espresso spots.
- Iconic jaunty North Sea sailor cap (Elbsegler / Prinz-Heinrich-Mütze) in deep navy with
  glossy black visor & golden braided cord, rigged cleanly to the head bone!
- Full 15-bone skeletal hierarchy (matching Yuki's bone names for smooth swimming, blinking,
  attentive head-tilts, and lively speaking animations!).
"""

import math
import os
import numpy as np
from PIL import Image

from glb_writer import GLBBuilder
from sculpt_utils import (
    smoothstep,
    lerp,
    tileable_fbm,
    make_grid_indices,
    compute_smooth_normals,
    make_loft_surface,
    make_hydrofoil_fin,
    make_sphere,
    make_tube_along_curve,
    merge_meshes,
    assign_chain_weights_by_axis,
    assign_rigid_weight,
    make_anime_eye_texture,
)


def paint_seehund_coat_texture(size: int = 1024) -> Image.Image:
    """
    Hand-painted anime North Sea harbor seal (Seehund) fur coat:
    - Warm coastal taupe-slate & sandy-silver dorsum fading smoothly to warm oatmeal cream belly
    - Organic dark espresso-charcoal harbor seal speckles (distinct from Yuki's ringed spots!)
    - Expressive warm sandy brows, soft whisker pores, and cozy rosy-tan cheeks
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size  # 0 = dorsal (+Y), 0.25 = left (+X), 0.5 = ventral (-Y), 0.75 = right (-X)
    v = yy / size  # 0 = nose, 1 = tail

    theta = u * 2.0 * np.pi
    dorsal_factor = 0.5 + 0.5 * np.cos(theta)  # 1 on back, 0 on belly

    fbm1 = tileable_fbm(size, size, octaves=4, seed=404, scale=5.5) - 0.5
    fbm2 = tileable_fbm(size, size, octaves=3, seed=505, scale=14.0) - 0.5
    brush = tileable_fbm(size, size, octaves=2, seed=606, scale=28.0) - 0.5

    # Warm North Sea harbor seal palette (warm taupe-olive-grey back -> cozy cream-sand belly)
    oatmeal_belly = np.array([236.0, 226.0, 208.0], dtype=np.float32)
    warm_sand = np.array([196.0, 184.0, 166.0], dtype=np.float32)
    harbor_taupe = np.array([138.0, 128.0, 114.0], dtype=np.float32)
    deep_slate_brown = np.array([96.0, 89.0, 80.0], dtype=np.float32)

    belly_t = smoothstep(0.24, 0.72, dorsal_factor + fbm1 * 0.14)
    back_t = smoothstep(0.56, 0.94, dorsal_factor + fbm2 * 0.10)

    rgb = lerp(oatmeal_belly[None, None, :], warm_sand[None, None, :], belly_t[:, :, None])
    rgb = lerp(rgb, harbor_taupe[None, None, :], (back_t * 0.84)[:, :, None])
    rgb = lerp(rgb, deep_slate_brown[None, None, :], (smoothstep(0.80, 0.99, dorsal_factor) * 0.42)[:, :, None])

    # Soft lighter muzzle & face mask so Otto's eyes, brows, and smile pop warmly!
    face_mask = (1.0 - smoothstep(0.05, 0.21, v)) * smoothstep(0.18, 0.78, 1.0 - dorsal_factor * 0.45)
    rgb = lerp(rgb, oatmeal_belly[None, None, :], (face_mask * 0.62)[:, :, None])

    # Authentic dappled Seehund (harbor seal) dark espresso speckles & soft light flecks!
    rng = np.random.default_rng(1871)
    dark_spot_mask = np.zeros((size, size), dtype=np.float32)
    light_fleck_mask = np.zeros((size, size), dtype=np.float32)

    for _ in range(190):
        su = rng.normal(0.0, 0.27) % 1.0
        sv = rng.uniform(0.18, 0.92)
        rx = rng.uniform(0.008, 0.022)
        ry = rng.uniform(0.009, 0.024)
        du = np.minimum(np.abs(u - su), 1.0 - np.abs(u - su))
        dv = v - sv
        d = np.sqrt((du / rx) ** 2 + (dv / ry) ** 2)
        dark_spot_mask = np.maximum(dark_spot_mask, np.exp(-d * d * 2.4) * rng.uniform(0.45, 0.85))

    for _ in range(65):
        su = rng.normal(0.0, 0.24) % 1.0
        sv = rng.uniform(0.22, 0.88)
        rx = rng.uniform(0.012, 0.026)
        ry = rng.uniform(0.012, 0.026)
        du = np.minimum(np.abs(u - su), 1.0 - np.abs(u - su))
        dv = v - sv
        d = np.sqrt((du / rx) ** 2 + (dv / ry) ** 2)
        light_fleck_mask = np.maximum(light_fleck_mask, np.exp(-d * d * 2.1) * 0.45)

    spot_zone = smoothstep(0.16, 0.28, v) * smoothstep(0.16, 0.50, dorsal_factor)
    espresso = np.array([62.0, 56.0, 50.0], dtype=np.float32)
    sand_fleck = np.array([228.0, 218.0, 198.0], dtype=np.float32)

    rgb = lerp(rgb, sand_fleck[None, None, :], (light_fleck_mask * spot_zone * 0.32)[:, :, None])
    rgb = lerp(rgb, espresso[None, None, :], (dark_spot_mask * spot_zone * 0.56)[:, :, None])

    # Warm sunny rosy-tan cheek glow
    cheek_col = np.array([232.0, 158.0, 146.0], dtype=np.float32)
    for cu in (0.21, 0.79):
        du = np.minimum(np.abs(u - cu), 1.0 - np.abs(u - cu))
        dv = v - 0.145
        bd = np.sqrt((du / 0.052) ** 2 + (dv / 0.026) ** 2)
        rgb = lerp(rgb, cheek_col[None, None, :], (np.exp(-bd * bd * 2.2) * 0.42)[:, :, None])

    # Expressive lighter cream eyebrow patches above Otto's eyes!
    for bu in (0.095, 0.905):
        du = np.minimum(np.abs(u - bu), 1.0 - np.abs(u - bu))
        dv = v - 0.105
        bd = np.sqrt((du / 0.032) ** 2 + (dv / 0.017) ** 2)
        rgb = lerp(rgb, oatmeal_belly[None, None, :], (np.exp(-bd * bd * 2.6) * 0.78)[:, :, None])

    # Whisker pore dots on muzzle pads
    for wu_base in (0.19, 0.81):
        for r_idx in range(3):
            for c_idx in range(3):
                pu = wu_base + (r_idx - 1) * 0.021 * (1 if wu_base < 0.5 else -1)
                pv = 0.046 + c_idx * 0.015
                du = np.minimum(np.abs(u - pu), 1.0 - np.abs(u - pu))
                dv = v - pv
                pd = np.sqrt((du / 0.0048) ** 2 + (dv / 0.0036) ** 2)
                rgb = lerp(rgb, espresso[None, None, :], (np.exp(-pd * pd * 3.5) * 0.52)[:, :, None])

    rgb += brush[:, :, None] * 6.0
    rgb = lerp(rgb, deep_slate_brown[None, None, :], (smoothstep(0.86, 1.0, v) * 0.24)[:, :, None])

    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def paint_seehund_flipper_texture(size: int = 512) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size
    fbm = tileable_fbm(size, size, octaves=3, seed=707, scale=8.0) - 0.5

    root_col = np.array([176.0, 165.0, 148.0], dtype=np.float32)
    mid_col = np.array([116.0, 108.0, 96.0], dtype=np.float32)
    tip_col = np.array([66.0, 61.0, 55.0], dtype=np.float32)

    rgb = lerp(root_col[None, None, :], mid_col[None, None, :], smoothstep(0.05, 0.55, u + fbm * 0.08)[:, :, None])
    rgb = lerp(rgb, tip_col[None, None, :], smoothstep(0.50, 0.95, u + fbm * 0.08)[:, :, None])

    rays = 0.5 + 0.5 * np.cos(v * 5.0 * 2.0 * np.pi)
    rgb -= rays[:, :, None] * smoothstep(0.32, 0.9, u)[:, :, None] * 13.0
    rgb += fbm[:, :, None] * 7.5

    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def seehund_body_ring(s, th):
    """
    Friendly North Sea harbor seal (Seehund) body profile:
    - Slightly longer & more streamlined than ultra-round mochi Yuki (2.22m nose-to-tail)
    - Distinct cute puppy-like harbor seal head & gentle neck taper, broad buoyant chest, tapered tail!
    """
    z = lerp(1.12, -1.10, s)
    s_clamp = np.clip(s, 0.0, 1.0)

    # Classic plump-yet-streamlined harbor seal torpedo silhouette!
    orb = np.sin(s_clamp * np.pi) ** 0.62

    # Distinct cute head crown (s~0.08..0.20), soft harbor-seal neck waist (s~0.24),
    # sturdy broad chest/belly (s~0.36..0.68), smooth hydro taper to tail!
    head_fullness = 0.62 * (1.0 - smoothstep(0.04, 0.28, s_clamp))
    torso_fullness = 1.00 * smoothstep(0.08, 0.36, s_clamp) * (1.0 - 0.24 * smoothstep(0.64, 0.96, s_clamp))
    profile = head_fullness + torso_fullness
    neck_dip = 1.0 - 0.11 * np.exp(-((s_clamp - 0.235) / 0.058) ** 2)

    rx = 0.67 * orb * profile * neck_dip
    ry = 0.59 * orb * profile * neck_dip

    # Clean smooth spherical poles at nose & tail
    pole_smooth = np.sqrt(np.clip(1.0 - np.power(np.maximum(0.025 - s_clamp, 0.0) / 0.025, 2.0), 1e-6, 1.0))
    tail_smooth = np.sqrt(np.clip(1.0 - np.power(np.maximum(s_clamp - 0.975, 0.0) / 0.025, 2.0), 1e-6, 1.0))
    rx = rx * pole_smooth * tail_smooth
    ry = ry * pole_smooth * tail_smooth

    # Proud slightly lifted harbor-seal head posture!
    y_center = (
        0.105 * np.exp(-((s_clamp - 0.12) / 0.14) ** 2)
        - 0.02 * np.exp(-((s_clamp - 0.52) / 0.28) ** 2)
        - 0.035 * smoothstep(0.72, 1.0, s_clamp)
    )

    ct = np.cos(th)
    st = np.sin(th)

    belly_shape = np.where(ct < 0.0, 0.94 + 0.06 * (1.0 + ct), 1.03)

    # Friendly harbor-seal ("See-Hund") rounded muzzle pads & jovial cheeks
    snout_zone = np.exp(-((s_clamp - 0.045) / 0.035) ** 2)
    muzzle_pad = 0.042 * snout_zone * (np.abs(st) ** 1.35) * smoothstep(0.45, -0.35, ct)
    philtrum = -0.013 * snout_zone * np.exp(-((th - np.pi) / 0.24) ** 2)
    cheek_puff = 0.038 * np.exp(-((s_clamp - 0.15) / 0.065) ** 2) * (np.abs(st) ** 1.6) * smoothstep(0.45, -0.3, ct)

    x = (rx + muzzle_pad + cheek_puff) * st
    y = y_center + (ry * belly_shape + philtrum) * ct
    return x, y, np.broadcast_to(z, x.shape)


def eval_body_point(s_val: float, th_val: float):
    x, y, z = seehund_body_ring(np.array([[s_val]]), np.array([[th_val]]))
    return np.array([float(x[0, 0]), float(y[0, 0]), float(z[0, 0])], dtype=np.float64)


def build_seehund_body():
    t = np.linspace(0.0, 1.0, 96)
    s_samples = 0.5 - 0.5 * np.cos(t * np.pi)
    return make_loft_surface(s_samples, seehund_body_ring, n_theta=64)


def build_seehund_front_flipper(mirror_x: bool = False):
    def span_fn(u):
        return 0.56 * u

    def chord_fn(u):
        return 0.24 + 0.17 * np.sin(u * np.pi * 0.90) - 0.08 * (u ** 2.2)

    def thick_fn(u):
        return 0.068 * (1.0 - 0.64 * (u ** 0.85)) + 0.015

    def sweep_fn(u):
        return -0.28 * (u ** 1.3) + 0.04 * np.sin(u * np.pi)

    def dihedral_fn(u):
        return -0.11 * (u ** 1.15) + 0.025 * np.sin(u * np.pi)

    def scallop_fn(u, tt):
        edge_zone = smoothstep(0.55, 0.95, u) * smoothstep(0.15, -0.65, np.cos(tt))
        digits = 0.5 + 0.5 * np.sin(tt * 5.0)
        return edge_zone * digits * 0.36

    return make_hydrofoil_fin(
        span_fn=span_fn,
        chord_fn=chord_fn,
        thick_fn=thick_fn,
        sweep_fn=sweep_fn,
        dihedral_fn=dihedral_fn,
        scallop_fn=scallop_fn,
        n_span=22,
        n_chord=24,
        mirror_x=mirror_x,
        root_offset=(0.56, -0.16, 0.22),
        rot_euler=(0.08, -0.24, -0.18),
    )


def build_seehund_hind_flipper(mirror_x: bool = False):
    def span_fn(u):
        return 0.50 * u

    def chord_fn(u):
        return 0.14 + 0.27 * (u ** 0.78) * (1.0 - 0.22 * (u ** 3.5))

    def thick_fn(u):
        return 0.050 * (1.0 - 0.68 * (u ** 0.8)) + 0.012

    def sweep_fn(u):
        return 0.04 * np.sin(u * np.pi)

    def dihedral_fn(u):
        return 0.015 * np.sin(u * np.pi)

    def scallop_fn(u, tt):
        tip_zone = smoothstep(0.52, 0.96, u)
        toes = 0.5 + 0.5 * np.cos(tt * 5.0)
        return tip_zone * toes * 0.35

    return make_hydrofoil_fin(
        span_fn=span_fn,
        chord_fn=chord_fn,
        thick_fn=thick_fn,
        sweep_fn=sweep_fn,
        dihedral_fn=dihedral_fn,
        scallop_fn=scallop_fn,
        n_span=20,
        n_chord=24,
        mirror_x=mirror_x,
        root_offset=(0.085, -0.05, -0.96),
        rot_euler=(0.14, math.pi * 0.5 - 0.34, 0.06),
    )


def build_seehund_whiskers():
    """Generous expressive white harbor-seal whiskers sprouting from Otto's muzzle!"""
    meshes = []
    anchors = [
        (0.036, 1.46, 0.29,  0.018, -0.16),
        (0.045, 1.62, 0.35, -0.012, -0.20),
        (0.052, 1.78, 0.36, -0.044, -0.21),
        (0.044, 1.94, 0.29, -0.072, -0.17),
        (0.032, 1.32, 0.22,  0.038, -0.12),
    ]
    for side in (1.0, -1.0):
        for s_a, th_a, dx, dy, dz in anchors:
            p0 = eval_body_point(s_a, th_a if side > 0 else (2.0 * math.pi - th_a))
            p0[0] *= 0.94
            p0[2] -= 0.01
            t = np.linspace(0.0, 1.0, 10)
            pts = np.stack([
                p0[0] + side * dx * (t ** 0.85),
                p0[1] + dy * (t ** 1.25) + 0.016 * np.sin(t * np.pi),
                p0[2] + dz * (t ** 1.45),
            ], axis=1)
            radii = lerp(0.0074, 0.0020, t)
            meshes.append(make_tube_along_curve(pts, radii, n_theta=8, cap_start=False, cap_end=True))
    return merge_meshes(meshes)


def build_seehund_eyelid(eye_center, eye_radius, rot_y):
    n_lat, n_lon = 12, 18
    lat = np.linspace(0.24, np.pi * 0.5, n_lat + 1)[:, None]
    lon = np.linspace(-np.pi * 0.85, np.pi * 0.85, n_lon + 1)[None, :]

    r = eye_radius * 1.06
    x = np.cos(lat) * np.sin(lon) * r
    y = np.broadcast_to(np.sin(lat) * r, x.shape)
    z = np.cos(lat) * np.cos(lon) * r

    pts = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    rx = -0.62
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(rot_y), math.sin(rot_y)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    pts = pts @ (Ry @ Rx).T + np.asarray(eye_center, dtype=np.float64)

    u = np.full((n_lat + 1, n_lon + 1), 0.14, dtype=np.float32)
    v = np.full((n_lat + 1, n_lon + 1), 0.08, dtype=np.float32)
    uvs = np.stack([u, v], axis=-1).reshape(-1, 2)

    pos = pts.astype(np.float32)
    idx = make_grid_indices(n_lat, n_lon)
    nrm = compute_smooth_normals(pos, idx)
    out_dir = pos - np.asarray(eye_center, dtype=np.float32)
    if np.mean(np.sum(nrm * out_dir, axis=1)) < 0:
        idx = idx.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
        nrm = -nrm
    return {"positions": pos, "normals": nrm, "uvs": uvs, "indices": idx}


def build_elbsegler_cap(anchor_pt: np.ndarray):
    """
    Sculpt an iconic Northern German sailor cap (Elbsegler / Prinz-Heinrich-Mütze)
    sitting jauntily atop Otto's round head!
    Returns (navy_crown_mesh, black_visor_mesh, gold_cord_mesh) already positioned in head space.
    """
    # Local cap frame: origin at base center of cap band, +Y up, +Z forward (visor)
    # Apply playful jaunty tilt: rolled slightly left & tipped slightly back so eyes stay 100% clear!
    pitch = math.radians(-14.0)
    roll = math.radians(-11.0)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float64)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float64)
    R_cap = Rz @ Rx
    offset = anchor_pt + np.array([0.015, -0.025, -0.02], dtype=np.float64)

    def xform(mesh):
        pos = (mesh["positions"].astype(np.float64) @ R_cap.T + offset).astype(np.float32)
        nrm = (mesh["normals"].astype(np.float64) @ R_cap.T).astype(np.float32)
        nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = nrm / np.maximum(nlen, 1e-6)
        return {**mesh, "positions": pos, "normals": nrm}

    # 1. Navy wool crown: snug lower band + gently flared soft flat-top sailor crown!
    def crown_ring(s, th):
        # s=0 bottom rim, s=0.35 band top, s=0.72 flared crown rim, s=1.0 flat top center
        y = np.where(
            s < 0.78,
            lerp(-0.02, 0.145, s / 0.78),
            lerp(0.145, 0.168, (s - 0.78) / 0.22),
        )
        r = np.where(
            s < 0.30,
            lerp(0.175, 0.172, s / 0.30),
            np.where(
                s < 0.74,
                lerp(0.172, 0.215, smoothstep(0.30, 0.74, s)),
                lerp(0.215, 0.002, smoothstep(0.74, 1.0, s)),
            ),
        )
        # Slight oval front-to-back stretch for classic Elbsegler shape
        x = r * np.sin(th) * 1.04
        z = r * np.cos(th) * 1.12
        return x, np.broadcast_to(y, x.shape), z

    s_c = np.linspace(0.0, 1.0, 26)
    crown = xform(make_loft_surface(s_c, crown_ring, n_theta=36))

    # 2. Glossy black curved visor brim sticking out forward (+Z)!
    n_u, n_v = 10, 22
    uu = np.linspace(0.0, 1.0, n_u + 1)[:, None]  # radial out from band
    vv = np.linspace(-1.0, 1.0, n_v + 1)[None, :]  # angle across front [-82°, +82°]
    ang = vv * math.radians(82.0)
    # Visor extends furthest dead-center (+Z) and tapers smoothly into the sides!
    brim_len = 0.135 * (np.cos(vv * math.pi * 0.5) ** 0.85)
    r_in = 0.168
    r_cur = r_in + uu * brim_len
    vx = r_cur * np.sin(ang) * 1.04
    vz = r_cur * np.cos(ang) * 1.12
    # Classic gentle downward curve on sailor visor
    vy = 0.015 - 0.052 * (uu ** 1.35) * np.cos(vv * math.pi * 0.45)

    # Give visor crisp solid thickness (top & bottom sheet merged)
    top_pts = np.stack([vx, vy + 0.009 * (1.0 - uu * 0.45), vz], axis=-1).reshape(-1, 3).astype(np.float32)
    bot_pts = np.stack([vx, vy - 0.009 * (1.0 - uu * 0.45), vz], axis=-1).reshape(-1, 3).astype(np.float32)
    uv_v = np.stack([np.broadcast_to(uu, vx.shape), np.broadcast_to(vv * 0.5 + 0.5, vx.shape)], axis=-1).reshape(-1, 2).astype(np.float32)
    idx_top = make_grid_indices(n_u, n_v)
    idx_bot = idx_top.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
    visor_top = {"positions": top_pts, "normals": compute_smooth_normals(top_pts, idx_top), "uvs": uv_v, "indices": idx_top}
    visor_bot = {"positions": bot_pts, "normals": compute_smooth_normals(bot_pts, idx_bot), "uvs": uv_v, "indices": idx_bot}
    # Smooth rim tube along outer visor edge so it looks thick & finished from every angle!
    edge_pts = np.stack([vx[-1], vy[-1], vz[-1]], axis=1)
    visor_edge = make_tube_along_curve(edge_pts, np.full(len(edge_pts), 0.0085), n_theta=8, cap_start=True, cap_end=True)
    visor = xform(merge_meshes([visor_top, visor_bot, visor_edge]))

    # 3. Golden braided cord across the front above visor + twin tiny brass side buttons!
    t_cord = np.linspace(-1.0, 1.0, 21)
    c_ang = t_cord * math.radians(88.0)
    cx = 0.179 * np.sin(c_ang) * 1.04
    cz = 0.179 * np.cos(c_ang) * 1.12
    cy = 0.036 + 0.006 * np.cos(t_cord * math.pi * 6.0)
    cord = make_tube_along_curve(np.stack([cx, cy, cz], axis=1), np.full(21, 0.0115), n_theta=8, cap_start=True, cap_end=True)
    btn_l = make_sphere(center=(0.184 * 1.04, 0.036, 0.005), radii=(0.016, 0.016, 0.016), n_lat=8, n_lon=10)
    btn_r = make_sphere(center=(-0.184 * 1.04, 0.036, 0.005), radii=(0.016, 0.016, 0.016), n_lat=8, n_lon=10)
    gold = xform(merge_meshes([cord, btn_l, btn_r]))

    return crown, visor, gold


def generate_seehund(out_path: str):
    eye_surf_l = eval_body_point(0.098, 0.86)
    eye_surf_r = eval_body_point(0.098, 2.0 * math.pi - 0.86)
    eye_r = 0.088
    eye_pos_l = tuple((eye_surf_l + np.array([-0.022, -0.008, -0.014])).tolist())
    eye_pos_r = tuple((eye_surf_r + np.array([0.022, -0.008, -0.014])).tolist())

    nose_surf = eval_body_point(0.008, 0.14)
    cap_anchor = eval_body_point(0.145, 0.0)
    head_world = (0.0, 0.10, 0.72)

    bones = [
        {"name": "root",            "parent": -1, "translation": (0.0, 0.0, 0.0)},
        {"name": "chest",           "parent": 0,  "translation": (0.0, 0.02, 0.30)},
        {"name": "neck",            "parent": 1,  "translation": (0.0, 0.04, 0.24)},
        {"name": "head",            "parent": 2,  "translation": (0.0, 0.04, 0.18)},
        {"name": "spine1",          "parent": 0,  "translation": (0.0, -0.01, -0.35)},
        {"name": "spine2",          "parent": 4,  "translation": (0.0, -0.02, -0.33)},
        {"name": "tailBase",        "parent": 5,  "translation": (0.0, -0.02, -0.28)},
        {"name": "leftFlipper1",    "parent": 1,  "translation": (0.56, -0.18, -0.08)},
        {"name": "leftFlipper2",    "parent": 7,  "translation": (0.26, -0.04, -0.14)},
        {"name": "rightFlipper1",   "parent": 1,  "translation": (-0.56, -0.18, -0.08)},
        {"name": "rightFlipper2",   "parent": 9,  "translation": (-0.26, -0.04, -0.14)},
        {"name": "leftHindFlipper", "parent": 6,  "translation": (0.085, 0.0, -0.02)},
        {"name": "rightHindFlipper","parent": 6,  "translation": (-0.085, 0.0, -0.02)},
        {"name": "eyelidL",         "parent": 3,  "translation": (eye_pos_l[0] - head_world[0], eye_pos_l[1] - head_world[1], eye_pos_l[2] - head_world[2])},
        {"name": "eyelidR",         "parent": 3,  "translation": (eye_pos_r[0] - head_world[0], eye_pos_r[1] - head_world[1], eye_pos_r[2] - head_world[2])},
    ]

    # 1. Body + eyelids
    body = build_seehund_body()
    spine_bones = [3, 2, 1, 0, 4, 5, 6]
    spine_z = [0.84, 0.54, 0.30, 0.0, -0.35, -0.68, -0.96]
    body["joints"], body["weights"] = assign_chain_weights_by_axis(body["positions"], spine_bones, spine_z, axis=2, sigma_scale=0.72)

    lid_l = build_seehund_eyelid(eye_pos_l, eye_r, rot_y=0.50)
    lid_l["joints"], lid_l["weights"] = assign_rigid_weight(len(lid_l["positions"]), 13)
    lid_r = build_seehund_eyelid(eye_pos_r, eye_r, rot_y=-0.50)
    lid_r["joints"], lid_r["weights"] = assign_rigid_weight(len(lid_r["positions"]), 14)
    body_full = merge_meshes([body, lid_l, lid_r])

    # 2. Flippers
    fl = build_seehund_front_flipper(mirror_x=False)
    fl["joints"], fl["weights"] = assign_chain_weights_by_axis(fl["positions"], [1, 7, 8], [0.46, 0.70, 1.00], axis=0, sigma_scale=0.68)
    fr = build_seehund_front_flipper(mirror_x=True)
    fr["joints"], fr["weights"] = assign_chain_weights_by_axis(fr["positions"], [1, 9, 10], [-0.46, -0.70, -1.00], axis=0, sigma_scale=0.68)
    hl = build_seehund_hind_flipper(mirror_x=False)
    hl["joints"], hl["weights"] = assign_chain_weights_by_axis(hl["positions"], [6, 11], [-0.90, -1.22], axis=2, sigma_scale=0.72)
    hr = build_seehund_hind_flipper(mirror_x=True)
    hr["joints"], hr["weights"] = assign_chain_weights_by_axis(hr["positions"], [6, 12], [-0.90, -1.22], axis=2, sigma_scale=0.72)
    flippers = merge_meshes([fl, fr, hl, hr])

    # 3. Warm glossy hazel-amber anime eyes
    eye_l = make_sphere(center=eye_pos_l, radii=(eye_r * 0.92, eye_r * 0.98, eye_r * 0.82), n_lat=20, n_lon=26, rot_euler=(-0.08, 0.48, 0.0))
    eye_r_m = make_sphere(center=eye_pos_r, radii=(eye_r * 0.92, eye_r * 0.98, eye_r * 0.82), n_lat=20, n_lon=26, rot_euler=(-0.08, -0.48, 0.0))
    eyes = merge_meshes([eye_l, eye_r_m])
    eyes["joints"], eyes["weights"] = assign_rigid_weight(len(eyes["positions"]), 3)

    # 4. Prominent dark nose + cheerful seal smile + sturdy expressive eyebrows!
    nx, ny, nz = nose_surf[0], nose_surf[1] + 0.016, nose_surf[2] + 0.022
    nose_main = make_sphere(center=(nx, ny, nz), radii=(0.072, 0.046, 0.045), n_lat=14, n_lon=18)
    nose_l = make_sphere(center=(0.030, ny + 0.012, nz - 0.008), radii=(0.044, 0.034, 0.036), n_lat=12, n_lon=14)
    nose_r = make_sphere(center=(-0.030, ny + 0.012, nz - 0.008), radii=(0.044, 0.034, 0.036), n_lat=12, n_lon=14)

    t_m = np.linspace(-1.0, 1.0, 19)
    mouth_pts = []
    for tm in t_m:
        th_m = math.pi - tm * 0.44
        p_surf = eval_body_point(0.036 + 0.015 * abs(tm), th_m)
        p_surf[1] += 0.015 * math.cos(tm * math.pi * 1.5) + 0.012 * (tm * tm)
        p_surf[2] += 0.015
        mouth_pts.append(p_surf)
    mouth_tube = make_tube_along_curve(np.asarray(mouth_pts), np.full(19, 0.008), n_theta=8)

    # Expressive friendly curved dark-brown brows slightly above Otto's eyes!
    brow_meshes = []
    for side in (1.0, -1.0):
        tb = np.linspace(-1.0, 1.0, 11)
        b_pts = []
        for x_b in tb:
            th_b = (0.76 + x_b * 0.20) if side > 0 else (2.0 * math.pi - (0.76 + x_b * 0.20))
            p_b = eval_body_point(0.108 + 0.008 * x_b, th_b)
            p_b[1] += 0.026 + 0.010 * math.cos(x_b * math.pi * 0.5)
            p_b[2] += 0.014
            b_pts.append(p_b)
        brow_meshes.append(make_tube_along_curve(np.asarray(b_pts), 0.011 + 0.004 * np.cos(tb * 1.4), n_theta=8))

    dark_accents = merge_meshes([nose_main, nose_l, nose_r, mouth_tube] + brow_meshes)
    dark_accents["joints"], dark_accents["weights"] = assign_rigid_weight(len(dark_accents["positions"]), 3)

    # 5. Whiskers
    whiskers = build_seehund_whiskers()
    whiskers["joints"], whiskers["weights"] = assign_rigid_weight(len(whiskers["positions"]), 3)

    # 6. Iconic North Sea Elbsegler Sailor Cap rigged to Head bone (3)!
    cap_navy, cap_visor, cap_gold = build_elbsegler_cap(cap_anchor)
    cap_navy["joints"], cap_navy["weights"] = assign_rigid_weight(len(cap_navy["positions"]), 3)
    cap_visor["joints"], cap_visor["weights"] = assign_rigid_weight(len(cap_visor["positions"]), 3)
    cap_gold["joints"], cap_gold["weights"] = assign_rigid_weight(len(cap_gold["positions"]), 3)

    # Assemble GLB
    builder = GLBBuilder()
    coat_tex = builder.add_texture_pil(paint_seehund_coat_texture(1024))
    flip_tex = builder.add_texture_pil(paint_seehund_flipper_texture(512))
    eye_tex = builder.add_texture_pil(
        make_anime_eye_texture(
            size=512,
            top_color=(24, 18, 12),
            mid_color=(96, 62, 34),
            bottom_glow=(216, 158, 86),
            pupil_color=(12, 8, 6),
        )
    )

    mat_coat = builder.add_material("seehund_coat", texture_idx=coat_tex, roughness=0.82)
    mat_flip = builder.add_material("seehund_flippers", texture_idx=flip_tex, roughness=0.74)
    mat_eye = builder.add_material("seehund_eyes", texture_idx=eye_tex, roughness=0.08)
    mat_nose = builder.add_material("seehund_nose", base_color=(0.14, 0.11, 0.10, 1.0), roughness=0.22)
    mat_whisker = builder.add_material("seehund_whiskers", base_color=(0.96, 0.94, 0.89, 1.0), roughness=0.45)
    mat_cap_navy = builder.add_material("elbsegler_navy", base_color=(0.11, 0.18, 0.31, 1.0), roughness=0.85)
    mat_cap_visor = builder.add_material("elbsegler_visor", base_color=(0.08, 0.10, 0.14, 1.0), roughness=0.24)
    mat_cap_gold = builder.add_material("elbsegler_gold", base_color=(0.92, 0.74, 0.30, 1.0), roughness=0.35)

    prims = [
        {**body_full, "material": mat_coat},
        {**flippers, "material": mat_flip},
        {**eyes, "material": mat_eye},
        {**dark_accents, "material": mat_nose},
        {**whiskers, "material": mat_whisker},
        {**cap_navy, "material": mat_cap_navy},
        {**cap_visor, "material": mat_cap_visor},
        {**cap_gold, "material": mat_cap_gold},
    ]
    glb_bytes = builder.build_model("seehund_seal", prims, bones=bones)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(glb_bytes)
    tri_count = sum(len(p["indices"]) // 3 for p in prims)
    print(f"Generated OTTO SEEHUND {out_path}: {len(glb_bytes)/1024:.1f} KB, {tri_count:,} triangles, {len(bones)} bones")


if __name__ == "__main__":
    generate_seehund("/home/yuki/antigravity/yuki_game/public/models/seehund_seal.glb")
