"""
High-quality sculpted & rigged 3D model of Yuki the Seal (anime BotW / Ghibli style).
Inspired by Yuki-chan the iconic ultra-round, mochi-plump ringed seal!
Outputs: public/models/yuki_seal.glb
"""

import math
import os
import numpy as np
from PIL import Image

from glb_writer import GLBBuilder
from sculpt_utils import (
    smoothstep,
    lerp,
    make_loft_surface,
    make_hydrofoil_fin,
    make_sphere,
    make_tube_along_curve,
    merge_meshes,
    assign_chain_weights_by_axis,
    assign_rigid_weight,
    tileable_fbm,
    make_anime_eye_texture,
    compute_smooth_normals,
    make_grid_indices,
)


def paint_yuki_coat_texture(size: int = 1024) -> Image.Image:
    """
    Hand-painted anime gouache coat texture for ultra-round Yuki the Seal:
      u in [0, 1]: 0.0 / 1.0 = dorsal spine (+Y), 0.25 = left flank (+X),
                   0.5 = ventral belly (-Y), 0.75 = right flank (-X)
      v in [0, 1]: 0.0 = nose tip (+Z), 1.0 = tail cushion (-Z)
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size

    dorsal_ang = np.abs(((u + 0.5) % 1.0) - 0.5) * 2.0 * np.pi
    dorsal_factor = np.cos(dorsal_ang) * 0.5 + 0.5

    fbm1 = tileable_fbm(size, size, octaves=4, seed=101, scale=6.0)
    fbm2 = tileable_fbm(size, size, octaves=3, seed=202, scale=18.0)
    brush = (fbm1 * 0.65 + fbm2 * 0.35 - 0.5) * 2.0

    # Snowy pearl-cream belly & adorable bright face -> soft silver-blue-grey dorsal mantle
    cream = np.array([248.0, 244.0, 236.0], dtype=np.float32)
    pearl = np.array([228.0, 236.0, 244.0], dtype=np.float32)
    silver_blue = np.array([162.0, 186.0, 212.0], dtype=np.float32)
    deep_slate = np.array([118.0, 146.0, 178.0], dtype=np.float32)

    face_mask = 1.0 - smoothstep(0.10, 0.23, v)
    back_blend = smoothstep(0.30, 0.76, dorsal_factor + brush * 0.07) * (1.0 - face_mask * 0.72)
    spine_blend = smoothstep(0.66, 0.96, dorsal_factor + brush * 0.05) * smoothstep(0.18, 0.38, v)

    rgb = lerp(cream[None, None, :], pearl[None, None, :], smoothstep(0.15, 0.55, dorsal_factor)[:, :, None])
    rgb = lerp(rgb, silver_blue[None, None, :], back_blend[:, :, None] * 0.88)
    rgb = lerp(rgb, deep_slate[None, None, :], spine_blend[:, :, None] * 0.48)

    # Signature Yuki-chan Ringed Seal markings (delicate pale-ringed spots on back & chubby flanks!)
    # Clear a clean patch around Yuki's real-life famous "lucky heart mark" on her LEFT lower back / hip (左腰):
    # u = 0.125 (~45 deg left of dorsal spine), v = 0.67 (plump left hip / lower back)
    heart_u = 0.125
    heart_v = 0.67

    rng = np.random.default_rng(777)
    spot_mask = np.zeros((size, size), dtype=np.float32)
    ring_mask = np.zeros((size, size), dtype=np.float32)

    for _ in range(92):
        su = rng.normal(0.0, 0.22) % 1.0
        sv = rng.uniform(0.24, 0.88)
        # Keep random spots cleanly clear of Yuki's iconic left-hip heart mark!
        h_du = min(abs(su - heart_u), 1.0 - abs(su - heart_u)) * 2.0
        h_dv = sv - heart_v
        if math.hypot(h_du, h_dv) < 0.095:
            continue
        rx = rng.uniform(0.016, 0.038)
        ry = rng.uniform(0.015, 0.036)
        du = np.minimum(np.abs(u - su), 1.0 - np.abs(u - su))
        dv = v - sv
        d = np.sqrt((du / rx) ** 2 + (dv / ry) ** 2)
        spot_mask = np.maximum(spot_mask, np.exp(-d * d * 2.3) * 0.58)
        ring_mask = np.maximum(ring_mask, np.exp(-((d - 0.88) / 0.22) ** 2) * 0.75)

    spot_zone = smoothstep(0.20, 0.32, v) * smoothstep(0.22, 0.55, dorsal_factor)
    spot_color = np.array([108.0, 134.0, 166.0], dtype=np.float32)
    ring_color = np.array([236.0, 243.0, 250.0], dtype=np.float32)

    rgb = lerp(rgb, spot_color[None, None, :], (spot_mask * spot_zone * 0.52)[:, :, None])
    rgb = lerp(rgb, ring_color[None, None, :], (ring_mask * spot_zone * 0.46)[:, :, None])

    # Iconic Real-Life Yuki-chan Heart-Shaped Ringed Mark on her LEFT lower back / hip (左腰)!
    # Aspect-corrected for local 3D surface circumference (~4.2m in u) vs body length (~2.1m in v),
    # gently angled along her hip curve so the heart point points naturally toward her rear-left!
    du_h = ((u - heart_u + 0.5) % 1.0) - 0.5
    dv_h = v - heart_v
    # Metric coordinates centered at heart_u, heart_v
    mx = du_h * 2.0
    my = -dv_h  # +my points toward Yuki's head (top of heart lobes!), -my points toward tail (tip!)
    # Slight natural organic angle (~18 deg) following Yuki's flank contour
    ang_h = math.radians(-18.0)
    ca_h, sa_h = math.cos(ang_h), math.sin(ang_h)
    hx = (mx * ca_h - my * sa_h) / 0.046
    hy = (mx * sa_h + my * ca_h) / 0.046
    # Smooth classic heart implicit function, proportioned to blend naturally with her other ringed spots
    hy_s = hy + 0.14 - 0.62 * np.power(np.abs(hx), 0.72)
    heart_r = np.sqrt((hx * 0.92) ** 2 + (hy_s * 1.08) ** 2)

    # Subtle natural ringed-seal heart marking matching her surrounding fur tones & soft contrast
    heart_core = 1.0 - smoothstep(0.68, 0.96, heart_r)
    heart_halo = np.exp(-((heart_r - 1.02) / 0.21) ** 2)
    heart_dark_col = np.array([104.0, 129.0, 160.0], dtype=np.float32)
    heart_ring_col = np.array([236.0, 243.0, 250.0], dtype=np.float32)
    rgb = lerp(rgb, heart_ring_col[None, None, :], (heart_halo * 0.42)[:, :, None])
    rgb = lerp(rgb, heart_dark_col[None, None, :], (heart_core * 0.38)[:, :, None])

    # Soft warm rosy-peach anime cheek blush right below Yuki's big boba eyes!
    blush_col = np.array([248.0, 162.0, 174.0], dtype=np.float32)
    for cu in (0.215, 0.785):
        du = np.minimum(np.abs(u - cu), 1.0 - np.abs(u - cu))
        dv = v - 0.135
        bd = np.sqrt((du / 0.056) ** 2 + (dv / 0.028) ** 2)
        blush = np.exp(-bd * bd * 2.2) * 0.65
        rgb = lerp(rgb, blush_col[None, None, :], blush[:, :, None])

    # Cute tiny creamy eyebrow dots above each eye
    for bu in (0.10, 0.90):
        du = np.minimum(np.abs(u - bu), 1.0 - np.abs(u - bu))
        dv = v - 0.105
        bd = np.sqrt((du / 0.026) ** 2 + (dv / 0.016) ** 2)
        brow = np.exp(-bd * bd * 3.0) * 0.80
        rgb = lerp(rgb, cream[None, None, :], brow[:, :, None])

    # Cute soft whisker pore dots on muzzle pads
    for wu_base in (0.20, 0.80):
        for r_idx in range(3):
            for c_idx in range(3):
                pu = wu_base + (r_idx - 1) * 0.022 * (1 if wu_base < 0.5 else -1)
                pv = 0.044 + c_idx * 0.015
                du = np.minimum(np.abs(u - pu), 1.0 - np.abs(u - pu))
                dv = v - pv
                pd = np.sqrt((du / 0.0045) ** 2 + (dv / 0.0035) ** 2)
                pore = np.exp(-pd * pd * 3.5) * 0.45
                rgb = lerp(rgb, np.array([96.0, 110.0, 132.0])[None, None, :], pore[:, :, None])

    rgb += brush[:, :, None] * 6.5

    tail_shade = smoothstep(0.88, 1.0, v) * 0.22
    rgb = lerp(rgb, deep_slate[None, None, :], tail_shade[:, :, None])

    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def paint_yuki_flipper_texture(size: int = 512) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size
    fbm = tileable_fbm(size, size, octaves=3, seed=303, scale=8.0) - 0.5

    root_col = np.array([220.0, 230.0, 240.0], dtype=np.float32)
    mid_col = np.array([154.0, 178.0, 206.0], dtype=np.float32)
    tip_col = np.array([96.0, 120.0, 152.0], dtype=np.float32)

    rgb = lerp(root_col[None, None, :], mid_col[None, None, :], smoothstep(0.05, 0.58, u + fbm * 0.08)[:, :, None])
    rgb = lerp(rgb, tip_col[None, None, :], smoothstep(0.52, 0.96, u + fbm * 0.08)[:, :, None])

    rays = 0.5 + 0.5 * np.cos(v * 5.0 * 2.0 * np.pi)
    rgb -= rays[:, :, None] * smoothstep(0.35, 0.9, u)[:, :, None] * 14.0
    rgb += fbm[:, :, None] * 8.0

    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def yuki_body_ring(s, th):
    """
    Analytical ultra-round, mochi-plump ringed seal body profile!
    z runs from +1.00 (cute rounded nose tip) to -0.96 (plush rounded rump/tail cushion).
    Max width ~1.54m (rx=0.77), max height ~1.34m (ry=0.67) — gloriously chonky & huggable!
    Smooth seamless head-to-orb transition with ZERO pointy forehead lump!
    """
    z = lerp(1.00, -0.96, s)

    # Smooth spherical-ovoid envelope: super full, round, plush!
    s_clamp = np.clip(s, 0.0, 1.0)
    # Power 0.54 makes a lush, rotund mochi-ball silhouette instead of a pointy carrot!
    # Slight front-to-back warmth: cute rounded head front, super chubby center orb, soft round rump!
    orb = np.sin(s_clamp * np.pi) ** 0.54

    # Head-to-torso fullness curve:
    # - Cute, plush rounded head dome near s in [0.0, 0.22]
    # - Maximum glorious round chubby pillow orb across s in [0.32, 0.72]
    # - Soft cute rounded rump taper toward s = 1.0
    chonk_curve = (
        0.74 * (1.0 - smoothstep(0.05, 0.34, s_clamp))
        + 1.02 * smoothstep(0.06, 0.38, s_clamp) * (1.0 - 0.12 * smoothstep(0.68, 0.96, s_clamp))
    )
    # Very gentle adorable plush neck fold (only 3.5% dip — iconic Yuki-chan pillow silhouette!)
    soft_neck = 1.0 - 0.035 * np.exp(-((s_clamp - 0.21) / 0.055) ** 2)

    rx = 0.77 * orb * chonk_curve * soft_neck
    ry = 0.67 * orb * chonk_curve * soft_neck

    # Ensure smooth rounded poles at exact nose (s=0) and tail (s=1)
    pole_smooth = np.sqrt(np.clip(1.0 - np.power(np.maximum(0.025 - s_clamp, 0.0) / 0.025, 2.0), 1e-6, 1.0))
    tail_smooth = np.sqrt(np.clip(1.0 - np.power(np.maximum(s_clamp - 0.975, 0.0) / 0.025, 2.0), 1e-6, 1.0))
    rx = rx * pole_smooth * tail_smooth
    ry = ry * pole_smooth * tail_smooth

    # Very gentle smooth spine arc (NO big vertical forehead jump!)
    y_center = (
        0.045 * np.exp(-((s_clamp - 0.14) / 0.18) ** 2)
        - 0.025 * np.exp(-((s_clamp - 0.52) / 0.28) ** 2)
        - 0.03 * smoothstep(0.72, 1.0, s_clamp)
    )

    ct = np.cos(th)  # +1 dorsal (+Y), -1 ventral (-Y)
    st = np.sin(th)  # +1 left (+X), -1 right (-X)

    # Softly plush belly (nearly circular, slightly cozy pillow flatness underneath)
    belly_shape = np.where(ct < 0.0, 0.95 + 0.05 * (1.0 + ct), 1.02)

    # Cute soft rounded whisker-pad puffs on front lower muzzle (s ~ 0.02..0.08)
    snout_zone = np.exp(-((s_clamp - 0.042) / 0.032) ** 2)
    muzzle_pad = 0.034 * snout_zone * (np.abs(st) ** 1.4) * smoothstep(0.45, -0.35, ct)
    # Soft cute smile cleft under nose
    philtrum = -0.012 * snout_zone * np.exp(-((th - np.pi) / 0.24) ** 2)

    # Cute plump anime cheeks near face sides (s ~ 0.10..0.20)
    cheek_puff = 0.042 * np.exp(-((s_clamp - 0.14) / 0.065) ** 2) * (np.abs(st) ** 1.6) * smoothstep(0.5, -0.3, ct)

    x = (rx + muzzle_pad + cheek_puff) * st
    y = y_center + (ry * belly_shape + philtrum) * ct
    return x, y, np.broadcast_to(z, x.shape)


def eval_body_point(s_val: float, th_val: float):
    """Evaluate exact 3D point on Yuki's body surface at (s, theta)."""
    x, y, z = yuki_body_ring(np.array([[s_val]]), np.array([[th_val]]))
    return np.array([float(x[0, 0]), float(y[0, 0]), float(z[0, 0])], dtype=np.float64)


def build_yuki_body():
    # Cosine-clustered near nose & tail for ultra-smooth spherical caps!
    t = np.linspace(0.0, 1.0, 96)
    s_samples = 0.5 - 0.5 * np.cos(t * np.pi)
    return make_loft_surface(s_samples, yuki_body_ring, n_theta=64)


def build_yuki_front_flipper(mirror_x: bool = False):
    """Adorable plump, shorter webbed seal front flipper nestled into Yuki's round flanks!"""
    def span_fn(u):
        return 0.50 * u

    def chord_fn(u):
        return 0.24 + 0.16 * np.sin(u * np.pi * 0.90) - 0.08 * (u ** 2.2)

    def thick_fn(u):
        return 0.072 * (1.0 - 0.64 * (u ** 0.85)) + 0.016

    def sweep_fn(u):
        return -0.26 * (u ** 1.3) + 0.04 * np.sin(u * np.pi)

    def dihedral_fn(u):
        return -0.10 * (u ** 1.15) + 0.025 * np.sin(u * np.pi)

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
        n_span=24,
        n_chord=26,
        mirror_x=mirror_x,
        root_offset=(0.64, -0.18, 0.20),
        rot_euler=(0.08, -0.24, -0.18),
    )


def build_yuki_hind_flipper(mirror_x: bool = False):
    """Cute plump scalloped fan-shaped hind flipper extending cleanly from Yuki's round rump!"""
    def span_fn(u):
        return 0.46 * u

    def chord_fn(u):
        return 0.14 + 0.26 * (u ** 0.78) * (1.0 - 0.22 * (u ** 3.5))

    def thick_fn(u):
        return 0.054 * (1.0 - 0.68 * (u ** 0.8)) + 0.012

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
        n_span=22,
        n_chord=26,
        mirror_x=mirror_x,
        root_offset=(0.09, -0.05, -0.84),
        rot_euler=(0.15, math.pi * 0.5 - 0.34, 0.06),
    )


def build_yuki_whiskers():
    """Delicate curved pearlescent seal whiskers sprouting cleanly from Yuki's round muzzle pads!"""
    meshes = []
    # Anchor whiskers right on the analytical muzzle surface!
    anchors = [
        (0.036, 1.48, 0.24,  0.015, -0.14),
        (0.044, 1.62, 0.30, -0.015, -0.18),
        (0.050, 1.78, 0.31, -0.045, -0.19),
        (0.042, 1.92, 0.25, -0.070, -0.15),
        (0.032, 1.34, 0.19,  0.035, -0.11),
    ]
    for side in (1.0, -1.0):
        for s_a, th_a, dx, dy, dz in anchors:
            p0 = eval_body_point(s_a, th_a if side > 0 else (2.0 * math.pi - th_a))
            # Push root just slightly inside skin so it never detaches
            p0[0] *= 0.94
            p0[2] -= 0.01
            t = np.linspace(0.0, 1.0, 10)
            pts = np.stack([
                p0[0] + side * dx * (t ** 0.85),
                p0[1] + dy * (t ** 1.25) + 0.014 * np.sin(t * np.pi),
                p0[2] + dz * (t ** 1.45),
            ], axis=1)
            radii = lerp(0.0068, 0.0018, t)
            meshes.append(make_tube_along_curve(pts, radii, n_theta=8, cap_start=False, cap_end=True))
    return merge_meshes(meshes)


def build_yuki_eyelid(eye_center, eye_radius, rot_y):
    """Curved eyelid dome sitting snugly above each glossy boba eye for blinking & happy squints!"""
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


def generate_yuki(out_path: str):
    # Compute EXACT analytical surface positions for Yuki's big sparkling boba-anime eyes & button nose!
    eye_surf_l = eval_body_point(0.095, 0.88)
    eye_surf_r = eval_body_point(0.095, 2.0 * math.pi - 0.88)
    # Seat eye centers right at the surface (slightly inset by 0.015 so hemisphere pops out proudly!)
    eye_r = 0.098
    # Seat eye centers smoothly nestled into the curved round cheek surface (zero frog-eye bulge!)
    eye_pos_l = tuple((eye_surf_l + np.array([-0.026, -0.010, -0.016])).tolist())
    eye_pos_r = tuple((eye_surf_r + np.array([0.026, -0.010, -0.016])).tolist())

    nose_surf = eval_body_point(0.008, 0.15)
    head_world = (0.0, 0.06, 0.62)

    bones = [
        {"name": "root",            "parent": -1, "translation": (0.0, 0.0, 0.0)},       # 0 -> w(0, 0, 0)
        {"name": "chest",           "parent": 0,  "translation": (0.0, 0.02, 0.28)},     # 1 -> w(0, 0.02, 0.28)
        {"name": "neck",            "parent": 1,  "translation": (0.0, 0.02, 0.20)},     # 2 -> w(0, 0.04, 0.48)
        {"name": "head",            "parent": 2,  "translation": (0.0, 0.02, 0.14)},     # 3 -> w(0, 0.06, 0.62)
        {"name": "spine1",          "parent": 0,  "translation": (0.0, -0.01, -0.32)},   # 4 -> w(0, -0.01, -0.32)
        {"name": "spine2",          "parent": 4,  "translation": (0.0, -0.02, -0.30)},   # 5 -> w(0, -0.03, -0.62)
        {"name": "tailBase",        "parent": 5,  "translation": (0.0, -0.02, -0.22)},   # 6 -> w(0, -0.05, -0.84)
        {"name": "leftFlipper1",    "parent": 1,  "translation": (0.64, -0.20, -0.08)},  # 7 -> w(0.64, -0.18, 0.20)
        {"name": "leftFlipper2",    "parent": 7,  "translation": (0.24, -0.04, -0.12)},  # 8 -> w(0.88, -0.22, 0.08)
        {"name": "rightFlipper1",   "parent": 1,  "translation": (-0.64, -0.20, -0.08)}, # 9 -> w(-0.64, -0.18, 0.20)
        {"name": "rightFlipper2",   "parent": 9,  "translation": (-0.24, -0.04, -0.12)}, # 10 -> w(-0.88, -0.22, 0.08)
        {"name": "leftHindFlipper", "parent": 6,  "translation": (0.09, 0.0, -0.02)},    # 11 -> w(0.09, -0.05, -0.86)
        {"name": "rightHindFlipper","parent": 6,  "translation": (-0.09, 0.0, -0.02)},   # 12 -> w(-0.09, -0.05, -0.86)
        {"name": "eyelidL",         "parent": 3,  "translation": (eye_pos_l[0] - head_world[0], eye_pos_l[1] - head_world[1], eye_pos_l[2] - head_world[2])}, # 13
        {"name": "eyelidR",         "parent": 3,  "translation": (eye_pos_r[0] - head_world[0], eye_pos_r[1] - head_world[1], eye_pos_r[2] - head_world[2])}, # 14
    ]

    # 1. Plump round body + smooth spine weights
    body = build_yuki_body()
    spine_bones = [3, 2, 1, 0, 4, 5, 6]
    spine_z = [0.74, 0.48, 0.28, 0.0, -0.32, -0.62, -0.84]
    body["joints"], body["weights"] = assign_chain_weights_by_axis(body["positions"], spine_bones, spine_z, axis=2, sigma_scale=0.72)

    lid_l = build_yuki_eyelid(eye_pos_l, eye_r, rot_y=0.52)
    lid_l["joints"], lid_l["weights"] = assign_rigid_weight(len(lid_l["positions"]), 13)
    lid_r = build_yuki_eyelid(eye_pos_r, eye_r, rot_y=-0.52)
    lid_r["joints"], lid_r["weights"] = assign_rigid_weight(len(lid_r["positions"]), 14)

    body_full = merge_meshes([body, lid_l, lid_r])

    # 2. Cute plump webbed flippers
    fl = build_yuki_front_flipper(mirror_x=False)
    fl["joints"], fl["weights"] = assign_chain_weights_by_axis(fl["positions"], [1, 7, 8], [0.54, 0.76, 1.04], axis=0, sigma_scale=0.68)

    fr = build_yuki_front_flipper(mirror_x=True)
    fr["joints"], fr["weights"] = assign_chain_weights_by_axis(fr["positions"], [1, 9, 10], [-0.54, -0.76, -1.04], axis=0, sigma_scale=0.68)

    hl = build_yuki_hind_flipper(mirror_x=False)
    hl["joints"], hl["weights"] = assign_chain_weights_by_axis(hl["positions"], [6, 11], [-0.80, -1.08], axis=2, sigma_scale=0.72)

    hr = build_yuki_hind_flipper(mirror_x=True)
    hr["joints"], hr["weights"] = assign_chain_weights_by_axis(hr["positions"], [6, 12], [-0.80, -1.08], axis=2, sigma_scale=0.72)

    flippers = merge_meshes([fl, fr, hl, hr])

    # 3. Huge glossy boba-anime eyes nestled cleanly & smoothly flush on the round face!
    eye_l = make_sphere(center=eye_pos_l, radii=(eye_r * 0.92, eye_r * 0.98, eye_r * 0.82), n_lat=22, n_lon=28, rot_euler=(-0.08, 0.50, 0.0))
    eye_r_m = make_sphere(center=eye_pos_r, radii=(eye_r * 0.92, eye_r * 0.98, eye_r * 0.82), n_lat=22, n_lon=28, rot_euler=(-0.08, -0.50, 0.0))
    eyes = merge_meshes([eye_l, eye_r_m])
    eyes["joints"], eyes["weights"] = assign_rigid_weight(len(eyes["positions"]), 3)

    # 4. Prominent glossy heart button nose + cute ':3' smile + delicate upper eyelash arcs!
    nx, ny, nz = nose_surf[0], nose_surf[1] + 0.015, nose_surf[2] + 0.022
    nose_main = make_sphere(center=(nx, ny, nz), radii=(0.068, 0.044, 0.042), n_lat=14, n_lon=20)
    nose_l = make_sphere(center=(0.028, ny + 0.012, nz - 0.008), radii=(0.042, 0.032, 0.034), n_lat=12, n_lon=16)
    nose_r = make_sphere(center=(-0.028, ny + 0.012, nz - 0.008), radii=(0.042, 0.032, 0.034), n_lat=12, n_lon=16)

    # Cute anime ':3' cat/seal smile resting flush on front lower muzzle!
    t_m = np.linspace(-1.0, 1.0, 19)
    mouth_pts = []
    for tm in t_m:
        # Map along lower muzzle surface curve
        th_m = math.pi - tm * 0.42
        p_surf = eval_body_point(0.036 + 0.014 * abs(tm), th_m)
        # Cute ':3' upward dimples on corners & center dip
        p_surf[1] += 0.016 * math.cos(tm * math.pi * 1.5) + 0.010 * (tm * tm)
        p_surf[2] += 0.015
        mouth_pts.append(p_surf)
    mouth_tube = make_tube_along_curve(np.asarray(mouth_pts), np.full(19, 0.0075), n_theta=8)

    # Curved dark anime upper eyelash rim framing each boba eye
    lash_meshes = []
    for side in (1.0, -1.0):
        ex, ey, ez = (eye_pos_l if side > 0 else eye_pos_r)
        tl = np.linspace(-0.85, 0.92, 14)
        rot_y = 0.52 * side
        ang = tl * 0.98
        lx = np.sin(ang) * (eye_r * 0.93) * side
        ly = np.cos(ang) * (eye_r * 0.99) + 0.008
        lz = np.cos(ang * 0.72) * (eye_r * 0.83)
        cy, sy = math.cos(rot_y), math.sin(rot_y)
        wx = ex + lx * cy + lz * sy
        wy = ey + ly
        wz = ez - lx * sy + lz * cy
        pts_l = np.stack([wx, wy, wz], axis=1)
        r_l = 0.008 + 0.005 * np.cos(tl * 1.4)
        lash_meshes.append(make_tube_along_curve(pts_l, r_l, n_theta=8))

    dark_accents = merge_meshes([nose_main, nose_l, nose_r, mouth_tube] + lash_meshes)
    dark_accents["joints"], dark_accents["weights"] = assign_rigid_weight(len(dark_accents["positions"]), 3)

    # 5. Whiskers
    whiskers = build_yuki_whiskers()
    whiskers["joints"], whiskers["weights"] = assign_rigid_weight(len(whiskers["positions"]), 3)

    # Assemble GLB
    builder = GLBBuilder()
    coat_tex = builder.add_texture_pil(paint_yuki_coat_texture(1024))
    flip_tex = builder.add_texture_pil(paint_yuki_flipper_texture(512))
    # Deep glossy soulful boba-sapphire anime seal eyes with bright twin catchlights!
    eye_tex = builder.add_texture_pil(
        make_anime_eye_texture(
            size=512,
            top_color=(12, 16, 38),
            mid_color=(24, 42, 86),
            bottom_glow=(72, 178, 224),
            pupil_color=(6, 8, 18),
        )
    )

    mat_coat = builder.add_material("yuki_coat", texture_idx=coat_tex, roughness=0.80)
    mat_flip = builder.add_material("yuki_flippers", texture_idx=flip_tex, roughness=0.72)
    mat_eye = builder.add_material("yuki_eyes", texture_idx=eye_tex, roughness=0.08)
    mat_nose = builder.add_material("yuki_nose", base_color=(0.11, 0.12, 0.19, 1.0), roughness=0.20)
    mat_whisker = builder.add_material("yuki_whiskers", base_color=(0.95, 0.94, 0.90, 1.0), roughness=0.45)

    prims = [
        {**body_full, "material": mat_coat},
        {**flippers, "material": mat_flip},
        {**eyes, "material": mat_eye},
        {**dark_accents, "material": mat_nose},
        {**whiskers, "material": mat_whisker},
    ]
    glb_bytes = builder.build_model("yuki_seal", prims, bones=bones)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(glb_bytes)
    tri_count = sum(len(p["indices"]) // 3 for p in prims)
    print(f"Generated ROUND MOCHI {out_path}: {len(glb_bytes)/1024:.1f} KB, {tri_count:,} triangles, {len(bones)} bones")


if __name__ == "__main__":
    generate_yuki("/home/yuki/antigravity/yuki_game/public/models/yuki_seal.glb")
