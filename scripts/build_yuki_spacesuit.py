"""
High-quality sculpted & rigged 3D model of Yuki the Seal INSIDE a custom EVA Astronaut Spacesuit!
Shares Yuki's EXACT 15-bone skeletal hierarchy so every head turn, blink, flipper paddle,
spine undulation, and barrel roll works seamlessly when Yuki crosses the wormhole into Space!

Outputs: public/models/yuki_spacesuit.glb

Features:
- Yuki's full adorable round ringed-seal head, rosy cheeks, sparkling boba eyes, blinking eyelids,
  ':3' smile, heart button nose, and curved whiskers fully visible inside a crystal-clear spherical
  glass bubble astronaut helmet (`helmet_glass`).
- Champagne-gold anodized EVA neck locking collar (`suit_gold`) sealing the bubble helmet snugly
  at Yuki's neck.
- Plush quilted pearl-white NASA/JAXA-inspired pressurized EVA seal torso suit (`suit_fabric`)
  hugging Yuki's mochi-round body with vermilion-orange & deep-cobalt mission stripes, pressure-rib
  seams, and a golden heart-seal mission emblem patch on her left flank!
- Insulated flexible EVA flipper mittens & hind-flipper propulsion boots (`suit_limbs`).
- Dorsal PLSS Life-Support + Twin Relativistic Ion-Drive Jetpack (`suit_pack`, `suit_gold`,
  `suit_thruster_glow`) with glowing Cherenkov cyan-violet thruster bells & blinking comms antenna!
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
from build_yuki import (
    paint_yuki_coat_texture,
    yuki_body_ring,
    eval_body_point,
    build_yuki_whiskers,
    build_yuki_eyelid,
)
from build_dgx_spark import make_box


def paint_spacesuit_fabric_texture(size: int = 1024) -> Image.Image:
    """
    Hand-painted plush EVA spacesuit texture mapped across Yuki's suited body (s in [0.21, 1.0]):
      u in [0,1]: 0.0/1.0 = dorsal spine (+Y), 0.25 = left flank (+X), 0.5 = belly (-Y), 0.75 = right flank (-X)
      v in [0,1]: 0.0 = neck collar ring, 1.0 = tail boot tip
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size

    dorsal_ang = np.abs(((u + 0.5) % 1.0) - 0.5) * 2.0 * np.pi
    dorsal = np.cos(dorsal_ang) * 0.5 + 0.5
    side_factor = np.abs(np.sin(dorsal_ang))

    weave = tileable_fbm(size, size, octaves=3, seed=505, scale=28.0) - 0.5
    soft_noise = tileable_fbm(size, size, octaves=3, seed=606, scale=7.0) - 0.5

    # Crisp pearl-white NASA EVA thermal fabric with soft cool shadow seam shading
    pearl_white = np.array([244.0, 247.0, 252.0], dtype=np.float32)
    cool_silver = np.array([204.0, 214.0, 228.0], dtype=np.float32)
    eva_orange = np.array([246.0, 108.0, 48.0], dtype=np.float32)
    mission_navy = np.array([34.0, 56.0, 104.0], dtype=np.float32)
    gold_accent = np.array([238.0, 198.0, 98.0], dtype=np.float32)
    seam_slate = np.array([138.0, 152.0, 174.0], dtype=np.float32)

    rgb = lerp(cool_silver[None, None, :], pearl_white[None, None, :], (0.55 + 0.45 * dorsal)[:, :, None])

    # Subtle quilted thermal ribbing rings along torso
    rib = np.exp(-((np.sin(v * 28.0) ** 2) / 0.04)) * 0.22
    rgb = lerp(rgb, seam_slate[None, None, :], rib[:, :, None])

    # Longitudinal panel seams along flanks & ventral midline
    flank_seam = (
        np.exp(-((np.minimum(np.abs(u - 0.25), 1.0 - np.abs(u - 0.25)) / 0.005) ** 2))
        + np.exp(-((np.minimum(np.abs(u - 0.75), 1.0 - np.abs(u - 0.75)) / 0.005) ** 2))
    )
    rgb = lerp(rgb, seam_slate[None, None, :], np.clip(flank_seam * 0.42, 0.0, 0.5)[:, :, None])

    # Iconic bright international-orange EVA mission chest/shoulder stripe (v ~ 0.14..0.22)
    orange_band = smoothstep(0.11, 0.13, v) * (1.0 - smoothstep(0.20, 0.22, v))
    rgb = lerp(rgb, eva_orange[None, None, :], orange_band[:, :, None] * 0.94)

    # Sleek cobalt-navy accent stripe right behind the orange band (v ~ 0.23..0.27)
    navy_band = smoothstep(0.225, 0.238, v) * (1.0 - smoothstep(0.268, 0.282, v))
    rgb = lerp(rgb, mission_navy[None, None, :], navy_band[:, :, None] * 0.92)

    # Rear tail cuff orange safety band (v ~ 0.78..0.85)
    tail_band = smoothstep(0.77, 0.79, v) * (1.0 - smoothstep(0.84, 0.86, v))
    rgb = lerp(rgb, eva_orange[None, None, :], tail_band[:, :, None] * 0.88)

    # Cute quilted grey-navy belly thermal shield pad
    belly_pad = smoothstep(0.26, 0.14, dorsal) * smoothstep(0.08, 0.16, v) * (1.0 - smoothstep(0.70, 0.78, v))
    rgb = lerp(rgb, cool_silver[None, None, :] * 0.90, belly_pad[:, :, None] * 0.55)

    # Iconic Yuki-chan GOLDEN HEART-SEAL MISSION PATCH on her left hip/flank (u = 0.16, v = 0.56)!
    du_p = ((u - 0.16 + 0.5) % 1.0) - 0.5
    dv_p = v - 0.56
    pr = np.sqrt((du_p * 2.0 / 0.095) ** 2 + (dv_p / 0.072) ** 2)
    patch_bg = 1.0 - smoothstep(0.92, 1.02, pr)
    patch_rim = np.exp(-((pr - 0.96) / 0.08) ** 2)
    rgb = lerp(rgb, mission_navy[None, None, :], patch_bg[:, :, None] * 0.95)
    rgb = lerp(rgb, gold_accent[None, None, :], np.clip(patch_rim * 0.95, 0.0, 1.0)[:, :, None])

    # Golden heart emblem centered inside the circular mission patch!
    hx = (du_p * 2.0) / 0.045
    hy = -dv_p / 0.036
    hy_s = hy + 0.14 - 0.62 * np.power(np.abs(hx), 0.72)
    hr = np.sqrt((hx * 0.92) ** 2 + (hy_s * 1.08) ** 2)
    heart_fill = 1.0 - smoothstep(0.66, 0.84, hr)
    rgb = lerp(rgb, gold_accent[None, None, :], (heart_fill * patch_bg)[:, :, None] * 0.96)

    # Subtle NASA-style dark grey velcro/tether tabs on right flank
    du_r = ((u - 0.84 + 0.5) % 1.0) - 0.5
    dv_r = v - 0.48
    tab = (1.0 - smoothstep(0.025, 0.032, np.abs(du_r))) * (1.0 - smoothstep(0.020, 0.026, np.abs(dv_r)))
    rgb = lerp(rgb, mission_navy[None, None, :], tab[:, :, None] * 0.85)
    # Tiny cyan telemetry stripe on tab
    tab_led = (1.0 - smoothstep(0.016, 0.020, np.abs(du_r))) * (1.0 - smoothstep(0.004, 0.007, np.abs(dv_r - 0.008)))
    rgb = lerp(rgb, np.array([105.0, 238.0, 255.0], dtype=np.float32)[None, None, :], tab_led[:, :, None])

    rgb += (weave * 7.5 + soft_noise * 4.5 + side_factor * 2.0)[:, :, None]

    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def paint_suit_limb_texture(size: int = 512) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    fbm = tileable_fbm(size, size, octaves=3, seed=717, scale=12.0) - 0.5

    white = np.array([234.0, 240.0, 248.0], dtype=np.float32)
    cuff = np.array([242.0, 108.0, 50.0], dtype=np.float32)
    glove = np.array([46.0, 68.0, 114.0], dtype=np.float32)

    rgb = lerp(white[None, None, :], cuff[None, None, :], (smoothstep(0.28, 0.34, u) * (1.0 - smoothstep(0.46, 0.52, u)))[:, :, None])
    rgb = lerp(rgb, glove[None, None, :], smoothstep(0.50, 0.60, u)[:, :, None])
    rgb += fbm[:, :, None] * 7.0

    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def build_yuki_head_inside_helmet():
    """Keep Yuki's full adorable snow-white head/face & neck up to s = 0.25 inside the helmet!"""
    t = np.linspace(0.0, 1.0, 42)
    s_samples = 0.25 * (0.5 - 0.5 * np.cos(t * np.pi))
    mesh = make_loft_surface(s_samples, yuki_body_ring, n_theta=64)
    # Remap V UV so it samples the exact [0, 0.25] face region of paint_yuki_coat_texture!
    uv = mesh["uvs"].copy()
    uv[:, 1] = uv[:, 1] * 0.25
    mesh["uvs"] = uv
    return mesh


def build_spacesuit_torso():
    """
    Pressurized quilted EVA spacesuit lofted smoothly around Yuki's iconic round mochi body
    from neck collar (s = 0.205) down to tail (s = 1.0), puffed out cleanly by +0.048m!
    """
    def suit_ring(s_norm, th):
        s_body = lerp(0.205, 1.0, s_norm)
        x, y, z = yuki_body_ring(s_body, th)
        # Puff outward smoothly to wrap Yuki's chubby silhouette inside quilted thermal padding!
        puff = 1.072 + 0.014 * np.sin(s_norm * 24.0) * smoothstep(0.06, 0.20, s_norm) * (1.0 - smoothstep(0.84, 0.96, s_norm))
        # Taper cleanly right into neck collar at s_norm = 0 and rounded cap at tail s_norm = 1
        collar_pinch = 1.0 - 0.04 * (1.0 - smoothstep(0.0, 0.08, s_norm))
        return x * puff * collar_pinch, y * puff * collar_pinch, z

    t = np.linspace(0.0, 1.0, 78)
    s_samples = 0.5 - 0.5 * np.cos(t * np.pi)
    return make_loft_surface(s_samples, suit_ring, n_theta=64)


def build_neck_collar_ring():
    """Champagne-gold anodized EVA helmet locking collar encircling Yuki's neck at s ~ 0.208!"""
    s_c = 0.208
    n_th = 56
    th = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    xs, ys, zs = yuki_body_ring(np.full_like(th, s_c), th)
    # Slightly expanded gold collar ring sitting snugly around neck and supporting the bubble dome
    pts = np.stack([xs * 1.075, ys * 1.075, zs + 0.015], axis=1)
    # Close loop cleanly
    pts_loop = np.vstack([pts, pts[0:1]])
    radii = np.full(len(pts_loop), 0.048)
    ring = make_tube_along_curve(pts_loop, radii, n_theta=14, cap_start=False, cap_end=False)

    # 4 cute gold helmet locking latches evenly spaced around collar
    latches = []
    for k in range(4):
        idx = int((k + 0.5) * n_th / 4) % n_th
        p = pts[idx]
        latches.append(make_sphere(center=(float(p[0] * 1.05), float(p[1] * 1.05), float(p[2] + 0.02)), radii=(0.042, 0.042, 0.052), n_lat=10, n_lon=14))
    return merge_meshes([ring] + latches)


def build_helmet_glass_dome():
    """
    Crystal-clear spherical bubble astronaut helmet fully enclosing Yuki's adorable face,
    sparkling boba eyes, rosy cheeks, and curved whiskers!
    """
    # Compute bounds of head + whiskers: z in [0.46, 1.02], x in [-0.46, 0.46], y in [-0.38, 0.46]
    # Spherical dome centered at (0, 0.055, 0.655) with radius 0.535 cleanly clears whiskers & meets collar!
    n_lat, n_lon = 28, 40
    # Cover front hemisphere + rear dome down to collar ring (polar angle alpha from 0 at +Z nose to 0.72*pi at collar)
    alpha = np.linspace(0.0, math.pi * 0.69, n_lat + 1)[:, None]
    phi = np.linspace(0.0, 2.0 * math.pi, n_lon + 1)[None, :]

    rx, ry, rz = 0.555, 0.495, 0.505
    cx, cy, cz = 0.0, 0.045, 0.645

    x = cx + rx * np.sin(alpha) * np.sin(phi)
    y = cy + ry * np.sin(alpha) * np.cos(phi)
    z = np.broadcast_to(cz + rz * np.cos(alpha), x.shape)

    pos = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    u = np.broadcast_to(phi / (2.0 * math.pi), x.shape)
    v = np.broadcast_to(alpha / (math.pi * 0.69), x.shape)
    uvs = np.stack([u, v], axis=-1).reshape(-1, 2).astype(np.float32)

    idx = make_grid_indices(n_lat, n_lon)
    nrm = compute_smooth_normals(pos, idx)
    out_dir = pos - np.array([cx, cy, cz], dtype=np.float32)
    if np.mean(np.sum(nrm * out_dir, axis=1)) < 0:
        idx = idx.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
        nrm = -nrm

    return {"positions": pos, "normals": nrm, "uvs": uvs, "indices": idx}


def build_suited_front_flipper(mirror_x: bool = False):
    """Insulated EVA flipper mittens wrapping Yuki's front flippers!"""
    def span_fn(u):
        return 0.53 * u

    def chord_fn(u):
        return 0.27 + 0.17 * np.sin(u * np.pi * 0.90) - 0.08 * (u ** 2.2)

    def thick_fn(u):
        return 0.086 * (1.0 - 0.58 * (u ** 0.85)) + 0.022

    def sweep_fn(u):
        return -0.26 * (u ** 1.3) + 0.04 * np.sin(u * np.pi)

    def dihedral_fn(u):
        return -0.10 * (u ** 1.15) + 0.025 * np.sin(u * np.pi)

    def scallop_fn(u, tt):
        edge_zone = smoothstep(0.65, 0.96, u) * smoothstep(0.15, -0.65, np.cos(tt))
        digits = 0.5 + 0.5 * np.sin(tt * 3.0)
        return edge_zone * digits * 0.16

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
        root_offset=(0.66, -0.18, 0.20),
        rot_euler=(0.08, -0.24, -0.18),
    )


def build_suited_hind_flipper(mirror_x: bool = False):
    """Sleek EVA propulsion hind-flipper boots!"""
    def span_fn(u):
        return 0.49 * u

    def chord_fn(u):
        return 0.16 + 0.28 * (u ** 0.78) * (1.0 - 0.22 * (u ** 3.5))

    def thick_fn(u):
        return 0.068 * (1.0 - 0.62 * (u ** 0.8)) + 0.018

    def sweep_fn(u):
        return 0.04 * np.sin(u * np.pi)

    def dihedral_fn(u):
        return 0.015 * np.sin(u * np.pi)

    def scallop_fn(u, tt):
        tip_zone = smoothstep(0.62, 0.96, u)
        toes = 0.5 + 0.5 * np.cos(tt * 3.0)
        return tip_zone * toes * 0.18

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
        root_offset=(0.09, -0.05, -0.85),
        rot_euler=(0.15, math.pi * 0.5 - 0.34, 0.06),
    )


def build_plss_jetpack():
    """
    Compact dorsal PLSS Life-Support Backpack + Twin Relativistic Cherenkov Ion-Drive Nozzles
    mounted snugly atop Yuki's upper back (chest bone)!
    """
    # Main white life-support housing sitting smoothly atop Yuki's back (y ~ 0.68, z ~ 0.10)
    main_housing = make_box(center=(0.0, 0.73, 0.08), size=(0.56, 0.22, 0.52), rot_euler=(-0.08, 0.0, 0.0), taper_top=(0.88, 0.88))
    side_pod_l = make_sphere(center=(0.29, 0.70, 0.05), radii=(0.11, 0.11, 0.26), n_lat=12, n_lon=16)
    side_pod_r = make_sphere(center=(-0.29, 0.70, 0.05), radii=(0.11, 0.11, 0.26), n_lat=12, n_lon=16)
    pack_body = merge_meshes([main_housing, side_pod_l, side_pod_r])

    # Dark metallic thruster bells + antenna mast
    metal_parts = []
    glow_parts = []
    for sx in (-0.19, 0.19):
        # Angled bell nozzle pointing rearward (-Z)
        bell_pts = np.array([
            [sx, 0.71, -0.14],
            [sx * 1.06, 0.70, -0.25],
            [sx * 1.12, 0.69, -0.35],
        ])
        metal_parts.append(make_tube_along_curve(bell_pts, np.array([0.072, 0.088, 0.112]), n_theta=14, cap_start=True, cap_end=False))
        # Luminous Cherenkov cyan-violet ion core inside nozzle mouth!
        glow_parts.append(make_sphere(center=(sx * 1.10, 0.69, -0.33), radii=(0.086, 0.086, 0.048), n_lat=10, n_lon=14))

    # Cute dorsal comms antenna rising from right rear of PLSS
    ant_pts = np.array([
        [-0.22, 0.82, -0.08],
        [-0.24, 1.02, -0.14],
        [-0.26, 1.18, -0.20],
    ])
    metal_parts.append(make_tube_along_curve(ant_pts, np.array([0.016, 0.011, 0.008]), n_theta=8, cap_start=True, cap_end=True))
    # Glowing golden-cyan antenna beacon bulb + life-support telemetry bar
    glow_parts.append(make_sphere(center=(-0.26, 1.20, -0.205), radii=(0.032, 0.032, 0.032), n_lat=10, n_lon=12))
    glow_parts.append(make_box(center=(0.0, 0.845, 0.10), size=(0.24, 0.025, 0.06), rot_euler=(-0.08, 0.0, 0.0)))

    # Dorsal strap mount plate hugging Yuki's back
    strap_plate = make_box(center=(0.0, 0.63, 0.08), size=(0.64, 0.06, 0.34), rot_euler=(-0.08, 0.0, 0.0))
    metal_parts.append(strap_plate)

    return pack_body, merge_meshes(metal_parts), merge_meshes(glow_parts)


def generate_yuki_spacesuit(out_path: str):
    eye_surf_l = eval_body_point(0.095, 0.88)
    eye_surf_r = eval_body_point(0.095, 2.0 * math.pi - 0.88)
    eye_r = 0.098
    eye_pos_l = tuple((eye_surf_l + np.array([-0.026, -0.010, -0.016])).tolist())
    eye_pos_r = tuple((eye_surf_r + np.array([0.026, -0.010, -0.016])).tolist())
    nose_surf = eval_body_point(0.008, 0.15)
    head_world = (0.0, 0.06, 0.62)

    # EXACT same 15-bone rig as yuki_seal.glb!
    bones = [
        {"name": "root",            "parent": -1, "translation": (0.0, 0.0, 0.0)},
        {"name": "chest",           "parent": 0,  "translation": (0.0, 0.02, 0.28)},
        {"name": "neck",            "parent": 1,  "translation": (0.0, 0.02, 0.20)},
        {"name": "head",            "parent": 2,  "translation": (0.0, 0.02, 0.14)},
        {"name": "spine1",          "parent": 0,  "translation": (0.0, -0.01, -0.32)},
        {"name": "spine2",          "parent": 4,  "translation": (0.0, -0.02, -0.30)},
        {"name": "tailBase",        "parent": 5,  "translation": (0.0, -0.02, -0.22)},
        {"name": "leftFlipper1",    "parent": 1,  "translation": (0.64, -0.20, -0.08)},
        {"name": "leftFlipper2",    "parent": 7,  "translation": (0.24, -0.04, -0.12)},
        {"name": "rightFlipper1",   "parent": 1,  "translation": (-0.64, -0.20, -0.08)},
        {"name": "rightFlipper2",   "parent": 9,  "translation": (-0.24, -0.04, -0.12)},
        {"name": "leftHindFlipper", "parent": 6,  "translation": (0.09, 0.0, -0.02)},
        {"name": "rightHindFlipper","parent": 6,  "translation": (-0.09, 0.0, -0.02)},
        {"name": "eyelidL",         "parent": 3,  "translation": (eye_pos_l[0] - head_world[0], eye_pos_l[1] - head_world[1], eye_pos_l[2] - head_world[2])},
        {"name": "eyelidR",         "parent": 3,  "translation": (eye_pos_r[0] - head_world[0], eye_pos_r[1] - head_world[1], eye_pos_r[2] - head_world[2])},
    ]

    spine_bones = [3, 2, 1, 0, 4, 5, 6]
    spine_z = [0.74, 0.48, 0.28, 0.0, -0.32, -0.62, -0.84]

    # 1. Yuki's cute head + eyelids inside helmet
    head_mesh = build_yuki_head_inside_helmet()
    head_mesh["joints"], head_mesh["weights"] = assign_chain_weights_by_axis(head_mesh["positions"], [3, 2, 1], [0.74, 0.48, 0.28], axis=2, sigma_scale=0.68)
    lid_l = build_yuki_eyelid(eye_pos_l, eye_r, rot_y=0.52)
    lid_l["joints"], lid_l["weights"] = assign_rigid_weight(len(lid_l["positions"]), 13)
    lid_r = build_yuki_eyelid(eye_pos_r, eye_r, rot_y=-0.52)
    lid_r["joints"], lid_r["weights"] = assign_rigid_weight(len(lid_r["positions"]), 14)
    head_full = merge_meshes([head_mesh, lid_l, lid_r])

    # 2. Eyes, nose, smile, lashes, whiskers (all bound rigidly to head bone 3)
    eye_l = make_sphere(center=eye_pos_l, radii=(eye_r * 0.92, eye_r * 0.98, eye_r * 0.82), n_lat=22, n_lon=28, rot_euler=(-0.08, 0.50, 0.0))
    eye_r_m = make_sphere(center=eye_pos_r, radii=(eye_r * 0.92, eye_r * 0.98, eye_r * 0.82), n_lat=22, n_lon=28, rot_euler=(-0.08, -0.50, 0.0))
    eyes = merge_meshes([eye_l, eye_r_m])
    eyes["joints"], eyes["weights"] = assign_rigid_weight(len(eyes["positions"]), 3)

    nx, ny, nz = nose_surf[0], nose_surf[1] + 0.015, nose_surf[2] + 0.022
    nose_main = make_sphere(center=(nx, ny, nz), radii=(0.068, 0.044, 0.042), n_lat=14, n_lon=20)
    nose_l = make_sphere(center=(0.028, ny + 0.012, nz - 0.008), radii=(0.042, 0.032, 0.034), n_lat=12, n_lon=16)
    nose_r = make_sphere(center=(-0.028, ny + 0.012, nz - 0.008), radii=(0.042, 0.032, 0.034), n_lat=12, n_lon=16)

    t_m = np.linspace(-1.0, 1.0, 19)
    mouth_pts = []
    for tm in t_m:
        th_m = math.pi - tm * 0.42
        p_surf = eval_body_point(0.036 + 0.014 * abs(tm), th_m)
        p_surf[1] += 0.016 * math.cos(tm * math.pi * 1.5) + 0.010 * (tm * tm)
        p_surf[2] += 0.015
        mouth_pts.append(p_surf)
    mouth_tube = make_tube_along_curve(np.asarray(mouth_pts), np.full(19, 0.0075), n_theta=8)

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
        pts_l = np.stack([ex + lx * cy + lz * sy, ey + ly, ez - lx * sy + lz * cy], axis=1)
        lash_meshes.append(make_tube_along_curve(pts_l, 0.008 + 0.005 * np.cos(tl * 1.4), n_theta=8))

    dark_accents = merge_meshes([nose_main, nose_l, nose_r, mouth_tube] + lash_meshes)
    dark_accents["joints"], dark_accents["weights"] = assign_rigid_weight(len(dark_accents["positions"]), 3)

    whiskers = build_yuki_whiskers()
    whiskers["joints"], whiskers["weights"] = assign_rigid_weight(len(whiskers["positions"]), 3)

    # 3. Quilted EVA spacesuit torso
    suit_torso = build_spacesuit_torso()
    suit_torso["joints"], suit_torso["weights"] = assign_chain_weights_by_axis(suit_torso["positions"], spine_bones, spine_z, axis=2, sigma_scale=0.72)

    # 4. EVA flipper mittens & hind boots
    fl = build_suited_front_flipper(mirror_x=False)
    fl["joints"], fl["weights"] = assign_chain_weights_by_axis(fl["positions"], [1, 7, 8], [0.54, 0.76, 1.04], axis=0, sigma_scale=0.68)
    fr = build_suited_front_flipper(mirror_x=True)
    fr["joints"], fr["weights"] = assign_chain_weights_by_axis(fr["positions"], [1, 9, 10], [-0.54, -0.76, -1.04], axis=0, sigma_scale=0.68)
    hl = build_suited_hind_flipper(mirror_x=False)
    hl["joints"], hl["weights"] = assign_chain_weights_by_axis(hl["positions"], [6, 11], [-0.80, -1.08], axis=2, sigma_scale=0.72)
    hr = build_suited_hind_flipper(mirror_x=True)
    hr["joints"], hr["weights"] = assign_chain_weights_by_axis(hr["positions"], [6, 12], [-0.80, -1.08], axis=2, sigma_scale=0.72)
    suit_limbs = merge_meshes([fl, fr, hl, hr])

    # 5. Gold helmet neck collar (follows neck bone 2)
    collar = build_neck_collar_ring()
    collar["joints"], collar["weights"] = assign_rigid_weight(len(collar["positions"]), 2)

    # 6. Clear spherical bubble helmet glass dome (follows neck bone 2 so Yuki can still tilt her cute head slightly inside!)
    helmet_glass = build_helmet_glass_dome()
    helmet_glass["joints"], helmet_glass["weights"] = assign_rigid_weight(len(helmet_glass["positions"]), 2)

    # 7. Dorsal PLSS Relativistic Ion-Drive Jetpack (follows chest bone 1!)
    pack_body, pack_metal, pack_glow = build_plss_jetpack()
    pack_body["joints"], pack_body["weights"] = assign_rigid_weight(len(pack_body["positions"]), 1)
    pack_metal["joints"], pack_metal["weights"] = assign_rigid_weight(len(pack_metal["positions"]), 1)
    pack_glow["joints"], pack_glow["weights"] = assign_rigid_weight(len(pack_glow["positions"]), 1)

    builder = GLBBuilder()
    coat_tex = builder.add_texture_pil(paint_yuki_coat_texture(1024))
    suit_tex = builder.add_texture_pil(paint_spacesuit_fabric_texture(1024))
    limb_tex = builder.add_texture_pil(paint_suit_limb_texture(512))
    eye_tex = builder.add_texture_pil(
        make_anime_eye_texture(
            size=512,
            top_color=(12, 16, 38),
            mid_color=(24, 42, 86),
            bottom_glow=(72, 178, 224),
            pupil_color=(6, 8, 18),
        )
    )

    mat_coat = builder.add_material("yuki_coat", texture_idx=coat_tex, roughness=0.78)
    mat_eye = builder.add_material("yuki_eyes", texture_idx=eye_tex, roughness=0.08)
    mat_nose = builder.add_material("yuki_nose", base_color=(0.11, 0.12, 0.19, 1.0), roughness=0.20)
    mat_whisker = builder.add_material("yuki_whiskers", base_color=(0.95, 0.94, 0.90, 1.0), roughness=0.45)

    mat_suit = builder.add_material("suit_fabric", texture_idx=suit_tex, roughness=0.58)
    mat_limbs = builder.add_material("suit_limbs", texture_idx=limb_tex, roughness=0.55)
    mat_gold = builder.add_material("suit_gold", base_color=(0.92, 0.76, 0.36, 1.0), metallic=0.82, roughness=0.24)
    mat_pack = builder.add_material("suit_pack", base_color=(0.92, 0.94, 0.98, 1.0), metallic=0.12, roughness=0.42)
    mat_metal = builder.add_material("suit_metal", base_color=(0.24, 0.28, 0.36, 1.0), metallic=0.85, roughness=0.28)
    mat_thruster = builder.add_material("suit_thruster_glow", base_color=(0.45, 0.92, 1.0, 1.0), emissive=(0.42, 0.88, 1.0), roughness=0.15)
    mat_glass = builder.add_material("helmet_glass", base_color=(0.82, 0.95, 1.0, 0.24), metallic=0.05, roughness=0.06, double_sided=False)

    prims = [
        {**head_full, "material": mat_coat},
        {**eyes, "material": mat_eye},
        {**dark_accents, "material": mat_nose},
        {**whiskers, "material": mat_whisker},
        {**suit_torso, "material": mat_suit},
        {**suit_limbs, "material": mat_limbs},
        {**collar, "material": mat_gold},
        {**pack_body, "material": mat_pack},
        {**pack_metal, "material": mat_metal},
        {**pack_glow, "material": mat_thruster},
        {**helmet_glass, "material": mat_glass},
    ]

    glb_bytes = builder.build_model("yuki_spacesuit", prims, bones=bones)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(glb_bytes)
    tri_count = sum(len(p["indices"]) // 3 for p in prims)
    print(f"Generated SPACE-SUIT YUKI {out_path}: {len(glb_bytes)/1024:.1f} KB, {tri_count:,} triangles, {len(bones)} bones")


if __name__ == "__main__":
    generate_yuki_spacesuit("/home/yuki/antigravity/yuki_game/public/models/yuki_spacesuit.glb")
