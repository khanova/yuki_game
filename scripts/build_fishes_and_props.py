"""
High-quality sculpted tropical fish species & BotW-inspired ocean reef/ruin props:
- fish_clown.glb (Clownfish)
- fish_tang.glb (Regal Blue Tang)
- fish_butterfly.glb (Golden Moorish Idol / Butterflyfish with banner streamer)
- fish_sardine.glb (Iridescent Silver-Aqua Sardine for schooling baitballs)
- coral_staghorn.glb, coral_table.glb, coral_brain.glb
- ruin_arch.glb, ruin_pillar.glb, sea_pearl.glb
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
    tileable_fbm,
    make_anime_eye_texture,
    compute_smooth_normals,
    ensure_outward_winding,
    make_grid_indices,
)


def _build_generic_fish(
    out_path: str,
    name: str,
    length: float,
    height_fn,
    width_fn,
    dorsal_fn,
    anal_fn,
    caudal_fn,
    pec_cfg: dict,
    eye_cfg: dict,
    tex_img: Image.Image,
    eye_colors=((20, 26, 46), (55, 110, 155), (150, 225, 245)),
):
    """Build a sculpted high-detail fish mesh facing +Z with separate glossy eyes."""
    s_vals = np.linspace(0.0, 1.0, 34)
    z0, z1 = length * 0.5, -length * 0.5

    def ring_fn(s, th):
        z = lerp(z0, z1, s)
        cap_f = np.sqrt(np.clip(1.0 - np.power(np.maximum(0.045 - s, 0.0) / 0.045, 2.0), 1e-5, 1.0))
        cap_b = np.sqrt(np.clip(1.0 - np.power(np.maximum(s - 0.94, 0.0) / 0.06, 2.0), 1e-5, 1.0))
        rx = width_fn(s) * cap_f * cap_b
        ry = height_fn(s) * cap_f * cap_b
        ct, st = np.cos(th), np.sin(th)
        x = rx * st
        y = ry * ct
        return x, y, np.broadcast_to(z, x.shape)

    body = make_loft_surface(s_vals, ring_fn, n_theta=32)

    # Vertical plane fins (dorsal, anal, caudal) built as smooth double-sided thin hydrofoil sheets
    def make_vertical_fin(z_start, z_end, y_base_fn, y_tip_fn, thick_max, uv_v0, uv_v1, uv_u=0.05):
        nu, nv = 22, 12
        su = np.linspace(0.0, 1.0, nu + 1)[:, None]
        th = np.linspace(0.0, 2.0 * np.pi, nv + 1)[None, :]
        zf = lerp(z_start, z_end, su)
        yb = y_base_fn(su)
        yt = y_tip_fn(su)
        # Span factor along fin height: 0 at base, 1 at outer tip (cos(th) runs around top/bottom)
        span_t = 0.5 - 0.5 * np.cos(th)  # 0 at base (th=0), 1 at outer edge (th=pi)
        # Smoothly pinch thickness to zero at outer edge and ends
        end_env = np.sin(su * np.pi) ** 0.35
        x_thick = np.sin(th) * thick_max * (1.0 - 0.85 * span_t) * end_env
        y_pos = lerp(yb, yt, span_t)
        pos = np.stack([x_thick, y_pos, np.broadcast_to(zf, x_thick.shape)], axis=-1).reshape(-1, 3).astype(np.float32)
        u_uv = np.full(x_thick.shape, uv_u, dtype=np.float32)
        v_uv = np.broadcast_to(lerp(uv_v0, uv_v1, su), x_thick.shape).astype(np.float32)
        uvs = np.stack([u_uv, v_uv], axis=-1).reshape(-1, 2)
        idx = ensure_outward_winding(pos, make_grid_indices(nu, nv))
        nrm = compute_smooth_normals(pos, idx)
        return {"positions": pos, "normals": nrm, "uvs": uvs, "indices": idx}

    parts = [body]
    parts.append(make_vertical_fin(*dorsal_fn, uv_u=0.04))
    parts.append(make_vertical_fin(*anal_fn, uv_u=0.48))

    # Caudal tail fin (spreads vertically along Y as Z goes further back!)
    z_c0, z_c1, y_spread_fn, fork_fn, c_thick = caudal_fn
    nu_c, nv_c = 18, 16
    su_c = np.linspace(0.0, 1.0, nu_c + 1)[:, None]  # 0 base -> 1 trailing tip
    # Parameter around vertical fan cross-section: th in [0, 2pi], where cos(th) runs from top lobe (+1) to bottom lobe (-1)
    th_c = np.linspace(0.0, 2.0 * np.pi, nv_c + 1)[None, :]
    lobe_y = np.cos(th_c)  # +1 top, -1 bottom
    z_fork = fork_fn(np.abs(lobe_y)) * su_c
    zc = lerp(z_c0, z_c1, su_c) + z_fork
    yc = lobe_y * y_spread_fn(su_c)
    xc = np.sin(th_c) * c_thick * (1.0 - 0.82 * su_c) * (1.0 - 0.3 * np.abs(lobe_y))
    pos_c = np.stack([xc, yc, zc], axis=-1).reshape(-1, 3).astype(np.float32)
    uv_c = np.stack([
        np.broadcast_to(0.25 + 0.25 * lobe_y, xc.shape),
        np.broadcast_to(lerp(0.86, 0.99, su_c), xc.shape),
    ], axis=-1).reshape(-1, 2).astype(np.float32)
    idx_c = ensure_outward_winding(pos_c, make_grid_indices(nu_c, nv_c))
    nrm_c = compute_smooth_normals(pos_c, idx_c)
    parts.append({"positions": pos_c, "normals": nrm_c, "uvs": uv_c, "indices": idx_c})

    # Pectoral side fins
    for mirror in (False, True):
        pf = make_hydrofoil_fin(
            span_fn=lambda u: pec_cfg["span"] * u,
            chord_fn=lambda u: pec_cfg["chord"] * (0.55 + 0.65 * np.sin(u * np.pi * 0.85)),
            thick_fn=lambda u: pec_cfg["thick"] * (1.0 - 0.75 * u) + 0.003,
            sweep_fn=lambda u: -pec_cfg["sweep"] * (u ** 1.25),
            dihedral_fn=lambda u: -pec_cfg["dihedral"] * u,
            n_span=12,
            n_chord=12,
            mirror_x=mirror,
            root_offset=pec_cfg["offset"],
            rot_euler=pec_cfg.get("rot", (0.12, -0.35, -0.25)),
            uv_rect=(0.24, 0.35, 0.28, 0.55),
        )
        parts.append(pf)

    fish_mesh = merge_meshes(parts)

    # Expressive anime fish eyes
    ex, ey, ez = eye_cfg["pos"]
    er = eye_cfg["r"]
    el = make_sphere(center=(ex, ey, ez), radii=(er * 0.72, er, er), n_lat=12, n_lon=16, rot_euler=(0.0, 1.15, 0.0))
    er_m = make_sphere(center=(-ex, ey, ez), radii=(er * 0.72, er, er), n_lat=12, n_lon=16, rot_euler=(0.0, -1.15, 0.0))
    eyes = merge_meshes([el, er_m])

    builder = GLBBuilder()
    tex_id = builder.add_texture_pil(tex_img)
    eye_tex_id = builder.add_texture_pil(make_anime_eye_texture(256, *eye_colors))
    mat_body = builder.add_material(f"{name}_body", texture_idx=tex_id, roughness=0.45)
    mat_eye = builder.add_material(f"{name}_eye", texture_idx=eye_tex_id, roughness=0.10)

    glb_bytes = builder.build_model(name, [
        {**fish_mesh, "material": mat_body},
        {**eyes, "material": mat_eye},
    ])
    with open(out_path, "wb") as f:
        f.write(glb_bytes)
    tris = (len(fish_mesh["indices"]) + len(eyes["indices"])) // 3
    print(f"Generated {out_path}: {len(glb_bytes)/1024:.1f} KB, {tris:,} triangles")


def paint_clownfish_tex(size: int = 512) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u, v = xx / size, yy / size
    fbm = tileable_fbm(size, size, octaves=3, seed=11, scale=10.0) - 0.5

    orange = np.array([250.0, 118.0, 34.0], dtype=np.float32)
    deep_or = np.array([224.0, 74.0, 22.0], dtype=np.float32)
    white = np.array([252.0, 250.0, 246.0], dtype=np.float32)
    ink = np.array([26.0, 24.0, 34.0], dtype=np.float32)

    dorsal = np.cos(((u + 0.5) % 1.0 - 0.5) * 2.0 * np.pi) * 0.5 + 0.5
    rgb = lerp(orange[None, None, :], deep_or[None, None, :], smoothstep(0.4, 0.9, dorsal)[:, :, None])

    # Three iconic vertical wavy white stripes with crisp dark ink borders!
    wave = 0.022 * np.sin(dorsal * np.pi)
    stripes = [(0.22, 0.055), (0.52, 0.068), (0.80, 0.042)]
    for sv, sw in stripes:
        dist = np.abs(v - (sv + wave * (1.0 if sv == 0.52 else 0.4)))
        border = 1.0 - smoothstep(sw, sw + 0.020, dist)
        core = 1.0 - smoothstep(sw - 0.015, sw, dist)
        rgb = lerp(rgb, ink[None, None, :], border[:, :, None] * 0.92)
        rgb = lerp(rgb, white[None, None, :], core[:, :, None])

    # Dark ink trim on tail edge
    tail_trim = smoothstep(0.92, 0.98, v)
    rgb = lerp(rgb, ink[None, None, :], tail_trim[:, :, None] * 0.85)
    rgb += fbm[:, :, None] * 8.0
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def paint_bluetang_tex(size: int = 512) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u, v = xx / size, yy / size
    fbm = tileable_fbm(size, size, octaves=3, seed=22, scale=10.0) - 0.5

    cobalt = np.array([32.0, 108.0, 232.0], dtype=np.float32)
    sky = np.array([62.0, 152.0, 246.0], dtype=np.float32)
    navy = np.array([18.0, 26.0, 56.0], dtype=np.float32)
    yellow = np.array([255.0, 224.0, 48.0], dtype=np.float32)

    dorsal = np.cos(((u + 0.5) % 1.0 - 0.5) * 2.0 * np.pi) * 0.5 + 0.5
    rgb = lerp(sky[None, None, :], cobalt[None, None, :], smoothstep(0.25, 0.80, dorsal)[:, :, None])

    # Iconic painter's-palette dark navy swoosh along upper back curving around oval blue window!
    swoosh = smoothstep(0.62, 0.72, dorsal) * smoothstep(0.18, 0.25, v) * (1.0 - smoothstep(0.84, 0.90, v))
    oval_cut = np.exp(-(((v - 0.55) / 0.14) ** 2 + ((dorsal - 0.72) / 0.11) ** 2))
    palette = np.clip(swoosh - oval_cut * 1.2, 0.0, 1.0)
    rgb = lerp(rgb, navy[None, None, :], palette[:, :, None] * 0.95)

    # Vivid sunny lemon-yellow wedge tail!
    tail_yellow = smoothstep(0.76, 0.85, v)
    rgb = lerp(rgb, yellow[None, None, :], tail_yellow[:, :, None])
    rgb += fbm[:, :, None] * 8.0
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def paint_butterfly_tex(size: int = 512) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u, v = xx / size, yy / size
    fbm = tileable_fbm(size, size, octaves=3, seed=33, scale=10.0) - 0.5

    cream_gold = np.array([252.0, 232.0, 118.0], dtype=np.float32)
    bright_gold = np.array([255.0, 198.0, 48.0], dtype=np.float32)
    pearl = np.array([252.0, 250.0, 242.0], dtype=np.float32)
    ink = np.array([24.0, 26.0, 42.0], dtype=np.float32)

    rgb = lerp(pearl[None, None, :], cream_gold[None, None, :], smoothstep(0.32, 0.72, v)[:, :, None])
    rgb = lerp(rgb, bright_gold[None, None, :], smoothstep(0.55, 0.85, v)[:, :, None])

    # Bold Moorish Idol / Butterflyfish vertical dark ink bands
    band1 = 1.0 - smoothstep(0.055, 0.075, np.abs(v - 0.25))
    band2 = 1.0 - smoothstep(0.065, 0.085, np.abs(v - 0.64))
    tail_b = smoothstep(0.84, 0.92, v)
    rgb = lerp(rgb, ink[None, None, :], np.clip(band1 + band2 + tail_b * 0.9, 0.0, 1.0)[:, :, None])
    rgb += fbm[:, :, None] * 7.0
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def paint_sardine_tex(size: int = 256) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u, v = xx / size, yy / size
    dorsal = np.cos(((u + 0.5) % 1.0 - 0.5) * 2.0 * np.pi) * 0.5 + 0.5
    silver = np.array([232.0, 246.0, 252.0], dtype=np.float32)
    aqua = np.array([92.0, 196.0, 224.0], dtype=np.float32)
    cobalt = np.array([46.0, 114.0, 178.0], dtype=np.float32)
    rgb = lerp(silver[None, None, :], aqua[None, None, :], smoothstep(0.42, 0.72, dorsal)[:, :, None])
    rgb = lerp(rgb, cobalt[None, None, :], smoothstep(0.70, 0.95, dorsal)[:, :, None])
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def build_all_fishes(out_dir: str):
    # 1. Clownfish (~0.42m stylized reef scale so clearly visible and cute!)
    _build_generic_fish(
        os.path.join(out_dir, "fish_clown.glb"), "fish_clown",
        length=0.46,
        height_fn=lambda s: 0.145 * np.sin(np.clip(s, 0, 1) ** 0.75 * np.pi) + 0.022,
        width_fn=lambda s: 0.075 * np.sin(np.clip(s, 0, 1) ** 0.72 * np.pi) + 0.010,
        dorsal_fn=(0.08, -0.17, lambda u: 0.11 * np.sin(u * np.pi * 0.8 + 0.2), lambda u: 0.14 + 0.095 * (np.sin(u * np.pi) + 0.35 * np.sin(u * np.pi * 2.0) ** 2), 0.012, 0.25, 0.80),
        anal_fn=(-0.03, -0.17, lambda u: -0.09 * (1.0 - 0.4 * u), lambda u: -0.16 - 0.045 * np.sin(u * np.pi), 0.010, 0.55, 0.84),
        caudal_fn=(-0.21, -0.36, lambda u: 0.04 + 0.105 * (u ** 0.75), lambda ay: 0.025 * (ay ** 2), 0.012),
        pec_cfg={"span": 0.12, "chord": 0.085, "thick": 0.012, "sweep": 0.05, "dihedral": 0.04, "offset": (0.06, -0.025, 0.05)},
        eye_cfg={"pos": (0.046, 0.042, 0.145), "r": 0.024},
        tex_img=paint_clownfish_tex(512),
    )

    # 2. Blue Tang (~0.56m)
    _build_generic_fish(
        os.path.join(out_dir, "fish_tang.glb"), "fish_tang",
        length=0.58,
        height_fn=lambda s: 0.20 * np.sin(np.clip(s, 0, 1) ** 0.72 * np.pi) + 0.020,
        width_fn=lambda s: 0.062 * np.sin(np.clip(s, 0, 1) ** 0.75 * np.pi) + 0.008,
        dorsal_fn=(0.14, -0.22, lambda u: 0.15 * np.sin(u * np.pi * 0.8 + 0.2), lambda u: 0.19 + 0.085 * np.sin(u * np.pi), 0.011, 0.22, 0.82),
        anal_fn=(0.02, -0.22, lambda u: -0.14 * np.sin(u * np.pi * 0.75 + 0.2), lambda u: -0.18 - 0.075 * np.sin(u * np.pi), 0.011, 0.45, 0.84),
        caudal_fn=(-0.26, -0.44, lambda u: 0.035 + 0.155 * (u ** 0.85), lambda ay: -0.055 * (ay ** 1.6), 0.011),
        pec_cfg={"span": 0.15, "chord": 0.095, "thick": 0.010, "sweep": 0.08, "dihedral": 0.03, "offset": (0.05, -0.03, 0.06)},
        eye_cfg={"pos": (0.042, 0.055, 0.185), "r": 0.024},
        tex_img=paint_bluetang_tex(512),
    )

    # 3. Golden Butterflyfish / Moorish Idol (~0.54m tall crescent with trailing dorsal banner!)
    _build_generic_fish(
        os.path.join(out_dir, "fish_butterfly.glb"), "fish_butterfly",
        length=0.54,
        height_fn=lambda s: 0.255 * np.sin(np.clip(s, 0, 1) ** 0.82 * np.pi) + 0.016,
        width_fn=lambda s: 0.048 * np.sin(np.clip(s, 0, 1) ** 0.75 * np.pi) + 0.007,
        dorsal_fn=(0.12, -0.22, lambda u: 0.18 * np.sin(u * np.pi * 0.8 + 0.2), lambda u: 0.23 + 0.28 * np.exp(-((u - 0.28) / 0.22) ** 2) + 0.06 * np.sin(u * np.pi), 0.010, 0.22, 0.85),
        anal_fn=(0.02, -0.22, lambda u: -0.17 * np.sin(u * np.pi * 0.75 + 0.2), lambda u: -0.22 - 0.14 * np.sin(u * np.pi), 0.010, 0.42, 0.85),
        caudal_fn=(-0.24, -0.40, lambda u: 0.03 + 0.135 * (u ** 0.85), lambda ay: -0.045 * (ay ** 1.5), 0.010),
        pec_cfg={"span": 0.14, "chord": 0.08, "thick": 0.009, "sweep": 0.07, "dihedral": 0.03, "offset": (0.04, -0.03, 0.05)},
        eye_cfg={"pos": (0.034, 0.068, 0.155), "r": 0.023},
        tex_img=paint_butterfly_tex(512),
        eye_colors=((25, 22, 16), (170, 128, 30), (255, 232, 112)),
    )

    # 4. Silver-Aqua Sardine (~0.36m sleek fusiform schooling fish)
    _build_generic_fish(
        os.path.join(out_dir, "fish_sardine.glb"), "fish_sardine",
        length=0.38,
        height_fn=lambda s: 0.064 * np.sin(np.clip(s, 0, 1) ** 0.78 * np.pi) + 0.010,
        width_fn=lambda s: 0.036 * np.sin(np.clip(s, 0, 1) ** 0.75 * np.pi) + 0.006,
        dorsal_fn=(0.05, -0.09, lambda u: 0.05 * np.sin(u * np.pi), lambda u: 0.06 + 0.048 * np.sin(u * np.pi), 0.006, 0.35, 0.65),
        anal_fn=(-0.05, -0.14, lambda u: -0.04 * (1.0 - 0.3 * u), lambda u: -0.055 - 0.028 * np.sin(u * np.pi), 0.006, 0.62, 0.82),
        caudal_fn=(-0.18, -0.31, lambda u: 0.02 + 0.082 * (u ** 0.9), lambda ay: -0.052 * (ay ** 1.7), 0.006),
        pec_cfg={"span": 0.075, "chord": 0.042, "thick": 0.006, "sweep": 0.045, "dihedral": 0.025, "offset": (0.030, -0.015, 0.04)},
        eye_cfg={"pos": (0.024, 0.016, 0.132), "r": 0.014},
        tex_img=paint_sardine_tex(256),
    )


# ===========================================================================
# SCULPTED ANIME CORALS, BOTW SUNKEN RUINS & SEA PEARL CLAM
# ===========================================================================

def build_coral_staghorn(out_path: str):
    """Organic multi-branching staghorn coral cluster."""
    rng = np.random.default_rng(1001)
    branches = []

    def add_branch(p0, direction, length, r0, depth):
        K = 9
        t = np.linspace(0.0, 1.0, K)
        d = direction / np.linalg.norm(direction)
        # Gentle organic upward curl
        curl = np.array([rng.uniform(-0.22, 0.22), 0.35, rng.uniform(-0.22, 0.22)])
        pts = np.array([p0 + d * (length * ti) + curl * (length * 0.25 * ti * ti) for ti in t])
        rads = lerp(r0, r0 * 0.42, t)
        branches.append(make_tube_along_curve(pts, rads, n_theta=10, cap_start=True, cap_end=True))
        if depth > 0:
            for frac in (0.48, 0.82):
                idx = int(frac * (K - 1))
                origin = pts[idx]
                ang = rng.uniform(0, 2 * math.pi)
                spread = rng.uniform(0.45, 0.80)
                new_dir = d + np.array([math.cos(ang) * spread, 0.35, math.sin(ang) * spread])
                add_branch(origin, new_dir, length * rng.uniform(0.55, 0.72), rads[idx] * 0.85, depth - 1)

    for k in range(5):
        a = k * (2 * math.pi / 5.0) + rng.uniform(-0.2, 0.2)
        base_dir = np.array([math.cos(a) * 0.55, 1.0, math.sin(a) * 0.55])
        add_branch(np.array([math.cos(a) * 0.12, 0.0, math.sin(a) * 0.12]), base_dir, rng.uniform(1.05, 1.45), 0.16, 2)

    mesh = merge_meshes(branches)
    builder = GLBBuilder()
    mat = builder.add_material("coral_staghorn", base_color=(0.98, 0.48, 0.52, 1.0), roughness=0.78)
    glb = builder.build_model("coral_staghorn", [{**mesh, "material": mat}])
    with open(out_path, "wb") as f:
        f.write(glb)
    print(f"Generated {out_path}: {len(glb)/1024:.1f} KB, {len(mesh['indices'])//3:,} triangles")


def build_coral_table(out_path: str):
    """Tiered organic fan / table coral shelves."""
    parts = []
    tiers = [
        (0.0, 0.0, 0.0, 1.15, 0.45),
        (0.45, 0.36, 0.25, 0.85, 0.38),
        (-0.42, 0.62, -0.20, 0.78, 0.35),
        (0.10, 0.92, -0.12, 0.62, 0.28),
    ]
    for cx, cy, cz, radius, stem_h in tiers:
        # Stem
        t_s = np.linspace(0, 1, 8)
        s_pts = np.stack([np.full(8, cx * t_s), cy * t_s, np.full(8, cz * t_s)], axis=1)
        parts.append(make_tube_along_curve(s_pts, lerp(0.18, 0.11, t_s), n_theta=12))
        # Wavy scalloped shelf disc
        nr, nt = 10, 32
        rr = np.linspace(0.0, 1.0, nr + 1)[:, None]
        th = np.linspace(0.0, 2 * np.pi, nt + 1)[None, :]
        ruffle = 1.0 + 0.12 * np.sin(th * 7.0 + cx * 3.0) + 0.06 * np.cos(th * 11.0)
        # Double-sided smooth disc lofted via thickness
        rad_out = rr * radius * ruffle
        y_top = cy + 0.08 * np.sin(rr * np.pi) + 0.05 * np.sin(th * 5.0) * (rr ** 1.4) + 0.045 * (1.0 - rr * 0.7)
        y_bot = cy + 0.08 * np.sin(rr * np.pi) + 0.05 * np.sin(th * 5.0) * (rr ** 1.4) - 0.045 * (1.0 - rr * 0.7)

        # Combine top (0..nr) and bottom (nr..2nr) into closed radial profile
        r_full = np.concatenate([rad_out, rad_out[::-1]], axis=0)
        y_full = np.concatenate([y_top, y_bot[::-1]], axis=0)
        x_full = cx + r_full * np.cos(th)
        z_full = cz + r_full * np.sin(th)
        pos = np.stack([x_full, y_full, z_full], axis=-1).reshape(-1, 3).astype(np.float32)
        uvs = np.stack([np.broadcast_to(th / (2 * np.pi), x_full.shape), np.broadcast_to(np.linspace(0, 1, len(r_full))[:, None], x_full.shape)], axis=-1).reshape(-1, 2).astype(np.float32)
        idx = ensure_outward_winding(pos, make_grid_indices(len(r_full) - 1, nt))
        nrm = compute_smooth_normals(pos, idx)
        parts.append({"positions": pos, "normals": nrm, "uvs": uvs, "indices": idx})

    mesh = merge_meshes(parts)
    builder = GLBBuilder()
    mat = builder.add_material("coral_table", base_color=(0.98, 0.72, 0.36, 1.0), roughness=0.76)
    glb = builder.build_model("coral_table", [{**mesh, "material": mat}])
    with open(out_path, "wb") as f:
        f.write(glb)
    print(f"Generated {out_path}: {len(glb)/1024:.1f} KB, {len(mesh['indices'])//3:,} triangles")


def build_coral_brain(out_path: str):
    """Sculpted grooved dome brain coral boulder."""
    n_lat, n_lon = 28, 44
    lat = np.linspace(-0.22, np.pi * 0.5, n_lat + 1)[:, None]
    lon = np.linspace(0.0, 2 * np.pi, n_lon + 1)[None, :]
    # Organic meandering brain-coral ridge displacement!
    ridges = 0.055 * np.sin(lon * 9.0 + 2.4 * np.sin(lat * 6.0)) * np.cos(lat * 5.0 + np.sin(lon * 4.0))
    r = 0.72 + ridges + 0.04 * np.cos(lon * 3.0)
    x = np.cos(lat) * np.cos(lon) * r * 1.15
    y = (np.sin(lat) + 0.22) * r * 0.85
    z = np.cos(lat) * np.sin(lon) * r * 1.05
    pos = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    uvs = np.stack([np.broadcast_to(lon / (2 * np.pi), x.shape), np.broadcast_to((lat + 0.22) / (np.pi * 0.5 + 0.22), x.shape)], axis=-1).reshape(-1, 2).astype(np.float32)
    idx = ensure_outward_winding(pos, make_grid_indices(n_lat, n_lon))
    nrm = compute_smooth_normals(pos, idx)
    mesh = {"positions": pos, "normals": nrm, "uvs": uvs, "indices": idx}

    builder = GLBBuilder()
    mat = builder.add_material("coral_brain", base_color=(0.76, 0.54, 0.88, 1.0), roughness=0.78)
    glb = builder.build_model("coral_brain", [{**mesh, "material": mat}])
    with open(out_path, "wb") as f:
        f.write(glb)
    print(f"Generated {out_path}: {len(glb)/1024:.1f} KB, {len(mesh['indices'])//3:,} triangles")


def build_ruin_arch(out_path: str):
    """BotW-inspired ancient underwater carved stone shrine archway with glowing aquamarine rune band!"""
    # Arch centerline: semicircle of radius 5.2m resting on carved stone plinths!
    K = 36
    ang = np.linspace(-0.08 * math.pi, 1.08 * math.pi, K)
    R = 5.0
    pts = np.stack([R * np.cos(ang), 1.4 + R * np.sin(ang), np.zeros(K)], axis=1)
    # Subtle ancient carved beveled rib profile along arch
    rads = 0.72 + 0.08 * np.cos(ang * 14.0) + 0.14 * np.exp(-((ang - math.pi * 0.5) / 0.18) ** 2)
    arch = make_tube_along_curve(pts, rads, n_theta=16, squash_y=1.18, up_hint=np.array([0.0, 0.0, 1.0]))

    # Twin carved stepped base plinths
    plinths = []
    for sx in (-1.0, 1.0):
        p_t = np.linspace(0, 1, 6)
        p_pts = np.stack([np.full(6, sx * R), lerp(-1.2, 2.0, p_t), np.zeros(6)], axis=1)
        p_rads = lerp(1.25, 0.82, p_t)
        plinths.append(make_tube_along_curve(p_pts, p_rads, n_theta=8, up_hint=np.array([0.0, 0.0, 1.0])))

    stone = merge_meshes([arch] + plinths)

    # Glowing Sheikah/BotW-inspired ancient rune energy ring nestled along inner edge of arch!
    rune_ang = np.linspace(0.08 * math.pi, 0.92 * math.pi, 32)
    r_pts = np.stack([(R - 0.72) * np.cos(rune_ang), 1.4 + (R - 0.72) * np.sin(rune_ang), np.zeros(32)], axis=1)
    rune = make_tube_along_curve(r_pts, np.full(32, 0.11), n_theta=10, up_hint=np.array([0.0, 0.0, 1.0]))

    builder = GLBBuilder()
    mat_stone = builder.add_material("ruin_stone", base_color=(0.48, 0.56, 0.62, 1.0), roughness=0.88)
    mat_rune = builder.add_material("ruin_rune", base_color=(0.30, 0.94, 1.0, 1.0), emissive=(0.24, 0.88, 1.0), roughness=0.2)
    glb = builder.build_model("ruin_arch", [
        {**stone, "material": mat_stone},
        {**rune, "material": mat_rune},
    ])
    with open(out_path, "wb") as f:
        f.write(glb)
    print(f"Generated {out_path}: {len(glb)/1024:.1f} KB, {(len(stone['indices'])+len(rune['indices']))//3:,} triangles")


def build_sea_pearl(out_path: str):
    """Collectible luminous iridescent Sea Pearl nestled in a sculpted scalloped clam shell!"""
    # Lower and upper fluted clam valves open at a welcoming 55 degree angle
    valves = []
    for upper in (False, True):
        nu, nv = 14, 24
        u = np.linspace(0.0, 1.0, nu + 1)[:, None]
        th = np.linspace(-0.55 * np.pi, 0.55 * np.pi, nv + 1)[None, :]
        rad = 0.62 * np.sin(u * np.pi * 0.55)
        flutes = 0.045 * np.cos(th * 9.0) * (u ** 1.1)
        x = rad * np.sin(th)
        z = rad * np.cos(th)
        cup = -0.18 * np.sin(u * np.pi) - flutes
        pts = np.stack([x, cup, z], axis=-1).reshape(-1, 3)
        if upper:
            # Flip & hinge open around X axis at z = 0
            pts[:, 1] = -pts[:, 1]
            ang = -0.95
            ca, sa = math.cos(ang), math.sin(ang)
            Ry = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
            pts = pts @ Ry.T
        pos = pts.astype(np.float32)
        uvs = np.stack([np.broadcast_to((th + 0.55 * np.pi) / (1.1 * np.pi), x.shape), np.broadcast_to(u, x.shape)], axis=-1).reshape(-1, 2).astype(np.float32)
        idx = make_grid_indices(nu, nv, flip=upper)
        nrm = compute_smooth_normals(pos, idx)
        valves.append({"positions": pos, "normals": nrm, "uvs": uvs, "indices": idx})

    shell = merge_meshes(valves)
    pearl = make_sphere(center=(0.0, 0.14, 0.24), radii=(0.18, 0.18, 0.18), n_lat=18, n_lon=24)

    builder = GLBBuilder()
    mat_shell = builder.add_material("clam_shell", base_color=(0.94, 0.82, 0.88, 1.0), roughness=0.55, double_sided=True)
    mat_pearl = builder.add_material("sea_pearl", base_color=(1.0, 0.98, 0.92, 1.0), emissive=(0.55, 0.85, 0.98), roughness=0.12)
    glb = builder.build_model("sea_pearl", [
        {**shell, "material": mat_shell},
        {**pearl, "material": mat_pearl},
    ])
    with open(out_path, "wb") as f:
        f.write(glb)
    print(f"Generated {out_path}: {len(glb)/1024:.1f} KB, {(len(shell['indices'])+len(pearl['indices']))//3:,} triangles")


if __name__ == "__main__":
    out_dir = "/home/yuki/antigravity/yuki_game/public/models"
    os.makedirs(out_dir, exist_ok=True)
    build_all_fishes(out_dir)
    build_coral_staghorn(os.path.join(out_dir, "coral_staghorn.glb"))
    build_coral_table(os.path.join(out_dir, "coral_table.glb"))
    build_coral_brain(os.path.join(out_dir, "coral_brain.glb"))
    build_ruin_arch(os.path.join(out_dir, "ruin_arch.glb"))
    build_sea_pearl(os.path.join(out_dir, "sea_pearl.glb"))
