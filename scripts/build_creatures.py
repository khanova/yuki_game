"""
High-quality sculpted & skeletal-rigged marine creatures:
- Bottlenose Dolphin (dolphin.glb)
- Reef Octopus with 8 articulated suction-cupped tentacles (octopus.glb)
- Green Sea Turtle (sea_turtle.glb)
- Giant Reef Manta Ray (manta_ray.glb)
- Bioluminescent Moon Jellyfish (jellyfish.glb)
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
    ensure_outward_winding,
    make_grid_indices,
)


# ===========================================================================
# 1. BOTTLENOSE DOLPHIN
# ===========================================================================

def paint_dolphin_texture(size: int = 1024) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size

    dorsal_ang = np.abs(((u + 0.5) % 1.0) - 0.5) * 2.0 * np.pi
    dorsal = np.cos(dorsal_ang) * 0.5 + 0.5
    fbm = tileable_fbm(size, size, octaves=4, seed=401, scale=7.0) - 0.5

    cape_blue = np.array([72.0, 124.0, 174.0], dtype=np.float32)
    flank_sky = np.array([122.0, 170.0, 208.0], dtype=np.float32)
    belly_cream = np.array([239.0, 247.0, 252.0], dtype=np.float32)
    dark_stripe = np.array([48.0, 86.0, 134.0], dtype=np.float32)

    # Classic sweeping dolphin countershading cape (dips slightly lower near dorsal fin)
    cape_line = 0.44 - 0.08 * np.exp(-((v - 0.44) / 0.16) ** 2) + 0.14 * smoothstep(0.0, 0.15, 0.15 - v)
    cape_mask = smoothstep(cape_line - 0.08, cape_line + 0.08, dorsal + fbm * 0.04)
    flank_mask = smoothstep(0.24, 0.50, dorsal + fbm * 0.04)

    rgb = lerp(belly_cream[None, None, :], flank_sky[None, None, :], flank_mask[:, :, None])
    rgb = lerp(rgb, cape_blue[None, None, :], cape_mask[:, :, None])

    # Elegant subtle darker eye-to-flipper anime racing stripe
    stripe_band = np.exp(-((dorsal - 0.46) / 0.045) ** 2) * smoothstep(0.10, 0.22, v) * (1.0 - smoothstep(0.55, 0.80, v))
    rgb = lerp(rgb, dark_stripe[None, None, :], stripe_band[:, :, None] * 0.42)

    # Subtle dorsal blaze highlight (iconic Bottlenose / Pacific white-sided dolphin accent)
    blaze = np.exp(-((dorsal - 0.56) / 0.06) ** 2) * smoothstep(0.32, 0.45, v) * (1.0 - smoothstep(0.65, 0.85, v))
    rgb = lerp(rgb, belly_cream[None, None, :], blaze[:, :, None] * 0.35)

    # Cute gentle smiling mouth contour line along rostrum base
    smile_v = smoothstep(0.015, 0.035, v) * (1.0 - smoothstep(0.14, 0.18, v))
    smile_u = np.exp(-((dorsal - 0.37 - 0.06 * smoothstep(0.08, 0.16, v)) / 0.018) ** 2)
    rgb = lerp(rgb, np.array([36.0, 56.0, 86.0])[None, None, :], (smile_v * smile_u * 0.72)[:, :, None])

    rgb += fbm[:, :, None] * 9.0
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def generate_dolphin(out_path: str):
    # Total length ~3.4m: rostrum tip z = +1.72 to fluke tips z = -1.68
    s_samples = np.concatenate([
        np.linspace(0.0, 0.22, 28, endpoint=False),
        np.linspace(0.22, 0.85, 44, endpoint=False),
        np.linspace(0.85, 1.0, 18),
    ])

    def ring_fn(s, th):
        z = lerp(1.72, -1.42, s)
        nose_cap = np.sqrt(np.clip(1.0 - np.power(np.maximum(0.03 - s, 0.0) / 0.03, 2.0), 1e-5, 1.0))
        tail_cap = np.sqrt(np.clip(1.0 - np.power(np.maximum(s - 0.96, 0.0) / 0.04, 2.0), 1e-5, 1.0))

        # Slender rostrum (0..0.11) -> Rounded melon (0.12..0.24) -> Torpedo chest (0.38) -> Narrow tall peduncle (0.85)
        rostrum = 0.095 * np.exp(-((s - 0.045) / 0.062) ** 2)
        melon = 0.245 * np.exp(-((s - 0.19) / 0.105) ** 2)
        torso = 0.375 * np.exp(-((s - 0.41) / 0.25) ** 2)
        peduncle = 0.14 * np.exp(-((s - 0.74) / 0.16) ** 2)
        tail_end = 0.052 * smoothstep(0.60, 0.96, s)

        rx = (rostrum * 0.90 + melon * 0.95 + torso * 0.92 + peduncle * 0.56 + tail_end * 0.72) * nose_cap * tail_cap
        # Peduncle is laterally compressed (taller vertically than wide!)
        ry = (rostrum * 0.65 + melon * 1.02 + torso * 1.05 + peduncle * 0.95 + tail_end * 0.85) * nose_cap * tail_cap

        ct = np.cos(th)
        st = np.sin(th)

        # Distinct bottlenose dolphin melon forehead bulge on dorsal side at s ~ 0.14..0.24!
        melon_dome = 0.095 * np.exp(-((s - 0.165) / 0.055) ** 2) * (np.maximum(ct, 0.0) ** 1.5)
        # Sleek keel ridge on dorsal/ventral peduncle
        keel = 0.025 * smoothstep(0.62, 0.90, s) * (np.abs(ct) ** 2.2)

        y_center = (
            -0.065 * np.exp(-((s - 0.05) / 0.055) ** 2)  # rostrum sits slightly lower than melon
            + 0.045 * np.exp(-((s - 0.36) / 0.22) ** 2)
            - 0.02 * smoothstep(0.65, 1.0, s)
        )

        x = rx * st
        y = y_center + (ry + melon_dome + keel) * ct
        return x, y, np.broadcast_to(z, x.shape)

    body = make_loft_surface(s_samples, ring_fn, n_theta=48)

    # Sculpted falcate (curved-back) dorsal fin
    dorsal_fin = make_hydrofoil_fin(
        span_fn=lambda u: 0.44 * u,
        chord_fn=lambda u: 0.48 * (1.0 - 0.72 * (u ** 1.05)) + 0.05,
        thick_fn=lambda u: 0.055 * (1.0 - 0.78 * (u ** 0.8)) + 0.008,
        sweep_fn=lambda u: -0.34 * (u ** 1.55) + 0.04 * np.sin(u * np.pi),
        dihedral_fn=lambda u: 0.0 * u,
        n_span=20,
        n_chord=22,
        root_offset=(0.0, 0.33, 0.18),
        # Rotate +X span to point straight UP (+Y) via Rz(+pi/2)!
        rot_euler=(0.0, 0.0, math.pi * 0.5),
        uv_rect=(0.02, 0.38, 0.06, 0.54),
    )

    # Graceful curved pectoral flippers
    pec_l = make_hydrofoil_fin(
        span_fn=lambda u: 0.62 * u,
        chord_fn=lambda u: 0.23 * np.sin(np.clip(u * 0.88 + 0.12, 0.0, 1.0) * np.pi * 0.85) + 0.04,
        thick_fn=lambda u: 0.045 * (1.0 - 0.75 * u) + 0.007,
        sweep_fn=lambda u: -0.36 * (u ** 1.35),
        dihedral_fn=lambda u: -0.18 * (u ** 1.15),
        n_span=20,
        n_chord=20,
        mirror_x=False,
        root_offset=(0.24, -0.16, 0.52),
        rot_euler=(0.06, -0.08, -0.12),
        uv_rect=(0.05, 0.32, 0.10, 0.46),
    )
    pec_r = make_hydrofoil_fin(
        span_fn=lambda u: 0.62 * u,
        chord_fn=lambda u: 0.23 * np.sin(np.clip(u * 0.88 + 0.12, 0.0, 1.0) * np.pi * 0.85) + 0.04,
        thick_fn=lambda u: 0.045 * (1.0 - 0.75 * u) + 0.007,
        sweep_fn=lambda u: -0.36 * (u ** 1.35),
        dihedral_fn=lambda u: -0.18 * (u ** 1.15),
        n_span=20,
        n_chord=20,
        mirror_x=True,
        root_offset=(0.24, -0.16, 0.52),
        rot_euler=(0.06, -0.08, -0.12),
        uv_rect=(0.05, 0.32, 0.10, 0.46),
    )

    # Broad horizontal crescent tail flukes (left & right lobes meeting with median notch)
    fluke_l = make_hydrofoil_fin(
        span_fn=lambda u: 0.56 * u,
        chord_fn=lambda u: 0.32 * (1.0 - 0.55 * (u ** 1.25)) + 0.03,
        thick_fn=lambda u: 0.038 * (1.0 - 0.76 * (u ** 0.85)) + 0.006,
        sweep_fn=lambda u: -0.26 * (u ** 1.45) + 0.06 * np.sin(u * np.pi),
        dihedral_fn=lambda u: 0.02 * np.sin(u * np.pi),
        n_span=20,
        n_chord=20,
        mirror_x=False,
        root_offset=(0.02, -0.02, -1.34),
        uv_rect=(0.02, 0.85, 0.08, 0.96),
    )
    fluke_r = make_hydrofoil_fin(
        span_fn=lambda u: 0.56 * u,
        chord_fn=lambda u: 0.32 * (1.0 - 0.55 * (u ** 1.25)) + 0.03,
        thick_fn=lambda u: 0.038 * (1.0 - 0.76 * (u ** 0.85)) + 0.006,
        sweep_fn=lambda u: -0.26 * (u ** 1.45) + 0.06 * np.sin(u * np.pi),
        dihedral_fn=lambda u: 0.02 * np.sin(u * np.pi),
        n_span=20,
        n_chord=20,
        mirror_x=True,
        root_offset=(0.02, -0.02, -1.34),
        uv_rect=(0.02, 0.85, 0.08, 0.96),
    )

    # Eyes
    eye_l = make_sphere(center=(0.215, 0.015, 1.15), radii=(0.044, 0.048, 0.046), n_lat=16, n_lon=22, rot_euler=(0.0, 1.12, 0.0))
    eye_r = make_sphere(center=(-0.215, 0.015, 1.15), radii=(0.044, 0.048, 0.046), n_lat=16, n_lon=22, rot_euler=(0.0, -1.12, 0.0))
    eyes = merge_meshes([eye_l, eye_r])

    # 9-bone skeletal rig
    bones = [
        {"name": "root",      "parent": -1, "translation": (0.0, 0.0, 0.35)},    # 0 -> w(0, 0, 0.35)
        {"name": "head",      "parent": 0,  "translation": (0.0, 0.02, 0.72)},   # 1 -> w(0, 0.02, 1.07)
        {"name": "spine1",    "parent": 0,  "translation": (0.0, 0.0, -0.45)},   # 2 -> w(0, 0, -0.10)
        {"name": "spine2",    "parent": 2,  "translation": (0.0, -0.01, -0.45)}, # 3 -> w(0, -0.01, -0.55)
        {"name": "spine3",    "parent": 3,  "translation": (0.0, -0.01, -0.42)}, # 4 -> w(0, -0.02, -0.97)
        {"name": "tailFluke", "parent": 4,  "translation": (0.0, 0.0, -0.37)},   # 5 -> w(0, -0.02, -1.34)
        {"name": "finL",      "parent": 0,  "translation": (0.24, -0.16, 0.17)}, # 6
        {"name": "finR",      "parent": 0,  "translation": (-0.24, -0.16, 0.17)},# 7
    ]

    spine_ids = [1, 0, 2, 3, 4, 5]
    spine_z = [1.07, 0.35, -0.10, -0.55, -0.97, -1.34]

    body_and_dorsal = merge_meshes([body, dorsal_fin, fluke_l, fluke_r])
    body_and_dorsal["joints"], body_and_dorsal["weights"] = assign_chain_weights_by_axis(
        body_and_dorsal["positions"], spine_ids, spine_z, axis=2, sigma_scale=0.65
    )

    pec_l["joints"], pec_l["weights"] = assign_chain_weights_by_axis(pec_l["positions"], [0, 6], [0.18, 0.45], axis=0, sigma_scale=0.6)
    pec_r["joints"], pec_r["weights"] = assign_chain_weights_by_axis(pec_r["positions"], [0, 7], [-0.18, -0.45], axis=0, sigma_scale=0.6)
    all_skin = merge_meshes([body_and_dorsal, pec_l, pec_r])

    eyes["joints"], eyes["weights"] = assign_rigid_weight(len(eyes["positions"]), 1)

    builder = GLBBuilder()
    skin_tex = builder.add_texture_pil(paint_dolphin_texture(1024))
    eye_tex = builder.add_texture_pil(
        make_anime_eye_texture(512, top_color=(14, 28, 62), mid_color=(32, 92, 152), bottom_glow=(110, 224, 245))
    )
    mat_skin = builder.add_material("dolphin_skin", texture_idx=skin_tex, roughness=0.42)
    mat_eye = builder.add_material("dolphin_eye", texture_idx=eye_tex, roughness=0.10)

    prims = [
        {**all_skin, "material": mat_skin},
        {**eyes, "material": mat_eye},
    ]
    glb_bytes = builder.build_model("dolphin", prims, bones=bones)
    with open(out_path, "wb") as f:
        f.write(glb_bytes)
    tris = sum(len(p["indices"]) // 3 for p in prims)
    print(f"Generated {out_path}: {len(glb_bytes)/1024:.1f} KB, {tris:,} triangles, {len(bones)} bones")


# ===========================================================================
# 2. REEF OCTOPUS (Bulbous Mantle + 8 Articulated Suction-Cupped Tentacles!)
# ===========================================================================

def paint_octopus_texture(size: int = 1024) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size

    fbm1 = tileable_fbm(size, size, octaves=4, seed=505, scale=7.0)
    fbm2 = tileable_fbm(size, size, octaves=3, seed=606, scale=22.0)

    coral_red = np.array([218.0, 78.0, 72.0], dtype=np.float32)
    warm_tangerine = np.array([238.0, 128.0, 92.0], dtype=np.float32)
    deep_berry = np.array([154.0, 44.0, 72.0], dtype=np.float32)
    cream_under = np.array([248.0, 224.0, 206.0], dtype=np.float32)

    # u around tentacle/mantle: 0.5 is underside (cream!), 0/1 is top (vibrant coral-red!)
    top_fac = np.cos(((u + 0.5) % 1.0 - 0.5) * 2.0 * np.pi) * 0.5 + 0.5
    rgb = lerp(cream_under[None, None, :], warm_tangerine[None, None, :], smoothstep(0.18, 0.52, top_fac)[:, :, None])
    rgb = lerp(rgb, coral_red[None, None, :], smoothstep(0.45, 0.82, top_fac + (fbm1 - 0.5) * 0.25)[:, :, None])
    rgb = lerp(rgb, deep_berry[None, None, :], smoothstep(0.62, 0.92, fbm1 * top_fac)[:, :, None] * 0.52)

    # Painterly iridescent spotted ocelli rings across upper mantle & arms!
    rng = np.random.default_rng(888)
    spot = np.zeros((size, size), dtype=np.float32)
    ring = np.zeros((size, size), dtype=np.float32)
    for _ in range(95):
        su = rng.uniform(0.0, 1.0)
        sv = rng.uniform(0.05, 0.95)
        r0 = rng.uniform(0.012, 0.032)
        du = np.minimum(np.abs(u - su), 1.0 - np.abs(u - su))
        dv = v - sv
        d = np.sqrt(du * du + dv * dv) / r0
        spot = np.maximum(spot, np.exp(-d * d * 2.5))
        ring = np.maximum(ring, np.exp(-((d - 0.95) / 0.25) ** 2))

    rgb = lerp(rgb, np.array([255.0, 198.0, 152.0])[None, None, :], (ring * top_fac * 0.45)[:, :, None])
    rgb = lerp(rgb, np.array([128.0, 32.0, 66.0])[None, None, :], (spot * top_fac * 0.42)[:, :, None])
    rgb += (fbm2 - 0.5)[:, :, None] * 14.0

    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def generate_octopus(out_path: str):
    """
    Sculpt a vibrant, anime-expressive Reef Octopus!
    Orientation: facing +Z (eyes look forward +Z, bulbous mantle arches slightly up & back -Z/+Y,
    8 graceful curved tentacles radiate outward and sweep gracefully!).
    Rig: bone 0 = mantle/head, bones 1..40 = 8 tentacles x 5 chain joints each!
    """
    # 1. Bulbous organic mantle + head base lofted along vertical/tilted spine
    s_m = np.linspace(0.0, 1.0, 40)

    def mantle_ring(s, th):
        # s=0: bottom oral hub (y=0.0, z=0.0) -> s=0.30: eye brow head (y=0.28, z=0.08) -> s=1.0: mantle tip (y=0.92, z=-0.42)
        y_base = 0.92 * s
        z_base = 0.08 * np.sin(s * np.pi * 0.7) - 0.46 * (s ** 1.45)

        cap_bot = np.sqrt(np.clip(1.0 - np.power(np.maximum(0.06 - s, 0.0) / 0.06, 2.0), 1e-5, 1.0))
        cap_top = np.sqrt(np.clip(1.0 - np.power(np.maximum(s - 0.92, 0.0) / 0.08, 2.0), 1e-5, 1.0))

        # Narrow slightly at neck between eyes (s~0.35) and bulbous pear mantle (s~0.68)!
        head_r = 0.30 * np.exp(-((s - 0.16) / 0.18) ** 2)
        mantle_r = 0.44 * np.exp(-((s - 0.65) / 0.28) ** 2)
        neck_pinch = 1.0 - 0.18 * np.exp(-((s - 0.34) / 0.09) ** 2)

        r = (head_r + mantle_r + 0.06) * neck_pinch * cap_bot * cap_top

        ct = np.cos(th)  # +Z front when ct=1
        st = np.sin(th)  # +X left when st=1

        # Raised sculpted eye-brow ridges on upper-front head (s ~ 0.22..0.34)
        brow_s = np.exp(-((s - 0.26) / 0.065) ** 2)
        dth_l = np.minimum(np.abs(th - 0.62), 2 * np.pi - np.abs(th - 0.62))
        dth_r = np.minimum(np.abs(th - (2 * np.pi - 0.62)), 2 * np.pi - np.abs(th - (2 * np.pi - 0.62)))
        brow_bump = 0.068 * brow_s * (np.exp(-(dth_l / 0.28) ** 2) + np.exp(-(dth_r / 0.28) ** 2))

        # Subtle longitudinal mantle ridges for extra sculptural appeal
        ribs = 0.015 * smoothstep(0.40, 0.85, s) * np.cos(th * 6.0)

        rx = (r + brow_bump + ribs) * 0.96
        rz = (r + brow_bump + ribs) * 1.06

        x = rx * st
        z = z_base + rz * ct
        y = np.broadcast_to(y_base, x.shape)
        return x, y, z

    mantle = make_loft_surface(s_m, mantle_ring, n_theta=48)
    mantle["joints"], mantle["weights"] = assign_rigid_weight(len(mantle["positions"]), 0)

    # Siphon funnel tube on right side of head
    siph_t = np.linspace(0.0, 1.0, 10)
    siph_pts = np.stack([
        -0.22 - 0.14 * siph_t,
        0.16 + 0.04 * np.sin(siph_t * np.pi),
        -0.06 - 0.06 * siph_t,
    ], axis=1)
    siphon = make_tube_along_curve(siph_pts, lerp(0.068, 0.042, siph_t), n_theta=14, cap_end=True)
    siphon["joints"], siphon["weights"] = assign_rigid_weight(len(siphon["positions"]), 0)

    # Bones list: 0 = mantle
    bones = [{"name": "mantle", "parent": -1, "translation": (0.0, 0.22, 0.0)}]

    # 2. Eight sculpted curved tentacles + twin staggered rows of pale cream suction cups!
    tentacle_meshes = [mantle, siphon]
    sucker_meshes = []

    n_arms = 8
    n_seg_bones = 5
    for arm_idx in range(n_arms):
        # Arrange radially starting slightly off forward axis so front pair frames the face!
        az = (arm_idx + 0.5) * (2.0 * math.pi / n_arms)
        dir_x = math.sin(az)
        dir_z = math.cos(az)
        side_x = math.cos(az)
        side_z = -math.sin(az)

        # Build graceful organic S-curved tentacle centerline (length ~1.45m!)
        K = 28
        t = np.linspace(0.0, 1.0, K)
        r_radial = 0.20 + 1.28 * (t ** 0.92)
        # Graceful curling arch: swoops down & outward, then curls playfully up at the tip!
        y_curve = 0.12 - 0.34 * np.sin(t * np.pi * 0.82) + 0.18 * (t ** 2.6) * math.cos(arm_idx * 1.1)
        lateral_curl = 0.22 * np.sin(t * np.pi * 1.45 + arm_idx * 0.65) * (t ** 1.15)

        pts = np.stack([
            dir_x * r_radial + side_x * lateral_curl,
            y_curve,
            dir_z * r_radial + side_z * lateral_curl,
        ], axis=1)

        # Smooth tapering radius with flared web root
        radii = 0.115 * ((1.0 - 0.88 * t) ** 1.08) + 0.012 + 0.035 * np.exp(-t * 8.0)

        arm_mesh = make_tube_along_curve(
            pts, radii, n_theta=16, squash_y=0.92, cap_start=True, cap_end=True,
            up_hint=np.array([0.0, 1.0, 0.0]),
        )

        # Add 5 chain bones along this tentacle!
        bone_ids = [0]
        bone_world_pts = [np.array([0.0, 0.22, 0.0])]
        sample_indices = [2, 8, 14, 20, 25]
        prev_bone = 0
        prev_world = np.array([0.0, 0.22, 0.0])

        for j_idx, si in enumerate(sample_indices):
            w_pos = pts[si]
            local_t = w_pos - prev_world
            b_idx = len(bones)
            bones.append({
                "name": f"arm{arm_idx}_j{j_idx}",
                "parent": prev_bone,
                "translation": (float(local_t[0]), float(local_t[1]), float(local_t[2])),
            })
            bone_ids.append(b_idx)
            bone_world_pts.append(w_pos)
            prev_bone = b_idx
            prev_world = w_pos

        # Assign smooth skin weights along tentacle arc length
        def weight_arm_verts(vpos):
            # Project each vertex onto closest sample along curve t in [0, 1]
            # Fast pairwise distance to pts (K, 3)
            dists = np.linalg.norm(vpos[:, None, :] - pts[None, :, :], axis=2)
            nearest_k = np.argmin(dists, axis=1)
            t_vert = nearest_k / float(K - 1)
            bone_ts = [0.0] + [si / float(K - 1) for si in sample_indices]
            return assign_chain_weights_by_axis(
                np.column_stack([t_vert, np.zeros_like(t_vert), np.zeros_like(t_vert)]),
                bone_ids,
                bone_ts,
                axis=0,
                sigma_scale=0.68,
            )

        arm_mesh["joints"], arm_mesh["weights"] = weight_arm_verts(arm_mesh["positions"])
        tentacle_meshes.append(arm_mesh)

        # Sculpted twin staggered rows of pale cream suction cups along the tentacle underside!
        for k_s in range(3, K - 3, 2):
            for row in (-1.0, 1.0):
                k_eff = min(K - 2, k_s + (1 if row > 0 else 0))
                p_c = pts[k_eff]
                r_c = radii[k_eff]
                # Tangent & side vector
                tang = pts[min(K - 1, k_eff + 1)] - pts[max(0, k_eff - 1)]
                tang /= max(np.linalg.norm(tang), 1e-6)
                side = np.cross(tang, np.array([0.0, 1.0, 0.0]))
                sn = np.linalg.norm(side)
                if sn > 1e-5:
                    side /= sn
                else:
                    side = np.array([side_x, 0.0, side_z])
                sucker_pos = p_c + np.array([0.0, -r_c * 0.85, 0.0]) + side * (row * r_c * 0.42)
                sr = max(r_c * 0.34, 0.010)
                cup = make_sphere(center=sucker_pos, radii=(sr, sr * 0.58, sr), n_lat=6, n_lon=10)
                cup["joints"], cup["weights"] = weight_arm_verts(cup["positions"])
                sucker_meshes.append(cup)

    # 3. Expressive Large Golden-Amber Anime Octopus Eyes (horizontal rectangular pupils!)
    eye_l = make_sphere(center=(0.175, 0.265, 0.255), radii=(0.088, 0.082, 0.082), n_lat=18, n_lon=24, rot_euler=(-0.08, 0.55, 0.0))
    eye_r = make_sphere(center=(-0.175, 0.265, 0.255), radii=(0.088, 0.082, 0.082), n_lat=18, n_lon=24, rot_euler=(-0.08, -0.55, 0.0))
    eyes = merge_meshes([eye_l, eye_r])
    eyes["joints"], eyes["weights"] = assign_rigid_weight(len(eyes["positions"]), 0)

    body_all = merge_meshes(tentacle_meshes)
    suckers_all = merge_meshes(sucker_meshes)

    builder = GLBBuilder()
    skin_tex = builder.add_texture_pil(paint_octopus_texture(1024))
    eye_tex = builder.add_texture_pil(
        make_anime_eye_texture(
            512,
            top_color=(165, 92, 18),
            mid_color=(232, 174, 48),
            bottom_glow=(255, 232, 128),
            pupil_color=(24, 14, 22),
            horizontal_pupil=True,
        )
    )
    mat_skin = builder.add_material("octopus_skin", texture_idx=skin_tex, roughness=0.58)
    mat_sucker = builder.add_material("octopus_suckers", base_color=(0.98, 0.90, 0.84, 1.0), roughness=0.68)
    mat_eye = builder.add_material("octopus_eye", texture_idx=eye_tex, roughness=0.12)

    prims = [
        {**body_all, "material": mat_skin},
        {**suckers_all, "material": mat_sucker},
        {**eyes, "material": mat_eye},
    ]
    glb_bytes = builder.build_model("octopus", prims, bones=bones)
    with open(out_path, "wb") as f:
        f.write(glb_bytes)
    tris = sum(len(p["indices"]) // 3 for p in prims)
    print(f"Generated {out_path}: {len(glb_bytes)/1024:.1f} KB, {tris:,} triangles, {len(bones)} bones")


# ===========================================================================
# 3. GREEN SEA TURTLE
# ===========================================================================

def paint_turtle_shell_texture(size: int = 1024) -> Image.Image:
    """Hand-painted emerald-olive & warm amber hexagonal scute carapace mosaic!"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size  # 0/1 top carapace, 0.5 bottom plastron
    v = yy / size  # 0 front, 1 back

    dorsal = np.cos(((u + 0.5) % 1.0 - 0.5) * 2.0 * np.pi) * 0.5 + 0.5
    fbm = tileable_fbm(size, size, octaves=4, seed=707, scale=9.0) - 0.5

    # Hexagonal scute Voronoi-like grid in (u_wrap, v) space
    su = (((u + 0.5) % 1.0) - 0.5) * 6.5
    sv = v * 6.0
    # Compute distance to nearest hex lattice cell center
    centers = []
    for row in range(-2, 9):
        for col in range(-5, 6):
            cx = col * 0.95 + (0.475 if row % 2 else 0.0)
            cy = row * 0.85
            centers.append((cx, cy))
    d1 = np.full((size, size), 1e9, dtype=np.float32)
    d2 = np.full((size, size), 1e9, dtype=np.float32)
    for cx, cy in centers:
        d = np.sqrt((su - cx) ** 2 + (sv - cy) ** 2)
        closer = d < d1
        d2 = np.where(closer, d1, np.minimum(d2, d))
        d1 = np.where(closer, d, d1)

    edge_dist = d2 - d1
    groove = 1.0 - smoothstep(0.02, 0.10, edge_dist)
    scute_center = np.exp(-(d1 ** 2) * 3.8)

    olive_dark = np.array([46.0, 92.0, 68.0], dtype=np.float32)
    emerald = np.array([72.0, 134.0, 92.0], dtype=np.float32)
    amber_gold = np.array([188.0, 146.0, 74.0], dtype=np.float32)
    seam_brown = np.array([34.0, 56.0, 42.0], dtype=np.float32)
    plastron_cream = np.array([238.0, 224.0, 178.0], dtype=np.float32)

    shell_col = lerp(olive_dark[None, None, :], emerald[None, None, :], smoothstep(0.15, 0.75, 1.0 - d1)[:, :, None])
    shell_col = lerp(shell_col, amber_gold[None, None, :], (scute_center * 0.65)[:, :, None])
    shell_col = lerp(shell_col, seam_brown[None, None, :], (groove * 0.78)[:, :, None])

    # Plastron (belly) below rim
    carapace_mask = smoothstep(0.42, 0.56, dorsal)
    rgb = lerp(plastron_cream[None, None, :], shell_col, carapace_mask[:, :, None])
    rgb += fbm[:, :, None] * 12.0

    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def paint_turtle_skin_texture(size: int = 512) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size
    fbm = tileable_fbm(size, size, octaves=4, seed=711, scale=14.0)

    sage = np.array([112.0, 154.0, 114.0], dtype=np.float32)
    cream = np.array([218.0, 214.0, 168.0], dtype=np.float32)
    scale_dark = np.array([58.0, 96.0, 72.0], dtype=np.float32)

    # Organic dappled flipper scales
    spots = smoothstep(0.48, 0.72, fbm)
    rgb = lerp(cream[None, None, :], sage[None, None, :], smoothstep(0.2, 0.8, 0.5 + 0.5 * np.cos(v * np.pi))[:, :, None])
    rgb = lerp(rgb, scale_dark[None, None, :], (spots * 0.62)[:, :, None])
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def generate_sea_turtle(out_path: str):
    # Domed heart-teardrop carapace + flat cream plastron
    s_shell = np.linspace(0.0, 1.0, 40)

    def shell_ring(s, th):
        z = lerp(0.88, -0.92, s)
        cap_f = np.sqrt(np.clip(1.0 - np.power(np.maximum(0.05 - s, 0.0) / 0.05, 2.0), 1e-5, 1.0))
        cap_b = np.sqrt(np.clip(1.0 - np.power(np.maximum(s - 0.94, 0.0) / 0.06, 2.0), 1e-5, 1.0))

        # Heart-oval shell width: widest at s~0.38, tapering gently to rear
        rx = (0.72 * np.sin(np.clip(s, 0.0, 1.0) ** 0.78 * np.pi) + 0.06) * cap_f * cap_b
        ry_top = (0.36 * np.sin(np.clip(s, 0.0, 1.0) ** 0.85 * np.pi) + 0.03) * cap_f * cap_b
        ry_bot = (0.14 * np.sin(np.clip(s, 0.0, 1.0) ** 0.85 * np.pi) + 0.02) * cap_f * cap_b

        ct = np.cos(th)
        st = np.sin(th)
        # Beveled flared shell rim around equator (ct ~ 0)
        rim = 0.065 * np.exp(-((ct - 0.02) / 0.16) ** 2) * np.sin(s * np.pi)
        # Subtle dorsal keel ridge
        keel = 0.025 * (np.maximum(ct, 0.0) ** 6.0) * np.sin(s * np.pi)

        x = (rx + rim) * st
        y = np.where(ct >= 0.0, (ry_top + keel) * (np.maximum(ct, 0.0) ** 0.82), -ry_bot * (np.maximum(-ct, 0.0) ** 0.72))
        return x, y, np.broadcast_to(z, x.shape)

    shell = make_loft_surface(s_shell, shell_ring, n_theta=48)

    # Head & neck loft extending forward from shell (+Z)
    s_h = np.linspace(0.0, 1.0, 26)

    def head_ring(s, th):
        z = lerp(1.42, 0.72, s)
        cap_f = np.sqrt(np.clip(1.0 - np.power(np.maximum(0.06 - s, 0.0) / 0.06, 2.0), 1e-5, 1.0))
        head_r = 0.175 * np.exp(-((s - 0.25) / 0.22) ** 2)
        neck_r = 0.125 * smoothstep(0.28, 0.88, s)
        r = (head_r + neck_r) * cap_f
        ct, st = np.cos(th), np.sin(th)
        # Cute turtle beak taper at very front
        beak = 1.0 - 0.25 * (1.0 - smoothstep(0.0, 0.22, s))
        y_c = 0.04 + 0.05 * np.exp(-((s - 0.24) / 0.25) ** 2)
        x = r * 0.92 * beak * st
        y = y_c + r * 0.86 * ct
        return x, y, np.broadcast_to(z, x.shape)

    head_mesh = make_loft_surface(s_h, head_ring, n_theta=28)

    # Long graceful wing-like front flippers
    def make_t_front(mirror):
        return make_hydrofoil_fin(
            span_fn=lambda u: 0.96 * u,
            chord_fn=lambda u: 0.28 * np.sin(np.clip(u * 0.85 + 0.14, 0, 1) * np.pi * 0.88) + 0.06,
            thick_fn=lambda u: 0.052 * (1.0 - 0.72 * u) + 0.010,
            sweep_fn=lambda u: -0.42 * (u ** 1.4) + 0.12 * np.sin(u * np.pi),
            dihedral_fn=lambda u: -0.08 * (u ** 1.2) + 0.06 * np.sin(u * np.pi),
            n_span=22,
            n_chord=20,
            mirror_x=mirror,
            root_offset=(0.48, -0.02, 0.56),
            rot_euler=(0.05, -0.08, -0.08),
        )

    def make_t_hind(mirror):
        return make_hydrofoil_fin(
            span_fn=lambda u: 0.46 * u,
            chord_fn=lambda u: 0.16 + 0.14 * np.sin(u * np.pi * 0.85),
            thick_fn=lambda u: 0.036 * (1.0 - 0.7 * u) + 0.008,
            sweep_fn=lambda u: -0.18 * (u ** 1.2),
            dihedral_fn=lambda u: -0.04 * u,
            n_span=16,
            n_chord=16,
            mirror_x=mirror,
            root_offset=(0.30, -0.04, -0.74),
            rot_euler=(0.06, 0.65, -0.06),
        )

    fl = make_t_front(False)
    fr = make_t_front(True)
    hl = make_t_hind(False)
    hr = make_t_hind(True)

    # Cute little stub tail
    tail = make_sphere(center=(0.0, -0.03, -0.94), radii=(0.06, 0.045, 0.12), n_lat=10, n_lon=14)

    # Big gentle anime turtle eyes
    eye_l = make_sphere(center=(0.148, 0.118, 1.25), radii=(0.050, 0.054, 0.050), n_lat=16, n_lon=20, rot_euler=(0.0, 0.72, 0.0))
    eye_r = make_sphere(center=(-0.148, 0.118, 1.25), radii=(0.050, 0.054, 0.050), n_lat=16, n_lon=20, rot_euler=(0.0, -0.72, 0.0))
    eyes = merge_meshes([eye_l, eye_r])

    bones = [
        {"name": "root",    "parent": -1, "translation": (0.0, 0.0, 0.0)},       # 0
        {"name": "head",    "parent": 0,  "translation": (0.0, 0.04, 0.82)},     # 1
        {"name": "frontL1", "parent": 0,  "translation": (0.48, -0.02, 0.56)},   # 2
        {"name": "frontL2", "parent": 2,  "translation": (0.45, -0.02, -0.14)},  # 3
        {"name": "frontR1", "parent": 0,  "translation": (-0.48, -0.02, 0.56)},  # 4
        {"name": "frontR2", "parent": 4,  "translation": (-0.45, -0.02, -0.14)}, # 5
        {"name": "hindL",   "parent": 0,  "translation": (0.30, -0.04, -0.74)},  # 6
        {"name": "hindR",   "parent": 0,  "translation": (-0.30, -0.04, -0.74)}, # 7
    ]

    shell["joints"], shell["weights"] = assign_rigid_weight(len(shell["positions"]), 0)
    head_mesh["joints"], head_mesh["weights"] = assign_chain_weights_by_axis(head_mesh["positions"], [0, 1], [0.74, 1.05], axis=2, sigma_scale=0.6)
    fl["joints"], fl["weights"] = assign_chain_weights_by_axis(fl["positions"], [0, 2, 3], [0.40, 0.70, 1.15], axis=0, sigma_scale=0.65)
    fr["joints"], fr["weights"] = assign_chain_weights_by_axis(fr["positions"], [0, 4, 5], [-0.40, -0.70, -1.15], axis=0, sigma_scale=0.65)
    hl["joints"], hl["weights"] = assign_chain_weights_by_axis(hl["positions"], [0, 6], [0.24, 0.55], axis=0, sigma_scale=0.65)
    hr["joints"], hr["weights"] = assign_chain_weights_by_axis(hr["positions"], [0, 7], [-0.24, -0.55], axis=0, sigma_scale=0.65)
    tail["joints"], tail["weights"] = assign_rigid_weight(len(tail["positions"]), 0)
    skin_all = merge_meshes([head_mesh, fl, fr, hl, hr, tail])
    eyes["joints"], eyes["weights"] = assign_rigid_weight(len(eyes["positions"]), 1)

    builder = GLBBuilder()
    shell_tex = builder.add_texture_pil(paint_turtle_shell_texture(1024))
    skin_tex = builder.add_texture_pil(paint_turtle_skin_texture(512))
    eye_tex = builder.add_texture_pil(
        make_anime_eye_texture(512, top_color=(24, 34, 24), mid_color=(64, 108, 68), bottom_glow=(178, 224, 140))
    )

    mat_shell = builder.add_material("turtle_shell", texture_idx=shell_tex, roughness=0.58)
    mat_skin = builder.add_material("turtle_skin", texture_idx=skin_tex, roughness=0.72)
    mat_eye = builder.add_material("turtle_eye", texture_idx=eye_tex, roughness=0.12)

    prims = [
        {**shell, "material": mat_shell},
        {**skin_all, "material": mat_skin},
        {**eyes, "material": mat_eye},
    ]
    glb_bytes = builder.build_model("sea_turtle", prims, bones=bones)
    with open(out_path, "wb") as f:
        f.write(glb_bytes)
    tris = sum(len(p["indices"]) // 3 for p in prims)
    print(f"Generated {out_path}: {len(glb_bytes)/1024:.1f} KB, {tris:,} triangles, {len(bones)} bones")


# ===========================================================================
# 4. GIANT REEF MANTA RAY
# ===========================================================================

def paint_manta_texture(size: int = 1024) -> Image.Image:
    """
    UV: u in [0, 1] maps X from -wingspan to +wingspan (0.5 is center spine),
        v in [0, 1] maps dorsal/ventral wrap (0..0.5 dorsal top, 0.5..1.0 ventral belly).
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size
    fbm = tileable_fbm(size, size, octaves=4, seed=909, scale=8.0) - 0.5

    # v < 0.5 is top surface, v >= 0.5 is bottom surface
    is_top = 1.0 - smoothstep(0.46, 0.54, v)

    indigo = np.array([34.0, 52.0, 86.0], dtype=np.float32)
    midnight = np.array([22.0, 34.0, 62.0], dtype=np.float32)
    chevron_aqua = np.array([186.0, 224.0, 238.0], dtype=np.float32)
    belly_snow = np.array([244.0, 248.0, 252.0], dtype=np.float32)

    # Dorsal iconic white-aqua shoulder chevron markings!
    ax = np.abs(u - 0.5) * 2.0  # 0 center -> 1 wingtip
    vf = v * 2.0  # 0 front -> 1 rear on top
    chev = (
        smoothstep(0.08, 0.16, ax)
        * (1.0 - smoothstep(0.36, 0.46, ax))
        * smoothstep(0.14 + ax * 0.35, 0.22 + ax * 0.35, vf)
        * (1.0 - smoothstep(0.34 + ax * 0.20, 0.44 + ax * 0.20, vf))
    )

    top_col = lerp(midnight[None, None, :], indigo[None, None, :], smoothstep(0.1, 0.85, ax + fbm * 0.15)[:, :, None])
    top_col = lerp(top_col, chevron_aqua[None, None, :], (chev * 0.82)[:, :, None])

    # Subtle trailing dark wingtip margin on white belly
    belly_edge = smoothstep(0.72, 0.96, ax) * 0.55
    bot_col = lerp(belly_snow[None, None, :], indigo[None, None, :], belly_edge[:, :, None])

    rgb = lerp(bot_col, top_col, is_top[:, :, None])
    rgb += fbm[:, :, None] * 8.0

    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def generate_manta_ray(out_path: str):
    """
    Build a majestic wide-winged Reef Manta Ray (~4.2m wingspan!) as a unified sculpted
    hydrofoil surface across X in [-2.1, +2.1], plus iconic paired cephalic fins & whip tail!
    Rigged with 4 bones per wing + 3 tail bones for silky sinusoidal gliding flaps!
    """
    n_x = 64
    n_th = 36
    # u_x in [-1, 1] across wingspan, cosine-bunched near wingtips for razor-smooth tip rounding
    t_x = np.linspace(0.0, 1.0, n_x + 1)
    ux = -np.cos(t_x * np.pi)  # [-1, +1]
    ax = np.abs(ux)[:, None]
    th = np.linspace(0.0, 2.0 * np.pi, n_th + 1)[None, :]

    wingspan = 2.15
    x = np.broadcast_to((ux * wingspan)[:, None], (n_x + 1, n_th + 1))

    # Swept diamond-crescent leading & trailing edges of a real reef manta!
    # Center body z: front +0.92, rear -0.95; wingtips sweep back gracefully to z ~ -0.35!
    tip_env = np.sqrt(np.clip(1.0 - np.power(np.maximum(ax - 0.94, 0.0) / 0.06, 2.0), 1e-5, 1.0))
    z_lead = 0.88 - 1.18 * (ax ** 1.18) + 0.14 * np.sin(ax * np.pi)
    z_trail = -0.96 + 0.62 * (ax ** 0.85) - 0.16 * np.sin(ax * np.pi)
    chord = np.maximum((z_lead - z_trail) * tip_env, 0.015)
    z_mid = 0.5 * (z_lead + z_trail)

    # Airfoil cross-section along Z
    c_norm = 0.5 * np.cos(th)  # +0.5 leading edge -> -0.5 trailing edge
    xc = 0.5 - c_norm
    airfoil = np.sin(th) * (0.68 + 0.52 * (1.0 - 0.68 * xc))

    # Thick streamlined central body tapering to sleek thin wingtips
    thick = (0.21 * np.exp(-(ax / 0.34) ** 2) + 0.055 * (1.0 - ax ** 0.9) + 0.008) * tip_env
    # Subtle dorsal arch
    camber = 0.05 * np.sin(ax * np.pi) + 0.03 * np.exp(-(ax / 0.25) ** 2)

    z = z_mid + c_norm * chord
    y = camber + airfoil * thick

    pos = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    uv_u = np.broadcast_to((ux[:, None] + 1.0) * 0.5, (n_x + 1, n_th + 1))
    # Map top surface (sin(th)>=0, th in 0..pi) to v in [0, 0.5], bottom to [0.5, 1.0]
    uv_v = np.broadcast_to(th / (2.0 * np.pi), (n_x + 1, n_th + 1))
    uvs = np.stack([uv_u, uv_v], axis=-1).reshape(-1, 2).astype(np.float32)

    idx = make_grid_indices(n_x, n_th)
    idx = ensure_outward_winding(pos, idx)
    nrm = compute_smooth_normals(pos, idx)
    body = {"positions": pos, "normals": nrm, "uvs": uvs, "indices": idx}

    # Paired forward cephalic horn fins curving gently inward in front of the mouth!
    ceph_meshes = []
    for side in (1.0, -1.0):
        tc = np.linspace(0.0, 1.0, 16)
        pts = np.stack([
            side * (0.34 - 0.06 * tc + 0.03 * np.sin(tc * np.pi)),
            -0.02 - 0.04 * tc,
            0.78 + 0.44 * tc,
        ], axis=1)
        rads = lerp(0.068, 0.016, tc)
        cm = make_tube_along_curve(pts, rads, n_theta=12, squash_y=1.6, uv_u_range=(0.42, 0.58), uv_v_range=(0.05, 0.18))
        ceph_meshes.append(cm)

    # Long graceful whip tail trailing backward along -Z
    tt = np.linspace(0.0, 1.0, 24)
    tail_pts = np.stack([
        np.zeros_like(tt),
        -0.01 - 0.04 * np.sin(tt * np.pi),
        -0.88 - 1.65 * tt,
    ], axis=1)
    tail_rads = 0.055 * ((1.0 - 0.88 * tt) ** 1.4) + 0.006
    tail = make_tube_along_curve(tail_pts, tail_rads, n_theta=12, uv_u_range=(0.48, 0.52), uv_v_range=(0.15, 0.35))

    # Small dorsal finlet at tail base
    finlet = make_hydrofoil_fin(
        span_fn=lambda u: 0.14 * u,
        chord_fn=lambda u: 0.18 * (1.0 - 0.65 * u) + 0.02,
        thick_fn=lambda u: 0.022 * (1.0 - 0.7 * u) + 0.004,
        sweep_fn=lambda u: -0.10 * u,
        dihedral_fn=lambda u: 0.0 * u,
        n_span=10,
        n_chord=12,
        root_offset=(0.0, 0.06, -0.82),
        rot_euler=(0.0, 0.0, math.pi * 0.5),
        uv_rect=(0.48, 0.20, 0.52, 0.30),
    )

    # 12-bone skeleton: root + 4 left wing + 4 right wing + 3 tail bones
    bones = [
        {"name": "root",  "parent": -1, "translation": (0.0, 0.0, 0.0)},     # 0
        {"name": "wingL1","parent": 0,  "translation": (0.45, 0.0, 0.0)},    # 1
        {"name": "wingL2","parent": 1,  "translation": (0.50, 0.0, -0.12)},  # 2
        {"name": "wingL3","parent": 2,  "translation": (0.50, 0.0, -0.14)},  # 3
        {"name": "wingL4","parent": 3,  "translation": (0.48, 0.0, -0.14)},  # 4
        {"name": "wingR1","parent": 0,  "translation": (-0.45, 0.0, 0.0)},   # 5
        {"name": "wingR2","parent": 5,  "translation": (-0.50, 0.0, -0.12)}, # 6
        {"name": "wingR3","parent": 6,  "translation": (-0.50, 0.0, -0.14)}, # 7
        {"name": "wingR4","parent": 7,  "translation": (-0.48, 0.0, -0.14)}, # 8
        {"name": "tail1", "parent": 0,  "translation": (0.0, -0.01, -0.92)}, # 9
        {"name": "tail2", "parent": 9,  "translation": (0.0, -0.02, -0.65)}, # 10
        {"name": "tail3", "parent": 10, "translation": (0.0, 0.0, -0.65)},   # 11
    ]

    # Assign wing weights smoothly across X for body!
    wing_ids = [8, 7, 6, 5, 0, 1, 2, 3, 4]
    wing_xs = [-1.93, -1.45, -0.95, -0.45, 0.0, 0.45, 0.95, 1.45, 1.93]
    body["joints"], body["weights"] = assign_chain_weights_by_axis(body["positions"], wing_ids, wing_xs, axis=0, sigma_scale=0.68)

    for cm in ceph_meshes:
        cm["joints"], cm["weights"] = assign_rigid_weight(len(cm["positions"]), 0)
    finlet["joints"], finlet["weights"] = assign_rigid_weight(len(finlet["positions"]), 0)
    tail["joints"], tail["weights"] = assign_chain_weights_by_axis(tail["positions"], [0, 9, 10, 11], [-0.75, -1.10, -1.70, -2.35], axis=2, sigma_scale=0.65)

    all_manta = merge_meshes([body, finlet, tail] + ceph_meshes)

    builder = GLBBuilder()
    tex = builder.add_texture_pil(paint_manta_texture(1024))
    mat = builder.add_material("manta_skin", texture_idx=tex, roughness=0.48)
    glb_bytes = builder.build_model("manta_ray", [{**all_manta, "material": mat}], bones=bones)
    with open(out_path, "wb") as f:
        f.write(glb_bytes)
    print(f"Generated {out_path}: {len(glb_bytes)/1024:.1f} KB, {len(all_manta['indices'])//3:,} triangles, {len(bones)} bones")


# ===========================================================================
# 5. BIOLUMINESCENT MOON JELLYFISH
# ===========================================================================

def generate_jellyfish(out_path: str):
    """Sculpted translucent moon jellyfish with scalloped bell dome, 4 ruffled oral arms & 16 tendrils."""
    # Bell umbrella dome (double-layered organic cup!)
    n_u, n_v = 24, 48
    u = np.linspace(0.0, 1.0, n_u + 1)[:, None]  # 0 top apex -> 0.55 rim -> 1.0 inner ceiling
    th = np.linspace(0.0, 2.0 * np.pi, n_v + 1)[None, :]

    # Outer dome for u in [0, 0.58], rolling smoothly into inner subumbrella for u in [0.58, 1.0]
    outer_t = np.clip(u / 0.58, 0.0, 1.0)
    inner_t = np.clip((u - 0.58) / 0.42, 0.0, 1.0)
    scallop = 1.0 + 0.055 * np.cos(th * 8.0) * smoothstep(0.35, 0.58, u) * (1.0 - smoothstep(0.58, 0.78, u))

    r_out = 0.54 * np.sin(outer_t * math.pi * 0.55) * scallop
    y_out = 0.36 * np.cos(outer_t * math.pi * 0.55) + 0.04

    r_in = 0.50 * np.cos(inner_t * math.pi * 0.5) * scallop
    y_in = 0.02 + 0.24 * np.sin(inner_t * math.pi * 0.5)

    r = np.where(u <= 0.58, r_out, r_in)
    y = np.broadcast_to(np.where(u <= 0.58, y_out, y_in), (n_u + 1, n_v + 1))
    x = r * np.cos(th)
    z = r * np.sin(th)

    pos = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
    uv = np.stack([np.broadcast_to(th / (2 * np.pi), x.shape), np.broadcast_to(u, x.shape)], axis=-1).reshape(-1, 2).astype(np.float32)
    idx = ensure_outward_winding(pos, make_grid_indices(n_u, n_v))
    nrm = compute_smooth_normals(pos, idx)
    bell = {"positions": pos, "normals": nrm, "uvs": uv, "indices": idx}

    # 4 spiraling ruffled oral arms hanging gracefully below the bell!
    arm_meshes = []
    for k in range(4):
        base_ang = k * (math.pi * 0.5) + 0.4
        t = np.linspace(0.0, 1.0, 26)
        ang = base_ang + 1.8 * t
        rad = 0.09 + 0.06 * np.sin(t * np.pi * 2.5)
        pts = np.stack([
            rad * np.cos(ang),
            0.10 - 1.38 * t,
            rad * np.sin(ang),
        ], axis=1)
        rads = 0.048 * (1.0 - 0.75 * t) * (1.0 + 0.28 * np.sin(t * 22.0)) + 0.008
        arm_meshes.append(make_tube_along_curve(pts, rads, n_theta=10, squash_y=0.45))

    # 16 slender trailing marginal tentacles
    for k in range(16):
        ang = k * (2.0 * math.pi / 16.0)
        t = np.linspace(0.0, 1.0, 18)
        wiggle = 0.045 * np.sin(t * 5.0 + k * 0.9) * t
        rad = 0.48 * (1.0 - 0.18 * t) + wiggle
        pts = np.stack([
            rad * np.cos(ang),
            0.02 - (1.10 + 0.35 * (k % 3) * 0.5) * t,
            rad * np.sin(ang),
        ], axis=1)
        rads = lerp(0.009, 0.003, t)
        arm_meshes.append(make_tube_along_curve(pts, rads, n_theta=6))

    arms = merge_meshes(arm_meshes)

    builder = GLBBuilder()
    mat_bell = builder.add_material(
        "jelly_bell",
        base_color=(0.94, 0.72, 0.98, 0.65),
        roughness=0.25,
        emissive=(0.45, 0.22, 0.55),
        double_sided=True,
        alpha_mode="BLEND",
    )
    mat_arms = builder.add_material(
        "jelly_arms",
        base_color=(0.70, 0.94, 1.0, 0.78),
        roughness=0.30,
        emissive=(0.24, 0.52, 0.68),
        double_sided=True,
        alpha_mode="BLEND",
    )
    glb_bytes = builder.build_model("jellyfish", [
        {**bell, "material": mat_bell},
        {**arms, "material": mat_arms},
    ])
    with open(out_path, "wb") as f:
        f.write(glb_bytes)
    print(f"Generated {out_path}: {len(glb_bytes)/1024:.1f} KB, {(len(bell['indices'])+len(arms['indices']))//3:,} triangles")


if __name__ == "__main__":
    out_dir = "/home/yuki/antigravity/yuki_game/public/models"
    os.makedirs(out_dir, exist_ok=True)
    generate_dolphin(os.path.join(out_dir, "dolphin.glb"))
    generate_octopus(os.path.join(out_dir, "octopus.glb"))
    generate_sea_turtle(os.path.join(out_dir, "sea_turtle.glb"))
    generate_manta_ray(os.path.join(out_dir, "manta_ray.glb"))
    generate_jellyfish(os.path.join(out_dir, "jellyfish.glb"))
