"""
High-quality sculpted 3D GLB models for surface tropical-Japanese islands
and diverse underwater landscapes:
- palm_tree_a.glb & palm_tree_b.glb (Curved ringed trunks, lush arched feathered fronds, coconut clusters)
- japanese_torii.glb (Authentic curved Myojin-style vermilion sea torii gate with gold plaque & stone bases)
- japanese_shrine.glb (Coastal wooden Shinto shrine pavilion / hokora with curved tiled roof & glowing lantern)
- stone_lantern.glb (Sculpted mossy Japanese Toro stone lantern with warm glowing core)
- sakura_tree.glb (Windswept gnarled coastal cherry blossom tree with painterly anime pink blossom clouds)
- wooden_pier.glb (Japanese seaside timber pier with pilings & warm glowing chochin lantern post)
- deep_glow_coral.glb (Bioluminescent abyssal tube & fan coral for the deep ocean trench)
"""

import math
import os
import numpy as np
from PIL import Image

from glb_writer import GLBBuilder
from sculpt_utils import (
    smoothstep,
    lerp,
    make_tube_along_curve,
    make_sphere,
    merge_meshes,
    tileable_fbm,
    compute_smooth_normals,
    ensure_outward_winding,
    make_grid_indices,
)


def make_box_mesh(center, size, rot_euler=(0.0, 0.0, 0.0), taper_top=(1.0, 1.0)) -> dict:
    """Create a clean subdivided bevel-friendly box/pillar mesh (with optional top taper)."""
    sx, sy, sz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    tx, tz = taper_top
    # 8 corners of a box
    corners = np.array([
        [-sx,      -sy, -sz],
        [ sx,      -sy, -sz],
        [ sx,      -sy,  sz],
        [-sx,      -sy,  sz],
        [-sx * tx,  sy, -sz * tz],
        [ sx * tx,  sy, -sz * tz],
        [ sx * tx,  sy,  sz * tz],
        [-sx * tx,  sy,  sz * tz],
    ], dtype=np.float64)

    # 6 faces with clean per-face vertices so sharp architectural edges shade crisply!
    faces = [
        ([0, 3, 2, 1], [0, -1, 0]),  # bottom
        ([4, 5, 6, 7], [0,  1, 0]),  # top
        ([3, 7, 6, 2], [0,  0, 1]),  # front +Z
        ([0, 1, 5, 4], [0,  0,-1]),  # back -Z
        ([1, 2, 6, 5], [1,  0, 0]),  # right +X
        ([0, 4, 7, 3], [-1, 0, 0]),  # left -X
    ]
    pos_list, nrm_list, uv_list, idx_list = [], [], [], []
    rx, ry, rz = rot_euler
    cx, sx_r = math.cos(rx), math.sin(rx)
    cy, sy_r = math.cos(ry), math.sin(ry)
    cz, sz_r = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx_r], [0, sx_r, cx]])
    Ry = np.array([[cy, 0, sy_r], [0, 1, 0], [-sy_r, 0, cy]])
    Rz = np.array([[cz, -sz_r, 0], [sz_r, cz, 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx

    base = 0
    for f_idx, fn in faces:
        pts = corners[f_idx] @ R.T + np.asarray(center, dtype=np.float64)
        # Recompute true face normal after taper/rotation
        v1 = pts[1] - pts[0]
        v2 = pts[2] - pts[0]
        n = np.cross(v1, v2)
        nl = np.linalg.norm(n)
        n = n / max(nl, 1e-8)
        pos_list.append(pts)
        nrm_list.append(np.tile(n, (4, 1)))
        uv_list.append(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64))
        idx_list.append(np.array([base, base + 1, base + 2, base, base + 2, base + 3], dtype=np.uint32))
        base += 4

    pos = np.concatenate(pos_list, axis=0).astype(np.float32)
    nrm = np.concatenate(nrm_list, axis=0).astype(np.float32)
    uvs = np.concatenate(uv_list, axis=0).astype(np.float32)
    idx = np.concatenate(idx_list, axis=0).astype(np.uint32)
    idx = ensure_outward_winding(pos, idx)
    return {"positions": pos, "normals": nrm, "uvs": uvs, "indices": idx}


# ===========================================================================
# 1. COCONUT PALM TREES (2 Organic Leaning Variations!)
# ===========================================================================

def paint_palm_bark_texture(size: int = 512) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    v = yy / size
    fbm = tileable_fbm(size, size, octaves=3, seed=801, scale=10.0) - 0.5
    # Characteristic tropical coconut palm horizontal leaf-scar rings!
    rings = np.sin(v * 26.0 * 2.0 * np.pi) * 0.5 + 0.5
    ring_groove = smoothstep(0.65, 0.95, rings)
    base = np.array([154.0, 118.0, 84.0], dtype=np.float32)
    light = np.array([186.0, 152.0, 112.0], dtype=np.float32)
    dark = np.array([102.0, 76.0, 52.0], dtype=np.float32)
    rgb = lerp(base[None, None, :], light[None, None, :], (rings * 0.55)[:, :, None])
    rgb = lerp(rgb, dark[None, None, :], (ring_groove * 0.72)[:, :, None])
    rgb += fbm[:, :, None] * 18.0
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def paint_palm_frond_texture(size: int = 512) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u, v = xx / size, yy / size  # u along frond length, v across width (0.5 = stem)
    fbm = tileable_fbm(size, size, octaves=3, seed=802, scale=12.0) - 0.5
    deep_green = np.array([46.0, 134.0, 62.0], dtype=np.float32)
    sun_lime = np.array([124.0, 198.0, 74.0], dtype=np.float32)
    stem_gold = np.array([164.0, 192.0, 82.0], dtype=np.float32)

    rgb = lerp(deep_green[None, None, :], sun_lime[None, None, :], smoothstep(0.15, 0.90, u)[:, :, None])
    # Central rib & leaflet veins
    rib = np.exp(-((v - 0.5) / 0.06) ** 2)
    veins = 0.5 + 0.5 * np.sin((u * 22.0 - np.abs(v - 0.5) * 4.0) * 2.0 * np.pi)
    rgb = lerp(rgb, stem_gold[None, None, :], rib[:, :, None] * 0.7)
    rgb += (veins - 0.5)[:, :, None] * 14.0 + fbm[:, :, None] * 10.0

    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def build_feathered_palm_frond(origin, azimuth, pitch_up, length, droop, roll_twist) -> dict:
    """
    Build a lush, sculpted arching tropical palm frond with central stem + serrated V-folded
    leaflets that droop naturally in a breezy BotW silhouette!
    """
    nu = 24  # along frond length
    nv = 8   # across frond width (-1 -> 0 central spine -> +1)
    u = np.linspace(0.0, 1.0, nu + 1)[:, None]
    v_lin = np.linspace(-1.0, 1.0, nv + 1)[None, :]  # -1 left edge, 0 spine, +1 right edge
    av = np.abs(v_lin)

    # Graceful arching centerline in local frond coordinates (+Z along frond, +Y up)
    z_loc = length * u
    y_arch = math.sin(pitch_up) * length * u - droop * (u ** 1.85)

    # Frond width envelope (narrow at stem base, lush in middle, graceful pointed tip!)
    width_env = np.sin(np.clip(u, 0.0, 1.0) ** 0.72 * np.pi) * (length * 0.27)
    # Feathered leaflet serrations along the outer edge!
    serrate = 1.0 - 0.36 * (0.5 + 0.5 * np.sin(u * 14.0 * 2.0 * np.pi)) * smoothstep(0.35, 0.95, av) * smoothstep(0.08, 0.25, u)

    x_loc = v_lin * width_env * serrate
    # Classic tropical palm frond V-fold droop across leaflets + gentle central ridge!
    y_fold = -0.26 * width_env * (av ** 1.35) + 0.04 * (1.0 - av)
    # Slight backward sweep of leaflets
    z_sweep = -0.14 * width_env * av

    pts = np.stack([x_loc, y_arch + y_fold, z_loc + z_sweep], axis=-1).reshape(-1, 3)

    # Apply roll twist and azimuth rotation around Y
    cr, sr = math.cos(roll_twist), math.sin(roll_twist)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    ca, sa = math.cos(azimuth), math.sin(azimuth)
    Ry = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    pts = pts @ (Ry @ Rz).T + np.asarray(origin, dtype=np.float64)

    pos = pts.astype(np.float32)
    uv = np.stack([
        np.broadcast_to(u, (nu + 1, nv + 1)),
        np.broadcast_to((v_lin + 1.0) * 0.5, (nu + 1, nv + 1)),
    ], axis=-1).reshape(-1, 2).astype(np.float32)

    idx = make_grid_indices(nu, nv)
    nrm = compute_smooth_normals(pos, idx)
    return {"positions": pos, "normals": nrm, "uvs": uv, "indices": idx}


def build_palm_tree(out_path: str, height: float = 8.8, lean_x: float = 2.1, lean_z: float = 0.7, seed: int = 101):
    rng = np.random.default_rng(seed)

    # 1. Gracefully curving ringed coconut palm trunk!
    K = 36
    t = np.linspace(0.0, 1.0, K)
    # S-curve coastal beach lean: arches out toward the ocean then tilts gently skyward at crown!
    pts = np.stack([
        lean_x * np.sin(t * math.pi * 0.62) + 0.25 * lean_x * (t ** 2),
        height * t - 0.45 * (t ** 2.4),
        lean_z * np.sin(t * math.pi * 0.68),
    ], axis=1)
    # Sculpted palm trunk rings + flared sandy root bulb at base!
    ring_bumps = 1.0 + 0.055 * np.sin(t * 22.0 * 2.0 * np.pi)
    base_flare = 0.22 * np.exp(-t * 9.0)
    radii = (lerp(0.36, 0.17, t ** 0.8) + base_flare) * ring_bumps
    trunk = make_tube_along_curve(pts, radii, n_theta=16, cap_start=True, cap_end=True, up_hint=np.array([0.0, 0.0, 1.0]))

    crown = pts[-1]

    # 2. Lush double-tier umbrella canopy of 12 arched feathered palm fronds!
    fronds = []
    # Lower drooping tier (7 wide fronds)
    for i in range(7):
        az = i * (2.0 * math.pi / 7.0) + rng.uniform(-0.18, 0.18)
        fronds.append(build_feathered_palm_frond(
            crown + np.array([0.0, -0.05, 0.0]),
            azimuth=az,
            pitch_up=rng.uniform(0.32, 0.50),
            length=rng.uniform(3.4, 4.1),
            droop=rng.uniform(2.1, 2.7),
            roll_twist=rng.uniform(-0.15, 0.15),
        ))
    # Upper sunlit crown tier (5 perkier arching fronds)
    for i in range(5):
        az = (i + 0.5) * (2.0 * math.pi / 5.0) + rng.uniform(-0.2, 0.2)
        fronds.append(build_feathered_palm_frond(
            crown + np.array([0.0, 0.14, 0.0]),
            azimuth=az,
            pitch_up=rng.uniform(0.68, 0.92),
            length=rng.uniform(2.6, 3.2),
            droop=rng.uniform(1.3, 1.8),
            roll_twist=rng.uniform(-0.12, 0.12),
        ))
    fronds_mesh = merge_meshes(fronds)

    # 3. Cluster of 6 sculpted tropical coconuts hanging snugly under the frond crown!
    coconuts = []
    for i in range(6):
        ang = i * (2.0 * math.pi / 6.0) + rng.uniform(-0.2, 0.2)
        rad = 0.24 + (i % 2) * 0.08
        cy = -0.22 - (i % 2) * 0.14
        pos = crown + np.array([math.cos(ang) * rad, cy, math.sin(ang) * rad])
        coconuts.append(make_sphere(
            center=pos,
            radii=(0.155, 0.19, 0.155),
            n_lat=12,
            n_lon=14,
            rot_euler=(rng.uniform(-0.3, 0.3), ang, rng.uniform(-0.3, 0.3)),
        ))
    coconuts_mesh = merge_meshes(coconuts)

    builder = GLBBuilder()
    bark_tex = builder.add_texture_pil(paint_palm_bark_texture(512))
    frond_tex = builder.add_texture_pil(paint_palm_frond_texture(512))

    mat_bark = builder.add_material("palm_bark", texture_idx=bark_tex, roughness=0.88)
    mat_frond = builder.add_material("palm_frond", texture_idx=frond_tex, roughness=0.70, double_sided=True)
    mat_coco = builder.add_material("coconut_husk", base_color=(0.45, 0.29, 0.14, 1.0), roughness=0.72)

    glb = builder.build_model("palm_tree", [
        {**trunk, "material": mat_bark},
        {**fronds_mesh, "material": mat_frond},
        {**coconuts_mesh, "material": mat_coco},
    ])
    with open(out_path, "wb") as f:
        f.write(glb)
    tris = (len(trunk["indices"]) + len(fronds_mesh["indices"]) + len(coconuts_mesh["indices"])) // 3
    print(f"Generated {out_path}: {len(glb)/1024:.1f} KB, {tris:,} triangles")


# ===========================================================================
# 2. ICONIC JAPANESE MYOJIN SEA TORII GATE
# ===========================================================================

def build_japanese_torii(out_path: str):
    """
    Sculpt an iconic Miyajima / Okinawa style curved Myojin Torii Gate (~10m tall, ~11.5m wide)!
    Features sweeping upturned kasagi roof lintel, vermilion twin pillars, stone nemaki bases,
    penetrating nuki beam, and gold-trimmed central gakuzuka shrine tablet!
    """
    vermilion_parts = []
    dark_parts = []
    stone_parts = []
    gold_parts = []

    pillar_x = 3.25
    pillar_h = 8.6

    # 1. Twin slightly inward-leaning vermilion pillars (hashira) + dark stone bases (nemaki)
    for sx in (-1.0, 1.0):
        t = np.linspace(0.0, 1.0, 16)
        pts = np.stack([
            sx * (pillar_x - 0.18 * t),
            lerp(-2.2, pillar_h, t),  # extend -2.2m below origin so seabed/waves never leave floating feet!
            np.zeros(16),
        ], axis=1)
        rads = lerp(0.46, 0.38, t)
        vermilion_parts.append(make_tube_along_curve(pts, rads, n_theta=20, up_hint=np.array([0.0, 0.0, 1.0])))

        # Dark sculpted stone/timber tide base sleeve (nemaki) around bottom
        tb = np.linspace(0.0, 1.0, 8)
        b_pts = np.stack([np.full(8, sx * (pillar_x - 0.01)), lerp(-2.4, 1.65, tb), np.zeros(8)], axis=1)
        b_rads = lerp(0.68, 0.50, tb ** 0.7)
        stone_parts.append(make_tube_along_curve(b_pts, b_rads, n_theta=16, up_hint=np.array([0.0, 0.0, 1.0])))

        # Decorative dark pillar cap ring (daiwa) right below top lintel
        vermilion_parts.append(make_tube_along_curve(
            np.array([[sx * (pillar_x - 0.18), pillar_h - 0.45, 0], [sx * (pillar_x - 0.18), pillar_h + 0.05, 0]]),
            np.array([0.46, 0.48]), n_theta=18, up_hint=np.array([0.0, 0.0, 1.0])
        ))

    # 2. Lower penetrating tie-beam (nuki) with dark wooden locking wedges (kusabi)
    vermilion_parts.append(make_box_mesh((0.0, 6.85, 0.0), (9.6, 0.52, 0.34)))
    for sx in (-1.0, 1.0):
        dark_parts.append(make_box_mesh((sx * (pillar_x - 0.14), 6.85, 0.0), (1.15, 0.64, 0.44)))

    # 3. Iconic Sweeping Upturned Top Lintel (shimaki vermilion + dark curved kasagi cap!)
    # Loft a sleek upturned curved beam across X in [-5.8, +5.8]!
    K = 33
    u_x = np.linspace(-1.0, 1.0, K)
    xs = u_x * 5.75
    # Authentic graceful upward sori curve at the tips!
    sori_y = 0.62 * (np.abs(u_x) ** 2.65)
    shimaki_pts = np.stack([xs, 8.65 + sori_y, np.zeros(K)], axis=1)
    vermilion_parts.append(make_tube_along_curve(shimaki_pts, np.full(K, 0.36), n_theta=12, squash_y=0.72, up_hint=np.array([0.0, 0.0, 1.0])))

    # Dark charcoal-bronze upturned roof cap (kasagi) sitting cleanly atop shimaki
    kasagi_xs = u_x * 6.05
    kasagi_pts = np.stack([kasagi_xs, 9.08 + sori_y * 1.18, np.zeros(K)], axis=1)
    kasagi_rads = 0.42 + 0.10 * (np.abs(u_x) ** 2.0)
    dark_parts.append(make_tube_along_curve(kasagi_pts, kasagi_rads, n_theta=10, squash_y=0.58, up_hint=np.array([0.0, 0.0, 1.0])))

    # 4. Central Shrine Tablet Plaque (gakuzuka) framed in antique gold!
    dark_parts.append(make_box_mesh((0.0, 7.75, 0.0), (0.86, 1.38, 0.24)))
    gold_parts.append(make_box_mesh((0.0, 7.75, 0.0), (0.98, 1.50, 0.14)))
    gold_parts.append(make_box_mesh((0.0, 7.75, 0.0), (0.34, 0.85, 0.28)))

    verm_mesh = merge_meshes(vermilion_parts)
    dark_mesh = merge_meshes(dark_parts)
    stone_mesh = merge_meshes(stone_parts)
    gold_mesh = merge_meshes(gold_parts)

    builder = GLBBuilder()
    mat_verm = builder.add_material("torii_vermilion", base_color=(0.86, 0.21, 0.16, 1.0), roughness=0.55)
    mat_dark = builder.add_material("torii_roof", base_color=(0.14, 0.16, 0.22, 1.0), roughness=0.58)
    mat_stone = builder.add_material("torii_base", base_color=(0.30, 0.35, 0.38, 1.0), roughness=0.88)
    mat_gold = builder.add_material("torii_gold", base_color=(0.94, 0.78, 0.32, 1.0), roughness=0.35, metallic=0.35)

    glb = builder.build_model("japanese_torii", [
        {**verm_mesh, "material": mat_verm},
        {**dark_mesh, "material": mat_dark},
        {**stone_mesh, "material": mat_stone},
        {**gold_mesh, "material": mat_gold},
    ])
    with open(out_path, "wb") as f:
        f.write(glb)
    tris = sum(len(m["indices"]) // 3 for m in [verm_mesh, dark_mesh, stone_mesh, gold_mesh])
    print(f"Generated {out_path}: {len(glb)/1024:.1f} KB, {tris:,} triangles")


# ===========================================================================
# 3. COASTAL JAPANESE SHRINE PAVILION (Hokora / Seaside Shrine)
# ===========================================================================

def build_japanese_shrine(out_path: str):
    """Sculpt a charming BotW/Ghibli coastal Japanese shrine pavilion with sweeping tiled roof!"""
    stone_parts = []
    wood_parts = []
    verm_parts = []
    roof_parts = []
    glow_parts = []

    # Stepped carved stone plinth + front stairs
    stone_parts.append(make_box_mesh((0.0, -0.35, 0.0), (5.8, 1.5, 5.2)))
    stone_parts.append(make_box_mesh((0.0, 0.55, 0.0), (5.2, 0.35, 4.6)))
    for step in range(3):
        stone_parts.append(make_box_mesh((0.0, 0.12 + step * 0.22, 2.5 + (2 - step) * 0.42), (2.1, 0.26, 0.55)))

    # Wooden deck veranda, corner pillars & inner shrine sanctuary walls
    wood_parts.append(make_box_mesh((0.0, 0.84, 0.0), (4.8, 0.24, 4.2)))
    wood_parts.append(make_box_mesh((0.0, 2.25, -0.25), (3.1, 2.6, 2.6)))
    # Warm vermilion veranda railings & 4 corner columns
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            verm_parts.append(make_box_mesh((sx * 2.05, 2.25, sz * 1.75), (0.28, 2.8, 0.28)))
        # Side railing bars
        verm_parts.append(make_box_mesh((sx * 2.18, 1.48, 0.0), (0.14, 0.14, 3.7)))
        verm_parts.append(make_box_mesh((sx * 2.18, 1.18, 0.0), (0.12, 0.12, 3.7)))
    # Vermilion sanctuary doorway frame
    verm_parts.append(make_box_mesh((0.0, 2.95, 1.12), (1.75, 0.26, 0.22)))
    verm_parts.append(make_box_mesh((-0.78, 1.95, 1.12), (0.22, 2.0, 0.22)))
    verm_parts.append(make_box_mesh((0.78, 1.95, 1.12), (0.22, 2.0, 0.22)))

    # Warm glowing shoji sanctuary window & hanging lantern!
    glow_parts.append(make_box_mesh((0.0, 2.05, 1.06), (1.15, 1.55, 0.12)))
    glow_parts.append(make_sphere(center=(0.0, 3.12, 1.72), radii=(0.24, 0.34, 0.24), n_lat=12, n_lon=16))

    # Sweeping Curved Japanese Tiled Roof (sculpted concave upturned eaves!)
    nu, nv = 24, 24
    u = np.linspace(-1.0, 1.0, nu + 1)[:, None]
    v = np.linspace(-1.0, 1.0, nv + 1)[None, :]
    # Pyramid-hipped curved roof with iconic upturned corners!
    rx = u * 3.75
    rz = v * 3.35
    d_edge = np.maximum(np.abs(u), np.abs(v))
    # Concave slope rising to central ridge + upturned corner flourish!
    corner_lift = 0.42 * (np.abs(u) ** 2.4) * (np.abs(v) ** 2.4)
    ridge_h = 2.15 * ((1.0 - np.clip(np.abs(v), 0.0, 1.0)) ** 1.35) * (1.0 - 0.55 * (np.abs(u) ** 2.2))
    # Subtle clay roof-tile flute ripples!
    tiles = 0.045 * np.cos(u * 14.0 * math.pi) * smoothstep(0.15, 0.9, np.abs(v))

    y_top = 3.55 + ridge_h + corner_lift + tiles
    y_bot = y_top - 0.26

    # Top & bottom closed roof shell
    pos_t = np.stack([np.broadcast_to(rx, y_top.shape), y_top, np.broadcast_to(rz, y_top.shape)], axis=-1).reshape(-1, 3).astype(np.float32)
    uv_t = np.stack([np.broadcast_to((u + 1) * 0.5, y_top.shape), np.broadcast_to((v + 1) * 0.5, y_top.shape)], axis=-1).reshape(-1, 2).astype(np.float32)
    idx_t = make_grid_indices(nu, nv, flip=True)
    nrm_t = compute_smooth_normals(pos_t, idx_t)
    if np.mean(nrm_t[:, 1]) < 0:
        idx_t = idx_t.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
        nrm_t = -nrm_t
    roof_parts.append({"positions": pos_t, "normals": nrm_t, "uvs": uv_t, "indices": idx_t})

    # Ornate curved roof ridge beam + upturned gold-capped ridge tips!
    k_r = 17
    ur = np.linspace(-1.0, 1.0, k_r)
    r_pts = np.stack([ur * 2.55, 5.65 + 0.28 * (np.abs(ur) ** 2.4), np.zeros(k_r)], axis=1)
    roof_parts.append(make_tube_along_curve(r_pts, np.full(k_r, 0.24), n_theta=10, up_hint=np.array([0.0, 0.0, 1.0])))
    # Underside eave block
    wood_parts.append(make_box_mesh((0.0, 3.55, 0.0), (5.3, 0.36, 4.5)))

    stone_m = merge_meshes(stone_parts)
    wood_m = merge_meshes(wood_parts)
    verm_m = merge_meshes(verm_parts)
    roof_m = merge_meshes(roof_parts)
    glow_m = merge_meshes(glow_parts)

    builder = GLBBuilder()
    mat_stone = builder.add_material("shrine_stone", base_color=(0.56, 0.59, 0.60, 1.0), roughness=0.88)
    mat_wood = builder.add_material("shrine_wood", base_color=(0.74, 0.56, 0.38, 1.0), roughness=0.78)
    mat_verm = builder.add_material("shrine_vermilion", base_color=(0.86, 0.22, 0.17, 1.0), roughness=0.58)
    mat_roof = builder.add_material("shrine_roof", base_color=(0.20, 0.27, 0.36, 1.0), roughness=0.62, double_sided=True)
    mat_glow = builder.add_material("shrine_glow", base_color=(1.0, 0.90, 0.64, 1.0), emissive=(1.0, 0.72, 0.32), roughness=0.25)

    glb = builder.build_model("japanese_shrine", [
        {**stone_m, "material": mat_stone},
        {**wood_m, "material": mat_wood},
        {**verm_m, "material": mat_verm},
        {**roof_m, "material": mat_roof},
        {**glow_m, "material": mat_glow},
    ])
    with open(out_path, "wb") as f:
        f.write(glb)
    tris = sum(len(m["indices"]) // 3 for m in [stone_m, wood_m, verm_m, roof_m, glow_m])
    print(f"Generated {out_path}: {len(glb)/1024:.1f} KB, {tris:,} triangles")


# ===========================================================================
# 4. JAPANESE STONE LANTERN (Toro)
# ===========================================================================

def build_stone_lantern(out_path: str):
    """Sculpted weathered Japanese stone garden lantern (Kasuga / Yukimi Toro) with warm glowing core!"""
    # Revolve classic Toro silhouette from base -> shaft -> firebox pedestal -> flared curved roof -> lotus finial!
    profile = [
        # (y, r)
        (-0.35, 0.58),
        ( 0.00, 0.58),
        ( 0.24, 0.48),
        ( 0.34, 0.28),
        ( 0.46, 0.21),
        ( 1.25, 0.19),
        ( 1.38, 0.30),
        ( 1.52, 0.44),
        ( 1.64, 0.42),
    ]
    stone_parts = []
    # Lower pedestal + shaft
    pts_lo = np.array([[0.0, y, 0.0] for y, _ in profile])
    rads_lo = np.array([r for _, r in profile])
    stone_parts.append(make_tube_along_curve(pts_lo, rads_lo, n_theta=6, up_hint=np.array([0.0, 0.0, 1.0])))

    # 4 slim corner firebox stone pillars framing the warm glowing paper/flame window!
    for k in range(4):
        ang = k * (math.pi * 0.5) + math.pi * 0.25
        px, pz = math.cos(ang) * 0.29, math.sin(ang) * 0.29
        stone_parts.append(make_box_mesh((px, 1.96, pz), (0.09, 0.66, 0.09), rot_euler=(0, ang, 0)))

    # Wide curved hexagonal umbrella roof + lotus-bud finial (hoju)!
    roof_prof = [
        (2.26, 0.38),
        (2.34, 0.78),
        (2.44, 0.72),
        (2.68, 0.40),
        (2.84, 0.16),
        (2.96, 0.21),
        (3.12, 0.11),
        (3.24, 0.02),
    ]
    pts_hi = np.array([[0.0, y, 0.0] for y, _ in roof_prof])
    rads_hi = np.array([r for _, r in roof_prof])
    stone_parts.append(make_tube_along_curve(pts_hi, rads_hi, n_theta=6, up_hint=np.array([0.0, 0.0, 1.0])))

    # Glowing warm amber lantern core inside firebox
    glow = make_sphere(center=(0.0, 1.96, 0.0), radii=(0.24, 0.28, 0.24), n_lat=12, n_lon=14)
    stone = merge_meshes(stone_parts)

    builder = GLBBuilder()
    mat_stone = builder.add_material("toro_stone", base_color=(0.58, 0.61, 0.59, 1.0), roughness=0.90)
    mat_glow = builder.add_material("toro_flame", base_color=(1.0, 0.90, 0.62, 1.0), emissive=(1.0, 0.72, 0.26), roughness=0.2)
    glb = builder.build_model("stone_lantern", [
        {**stone, "material": mat_stone},
        {**glow, "material": mat_glow},
    ])
    with open(out_path, "wb") as f:
        f.write(glb)
    print(f"Generated {out_path}: {len(glb)/1024:.1f} KB, {(len(stone['indices'])+len(glow['indices']))//3:,} triangles")


# ===========================================================================
# 5. COASTAL JAPANESE SAKURA (CHERRY BLOSSOM) TREE
# ===========================================================================

def build_sakura_tree(out_path: str):
    """Windswept gnarled coastal Japanese sakura tree with anime layered blossom clouds!"""
    rng = np.random.default_rng(2028)
    wood_parts = []
    blossom_parts = []

    # Sculpt gnarled curving trunk
    t = np.linspace(0.0, 1.0, 14)
    trunk_pts = np.stack([
        0.55 * np.sin(t * math.pi * 0.85),
        4.2 * t,
        0.30 * np.cos(t * math.pi) - 0.30,
    ], axis=1)
    trunk_rads = lerp(0.46, 0.22, t ** 0.75) + 0.16 * np.exp(-t * 8.0)
    wood_parts.append(make_tube_along_curve(trunk_pts, trunk_rads, n_theta=12, up_hint=np.array([0.0, 0.0, 1.0])))

    # 5 graceful sweeping branches tipped with layered anime sakura blossom clouds!
    branch_dirs = [
        ( 1.9, 1.6,  0.8),
        (-1.8, 1.9,  0.9),
        ( 0.6, 2.3, -1.7),
        (-1.4, 1.5, -1.5),
        ( 0.2, 2.6,  0.4),
    ]
    top = trunk_pts[-1]
    for dx, dy, dz in branch_dirs:
        tb = np.linspace(0.0, 1.0, 10)
        b_pts = np.stack([
            top[0] + dx * tb,
            top[1] - 0.35 + dy * (tb ** 0.82),
            top[2] + dz * tb,
        ], axis=1)
        wood_parts.append(make_tube_along_curve(b_pts, lerp(0.20, 0.06, tb), n_theta=9, up_hint=np.array([0.0, 0.0, 1.0])))

        # Sculpt soft organic ruffled anime blossom puff clusters at branch tip!
        tip = b_pts[-1]
        for k in range(5):
            off = np.array([rng.uniform(-0.95, 0.95), rng.uniform(-0.35, 0.65), rng.uniform(-0.95, 0.95)])
            r_x = rng.uniform(0.85, 1.35)
            r_y = r_x * rng.uniform(0.62, 0.78)
            r_z = r_x * rng.uniform(0.88, 1.12)
            blossom_parts.append(make_sphere(center=tip + off, radii=(r_x, r_y, r_z), n_lat=12, n_lon=16))

    wood_m = merge_meshes(wood_parts)
    blos_m = merge_meshes(blossom_parts)

    builder = GLBBuilder()
    mat_wood = builder.add_material("sakura_bark", base_color=(0.34, 0.24, 0.22, 1.0), roughness=0.88)
    mat_blos = builder.add_material("sakura_blossom", base_color=(1.0, 0.77, 0.86, 1.0), roughness=0.72)
    glb = builder.build_model("sakura_tree", [
        {**wood_m, "material": mat_wood},
        {**blos_m, "material": mat_blos},
    ])
    with open(out_path, "wb") as f:
        f.write(glb)
    print(f"Generated {out_path}: {len(glb)/1024:.1f} KB, {(len(wood_m['indices'])+len(blos_m['indices']))//3:,} triangles")


# ===========================================================================
# 6. JAPANESE SEASIDE WOODEN PIER + HANGING CHOCHIN LANTERN
# ===========================================================================

def build_wooden_pier(out_path: str):
    """Weathered Japanese timber fishing pier with pilings, deck planks & warm glowing lantern!"""
    wood_parts = []
    dark_parts = []
    glow_parts = []

    length = 11.5
    width = 2.8
    deck_y = 0.85

    # Two long stringer support beams
    for sx in (-1.05, 1.05):
        wood_parts.append(make_box_mesh((sx, deck_y - 0.16, length * 0.5), (0.20, 0.22, length)))

    # Individual weathered deck planks!
    n_planks = 26
    for i in range(n_planks):
        z = (i + 0.5) * (length / n_planks)
        jitter = math.sin(i * 2.7) * 0.04
        wood_parts.append(make_box_mesh((jitter, deck_y, z), (width, 0.10, (length / n_planks) * 0.86)))

    # 8 rustic wooden pilings descending deep below waves (-5.5m) with weathered mooring tops!
    for pz in (1.2, 4.4, 7.6, 10.8):
        for sx in (-1.28, 1.28):
            h_top = deck_y + (0.95 if pz > 10.0 else 0.65)
            pts = np.array([[sx, -5.5, pz], [sx, h_top, pz]])
            dark_parts.append(make_tube_along_curve(pts, np.array([0.20, 0.17]), n_theta=10, up_hint=np.array([0.0, 0.0, 1.0])))

    # Tall traditional wooden lantern post at pier end with hanging glowing red-gold Chochin paper lantern!
    post_x, post_z = 1.28, 10.8
    dark_parts.append(make_box_mesh((post_x, deck_y + 1.85, post_z), (0.18, 3.7, 0.18)))
    dark_parts.append(make_box_mesh((post_x - 0.45, deck_y + 3.45, post_z), (1.1, 0.14, 0.14)))
    # Hanging lantern caps + warm glowing oval body
    dark_parts.append(make_sphere(center=(post_x - 0.85, deck_y + 3.12, post_z), radii=(0.14, 0.06, 0.14), n_lat=8, n_lon=12))
    dark_parts.append(make_sphere(center=(post_x - 0.85, deck_y + 2.48, post_z), radii=(0.14, 0.06, 0.14), n_lat=8, n_lon=12))
    glow_parts.append(make_sphere(center=(post_x - 0.85, deck_y + 2.80, post_z), radii=(0.24, 0.34, 0.24), n_lat=14, n_lon=16))

    wood_m = merge_meshes(wood_parts)
    dark_m = merge_meshes(dark_parts)
    glow_m = merge_meshes(glow_parts)

    builder = GLBBuilder()
    mat_wood = builder.add_material("pier_planks", base_color=(0.66, 0.52, 0.38, 1.0), roughness=0.86)
    mat_dark = builder.add_material("pier_posts", base_color=(0.36, 0.28, 0.22, 1.0), roughness=0.88)
    mat_glow = builder.add_material("chochin_glow", base_color=(1.0, 0.72, 0.42, 1.0), emissive=(1.0, 0.56, 0.22), roughness=0.25)

    glb = builder.build_model("wooden_pier", [
        {**wood_m, "material": mat_wood},
        {**dark_m, "material": mat_dark},
        {**glow_m, "material": mat_glow},
    ])
    with open(out_path, "wb") as f:
        f.write(glb)
    tris = sum(len(m["indices"]) // 3 for m in [wood_m, dark_m, glow_m])
    print(f"Generated {out_path}: {len(glb)/1024:.1f} KB, {tris:,} triangles")


# ===========================================================================
# 7. BIOLUMINESCENT DEEP-TRENCH TUBE & CRYSTAL CORAL
# ===========================================================================

def build_deep_glow_coral(out_path: str):
    """Luminous abyssal organ-pipe / crystal-tipped tube coral cluster for the -20m..-36m deep trench!"""
    rng = np.random.default_rng(9090)
    stalks = []
    tips = []

    for i in range(11):
        ang = i * 2.39996
        rad = 0.14 + math.sqrt(i) * 0.24
        bx, bz = math.cos(ang) * rad, math.sin(ang) * rad
        h = rng.uniform(1.3, 3.2)
        bend_x = math.cos(ang) * rng.uniform(0.25, 0.75)
        bend_z = math.sin(ang) * rng.uniform(0.25, 0.75)
        t = np.linspace(0.0, 1.0, 12)
        pts = np.stack([
            bx + bend_x * (t ** 1.4),
            h * t,
            bz + bend_z * (t ** 1.4),
        ], axis=1)
        r0 = rng.uniform(0.14, 0.22)
        rads = lerp(r0, r0 * 0.72, t) * (1.0 + 0.16 * smoothstep(0.75, 1.0, t))
        stalks.append(make_tube_along_curve(pts, rads, n_theta=12, up_hint=np.array([0.0, 0.0, 1.0])))
        # Luminous glowing anemone bulb crown at top of each abyssal tube!
        tips.append(make_sphere(center=pts[-1] + np.array([0, 0.06, 0]), radii=(rads[-1] * 1.18, rads[-1] * 0.95, rads[-1] * 1.18), n_lat=10, n_lon=14))

    stalk_m = merge_meshes(stalks)
    tip_m = merge_meshes(tips)

    builder = GLBBuilder()
    mat_stalk = builder.add_material("abyss_stalk", base_color=(0.24, 0.22, 0.46, 1.0), roughness=0.72)
    mat_tip = builder.add_material("abyss_glow", base_color=(0.38, 0.96, 1.0, 1.0), emissive=(0.28, 0.88, 1.0), roughness=0.22)
    glb = builder.build_model("deep_glow_coral", [
        {**stalk_m, "material": mat_stalk},
        {**tip_m, "material": mat_tip},
    ])
    with open(out_path, "wb") as f:
        f.write(glb)
    print(f"Generated {out_path}: {len(glb)/1024:.1f} KB, {(len(stalk_m['indices'])+len(tip_m['indices']))//3:,} triangles")


if __name__ == "__main__":
    out_dir = "/home/yuki/antigravity/yuki_game/public/models"
    os.makedirs(out_dir, exist_ok=True)
    build_palm_tree(os.path.join(out_dir, "palm_tree_a.glb"), height=8.8, lean_x=2.2, lean_z=0.6, seed=101)
    build_palm_tree(os.path.join(out_dir, "palm_tree_b.glb"), height=7.2, lean_x=2.8, lean_z=-0.9, seed=202)
    build_japanese_torii(os.path.join(out_dir, "japanese_torii.glb"))
    build_japanese_shrine(os.path.join(out_dir, "japanese_shrine.glb"))
    build_stone_lantern(os.path.join(out_dir, "stone_lantern.glb"))
    build_sakura_tree(os.path.join(out_dir, "sakura_tree.glb"))
    build_wooden_pier(os.path.join(out_dir, "wooden_pier.glb"))
    build_deep_glow_coral(os.path.join(out_dir, "deep_glow_coral.glb"))
