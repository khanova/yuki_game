"""
Sculpted 3D GLB Model for the Relativity Wormhole Sea-Cave ("Einstein-Rosen / Morris-Thorne Grotto")!
Outputs: public/models/wormhole_cave.glb

- Watertight organic volumetric SDF + Surface-Nets coastal basalt island rooted down to y = -28.5m
- Wide submerged arched underwater tunnel (+Z) framed with glowing violet-cyan Cherenkov crystals
- Grand vaulted submarine-accessible cavern chamber (floor -9.6m .. vaulted dome +6.8m) centered
  at local (0, -2.4, -1.2) to house the ray-traced Morris-Thorne Traversable Wormhole!
- Exact SDF is mirrored 1:1 in src/world/wormholeCave.ts for centimeter-exact collision & camera clamping.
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
    compute_smooth_normals,
    make_tube_along_curve,
    merge_meshes,
)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def eval_wormhole_cave_sdf(x, y, z):
    """
    Exact 3D Signed Distance Function (mirrored 1:1 in src/world/wormholeCave.ts):
      < 0 : inside solid coastal basalt rock
      > 0 : open ocean water / submerged arched tunnel / grand vaulted wormhole cavern
    """
    # 1. Exterior multi-peaked volcanic sea-island rooted down to y = -28.5m
    r_main = np.hypot((x - 0.5) / 21.5, (z + 1.0) / 21.5)
    h_main = -28.0 + 41.5 * np.exp(-r_main * r_main * 0.88)

    r_nw = np.hypot((x + 9.2) / 14.0, (z + 3.5) / 14.0)
    h_nw = -28.0 + 36.8 * np.exp(-r_nw * r_nw * 1.04)

    r_ne = np.hypot((x - 9.8) / 14.2, (z - 2.0) / 14.2)
    h_ne = -28.0 + 37.2 * np.exp(-r_ne * r_ne * 1.02)

    r_front = np.hypot(x / 15.2, (z - 9.5) / 12.0)
    h_front = -28.0 + 35.5 * np.exp(-r_front * r_front * 1.06)

    mountain_top = smax(smax(h_main, h_nw, 3.4), smax(h_ne, h_front, 3.4), 3.8)
    ext_crag_scale = 1.0 - 0.70 * smoothstep(0.0, 3.8, y)
    crag_ext = (
        1.02 * np.sin(x * 0.25 - z * 0.21) * np.cos(z * 0.26 + y * 0.15)
        + 0.56 * np.sin(x * 0.54 + y * 0.34 - z * 0.42)
        + 0.34 * np.cos(y * 0.82 - x * 0.24)
    ) * ext_crag_scale

    d_mountain = (y - (mountain_top + crag_ext * 0.82)) * 0.72
    r_bound = np.hypot(x, z) - 24.5
    d_mountain = smax(d_mountain, r_bound, 2.4)
    d_mountain = smax(d_mountain, -27.5 - y, 1.5)

    # 2. Grand completely submerged vaulted Wormhole Chamber (floor ~ -14.8m, solid basalt ceiling ~ -1.8m!)
    #    100% below y = 0 ocean surface so ZERO flat waterline cuts across the cavern roof!
    cy = -8.3
    cz = -1.2
    rx_c = 10.6 + 0.65 * np.sin(np.arctan2(x, z - cz) * 3.0 + 0.9)
    rz_c = 10.4
    ry_c = np.where(y >= cy, 6.4, 6.6)
    cavern_noise = (
        0.48 * np.sin(x * 0.46 + y * 0.40) * np.cos(z * 0.48 - y * 0.32)
        + 0.22 * np.sin(x * 1.02 - z * 0.92 + y * 0.70)
    )

    d_cavern = (
        np.sqrt((x / rx_c) ** 2 + ((y - cy) / ry_c) ** 2 + ((z - cz) / rz_c) ** 2) - 1.0
    ) * 8.2 + cavern_noise

    # 3. Wide grand submerged entrance archway (+Z cliff face, y = -11.8m .. -3.4m — effortless to swim through!)
    t_z = np.clip((z - 4.8) / 19.0, 0.0, 1.0)
    tun_cx = -0.65 * np.sin(t_z * np.pi)
    flare = 1.0 + 0.34 * smoothstep(0.48, 1.0, t_z)
    tun_rx = 5.40 * flare
    tun_cy = -7.6
    tun_ry = 4.15 * (1.0 + 0.14 * smoothstep(0.55, 1.0, t_z))
    tun_cross = (np.hypot((x - tun_cx) / tun_rx, (y - tun_cy) / tun_ry) - 1.0) * 3.8
    tun_len = np.maximum(4.0 - z, z - 27.5)
    d_tunnel = np.maximum(tun_cross, tun_len) + cavern_noise * 0.50

    d_void = smin(d_cavern, d_tunnel, 2.4)
    return smax(d_mountain, -d_void, 1.45)


def extract_surface_net(sdf, xs, ys, zs):
    nx, ny, nz = sdf.shape
    inside = sdf < 0.0

    c000 = inside[:-1, :-1, :-1]
    c100 = inside[1:,  :-1, :-1]
    c010 = inside[:-1, 1:,  :-1]
    c110 = inside[1:,  1:,  :-1]
    c001 = inside[:-1, :-1, 1:]
    c101 = inside[1:,  :-1, 1:]
    c011 = inside[:-1, 1:,  1:]
    c111 = inside[1:,  1:,  1:]

    cnt = c000.astype(np.int8) + c100 + c010 + c110 + c001 + c101 + c011 + c111
    active = (cnt > 0) & (cnt < 8)
    ai, aj, ak = np.nonzero(active)
    num_verts = len(ai)

    cell_to_vert = np.full((nx - 1, ny - 1, nz - 1), -1, dtype=np.int32)
    cell_to_vert[ai, aj, ak] = np.arange(num_verts, dtype=np.int32)

    vx = np.zeros(num_verts, dtype=np.float64)
    vy = np.zeros(num_verts, dtype=np.float64)
    vz = np.zeros(num_verts, dtype=np.float64)
    ecnt = np.zeros(num_verts, dtype=np.float64)

    edges = [
        ((0,0,0),(1,0,0)), ((0,1,0),(1,1,0)), ((0,0,1),(1,0,1)), ((0,1,1),(1,1,1)),
        ((0,0,0),(0,1,0)), ((1,0,0),(1,1,0)), ((0,0,1),(0,1,1)), ((1,0,1),(1,1,1)),
        ((0,0,0),(0,0,1)), ((1,0,0),(1,0,1)), ((0,1,0),(0,1,1)), ((1,1,0),(1,1,1)),
    ]
    for (o1x, o1y, o1z), (o2x, o2y, o2z) in edges:
        v1 = sdf[ai + o1x, aj + o1y, ak + o1z]
        v2 = sdf[ai + o2x, aj + o2y, ak + o2z]
        cross = (v1 < 0.0) != (v2 < 0.0)
        if not np.any(cross):
            continue
        t = np.where(cross, v1 / np.where(cross, v1 - v2, 1.0), 0.0)
        t = np.clip(t, 0.0, 1.0)
        px = xs[ai + o1x] * (1.0 - t) + xs[ai + o2x] * t
        py = ys[aj + o1y] * (1.0 - t) + ys[aj + o2y] * t
        pz = zs[ak + o1z] * (1.0 - t) + zs[ak + o2z] * t
        vx += np.where(cross, px, 0.0)
        vy += np.where(cross, py, 0.0)
        vz += np.where(cross, pz, 0.0)
        ecnt += cross.astype(np.float64)

    ecnt = np.maximum(ecnt, 1.0)
    verts = np.stack([vx / ecnt, vy / ecnt, vz / ecnt], axis=1)

    tris = []

    def add_quads(q0, q1, q2, q3, flip_mask):
        a0 = q0
        a1 = np.where(flip_mask, q3, q1)
        a2 = q2
        a3 = np.where(flip_mask, q1, q3)
        tris.append(np.stack([a0, a1, a2], axis=1))
        tris.append(np.stack([a0, a2, a3], axis=1))

    ex_a = inside[:-1, 1:-1, 1:-1]
    ex_b = inside[1:,  1:-1, 1:-1]
    ei, ej, ek = np.nonzero(ex_a != ex_b)
    if len(ei) > 0:
        j0, k0 = ej + 1, ek + 1
        add_quads(
            cell_to_vert[ei, j0 - 1, k0 - 1],
            cell_to_vert[ei, j0,     k0 - 1],
            cell_to_vert[ei, j0,     k0    ],
            cell_to_vert[ei, j0 - 1, k0    ],
            ~ex_a[ei, ej, ek],
        )

    ey_a = inside[1:-1, :-1, 1:-1]
    ey_b = inside[1:-1, 1:,  1:-1]
    ei, ej, ek = np.nonzero(ey_a != ey_b)
    if len(ei) > 0:
        i0, k0 = ei + 1, ek + 1
        add_quads(
            cell_to_vert[i0 - 1, ej, k0 - 1],
            cell_to_vert[i0 - 1, ej, k0    ],
            cell_to_vert[i0,     ej, k0    ],
            cell_to_vert[i0,     ej, k0 - 1],
            ~ey_a[ei, ej, ek],
        )

    ez_a = inside[1:-1, 1:-1, :-1]
    ez_b = inside[1:-1, 1:-1, 1: ]
    ei, ej, ek = np.nonzero(ez_a != ez_b)
    if len(ei) > 0:
        i0, j0 = ei + 1, ej + 1
        add_quads(
            cell_to_vert[i0 - 1, j0 - 1, ek],
            cell_to_vert[i0,     j0 - 1, ek],
            cell_to_vert[i0,     j0,     ek],
            cell_to_vert[i0 - 1, j0,     ek],
            ~ez_a[ei, ej, ek],
        )

    faces = np.concatenate(tris, axis=0).astype(np.uint32)

    n_v = len(verts)
    for lam in (0.42, -0.36, 0.35, -0.30):
        accum = np.zeros_like(verts)
        deg = np.zeros(n_v, dtype=np.float64)
        for u_i, v_i in ((0, 1), (1, 2), (2, 0)):
            a = faces[:, u_i]
            b = faces[:, v_i]
            np.add.at(accum, a, verts[b])
            np.add.at(accum, b, verts[a])
            np.add.at(deg, a, 1.0)
            np.add.at(deg, b, 1.0)
        avg = accum / np.maximum(deg[:, None], 1.0)
        verts = verts + lam * (avg - verts)

    pos = verts.astype(np.float32)
    idx = faces.reshape(-1)
    nrm = compute_smooth_normals(pos, idx)

    eps = 0.25
    gx = eval_wormhole_cave_sdf(verts[:, 0] + eps, verts[:, 1], verts[:, 2]) - eval_wormhole_cave_sdf(verts[:, 0] - eps, verts[:, 1], verts[:, 2])
    gy = eval_wormhole_cave_sdf(verts[:, 0], verts[:, 1] + eps, verts[:, 2]) - eval_wormhole_cave_sdf(verts[:, 0], verts[:, 1] - eps, verts[:, 2])
    gz = eval_wormhole_cave_sdf(verts[:, 0], verts[:, 1], verts[:, 2] + eps) - eval_wormhole_cave_sdf(verts[:, 0], verts[:, 1], verts[:, 2] - eps)
    if np.mean(nrm[:, 0] * gx + nrm[:, 1] * gy + nrm[:, 2] * gz) < 0:
        faces = faces[:, [0, 2, 1]]
        nrm = -nrm

    return pos, nrm, faces


def paint_basalt_texture(size: int = 512) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    v = yy / size
    fbm1 = tileable_fbm(size, size, octaves=4, seed=617, scale=6.0) - 0.5
    fbm2 = tileable_fbm(size, size, octaves=3, seed=733, scale=18.0) - 0.5
    strata = np.sin(v * 22.0 + fbm1 * 5.0) * 0.5 + 0.5

    dark = np.array([48.0, 54.0, 74.0], dtype=np.float32)
    mid = np.array([86.0, 94.0, 114.0], dtype=np.float32)
    warm = np.array([124.0, 114.0, 108.0], dtype=np.float32)

    rgb = lerp(dark[None, None, :], mid[None, None, :], np.clip(0.32 + strata * 0.46 + fbm2 * 0.30, 0, 1)[:, :, None])
    rgb = lerp(rgb, warm[None, None, :], np.clip(smoothstep(0.54, 0.90, fbm1 + 0.5) * 0.35, 0, 1)[:, :, None])

    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def build_wormhole_cave(out_path: str):
    rng = np.random.default_rng(198805)  # Morris & Thorne 1988!

    xs = np.linspace(-26.5, 26.5, 92)
    ys = np.linspace(-28.5, 16.0, 74)
    zs = np.linspace(-26.5, 26.5, 92)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    sdf = eval_wormhole_cave_sdf(X, Y, Z)
    pos, nrm, faces = extract_surface_net(sdf, xs, ys, zs)

    uvs = np.stack([
        (pos[:, 0] * 0.13 + pos[:, 1] * 0.065),
        (pos[:, 2] * 0.13 + pos[:, 1] * 0.115),
    ], axis=1).astype(np.float32)

    rock_mesh = {
        "positions": pos.astype(np.float32),
        "normals": nrm.astype(np.float32),
        "uvs": uvs.astype(np.float32),
        "indices": faces.reshape(-1).astype(np.uint32),
    }

    def sdf_pt(px, py, pz):
        return float(eval_wormhole_cave_sdf(np.array([px]), np.array([py]), np.array([pz]))[0])

    def find_rock_surface(ox, oy, oz, dx, dy, dz, max_dist=13.0, step=0.14):
        d_len = math.sqrt(dx * dx + dy * dy + dz * dz)
        if d_len < 1e-6:
            return None
        ux, uy, uz = dx / d_len, dy / d_len, dz / d_len
        prev_d = sdf_pt(ox, oy, oz)
        for s in np.arange(step, max_dist, step):
            px, py, pz = ox + ux * s, oy + uy * s, oz + uz * s
            cur_d = sdf_pt(px, py, pz)
            if prev_d > 0.0 and cur_d <= 0.0:
                frac = prev_d / max(prev_d - cur_d, 1e-6)
                t = (s - step) + frac * step
                return (ox + ux * t, oy + uy * t, oz + uz * t, ux, uy, uz)
            prev_d = cur_d
        return None

    # Vault stalactites cleanly framing the submerged basalt dome (clear of central wormhole sphere!)
    stalactites = []
    for k in range(20):
        ang = (k / 20.0) * math.pi * 2.0 + rng.uniform(-0.12, 0.12)
        rad = rng.uniform(3.6, 7.0)
        sx = math.sin(ang) * rad
        sz = -1.2 + math.cos(ang) * rad
        hit = find_rock_surface(sx, -6.0, sz, 0.0, 1.0, 0.0, max_dist=8.0, step=0.12)
        if hit is None:
            continue
        rx, ry, rz, _, _, _ = hit
        if ry < -3.6 or sdf_pt(rx, ry + 1.35, rz) > -0.45:
            continue
        length = rng.uniform(0.85, 1.85)
        pts = np.array([
            [rx, ry + 1.4, rz],
            [rx + rng.uniform(-0.05, 0.05), ry - length * 0.48, rz + rng.uniform(-0.05, 0.05)],
            [rx, ry - length, rz],
        ])
        rads = np.array([rng.uniform(0.32, 0.48), rng.uniform(0.15, 0.24), 0.028])
        stalactites.append(
            make_tube_along_curve(pts, rads, n_theta=7, cap_start=True, cap_end=True, up_hint=np.array([1.0, 0.0, 0.0]))
        )

    rock_full = merge_meshes([rock_mesh] + stalactites)

    # Relativistic Cherenkov blue-violet crystals ringing the tunnel entrance & vaulted interior!
    crystal_parts = []

    def add_crystal_cluster(cx, cy, cz, scale=1.0, n_shards=5, grow_dir=(0.0, 1.0, 0.0)):
        gd = np.array(grow_dir, dtype=np.float64)
        gd /= max(np.linalg.norm(gd), 1e-6)
        up_h = np.array([0.0, 1.0, 0.0]) if abs(gd[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        side1 = np.cross(gd, up_h)
        side1 /= max(np.linalg.norm(side1), 1e-6)
        side2 = np.cross(gd, side1)
        for s in range(n_shards):
            a = s * (math.pi * 2.0 / n_shards) + rng.uniform(-0.30, 0.30)
            spread = rng.uniform(0.18, 0.40)
            h_c = rng.uniform(0.70, 1.45) * scale
            r_c = rng.uniform(0.11, 0.18) * scale
            axis = gd + (math.cos(a) * side1 + math.sin(a) * side2) * spread
            axis /= np.linalg.norm(axis)
            base = np.array([cx, cy, cz]) - gd * (0.45 * scale)
            pts = np.array([base, base + axis * (h_c * 0.72), base + axis * h_c])
            crystal_parts.append(
                make_tube_along_curve(pts, np.array([r_c, r_c * 0.78, 0.015]), n_theta=6, cap_start=True, cap_end=True, up_hint=side1)
            )

    # Submerged tunnel beacon crystals (super visible from Central Lagoon!)
    for tz, sc, nsh in [(19.5, 1.50, 5), (13.8, 1.25, 5), (8.6, 1.05, 4)]:
        t_norm = max(0.0, min(1.0, (tz - 4.8) / 19.0))
        tcx = -0.65 * math.sin(t_norm * math.pi)
        for side in (-1.0, 1.0):
            hit = find_rock_surface(tcx, -7.8, tz, side * 0.92, -0.34, 0.0, max_dist=10.5, step=0.14)
            if hit is not None:
                hx, hy, hz, ux, uy, uz = hit
                add_crystal_cluster(hx + ux * 0.32, hy + uy * 0.32, hz + uz * 0.32,
                                    scale=sc, n_shards=nsh, grow_dir=(-ux * 0.58, 0.80, 0.12))

    # Interior cosmic cavern crystals firmly embedded into solid submerged basalt walls!
    for ang_deg, cy_c, sc in [
        (-155, -8.5, 1.35), (-115, -9.2, 1.40), (-75, -7.8, 1.25), (-45, -6.5, 1.15),
        (45, -6.5, 1.15), (75, -7.8, 1.25), (115, -9.2, 1.40), (155, -8.5, 1.35),
        (180, -9.4, 1.50), (-135, -5.8, 1.15), (135, -5.8, 1.15),
    ]:
        th = math.radians(ang_deg)
        ox, oz = 0.0, -1.2
        hit = find_rock_surface(ox, cy_c, oz, math.sin(th), 0.0, math.cos(th), max_dist=14.5, step=0.14)
        if hit is not None:
            hx, hy, hz, ux, uy, uz = hit
            if sdf_pt(hx + ux * 0.45, hy, hz + uz * 0.45) < -0.25:
                add_crystal_cluster(hx + ux * 0.18, hy, hz + uz * 0.18,
                                    scale=sc, n_shards=5, grow_dir=(-ux * 0.72, 0.68, -uz * 0.72))

    crystal_mesh = merge_meshes(crystal_parts)

    builder = GLBBuilder()
    rock_tex = builder.add_texture_pil(paint_basalt_texture(512))
    mat_rock = builder.add_material("wormhole_cave_rock", texture_idx=rock_tex, roughness=0.88)
    mat_crystal = builder.add_material(
        "wormhole_crystal_glow",
        base_color=(0.56, 0.78, 1.0, 1.0),
        emissive=(0.45, 0.62, 1.0),
        roughness=0.18,
    )

    prims = [
        {**rock_full, "material": mat_rock},
        {**crystal_mesh, "material": mat_crystal},
    ]

    glb = builder.build_model("wormhole_cave", prims)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(glb)
    tris = sum(len(p["indices"]) // 3 for p in prims)
    print(f"Generated WORMHOLE CAVE {out_path}: {len(glb)/1024:.1f} KB, {tris:,} triangles")


if __name__ == "__main__":
    build_wormhole_cave("/home/yuki/antigravity/yuki_game/public/models/wormhole_cave.glb")
