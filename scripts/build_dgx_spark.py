"""
Sculpted 3D GLB Models for the Secret Underwater Sea-Cave ("Spark Grotto") & NVIDIA DGX Spark!
1. public/models/dgx_spark.glb
   - Faithful NVIDIA DGX Spark Founders Edition desktop AI supercomputer (exact 150x150x50.5mm
     3:3:1 aspect ratio, scaled to 1.06m x 0.365m x 1.06m hero scale on the dry cave rock shelf).
   - Bright brushed champagne-gold anodized metal enclosure with chamfered edges & dark graphite trim.
   - Procedural porous gold metal-foam front grill texture, enterprise-DGX mini rack-handle ears
     with recessed oval finger cutouts, crisp black front nameplate with NVIDIA green emblem &
     "DGX SPARK" lettering, pulsing green status LED (`dgx_led`), and full rear I/O panel.
2. public/models/spark_cave.glb
   - True 100% watertight, organic volumetric SDF + Surface-Nets Volcanic Sea-Mountain Cave!
   - Exterior: Wide, irregular, rugged multi-peaked volcanic sea-mountain rooted all the way down
     to y = -29m (ZERO floating bottom gap!), crowned with lush BotW coastal grass on upper sunlit
     cliff ledges (ZERO cylinder silhouette!).
   - Submerged Tunnel: Wide, natural arched underwater cave tunnel (y = -8.4m..-2.1m) carved through
     the submerged cliff face (+Z) with glowing emerald-aqua guide crystals.
   - Enclosed Cavern Air Pocket: Completely roofed vaulted rocky cavern (y = -8.4m .. +6.6m) with
     calm sheltered cave pool below y = 0, genuine dry air pocket above y = 0, hanging stalactites,
     luminous cave crystals, and a seamless dry volcanic rock shelf rising out of the back cavern
     wall to y = +1.25m where the NVIDIA DGX Spark sits high and dry!
"""

import math
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from glb_writer import GLBBuilder
from sculpt_utils import (
    smoothstep,
    lerp,
    tileable_fbm,
    compute_smooth_normals,
    make_tube_along_curve,
    merge_meshes,
)


def make_box(center, size, rot_euler=(0.0, 0.0, 0.0), taper_top=(1.0, 1.0)) -> dict:
    """Clean hard-edged architectural box with per-face UVs & outward normals."""
    sx, sy, sz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    tx, tz = taper_top
    corners = np.array([
        [-sx, -sy, -sz],
        [ sx, -sy, -sz],
        [ sx, -sy,  sz],
        [-sx, -sy,  sz],
        [-sx * tx,  sy, -sz * tz],
        [ sx * tx,  sy, -sz * tz],
        [ sx * tx,  sy,  sz * tz],
        [-sx * tx,  sy,  sz * tz],
    ], dtype=np.float64)

    faces = [
        ([0, 1, 2, 3], [0, -1, 0]),  # bottom (-Y)
        ([4, 7, 6, 5], [0,  1, 0]),  # top (+Y)
        ([3, 2, 6, 7], [0,  0, 1]),  # front (+Z)
        ([1, 0, 4, 5], [0,  0,-1]),  # back (-Z)
        ([2, 1, 5, 6], [1,  0, 0]),  # right (+X)
        ([0, 3, 7, 4], [-1, 0, 0]),  # left (-X)
    ]
    rx, ry, rz = rot_euler
    cx, sx_r = math.cos(rx), math.sin(rx)
    cy, sy_r = math.cos(ry), math.sin(ry)
    cz, sz_r = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx_r], [0, sx_r, cx]])
    Ry = np.array([[cy, 0, sy_r], [0, 1, 0], [-sy_r, 0, cy]])
    Rz = np.array([[cz, -sz_r, 0], [sz_r, cz, 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    c_arr = np.asarray(center, dtype=np.float64)

    pos_list, nrm_list, uv_list, idx_list = [], [], [], []
    base_v = 0
    for f_idx, f_nrm in faces:
        pts = corners[f_idx] @ R.T + c_arr
        n = np.asarray(f_nrm, dtype=np.float64) @ R.T
        # Verify strictly outward CCW triangle winding!
        geo_n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        assert float(np.dot(geo_n, n)) > 0.0, f"Inverted box face winding for normal {f_nrm}"
        for k, p in enumerate(pts):
            pos_list.append(p)
            nrm_list.append(n)
            uv_list.append([(k == 1 or k == 2) * 1.0, (k == 2 or k == 3) * 1.0])
        idx_list.extend([base_v, base_v + 1, base_v + 2, base_v, base_v + 2, base_v + 3])
        base_v += 4

    return {
        "positions": np.asarray(pos_list, dtype=np.float32),
        "normals": np.asarray(nrm_list, dtype=np.float32),
        "uvs": np.asarray(uv_list, dtype=np.float32),
        "indices": np.asarray(idx_list, dtype=np.uint32),
    }


def make_quad_front(center, width, height, normal_z=1.0) -> dict:
    """Single crisp front-facing quad with exact [0,1]x[0,1] UVs (top-left = (0,0) for PIL!)."""
    cx, cy, cz = center
    hw, hh = width * 0.5, height * 0.5
    if normal_z > 0:
        pts = np.array([
            [cx - hw, cy - hh, cz],
            [cx + hw, cy - hh, cz],
            [cx + hw, cy + hh, cz],
            [cx - hw, cy + hh, cz],
        ], dtype=np.float32)
        uvs = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        nrm = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (4, 1))
    else:
        pts = np.array([
            [cx + hw, cy - hh, cz],
            [cx - hw, cy - hh, cz],
            [cx - hw, cy + hh, cz],
            [cx + hw, cy + hh, cz],
        ], dtype=np.float32)
        uvs = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        nrm = np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (4, 1))
    return {"positions": pts, "normals": nrm, "uvs": uvs, "indices": idx}


# ===========================================================================
# 1. NVIDIA DGX SPARK FOUNDERS EDITION 3D MODEL
# ===========================================================================

def paint_dgx_gold_metal_texture(size: int = 512) -> Image.Image:
    """Bright brushed champagne-gold anodized metal finish so it gleams crisply under BotW cel-shading!"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size
    fbm = tileable_fbm(size, size, octaves=3, seed=101, scale=6.0) - 0.5
    brush = tileable_fbm(size, size, octaves=2, seed=202, scale=42.0) - 0.5
    streak = np.sin(v * 320.0 + fbm * 4.0) * 0.5 + 0.5

    base = np.array([238.0, 210.0, 146.0], dtype=np.float32)
    hi = np.array([254.0, 236.0, 186.0], dtype=np.float32)
    lo = np.array([216.0, 184.0, 120.0], dtype=np.float32)

    t = np.clip(0.58 + fbm * 0.28 + brush * 0.12 + (streak - 0.5) * 0.06, 0.0, 1.0)
    rgb = lerp(lo[None, None, :], hi[None, None, :], t[:, :, None])
    edge = np.minimum(np.minimum(u, 1.0 - u), np.minimum(v, 1.0 - v))
    bevel = smoothstep(0.0, 0.025, edge)
    rgb = lerp(base * 0.80, rgb, bevel[:, :, None])

    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def paint_dgx_front_grill_texture(width: int = 1024, height: int = 384) -> Image.Image:
    """
    Signature NVIDIA DGX Spark Founders Edition front faceplate:
    - Interconnected champagne-gold porous metal-foam lattice surrounding dark airflow pores
    - Sleek matte black center-left NVIDIA badge with iconic green emblem + DGX SPARK lettering
    """
    rng = np.random.default_rng(2026)
    gx, gy = 30, 11
    pts_x = (np.arange(gx)[:, None] + rng.uniform(0.18, 0.82, (gx, gy))) / gx
    pts_y = (np.arange(gy)[None, :] + rng.uniform(0.18, 0.82, (gx, gy))) / gy

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = xx / width
    v = yy / height

    aspect = width / height
    d1 = np.full((height, width), 10.0, dtype=np.float32)
    d2 = np.full((height, width), 10.0, dtype=np.float32)
    cx_idx = np.clip((u * gx).astype(np.int32), 0, gx - 1)
    cy_idx = np.clip((v * gy).astype(np.int32), 0, gy - 1)

    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            nx = (cx_idx + ox) % gx
            ny = (cy_idx + oy) % gy
            px = pts_x[nx, ny] + (cx_idx + ox - nx) / gx
            py = pts_y[nx, ny] + (cy_idx + oy - ny) / gy
            du = (u - px) * aspect
            dv = v - py
            dist = np.sqrt(du * du + dv * dv)
            closer = dist < d1
            d2 = np.where(closer, d1, np.minimum(d2, dist))
            d1 = np.where(closer, dist, d1)

    edge_dist = d2 - d1
    ridge = 1.0 - smoothstep(0.010, 0.034, edge_dist)
    sub_ridge = (1.0 - smoothstep(0.024, 0.052, edge_dist)) * 0.42
    web = np.clip(np.maximum(ridge, sub_ridge), 0.0, 1.0)

    sheen = 0.5 + 0.5 * np.sin((u * 2.4 + v * 1.2) * np.pi)
    cavity_col = np.array([42.0, 35.0, 22.0], dtype=np.float32)
    gold_mid = np.array([224.0, 190.0, 118.0], dtype=np.float32)
    gold_hi = np.array([254.0, 234.0, 174.0], dtype=np.float32)
    ridge_col = lerp(gold_mid[None, None, :], gold_hi[None, None, :], (sheen * 0.65 + ridge * 0.30)[:, :, None])

    rgb = lerp(cavity_col[None, None, :], ridge_col, web[:, :, None])
    border = np.minimum(np.minimum(u * 2.2, (1.0 - u) * 2.2), np.minimum(v, 1.0 - v))
    frame_mask = 1.0 - smoothstep(0.025, 0.055, border)
    rgb = lerp(rgb, gold_mid[None, None, :] * 0.85, frame_mask[:, :, None])

    arr = np.zeros((height, width, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    img = Image.fromarray(arr, mode="RGBA")
    draw = ImageDraw.Draw(img)

    bx0, by0, bx1, by1 = int(width * 0.08), int(height * 0.31), int(width * 0.47), int(height * 0.69)
    draw.rounded_rectangle([bx0 - 4, by0 - 4, bx1 + 4, by1 + 4], radius=14, fill=(172, 144, 88, 255))
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=11, fill=(18, 21, 24, 255))

    gx0, gy0 = bx0 + 18, by0 + 18
    gs = (by1 - by0) - 36
    draw.rounded_rectangle([gx0, gy0, gx0 + gs, gy0 + gs], radius=8, fill=(118, 185, 0, 255))
    ec_x, ec_y = gx0 + gs // 2, gy0 + gs // 2
    draw.arc([gx0 + 9, gy0 + 14, gx0 + gs - 9, gy0 + gs - 14], start=195, end=355, fill=(246, 255, 240, 255), width=6)
    draw.arc([gx0 + 16, gy0 + 22, gx0 + gs - 14, gy0 + gs - 18], start=15, end=195, fill=(246, 255, 240, 255), width=5)
    draw.ellipse([ec_x - 8, ec_y - 7, ec_x + 8, ec_y + 7], fill=(246, 255, 240, 255))
    draw.ellipse([ec_x - 3, ec_y - 3, ec_x + 4, ec_y + 3], fill=(118, 185, 0, 255))

    try:
        font_big = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 19)
    except Exception:
        font_big = ImageFont.load_default()
        font_sm = ImageFont.load_default()

    tx = gx0 + gs + 18
    draw.text((tx, by0 + 18), "NVIDIA", fill=(154, 224, 48, 255), font=font_sm)
    draw.text((tx, by0 + 44), "DGX SPARK", fill=(245, 242, 232, 255), font=font_big)
    return img


def paint_dgx_rear_io_texture(width: int = 1024, height: int = 384) -> Image.Image:
    """Detailed authentic NVIDIA DGX Spark rear panel: Power btn, 4x USB-C, HDMI, 10GbE, 2x ConnectX-7 QSFP56!"""
    img = Image.new("RGBA", (width, height), (24, 26, 30, 255))
    draw = ImageDraw.Draw(img)

    for x in range(36, width - 36, 18):
        for y in range(28, 118, 18):
            draw.ellipse([x, y, x + 10, y + 10], fill=(12, 13, 16, 255), outline=(66, 60, 48, 255))

    py = 235
    draw.ellipse([66, py - 24, 114, py + 24], fill=(42, 46, 52, 255), outline=(188, 162, 108, 255), width=4)
    draw.arc([78, py - 12, 102, py + 12], start=310, end=230, fill=(130, 235, 70, 255), width=3)
    draw.line([90, py - 15, 90, py - 3], fill=(130, 235, 70, 255), width=3)

    for i in range(4):
        ux = 156 + i * 74
        outline_col = (232, 194, 102, 255) if i == 0 else (150, 156, 164, 255)
        draw.rounded_rectangle([ux, py - 13, ux + 44, py + 13], radius=12, fill=(8, 10, 12, 255), outline=outline_col, width=4)
        draw.line([ux + 10, py, ux + 34, py], fill=(160, 166, 174, 255), width=3)

    hx = 468
    draw.polygon([(hx, py - 16), (hx + 68, py - 16), (hx + 68, py + 8), (hx + 58, py + 18), (hx + 10, py + 18), (hx, py + 8)],
                 fill=(10, 11, 14, 255), outline=(168, 172, 180, 255))

    ex = 568
    draw.rounded_rectangle([ex, py - 28, ex + 64, py + 28], radius=6, fill=(10, 12, 14, 255), outline=(168, 174, 182, 255), width=4)
    draw.rectangle([ex + 8, py - 24, ex + 18, py - 16], fill=(95, 240, 70, 255))
    draw.rectangle([ex + 46, py - 24, ex + 56, py - 16], fill=(255, 186, 52, 255))

    for q in range(2):
        qx = 668 + q * 146
        draw.rounded_rectangle([qx, py - 32, qx + 122, py + 32], radius=6, fill=(14, 16, 20, 255), outline=(196, 202, 210, 255), width=5)
        draw.rounded_rectangle([qx + 10, py - 20, qx + 112, py + 20], radius=4, fill=(6, 7, 10, 255), outline=(110, 116, 124, 255), width=2)
        draw.ellipse([qx + 100, py - 30, qx + 110, py - 20], fill=(90, 240, 90, 255))

    return img


def build_dgx_spark(out_path: str):
    """Build the gleaming champagne-gold NVIDIA DGX Spark Founders Edition GLB!"""
    W, H, D = 1.06, 0.365, 1.06
    foot_h = 0.022

    gold_parts = []
    dark_parts = []
    led_parts = []

    for sx in (-1, 1):
        for sz in (-1, 1):
            dark_parts.append(make_box((sx * W * 0.39, foot_h * 0.5, sz * D * 0.39), (0.14, foot_h, 0.14)))

    body_y0 = foot_h
    gold_parts.append(make_box((0, body_y0 + 0.022, 0), (W * 0.965, 0.044, D * 0.965), taper_top=(1.036, 1.036)))
    gold_parts.append(make_box((0, body_y0 + H * 0.50, 0), (W, H * 0.78, D * 0.94)))
    gold_parts.append(make_box((0, body_y0 + H - 0.026, 0), (W, 0.052, D), taper_top=(0.955, 0.955)))

    for sx in (-1, 1):
        dark_parts.append(make_box((sx * W * 0.502, body_y0 + H * 0.50, 0), (0.012, H * 0.24, D * 0.86)))

    handle_z = D * 0.495
    for sx in (-1, 1):
        gold_parts.append(make_box((sx * W * 0.468, body_y0 + H * 0.50, handle_z), (0.072, H * 0.90, 0.055)))
        gold_parts.append(make_box((sx * W * 0.420, body_y0 + H * 0.88, handle_z), (0.045, 0.055, 0.048)))
        gold_parts.append(make_box((sx * W * 0.420, body_y0 + H * 0.12, handle_z), (0.045, 0.055, 0.048)))
        dark_parts.append(make_box((sx * W * 0.422, body_y0 + H * 0.50, handle_z + 0.008), (0.042, H * 0.62, 0.036)))

    gold_parts.append(make_box((0, body_y0 + H * 0.91, handle_z - 0.004), (W * 0.88, 0.048, 0.048)))
    gold_parts.append(make_box((0, body_y0 + H * 0.09, handle_z - 0.004), (W * 0.88, 0.048, 0.048)))

    front_grill = make_quad_front((0.0, body_y0 + H * 0.50, D * 0.486), W * 0.80, H * 0.74, normal_z=1.0)
    dark_parts.append(make_box((0, body_y0 + H * 0.50, -D * 0.482), (W * 0.94, H * 0.86, 0.035)))
    rear_io = make_quad_front((0.0, body_y0 + H * 0.50, -D * 0.502), W * 0.88, H * 0.76, normal_z=-1.0)

    # Subtle miniature status LED indicator on front-right bezel (no huge green bottom bar!)
    led_parts.append(make_box((W * 0.34, body_y0 + H * 0.50, D * 0.494), (0.044, 0.018, 0.014)))

    gold_mesh = merge_meshes(gold_parts)
    dark_mesh = merge_meshes(dark_parts)
    led_mesh = merge_meshes(led_parts)

    builder = GLBBuilder()
    gold_tex = builder.add_texture_pil(paint_dgx_gold_metal_texture(512))
    front_tex = builder.add_texture_pil(paint_dgx_front_grill_texture(1024, 384))
    rear_tex = builder.add_texture_pil(paint_dgx_rear_io_texture(1024, 384))

    mat_gold = builder.add_material("dgx_champagne_gold", texture_idx=gold_tex, metallic=0.08, roughness=0.36)
    mat_front = builder.add_material("dgx_front_foam", texture_idx=front_tex, metallic=0.08, roughness=0.40)
    mat_rear = builder.add_material("dgx_rear_io", texture_idx=rear_tex, metallic=0.10, roughness=0.52)
    mat_dark = builder.add_material("dgx_graphite", base_color=(0.16, 0.16, 0.17, 1.0), metallic=0.18, roughness=0.50)
    mat_led = builder.add_material(
        "dgx_led",
        base_color=(0.56, 0.96, 0.32, 1.0),
        emissive=(0.40, 0.88, 0.18),
        roughness=0.18,
    )

    glb = builder.build_model("dgx_spark", [
        {**gold_mesh, "material": mat_gold},
        {**front_grill, "material": mat_front},
        {**rear_io, "material": mat_rear},
        {**dark_mesh, "material": mat_dark},
        {**led_mesh, "material": mat_led},
    ])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(glb)
    tris = sum(len(m["indices"]) // 3 for m in [gold_mesh, front_grill, rear_io, dark_mesh, led_mesh])
    print(f"Generated {out_path}: {len(glb)/1024:.1f} KB, {tris:,} triangles")


# ===========================================================================
# 2. TRUE VOLUMETRIC SDF + SURFACE NETS VOLCANIC SEA-CAVE WITH AIR POCKET!
# ===========================================================================

def smin(a, b, k=2.2):
    """Smooth polynomial minimum (smooth union) for organic sculpted rock transitions."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def smax(a, b, k=1.8):
    """Smooth polynomial maximum (smooth subtraction) for natural carved cave arches & tunnels."""
    return -smin(-a, -b, k)


def eval_cave_sdf(x, y, z):
    """
    Analytical 3D Signed Distance Field of the Volcanic Sea-Cave Mountain:
      SDF < 0 : solid volcanic rock
      SDF > 0 : open ocean water / submerged cave tunnel / interior dry air pocket!

    Coordinate convention (local cave space):
      +Z : Front cliff face with the submerged underwater tunnel mouth (y = -8.4..-2.1m)
      (0, 0, -0.5) : Spacious enclosed hollow cavern chamber (y = -8.4m floor .. +6.6m vaulted rock roof!)
      (0, +1.25, -4.8) : Seamless natural dry rocky ledge emerging out of the back cavern wall for DGX Spark!
    """
    # --- 1. EXTERIOR RUGGED MULTI-PEAKED VOLCANIC SEA-MOUNTAIN (rooted down to y = -29m!) ---
    # Broad, thick volcanic mountain envelope guaranteeing 3.5+m solid basalt walls all 360° around the cavern!
    # Primary mountain dome peaking near (-1.0, +13.8, -1.5)
    r_main = np.sqrt(((x + 1.0) / 23.5) ** 2 + ((z + 1.5) / 23.0) ** 2)
    h_main = -28.0 + 42.0 * np.exp(-r_main * r_main * 0.84)
    # Sturdy eastern headland ridge (+10.5, +1.0) — completely seals east & front-east shoulders!
    r_east = np.sqrt(((x - 10.5) / 15.5) ** 2 + ((z - 1.0) / 15.5) ** 2)
    h_east = -28.0 + 38.5 * np.exp(-r_east * r_east * 0.98)
    # Western rocky headland buttress (-11.0, +2.0)
    r_west = np.sqrt(((x + 11.0) / 15.0) ** 2 + ((z - 2.0) / 15.0) ** 2)
    h_west = -28.0 + 36.5 * np.exp(-r_west * r_west * 1.02)
    # Broad front cliff headland overhanging the submerged tunnel mouth (+Z) so entrance looks like a dramatic sea cliff!
    r_front = np.sqrt((x / 16.5) ** 2 + ((z - 10.5) / 12.5) ** 2)
    h_front = -28.0 + 36.2 * np.exp(-r_front * r_front * 1.05)

    # Smoothly blend mountain ridges (zero sharp pinch notches, thick watertight rock shell all around!)
    mountain_top = smax(smax(h_main, h_east, 3.6), smax(h_west, h_front, 3.6), 4.0)
    # Smooth grassy rolling island slopes above water (matching Shrine & Sakura islands!), craggy rock underwater!
    ext_crag_scale = 1.0 - 0.72 * smoothstep(0.0, 3.5, y)
    crag_ext = (
        1.05 * np.sin(x * 0.24 + z * 0.19) * np.cos(z * 0.27 - y * 0.14)
        + 0.58 * np.sin(x * 0.52 - y * 0.36 + z * 0.44)
        + 0.36 * np.cos(y * 0.85 + x * 0.22)
    ) * ext_crag_scale
    # Signed distance to solid mountain mass (<0 inside rock, >0 outside in air/ocean)
    d_mountain = (y - (mountain_top + crag_ext * 0.82)) * 0.72
    # Keep outer radial apron cleanly inside our grid bounds at y = -28m
    r_bound = np.sqrt(x * x + z * z) - 26.0
    d_mountain = smax(d_mountain, r_bound, 2.5)
    # Solid rock foundation down to y = -28.5m (keeps mesh closed cleanly below deepest seabed)
    d_mountain = smax(d_mountain, -27.5 - y, 1.5)

    # --- 2. CARVED INTERIOR HOLLOW CAVERN CHAMBER WITH CLOSED VAULTED AIR POCKET! ---
    # Spacious organic cavern dome (~19.5m wide x 18.5m deep), floor at -8.4m, closed vaulted roof at +6.1m!
    cx, cy, cz = 0.0, -0.9, -0.8
    rx_c = 9.7 + 0.72 * np.sin(np.arctan2(x, z) * 3.0 + 0.6)
    rz_c = 9.2
    ry_c = np.where(y >= cy, 6.85, 7.45)
    cavern_noise = (
        0.52 * np.sin(x * 0.48 + y * 0.42) * np.cos(z * 0.52 - y * 0.35)
        + 0.25 * np.sin(x * 1.05 - z * 0.95 + y * 0.75)
    )
    d_cavern = (np.sqrt(((x - cx) / rx_c) ** 2 + ((y - cy) / ry_c) ** 2 + ((z - cz) / rz_c) ** 2) - 1.0) * 8.0 + cavern_noise

    # --- 3. CARVED SUBMERGED UNDERWATER ENTRANCE TUNNEL (+Z cliff face, y = -8.4m .. -2.1m!) ---
    # Gently winding natural rocky tunnel from z = +4.5m (inside cavern) out to z = +27.5m (open ocean!)
    t_z = np.clip((z - 5.0) / 18.5, 0.0, 1.0)
    tun_cx = 1.0 * np.sin(t_z * math.pi)
    # Flare slightly wider at the outer ocean cliff mouth so it's super readable and inviting!
    flare = 1.0 + 0.28 * smoothstep(0.55, 1.0, t_z)
    tun_rx = 4.35 * flare
    # Arched tunnel strictly BELOW water surface (ceiling peaks at y = -2.1m, floor at y = -8.4m)!
    tun_cy = -5.25
    tun_ry = 3.15 * (1.0 + 0.12 * smoothstep(0.65, 1.0, t_z))
    tun_cross = (np.sqrt(((x - tun_cx) / tun_rx) ** 2 + ((y - tun_cy) / tun_ry) ** 2) - 1.0) * 3.4
    # Bound tunnel longitudinally between z = +4.5 and z = +27.5
    tun_len = np.maximum(4.5 - z, z - 27.5)
    d_tunnel = np.maximum(tun_cross, tun_len) + cavern_noise * 0.60

    # Combine cavern + submerged tunnel into ONE continuous carved void!
    d_void = smin(d_cavern, d_tunnel, 2.2)

    # Subtract void from mountain rock (smax(rock, -void) = solid rock outside void!)
    d_rock = smax(d_mountain, -d_void, 1.4)

    # --- 4. SEAMLESS NATURAL DRY ROCKY CAVERN SHELF AT BACK WALL FOR THE DGX SPARK! ---
    # A broad organic stepped rock shore growing straight out of the back cavern wall (z = -11..-2.4),
    # naturally flattened dry stone top at exact y = +1.24m (DGX Spark sits directly on natural stone!)
    slope_flare = 1.0 + 0.08 * np.clip(1.24 - y, 0.0, 9.0)
    sx = (x - 0.0) / (4.1 * slope_flare)
    sz = (z - (-5.4)) / (3.15 * slope_flare)
    sz_front = np.maximum(sz, 0.0)
    shelf_horiz = (np.sqrt(sx * sx + sz_front * sz_front) - 1.0) * 3.5 + 0.32 * np.sin(x * 0.8 + z * 0.7)
    # Level natural stone landing around (0, -4.6) so DGX Spark sits flush without any artificial square pad!
    flat_zone = np.exp(-((x / 1.9) ** 2 + ((z + 4.6) / 1.7) ** 2))
    shelf_top = y - (1.24 + (1.0 - flat_zone) * 0.24 * np.sin(x * 0.9 - z * 0.8))
    d_shelf = smax(shelf_horiz, shelf_top, 0.55)
    # Keep shelf inside the mountain back wall
    d_shelf = np.maximum(d_shelf, -10.8 - z)

    # Smoothly union dry rock shelf into the cavern rock!
    d_final = smin(d_rock, d_shelf, 0.9)
    return d_final


def extract_surface_net(sdf: np.ndarray, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray):
    """
    Fast, 100% vectorized pure-NumPy 3D Surface Nets mesher!
    Extracts a clean, manifold, watertight rock mesh from sdf == 0 with outward normals
    pointing from negative (solid rock) -> positive (air/water).
    """
    nx, ny, nz = sdf.shape
    inside = sdf < 0.0

    # Identify all active cells (i, j, k) whose 8 corners straddle 0
    c000 = inside[:-1, :-1, :-1]
    c100 = inside[1:,  :-1, :-1]
    c010 = inside[:-1, 1:,  :-1]
    c110 = inside[1:,  1:,  :-1]
    c001 = inside[:-1, :-1, 1:]
    c101 = inside[1:,  :-1, 1:]
    c011 = inside[:-1, 1:,  1:]
    c111 = inside[1:,  1:,  1:]

    cnt = (c000.astype(np.int8) + c100 + c010 + c110 + c001 + c101 + c011 + c111)
    active = (cnt > 0) & (cnt < 8)
    ai, aj, ak = np.nonzero(active)
    num_verts = len(ai)

    cell_to_vert = np.full((nx - 1, ny - 1, nz - 1), -1, dtype=np.int32)
    cell_to_vert[ai, aj, ak] = np.arange(num_verts, dtype=np.int32)

    # Compute exact zero-crossing average position inside each active cell (Surface Nets!)
    vx = np.zeros(num_verts, dtype=np.float64)
    vy = np.zeros(num_verts, dtype=np.float64)
    vz = np.zeros(num_verts, dtype=np.float64)
    ecnt = np.zeros(num_verts, dtype=np.float64)

    # All 12 edges of a voxel cell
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

    # Emit 1 quad (2 triangles) per sign-changing interior grid edge!
    tris = []

    def add_quads(q0, q1, q2, q3, flip_mask):
        # Flip quad winding wherever sign runs positive->negative so normals ALWAYS point from rock -> open!
        a0 = q0
        a1 = np.where(flip_mask, q3, q1)
        a2 = q2
        a3 = np.where(flip_mask, q1, q3)
        t1 = np.stack([a0, a1, a2], axis=1)
        t2 = np.stack([a0, a2, a3], axis=1)
        tris.append(t1)
        tris.append(t2)

    # X-aligned edges: between (i, j, k) and (i+1, j, k), shared by 4 cells around (j-1..j, k-1..k)
    ex_a = inside[:-1, 1:-1, 1:-1]
    ex_b = inside[1:,  1:-1, 1:-1]
    ei, ej, ek = np.nonzero(ex_a != ex_b)
    if len(ei) > 0:
        j0, k0 = ej + 1, ek + 1
        q0 = cell_to_vert[ei, j0 - 1, k0 - 1]
        q1 = cell_to_vert[ei, j0,     k0 - 1]
        q2 = cell_to_vert[ei, j0,     k0    ]
        q3 = cell_to_vert[ei, j0 - 1, k0    ]
        # When ex_a is True (rock at -X, open at +X), outward normal is +X -> (q0, q1, q2, q3) has +X cross product!
        add_quads(q0, q1, q2, q3, ~ex_a[ei, ej, ek])

    # Y-aligned edges: between (i, j, k) and (i, j+1, k)
    ey_a = inside[1:-1, :-1, 1:-1]
    ey_b = inside[1:-1, 1:,  1:-1]
    ei, ej, ek = np.nonzero(ey_a != ey_b)
    if len(ei) > 0:
        i0, k0 = ei + 1, ek + 1
        q0 = cell_to_vert[i0 - 1, ej, k0 - 1]
        q1 = cell_to_vert[i0 - 1, ej, k0    ]
        q2 = cell_to_vert[i0,     ej, k0    ]
        q3 = cell_to_vert[i0,     ej, k0 - 1]
        add_quads(q0, q1, q2, q3, ~ey_a[ei, ej, ek])

    # Z-aligned edges: between (i, j, k) and (i, j, k+1)
    ez_a = inside[1:-1, 1:-1, :-1]
    ez_b = inside[1:-1, 1:-1, 1: ]
    ei, ej, ek = np.nonzero(ez_a != ez_b)
    if len(ei) > 0:
        i0, j0 = ei + 1, ej + 1
        q0 = cell_to_vert[i0 - 1, j0 - 1, ek]
        q1 = cell_to_vert[i0,     j0 - 1, ek]
        q2 = cell_to_vert[i0,     j0,     ek]
        q3 = cell_to_vert[i0 - 1, j0,     ek]
        add_quads(q0, q1, q2, q3, ~ez_a[ei, ej, ek])

    faces = np.concatenate(tris, axis=0).astype(np.uint32)

    # Gentle 2-pass Taubin smoothing (smooths voxel stair-stepping while keeping crisp rocky crags!)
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

    # Verify global winding against exact SDF gradient (100% foolproof outward normal check!)
    eps = 0.25
    gx = eval_cave_sdf(verts[:, 0] + eps, verts[:, 1], verts[:, 2]) - eval_cave_sdf(verts[:, 0] - eps, verts[:, 1], verts[:, 2])
    gy = eval_cave_sdf(verts[:, 0], verts[:, 1] + eps, verts[:, 2]) - eval_cave_sdf(verts[:, 0], verts[:, 1] - eps, verts[:, 2])
    gz = eval_cave_sdf(verts[:, 0], verts[:, 1], verts[:, 2] + eps) - eval_cave_sdf(verts[:, 0], verts[:, 1], verts[:, 2] - eps)
    dot_avg = np.mean(nrm[:, 0] * gx + nrm[:, 1] * gy + nrm[:, 2] * gz)
    if dot_avg < 0:
        faces = faces[:, [0, 2, 1]]
        idx = faces.reshape(-1)
        nrm = -nrm

    return pos, nrm, faces


def paint_cave_rock_texture(size: int = 512) -> Image.Image:
    """Rich BotW coastal volcanic basalt rock texture with layered sedimentary strata & crevice contrast!"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size
    fbm1 = tileable_fbm(size, size, octaves=4, seed=811, scale=6.0) - 0.5
    fbm2 = tileable_fbm(size, size, octaves=3, seed=922, scale=18.0) - 0.5
    strata = np.sin(v * 24.0 + fbm1 * 5.0) * 0.5 + 0.5

    dark_basalt = np.array([58.0, 66.0, 78.0], dtype=np.float32)
    mid_stone = np.array([96.0, 102.0, 110.0], dtype=np.float32)
    warm_sandstone = np.array([126.0, 118.0, 104.0], dtype=np.float32)

    rgb = lerp(dark_basalt[None, None, :], mid_stone[None, None, :], np.clip(0.32 + strata * 0.48 + fbm2 * 0.32, 0, 1)[:, :, None])
    rgb = lerp(rgb, warm_sandstone[None, None, :], np.clip(smoothstep(0.52, 0.90, fbm1 + 0.5) * 0.42, 0, 1)[:, :, None])

    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def paint_cave_grass_texture(size: int = 512) -> Image.Image:
    """Painterly BotW emerald-lime coastal cliff grass matching our surface islands!"""
    fbm1 = tileable_fbm(size, size, octaves=4, seed=313, scale=6.0) - 0.5
    fbm2 = tileable_fbm(size, size, octaves=3, seed=414, scale=18.0) - 0.5
    g1 = np.array([86.0, 168.0, 78.0], dtype=np.float32)
    g2 = np.array([128.0, 198.0, 88.0], dtype=np.float32)
    rgb = lerp(g1[None, None, :], g2[None, None, :], np.clip(0.5 + fbm1 * 0.7 + fbm2 * 0.35, 0, 1)[:, :, None])
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def split_mesh_by_face_mask(pos, nrm, uvs, faces, mask):
    """Extract a clean compact submesh from selected triangle faces."""
    sel_faces = faces[mask]
    if len(sel_faces) == 0:
        return None
    used, inv = np.unique(sel_faces, return_inverse=True)
    return {
        "positions": pos[used].astype(np.float32),
        "normals": nrm[used].astype(np.float32),
        "uvs": uvs[used].astype(np.float32),
        "indices": inv.astype(np.uint32),
    }


def build_spark_cave(out_path: str):
    """
    Generate public/models/spark_cave.glb:
    True organic SDF + Surface-Nets rugged volcanic sea-mountain rooted to y = -28m,
    submerged underwater cave tunnel (+Z), enclosed vaulted air-pocket cavern (y = 0..+6.6m),
    seamless dry back-wall rocky shelf at y = +1.25m, hanging stalactites, glowing crystals,
    dry slate pad for the DGX Spark at (0, +1.25, -4.6), and crystal power cable!
    """
    rng = np.random.default_rng(7070)

    # 1. Evaluate 3D SDF on a crisp 96 x 76 x 96 grid & extract watertight Surface Nets mesh!
    xs = np.linspace(-28.0, 28.0, 96)
    ys = np.linspace(-28.5, 16.0, 76)
    zs = np.linspace(-28.0, 28.0, 96)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    sdf = eval_cave_sdf(X, Y, Z)
    pos, nrm, faces = extract_surface_net(sdf, xs, ys, zs)

    # Rich continuous 3D-projected UVs (used as fallback; live game applies smooth per-pixel archipelago-matching shader!)
    uvs = np.stack([
        (pos[:, 0] * 0.13 + pos[:, 1] * 0.065),
        (pos[:, 2] * 0.13 + pos[:, 1] * 0.115),
    ], axis=1).astype(np.float32)

    # Keep the entire sculpted SDF sea-island & cavern as ONE unified continuous mesh (zero jagged polygon grass edges!)
    rock_mesh = {
        "positions": pos.astype(np.float32),
        "normals": nrm.astype(np.float32),
        "uvs": uvs.astype(np.float32),
        "indices": faces.reshape(-1).astype(np.uint32),
    }

    # Helper: exact SDF scalar probe & raymarch surface snap so ZERO stalactites or crystals EVER float!
    def sdf_pt(px, py, pz):
        return float(eval_cave_sdf(np.array([px]), np.array([py]), np.array([pz]))[0])

    def find_rock_surface(ox, oy, oz, dx, dy, dz, max_dist=12.0, step=0.14):
        """March from open air/water (ox, oy, oz) along (dx, dy, dz) until entering solid rock (SDF <= 0)."""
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

    # 2. Hanging volcanic basalt stalactites EMBEDDED SOLIDLY (+1.45m deep!) inside the vaulted cavern dome!
    stalactites = []
    for k in range(18):
        ang = (k / 18.0) * math.pi * 2.0 + rng.uniform(-0.14, 0.14)
        rad = rng.uniform(1.6, 5.8)  # Stay cleanly inside the central dome vault so zero side root peeks out!
        sx = math.sin(ang) * rad
        sz = -0.8 + math.cos(ang) * rad
        # Keep clear directly above DGX Spark pedestal & chat sightline so framing stays crisp
        if math.hypot(sx, sz + 4.6) < 2.5:
            continue
        hit = find_rock_surface(sx, 1.5, sz, 0.0, 1.0, 0.0, max_dist=8.5, step=0.12)
        if hit is None:
            continue
        rx, ry, rz, _, _, _ = hit
        if ry < 3.6:
            continue
        # Verify the top anchor ring is solidly inside rock (SDF < -0.5) so top cap NEVER peeks into air!
        if sdf_pt(rx, ry + 1.35, rz) > -0.45:
            continue
        length = rng.uniform(0.95, 2.15)
        pts = np.array([
            [rx, ry + 1.45, rz],
            [rx + rng.uniform(-0.06, 0.06), ry - length * 0.45, rz + rng.uniform(-0.06, 0.06)],
            [rx, ry - length, rz],
        ])
        rads = np.array([rng.uniform(0.32, 0.50), rng.uniform(0.15, 0.25), 0.028])
        stalactites.append(make_tube_along_curve(pts, rads, n_theta=7, cap_start=True, cap_end=True, up_hint=np.array([1.0, 0.0, 0.0])))

    rock_full = merge_meshes([rock_mesh] + stalactites)

    # 3. DGX Spark rests DIRECTLY on the natural flat-topped volcanic basalt rock shelf at (0, +1.24, -4.6) —
    #    ZERO artificial rectangular slab!
    ped_x, ped_z, ped_top_y = 0.0, -4.6, 1.24

    # 4. Glowing Emerald-Aqua Cave Crystals — EVERY cluster snapped & embedded deeply into solid rock!
    crystal_parts = []

    def add_crystal_cluster(cx, cy, cz, scale=1.0, n_shards=4, grow_dir=(0.0, 1.0, 0.0)):
        gd = np.array(grow_dir, dtype=np.float64)
        gd /= max(np.linalg.norm(gd), 1e-6)
        up_h = np.array([0.0, 1.0, 0.0]) if abs(gd[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        side1 = np.cross(gd, up_h)
        side1 /= max(np.linalg.norm(side1), 1e-6)
        side2 = np.cross(gd, side1)
        for s in range(n_shards):
            a = s * (math.pi * 2.0 / n_shards) + rng.uniform(-0.32, 0.32)
            spread = rng.uniform(0.18, 0.40)
            h_c = rng.uniform(0.65, 1.32) * scale
            r_c = rng.uniform(0.10, 0.17) * scale
            axis = gd + (math.cos(a) * side1 + math.sin(a) * side2) * spread
            axis /= np.linalg.norm(axis)
            base = np.array([cx, cy, cz]) - gd * (0.38 * scale)
            pts = np.array([
                base,
                base + axis * (h_c * 0.72),
                base + axis * h_c,
            ])
            crystal_parts.append(make_tube_along_curve(pts, np.array([r_c, r_c * 0.78, 0.015]), n_theta=6, cap_start=True, cap_end=True, up_hint=side1))

    # Luminous guide crystals firmly rooted into the submerged underwater tunnel walls (+Z)!
    for tz, sc, nsh in [(18.2, 1.35, 5), (13.0, 1.10, 4), (8.2, 0.95, 4)]:
        t_norm = max(0.0, min(1.0, (tz - 5.0) / 18.5))
        tcx = 1.0 * math.sin(t_norm * math.pi)
        for side in (-1.0, 1.0):
            hit = find_rock_surface(tcx, -5.4, tz, side * 0.92, -0.39, 0.0, max_dist=9.0, step=0.14)
            if hit is not None:
                hx, hy, hz, ux, uy, uz = hit
                add_crystal_cluster(hx + ux * 0.34, hy + uy * 0.34, hz + uz * 0.34,
                                    scale=sc, n_shards=nsh, grow_dir=(-ux * 0.55, 0.84, 0.08))

    # Interior cavern bioluminescent crystal clusters emerging prominently from the vaulted rock walls!
    for ang_deg, cy_c, sc in [
        (-135, 1.5, 1.35), (-95, 1.0, 1.25), (-52, 0.8, 1.2),
        (52, 0.8, 1.2), (95, 1.0, 1.25), (135, 1.5, 1.35),
        (-160, 2.0, 1.15), (160, 2.0, 1.15),
    ]:
        th = math.radians(ang_deg)
        ox, oz = 0.0, -0.8
        hit = find_rock_surface(ox, cy_c, oz, math.sin(th), 0.0, math.cos(th), max_dist=14.0, step=0.14)
        if hit is not None:
            hx, hy, hz, ux, uy, uz = hit
            add_crystal_cluster(hx + ux * 0.14, hy, hz + uz * 0.14,
                                scale=sc, n_shards=5, grow_dir=(-ux * 0.72, 0.69, -uz * 0.72))

    # Dedicated Glowing Cave Energy Crystal firmly rooted into the dry rock shelf right behind DGX Spark!
    pwr_x, pwr_z = ped_x + 0.85, ped_z - 0.82
    pwr_hit = find_rock_surface(pwr_x, 2.6, pwr_z, 0.0, -1.0, 0.0, max_dist=3.0, step=0.06)
    pwr_y = pwr_hit[1] if pwr_hit is not None else ped_top_y
    add_crystal_cluster(pwr_x, pwr_y - 0.06, pwr_z, scale=0.68, n_shards=4, grow_dir=(-0.18, 0.96, 0.14))

    # 5. Sleek Dark Braided Power Cable looping from energy crystal into DGX Spark's rear USB-C port!
    t_cab = np.linspace(0.0, 1.0, 18)
    p0 = np.array([ped_x + 0.28, ped_top_y + 0.16, ped_z - 0.52])
    p1 = np.array([ped_x + 0.48, ped_top_y + 0.02, ped_z - 0.82])
    p2 = np.array([pwr_x, pwr_y + 0.24, pwr_z])
    cab_pts = ((1 - t_cab) ** 2)[:, None] * p0 + (2 * (1 - t_cab) * t_cab)[:, None] * p1 + (t_cab ** 2)[:, None] * p2
    cable_mesh = make_tube_along_curve(cab_pts, np.full(18, 0.022), n_theta=8, cap_start=True, cap_end=True)

    crystal_mesh = merge_meshes(crystal_parts)

    builder = GLBBuilder()
    rock_tex = builder.add_texture_pil(paint_cave_rock_texture(512))

    mat_rock = builder.add_material("cave_basalt", texture_idx=rock_tex, roughness=0.90)
    mat_crystal = builder.add_material(
        "cave_crystal",
        base_color=(0.36, 0.96, 0.82, 1.0),
        emissive=(0.24, 0.90, 0.70),
        roughness=0.22,
    )
    mat_cable = builder.add_material("power_cable", base_color=(0.10, 0.11, 0.13, 1.0), roughness=0.65)

    prims = [
        {**rock_full, "material": mat_rock},
        {**crystal_mesh, "material": mat_crystal},
        {**cable_mesh, "material": mat_cable},
    ]

    glb = builder.build_model("spark_cave", prims)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(glb)
    tris = sum(len(p["indices"]) // 3 for p in prims)
    print(f"Generated ORGANIC SDF SEA-CAVE {out_path}: {len(glb)/1024:.1f} KB, {tris:,} triangles")


if __name__ == "__main__":
    out_dir = "/home/yuki/antigravity/yuki_game/public/models"
    build_dgx_spark(os.path.join(out_dir, "dgx_spark.glb"))
    build_spark_cave(os.path.join(out_dir, "spark_cave.glb"))
