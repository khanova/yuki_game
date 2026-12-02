"""
Organic 3D sculpting, anatomical lofting, smooth welded normal computation,
skeletal skin-weight helpers, and painterly BotW-style texture generators.
"""

import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / np.maximum(edge1 - edge0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def compute_smooth_normals(positions: np.ndarray, indices: np.ndarray, weld_eps: float = 1e-4) -> np.ndarray:
    """
    Compute smooth area-weighted vertex normals, welding normals across coincident
    UV seam vertices so there is NEVER a visible shading seam or outline crack.
    """
    pos = np.asarray(positions, dtype=np.float64)
    idx = np.asarray(indices, dtype=np.int64).reshape(-1, 3)

    v0 = pos[idx[:, 0]]
    v1 = pos[idx[:, 1]]
    v2 = pos[idx[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)  # area-weighted!

    # Quantize positions to weld coincident seam vertices
    q = np.round(pos / weld_eps).astype(np.int64)
    # Create unique keys for rows
    _, inv_idx = np.unique(q, axis=0, return_inverse=True)

    welded_normals = np.zeros((inv_idx.max() + 1, 3), dtype=np.float64)
    for k in range(3):
        np.add.at(welded_normals, inv_idx[idx[:, k]], face_normals)

    nrm = welded_normals[inv_idx]
    lens = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(lens > 1e-10, nrm / np.maximum(lens, 1e-10), np.array([0.0, 1.0, 0.0]))
    return nrm.astype(np.float32)


def ensure_outward_winding(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Ensure a closed mesh has positive signed volume (outward-facing CCW triangles)."""
    pos = np.asarray(positions, dtype=np.float64)
    idx = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    v0 = pos[idx[:, 0]]
    v1 = pos[idx[:, 1]]
    v2 = pos[idx[:, 2]]
    vol6 = np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))
    if vol6 < 0:
        idx = idx[:, [0, 2, 1]]
    return idx.reshape(-1).astype(np.uint32)


def merge_meshes(mesh_list: list) -> dict:
    """Merge multiple mesh dicts (positions, normals, uvs, indices, optional joints/weights)."""
    pos_all, nrm_all, uv_all, idx_all = [], [], [], []
    j_all, w_all = [], []
    has_skin = any("joints" in m for m in mesh_list)
    v_offset = 0
    for m in mesh_list:
        p = np.asarray(m["positions"], dtype=np.float32)
        n = np.asarray(m["normals"], dtype=np.float32)
        u = np.asarray(m["uvs"], dtype=np.float32)
        i = np.asarray(m["indices"], dtype=np.uint32).reshape(-1) + v_offset
        pos_all.append(p)
        nrm_all.append(n)
        uv_all.append(u)
        idx_all.append(i)
        if has_skin:
            if "joints" in m:
                j_all.append(np.asarray(m["joints"], dtype=np.uint16))
                w_all.append(np.asarray(m["weights"], dtype=np.float32))
            else:
                j_all.append(np.zeros((len(p), 4), dtype=np.uint16))
                w = np.zeros((len(p), 4), dtype=np.float32)
                w[:, 0] = 1.0
                w_all.append(w)
        v_offset += len(p)
    out = {
        "positions": np.concatenate(pos_all, axis=0),
        "normals": np.concatenate(nrm_all, axis=0),
        "uvs": np.concatenate(uv_all, axis=0),
        "indices": np.concatenate(idx_all, axis=0),
    }
    if has_skin:
        out["joints"] = np.concatenate(j_all, axis=0)
        out["weights"] = np.concatenate(w_all, axis=0)
    return out


def make_grid_indices(nu: int, nv: int, flip: bool = False) -> np.ndarray:
    """Build triangle indices for an (nu+1) x (nv+1) parametric surface grid."""
    u_idx = np.arange(nu, dtype=np.uint32)
    v_idx = np.arange(nv, dtype=np.uint32)
    uu, vv = np.meshgrid(u_idx, v_idx, indexing="ij")
    stride = nv + 1
    i00 = (uu * stride + vv).ravel()
    i10 = ((uu + 1) * stride + vv).ravel()
    i01 = (uu * stride + (vv + 1)).ravel()
    i11 = ((uu + 1) * stride + (vv + 1)).ravel()
    if not flip:
        t1 = np.stack([i00, i10, i11], axis=1)
        t2 = np.stack([i00, i11, i01], axis=1)
    else:
        t1 = np.stack([i00, i11, i10], axis=1)
        t2 = np.stack([i00, i01, i11], axis=1)
    return np.concatenate([t1, t2], axis=0).reshape(-1).astype(np.uint32)


def make_loft_surface(
    z_samples: np.ndarray,
    ring_fn,
    n_theta: int = 48,
    cap_ends: bool = True,
    uv_mode: str = "cylindrical",
) -> dict:
    """
    Create a smooth closed organic loft surface along parameter s in [0, 1].
    ring_fn(s, theta) -> (x, y, z) where s is shape (nu+1, 1), theta is shape (1, nv+1).
    theta runs [0, 2*pi] (0 = dorsal top +Y, pi/2 = left +X, pi = ventral -Y, 3pi/2 = right -X).
    """
    s_vals = np.asarray(z_samples, dtype=np.float64)
    nu = len(s_vals) - 1
    nv = n_theta

    s_grid = s_vals[:, None]
    theta_vals = np.linspace(0.0, 2.0 * np.pi, nv + 1, dtype=np.float64)
    th_grid = theta_vals[None, :]

    x, y, z = ring_fn(s_grid, th_grid)
    pos = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)

    # UVs: u = theta / 2pi (0 at dorsal top, 0.25 left, 0.5 ventral, 0.75 right, 1.0 dorsal top)
    # v = s (0 at nose/front, 1 at tail/back)
    u_grid = np.broadcast_to(th_grid / (2.0 * np.pi), (nu + 1, nv + 1))
    v_grid = np.broadcast_to(s_grid, (nu + 1, nv + 1))
    uvs = np.stack([u_grid, v_grid], axis=-1).reshape(-1, 2).astype(np.float32)

    indices = make_grid_indices(nu, nv)
    indices = ensure_outward_winding(pos, indices)
    normals = compute_smooth_normals(pos, indices)
    return {"positions": pos, "normals": normals, "uvs": uvs, "indices": indices}


def make_tube_along_curve(
    pts: np.ndarray,
    radii: np.ndarray,
    n_theta: int = 20,
    squash_y: float = 1.0,
    cap_start: bool = True,
    cap_end: bool = True,
    uv_v_range=(0.0, 1.0),
    uv_u_range=(0.0, 1.0),
    up_hint=np.array([0.0, 1.0, 0.0]),
) -> dict:
    """
    Build a smooth parallel-transported organic tube along a 3D centerline curve pts (K, 3)
    with smooth radius profile radii (K,).
    """
    pts = np.asarray(pts, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    K = len(pts)

    # Compute tangents
    tangents = np.zeros_like(pts)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    if K > 2:
        tangents[1:-1] = pts[2:] - pts[:-2]
    t_len = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents /= np.maximum(t_len, 1e-8)

    # Parallel transport frame (Bishop frame) to avoid twists!
    normals_f = np.zeros_like(pts)
    binormals_f = np.zeros_like(pts)

    up = np.asarray(up_hint, dtype=np.float64)
    if abs(np.dot(tangents[0], up)) > 0.95:
        up = np.array([1.0, 0.0, 0.0])
    b0 = np.cross(tangents[0], up)
    b0 /= np.maximum(np.linalg.norm(b0), 1e-8)
    n0 = np.cross(b0, tangents[0])
    normals_f[0] = n0
    binormals_f[0] = b0

    for i in range(1, K):
        # Rotate previous frame minimally to align tangents[i-1] -> tangents[i]
        t_prev = tangents[i - 1]
        t_curr = tangents[i]
        v = np.cross(t_prev, t_curr)
        s = np.linalg.norm(v)
        c = np.dot(t_prev, t_curr)
        if s < 1e-7:
            normals_f[i] = normals_f[i - 1]
        else:
            axis = v / s
            angle = math.atan2(s, np.clip(c, -1.0, 1.0))
            # Rodrigues rotation
            n_p = normals_f[i - 1]
            normals_f[i] = (
                n_p * math.cos(angle)
                + np.cross(axis, n_p) * math.sin(angle)
                + axis * np.dot(axis, n_p) * (1.0 - math.cos(angle))
            )
        normals_f[i] -= np.dot(normals_f[i], t_curr) * t_curr
        normals_f[i] /= np.maximum(np.linalg.norm(normals_f[i]), 1e-8)
        binormals_f[i] = np.cross(t_curr, normals_f[i])

    # Optionally prepend/append rounded caps
    all_pts = []
    all_r = []
    all_n = []
    all_b = []
    all_s = []

    if cap_start and radii[0] > 1e-5:
        for f in [0.0, 0.35, 0.72]:
            ang = f * (np.pi * 0.5)
            all_pts.append(pts[0] - tangents[0] * (radii[0] * 0.45 * math.cos(ang)))
            all_r.append(max(radii[0] * math.sin(ang), 1e-5))
            all_n.append(normals_f[0])
            all_b.append(binormals_f[0])
            all_s.append(0.0)

    for i in range(K):
        all_pts.append(pts[i])
        all_r.append(max(radii[i], 1e-5))
        all_n.append(normals_f[i])
        all_b.append(binormals_f[i])
        all_s.append(i / max(K - 1, 1))

    if cap_end and radii[-1] > 1e-5:
        for f in [0.72, 0.35, 0.0]:
            ang = f * (np.pi * 0.5)
            all_pts.append(pts[-1] + tangents[-1] * (radii[-1] * 0.45 * math.cos(ang)))
            all_r.append(max(radii[-1] * math.sin(ang), 1e-5))
            all_n.append(normals_f[-1])
            all_b.append(binormals_f[-1])
            all_s.append(1.0)

    M = len(all_pts)
    all_pts = np.asarray(all_pts)
    all_r = np.asarray(all_r)[:, None]
    all_n = np.asarray(all_n)
    all_b = np.asarray(all_b)
    all_s = np.asarray(all_s)[:, None]

    theta = np.linspace(0.0, 2.0 * np.pi, n_theta + 1)[None, :]
    ct = np.cos(theta) * squash_y
    st = np.sin(theta)

    pos = (
        all_pts[:, None, :]
        + all_n[:, None, :] * (all_r * ct)[:, :, None]
        + all_b[:, None, :] * (all_r * st)[:, :, None]
    )
    pos = pos.reshape(-1, 3).astype(np.float32)

    u = lerp(uv_u_range[0], uv_u_range[1], np.broadcast_to(theta / (2.0 * np.pi), (M, n_theta + 1)))
    v = lerp(uv_v_range[0], uv_v_range[1], np.broadcast_to(all_s, (M, n_theta + 1)))
    uvs = np.stack([u, v], axis=-1).reshape(-1, 2).astype(np.float32)

    indices = make_grid_indices(M - 1, n_theta)
    indices = ensure_outward_winding(pos, indices)
    normals = compute_smooth_normals(pos, indices)
    return {"positions": pos, "normals": normals, "uvs": uvs, "indices": indices}


def make_hydrofoil_fin(
    span_fn,
    chord_fn,
    thick_fn,
    sweep_fn,
    dihedral_fn,
    scallop_fn=None,
    n_span: int = 24,
    n_chord: int = 24,
    mirror_x: bool = False,
    root_offset=(0.0, 0.0, 0.0),
    rot_euler=(0.0, 0.0, 0.0),
    uv_rect=(0.0, 0.0, 1.0, 1.0),
) -> dict:
    """
    Build a smooth, watertight hydrofoil flipper/fin/wing with realistic NACA-inspired
    thick leading edge, tapering trailing edge, curved sweep, arched dihedral, and optional
    scalloped webbed finger/toe tips!
    span parameter u in [0, 1] runs from root to tip.
    chord wrap theta in [0, 2pi] wraps around top & bottom of the airfoil.
    """
    u_vals = np.linspace(0.0, 1.0, n_span + 1)
    # Concentrate slightly near root & tip for smooth rounding
    u_vals = 0.5 - 0.5 * np.cos(u_vals * np.pi)
    th_vals = np.linspace(0.0, 2.0 * np.pi, n_chord + 1)

    uu = u_vals[:, None]
    tt = th_vals[None, :]

    # Tip rounding envelope
    tip_env = np.sqrt(np.clip(1.0 - np.power(np.maximum(uu - 0.92, 0.0) / 0.08, 2.0), 1e-6, 1.0))
    root_flare = 1.0 + 0.25 * np.exp(-uu * 9.0)

    span = span_fn(uu)
    chord = chord_fn(uu) * tip_env
    thick = thick_fn(uu) * tip_env * root_flare
    sweep_z = sweep_fn(uu)
    dihedral_y = dihedral_fn(uu)

    # Airfoil profile in chord coordinate c in [-0.5, 0.5] (+0.5 = leading edge, -0.5 = trailing edge)
    # Using cosine parametrization: cos(tt) = +1 at leading edge (tt=0), -1 at trailing edge (tt=pi)
    c_norm = 0.5 * np.cos(tt)  # [-0.5, +0.5]
    # NACA-like teardrop thickness distribution: fuller near leading edge, sleek at trailing edge
    x_c = 0.5 - c_norm  # 0 at leading edge, 1 at trailing edge
    airfoil_t = np.sin(tt) * (0.65 + 0.55 * (1.0 - 0.65 * x_c))

    # Optional webbed toe scallops along the trailing/tip edge
    scallop = 0.0
    if scallop_fn is not None:
        scallop = scallop_fn(uu, tt)

    local_x = np.broadcast_to(span * (1.0 + scallop * 0.12), (n_span + 1, n_chord + 1)).copy()
    local_z = np.broadcast_to(sweep_z + c_norm * chord * (1.0 + scallop * 0.14), (n_span + 1, n_chord + 1)).copy()
    local_y = np.broadcast_to(dihedral_y + airfoil_t * thick * (1.0 + scallop * 0.25), (n_span + 1, n_chord + 1)).copy()

    # Close the very tip cleanly
    local_y[-1, :] = dihedral_y[-1, 0]
    local_z[-1, :] = sweep_z[-1, 0]

    pts = np.stack([local_x, local_y, local_z], axis=-1).reshape(-1, 3)

    # Apply Euler rotation (rx, ry, rz)
    rx, ry, rz = rot_euler
    if rx != 0.0 or ry != 0.0 or rz != 0.0:
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        R = Rz @ Ry @ Rx
        pts = pts @ R.T

    pts += np.asarray(root_offset, dtype=np.float64)
    if mirror_x:
        pts[:, 0] = -pts[:, 0]

    pos = pts.astype(np.float32)

    u0, v0, u1, v1 = uv_rect
    uv_u = lerp(u0, u1, np.broadcast_to(uu, (n_span + 1, n_chord + 1)))
    uv_v = lerp(v0, v1, np.broadcast_to(0.5 + 0.5 * np.cos(tt), (n_span + 1, n_chord + 1)))
    uvs = np.stack([uv_u, uv_v], axis=-1).reshape(-1, 2).astype(np.float32)

    indices = make_grid_indices(n_span, n_chord, flip=mirror_x)
    indices = ensure_outward_winding(pos, indices)
    normals = compute_smooth_normals(pos, indices)
    return {"positions": pos, "normals": normals, "uvs": uvs, "indices": indices}


def make_sphere(center=(0, 0, 0), radii=(1, 1, 1), n_lat: int = 20, n_lon: int = 28, rot_euler=(0, 0, 0)) -> dict:
    """Create a smooth ellipsoid/sphere with clean UVs (equator mapped nicely, forward +Z at u=0.5, v=0.5)."""
    lat = np.linspace(-np.pi * 0.5, np.pi * 0.5, n_lat + 1)[:, None]
    lon = np.linspace(-np.pi, np.pi, n_lon + 1)[None, :]

    # Standard sphere where lon=0, lat=0 points along +Z
    x = np.cos(lat) * np.sin(lon) * radii[0]
    y = np.broadcast_to(np.sin(lat) * radii[1], x.shape)
    z = np.cos(lat) * np.cos(lon) * radii[2]

    pts = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    rx, ry, rz = rot_euler
    if rx != 0.0 or ry != 0.0 or rz != 0.0:
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        pts = pts @ (Rz @ Ry @ Rx).T
    pts += np.asarray(center, dtype=np.float64)

    u = np.broadcast_to((lon + np.pi) / (2.0 * np.pi), (n_lat + 1, n_lon + 1))
    v = np.broadcast_to(1.0 - (lat + np.pi * 0.5) / np.pi, (n_lat + 1, n_lon + 1))
    uvs = np.stack([u, v], axis=-1).reshape(-1, 2).astype(np.float32)

    pos = pts.astype(np.float32)
    indices = make_grid_indices(n_lat, n_lon)
    indices = ensure_outward_winding(pos, indices)
    normals = compute_smooth_normals(pos, indices)
    return {"positions": pos, "normals": normals, "uvs": uvs, "indices": indices}


def assign_chain_weights_by_axis(positions: np.ndarray, bone_indices: list, axis_coords: list, axis: int = 2, sigma_scale: float = 0.62):
    """
    Smoothly assign vertex skinning weights along a spine/tail/wing chain of bones
    using Gaussian falloff along the chosen axis (0=X, 1=Y, 2=Z).
    Returns (joints (N,4) uint16, weights (N,4) float32).
    """
    vals = positions[:, axis]
    K = len(bone_indices)
    coords = np.asarray(axis_coords, dtype=np.float64)
    # Estimate spacing
    if K > 1:
        spacings = np.abs(np.diff(coords))
        avg_sp = float(np.mean(spacings))
    else:
        avg_sp = 1.0
    sigma = max(avg_sp * sigma_scale, 1e-4)

    # Compute raw weights for each bone in chain
    raw = np.zeros((len(positions), K), dtype=np.float64)
    for k in range(K):
        # Clamp outside ends so end vertices strongly follow end bones
        if k == 0 and K > 1:
            d = np.where((vals - coords[0]) * np.sign(coords[0] - coords[1]) > 0, 0.0, vals - coords[0])
        elif k == K - 1 and K > 1:
            d = np.where((vals - coords[-1]) * np.sign(coords[-1] - coords[-2]) > 0, 0.0, vals - coords[-1])
        else:
            d = vals - coords[k]
        raw[:, k] = np.exp(-0.5 * (d / sigma) ** 2)

    # Take top 4 bones per vertex
    order = np.argsort(-raw, axis=1)[:, :min(4, K)]
    joints = np.zeros((len(positions), 4), dtype=np.uint16)
    weights = np.zeros((len(positions), 4), dtype=np.float32)
    bone_arr = np.asarray(bone_indices, dtype=np.uint16)

    for col in range(order.shape[1]):
        b_col = order[:, col]
        joints[:, col] = bone_arr[b_col]
        weights[:, col] = raw[np.arange(len(positions)), b_col]

    wsum = np.sum(weights, axis=1, keepdims=True)
    weights = np.where(wsum > 1e-6, weights / np.maximum(wsum, 1e-6), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    return joints, weights


def assign_rigid_weight(n_verts: int, bone_idx: int):
    joints = np.zeros((n_verts, 4), dtype=np.uint16)
    joints[:, 0] = bone_idx
    weights = np.zeros((n_verts, 4), dtype=np.float32)
    weights[:, 0] = 1.0
    return joints, weights


# ---------------------------------------------------------------------------
# Painterly BotW / Ghibli Anime Texture Generators
# ---------------------------------------------------------------------------

def tileable_fbm(h: int, w: int, octaves: int = 4, seed: int = 42, scale: float = 8.0) -> np.ndarray:
    """Fast tileable fBm painterly noise in [0, 1] using FFT spectral synthesis."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(h)[:, None] * h
    fx = np.fft.fftfreq(w)[None, :] * w
    r = np.sqrt(fx * fx + fy * fy)
    # Band-limited pink/watercolor spectrum
    amp = np.where(r > 0.5, np.power(np.maximum(r, 1.0), -1.65) * np.exp(-((r / (scale * (2 ** (octaves - 1)))) ** 2)), 0.0)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(h, w))
    spec = amp * (np.cos(phase) + 1j * np.sin(phase))
    field = np.fft.ifft2(spec).real
    lo, hi = field.min(), field.max()
    if hi - lo < 1e-8:
        return np.zeros((h, w), dtype=np.float32)
    return ((field - lo) / (hi - lo)).astype(np.float32)


def make_anime_eye_texture(
    size: int = 512,
    top_color=(18, 28, 62),
    mid_color=(36, 78, 128),
    bottom_glow=(96, 198, 224),
    pupil_color=(10, 14, 30),
    horizontal_pupil: bool = False,
) -> Image.Image:
    """
    Paint a lush, glossy Zelda BotW / Studio Ghibli style anime eye texture!
    Mapped onto sphere where u=0.5, v=0.5 faces directly forward (+Z).
    """
    img = Image.new("RGBA", (size, size), (245, 248, 252, 255))
    arr = np.array(img, dtype=np.float32)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    # Center of iris at (0.5, 0.5)
    dx = (xx / size - 0.5) * 2.0
    dy = (yy / size - 0.5) * 2.0
    # Adjust aspect for equirectangular sphere distortion near equator
    r = np.sqrt((dx * 2.05) ** 2 + (dy * 1.15) ** 2)

    # Sclera subtle cool top shadow
    sclera = np.ones((size, size, 3), dtype=np.float32) * np.array([248, 250, 255], dtype=np.float32)
    sclera_shadow = np.clip((0.15 - dy) * 1.4, 0.0, 1.0)[:, :, None]
    sclera = sclera * (1.0 - 0.12 * sclera_shadow) + np.array([185, 205, 232]) * (0.12 * sclera_shadow)

    # Iris radius
    iris_r = 0.52
    iris_mask = 1.0 - smoothstep(iris_r - 0.025, iris_r + 0.025, r)

    # Vertical gradient inside iris
    iy = np.clip((dy * 1.15 + iris_r) / (2.0 * iris_r), 0.0, 1.0)
    top_c = np.array(top_color, dtype=np.float32)
    mid_c = np.array(mid_color, dtype=np.float32)
    bot_c = np.array(bottom_glow, dtype=np.float32)

    iris_col = np.where(
        iy[:, :, None] < 0.55,
        lerp(top_c, mid_c, (iy / 0.55)[:, :, None]),
        lerp(mid_c, bot_c, ((iy - 0.55) / 0.45)[:, :, None]),
    )
    # Radial fiber streaks in iris
    ang = np.arctan2(dy * 1.15, dx * 2.05)
    rays = 0.5 + 0.5 * np.sin(ang * 28.0) * np.cos(ang * 11.0 + 0.7)
    iris_col += rays[:, :, None] * 14.0 * smoothstep(0.18, 0.45, r)[:, :, None]

    # Dark limbal outer ring around iris
    limbal = smoothstep(iris_r - 0.09, iris_r - 0.02, r) * iris_mask
    iris_col = lerp(iris_col, np.array(pupil_color, dtype=np.float32), limbal[:, :, None] * 0.75)

    # Luminous bottom crescent glow inside iris (classic anime eye shimmer!)
    crescent = smoothstep(0.55, 0.85, iy) * (1.0 - smoothstep(iris_r - 0.14, iris_r - 0.04, r))
    iris_col = lerp(iris_col, bot_c * 1.25 + 35.0, crescent[:, :, None] * 0.75)

    # Pupil
    if horizontal_pupil:
        # Octopus iconic horizontal rectangular-oval pupil
        px = np.abs(dx * 2.05) / 0.24
        py = np.abs(dy * 1.15) / 0.085
        pd = np.power(px ** 4 + py ** 4, 0.25)
        pupil_mask = 1.0 - smoothstep(0.92, 1.05, pd)
    else:
        pupil_mask = 1.0 - smoothstep(0.22, 0.26, r)
    iris_col = lerp(iris_col, np.array(pupil_color, dtype=np.float32), pupil_mask[:, :, None])

    # Combine sclera and iris
    rgb = lerp(sclera, iris_col, iris_mask[:, :, None])

    # Crisp Anime Catchlights (big primary upper-left highlight + secondary lower-right glint!)
    h1 = np.sqrt(((dx * 2.05 + 0.18) / 0.14) ** 2 + ((dy * 1.15 + 0.18) / 0.12) ** 2)
    hl1 = 1.0 - smoothstep(0.75, 1.0, h1)
    h2 = np.sqrt(((dx * 2.05 - 0.21) / 0.065) ** 2 + ((dy * 1.15 - 0.17) / 0.065) ** 2)
    hl2 = 1.0 - smoothstep(0.75, 1.0, h2)
    h3 = np.sqrt(((dx * 2.05 + 0.29) / 0.045) ** 2 + ((dy * 1.15 - 0.02) / 0.045) ** 2)
    hl3 = 1.0 - smoothstep(0.75, 1.0, h3)

    hl = np.clip(hl1 + hl2 * 0.9 + hl3 * 0.65, 0.0, 1.0)[:, :, None]
    rgb = lerp(rgb, np.array([255.0, 255.0, 255.0], dtype=np.float32), hl)

    arr[:, :, :3] = np.clip(rgb, 0, 255)
    arr[:, :, 3] = 255
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")
