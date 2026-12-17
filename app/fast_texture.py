import numpy as np
import trimesh
from PIL import Image


def _dilate_foreground(rgb: np.ndarray, mask: np.ndarray, iterations: int = 12) -> np.ndarray:
    """Propagate foreground RGB colors outward so silhouette-edge UVs never sample black."""
    out = rgb.astype(np.float32).copy()
    m = mask.copy()
    for _ in range(iterations):
        acc = np.zeros_like(out)
        cnt = np.zeros(m.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sm = np.roll(np.roll(m, dy, axis=0), dx, axis=1)
            sc = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            acc += sc * sm[..., None]
            cnt += sm.astype(np.float32)
        fill = (~m) & (cnt > 0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill][..., None]
        m = m | fill
    return np.clip(out, 0, 255).astype(np.uint8)


def _rasterize_silhouette(u_norm: np.ndarray, v_norm: np.ndarray, grid: int = 64) -> np.ndarray:
    """Rasterize projected normalized vertices (0..1) into a boolean 64x64 mask."""
    gx = np.clip((u_norm * (grid - 1)).astype(np.int32), 0, grid - 1)
    gy = np.clip(((1.0 - v_norm) * (grid - 1)).astype(np.int32), 0, grid - 1)
    sil = np.zeros((grid, grid), dtype=bool)
    sil[gy, gx] = True
    return sil


def _best_projection_axes(verts: np.ndarray, fg_mask: np.ndarray):
    """Find (u_axis, v_axis, flip_u) with highest 64x64 silhouette IoU against input mask."""
    grid = 64
    target = (
        np.array(
            Image.fromarray((fg_mask * 255).astype(np.uint8)).resize((grid, grid), Image.BILINEAR)
        )
        > 64
    )

    candidates = [
        (0, 1, False),
        (0, 1, True),
        (2, 1, False),
        (2, 1, True),
        (0, 2, False),
        (0, 2, True),
        (1, 2, False),
        (1, 2, True),
    ]

    step = max(1, len(verts) // 25000)
    sample = verts[::step]

    best_score = -1.0
    best_cfg = (0, 1, False)
    for u_ax, v_ax, flip_u in candidates:
        u = sample[:, u_ax]
        v = sample[:, v_ax]
        u_min, u_max = float(u.min()), float(u.max())
        v_min, v_max = float(v.min()), float(v.max())
        if (u_max - u_min) < 1e-6 or (v_max - v_min) < 1e-6:
            continue
        u_n = (u - u_min) / (u_max - u_min)
        if flip_u:
            u_n = 1.0 - u_n
        v_n = (v - v_min) / (v_max - v_min)

        sil = _rasterize_silhouette(u_n, v_n, grid=grid)
        inter = np.logical_and(sil, target).sum()
        union = np.logical_or(sil, target).sum()
        iou = float(inter) / float(union) if union > 0 else 0.0
        if iou > best_score:
            best_score = iou
            best_cfg = (u_ax, v_ax, flip_u)

    return best_cfg


def _sample_vertex_colors(dilated: np.ndarray, u_norm: np.ndarray, v_norm: np.ndarray) -> np.ndarray:
    """Bilinearly sample RGBA vertex colors safely from an RGB array."""
    ch, cw, _ = dilated.shape
    px = np.clip(u_norm * (cw - 1), 0.0, max(0.0, cw - 1.001))
    py = np.clip((1.0 - v_norm) * (ch - 1), 0.0, max(0.0, ch - 1.001))

    x_lo = np.floor(px).astype(np.int32)
    y_lo = np.floor(py).astype(np.int32)
    x_hi = np.minimum(x_lo + 1, cw - 1)
    y_hi = np.minimum(y_lo + 1, ch - 1)
    fx = (px - x_lo)[:, None]
    fy = (py - y_lo)[:, None]

    c00 = dilated[y_lo, x_lo].astype(np.float32)
    c10 = dilated[y_lo, x_hi].astype(np.float32)
    c01 = dilated[y_hi, x_lo].astype(np.float32)
    c11 = dilated[y_hi, x_hi].astype(np.float32)

    rgb_verts = (
        c00 * (1.0 - fx) * (1.0 - fy)
        + c10 * fx * (1.0 - fy)
        + c01 * (1.0 - fx) * fy
        + c11 * fx * fy
    )
    rgba_verts = np.empty((len(u_norm), 4), dtype=np.uint8)
    rgba_verts[:, :3] = np.clip(rgb_verts, 0, 255).astype(np.uint8)
    rgba_verts[:, 3] = 255
    return rgba_verts


def project_image_to_mesh(mesh: trimesh.Trimesh, pil_img: Image.Image) -> trimesh.Trimesh:
    """Fast (<2s, <50MB RAM) silhouette-aligned UV PBR texture projection for Unity URP & GLB."""
    if isinstance(mesh, trimesh.Scene):
        geoms = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            return mesh
        mesh = trimesh.util.concatenate(geoms)

    rgba_img = pil_img.convert("RGBA")
    arr = np.array(rgba_img)
    alpha = arr[..., 3]
    fg_mask = alpha > 20

    if np.all(fg_mask):
        rgb_f = arr[..., :3].astype(np.float32)
        bg = rgb_f[0, 0]
        fg_mask = np.linalg.norm(rgb_f - bg, axis=2) > 20.0
        if not np.any(fg_mask):
            fg_mask = np.ones(alpha.shape, dtype=bool)

    ys, xs = np.where(fg_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    crop_rgb = arr[y0:y1, x0:x1, :3]
    crop_mask = fg_mask[y0:y1, x0:x1]
    dilated = _dilate_foreground(crop_rgb, crop_mask, iterations=12)

    verts = np.asarray(mesh.vertices)
    if len(verts) == 0:
        return mesh

    u_ax, v_ax, flip_u = _best_projection_axes(verts, crop_mask)

    u = verts[:, u_ax]
    v = verts[:, v_ax]
    u_span = max(float(u.max() - u.min()), 1e-6)
    v_span = max(float(v.max() - v.min()), 1e-6)
    u_norm = np.clip((u - float(u.min())) / u_span, 0.0, 1.0)
    if flip_u:
        u_norm = 1.0 - u_norm
    v_norm = np.clip((v - float(v.min())) / v_span, 0.0, 1.0)

    # Prefer real UV-mapped PBR PNG texture (renders crisply in Unity URP & <model-viewer>)
    tex_img = Image.fromarray(dilated, mode="RGB")
    max_side = max(tex_img.size)
    if max_side > 1024:
        scale = 1024.0 / max_side
        tex_img = tex_img.resize(
            (max(1, int(tex_img.width * scale)), max(1, int(tex_img.height * scale))),
            Image.LANCZOS,
        )

    uv = np.column_stack([u_norm, v_norm]).astype(np.float32)
    try:
        from trimesh.visual.material import PBRMaterial

        mat = PBRMaterial(
            name="ProjectedAlbedo",
            baseColorTexture=tex_img,
            roughnessFactor=0.82,
            metallicFactor=0.0,
        )
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    except Exception:
        rgba_verts = _sample_vertex_colors(dilated, u_norm, v_norm)
        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=rgba_verts)

    return mesh
