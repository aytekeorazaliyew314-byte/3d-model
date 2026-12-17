from pathlib import Path
import numpy as np
import trimesh


def postprocess_glb(
    in_path: Path,
    out_path: Path,
    normalize_height: float = 1.78,
    center_ground: bool = True,
    target_faces: int = 0,
) -> Path:
    """Center X/Z, place base at Y=0, optionally scale height for Unity URP, and export clean GLB."""
    scene_or_mesh = trimesh.load(str(in_path), force="scene")

    if isinstance(scene_or_mesh, trimesh.Scene):
        bounds = scene_or_mesh.bounds
        if bounds is not None:
            min_pt, max_pt = bounds[0], bounds[1]
            size = max_pt - min_pt
            height = float(size[1])

            if normalize_height and normalize_height > 0 and height > 1e-5:
                scale = normalize_height / height
                scene_or_mesh.apply_transform(trimesh.transformations.scale_matrix(scale))
                bounds = scene_or_mesh.bounds
                min_pt, max_pt = bounds[0], bounds[1]

            if center_ground:
                cx = float((min_pt[0] + max_pt[0]) * 0.5)
                cz = float((min_pt[2] + max_pt[2]) * 0.5)
                min_y = float(min_pt[1])
                scene_or_mesh.apply_transform(
                    trimesh.transformations.translation_matrix([-cx, -min_y, -cz])
                )

        if target_faces and target_faces > 0:
            for geom_name, geom in list(scene_or_mesh.geometry.items()):
                if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > target_faces:
                    try:
                        scene_or_mesh.geometry[geom_name] = geom.simplify_quadric_decimation(
                            face_count=target_faces
                        )
                    except Exception:
                        pass

        scene_or_mesh.export(str(out_path), file_type="glb")
        return out_path

    # Fallback if single Trimesh returned
    mesh = scene_or_mesh
    bounds = mesh.bounds
    if bounds is not None:
        size = bounds[1] - bounds[0]
        height = float(size[1])
        if normalize_height and normalize_height > 0 and height > 1e-5:
            mesh.apply_scale(normalize_height / height)
            bounds = mesh.bounds
        if center_ground:
            cx = float((bounds[0][0] + bounds[1][0]) * 0.5)
            cz = float((bounds[0][2] + bounds[1][2]) * 0.5)
            mesh.apply_translation([-cx, -float(bounds[0][1]), -cz])

    if target_faces and target_faces > 0 and len(mesh.faces) > target_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
        except Exception:
            pass

    mesh.export(str(out_path), file_type="glb")
    return out_path
