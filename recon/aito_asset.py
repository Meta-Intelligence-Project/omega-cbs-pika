"""Load metric AITO M9 splats or sample them from a user-supplied BeamNG archive."""

import argparse
import tempfile
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np

# Production AITO M9, https://aito.auto/model/m9/configuration/
LENGTH_M = 5.23
MESH_ROOT = "vehicles/gsraitom9/"
GLAZING = {
    f"gsraitom9_{name}" for name in ("glass", "clearglass", "darkglass", "glass_dmg")
}
PAINTS = ("gsraitom9", "gsraitom9_secondary")
SPACING_M = 0.019


def load_aito(path, scale=1.0):
    """Normalize FLU body length to 5.23 m and apply the dimensionless user scale."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("AITO scale must be positive and finite")
    with np.load(path, allow_pickle=False) as asset:
        xyz = np.asarray(asset["xyz"], dtype=np.float64)
        rgb = asset["rgb"]
        radius = np.asarray(asset["radius"], dtype=np.float64)
    if not (
        xyz.ndim == 2
        and xyz.shape[1] == 3
        and len(xyz)
        and xyz.shape == rgb.shape
        and rgb.dtype == np.uint8
        and radius.shape == (len(xyz),)
        and np.isfinite(xyz).all()
        and np.isfinite(radius).all()
        and np.all(radius > 0)
    ):
        raise ValueError(
            "Expected nonempty AITO XYZ, RGB bytes, and positive Gaussian radii"
        )
    low, high = xyz.min(axis=0), xyz.max(axis=0)
    length = high[0] - low[0]
    if not np.isfinite(length) or length <= 0:
        raise ValueError("AITO points must have a positive FLU X span")
    origin = (low + high) / 2
    origin[2] = low[2]
    factor = scale * LENGTH_M / length
    coords = ((xyz - origin) * factor).astype(np.float32)
    spacing = (radius * factor).astype(np.float32)
    if not (
        np.isfinite(coords).all() and np.isfinite(spacing).all() and np.all(spacing > 0)
    ):
        raise ValueError("AITO scale is out of range for the rasterizer")
    return coords, rgb, spacing


def place_aito(cloud, asset_to_ego):
    """Apply a rigid FLU-to-ego pose to the centered, ground-aligned asset."""
    pose = np.asarray(asset_to_ego, dtype=np.float32)
    if not (
        pose.shape == (4, 4)
        and np.isfinite(pose).all()
        and np.allclose(pose[3], (0, 0, 0, 1))
        and np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
        and np.isclose(np.linalg.det(pose[:3, :3]), 1)
    ):
        raise ValueError("Expected a rigid 4x4 asset-to-ego transform")
    xyz, rgb, sigma = cloud
    return xyz @ pose[:3, :3].T + pose[:3, 3], rgb, sigma


def _wheel_instances(points, tire):
    if tire:
        axles = ((0.81, -1.41, 0.30, 1.06), (0.815, 1.415, 0.31, 1.07))
    else:
        axles = ((0.815, -1.41, 0.30, 1.0), (0.82, 1.415, 0.31, 1.07))
    for x, y, z, width in axles:
        for side in (1, -1):
            yield points * (width * side, side, 1) + (x * side, y, z)


def _primitives(doc):
    for instance in doc.scene.objects("geometry"):
        for surface in instance.primitives():
            material = surface.material
            name = material.name
            if name in GLAZING or name == "gsraitom9_plate":
                continue
            triangles = surface.vertex[surface.vertex_index]
            uv = [
                coords[ids][:, :, :2]
                for coords, ids in zip(
                    surface.texcoordset, surface.texcoord_indexset, strict=True
                )
            ]
            parts = (triangles,)
            if name in {"gsraitom9_wheel", "gsraitom9_tire"}:
                parts = _wheel_instances(triangles, tire=name == "gsraitom9_tire")
            for part in parts:
                canonical = part[:, :, [1, 0, 2]].astype(np.float32)
                canonical[:, :, 0] *= -1
                yield material, canonical, uv


def _load_colors(archive, json5):
    preset = json5.loads(archive.read(MESH_ROOT + "stock1.pc").decode("utf-8"))
    paint = dict(
        zip(
            PAINTS,
            [part["baseColor"][:3] for part in preset["paints"][:2]],
            strict=True,
        )
    )
    sources = (
        "dynamicDecals/main.materials.json",
        "material/interior1.materials.json",
        "material/wheel.materials.json",
        "material/lights.materials.json",
        "material/signal.materials.json",
    )
    stages = {}
    for path in sources:
        for name, material in json5.loads(
            archive.read(MESH_ROOT + path).decode("utf-8")
        ).items():
            stages[name] = material["Stages"][0]
    return paint, stages


def _material_color(material, paint, stages, collada):
    name = material.name
    diffuse = material.effect.diffuse
    if name in paint:
        return np.asarray(paint[name], dtype=np.float32), None, 0
    if name == "gsraitom9_wheel":
        return np.ones(3, np.float32), MESH_ROOT + "txt/wheel_BC.png", 0
    if name == "gsraitom9_screen":
        return np.ones(3, np.float32), MESH_ROOT + "txt/screen.png", 0
    stage = stages.get(name, {})
    texture = stage.get("baseColorMap")
    if texture:
        texture = texture.lstrip("/")
    elif isinstance(diffuse, collada.material.Map):
        texture = (
            MESH_ROOT + "txt/" + PurePosixPath(diffuse.sampler.surface.image.path).name
        )
    fallback = diffuse[:3] if isinstance(diffuse, (tuple, list)) else (1, 1, 1)
    factor = np.asarray(
        (stage.get("baseColorFactor") or fallback)[:3], dtype=np.float32
    )
    return factor, texture, int(stage.get("diffuseMapUseUV") or 0)


def _texture_rgb(texture, uv):
    height, width = texture.shape[:2]
    x = np.floor(np.mod(uv[:, 0], 1) * width).astype(np.intp)
    y = np.floor((1 - np.mod(uv[:, 1], 1)) * height).astype(np.intp) % height
    return texture[y, x]


def convert(archive_path, output_path):
    """Sample the HIMA AITO M9 0.36 mesh and stock material colors to a splat NPZ."""
    import collada
    import json5
    from PIL import Image

    rng = np.random.default_rng(4813)
    xyz, rgb = [], []
    textures = {}
    with ZipFile(archive_path) as archive:
        files = set(archive.namelist())
        paint, stages = _load_colors(archive, json5)
        doc = collada.Collada(
            BytesIO(archive.read(MESH_ROOT + "3dmodel/gsraitom9.dae"))
        )
        parts = list(_primitives(doc))
        lower = np.min([p.min(axis=(0, 1)) for _, p, _ in parts], axis=0)
        upper = np.max([p.max(axis=(0, 1)) for _, p, _ in parts], axis=0)
        origin = (lower + upper) / 2
        origin[2] = lower[2]
        scale = LENGTH_M / float(upper[0] - lower[0])
        for material, points, uv in parts:
            points = (points - origin) * scale
            normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
            area = np.linalg.norm(normals, axis=1).astype(np.float64) / 2
            total = float(area.sum())
            if total <= 0:
                continue
            count = int(np.ceil(total / SPACING_M**2))
            faces = rng.choice(len(area), size=count, p=area / total)
            a, b = rng.random((2, count), dtype=np.float32)
            reflect = a + b > 1
            a[reflect], b[reflect] = 1 - a[reflect], 1 - b[reflect]
            weights = np.stack((1 - a - b, a, b), axis=1)
            xyz.append(np.einsum("ni,nij->nj", weights, points[faces]))
            factor, texture, uv_set = _material_color(material, paint, stages, collada)
            color = factor
            if texture in files and uv:
                if texture not in textures:
                    with Image.open(BytesIO(archive.read(texture))) as image:
                        srgb = np.asarray(image.convert("RGB"), np.float32) / 255
                    textures[texture] = np.where(
                        srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4
                    )
                coords = np.einsum(
                    "ni,nij->nj", weights, uv[min(uv_set, len(uv) - 1)][faces]
                )
                color = factor * _texture_rgb(textures[texture], coords)
            normal = normals[faces] / (2 * area[faces, None])
            key = np.array([0.27, -0.39, 0.88])
            light = 0.45 + 0.42 * np.abs(normal @ key) + 0.13 * np.abs(normal[:, 2])
            linear = np.clip(color * light[:, None], 0, 1)
            display = np.where(
                linear < 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
            )
            rgb.append(np.rint(display * 255).astype(np.uint8))

    xyz = np.concatenate(xyz)
    rgb = np.concatenate(rgb)
    radius = np.full(len(xyz), 0.525 * SPACING_M, np.float32)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_path.parent) as directory:
        staged = Path(directory) / "asset.npz"
        np.savez_compressed(staged, xyz=xyz, rgb=rgb, radius=radius)
        staged.replace(output_path)
    return len(xyz)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="HIMA AITO M9 0.36 BeamNG zip")
    parser.add_argument("output", type=Path, help="Output NPZ for the inference script")
    args = parser.parse_args()
    print(
        f"Prepared {convert(args.archive, args.output):,} AITO splats at {args.output}"
    )
