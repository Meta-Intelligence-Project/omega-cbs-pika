"""Metric back-projection, novel-view rendering, and ego-frame annotations."""

import ctypes
import hashlib
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from aito_asset import load_aito, place_aito

__all__ = [
    "Renderer",
    "cloud_from_depth",
    "load_aito",
    "overlay_annotations",
    "place_aito",
]

NEAR = 0.05
HOOD_ROWS = 240
HOOD_REFERENCE_HEIGHT = 704
TILE = 16
MIN_VARIANCE = 0.3
OPACITY = 0.999
BACKGROUND_WEIGHT = 0.02
# Full support of the kernel's linear weight before its 1/256 cutoff.
SUPPORT_POWER = 2 * 0.7729 / 0.3525


def _sigma(points, valid, footprint):
    spacing = np.full(valid.shape, np.inf, np.float32)
    neighbors = ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:]))
    for first, second in neighbors:
        delta = points[first] - points[second]
        distance = np.linalg.norm(delta, axis=-1)
        distance[~(valid[first] & valid[second] & (distance > 0))] = np.inf
        np.minimum(spacing[first], distance, out=spacing[first])
        np.minimum(spacing[second], distance, out=spacing[second])
    missing = ~np.isfinite(spacing)
    spacing[missing] = footprint[missing]
    return np.minimum(0.5 * spacing, 0.05)


def cloud_from_depth(depth, rgb, intrinsics, cameras, *, hood_rows=HOOD_ROWS):
    """Use optical-Z maps and GT optical-to-ego cameras in the same input order."""
    depth = np.asarray(depth, dtype=np.float32)
    rgb = np.asarray(rgb)
    if depth.ndim != 3 or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected depth (C,H,W) and RGB bytes (C,H,W,3)")
    if not 0 <= hood_rows <= HOOD_REFERENCE_HEIGHT:
        raise ValueError(f"Hood rows must be between 0 and {HOOD_REFERENCE_HEIGHT}")
    if not cameras:
        raise ValueError("Expected at least one source camera")
    height, width = depth.shape[1:]
    v, u = np.indices((height, width), dtype=np.float32)
    pixels = np.stack((u, v), axis=-1)
    cloud = []
    for (name, camera), z, image, k in zip(
        cameras.items(), depth, rgb, intrinsics, strict=True
    ):
        k = np.asarray(k, dtype=np.float32)
        pose = np.asarray(camera["camera_to_ego"], dtype=np.float32)
        valid = np.isfinite(z) & (z > 0)
        inv_focal = np.linalg.inv(k[:2, :2])
        rays = (pixels - k[:2, 2]) @ inv_focal.T
        if name == "cam_1" and hood_rows:
            native = np.asarray(camera["K"], dtype=np.float32)
            native_y = rays @ native[1, :2] + native[1, 2]
            cutoff = camera["height"] * (
                (HOOD_REFERENCE_HEIGHT - hood_rows) / HOOD_REFERENCE_HEIGHT
            )
            valid &= native_y < cutoff
        z = np.where(valid, z, 0)
        points = np.concatenate((rays * z[..., None], z[..., None]), axis=-1)
        valid &= np.isfinite(points).all(axis=-1)
        pixel_width = np.sqrt(np.prod(np.linalg.norm(inv_focal, axis=0)))
        radii = _sigma(points, valid, z * pixel_width)
        xyz = points[valid] @ pose[:3, :3].T + pose[:3, 3]
        cloud.append((xyz, image[valid], radii[valid]))
    return tuple(np.concatenate(parts) for parts in zip(*cloud))


@lru_cache(maxsize=1)
def _native_rasterizer():
    source = Path(__file__).resolve().with_name("splat.cpp")
    signature = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    cache = cache_root / "recon-splat" / os.uname().machine
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"point-cloud-{signature}.so"
    if not target.is_file():
        fd, temp = tempfile.mkstemp(dir=cache, suffix=".so")
        os.close(fd)
        try:
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-O3",
                    "-fPIC",
                    "-shared",
                    "-fopenmp",
                    str(source),
                    "-o",
                    temp,
                ],
                check=True,
            )
            os.replace(temp, target)
        finally:
            Path(temp).unlink(missing_ok=True)
    render = ctypes.CDLL(str(target)).rasterize
    array = np.ctypeslib.ndpointer
    f32 = array(np.float32, flags="C_CONTIGUOUS")
    f64 = array(np.float64, flags="C_CONTIGUOUS")
    u8 = array(np.uint8, flags="C_CONTIGUOUS")
    render.argtypes = [
        ctypes.c_int,
        f32,
        u8,
        f32,
        f64,
        f64,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        u8,
    ]
    render.restype = ctypes.c_int
    return render


def _point_cloud(scene, intrinsics, pose, width, height):
    image = np.empty((height, width, 3), np.uint8)
    if _native_rasterizer()(
        len(scene[0]), *scene, intrinsics, pose, NEAR, height, width, image
    ):
        raise RuntimeError("CPU point-cloud renderer failed")
    return image


def _aligned(n, multiple):
    return ((n + multiple - 1) // multiple) * multiple


def _cbs_projection(scene, k, c2ego, width, height):
    xyz, rgb, sigma = scene
    x, y, z = ((xyz - c2ego[:3, 3]) @ c2ego[:3, :3]).T
    front = np.flatnonzero(
        (z > NEAR)
        & np.isfinite(z)
        & np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(sigma)
        & (sigma > 0)
    )
    z = z[front]
    x, y = x[front] / z, y[front] / z
    du = k[0, 0] * x + k[0, 1] * y
    dv = k[1, 0] * x + k[1, 1] * y
    u, v = du + k[0, 2], dv + k[1, 2]

    # Project isotropic covariance with the pinhole Jacobian, bounded near the frustum edge.
    du = du.clip(-0.65 * width, 0.65 * width)
    dv = dv.clip(-0.65 * height, 0.65 * height)
    scaled = (sigma[front] / z) ** 2
    focal = k[:2, :2] @ k[:2, :2].T
    a = scaled * (focal[0, 0] + du * du) + MIN_VARIANCE
    b = scaled * (focal[0, 1] + du * dv)
    c = scaled * (focal[1, 1] + dv * dv) + MIN_VARIANCE
    support_x = np.floor(np.sqrt(a * SUPPORT_POWER) + 1)
    support_y = np.floor(np.sqrt(c * SUPPORT_POWER) + 1)
    xmin, ymin = u - support_x, v - support_y
    xmax, ymax = u + support_x, v + support_y
    keep = (xmin <= width - 1) & (ymin <= height - 1) & (xmax >= 0) & (ymax >= 0)
    a, b, c = a[keep], b[keep], c[keep]
    determinant = a * c - b * b
    means = np.stack((u[keep], v[keep]))
    conics = np.stack((c, -b, a)) / determinant
    covariance = np.stack((a, b, c))
    colors = rgb[front[keep]].T.astype(np.float32) / 255
    low = np.stack((xmin[keep], ymin[keep]), axis=1)
    high = np.stack((xmax[keep], ymax[keep]), axis=1)
    return means, conics, covariance, colors, z[keep], low, high


def _workspace_bounds(low, high, rows, cols, cores):
    # Tile-count bounding rectangles include two pixels for kernel rounding.
    limits = (cols - 1, rows - 1)
    x0, y0 = np.floor((low - 2) / TILE).clip(0, limits).astype(np.int32).T
    x1, y1 = np.floor((high + 2) / TILE).clip(0, limits).astype(np.int32).T + 1
    stride = cols + 1
    bins = (rows + 1) * stride
    row0, row1 = y0 * stride, y1 * stride
    delta = (
        np.bincount(row0 + x0, minlength=bins)
        + np.bincount(row1 + x1, minlength=bins)
        - np.bincount(row0 + x1, minlength=bins)
        - np.bincount(row1 + x0, minlength=bins)
    ).reshape(rows + 1, stride)
    counts = delta.cumsum(axis=0).cumsum(axis=1)[:rows, :cols].ravel()
    tile_max = int(counts.max())
    span = _aligned(len(counts), cores) // cores
    prefix = np.r_[0, counts.cumsum()]
    core_max = int((prefix[span:] - prefix[:-span]).max())
    return (
        _aligned(len(low) + 64, 2048),
        _aligned(tile_max + 64, 2048),
        _aligned(tile_max + 16, 16),
        _aligned(core_max + 64, 2048),
    )


class _CBS:
    def __init__(self, width, height, device):
        try:
            import acl
            import torch
            import torch_npu  # noqa: F401  Registers the backend with torch.

            try:
                from meta_gauss_render_cbs import cube_based_splatting
            except ModuleNotFoundError as error:
                if error.name != "meta_gauss_render_cbs":
                    raise
                from meta_gauss_render._C import cube_based_splatting
        except ImportError as error:
            raise RuntimeError(
                "CBS requires CANN Python ACL, torch_npu, and the CBS-enabled meta-gauss-render extension"
            ) from error

        self.width, self.height = width, height
        self.torch = torch
        self.operator = cube_based_splatting
        self.device = torch.device(device or "npu:0")
        if self.device.type != "npu":
            raise ValueError("The CBS renderer requires an npu device")
        with torch.npu.device(self.device):
            self.cores, status = acl.get_device_capability(
                torch.npu.current_device(), 1
            )
        if status != 0 or self.cores != 40:
            raise RuntimeError(f"CBS requires 40 AIV cores ({self.cores=}, {status=})")
        self.rows, self.cols = (
            _aligned(height, TILE) // TILE,
            _aligned(width, TILE) // TILE,
        )
        # The operator needs at least one tile per core even in tiny test renders.
        self.render_width = width
        if self.rows * self.cols < self.cores:
            self.cols = _aligned(self.cores, self.rows) // self.rows
            self.render_width = self.cols * TILE
        y, x = np.indices((self.rows, self.cols), dtype=np.float32)
        grid = np.stack((y.ravel(), x.ravel()), axis=1) * TILE
        self.grid = torch.from_numpy(grid).to(self.device)
        self.schedule = torch.zeros(
            6 * self.cores, dtype=torch.int32, device=self.device
        )

    def render(self, scene, intrinsics, pose):
        torch = self.torch
        means, conics, covars, colors, depth, low, high = _cbs_projection(
            scene,
            intrinsics.astype(np.float32),
            pose.astype(np.float32),
            self.width,
            self.height,
        )
        n = len(depth)
        if not n:
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)
        padded = _aligned(n, 64)
        bounds = _workspace_bounds(low, high, self.rows, self.cols, self.cores)

        def plane(values):
            values = np.atleast_2d(values)
            out = np.zeros((1, 1, len(values), padded), dtype=np.float32)
            out[0, 0, :, :n] = values
            return torch.from_numpy(out).to(self.device)

        with torch.npu.device(self.device), torch.inference_mode():
            count = torch.tensor([[n]], dtype=torch.int32, device=self.device)
            tiles, *_ = self.operator(
                plane(means),
                plane(np.full(n, OPACITY, dtype=np.float32)),
                plane(conics),
                plane(covars),
                count,
                self.grid,
                plane(colors),
                plane(depth),
                self.schedule,
                float(self.render_width),
                float(self.height),
                TILE,
                *bounds[:3],
                BACKGROUND_WEIGHT,
                bounds[3],
            )
            tiles = tiles.cpu().numpy().reshape(self.rows, self.cols, 4, TILE, TILE)
        image = (
            tiles[:, :, :3]
            .transpose(0, 3, 1, 4, 2)
            .reshape(self.rows * TILE, self.cols * TILE, 3)[: self.height, : self.width]
        )
        if not np.isfinite(image).all():
            raise FloatingPointError("CBS returned nonfinite RGB pixels")
        return np.rint(255 * image.clip(0, 1)).astype(np.uint8)


class Renderer:
    """CPU front-to-back spherical splats or Ascend additive CBS."""

    def __init__(self, method, device=None):
        if method not in {"point-cloud", "cbs"}:
            raise ValueError(f"Unknown rendering method {method!r}")
        self.method = method
        self.device = device
        self.cbs = {}

    def render(self, scene, intrinsics, camera_to_ego, width, height, *, car=None):
        if car is not None:
            scene = tuple(
                np.concatenate((first, second)) for first, second in zip(scene, car)
            )
        xyz, rgb, radius = scene
        scene = (
            np.ascontiguousarray(xyz, dtype=np.float32),
            np.ascontiguousarray(rgb),
            np.ascontiguousarray(radius, dtype=np.float32),
        )
        if not (
            scene[0].shape == scene[1].shape == (len(scene[0]), 3)
            and scene[1].dtype == np.uint8
            and scene[2].shape == (len(scene[0]),)
        ):
            raise ValueError("Expected Nx3 XYZ and RGB bytes, and N Gaussian radii")
        if (
            width <= 0
            or height <= 0
            or width * height >= 2**31
            or len(scene[0]) >= 2**31
        ):
            raise ValueError(
                "Image dimensions or point count exceed the supported range"
            )
        k = np.ascontiguousarray(intrinsics, dtype=np.float64)
        pose = np.ascontiguousarray(camera_to_ego, dtype=np.float64)
        if not (
            k.shape == (3, 3)
            and np.isfinite(k).all()
            and np.allclose(k[2], (0, 0, 1))
            and k[0, 0] > 0
            and k[1, 1] > 0
            and pose.shape == (4, 4)
            and np.isfinite(pose).all()
            and np.allclose(pose[3], (0, 0, 0, 1))
        ):
            raise ValueError("Expected finite pinhole K and 4x4 camera-to-ego matrices")
        if self.method == "point-cloud":
            return _point_cloud(scene, k, pose, width, height)
        key = width, height
        if key not in self.cbs:
            self.cbs[key] = _CBS(width, height, self.device)
        return self.cbs[key].render(scene, k, pose)


def overlay_annotations(
    image, frame_metadata, intrinsics, camera_to_ego, *, lanes=False, boxes=False
):
    """Draw selected ego-frame 3D boxes and lane segments into an RGB image."""
    import cv2

    segments = {}
    if boxes:
        box_lines = []
        for box in frame_metadata.get("boxes", []):
            length, width, height = np.asarray(box["size"]) / 2
            sin, cos = np.sin(box["yaw"]), np.cos(box["yaw"])
            corners = np.array(
                [
                    [x, y, z]
                    for x in (-length, length)
                    for y in (-width, width)
                    for z in (-height, height)
                ]
            )
            corners = (
                corners @ [[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]] + box["center"]
            )
            for axis in (1, 2, 4):
                box_lines.extend(
                    (corners[i], corners[i ^ axis]) for i in range(8) if not i & axis
                )
        segments[(253, 196, 58)] = box_lines
    if lanes:
        for lane in frame_metadata.get("lanes", []):
            points = np.asarray(lane["xyz_vehicle"], dtype=float).reshape(-1, 3)
            valid = (
                np.asarray(lane.get("xy_valid", True), dtype=bool)
                & np.asarray(lane.get("z_valid", True), dtype=bool)
                & np.isfinite(points).all(axis=1)
            )
            color = (255, 108, 223) if lane["kind"] == "centerline" else (61, 235, 184)
            continuous = valid[:-1] & valid[1:]
            segments.setdefault(color, []).extend(
                zip(points[:-1][continuous], points[1:][continuous])
            )
    pose = np.asarray(camera_to_ego)
    k = np.asarray(intrinsics)
    height, width = image.shape[:2]
    output = image.copy()
    for color, lines in segments.items():
        if not len(lines):
            continue
        local = (np.asarray(lines) - pose[:3, 3]) @ pose[:3, :3]
        local = local[
            np.isfinite(local).all(axis=(1, 2)) & (local[:, :, 2] >= NEAR).any(axis=1)
        ]
        for end in (0, 1):
            behind = local[:, end, 2] < NEAR
            first, second = local[behind, end], local[behind, 1 - end]
            t = (NEAR - first[:, 2]) / (second[:, 2] - first[:, 2])
            local[behind, end] = first + (second - first) * t[:, None]
        screen = local @ k.T
        pixels = (
            np.rint(screen[:, :, :2] / screen[:, :, 2:])
            .clip(-(10**7), 10**7)
            .astype(np.int32)
        )
        clipped = []
        for first, second in pixels:
            visible, p1, p2 = cv2.clipLine(
                (0, 0, width, height), tuple(first), tuple(second)
            )
            if visible:
                clipped.append(np.array([p1, p2], np.int32))
        if clipped:
            cv2.polylines(output, clipped, False, color, 2, cv2.LINE_AA)
    return output
