#!/usr/bin/env python3
"""Reconstruct and render one rectified six-camera driving clip in metric units."""

from __future__ import annotations

import argparse
import json
import math
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fractions import Fraction
from heapq import merge
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.typing import NDArray


CAMERAS = ("cam_1", "cam_4", "cam_5", "cam_6", "cam_7", "cam_8")
VIRTUAL_SIZE = (960, 540)
VIRTUAL_FPS = 30
VIDEO_TIME_BASE = Fraction(1, 90_000)


@dataclass
class RenderFrame:
    source: int
    time: float
    intrinsics: NDArray
    camera_to_ego: NDArray
    asset_to_ego: NDArray


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clip",
        type=Path,
        required=True,
        help="clip directory containing frames/*/frame.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="output directory for videos and run.json",
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="unconditioned Omega checkpoint"
    )
    parser.add_argument(
        "--omega-repo",
        type=Path,
        required=True,
        help="compatible Omega source checkout",
    )
    parser.add_argument(
        "--device", default="auto", help="model device, e.g. npu:0, cuda:0, or cpu"
    )
    parser.add_argument(
        "--renderer", choices=("point-cloud", "cbs"), default="point-cloud"
    )
    parser.add_argument(
        "--cbs-device", help="CBS NPU, defaults to the model's NPU or npu:0"
    )
    parser.add_argument(
        "--view",
        choices=("forward", "orbit", "cam_1"),
        action="append",
        help="repeat to render several views (default: forward)",
    )
    parser.add_argument(
        "--aito-asset", type=Path, help="insert an AITO M9 from a colored splat NPZ"
    )
    parser.add_argument(
        "--asset-scale",
        type=float,
        default=1.0,
        help="AITO size multiplier (default: 1 = 5.23 m long)",
    )
    parser.add_argument("--lanes", action="store_true", help="draw 3D lane annotations")
    parser.add_argument("--boxes", action="store_true", help="draw 3D bounding boxes")
    parser.add_argument(
        "--start", type=int, default=0, help="first sorted source frame, zero-based"
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="maximum source frames in the joint inference pass",
    )
    args = parser.parse_args()
    if args.start < 0 or (args.max_frames is not None and args.max_frames < 1):
        parser.error("--start must be nonnegative and --max-frames must be positive")
    if not math.isfinite(args.asset_scale) or args.asset_scale <= 0:
        parser.error("--asset-scale must be finite and positive")
    if args.asset_scale != 1 and args.aito_asset is None:
        parser.error("--asset-scale requires --aito-asset")
    if args.cbs_device and args.renderer != "cbs":
        parser.error("--cbs-device requires --renderer cbs")
    return args


def load_metadata(clip, start, count):
    import numpy as np

    paths = sorted((clip / "frames").glob("*/frame.json"))
    paths = paths[start:] if count is None else paths[start : start + count]
    if not paths:
        raise ValueError(f"No selected frames under {clip / 'frames'}")
    metadata = []
    for path in paths:
        frame = json.loads(path.read_text())
        missing = set(CAMERAS) - frame["cameras"].keys()
        if missing:
            raise ValueError(
                f"{path} is missing the calibrated cameras {', '.join(sorted(missing))}"
            )
        # Keep a fixed allowlist even if the source exposes extra cameras or a different ordering.
        frame["cameras"] = {name: frame["cameras"][name] for name in CAMERAS}
        metadata.append(frame)
    timestamps = np.asarray(
        [frame["timestamp"] for frame in metadata], dtype=np.float64
    )
    if not np.isfinite(timestamps).all() or (np.diff(timestamps) <= 0).any():
        raise ValueError(
            "Selected timestamps must be finite, strictly increasing, and in seconds"
        )
    return [path.parent for path in paths], metadata, timestamps - timestamps[0]


def load_poses(metadata):
    import numpy as np

    rig = np.asarray([frame["ego_to_world"] for frame in metadata], dtype=np.float64)
    cameras = np.asarray(
        [
            [cam["camera_to_ego"] for cam in frame["cameras"].values()]
            for frame in metadata
        ],
        dtype=np.float64,
    )
    for name, poses in (("ego_to_world", rig), ("camera_to_ego", cameras)):
        if poses.shape[-2:] != (4, 4) or not np.isfinite(poses).all():
            raise ValueError(f"{name} must contain finite 4×4 transforms")
        rotation = poses[..., :3, :3]
        if (
            not np.allclose(poses[..., 3, :], (0, 0, 0, 1))
            or not np.allclose(
                rotation.swapaxes(-1, -2) @ rotation, np.eye(3), atol=1e-4
            )
            or not np.allclose(np.linalg.det(rotation), 1, atol=1e-4)
        ):
            raise ValueError(f"{name} must contain rigid poses with proper rotations")
    return rig, cameras


def load_images(folders, metadata):
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    from reconstruction import read_rgb

    def read_frame(item):
        folder, frame = item
        samples = [
            read_rgb(folder / cam["image"], cam["K"], (cam["width"], cam["height"]))
            for cam in frame["cameras"].values()
        ]
        images, intrinsics = zip(*samples, strict=True)
        return np.stack(images), np.stack(intrinsics)

    with ThreadPoolExecutor(max_workers=12) as pool:
        images, intrinsics = zip(
            *pool.map(read_frame, zip(folders, metadata, strict=True)), strict=True
        )
    return np.stack(images), np.stack(intrinsics)


def render_track(view, metadata, times, rig, camera_poses):
    import numpy as np
    from scipy.spatial.transform import Rotation, Slerp

    # Ground the asset at the center of the enabled camera mounts in the ego plane.
    anchor = camera_poses[:, :, :3, 3].mean(axis=1)
    anchor[:, 2] = 0
    if view == "cam_1":
        for source, time in enumerate(times):
            cam = metadata[source]["cameras"]["cam_1"]
            asset = np.eye(4)
            asset[:3, 3] = anchor[source]
            yield RenderFrame(
                source,
                float(time),
                np.asarray(cam["K"]),
                camera_poses[source, 0],
                asset,
            )
        return

    duration = times[-1]
    video_times = np.arange(round(duration * VIRTUAL_FPS) + 1) / VIRTUAL_FPS
    sample_times = np.minimum(video_times, duration)
    sample_times[-1] = duration
    rig_rotation = Rotation.from_matrix(rig[:, :3, :3])
    rotations = (
        Slerp(times, rig_rotation)(sample_times).as_matrix()
        if len(times) > 1
        else rig_rotation.as_matrix()
    )
    translations = np.stack(
        [np.interp(sample_times, times, axis) for axis in rig[:, :3, 3].T], axis=1
    )
    local_anchors = np.stack(
        [np.interp(sample_times, times, axis) for axis in anchor.T], axis=1
    )
    next_source = np.searchsorted(times, sample_times).clip(0, len(times) - 1)
    prev_source = (next_source - 1).clip(0)
    source_ids = np.where(
        sample_times - times[prev_source] <= times[next_source] - sample_times,
        prev_source,
        next_source,
    )

    width, height = VIRTUAL_SIZE
    focal = (width / 2) / np.tan(np.deg2rad(88 / 2))
    K = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
    pitch = np.deg2rad(-12)
    up = np.array([0, 0, 1])
    for time, sample_time, source, rotation, translation, offset in zip(
        video_times,
        sample_times,
        source_ids,
        rotations,
        translations,
        local_anchors,
        strict=True,
    ):
        center = rotation @ offset + translation
        heading = np.arctan2(rotation[1, 0], rotation[0, 0])
        if view == "orbit" and duration > 0:
            heading += 2 * np.pi * sample_time / duration
        horizontal = np.array([np.cos(heading), np.sin(heading), 0])
        right = np.cross(horizontal, up)
        forward = np.cos(pitch) * horizontal + np.sin(pitch) * up
        camera = np.eye(4)
        camera[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
        camera[:3, 3] = center - 9 * horizontal + 4.5 * up
        asset = np.eye(4)
        asset[:3, :3], asset[:3, 3] = rotation, center
        camera, asset = np.linalg.solve(rig[source], np.stack((camera, asset)))
        yield RenderFrame(int(source), float(time), K, camera, asset)


@contextmanager
def open_video(path, size, times, rate):
    import av
    import numpy as np

    width, height = size
    ticks = np.rint(np.asarray(times) / float(VIDEO_TIME_BASE)).astype(np.int64)
    steps = np.diff(ticks)
    if (steps <= 0).any():
        raise ValueError("Frame timestamps collapse at the MP4 time base")
    last = (
        round(float(np.median(steps)))
        if len(steps)
        else round(1 / (rate * VIDEO_TIME_BASE))
    )
    durations = dict(zip(map(int, ticks), map(int, np.r_[steps, last]), strict=True))
    with av.open(
        str(path),
        "w",
        options={"movflags": "+faststart", "video_track_timescale": "90000"},
    ) as movie:
        stream = movie.add_stream(
            "libx264", rate=rate, options={"crf": "17", "preset": "veryfast"}
        )
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.time_base = stream.codec_context.time_base = VIDEO_TIME_BASE
        stream.codec_context.thread_count = 2
        stream.codec_context.max_b_frames = 0

        def mux(packets):
            for packet in packets:
                tick = round(packet.pts * packet.time_base / VIDEO_TIME_BASE)
                packet.duration = round(
                    durations[tick] * VIDEO_TIME_BASE / packet.time_base
                )
                movie.mux(packet)

        def write(image, number):
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = int(ticks[number]), VIDEO_TIME_BASE
            mux(stream.encode(frame))

        yield write
        mux(stream.encode())


def render(
    args,
    work,
    metadata,
    times,
    rig,
    camera_poses,
    depth,
    rgb,
    intrinsics,
    asset,
    model_device,
):
    from rendering import Renderer, cloud_from_depth, overlay_annotations, place_aito

    views = tuple(dict.fromkeys(args.view or ["forward"]))
    tracks = {
        view: list(render_track(view, metadata, times, rig, camera_poses))
        for view in views
    }
    wide = metadata[0]["cameras"]["cam_1"]
    native_size = wide["width"], wide["height"]
    if "cam_1" in views and (
        any(dim % 2 for dim in native_size)
        or any(
            (m["cameras"]["cam_1"]["width"], m["cameras"]["cam_1"]["height"])
            != native_size
            for m in metadata
        )
    ):
        raise ValueError("cam_1 video requires a fixed even native image size")
    cbs_device = args.cbs_device or (
        model_device if model_device.startswith("npu") else None
    )
    renderer = Renderer(args.renderer, device=cbs_device)
    with ExitStack() as stack:
        sizes = {
            name: native_size if name == "cam_1" else VIRTUAL_SIZE for name in views
        }
        writers = {
            name: stack.enter_context(
                open_video(
                    work / f"{name}.mp4",
                    sizes[name],
                    [row.time for row in track],
                    10 if name == "cam_1" else VIRTUAL_FPS,
                )
            )
            for name, track in tracks.items()
        }
        jobs = [
            [(row.source, name, i, row) for i, row in enumerate(track)]
            for name, track in tracks.items()
        ]
        previous = None
        for source, name, i, row in merge(*jobs):
            frame = metadata[source]
            if source != previous:
                scene = cloud_from_depth(
                    depth[source], rgb[source], intrinsics[source], frame["cameras"]
                )
                previous = source
            car = place_aito(asset, row.asset_to_ego) if asset is not None else None
            image = renderer.render(
                scene, row.intrinsics, row.camera_to_ego, *sizes[name], car=car
            )
            if args.lanes or args.boxes:
                image = overlay_annotations(
                    image,
                    frame,
                    row.intrinsics,
                    row.camera_to_ego,
                    lanes=args.lanes,
                    boxes=args.boxes,
                )
            writers[name](image, i)
    return {f"{name}.mp4": len(track) for name, track in tracks.items()}


def run(args, work):
    import cv2

    from reconstruction import Omega, fit_metric_scale
    from rendering import load_aito

    cv2.setNumThreads(1)
    folders, metadata, times = load_metadata(args.clip, args.start, args.max_frames)
    asset = load_aito(args.aito_asset, args.asset_scale) if args.aito_asset else None
    rig, camera_poses = load_poses(metadata)
    gt_c2w = rig[:, None] @ camera_poses
    rgb, intrinsics = load_images(folders, metadata)
    print(
        f"Running joint inference on {len(rgb)} timestamps × {len(CAMERAS)} cameras",
        flush=True,
    )
    model = Omega(args.checkpoint, args.omega_repo, device=args.device)
    model_device = str(model.device)
    raw_depth, predicted_w2c = model.predict(rgb)
    del model
    scale, alignment = fit_metric_scale(gt_c2w, predicted_w2c)
    raw_depth *= scale
    print(f"Metric scale: {scale:.6g} m per model unit", flush=True)
    videos = render(
        args,
        work,
        metadata,
        times,
        rig,
        camera_poses,
        raw_depth,
        rgb,
        intrinsics,
        asset,
        model_device,
    )
    report = {
        "cameras": CAMERAS,
        "source_frames": len(rgb),
        "start": args.start,
        "device": model_device,
        "checkpoint": args.checkpoint.name,
        "alignment": alignment,
        "renderer": args.renderer,
        "aito_asset": args.aito_asset.name if args.aito_asset else None,
        "asset_scale": args.asset_scale if args.aito_asset else None,
        "lanes": args.lanes,
        "boxes": args.boxes,
        "videos": videos,
    }
    (work / "run.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    return videos


def main():
    import fcntl
    import os

    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    output_fd = os.open(args.output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(output_fd, fcntl.LOCK_EX)
        with TemporaryDirectory(prefix=".render-", dir=args.output) as temp:
            work = Path(temp)
            videos = run(args, work)
            for name in (*videos, "run.json"):
                (work / name).replace(args.output / name)
        print(f"Saved {', '.join(videos)} and run.json to {args.output}")
    finally:
        os.close(output_fd)


if __name__ == "__main__":
    main()
