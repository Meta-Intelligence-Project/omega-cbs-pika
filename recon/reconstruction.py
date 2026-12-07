"""RGB-only VGGT-Omega inference and metric scale from calibrated cameras."""

import sys
from pathlib import Path

import cv2
import numpy as np

INPUT_WH = (448, 256)
ENCODER_BATCH = 32
DENSE_BATCH = 8
ATTENTION_QUERY_TILE = 8192


def read_rgb(path, K, source_wh):
    """Read an RGB image and move its pinhole calibration to the model raster."""
    source_wh = np.asarray(source_wh, dtype=np.float64)
    resized_K = np.array(K, dtype=np.float64, copy=True)
    if (
        source_wh.shape != (2,)
        or not np.isfinite(source_wh).all()
        or np.any(source_wh <= 0)
        or resized_K.shape != (3, 3)
        or not np.isfinite(resized_K).all()
        or np.any(resized_K.diagonal()[:2] <= 0)
        or not np.allclose(resized_K[2], (0, 0, 1))
    ):
        raise ValueError(f"Invalid camera image size or calibration for {path}")
    mode = cv2.IMREAD_COLOR
    if np.all(source_wh >= 2 * np.asarray(INPUT_WH)):
        mode = cv2.IMREAD_REDUCED_COLOR_2
    bgr = cv2.imread(str(path), mode | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise OSError(f"Cannot read camera image {path}")
    rgb = cv2.cvtColor(
        cv2.resize(bgr, INPUT_WH, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
    )
    scale = np.asarray(INPUT_WH) / source_wh
    resized_K[:2] *= scale[:, None]
    resized_K[:2, 2] += (scale - 1) / 2
    return rgb, resized_K


def fit_metric_scale(gt_c2w, pred_w2c):
    """Fit the proper similarity from predicted camera centers to GT centers."""
    gt = np.asarray(gt_c2w, dtype=np.float64)
    pred = np.asarray(pred_w2c, dtype=np.float64)
    if gt.ndim < 3 or gt.shape[-2:] != (4, 4) or pred.shape != gt.shape[:-2] + (3, 4):
        raise ValueError(
            "Expected corresponding [..., 4, 4] GT camera-to-world and "
            "[..., 3, 4] predicted world-to-camera matrices"
        )
    target = gt[..., :3, 3].reshape(-1, 3)
    if len(target) < 3 or not (np.isfinite(gt).all() and np.isfinite(pred).all()):
        raise ValueError("Metric scale requires at least three finite camera pairs")
    pred_homogeneous = np.tile(np.eye(4), (len(target), 1, 1))
    pred_homogeneous[:, :3, :] = pred.reshape(-1, 3, 4)
    try:
        source = np.linalg.inv(pred_homogeneous)[:, :3, 3]
    except np.linalg.LinAlgError as error:
        raise ValueError("A predicted camera pose is singular") from error
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    centered_source = source - source_mean
    centered_target = target - target_mean
    covariance = centered_target.T @ centered_source / len(source)
    if np.linalg.matrix_rank(covariance) < 2:
        raise ValueError(
            "Metric scale requires non-collinear corresponding camera centers"
        )
    left, singular_values, right = np.linalg.svd(covariance)
    signs = np.ones(3)
    signs[-1] = np.sign(np.linalg.det(left @ right))
    rotation = (left * signs) @ right
    source_variance = np.sum(centered_source**2) / len(source)
    scale = float((singular_values @ signs) / source_variance)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The fitted camera scale must be finite and positive")
    translation = target_mean - scale * (rotation @ source_mean)
    residuals = np.linalg.norm(
        scale * (centered_source @ rotation.T) - centered_target, axis=1
    )
    return scale, {
        "method": "Direct Umeyama similarity from predicted to GT camera centers",
        "metres_per_prediction_unit": scale,
        "camera_count": len(target),
        "prediction_to_metric_rotation": rotation.tolist(),
        "prediction_to_metric_translation_m": translation.tolist(),
        "camera_center_rmse_m": float(np.sqrt(np.mean(residuals**2))),
        "camera_center_median_residual_m": float(np.median(residuals)),
        "camera_center_p95_residual_m": float(np.quantile(residuals, 0.95)),
    }


def _global_attention(torch, block, tokens, attention_dtype):
    """Tile the projection and queries while every query still sees all keys."""
    attention = block.attn
    count, channels = tokens.shape
    heads = attention.num_heads
    qkv = torch.empty(
        (3, 1, heads, count, channels // heads),
        device=tokens.device,
        dtype=attention_dtype,
    )
    for start in range(0, count, ATTENTION_QUERY_TILE):
        sl = slice(start, start + ATTENTION_QUERY_TILE)
        projection = attention.qkv(block.norm1(tokens[sl]))
        q, k, v = projection.reshape(-1, 3, heads, channels // heads).unbind(1)
        qkv[0, 0, :, sl] = attention.q_norm(q).transpose(0, 1)
        qkv[1, 0, :, sl] = attention.k_norm(k).transpose(0, 1)
        qkv[2, 0, :, sl] = v.transpose(0, 1)
    q, k, v = qkv.unbind(0)
    output = torch.empty_like(tokens)
    for start in range(0, count, ATTENTION_QUERY_TILE):
        sl = slice(start, start + ATTENTION_QUERY_TILE)
        attended = torch.nn.functional.scaled_dot_product_attention(
            q[:, :, sl].contiguous(), k, v
        )
        projected = attention.proj(attended.transpose(1, 2).reshape(-1, channels))
        updated = tokens[sl] + block.ls1(projected)
        output[sl] = updated + block.ls2(block.mlp(block.norm2(updated)))
    return output


class Omega:
    """Strictly load the unconditioned model from a compatible Omega checkout."""

    def __init__(self, checkpoint, omega_repo, device="auto"):
        import torch

        repo = Path(omega_repo).expanduser().resolve()
        checkpoint = Path(checkpoint).expanduser()
        if not (repo / "vggt_omega" / "models" / "aggregator.py").is_file():
            raise ValueError(f"Expected an Omega source checkout at {repo}")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
        sys.path.insert(0, str(repo))
        try:
            from npu.extract_model_weights import clean_state_dict
            from vggt_omega.models import VGGTOmega
            from vggt_omega.models.aggregator import slice_expand_and_flatten
            from vggt_omega.utils.device import amp_dtype, resolve_device
            from vggt_omega.utils.pose_enc import encoding_to_camera
        finally:
            sys.path.remove(str(repo))

        self.torch = torch
        self.slice_expand_and_flatten = slice_expand_and_flatten
        self.encoding_to_camera = encoding_to_camera
        self.device = resolve_device(None if device == "auto" else device)
        self.use_amp = self.device.type in ("npu", "cuda")
        if self.device.type == "npu":
            torch.npu.set_device(self.device)
        self.attention_dtype = (
            amp_dtype(self.device.type) if self.use_amp else torch.float32
        )
        state = clean_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        )
        model = VGGTOmega(enable_camera_condition=False)
        model.load_state_dict(state, strict=True, assign=True)
        self.model = model.eval().to(self.device)

    def predict(self, rgb):
        """Return optical-axis depth and world-to-camera matrices for the joint clip."""
        if (
            rgb.ndim != 5
            or not rgb.shape[0]
            or not rgb.shape[1]
            or rgb.shape[-3:] != (*INPUT_WH[::-1], 3)
            or rgb.dtype != np.uint8
        ):
            raise ValueError(
                "Expected nonempty uint8 RGB [frames, cameras, 256, 448, 3]"
            )
        torch = self.torch
        with torch.inference_mode():
            return self._predict(rgb)

    def _predict(self, rgb):
        torch, device = self.torch, self.device
        model = self.model
        aggregator = model.aggregator
        images = torch.from_numpy(rgb.reshape(-1, *rgb.shape[-3:])).permute(0, 3, 1, 2)
        count = len(images)
        height, width = images.shape[-2:]
        first_patch = aggregator.patch_token_start
        with torch.autocast(
            device.type, dtype=self.attention_dtype, enabled=self.use_amp
        ):
            patches = []
            for chunk in images.split(ENCODER_BATCH):
                normalized = (
                    chunk.to(device).float() / 255 - aggregator._resnet_mean[0]
                ) / aggregator._resnet_std[0]
                features = aggregator.patch_embed(normalized)
                patches.append(
                    features["x_norm_patchtokens"]
                    if isinstance(features, dict)
                    else features
                )
            tokens = torch.cat(
                (
                    self.slice_expand_and_flatten(aggregator.camera_token, 1, count),
                    self.slice_expand_and_flatten(aggregator.register_token, 1, count),
                    torch.cat(patches),
                ),
                dim=1,
            )
            del patches, features, normalized
            rope = tuple(
                part.float()
                for part in aggregator.rope_embed(
                    H=height // aggregator.patch_size, W=width // aggregator.patch_size
                )
            )
            cached = [None] * aggregator.depth
            for layer, kind in enumerate(aggregator.inter_frame_attention_types):
                frame_features = torch.cat(
                    [
                        aggregator.frame_blocks[layer](chunk, rope)
                        for chunk in tokens.split(ENCODER_BATCH)
                    ]
                )
                frames, patches_per_frame, channels = frame_features.shape
                if kind == "global":
                    tokens = _global_attention(
                        torch,
                        aggregator.inter_frame_blocks[layer],
                        frame_features.reshape(-1, channels),
                        self.attention_dtype,
                    ).reshape_as(frame_features)
                else:
                    tokens = aggregator._run_inter_frame_attention_block(
                        frame_features,
                        1,
                        frames,
                        patches_per_frame,
                        channels,
                        layer,
                        kind,
                    )[0]
                if layer in aggregator.cached_layer_indices:
                    cached[layer] = torch.cat(
                        (frame_features.cpu(), tokens.cpu()), dim=-1
                    ).unsqueeze(0)
                    print(
                        f"Cached layer {layer + 1}/{aggregator.depth} ({count} images)",
                        flush=True,
                    )
        del frame_features, tokens
        # Camera tokens need context from the full clip. Each depth head batch is independent.
        with torch.autocast(device.type, enabled=False):
            pose = model.camera_head(
                [cached[-1][:, :, :first_patch].to(device)], first_patch
            )
            extrinsics, _ = self.encoding_to_camera(pose, (height, width))
            extrinsics = extrinsics[0].float().cpu().numpy()
            depths = np.empty((count, height, width), dtype=np.float32)
            for start in range(0, count, DENSE_BATCH):
                sl = slice(start, start + DENSE_BATCH)
                layers = [
                    features[:, sl].to(device) if features is not None else None
                    for features in cached
                ]
                head_rgb = images[sl].to(device).float()[None] / 255
                depth, _ = model.dense_head(layers, head_rgb, first_patch)
                depth_chunk = depth[0, ..., 0].float().cpu().numpy()
                if not np.isfinite(depth_chunk).all() or np.any(depth_chunk <= 0):
                    raise ValueError(
                        "The model returned nonfinite or nonpositive camera depth"
                    )
                depths[sl] = depth_chunk
        return (
            depths.reshape(*rgb.shape[:2], height, width),
            extrinsics.reshape(*rgb.shape[:2], 3, 4),
        )
