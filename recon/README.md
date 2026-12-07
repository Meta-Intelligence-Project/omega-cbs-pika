# Recon Splat inference

Run clip-wide RGB-only VGGT-Omega reconstruction with calibrated metric output. The input rig is fixed to `cam_1`, `cam_4`, `cam_5`, `cam_6`, `cam_7`, and `cam_8`. The telephoto feed (`cam_2`) is always disabled.

## Setup

Use Python 3.10 or newer with NumPy, SciPy, OpenCV, PyAV with `libx264`, and the dependencies of your Omega checkout. The point-cloud renderer builds a small native library on first use and needs a C++ compiler with OpenMP, such as `g++`. For Ascend inference, install the matching CANN and `torch_npu` stack and source the CANN environment. CBS also needs the Ascend ACL Python bindings and a compatible `meta_gauss_render_cbs` wheel or `meta_gauss_render` extension. The tested setup uses an Ascend 910B3, CANN 9.2.1, and the operator from commit `47a7149485796e41f3422a009dca4997b1a28c7b`. [Pinned CBS source](https://gitcode.com/Mrhonor/cann-recipes-spatial-intelligence/tree/47a7149485796e41f3422a009dca4997b1a28c7b/ops/ascendc)

The verified Omega configuration uses `dreamguo/omega-vggt-ascend` at `f8ba98c203ed41228141641c400009941ba15037` and the unconditioned `pi3sub03_scratch128_s2_ep19` checkpoint from release `3D-261123`. Extract the multipart archive before passing the checkpoint path. Its SHA-256 is `444a1b5973341e2d42ca3b10fef0bf5f1cb6bea3fcdd92fe6f33a428d6534fb0`. Access to Omega source and weights uses the upstream repository's permissions. [Omega release](https://github.com/dreamguo/omega-vggt-ascend/releases/tag/3D-261123)

Each clip uses `CLIP/frames/<zero-padded-frame>/frame.json`. In each JSON file, `timestamp` is in seconds, `ego_to_world` is a metric 4×4 transform, and `cameras` maps each enabled name to `image`, `width`, `height`, `K`, and `camera_to_ego`. The images are rectified pinhole RGB files relative to their frame directories. `K` is the 3×3 intrinsic matrix at the recorded image size. `camera_to_ego` is a metric 4×4 optical-to-ego transform. Optical axes point right, down, and forward. Ego axes point forward, left, and up.

Each optional `lanes` entry provides `kind`, `xyz_vehicle`, `xy_valid`, and `z_valid`. The last two arrays mark valid polyline points. Each optional `boxes` entry provides `center`, `size` in length-width-height order, and `yaw` in radians about ego up. The geometry uses the source frame's ego coordinates in metres.

## Run

```bash
export OMEGA_REPO=/path/to/omega-vggt-ascend
export CHECKPOINT=/path/to/pi3sub03_scratch128_s2_ep19

./launch_example.sh /path/to/clip_0005 outputs/clip_0005 --device npu:0
```

The launcher defaults to the depth-sorted point-cloud renderer and the elevated forward view at 960×540 and 30 fps. The view uses an 88° horizontal field of view, sits 9 m back and 4.5 m up, and pitches down 12°. Repeat `--view` to select several views. `orbit` circles the rig once and `cam_1` follows the recorded wide camera with its native intrinsics and timestamps.

```bash
./launch_example.sh /path/to/clip_0005 outputs/clip_0005_cbs \
    --device npu:0 --renderer cbs --view forward --view orbit \
    --aito-asset /path/to/online_m9.npz --lanes --boxes
```

`--renderer cbs` uses additive cube-based splatting on Ascend. `--cbs-device` can select a different NPU. `--lanes` and `--boxes` independently overlay source geometry on the selected render views. `--start N --max-frames M` can run a shorter segment for testing. Each invocation fits its own scale, so use the full clip for production.

`--aito-asset` takes an NPZ with `xyz` (forward, left, up), `rgb` (uint8 RGB), and `radius` (one isotropic Gaussian standard deviation per point). The renderer grounds the car in the ego plane at the center of the six enabled mounts. The default `--asset-scale 1.0` calibrates the asset uniformly to the original M9's 5.23 m length and preserves the mesh proportions. Supply a positive multiplier to resize it. [AITO M9 specifications](https://aito.auto/model/m9/configuration/)

To prepare a local copy from the HIMA Aito M9 0.36 BeamNG archive, install `pycollada`, `json5`, and `Pillow` and run `python aito_asset.py /path/to/aito-m9.zip /path/to/online_m9.npz`. [Asset source](https://modshost.co/beamng/cars/hima-aito-m9/)

The model receives all selected timestamps and six cameras in one joint pass at 448×256. Inference fits a single similarity transform from predicted camera centers to the matched GT camera centers. Rendering multiplies predicted optical-axis depths by the fitted scale and unprojects with the GT intrinsics and physical poses. The point selection drops the bottom 240 of 704 reference `cam_1` rows to suppress the hood, with a proportional cutoff for resized inputs.

Each video is saved as `<view>.mp4`. `run.json` records the camera list, scale, alignment residual, and the videos written by the run. Use a distinct output directory for each configuration to keep its videos together.
