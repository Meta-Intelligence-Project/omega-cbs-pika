# Omega → CBS → Pika

Reconstruction, rendering, and generative video repair pipeline.
recon/ contains the supplied reconstruction source. The adapter invokes its original CBS path, then creates a 512x288 guide at 24 fps and three synchronized appearance references for MiniMax-H3 Ref2VA with the four-step Pika LoRA. Add --m9 to include the M9 asset in the guide.

## Full pipeline

Run in an Ascend Python environment with the pinned Omega checkout, torch_npu, ACL and the CBS extension. The Pika service must see the same absolute paths for its file URI inputs and outputs.

```bash
D=/path/to/data
python pipeline.py \
  --clip "$D/data/clip_0005" \
  --omega-repo /path/to/omega-vggt-ascend \
  --checkpoint "$D/ckpts/3d/omega-3D-261123/pi3sub03_scratch128_s2_ep19" \
  --device npu:0 --view forward --start 106 --max-frames 120 --seconds 4 \
  --m9 "$D/outputs/aito_four/asset/online_m9.npz" \
  --output runs/clip_0005_forward
```

The wrapper processes one selected video segment per invocation. The clip format, Omega revision, and additional renderer requirements are documented in recon/README.md. Set FFMPEG if neither ffmpeg on PATH nor imageio_ffmpeg is available.

For preparing only, add --prepare-only. For a pre-rendered segment, pass --existing-cbs instead of Omega settings. That file must already start at the timestamp selected by --start for reference extraction. Output contains cbs/<view>.mp4 for a fresh reconstruction, pika/guide.mp4, the reference JPEGs, request.json, submission.json, status.json, and restored.mp4 on completion. Use --resume with the same --clip, --output and --pika-url to submit a prepared request or poll an existing job.

## Pika service

Reuse a healthy local Ref2VA endpoint with the pika-ref2va-4step LoRA already loaded via --pika-url, or run start_pika.sh in a separate terminal. Set PIKA_CONTAINER to an existing compatible host-network Ref2VA container, PIKA_NPUS to approved idle physical NPU IDs, and optionally PIKA_PORT. Set `PIKA_MODEL_ROOT` to the directory containing `MiniMax-H3` and `models/Pika-H3-Flex-Turbo-LoRA`.

Pika is a generative repair stage. Inspect camera consistency, vehicle identity, and motion against the CBS guide before reuse.
