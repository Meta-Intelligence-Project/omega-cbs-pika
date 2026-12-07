#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parent
OPENER = build_opener(ProxyHandler({}))

def request(url, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with OPENER.open(req, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"{url}: {exc.code} {exc.read().decode(errors='replace')}") from exc

def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)

def media(source, output, *args):
    ffmpeg = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if ffmpeg is None:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-i", str(source),
                    *args, str(output)], check=True)

def prepare(args, guide, folder):
    folder.mkdir(parents=True, exist_ok=True)
    raw = folder / "raw"
    raw.mkdir(exist_ok=True)
    target = folder / "guide.mp4"
    media(guide, target, "-vf",
          "fps=24,scale=512:288:force_original_aspect_ratio=decrease,"
          "pad=512:288:(ow-iw)/2:(oh-ih)/2,setsar=1",
          "-t", str(args.seconds), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p")
    frames = sorted((args.clip / "frames").glob("*/frame.json"))
    frame = frames[args.start]
    cameras = json.loads(frame.read_text())["cameras"]
    conditions = []
    for camera in ("cam_1", "cam_5", "cam_6"):
        source = (frame.parent / cameras[camera]["image"]).resolve(strict=True)
        ref = folder / f"reference_{camera}.jpg"
        vf = "crop=iw:floor(ih*0.66/2)*2:0:0,scale=640:-2" if camera == "cam_1" else "scale=640:-2"
        media(source, ref, "-vf", vf, "-frames:v", "1", "-update", "1")
        conditions.append(dict(type="image", uri=ref.as_uri(), role="reference"))
    conditions.append(dict(type="video", uri=target.as_uri(), role="reference", start_time_seconds=0))
    prompt = (
        "Restore Video 1 into a photorealistic driving shot. Keep its camera framing, trajectory, "
        "timing, traffic motion and road layout. Images 1 to 3 show the same scene at the first "
        "timestamp. Use them for appearance only. Fill holes and remove floating fragments, "
        "speckles, ghosting and broken textures. Preserve vehicles, lane markings and buildings. "
        "Keep textures and lighting temporally stable. Preserve the shape, position, paint and "
        "orientation of the ego car when it appears. Avoid new objects, captions and split screens."
    )
    body = dict(model="MiniMaxAI/MiniMax-H3", task="ref2va", prompt=prompt,
                seconds=args.seconds, conditions=conditions,
                target=dict(short_edge=288, aspect_ratio="16:9", duration_seconds=float(args.seconds)),
                quality="lossless", num_outputs_per_prompt=1, num_inference_steps=4,
                flow_shift=12.0, seed=args.seed, output_path=str(raw))
    save(folder / "request.json", body)
    return body

def restore(args, folder, body):
    url = args.pika_url.rstrip("/") + "/v1"
    receipt = folder / "submission.json"
    if receipt.exists():
        job = json.loads(receipt.read_text())
    else:
        loras = request(url + "/list_loras").get("active", {}).get("transformer", [])
        if not any(item.get("nickname") == "pika-ref2va-4step" for item in loras):
            raise RuntimeError("Pika endpoint lacks active pika-ref2va-4step LoRA")
        job = request(url + "/videos", body, timeout=180)
        save(receipt, job)
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        try:
            job = request(url + "/videos/" + job["id"])
        except (URLError, TimeoutError):
            time.sleep(8)
            continue
        save(folder / "status.json", job)
        if job["status"] == "completed":
            target = folder / "restored.mp4"
            tmp = target.with_suffix(".tmp")
            shutil.copyfile(job["file_path"], tmp)
            tmp.replace(target)
            print(target, flush=True)
            return
        if job["status"] in ("failed", "cancelled"):
            raise RuntimeError(json.dumps(job))
        time.sleep(8)
    raise TimeoutError(job["id"])

def main():
    p = argparse.ArgumentParser(description="VGGT-Omega to CBS to Pika Ref2VA")
    p.add_argument("--clip", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--omega-repo", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--m9", type=Path)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--cbs-device")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--view", choices=("forward", "orbit", "cam_1"), default="forward")
    p.add_argument("--seconds", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--pika-url", default="http://127.0.0.1:30198")
    p.add_argument("--existing-cbs", type=Path)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.output = args.output.resolve()
    args.clip = args.clip.resolve(strict=True)
    if args.seconds < 1 or args.start < 0:
        p.error("seconds must be positive and start nonnegative")
    folder = args.output / "pika"
    if args.resume:
        restore(args, folder, json.loads((folder / "request.json").read_text()))
        return
    if args.output.exists() and any(args.output.iterdir()):
        p.error("use a new output directory or --resume")
    if args.existing_cbs:
        guide = args.existing_cbs.resolve(strict=True)
    else:
        if not args.omega_repo or not args.checkpoint:
            p.error("--omega-repo and --checkpoint are required without --existing-cbs")
        out = args.output / "cbs"
        command = [sys.executable, str(ROOT / "recon" / "infer.py"),
                   "--clip", str(args.clip), "--output", str(out), "--omega-repo",
                   str(args.omega_repo.resolve(strict=True)), "--checkpoint",
                   str(args.checkpoint.resolve(strict=True)), "--device", args.device, "--renderer",
                   "cbs", "--view", args.view, "--start", str(args.start)]
        for key, value in (("--cbs-device", args.cbs_device), ("--max-frames", args.max_frames),
                           ("--aito-asset", args.m9)):
            if value is not None:
                command.extend((key, str(value)))
        subprocess.run(command, check=True)
        guide = out / f"{args.view}.mp4"
    body = prepare(args, guide, folder)
    print(folder / "request.json", flush=True)
    if not args.prepare_only:
        restore(args, folder, body)

if __name__ == "__main__":
    main()
