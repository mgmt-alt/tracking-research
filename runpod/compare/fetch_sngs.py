"""Fetch the SoccerNet control clips: a fixed random choice of SN-GSR-2025 validation
clips, read straight out of the remote zip by range requests (no full download).

    python fetch_sngs.py /workspace/sngs --clips 8 --seed 0

Writes control.mp4 (the clips one after another, 25 fps, as the frames were shot),
<clip>/Labels-GameState.json (ground truth) and clips.json (frame offsets). The JPEG
frames are deleted once the video is built. Nothing here leaves the pod: only
metrics are copied back (metrics only, no SoccerNet footage is published).
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
from pathlib import Path

import zipfile

URL = "https://huggingface.co/datasets/SoccerNet/SN-GSR-2025/resolve/main/valid.zip"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--clips", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zip", help="local copy of valid.zip (else read remotely by range requests)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.zip:
        opener = zipfile.ZipFile(a.zip)
    else:
        from remotezip import RemoteZip
        opener = RemoteZip(URL)
    with opener as z:
        infos = z.infolist()
        names = sorted({i.filename.split("/")[0] for i in infos if i.filename.startswith("SNGS-")})
        chosen = sorted(random.Random(a.seed).sample(names, a.clips))
        print("clips available:", len(names), "chosen:", chosen, flush=True)
        for c in chosen:
            for i in infos:
                if i.filename.startswith(c + "/") and not i.is_dir():
                    z.extract(i, out)
            print("fetched", c, flush=True)

    clips, start, args, filt = [], 0, [], ""
    for k, c in enumerate(chosen):
        frames = sorted((out / c / "img1").glob("*.jpg"))
        assert frames and frames[0].stem == "000001" and frames[-1].stem == f"{len(frames):06d}", f"{c}: frames not 1..N"
        clips.append({"clip": c, "start_frame": start, "frames": len(frames)})
        args += ["-framerate", "25", "-start_number", "1", "-i", str(out / c / "img1" / "%06d.jpg")]
        filt += f"[{k}:v]scale=1920:1080,setsar=1[v{k}];"
        start += len(frames)
    filt += "".join(f"[v{k}]" for k in range(len(chosen))) + f"concat=n={len(chosen)}:v=1:a=0[out]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, "-filter_complex", filt, "-map", "[out]", "-r", "25",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
                    str(out / "control.mp4")], check=True)
    n = int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                            "stream=nb_read_frames", "-of", "csv=p=0", str(out / "control.mp4")],
                           capture_output=True, text=True, check=True).stdout.strip())
    assert n == start, f"control.mp4 has {n} frames, expected {start}"
    (out / "clips.json").write_text(json.dumps({"fps": 25, "frames": start, "clips": clips}, indent=1))
    for c in chosen:
        shutil.rmtree(out / c / "img1")
    print(json.dumps(clips), flush=True)


if __name__ == "__main__":
    main()
