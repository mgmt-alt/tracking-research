"""BoT-SORT on the NPL excerpt's RF-DETR boxes, driven directly (not through tracklab).

    python botsort_run.py <video> <rfdetr.parquet> <out.json> [--tracks out.parquet] [--fps 30]

Same tracker class (tracklab's bot_sort plugin), weights (OSNet-IBN MSMT17) and
hyperparameters as tracklab's modules/track/bot_sort.yaml, and the same boxes as the
first run's tracker saw: RF-DETR persons with confidence >= 0.3 (rfdetr_precomputed),
then BoT-SORT's own min_confidence 0.4 (as tracklab's wrapper applies). Frames are
passed in RGB, as tracklab's wrapper does. tracklab's own run of this module managed
about 0.1 frames a second on this video, hence the direct loop.

Track metrics are computed as in metrics.py: count, median and mean length, tracks
per tracked person-minute.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from bot_sort.bot_sort import BoTSORT

HYPER = dict(appearance_thresh=0.4818211117541298, cmc_method="sparseOptFlow", frame_rate=30,
             lambda_=0.9896143462366406, match_thresh=0.22734550911325851, new_track_thresh=0.21144301345190655,
             proximity_thresh=0.5945380911899254, track_buffer=60, track_high_thresh=0.33824964456239337)
MIN_CONF = 0.4
WEIGHTS = Path("/workspace/repos/sn-gamestate/pretrained_models/osnet_ibn_x1_0_msmt17.pt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("rfdetr")
    ap.add_argument("out")
    ap.add_argument("--tracks")
    ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()

    rf = pd.read_parquet(a.rfdetr)
    rf = rf[(rf["cls"] == 1) & (rf["conf"] >= 0.3)].reset_index(drop=True)
    by_frame = {int(f): g for f, g in rf.groupby("frame")}
    tracker = BoTSORT(WEIGHTS, torch.device("cuda"), False, **HYPER)

    cap = cv2.VideoCapture(a.video)
    rows, f, t0 = [], 0, time.time()
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        g = by_frame.get(f)
        if g is not None:
            g = g[g["conf"] > MIN_CONF]
        if g is not None and len(g):
            inp = np.stack([g.x1, g.y1, g.x2, g.y2, g.conf, np.zeros(len(g)), g.index.to_numpy()], 1).astype(np.float32)
            with torch.no_grad():
                out = np.asarray(tracker.update(torch.from_numpy(inp), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            for r in out.reshape(-1, out.shape[-1]) if out.size else []:
                rows.append((f, int(r[4]), float(r[0]), float(r[1]), float(r[2] - r[0]), float(r[3] - r[1])))
        f += 1
        if f % 1000 == 0:
            print(f"{f} frames, {time.time() - t0:.0f} s", flush=True)

    t = pd.DataFrame(rows, columns=["frame", "track_id", "l", "top", "w", "h"])
    if a.tracks:
        t.to_parquet(a.tracks)
    per = t.groupby("track_id").agg(first=("frame", "min"), last=("frame", "max"))
    secs = (per["last"] - per["first"] + 1) / a.fps
    res = {"label": "npl_botsort", "frames": f, "fps": a.fps,
           "tracks": {"count": int(len(per)), "median_seconds": round(float(secs.median()), 2),
                      "mean_seconds": round(float(secs.mean()), 2),
                      "per_player_minute": round(len(per) / (len(t) / a.fps / 60), 2)},
           "seconds_taken": round(time.time() - t0)}
    open(a.out, "w").write(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
