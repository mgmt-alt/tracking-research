"""Run off-the-shelf RF-DETR (COCO weights, Apache-2.0) on every frame of a video.

    python detect_rfdetr.py <video.mp4> <out.parquet> [--size large] [--threshold 0.25]

Writes one row per detection: frame, cls (COCO id: 1 person, 37 sports ball),
x1, y1, x2, y2 (pixels), conf. Frames are read with OpenCV in order, the same
way tracklab reads them, so frame numbers line up with tracklab's image ids.

Runs in its own environment (rfdetr needs Python 3.10+ and torch 2.2+;
sn-gamestate pins Python 3.9 and torch 1.13). Only the Apache-2.0 sizes are
used: nano, small, medium, base, large. Never rfdetr[plus].
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import pandas as pd
import rfdetr

SIZES = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium,
         "base": rfdetr.RFDETRBase, "large": rfdetr.RFDETRLarge}
KEEP = {1, 37}          # person, sports ball


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--size", default="large", choices=list(SIZES))
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    model = SIZES[a.size]()
    cap = cv2.VideoCapture(a.video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows, batch, idx, f, t0 = [], [], [], 0, time.time()

    def flush():
        dets = model.predict(batch, threshold=a.threshold)
        if not isinstance(dets, list):
            dets = [dets]
        for fi, d in zip(idx, dets):
            for (x1, y1, x2, y2), c, k in zip(d.xyxy, d.confidence, d.class_id):
                if int(k) in KEEP:
                    rows.append((fi, int(k), float(x1), float(y1), float(x2), float(y2), float(c)))
        batch.clear()
        idx.clear()

    while True:
        ok, img = cap.read()
        if not ok:
            break
        batch.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        idx.append(f)
        f += 1
        if len(batch) == a.batch:
            flush()
        if f % 500 == 0:
            print(f"{f}/{n} frames, {f / (time.time() - t0):.1f} fps", flush=True)
    if batch:
        flush()
    df = pd.DataFrame(rows, columns=["frame", "cls", "x1", "y1", "x2", "y2", "conf"])
    df["frame"] = df["frame"].astype(np.int32)
    df.to_parquet(a.out)
    per = df.groupby("cls").size().to_dict()
    print(f"{f} frames, {len(df)} detections ({per}), {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
