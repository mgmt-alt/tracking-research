"""Find camera cuts, close-ups and replays in the excerpt, so the minimap can pause.

    python runpod/segments.py <excerpt.mp4> <segments.json>

Runs on the laptop (CPU, OpenCV only) before upload; segments.json goes to the pod
with the excerpt. Per frame it measures:
  cut    colour-histogram change from the previous frame, on the centre of the
         frame only (graphics fading in or out at the top and bottom aren't cuts)
  grass  share of the centre that is pitch green
  bug    match against the broadcast's score bug (top left)
and labels each frame:
  close   under 40% pitch, smoothed over 1 s: a close-up (the minimap has no meaning)
  cut     the 1 s after a hard cut, while calibration re-establishes
  replay  score bug gone for 3 s or more, starting with a hard cut. A broadcast
          enters a replay by cutting away; this package also drops or changes the
          bug for overlays (goal scroller, score banner, substitution tag), but
          those start without a cut.
  live    everything else
The pod pauses the minimap on any frame that isn't "live", and also when PnLCalib
has had no fresh fit for over 1 s.

On the NPL NSW broadcast used here (one camera that pans and zooms, checked over
the whole match from its keyframes) there are no hard cuts and no replays: the
pauses come from close-ups. The replay test is therefore unvalidated.
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

CUT = 0.35          # Bhattacharyya distance, centre region; encoder keyframes reach ~0.1
CLOSE_GRASS = 0.40   # loose pitch-green share of the centre: wide play 0.49-0.87 (darker far end
                     # in evening light), celebration close-ups 0.34-0.44
BUG_ON = 0.6
BUG_BOX = (0.052, 0.070, 0.333, 0.130)     # x0, y0, x1, y1 as fractions: the bug's team-name row


def hist(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [32, 16], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def runs(mask):
    out, s = [], None
    for i, v in enumerate(mask):
        if v and s is None:
            s = i
        if not v and s is not None:
            out.append((s, i))
            s = None
    if s is not None:
        out.append((s, len(mask)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--bug-frame", type=int, default=300, help="a frame showing the normal score bug")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.bug_frame)
    ok, ref = cap.read()
    H, W = ref.shape[:2]
    x0, y0, x1, y1 = int(BUG_BOX[0] * W), int(BUG_BOX[1] * H), int(BUG_BOX[2] * W), int(BUG_BOX[3] * H)
    tpl = cv2.cvtColor(ref[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    pad = max(4, W // 128)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    cut, grass, bug, prev = [], [], [], None
    while True:
        ok, img = cap.read()
        if not ok:
            break
        centre = cv2.resize(img[int(0.2 * H):int(0.75 * H)], (320, 110))
        hh = hist(centre)
        cut.append(float(cv2.compareHist(prev, hh, cv2.HISTCMP_BHATTACHARYYA)) if prev is not None else 0.0)
        prev = hh
        hsv = cv2.cvtColor(centre, cv2.COLOR_BGR2HSV)
        grass.append(float(((hsv[..., 0] > 28) & (hsv[..., 0] < 100) & (hsv[..., 1] > 35) & (hsv[..., 2] > 25)).mean()))
        crop = cv2.cvtColor(img[max(y0 - pad, 0):y1 + pad, max(x0 - pad, 0):x1 + pad], cv2.COLOR_BGR2GRAY).astype(np.float32)
        bug.append(float(cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED).max()))
    cut, grass, bug = np.array(cut), np.array(grass), np.array(bug)
    n, k1 = len(cut), int(round(fps))
    sm = np.convolve(np.pad(grass, (k1 // 2, k1 - 1 - k1 // 2), mode="edge"), np.ones(k1) / k1, mode="valid")
    label = np.array(["live"] * n, dtype=object)
    label[sm < CLOSE_GRASS] = "close"
    cut_frames = np.where(cut > CUT)[0]
    for c in cut_frames:
        seg = label[c:c + k1]
        label[c:c + k1] = np.where(seg == "live", "cut", seg)
    replays = []
    for s, e in runs(bug < BUG_ON):
        if (e - s) / fps >= 3 and any(abs(c - s) <= k1 for c in cut_frames):
            label[s:e] = "replay"
            replays.append((s, e))
    pause = label != "live"
    segs = []
    for s, e in runs(pause):
        kinds = sorted(set(label[s:e]))
        segs.append({"t0": round(s / fps, 2), "t1": round(e / fps, 2), "kind": "+".join(kinds)})
    out = {"fps": fps, "frames": n, "cuts": [round(c / fps, 2) for c in cut_frames],
           "max_cut": round(float(cut.max()), 3), "replays": len(replays), "segments": segs,
           "bug_off": [{"t0": round(s / fps, 2), "t1": round(e / fps, 2)} for s, e in runs(bug < BUG_ON) if (e - s) / fps >= 1],
           "share_paused": round(float(pause.mean()), 3),
           "label": [str(x) for x in label]}
    with open(a.out, "w") as fp:
        json.dump(out, fp)
    print(f"{n} frames at {fps:g} fps; hard cuts: {out['cuts'] or 'none'} (max change {out['max_cut']}); replays: {len(replays)}")
    print("score bug off (>= 1 s):", [(b["t0"], b["t1"]) for b in out["bug_off"]])
    for sg in segs:
        print(f"  minimap paused {sg['t0']:7.2f}-{sg['t1']:7.2f} s  ({sg['kind']})")
    print("share paused:", out["share_paused"])


if __name__ == "__main__":
    main()
