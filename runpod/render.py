"""Draw the demo video: tracked players, a live minimap, spotted actions.

    python render.py <excerpt.mp4> <out_dir> --segments segments.json

Reads from out_dir: tracks.parquet, frames.parquet (summarise.py), rfdetr.parquet,
actions.json. Writes out_dir/demo.mp4 (H.264 via ffmpeg) and out_dir/minimap.json
(why and when the minimap was paused).

The minimap shows pitch positions only while the picture is the main camera with a
working calibration. It is frozen and dimmed, with the reason, when the frame is:
  - a close-up: the five tallest people in RF-DETR's boxes average over CLOSE_H of
    the frame height, or segments.json marks it a close-up
  - a replay or the second after a hard camera cut (segments.json, from the laptop)
  - without a fresh PnLCalib fit for over 1 s (the calibration is only carried over)
Colours follow the page: team on the left of the minimap plasma, right energy,
referees photon. Team sides are sn-gamestate's ("left", "right"), not club names.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CLOSE_H = 0.30   # mean height of the 5 tallest people / frame height. On the excerpt (RF-DETR
                 # medium, 1 fps): wide play 0.12-0.19, corner and walk-back 0.22-0.46,
                 # celebration close-ups 0.52-0.72
BGR = {"left": (255, 140, 0), "right": (39, 59, 242), "ref": (39, 216, 242), "other": (148, 132, 125)}
INK, MUTE, PANEL = (255, 251, 245), (148, 132, 125), (22, 12, 10)
MAP_S = 4                       # minimap pixels per metre
REASON = {"close": "close-up", "replay": "replay", "cut": "camera cut", "nocal": "no calibration"}


def put(img, text, org, scale=0.7, color=INK, thick=2, anchor="left"):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    x, y = org
    if anchor == "centre":
        x -= w // 2
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, thick, cv2.LINE_AA)


def pitch_panel():
    w, h = 105 * MAP_S, 68 * MAP_S
    p = np.full((h + 16, w + 16, 3), PANEL, np.uint8)
    o = 8
    c = (90, 84, 80)
    X = lambda x: int(o + (x + 52.5) * MAP_S)
    Y = lambda y: int(o + (y + 34) * MAP_S)
    cv2.rectangle(p, (X(-52.5), Y(-34)), (X(52.5), Y(34)), c, 1)
    cv2.line(p, (X(0), Y(-34)), (X(0), Y(34)), c, 1)
    cv2.circle(p, (X(0), Y(0)), int(9.15 * MAP_S), c, 1)
    for s in (-1, 1):
        x0 = 52.5 * s
        cv2.rectangle(p, (X(x0), Y(-20.16)), (X(x0 - 16.5 * s), Y(20.16)), c, 1)
        cv2.rectangle(p, (X(x0), Y(-9.16)), (X(x0 - 5.5 * s), Y(9.16)), c, 1)
    return p, X, Y


def kind_of(row):
    role = str(row.get("role", "") or "")
    if role.startswith("ref"):
        return "ref"
    return row.get("team") if row.get("team") in ("left", "right") else "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--segments", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    tracks = pd.read_parquet(out / "tracks.parquet")
    frames = pd.read_parquet(out / "frames.parquet").set_index("frame")
    rf = pd.read_parquet(out / "rfdetr.parquet")
    acts = json.loads((out / "actions.json").read_text())
    seg = json.loads(Path(a.segments).read_text())
    labels = seg["label"]

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # per-frame pause reason
    ppl = rf[rf["cls"] == 1].assign(hh=lambda d: (d.y2 - d.y1) / H)
    tall = ppl.groupby("frame")["hh"].apply(lambda s: s.nlargest(5).mean())
    fresh = frames["fresh_fit"].reindex(range(n), fill_value=False).to_numpy()
    last_fresh = -10 ** 9
    reason = []
    for f in range(n):
        if fresh[f]:
            last_fresh = f
        lab = labels[f] if f < len(labels) else "live"
        if lab in ("replay", "cut"):
            reason.append(lab)
        elif lab == "close" or tall.get(f, 0) > CLOSE_H:
            reason.append("close")
        elif f - last_fresh > fps:
            reason.append("nocal")
        else:
            reason.append(None)

    by_frame = dict(tuple(tracks.groupby("frame")))
    base, X, Y = pitch_panel()
    ph, pw = base.shape[:2]
    mx, my = (W - pw) // 2, H - ph - 24
    frozen = base.copy()
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-crf", "20", "-preset", "medium",
                           "-pix_fmt", "yuv420p", str(out / "demo.mp4")], stdin=subprocess.PIPE)
    jn_col = "jersey_number" if "jersey_number" in tracks else ("jn_tracklet" if "jn_tracklet" in tracks else None)
    for f in range(n):
        ok, img = cap.read()
        if not ok:
            break
        rows = by_frame.get(f)
        live = reason[f] is None
        mm = base.copy()
        if rows is not None:
            for r in rows.to_dict("records"):
                k = kind_of(r)
                col = BGR[k]
                cx, by = int(r["l"] + r["w"] / 2), int(r["top"] + r["h"])
                cv2.ellipse(img, (cx, by), (max(int(r["w"] * 0.55), 8), max(int(r["w"] * 0.18), 3)), 0, -30, 210, col, 3, cv2.LINE_AA)
                jn = r.get(jn_col) if jn_col else None
                label = str(int(jn)) if jn is not None and pd.notna(jn) else f"#{int(r['track_id'])}"
                put(img, label, (cx, by + 26), 0.55, INK if jn is not None and pd.notna(jn) else MUTE, 1, "centre")
                if live and pd.notna(r.get("pitch_x")) and pd.notna(r.get("pitch_y")):
                    px, py = X(float(r["pitch_x"])), Y(float(r["pitch_y"]))
                    if 0 <= px < pw and 0 <= py < ph:
                        cv2.circle(mm, (px, py), 6, col, -1, cv2.LINE_AA)
                        cv2.circle(mm, (px, py), 6, PANEL, 2, cv2.LINE_AA)
        if live:
            frozen = mm
            panel = mm
        else:
            panel = (frozen * 0.45 + base * 0.15).astype(np.uint8)
        roi = img[my:my + ph, mx:mx + pw]
        img[my:my + ph, mx:mx + pw] = cv2.addWeighted(roi, 0.2, panel, 0.8, 0)
        if not live:
            put(img, f"minimap paused: {REASON[reason[f]]}", (W // 2, my + ph // 2 + 8), 0.8, INK, 2, "centre")
        t = f / fps
        cur = [x for x in acts if x["t"] <= t < x["t"] + 1.5]
        if cur:
            x = cur[-1]
            put(img, f"{x['label'].title()}  {x['conf']:.2f}", (W // 2, 120), 1.1, INK, 2, "centre")
        put(img, "RF-DETR + StrongSORT | PnLCalib | T-DEED | personal research", (20, H - 14), 0.5, MUTE, 1)
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()
    r = pd.Series([x or "live" for x in reason])
    spans, cur, s = [], None, 0
    for i, v in enumerate(list(r) + ["end"]):
        if v != cur:
            if cur not in (None, "live"):
                spans.append({"t0": round(s / fps, 2), "t1": round(i / fps, 2), "reason": REASON[cur]})
            cur, s = v, i
    stats = {"share_paused": round(float((r != "live").mean()), 3),
             "by_reason": {REASON.get(k, k): round(float(v), 3) for k, v in r.value_counts(normalize=True).items() if k != "live"},
             "spans": spans}
    (out / "minimap.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "spans"}))


if __name__ == "__main__":
    main()
