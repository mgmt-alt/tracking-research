"""Turn the pod's raw outputs into tracks.parquet, actions.json, summary.json and captions.ass.

    python summarise.py <state.pklz> <rfdetr.parquet> <tdeed results_inference.json> <out_dir> --fps 30

Inputs:
  state.pklz      tracklab's saved tracker state: per-detection track id, role,
                  team, shirt number and pitch position; per-frame camera parameters
  rfdetr.parquet  RF-DETR detections (detect_rfdetr.py), for ball-detection coverage
  results_inference.json  T-DEED spotted actions; frames at 25 fps (T-DEED's input)

Standard library + pandas/numpy only, so it runs in the sn-gamestate environment.
"""

from __future__ import annotations

import argparse
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

TDEED_FPS = 25.0
MIN_CONF = 0.3          # T-DEED actions kept for captions and counts


def load_state(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    dets, imgs = [], []
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if not name.endswith(".pkl"):
                continue
            with zf.open(name) as fp:
                obj = pickle.load(fp)
            (imgs if name.endswith("_image.pkl") else dets).append(obj)
    return pd.concat(dets), pd.concat(imgs)


def fresh_fits(params: pd.Series) -> np.ndarray:
    """PnLCalib reuses the previous frame's camera when a fit fails
    (use_prev_homography), so a frame counts as freshly calibrated only when its
    parameters are non-empty and differ from the previous frame's."""
    out, prev = [], None
    for p in params:
        key = json.dumps(p, sort_keys=True, default=str) if isinstance(p, dict) and p else None
        out.append(key is not None and key != prev)
        prev = key if key is not None else prev
    return np.array(out)


def ass_time(s: float) -> str:
    h, rem = divmod(max(s, 0.0), 3600)
    m, sec = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{sec:05.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("rfdetr")
    ap.add_argument("actions")
    ap.add_argument("out")
    ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    det, img = load_state(a.state)
    img = img.sort_values("frame") if "frame" in img else img.sort_index()
    nframes = len(img)
    fresh = fresh_fits(img["parameters"]) if "parameters" in img else np.zeros(nframes, bool)
    any_cam = img["parameters"].apply(lambda p: isinstance(p, dict) and bool(p)).to_numpy() if "parameters" in img else fresh
    frames_idx = img["frame"].to_numpy() if "frame" in img else np.arange(nframes)
    pd.DataFrame({"frame": frames_idx, "fresh_fit": fresh, "any_camera": any_cam}).to_parquet(out / "frames.parquet")

    # tracks: one row per detection with a track id
    det = det[det["track_id"].notna()].copy()
    frame_of = dict(zip(img.index, img["frame"])) if "frame" in img else {}
    det["frame"] = det["image_id"].map(frame_of) if frame_of else det["image_id"]
    det["t"] = det["frame"] / a.fps
    bp = det.get("bbox_pitch")
    det["pitch_x"] = bp.apply(lambda d: d.get("x_bottom_middle") if isinstance(d, dict) else np.nan) if bp is not None else np.nan
    det["pitch_y"] = bp.apply(lambda d: d.get("y_bottom_middle") if isinstance(d, dict) else np.nan) if bp is not None else np.nan
    ltwh = np.stack(det["bbox_ltwh"].to_numpy())
    det[["l", "t_px", "w", "h"]] = ltwh
    keep = ["frame", "t", "track_id", "l", "t_px", "w", "h", "bbox_conf", "pitch_x", "pitch_y"]
    keep += [c for c in ("role", "team", "jersey_number", "jn_tracklet") if c in det]
    tracks = det[keep].rename(columns={"t_px": "top"}).reset_index(drop=True)
    tracks.to_parquet(out / "tracks.parquet")

    per_track = tracks.groupby("track_id").agg(first=("frame", "min"), last=("frame", "max"), n=("frame", "size"))
    per_track["secs"] = (per_track["last"] - per_track["first"] + 1) / a.fps
    jn_col = "jersey_number" if "jersey_number" in tracks else ("jn_tracklet" if "jn_tracklet" in tracks else None)
    with_jn = tracks.groupby("track_id")[jn_col].apply(lambda s: s.notna().any()).mean() if jn_col else 0.0

    # ball detections (RF-DETR, COCO "sports ball")
    rf = pd.read_parquet(a.rfdetr)
    ball_frames = rf.loc[(rf["cls"] == 37) & (rf["conf"] >= 0.3), "frame"].nunique()

    # actions (T-DEED, 25 fps frames)
    acts = json.loads(Path(a.actions).read_text())["predictions"]
    acts = [dict(t=round(x["frame"] / TDEED_FPS, 2), label=x["label"], conf=round(float(x["confidence"]), 3)) for x in acts]
    acts = sorted([x for x in acts if x["conf"] >= MIN_CONF], key=lambda x: x["t"])
    (out / "actions.json").write_text(json.dumps(acts, indent=1))

    # share of the ball: nearest tracked player (by image distance) to each ball detection, by team
    share = {}
    if "team" in tracks:
        b = rf[(rf["cls"] == 37) & (rf["conf"] >= 0.3)].sort_values("conf").drop_duplicates("frame", keep="last")
        b = b.assign(bx=(b.x1 + b.x2) / 2, by=b.y2)
        fr = tracks.assign(fx=tracks.l + tracks.w / 2, fy=tracks.top + tracks.h)
        fr = fr[fr["role"].eq("player")] if "role" in fr else fr
        g = dict(tuple(fr.groupby("frame")))
        owners = []
        for r in b.itertuples():
            p = g.get(r.frame)
            if p is None or p.empty:
                continue
            d = np.hypot(p.fx - r.bx, p.fy - r.by)
            i = int(np.argmin(d.to_numpy()))
            if d.iloc[i] < 60:                      # pixels: ball at the player's feet
                owners.append(p["team"].iloc[i])
        s = pd.Series(owners).value_counts(normalize=True)
        share = {str(k): round(float(v), 3) for k, v in s.items()}

    summary = {
        "frames": int(nframes), "fps": a.fps, "seconds": round(nframes / a.fps, 1),
        "calibration": {"fresh_fit_share": round(float(fresh.mean()), 3) if nframes else 0.0,
                        "any_camera_share": round(float(any_cam.mean()), 3) if nframes else 0.0},
        "tracks": {"count": int(len(per_track)), "mean_seconds": round(float(per_track["secs"].mean()), 1),
                   "median_seconds": round(float(per_track["secs"].median()), 1),
                   "with_shirt_number_share": round(float(with_jn), 3)},
        "roles": tracks.drop_duplicates("track_id")["role"].value_counts().to_dict() if "role" in tracks else {},
        "ball_detected_frame_share": round(ball_frames / max(nframes, int(rf["frame"].max()) + 1, 1), 3),
        "possession_share_by_team_side": share,
        "actions": pd.Series([x["label"] for x in acts]).value_counts().to_dict() if acts else {},
        "action_threshold": MIN_CONF,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))

    # captions: each action shown for 1.5 s, top centre, clear of the broadcast graphics and the minimap
    head = ("[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\n\n[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV\n"
            "Style: A,DejaVu Sans,40,&H00FFFBF5,&H000A0100,&HB00A0100,1,3,2,0,8,40,40,110\n\n[Events]\n"
            "Format: Layer, Start, End, Style, Text\n")
    lines = [f"Dialogue: 0,{ass_time(x['t'])},{ass_time(x['t'] + 1.5)},A,{x['label'].title()}  {x['conf']:.2f}" for x in acts]
    (out / "captions.ass").write_text(head + "\n".join(lines) + "\n")
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
