"""Comparison metrics, the same for every run, from a tracklab state file.

    python metrics.py <state.pklz> --fps 30 --label npl_pnlcalib_strongsort --out m.json \
        [--rfdetr rfdetr.parquet] [--clips clips.json --gt-dir /workspace/sngs] [--qwen qwen.parquet]

Always (NPL excerpt and SoccerNet control alike):
  calibration  share of frames with a fresh camera fit (as summarise.py)
  tracks       count, median and mean length in seconds, tracks per player-minute
               (tracks / tracked person-minutes: 1 would be one identity per person per minute)
  numbers      share of tracks with a shirt number
  ball         share of frames with an RF-DETR ball detection (conf >= 0.3)
With --clips (SoccerNet ground truth): tracks are cut at clip boundaries, and
  identities   distinct predicted tracks per ground-truth person (1 is ideal)
  numbers      precision: tracks whose number equals the matched person's labelled number
  ball         recall on frames where the ground truth has the ball
With --qwen: the same number metrics for the Qwen2.5-VL readings.
Runs in the sn-gamestate environment; reuses summarise.py's loader.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarise import fresh_fits, load_state  # noqa: E402

PERSON_ROLES = {"player", "goalkeeper", "referee", "other"}


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: n x 4, b: m x 4 (ltwh) -> n x m IoU."""
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None]), 0, None)
    inter = iw * ih
    return inter / (a[:, 2:].prod(1)[:, None] + b[:, 2:].prod(1)[None] - inter + 1e-9)


def mode_number(s: pd.Series):
    v = [str(int(float(x))) for x in s.dropna() if str(x).strip() not in ("", "nan", "None")]
    return Counter(v).most_common(1)[0][0] if v else None


def load_gt(clips: dict, gt_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, set]:
    persons, balls, labelled = [], [], set()
    for c in clips["clips"]:
        lab = json.loads((gt_dir / c["clip"] / "Labels-GameState.json").read_text())
        cats = {x["id"]: x.get("name") for x in lab.get("categories", [])}
        frame_of = {}
        for im in lab["images"]:
            f = c["start_frame"] + int(Path(im["file_name"]).stem) - 1
            frame_of[im["image_id"]] = f
            if im.get("is_labeled", True):
                labelled.add(f)
        for an in lab["annotations"]:
            bb = an.get("bbox_image")
            if not bb or an["image_id"] not in frame_of:
                continue
            at = an.get("attributes") or {}
            role = at.get("role") or cats.get(an.get("category_id"))
            row = dict(frame=frame_of[an["image_id"]], clip=c["clip"], gt_track=f'{c["clip"]}:{an.get("track_id")}',
                       x=bb["x"], y=bb["y"], w=bb["w"], h=bb["h"], role=role, jersey=at.get("jersey"))
            (balls if role == "ball" else persons if role in PERSON_ROLES else []).append(row)
    return pd.DataFrame(persons), pd.DataFrame(balls), labelled


def number_scores(per_track: pd.DataFrame, col: str, gt_of_track: dict | None, gt_jersey: dict | None) -> dict:
    has = per_track[col].notna()
    out = {"tracks_with_number_share": round(float(has.mean()), 3),
           "tracks_with_number_share_excluding_10": round(float((has & (per_track[col].astype(str) != "10")).mean()), 3)}
    if gt_of_track is not None:
        rows = [(n, gt_jersey.get(gt_of_track.get(t))) for t, n in per_track.loc[has, col].items()]
        rows = [(n, g) for n, g in rows if g not in (None, "", "None")]
        out["numbers_checked"] = len(rows)
        out["number_precision"] = round(sum(str(n) == str(g) for n, g in rows) / len(rows), 3) if rows else None
        # readings other than "10": the vision-language model answers 10 far more often than any shirt shows it
        r10 = [(n, g) for n, g in rows if str(n) != "10"]
        out["numbers_checked_excluding_10"] = len(r10)
        out["number_precision_excluding_10"] = round(sum(str(n) == str(g) for n, g in r10) / len(r10), 3) if r10 else None
        out["readings_of_10_correct"] = f'{sum(str(g) == "10" for n, g in rows if str(n) == "10")} of {len(rows) - len(r10)}'
        # labelled people whose number some matched track read correctly
        ok = {gt_of_track[t] for t, n in per_track.loc[has, col].items()
              if gt_of_track.get(t) and str(gt_jersey.get(gt_of_track[t])) == str(n)}
        labelled = {k for k, v in gt_jersey.items() if v not in (None, "", "None")}
        out["labelled_people_read_share"] = round(len(ok & labelled) / len(labelled), 3) if labelled else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rfdetr")
    ap.add_argument("--clips")
    ap.add_argument("--gt-dir")
    ap.add_argument("--qwen")
    a = ap.parse_args()

    det, img = load_state(a.state)
    img = img.sort_values("frame")
    nframes = len(img)
    res: dict = {"label": a.label, "frames": nframes, "fps": a.fps}
    if "parameters" in img:
        res["calibration_fresh_fit_share"] = round(float(fresh_fits(img["parameters"]).mean()), 3)

    if "track_id" not in det:           # a calibration-only run
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return
    det = det[det["track_id"].notna()].copy()
    det["frame"] = det["image_id"].map(dict(zip(img.index, img["frame"])))
    clips = json.loads(Path(a.clips).read_text()) if a.clips else None
    if clips:
        bounds = np.array([c["start_frame"] for c in clips["clips"]])
        det["clip"] = np.searchsorted(bounds, det["frame"].to_numpy(), side="right") - 1
    else:
        det["clip"] = 0
    det["tk"] = det["clip"].astype(str) + ":" + det["track_id"].astype(int).astype(str)
    jn = "jersey_number" if "jersey_number" in det else None
    agg = {"first": ("frame", "min"), "last": ("frame", "max"), "n": ("frame", "size")}
    per = det.groupby("tk").agg(**agg)
    per["secs"] = (per["last"] - per["first"] + 1) / a.fps
    per["number"] = det.groupby("tk")[jn].apply(mode_number) if jn else None
    person_minutes = len(det) / a.fps / 60
    res["tracks"] = {"count": int(len(per)), "median_seconds": round(float(per["secs"].median()), 2),
                     "mean_seconds": round(float(per["secs"].mean()), 2),
                     "per_player_minute": round(len(per) / person_minutes, 2) if person_minutes else None}

    gt_of_track = gt_jersey = None
    if clips:
        gtp, gtb, labelled = load_gt(clips, Path(a.gt_dir))
        g_by_f = {f: g for f, g in gtp.groupby("frame")}
        det["gt"] = None
        for f, d in det.groupby("frame"):
            g = g_by_f.get(f)
            if g is None or f not in labelled:
                continue
            m = iou(np.stack(d["bbox_ltwh"].to_numpy()).astype(float), g[["x", "y", "w", "h"]].to_numpy(float))
            used, assign = set(), {}
            for i, j in sorted(zip(*np.nonzero(m >= 0.5)), key=lambda ij: -m[ij]):
                if i not in assign and j not in used:
                    assign[i] = j
                    used.add(j)
            for i, j in assign.items():
                det.at[d.index[i], "gt"] = g["gt_track"].iloc[j]
        matched = det[det["gt"].notna()]
        gt_of_track = matched.groupby("tk")["gt"].agg(lambda s: s.value_counts().index[0]).to_dict()
        gt_jersey = gtp.groupby("gt_track")["jersey"].agg(lambda s: s.dropna().iloc[0] if s.notna().any() else None).to_dict()
        frag = matched.groupby("gt")["tk"].nunique()
        res["ground_truth"] = {"people": int(gtp["gt_track"].nunique()), "labelled_frames": len(labelled),
                               "detections_matched_share": round(len(matched) / max(len(det), 1), 3),
                               "tracks_per_person": round(float(frag.mean()), 2),
                               "people_with_jersey_label": int(sum(v not in (None, "", "None") for v in gt_jersey.values()))}
    res["numbers_mmocr"] = number_scores(per, "number", gt_of_track, gt_jersey)

    if a.qwen:
        q = pd.read_parquet(a.qwen)
        q["tk"] = q["clip"].astype(str) + ":" + q["track_id"].astype(int).astype(str) if "clip" in q else "0:" + q["track_id"].astype(int).astype(str)
        qn = q.set_index("tk")["number"].reindex(per.index)
        res["numbers_qwen"] = number_scores(pd.DataFrame({"number": qn}), "number", gt_of_track, gt_jersey)
        both = per["number"].notna() & qn.notna()
        res["numbers_qwen"]["agrees_with_mmocr_share"] = round(float((per.loc[both, "number"].astype(str) == qn[both].astype(str)).mean()), 3) if both.any() else None

    if a.rfdetr:
        rf = pd.read_parquet(a.rfdetr)
        rb = rf[(rf["cls"] == 37) & (rf["conf"] >= 0.3)]
        res["ball_detected_frame_share"] = round(rb["frame"].nunique() / nframes, 3)
        if clips and len(gtb):
            gtb = gtb[gtb["frame"].isin(labelled)]
            pred = {f: g for f, g in rb.groupby("frame")}
            hit = 0
            for r in gtb.itertuples():
                p = pred.get(r.frame)
                if p is not None and (np.hypot((p.x1 + p.x2) / 2 - (r.x + r.w / 2), (p.y1 + p.y2) / 2 - (r.y + r.h / 2)) <= 25).any():
                    hit += 1
            res["ground_truth"]["ball_labelled_frames"] = int(gtb["frame"].nunique())
            res["ground_truth"]["ball_recall"] = round(hit / max(len(gtb), 1), 3)

    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
