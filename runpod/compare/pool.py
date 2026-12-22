"""Pool the comparison metrics into one table (laptop side).

    python runpod/compare/pool.py data/part2/compare

The SoccerNet control ran in two halves (clips 1-4 and 5-8, metrics.py on each), so
its figures are pooled here: shares weighted by frames, tracks, checked numbers or
labelled people, as each share is defined; mean track length weighted by tracks.
Medians can't be pooled exactly, so the two halves' medians are both given.
Writes comparison.json next to the inputs and prints a table.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load(d: Path, name: str):
    p = d / name
    return json.loads(p.read_text()) if p.exists() else None


def wavg(parts, value, weight):
    pts = [(value(p), weight(p)) for p in parts if value(p) is not None and weight(p)]
    w = sum(x for _, x in pts)
    return round(sum(v * x for v, x in pts) / w, 3) if w else None


def pool_control(parts: list[dict], qparts: list[dict]) -> dict:
    tr = lambda p: p["tracks"]
    person_min = lambda p: tr(p)["count"] / tr(p)["per_player_minute"]
    out = {
        "clips": 4 * len(parts), "frames": sum(p["frames"] for p in parts),
        "calibration_fresh_fit_share": wavg(parts, lambda p: p["calibration_fresh_fit_share"], lambda p: p["frames"]),
        "tracks": {"count": sum(tr(p)["count"] for p in parts),
                   "median_seconds_by_half": [tr(p)["median_seconds"] for p in parts],
                   "mean_seconds": wavg(parts, lambda p: tr(p)["mean_seconds"], lambda p: tr(p)["count"]),
                   "per_player_minute": round(sum(tr(p)["count"] for p in parts) / sum(person_min(p) for p in parts), 2)},
        "tracks_per_person": wavg(parts, lambda p: p["ground_truth"]["tracks_per_person"], lambda p: p["ground_truth"]["people"]),
        "people": sum(p["ground_truth"]["people"] for p in parts),
        "ball_detected_frame_share": wavg(parts, lambda p: p["ball_detected_frame_share"], lambda p: p["frames"]),
        "ball_recall": wavg(parts, lambda p: p["ground_truth"]["ball_recall"], lambda p: p["ground_truth"]["ball_labelled_frames"]),
    }
    for key, src in (("numbers_mmocr", parts), ("numbers_qwen", qparts)):
        src = qparts if key == "numbers_mmocr" and len(qparts) == len(parts) else src   # re-scored files carry every field
        n = [p[key] | {"_tracks": p["tracks"]["count"], "_people": p["ground_truth"]["people_with_jersey_label"]} for p in src if p and key in p]
        if not n:
            continue
        out[key] = {
            "tracks_with_number_share": wavg(n, lambda x: x["tracks_with_number_share"], lambda x: x["_tracks"]),
            "tracks_with_number_share_excluding_10": wavg(n, lambda x: x.get("tracks_with_number_share_excluding_10"), lambda x: x["_tracks"]),
            "numbers_checked": sum(x["numbers_checked"] for x in n),
            "number_precision": wavg(n, lambda x: x["number_precision"], lambda x: x["numbers_checked"]),
            "numbers_checked_excluding_10": sum(x.get("numbers_checked_excluding_10", 0) for x in n),
            "number_precision_excluding_10": wavg(n, lambda x: x.get("number_precision_excluding_10"), lambda x: x.get("numbers_checked_excluding_10", 0)),
            "readings_of_10_correct": [x.get("readings_of_10_correct") for x in n],
            "labelled_people_read_share": wavg(n, lambda x: x["labelled_people_read_share"], lambda x: x["_people"]),
        }
    return out


def main() -> None:
    d = Path(sys.argv[1])
    parts = [p for p in (load(d, "control.json"), load(d, "control_b.json")) if p]
    qparts = [p for p in (load(d, "control_qwen.json"), load(d, "control_b_qwen.json")) if p]
    res = {
        "npl": {"pnlcalib_strongsort_mmocr": load(d, "npl_firstrun.json"), "nbjw": load(d, "npl_nbjw.json"),
                "botsort": load(d, "npl_botsort.json"), "qwen": (load(d, "npl_qwen.json") or {}).get("numbers_qwen")},
        "control": pool_control(parts, qparts),
    }
    (d / "comparison.json").write_text(json.dumps(res, indent=1))
    n, c = res["npl"], res["control"]
    f = n["pnlcalib_strongsort_mmocr"]
    rows = [
        ("Calibration, fresh fit (PnLCalib)", f["calibration_fresh_fit_share"], c["calibration_fresh_fit_share"]),
        ("Calibration, fresh fit (NBJW)", (n["nbjw"] or {}).get("calibration_fresh_fit_share"), None),
        ("Tracks per player-minute (StrongSORT)", f["tracks"]["per_player_minute"], c["tracks"]["per_player_minute"]),
        ("Median track, s (StrongSORT)", f["tracks"]["median_seconds"], c["tracks"]["median_seconds_by_half"]),
        ("Mean track, s (StrongSORT)", f["tracks"]["mean_seconds"], c["tracks"]["mean_seconds"]),
        ("Tracks per player-minute (BoT-SORT)", (n["botsort"] or {}).get("tracks", {}).get("per_player_minute"), None),
        ("Median / mean track, s (BoT-SORT)", [(n["botsort"] or {}).get("tracks", {}).get(k) for k in ("median_seconds", "mean_seconds")], None),
        ("Tracks with a number (MMOCR)", f["numbers_mmocr"]["tracks_with_number_share"], c["numbers_mmocr"]["tracks_with_number_share"]),
        ("  precision (MMOCR)", None, c["numbers_mmocr"]["number_precision"]),
        ("Tracks with a number (Qwen, all)", (n["qwen"] or {}).get("tracks_with_number_share"), c.get("numbers_qwen", {}).get("tracks_with_number_share")),
        ("Tracks with a number (Qwen, not 10)", (n["qwen"] or {}).get("tracks_with_number_share_excluding_10"), c.get("numbers_qwen", {}).get("tracks_with_number_share_excluding_10")),
        ("  precision (Qwen, not 10)", None, c.get("numbers_qwen", {}).get("number_precision_excluding_10")),
        ("Ball detected (share of frames)", f["ball_detected_frame_share"], c["ball_detected_frame_share"]),
        ("  ball recall vs ground truth", None, c["ball_recall"]),
    ]
    print(f"{'metric':42} {'NPL':>14} {'SoccerNet control':>20}")
    for name, a, b in rows:
        print(f"{name:42} {str(a):>14} {str(b):>20}")


if __name__ == "__main__":
    main()
