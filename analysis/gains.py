"""Label every opponent gain the tracking sees with the official DFL event of the
same player within 2 s (InterceptedBall, BallClaimed/recovery, tackle or none),
for studying DFL's interception definition. Writes data/work/gains.parquet."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from trk import derived as D  # noqa: E402

MATCHES = ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
rows = []
for m in MATCHES:
    d = D.run(m)
    a = d["arrays"]
    tr = d["transitions"]
    g = tr[(tr["same_team"] == 0)].copy()
    g = g[~((g["v"] > 12) & (g["to_goal_t"] < 2) & (g["to_goal_y"] < 4))]          # not shots
    off = pd.read_parquet(f"data/work/{m}/official_stats.parquet")
    # extra geometry at the gain: the passer's nearest teammate to the gain point, ball speed at the gain
    X, Y, B = a["X"], a["Y"], a["ball"]
    team_arr = np.array([a["team"][p] for p in a["pids"]])
    mate_d, ball_v_gain = [], []
    for r in g.itertuples():
        b0 = int(r.b0)
        bx, by = B[b0, 0], B[b0, 1]
        mates = team_arr == r.ta
        dd = np.hypot(X[b0, mates] - bx, Y[b0, mates] - by)
        mate_d.append(float(np.nanmin(dd)) if np.isfinite(dd).any() else 99.0)
        k0 = max(b0 - 3, 0)
        ball_v_gain.append(float(np.hypot(B[b0, 0] - B[k0, 0], B[b0, 1] - B[k0, 1]) / max((b0 - k0) / 12.5, 1e-6)))
    g["mate_d_gain"] = mate_d
    g["ball_v_gain"] = ball_v_gain
    lab = []
    for r in g.itertuples():
        o = off[(off["player"] == r.pb) & (off["period"] == r.period) & ((off["t"] - r.ts).abs() <= 2.0)]
        kinds = set(o["type"])
        lab.append("interceptions" if "interceptions" in kinds else "recoveries" if "recoveries" in kinds
                   else "tackles" if "tackles" in kinds else "none")
    g["official"] = lab
    g["match"] = m
    rows.append(g)
    print(m, len(g), pd.Series(lab).value_counts().to_dict(), flush=True)
out = pd.concat(rows, ignore_index=True)
out.to_parquet("data/work/gains.parquet")
