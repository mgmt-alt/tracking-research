"""Step 5: pitch control, pressing and key moments with databallpy.

    python pipeline/space.py J03WMX

databallpy works on frames whose columns are home_<n>_x/_y/_vx/_vy, away_..., ball_x,
ball_y, with the home team attacking +x. Velocities: central differences of the
12.5 Hz positions after a 0.4 s rolling mean.

  pitch control   databallpy.get_pitch_control_single_frame (Fernandez & Born 2018),
                  every 2 s of live play on a 53 x 34 grid. Kept per half as the mean
                  surface and as the home team's share of the pitch per minute.
  pressing        databallpy.get_pressure_on_player (Andrienko et al. 2016) on the
                  player in control of the ball, every 1 s of live play; the mean
                  pressure each team applies, per 5 minutes.
  key moments     the 10 s before each goal and 2 s after, at 5 frames a second, with
                  a pitch control surface per frame (for the animated replay).

Writes data/work/<match>/space.json.
"""

from __future__ import annotations

import json
import sys
import time
import xml.etree.ElementTree as ET
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from databallpy.features import get_pitch_control_single_frame, get_pressure_on_player

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trk import derived as D  # noqa: E402
from trk import rules  # noqa: E402

HZ = 12.5
PITCH = [105.0, 68.0]
NX, NY = 53, 34


def home_team(match: str) -> str:
    root = ET.parse(glob.glob(f"data/raw/*matchinformation*{match}.xml")[0]).getroot()
    return next(t.attrib["TeamName"] for t in root.iter("Team") if t.attrib.get("Role") == "home")


def frames_df(a: dict, home: str, attack: dict) -> tuple[pd.DataFrame, dict]:
    """databallpy layout, flipped so the home team always attacks +x."""
    flip = np.array([attack[(home, int(h))] for h in a["period"]], float)[:, None]
    X = pd.DataFrame(a["X"]).rolling(5, center=True, min_periods=1).mean().to_numpy() * flip
    Y = pd.DataFrame(a["Y"]).rolling(5, center=True, min_periods=1).mean().to_numpy() * flip
    X[np.isnan(a["X"])] = np.nan
    Y[np.isnan(a["Y"])] = np.nan
    VX = np.gradient(X, axis=0) * HZ
    VY = np.gradient(Y, axis=0) * HZ
    # a period boundary isn't a velocity
    edge = np.r_[True, a["period"][1:] != a["period"][:-1]]
    VX[edge] = 0.0
    VY[edge] = 0.0
    cols, ids = {}, {}
    n = {"home": 0, "away": 0}
    for i, p in enumerate(a["pids"]):
        side = "home" if a["team"][p] == home else "away"
        n[side] += 1
        cid = f"{side}_{n[side]}"
        ids[cid] = p
        cols[f"{cid}_x"], cols[f"{cid}_y"], cols[f"{cid}_vx"], cols[f"{cid}_vy"] = X[:, i], Y[:, i], VX[:, i], VY[:, i]
    df = pd.DataFrame(cols)
    df["ball_x"] = a["ball"][:, 0] * flip[:, 0]
    df["ball_y"] = a["ball"][:, 1] * flip[:, 0]
    return df, ids


def on_pitch(row: pd.Series) -> pd.Series:
    """Only players on the pitch in this frame (databallpy skips NaN velocities, but
    pressure needs NaN positions gone too)."""
    keep = [c for c in row.index if c.startswith("ball") or np.isfinite(row[c])]
    return row[keep]


def main(match: str) -> None:
    t0 = time.time()
    a = D.arrays(match)
    out = Path("data/work") / match
    home = home_team(match)
    attack = D.attack_direction(a)
    attack = {(str(k[0]), int(k[1])): float(v) for k, v in attack.items()}
    df, ids = frames_df(a, home, attack)
    alive, t, per = a["alive"], a["t"], a["period"]

    # pitch control: every 2 s of live play
    idx = np.where(alive & (np.round(t * HZ).astype(int) % int(2 * HZ) == 0))[0]
    mean_pc = {1: np.zeros((NY, NX)), 2: np.zeros((NY, NX))}
    cnt = {1: 0, 2: 0}
    share = []
    for i in idx:
        pc = get_pitch_control_single_frame(on_pitch(df.iloc[i]), PITCH, NX, NY)
        home_pc = 1.0 - pc                       # databallpy returns sigmoid(away - home): high = away
        mean_pc[int(per[i])] += home_pc
        cnt[int(per[i])] += 1
        share.append({"period": int(per[i]), "minute": float(t[i] / 60), "home_share": float((home_pc > 0.5).mean())})
    print(f"pitch control: {len(idx)} frames, {time.time() - t0:.0f} s", flush=True)
    per_min = (pd.DataFrame(share).assign(m=lambda d: d["minute"].astype(int))
               .groupby(["period", "m"])["home_share"].mean().reset_index())

    # pressing: pressure on the player in control, every 1 s of live play
    runs = rules.controls(a["X"], a["Y"], a["ball"], alive, rules.CONTROL_M, HZ)
    holder = np.full(len(t), -1)
    for s, e, j in runs:
        holder[s:e + 1] = j
    col_of = {p: c for c, p in ids.items()}
    pidx = np.where(alive & (holder >= 0) & (np.round(t * HZ).astype(int) % int(HZ) == 0))[0]
    press = []
    for i in pidx:
        p = a["pids"][holder[i]]
        row = on_pitch(df.iloc[i])
        cid = col_of[p]
        if f"{cid}_x" not in row.index:
            continue
        val = get_pressure_on_player(row, cid, pitch_size=PITCH)
        pressing_team = next(tm for tm in set(a["team"].values()) if tm != a["team"][p])
        press.append({"period": int(per[i]), "minute": float(t[i] / 60), "team": pressing_team, "pressure": float(val)})
    print(f"pressing: {len(press)} frames, {time.time() - t0:.0f} s", flush=True)
    pr = pd.DataFrame(press)
    pr["block"] = (pr["minute"] // 5).astype(int)
    press_blocks = (pr.groupby(["period", "block", "team"])["pressure"].agg(["mean", "size"]).reset_index()
                    .rename(columns={"mean": "pressure", "size": "n"}))

    # key moments: the goals, 10 s before to 2 s after, 5 fps, with pitch control
    goals = json.loads((out / "goals.json").read_text(encoding="utf-8"))["derived"]
    names = {p["id"]: p for p in a["players"]}
    moments = []
    for g in goals:
        i_goal = int(g["frame_i"])
        lo = max(i_goal - int(10 * HZ), 0)
        hi = min(i_goal + int(2 * HZ), len(t) - 1)
        frames = []
        for i in range(lo, hi + 1, int(HZ / 5)):
            row = on_pitch(df.iloc[i])
            pc = 1.0 - get_pitch_control_single_frame(row, PITCH, NX, NY)
            pl = []
            for cid, p in ids.items():
                if f"{cid}_x" in row.index:
                    pl.append([round(float(row[f"{cid}_x"]), 2), round(float(row[f"{cid}_y"]), 2),
                               cid.startswith("home") and 1 or 0, names[p]["number"]])
            frames.append({"t": round(float(t[i] - t[i_goal]), 2),
                           "ball": [round(float(df["ball_x"].iloc[i]), 2), round(float(df["ball_y"].iloc[i]), 2)],
                           "players": pl, "pc": np.round(pc, 2).flatten().tolist()})
        moments.append({"goal": g, "scorer": names[g["player"]]["name"],
                        "assist": names[g["assist"]]["name"] if g.get("assist") else None,
                        "period": g["period"], "clock": g["t"], "frames": frames})
    print(f"key moments: {len(moments)}, {time.time() - t0:.0f} s", flush=True)

    res = {"home": home, "grid": [NX, NY], "orientation": "home attacks +x in every period",
           "mean_pc": {h: np.round(mean_pc[h] / max(cnt[h], 1), 3).flatten().tolist() for h in (1, 2)},
           "share_per_minute": per_min.to_dict("records"), "press_blocks": press_blocks.to_dict("records"),
           "moments": moments}
    (out / "space.json").write_text(json.dumps(res), encoding="utf-8")
    print(per_min.groupby("period")["home_share"].mean().round(3).to_dict(),
          press_blocks.groupby("team")["pressure"].mean().round(1).to_dict())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "J03WMX")
