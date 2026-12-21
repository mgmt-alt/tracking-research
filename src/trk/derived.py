"""Events derived from tracking alone: the reused rules, plus goals, assists,
saves and minutes, and SPADL actions for VAEP.

Everything here sees only positions: no event feed, no referee. What tracking
can't see (cards, VAR decisions, penalties awarded) is marked as such where it
matters.
"""

from __future__ import annotations

import glob
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from trk import rules

HZ = 12.5
L, W = 105.0, 68.0
GOAL_HALF_W, BAR = 3.66, 2.44
FPL = {"TW": "GK", "IVL": "DEF", "IVR": "DEF", "IVZ": "DEF", "LV": "DEF", "RV": "DEF",
       "DML": "MID", "DMR": "MID", "DMZ": "MID", "DLM": "MID", "DRM": "MID", "OLM": "MID", "ORM": "MID",
       "ZO": "MID", "HL": "MID", "HR": "MID", "LM": "MID", "RM": "MID",
       "STL": "FWD", "STR": "FWD", "STZ": "FWD", "LA": "FWD", "RA": "FWD"}


def positions(match: str) -> dict:
    """Player id -> FPL position from the match information's PlayingPosition."""
    root = ET.parse(glob.glob(f"data/raw/*matchinformation*{match}.xml")[0]).getroot()
    return {p.attrib["PersonId"]: FPL.get(p.attrib.get("PlayingPosition", ""), "MID") for p in root.iter("Player")}


def arrays(match: str) -> dict:
    d = pd.read_parquet(Path("data/work") / match / "tracking.parquet")
    players = json.loads((Path("data/work") / match / "players.json").read_text(encoding="utf-8"))
    team = {p["id"]: p["team"] for p in players}
    pids = [p for p in team if f"{p}_x" in d.columns]
    X = d[[f"{p}_x" for p in pids]].to_numpy(float)
    Y = d[[f"{p}_y" for p in pids]].to_numpy(float)
    ball = d[["ball_x", "ball_y", "ball_z"]].to_numpy(float)
    return {"t": d["t"].to_numpy(float), "period": d["period"].to_numpy(int), "frame": d["frame"].to_numpy(),
            "pids": pids, "X": X, "Y": Y, "ball": ball, "alive": (d["ball_state"] == "alive").to_numpy(),
            "team": team, "players": players}


def minutes(a: dict) -> dict:
    on = np.isfinite(a["X"]) & (np.abs(a["X"]) <= L / 2 + 5) & (np.abs(a["Y"]) <= W / 2 + 5)
    return {p: int(round(on[:, i].sum() / HZ / 60)) for i, p in enumerate(a["pids"])}


# The ball can go live up to about 3 m from the spot at a kick-off: J03WQQ's restart
# after its only goal was 3.0 m away, so the radius is 4 m (3 m missed that goal).
KICKOFF_R = 4.0


def detect_goals(a: dict, runs: list, attack: dict) -> pd.DataFrame:
    """A goal, as tracking sees it: play restarts with a kick-off (the ball goes live on
    the centre spot) after a dead ball whose last live position was in a goal mouth.
    DFL's ball position freezes when play stops, often a few centimetres short of the
    line, so the line itself can't be the test. A goal ruled out after a restart by
    kick-off can't be told apart, nor can a penalty from open play.
    Scorer: the last player of the attacking team to control the ball in the 6 s
    before; if none, an own goal by the last player to touch it. Assist: the teammate
    whose control run came straight before the scorer's, within 8 s."""
    b, t, per, alive = a["ball"], a["t"], a["period"], a["alive"]
    starts = np.where(alive[1:] & ~alive[:-1])[0] + 1          # ball goes live
    team_of = a["team"]
    out = []
    for j in starts:
        if np.hypot(b[j, 0], b[j, 1]) > KICKOFF_R:
            continue                                          # not a kick-off
        i = j - 1
        while i > 0 and not alive[i]:
            i -= 1
        if per[i] != per[j] or t[j] - t[i] > 300:
            continue                                          # period start, not a goal
        x, y = b[i, 0], b[i, 1]
        if not (abs(x) > L / 2 - 2.0 and abs(y) < GOAL_HALF_W + 0.5):
            continue
        side = np.sign(x)
        recent = [r for r in runs if r[1] <= i and t[i] - t[r[1]] <= 6 and per[r[1]] == per[i]]
        if not recent:
            continue
        attackers = [r for r in recent if attack[(team_of[a["pids"][r[2]]], per[i])] == side]
        own = not attackers
        k_run = (attackers or recent)[-1]
        scorer = a["pids"][k_run[2]]
        assist = None
        k = runs.index(k_run)
        if k > 0 and not own:
            p0, p1, jq = runs[k - 1]
            prev = a["pids"][jq]
            if prev != scorer and team_of[prev] == team_of[scorer] and t[k_run[0]] - t[p1] < 8:
                assist = prev
        out.append({"frame_i": int(i), "t": float(t[i]), "period": int(per[i]), "player": scorer,
                    "team": team_of[scorer], "assist": assist, "own_goal": bool(own), "shot_t": float(t[k_run[1]]),
                    "restart_t": float(t[j])})
    return pd.DataFrame(out)


def attack_direction(a: dict) -> dict:
    """(team, period) -> +1 if the team attacks towards +x."""
    team_arr = np.array([a["team"][p] for p in a["pids"]])
    own = rules.own_goal_x(a["X"], team_arr, a["period"])
    return {k: -np.sign(v) for k, v in own.items()}


def run(match: str) -> dict:
    a = arrays(match)
    tr = rules.transitions(a["t"], a["pids"], a["X"], a["Y"], a["ball"], a["alive"], a["period"], a["team"],
                           sd=0.0, hz=HZ, length=L)
    ev = rules.rules(tr, "dfl", sd=0.0, hz=HZ, length=L)
    tr["period"] = a["period"][tr["a1"].to_numpy()]
    ev["period"] = a["period"][ev["i"].to_numpy(int)]
    radius = rules.CONTROL_M
    runs = rules.controls(a["X"], a["Y"], a["ball"], a["alive"], radius, HZ)
    attack = attack_direction(a)
    goals = detect_goals(a, runs, attack)
    pos = positions(match)
    gk = {p for p, v in pos.items() if v == "GK"}
    saves = tr[(tr["ta"] != tr["tb"]) & tr["pb"].isin(gk) & (tr["v"] > 12) & (tr["to_goal_t"] < 2) & (tr["to_goal_y"] < 4)]
    saves = saves[~saves["te"].round(1).isin(goals["shot_t"].round(1) if len(goals) else [])]
    return {"arrays": a, "transitions": tr, "events": ev, "goals": goals, "minutes": minutes(a),
            "saves": saves[["ts", "pb", "tb", "a1", "b0"]].rename(columns={"ts": "t", "pb": "player", "tb": "team"}),
            "attack": attack, "positions": pos, "runs": runs}


def spadl(d: dict, game_id: int) -> pd.DataFrame:
    """SPADL actions from the derived transitions, in each team's attacking direction
    (0-105 x 0-68, as socceraction expects)."""
    a, tr, goals, attack = d["arrays"], d["transitions"], d["goals"], d["attack"]
    ball = a["ball"]
    goal_shots = set(np.round(goals.loc[~goals["own_goal"], "shot_t"], 2)) if len(goals) else set()
    rows = []

    def add(t, period, player, team, s, e, kind, result):
        f = attack[(team, period)]
        rows.append({"game_id": game_id, "period_id": int(period), "time_seconds": float(t), "team_id": team,
                     "player_id": player, "start_x": f * s[0] + L / 2, "start_y": f * s[1] + W / 2,
                     "end_x": f * e[0] + L / 2, "end_y": f * e[1] + W / 2,
                     "type_name": kind, "result_name": result, "bodypart_name": "foot"})

    for r in tr.itertuples():
        s, e = ball[r.a1, :2], ball[r.b0, :2]
        if not (np.isfinite(s).all() and np.isfinite(e).all()):
            continue
        h = r.period
        if r.v > 12 and r.to_goal_t < 2 and r.to_goal_y < 4:
            add(r.te, h, r.pa, r.ta, s, e, "shot", "success" if round(r.te, 2) in goal_shots else "fail")
            if r.tb != r.ta:
                add(r.ts, h, r.pb, r.tb, e, e, "keeper_save" if r.pb in d["positions"] and d["positions"][r.pb] == "GK"
                    else "clearance", "success")
            continue
        if r.same_team:
            if not r.same_player:
                add(r.te, h, r.pa, r.ta, s, e, "pass", "success")
            continue
        own_third = r.a_from_own_goal < 0.4 * L
        if own_third and r.v > 8 and r.dx_away > 10:
            add(r.te, h, r.pa, r.ta, s, e, "clearance", "success")
            continue
        if r.gap <= 1.0 and r.run_a >= 0.24 and r.d_ab_te <= 2.5:
            add(r.ts, h, r.pb, r.tb, e, e, "tackle", "success")
        else:
            # a failed pass; the gain is an interception only by DFL's definition (rules.py),
            # as in the official SPADL, which has no action for other ball recoveries
            add(r.te, h, r.pa, r.ta, s, e, "pass", "fail")
            if rules.dfl_interception(r):
                add(r.ts, h, r.pb, r.tb, e, e, "interception", "success")
    sp = pd.DataFrame(rows).sort_values(["period_id", "time_seconds"]).reset_index(drop=True)
    sp["original_event_id"] = sp.index.astype(str)
    return sp


def official_spadl(sp: pd.DataFrame, attack: dict, team_ids: dict, game_id: int, offsets: dict | None = None) -> pd.DataFrame:
    """Official events (trk.official.parse()['spadl']) in SPADL layout. End points are the
    next action's start, the usual convention when the feed gives none. Teams are
    renamed from DFL club ids to names via team_ids; keeper saves get the keeper's team."""
    sp = sp.copy()
    sp["team"] = sp["team"].map(team_ids).fillna(sp["team"])
    if offsets:
        sp["t"] = sp["t"] + sp["period"].map(offsets).fillna(0.0)
    nxt = sp.groupby("period")[["x", "y"]].shift(-1)
    sp["ex"] = nxt["x"].fillna(sp["x"])
    sp["ey"] = nxt["y"].fillna(sp["y"])
    rows = []
    for r in sp.itertuples():
        if not isinstance(r.team, str) or (r.team, r.period) not in attack or not np.isfinite(r.x):
            continue
        f = attack[(r.team, r.period)]
        rows.append({"game_id": game_id, "period_id": int(r.period), "time_seconds": float(r.t), "team_id": r.team,
                     "player_id": r.player, "start_x": f * r.x + L / 2, "start_y": f * r.y + W / 2,
                     "end_x": f * r.ex + L / 2, "end_y": f * r.ey + W / 2, "type_name": r.type_name,
                     "result_name": r.result_name, "bodypart_name": r.bodypart_name, "original_event_id": str(r.Index)})
    return pd.DataFrame(rows)
