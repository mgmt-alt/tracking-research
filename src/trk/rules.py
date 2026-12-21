"""Events from tracking data: a rule set over changes of ball control.

Reused from the author's earlier DFL rules test (second pass, rules v2 aligned to
the Opta definitions of tackles, interceptions, clearances, blocks and
recoveries). On clean DFL tracking those rules reached per-player correlations
of 0.23-0.77 for the defensive stats and 0.99 for passes.

Coordinates: metres from the centre spot, x along the pitch, ball (n, 3) = x, y, z.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

CONTROL_M = 1.5        # a player within this distance of a low ball controls it
BALL_Z_MAX = 3.0       # headers count as touches (v1 used 2 m, which dropped headed clearances)
LENGTH = 105.0
TYPES = ["tackles", "interceptions", "recoveries", "clearances", "blocks", "passes", "shots"]


def smooth(A: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return A
    out = pd.DataFrame(A).rolling(w, center=True, min_periods=1).mean().to_numpy(copy=True)
    out[np.isnan(A)] = np.nan
    return out


def prepare(X, Y, ball, sd: float, hz: float):
    if sd > 0:
        w = int(hz)
        X, Y = smooth(X, w), smooth(Y, w)
        ball = np.c_[smooth(ball[:, :2], max(1, w // 2)), ball[:, 2:]]
    return X, Y, ball, CONTROL_M + 1.2 * sd / np.sqrt(hz)


def controls(X, Y, ball, alive, radius: float, hz: float = 12.5):
    """Runs of frames (start, end, player column) in which one player controls the ball.
    A gap of up to ~0.16 s inside a run is bridged."""
    bridge = max(2, int(round(2 * hz / 12.5)))
    d = np.hypot(X - ball[:, [0]], Y - ball[:, [1]])
    d[np.isnan(d)] = np.inf
    j = np.argmin(d, 1)
    ok = (d[np.arange(len(j)), j] < radius) & (np.nan_to_num(ball[:, 2], nan=0) < BALL_Z_MAX) & alive & ~np.isnan(ball[:, 0])
    runs, cur = [], None
    for i in range(len(j)):
        k = j[i] if ok[i] else -1
        if cur and k == cur[2] and i - cur[1] <= bridge:
            cur[1] = i
        else:
            if cur:
                runs.append(tuple(cur))
            cur = [i, i, k] if k >= 0 else None
    if cur:
        runs.append(tuple(cur))
    return runs


def own_goal_x(X, team_arr, period, length: float = LENGTH):
    """Per (team, period): x of the goal the team defends: the side of its deepest
    player on average among those on the pitch for most of the half, the
    goalkeeper. (The team's mean position fails when one side
    camps in the other's half: Düsseldorf in DFL J03WR9.)"""
    out = {}
    for tm in set(team_arr):
        cols = np.where(team_arr == tm)[0]
        for h in np.unique(period):
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                Xh = X[period == h][:, cols]
                mx = np.nanmean(Xh, axis=0)
            mx[np.isfinite(Xh).mean(axis=0) < 0.5] = np.nan        # only players there most of the half
            if not np.isfinite(mx).any():                          # nobody on for long: fall back to the team mean
                out[(tm, h)] = -length / 2 if np.nanmean(Xh) < 0 else length / 2
                continue
            k = int(np.nanargmax(np.abs(mx)))
            out[(tm, h)] = -length / 2 if mx[k] < 0 else length / 2
    return out


def transitions(t, pids, X, Y, ball, alive, period, team, sd: float = 0.0, hz: float = 12.5,
                length: float = LENGTH) -> pd.DataFrame:
    """Every change of control between two runs, with the features the rules and the
    classifier use. t: seconds per frame; pids: player per column; X, Y: (frames, players);
    alive: ball in play per frame; period: half per frame; team: player -> team."""
    X, Y, ball, radius = prepare(X, Y, ball, sd, hz)
    runs = controls(X, Y, ball, alive, radius, hz)
    team_arr = np.array([team[p] for p in pids])
    goal = own_goal_x(X, team_arr, period, length)
    L = length
    rows = []
    for (a0, a1, ja), (b0, b1, jb) in zip(runs, runs[1:]):
        te, ts = t[a1], t[b0]
        if ts - te > 8 or period[a1] != period[b0]:
            continue
        ta, tb = team_arr[ja], team_arr[jb]
        seg = ball[a1:b0 + 1]
        sp = np.linalg.norm(np.diff(seg[:, :2], axis=0), axis=1) * hz if len(seg) > 1 else np.array([0.0])
        v = float(np.nanmax(sp)) if np.isfinite(sp).any() else 0.0
        travel = float(np.nanmax(np.linalg.norm(seg[:, :2] - seg[0, :2], axis=1))) if len(seg) > 1 else 0.0
        h = period[a1]
        gx_a = goal[(ta, h)]
        bx, by = ball[a1, 0], ball[a1, 1]
        da = np.hypot(X[a1] - X[a1, ja], Y[a1] - Y[a1, ja])
        opp_a = team_arr != ta
        near_opp = np.nanmin(np.where(opp_a, da, np.inf)) if np.isfinite(da).any() else 99
        db = np.hypot(X[b0] - X[b0, jb], Y[b0] - Y[b0, jb])
        near_opp_b = np.nanmin(np.where(team_arr != tb, db, np.inf)) if np.isfinite(db).any() else 99
        dm = np.hypot(X[b0] - ball[b0, 0], Y[b0] - ball[b0, 1])          # passer's side to the ball where it's won
        mate_a_gain = np.nanmin(np.where(team_arr == ta, dm, np.inf)) if np.isfinite(dm).any() else 99
        vel = np.zeros(2)
        k = min(max(1, int(round(3 * hz / 12.5))), len(seg) - 1)
        if k > 0 and np.isfinite(seg[k, :2]).all() and np.isfinite(seg[0, :2]).all():
            vel = (seg[k, :2] - seg[0, :2]) * hz / k
        to_goal_t, to_goal_y = 99.0, 99.0
        if abs(vel[0]) > 1e-3:
            gx = L / 2 if vel[0] > 0 else -L / 2
            tt = (gx - seg[0, 0]) / vel[0]
            if tt > 0:
                to_goal_t, to_goal_y = tt, abs(seg[0, 1] + vel[1] * tt)
        rows.append({
            "a0": a0, "a1": a1, "b0": b0, "te": te, "ts": ts,
            "pa": pids[ja], "pb": pids[jb], "ta": ta, "tb": tb,
            "same_team": float(ta == tb), "same_player": float(ja == jb), "gap": ts - te,
            "run_a": (a1 - a0 + 1) / hz, "run_b": (b1 - b0 + 1) / hz, "v": v, "travel": travel,
            "zmax": float(np.nanmax(seg[:, 2])) if np.isfinite(seg[:, 2]).any() else 0.0,
            "d_ab_te": float(np.hypot(X[a1, ja] - X[a1, jb], Y[a1, ja] - Y[a1, jb])),
            "d_ab_ts": float(np.hypot(X[b0, ja] - X[b0, jb], Y[b0, ja] - Y[b0, jb])),
            "a_from_own_goal": abs(bx - gx_a) if np.isfinite(bx) else 99.0,
            "b_from_own_goal": abs(ball[b0, 0] - goal[(tb, h)]) if np.isfinite(ball[b0, 0]) else 99.0,
            "abs_y": abs(by) if np.isfinite(by) else 99.0,
            "away_from_own_goal": float(np.sign(vel[0]) == -np.sign(gx_a)) if vel[0] else 0.5,
            "dx_away": float((seg[-1, 0] - seg[0, 0]) * -np.sign(gx_a)) if np.isfinite(seg[[0, -1], 0]).all() else 0.0,
            "near_opp_a": float(near_opp), "near_opp_b": float(near_opp_b), "mate_a_gain": float(min(mate_a_gain, 99)),
            "n_opp_5m_a": float(np.sum(np.where(opp_a, da, np.inf) < 5)),
            "n_mate_5m_b": float(np.sum(np.where(team_arr == tb, db, np.inf) < 5)) - 1,
            "to_goal_t": float(min(to_goal_t, 99)), "to_goal_y": float(min(to_goal_y, 99)),
            "dead_in_gap": float((~alive[a1:b0 + 1]).any()),
            "ball_seen": float(np.isfinite(seg[:, 0]).mean()),
        })
    return pd.DataFrame(rows)


# FROZEN 2026-12-21. The "dfl" rules below are final for this project: no further
# tuning. Both thresholds sets were learned from DFL's labels on the same seven
# matches they are evaluated on (leave-one-match-out results in the README).


def dfl_tackle(r) -> bool:
    """DFL's tackle won (ground duel won by the player without the ball, not a foul),
    learned from its labels on the seven open matches (analysis/tackle_rule.py):
    the loser had the ball 0.4 s or more, the winner takes it within 1.0 s, the two
    were within 3.5 m, and the ball moved at 8 m/s or less (contested, not passed)."""
    return r.gap <= 1.0 and r.run_a >= 0.4 and r.d_ab_te <= 3.5 and r.v <= 8


def dfl_interception(r) -> bool:
    """DFL's InterceptedBall, learned from its labels on the seven open matches
    (analysis/interception_rule.py; thresholds stable leave-one-match-out): a low pass
    of 12 m or more, in flight 0.8 s or more, won with one of the passer's teammates
    (the intended receiver) within 6 m."""
    return (r.travel >= 12 and r.gap >= 0.8 and r.mate_a_gain <= 6 and r.zmax <= 1.0
            and r.v >= 10 and r.run_a >= 0.16)


def rules(tr: pd.DataFrame, version: str = "v2", sd: float = 0.0, hz: float = 12.5,
          length: float = LENGTH) -> pd.DataFrame:
    """Events from transitions. version "v1", "v2" (Opta-aligned; "aligned" is accepted too) or
    "dfl" (v2 with interceptions aligned to DFL's InterceptedBall)."""
    L = length
    out = []
    for r in tr.itertuples():
        rel = {"t": r.te, "i": r.a1, "player": r.pa, "team": r.ta}
        gain = {"t": r.ts, "i": r.b0, "player": r.pb, "team": r.tb}
        if r.v > 12 and r.to_goal_t < 2 and r.to_goal_y < 4:
            out.append({**rel, "type": "shots"})
            if r.tb != r.ta and r.b_from_own_goal > 1 and (version == "v1" or r.gap <= 1.0):
                out.append({**gain, "type": "blocks"})
            continue
        if r.same_team:
            if not r.same_player:
                out.append({**rel, "type": "passes"})
            continue
        if version == "v1":
            if r.v > 12 and r.travel > 20 and r.a_from_own_goal < L / 3:
                out.append({**rel, "type": "clearances"})
                continue
            if r.gap <= 1.5 and r.d_ab_te <= 3.0 + 1.5 * sd / np.sqrt(hz):
                out.append({**gain, "type": "tackles"})
            elif r.v > 6:
                out.append({**rel, "type": "passes"})
                out.append({**gain, "type": "interceptions"})
            else:
                out.append({**gain, "type": "recoveries"})
        else:       # aligned to the Opta definitions
            if r.a_from_own_goal < 0.4 * L and r.v > 8 and r.dx_away > 10:
                out.append({**rel, "type": "clearances"})
                if r.gap > 1.5:
                    out.append({**gain, "type": "recoveries"})
                continue
            if version == "dfl":
                if dfl_tackle(r):
                    out.append({**gain, "type": "tackles"})
                    continue
                # DFL's InterceptedBall, learned from its labels on the seven open matches
                # (analysis/interception_rule.py, thresholds stable leave-one-match-out):
                # a low pass of 12 m or more, in flight 0.8 s or more, won with one of the
                # passer's teammates (the intended receiver) within 6 m. Any other gain of
                # an opponent's ball is a recovery.
                if r.v > 6 and r.run_a >= 0.16:
                    out.append({**rel, "type": "passes"})
                if dfl_interception(r):
                    out.append({**gain, "type": "interceptions"})
                else:
                    out.append({**gain, "type": "recoveries"})
            elif r.gap <= 1.0 and r.run_a >= 0.24 and r.d_ab_te <= 2.5 + 1.5 * sd / np.sqrt(hz):
                out.append({**gain, "type": "tackles"})
            elif r.v > 6 and r.run_a >= 0.16:
                out.append({**rel, "type": "passes"})
                out.append({**gain, "type": "interceptions"})
            else:
                out.append({**gain, "type": "recoveries"})
    return pd.DataFrame(out, columns=["t", "i", "player", "team", "type"])   # i: frame index
