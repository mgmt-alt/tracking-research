"""Step 2: derive events from tracking, parse the official events, and compare.

    python pipeline/derive.py J03WMX

Writes data/work/<match>/:
  derived_events.parquet, official_stats.parquet   one row per event (period-relative time)
  goals.json                                       official and derived goals
  compare.parquet                                  per player: official and derived counts,
                                                   minutes, fantasy points and components
  event_match.json                                 event-level precision/recall at 1-3 s
  spadl_derived.parquet                            derived SPADL actions (for VAEP)
and data/work/spadl/<match>_official.parquet for every match with an event file
(the VAEP training set).
"""

from __future__ import annotations

import glob
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trk import derived as D  # noqa: E402
from trk import official as O  # noqa: E402
from trk import scoring  # noqa: E402

DEF = ["tackles", "interceptions", "recoveries", "clearances", "blocks"]
STATS = DEF + ["passes", "shots", "saves"]
ALL_MATCHES = ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
GAME_ID = {m: i + 1 for i, m in enumerate(ALL_MATCHES)}


def team_names(match: str) -> dict:
    root = ET.parse(glob.glob(f"data/raw/*matchinformation*{match}.xml")[0]).getroot()
    return {t.attrib["TeamId"]: t.attrib["TeamName"] for t in root.iter("Team")}


def player_teams(match: str) -> dict:
    root = ET.parse(glob.glob(f"data/raw/*matchinformation*{match}.xml")[0]).getroot()
    names = team_names(match)
    return {p.attrib["PersonId"]: names[t.attrib["TeamId"]] for t in root.iter("Team") for p in t.iter("Player")}


def attack_from_events(match: str, off: dict) -> dict:
    """(team, period) -> +1 if attacking towards +x, from where each team's goal kicks
    and clearances are taken (near its own goal). For matches without tracking here."""
    names = team_names(match)
    pt = player_teams(match)
    evs, clock = O.raw_events(match)
    xs: dict = {}
    for e in evs:
        for ch in e:
            if ch.tag in ("GoalKick",) or (ch.tag == "OtherBallAction" and ch.attrib.get("DefensiveClearance") == "true"):
                team = names.get(ch.attrib.get("Team")) or pt.get(ch.attrib.get("Player"))
                period, _ = O._when(e, clock)
                x, _y = O._xy(e)
                if team and np.isfinite(x):
                    xs.setdefault((team, period), []).append(x)
    return {k: float(-np.sign(np.median(v))) for k, v in xs.items()}


def sync_offsets(official: pd.DataFrame, tr: pd.DataFrame) -> dict:
    """Per period: median gap between each official pass and the nearest tracking
    release by the same player (tracking minus events)."""
    out = {}
    for h in (1, 2):
        o = official[(official["type"] == "passes") & (official["period"] == h)]
        trh = tr[tr["period"] == h]
        d = []
        for e in o.itertuples():
            x = trh.loc[trh["pa"] == e.player, "te"].to_numpy() - e.t
            if len(x) and np.abs(x).min() < 4:
                d.append(x[np.argmin(np.abs(x))])
        out[h] = float(np.median(d)) if d else 0.0
    return out


def event_match(pred: pd.DataFrame, ref: pd.DataFrame, typ: str, tol: float) -> dict:
    """Greedy one-to-one matching of same-player events within tol seconds."""
    p = pred[pred["type"] == typ]
    r = ref[ref["type"] == typ]
    used, tp = set(), 0
    for e in p.itertuples():
        c = r[(r["player"] == e.player) & (r["period"] == e.period) & ((r["t"] - e.t).abs() <= tol)]
        c = c[~c.index.isin(used)]
        if len(c):
            used.add((c["t"] - e.t).abs().idxmin())
            tp += 1
    return {"pred": len(p), "ref": len(r), "tp": tp,
            "precision": round(tp / len(p), 3) if len(p) else None, "recall": round(tp / len(r), 3) if len(r) else None}


def on_pitch_official(players, subs, lengths, period, t) -> set:
    off = {1: 0.0, 2: lengths.get(1, 0.0)}
    now = off[period] + t
    on = {p["id"]: 0.0 for p in players if p["starter"]}
    gone = {}
    for r in subs.itertuples():
        on[r.on] = off[r.period] + r.t
        gone[r.off] = off[r.period] + r.t
    return {p for p, s in on.items() if s <= now < gone.get(p, 1e9)}


def lines(ids, pos, mins, counts, goals, saves, cards, on_at_goal, team_of) -> list[dict]:
    out = []
    for p in ids:
        g = goals[(goals["player"] == p) & ~goals["own_goal"]] if len(goals) else goals
        og = goals[(goals["player"] == p) & goals["own_goal"]] if len(goals) else goals
        conceded = 0
        for k, gl in enumerate(goals.itertuples() if len(goals) else []):
            scoring_team = gl.team if not gl.own_goal else next(t for t in set(team_of.values()) if t != gl.team)
            if p in on_at_goal[k] and team_of[p] != scoring_team:
                conceded += 1
        c = lambda s: int(counts.get((p, s), 0))
        out.append({"id": p, "pos": pos.get(p, "MID"), "mins": int(mins.get(p, 0)), "goals": len(g),
                    "assists": int((goals["assist"] == p).sum()) if len(goals) else 0, "conceded": conceded,
                    "saves": int((saves["player"] == p).sum()) if len(saves) else 0, "pensSaved": 0, "pensMissed": 0,
                    "yc": int(((cards["player"] == p) & (cards["card"] == "yellow")).sum()) if len(cards) else 0,
                    "rc": int(((cards["player"] == p) & (cards["card"] == "red")).sum()) if len(cards) else 0,
                    "og": len(og), "tackles": c("tackles"),
                    "cbi": c("clearances") + c("blocks") + c("interceptions"), "recoveries": c("recoveries")})
    return out


def main(match: str) -> None:
    out = Path("data/work") / match
    names = team_names(match)
    pt = player_teams(match)
    off_ = O.parse(match)
    d = D.run(match)
    a = d["arrays"]
    players = a["players"]
    pos = d["positions"]

    ostats = off_["stats"].copy()
    ostats["team"] = ostats["player"].map(pt)
    offsets = sync_offsets(ostats, d["transitions"])
    ostats["t"] = ostats["t"] + ostats["period"].map(offsets)
    dev = d["events"].copy()
    dev.to_parquet(out / "derived_events.parquet")
    ostats.to_parquet(out / "official_stats.parquet")

    # goals: official (synced) and derived
    og = off_["goals"].copy()
    og["team"] = og["player"].map(pt)
    og["t"] = og["t"] + og["period"].map(offsets)
    dg = d["goals"]
    goals = {"official": og.to_dict("records"), "derived": dg.to_dict("records"), "offsets": offsets}
    (out / "goals.json").write_text(json.dumps(goals, default=str, indent=1), encoding="utf-8")

    # event-level matching
    em = {s: {str(tol): event_match(dev, ostats, s, tol) for tol in (1.0, 2.0, 3.0)} for s in DEF + ["passes", "shots"]}
    (out / "event_match.json").write_text(json.dumps({"offsets": offsets, "stats": em}, indent=1), encoding="utf-8")

    # per-player counts, minutes, fantasy points
    team_of = {p["id"]: p["team"] for p in players}
    omins = O.minutes(players, off_["subs"], off_["lengths"])
    dmins = d["minutes"]
    ids = sorted(set(omins) | {p for p, m in dmins.items() if m > 0})
    ocount = ostats.groupby(["player", "type"]).size().to_dict()
    dcount = dev.groupby(["player", "type"]).size().to_dict()
    dsaves = d["saves"]
    for k, v in dsaves.groupby("player").size().items():
        dcount[(k, "saves")] = v
    osaves = ostats[ostats["type"] == "saves"][["player"]]
    cards = off_["cards"]
    on_o = [on_pitch_official(players, off_["subs"], off_["lengths"], g["period"], g["t"]) for g in og.to_dict("records")]
    on_d = [{p for i, p in enumerate(a["pids"]) if np.isfinite(a["X"][g.frame_i, i])} for g in dg.itertuples()]
    ol = lines(ids, pos, omins, ocount, og, osaves, cards, on_o, team_of)
    dl = lines(ids, pos, dmins, dcount, dg, dsaves, cards, on_d, team_of)      # cards: official on both sides
    opts, dpts = scoring.match_points(ol), scoring.match_points(dl)
    rows = []
    name = {p["id"]: p["name"] for p in players}
    num = {p["id"]: p["number"] for p in players}
    for lo, ld in zip(ol, dl):
        p = lo["id"]
        r = {"id": p, "name": name.get(p), "number": num.get(p), "team": team_of.get(p), "pos": lo["pos"],
             "mins_official": lo["mins"], "mins_derived": ld["mins"]}
        for s in STATS:
            r[f"{s}_official"] = int(ocount.get((p, s), 0)) if s != "saves" else lo["saves"]
            r[f"{s}_derived"] = int(dcount.get((p, s), 0))
        for f in ("goals", "assists", "conceded", "yc", "og"):
            r[f"{f}_official"], r[f"{f}_derived"] = lo[f], ld[f]
        for side, pts in (("official", opts), ("derived", dpts)):
            for k, v in (pts.get(p) or {}).items():
                r[f"fp_{k}_{side}"] = v
        rows.append(r)
    cmp_ = pd.DataFrame(rows)
    cmp_.to_parquet(out / "compare.parquet")

    # SPADL: derived for this match, official for every match (VAEP training)
    D.spadl(d, GAME_ID[match]).to_parquet(out / "spadl_derived.parquet")
    sp_dir = Path("data/work/spadl")
    sp_dir.mkdir(parents=True, exist_ok=True)
    for m in ALL_MATCHES:
        if not glob.glob(f"data/raw/*events_raw*{m}.xml"):
            continue
        om = O.parse(m)
        sp = om["spadl"].copy()
        ptm = player_teams(m)
        sp["team"] = sp["player"].map(ptm)
        att = d["attack"] if m == match else attack_from_events(m, off_)
        att = {(str(k[0]), int(k[1])): v for k, v in att.items()}
        osp = D.official_spadl(sp, att, {}, GAME_ID[m], offsets if m == match else None)
        osp.to_parquet(sp_dir / f"{m}_official.parquet")
        if m == match:
            osp.to_parquet(out / "spadl_official.parquet")
    print(json.dumps({"offsets": offsets, "goals_official": len(og), "goals_derived": len(dg),
                      "players": len(cmp_)}, indent=1))
    show = cmp_[["name", "pos", "mins_official", "mins_derived", "fp_total_official", "fp_total_derived"]]
    print(show.sort_values("fp_total_official", ascending=False).head(12).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "J03WMX")
