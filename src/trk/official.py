"""Official DFL events, parsed from the raw event XML.

kloppy loads the events too (pipeline/load.py), but its dataframe drops the
qualifiers the defensive definitions need (tackle winner and result, clearance
flag, blocked-shot team, assist). So the official side is read here, with the
definitions reused from the author's DFL rules test (Opta-aligned):

  tackles        ground TacklingGame won by the player without the ball, not "fouled"
  interceptions  BallClaiming InterceptedBall
  recoveries     BallClaiming BallClaimed, plus a loose ball won within 4 s of an
                 opponent's misplaced pass or clearance
  clearances     OtherBallAction DefensiveClearance
  blocks         BlockedShot by an opponent of the shooter

Times are seconds from the start of the period (the KickOff event of each half).
Coordinates are metres from the centre spot, as in the tracking.
"""

from __future__ import annotations

import glob
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
SECTIONS = {"firstHalf": 1, "secondHalf": 2}


def _ts(s: str) -> float:
    return datetime.fromisoformat(s).timestamp()


def raw_events(match: str) -> tuple[list, dict]:
    root = ET.parse(glob.glob(str(RAW / f"*events_raw*{match}.xml"))[0]).getroot()
    evs = sorted(root.iter("Event"), key=lambda e: e.attrib["EventTime"])
    starts, ends = {}, {}
    for e in evs:
        for ch in e:
            if ch.tag == "KickOff" and ch.attrib.get("GameSection") in SECTIONS:
                starts.setdefault(SECTIONS[ch.attrib["GameSection"]], _ts(e.attrib["EventTime"]))
            if ch.tag == "FinalWhistle" and ch.attrib.get("GameSection") in SECTIONS:
                ends[SECTIONS[ch.attrib["GameSection"]]] = _ts(e.attrib["EventTime"])
    return evs, {"start": starts, "end": ends}


def _when(e, clock):
    t = _ts(e.attrib["EventTime"])
    period = 2 if 2 in clock["start"] and t >= clock["start"][2] - 1 else 1
    return period, t - clock["start"][period]


def _xy(e):
    try:
        return float(e.attrib["X-Position"]) - 52.5, float(e.attrib["Y-Position"]) - 34.0
    except KeyError:
        return float("nan"), float("nan")


def parse(match: str) -> dict:
    """Returns stats (per-event Opta-aligned rows), spadl (SPADL-like actions with
    names), goals, cards, subs and the period lengths."""
    evs, clock = raw_events(match)
    stats, spadl, goals, cards, subs, seq = [], [], [], [], [], []
    for e in evs:
        period, t = _when(e, clock)
        x, y = _xy(e)
        for ch in e:
            tag, a = ch.tag, ch.attrib
            setp = {"ThrowIn": "throw_in", "GoalKick": "goalkick", "FreeKick": "freekick", "CornerKick": "corner",
                    "KickOff": "pass"}.get(tag)
            plays = [ch] if tag == "Play" else [g for g in ch if g.tag == "Play"]
            for p in plays:
                pa = p.attrib
                ok = pa.get("Evaluation") in ("successfullyCompleted", "successful")
                cross = any(g.tag == "Cross" for g in p)
                kind = "cross" if cross else "pass"
                if setp == "throw_in":
                    kind = "throw_in"
                elif setp == "goalkick":
                    kind = "goalkick"
                elif setp == "freekick":
                    kind = "freekick_crossed" if cross or pa.get("Height") == "high" else "freekick_short"
                elif setp == "corner":
                    kind = "corner_crossed" if pa.get("Height") == "high" or cross else "corner_short"
                stats.append({"t": t, "period": period, "type": "passes", "player": pa.get("Player"), "team": pa.get("Team")})
                spadl.append({"t": t, "period": period, "player": pa.get("Player"), "team": pa.get("Team"), "x": x, "y": y,
                              "type_name": kind, "result_name": "success" if ok else "fail", "bodypart_name": "foot",
                              "recipient": pa.get("Recipient")})
                seq.append((t, period, "play", pa.get("Player"), pa.get("Team"), not ok))
            if tag == "TacklingGame":
                if a.get("Type") == "ground" and a.get("WinnerRole") == "withoutBallControl" and a.get("WinnerResult") != "fouled":
                    stats.append({"t": t, "period": period, "type": "tackles", "player": a.get("Winner"), "team": a.get("WinnerTeam")})
                if a.get("WinnerRole") == "withoutBallControl":
                    spadl.append({"t": t, "period": period, "player": a.get("Winner"), "team": a.get("WinnerTeam"), "x": x, "y": y,
                                  "type_name": "tackle", "result_name": "success", "bodypart_name": "foot"})
                seq.append((t, period, "duel", None, None, False))
            if tag == "BallClaiming":
                kind = "interceptions" if a.get("Type") == "InterceptedBall" else "recoveries"
                stats.append({"t": t, "period": period, "type": kind, "player": a.get("Player"), "team": a.get("Team")})
                if kind == "interceptions":
                    spadl.append({"t": t, "period": period, "player": a.get("Player"), "team": a.get("Team"), "x": x, "y": y,
                                  "type_name": "interception", "result_name": "success", "bodypart_name": "foot"})
                seq.append((t, period, "claim", a.get("Player"), a.get("Team"), False))
            if tag == "OtherBallAction":
                clr = a.get("DefensiveClearance") == "true"
                if clr:
                    stats.append({"t": t, "period": period, "type": "clearances", "player": a.get("Player"), "team": a.get("Team")})
                    spadl.append({"t": t, "period": period, "player": a.get("Player"), "team": a.get("Team"), "x": x, "y": y,
                                  "type_name": "clearance", "result_name": "success", "bodypart_name": "foot"})
                seq.append((t, period, "clear" if clr else "other", a.get("Player"), a.get("Team"), clr))
            shots = [ch] if tag == "ShotAtGoal" else [g for g in ch if g.tag == "ShotAtGoal"]
            for s in shots:
                sa = s.attrib
                goal = any(g.tag == "SuccessfulShot" for g in s)
                kind = {"Penalty": "shot_penalty", "FreeKick": "shot_freekick"}.get(tag, "shot")
                stats.append({"t": t, "period": period, "type": "shots", "player": sa.get("Player"), "team": sa.get("Team")})
                spadl.append({"t": t, "period": period, "player": sa.get("Player"), "team": sa.get("Team"), "x": x, "y": y,
                              "type_name": kind, "result_name": "success" if goal else "fail",
                              "bodypart_name": "head" if sa.get("TypeOfShot") == "head" else "foot"})
                seq.append((t, period, "shot", sa.get("Player"), sa.get("Team"), False))
                if goal:
                    goals.append({"t": t, "period": period, "player": sa.get("Player"), "team": sa.get("Team"),
                                  "assist": sa.get("AssistShotAtGoal") if sa.get("AssistTypeShotAtGoal") else None,
                                  "penalty": tag == "Penalty", "own_goal": False})
                for g in s:
                    if g.tag == "BlockedShot" and g.attrib.get("BlockedByOwnTeam") != "true":
                        stats.append({"t": t, "period": period, "type": "blocks", "player": g.attrib.get("Player"), "team": None})
                    if g.tag == "SavedShot":
                        gk = g.attrib.get("GoalKeeper") or g.attrib.get("Player")
                        stats.append({"t": t, "period": period, "type": "saves", "player": gk, "team": None})
                        spadl.append({"t": t + 0.3, "period": period, "player": gk, "team": None, "x": x, "y": y,
                                      "type_name": "keeper_save", "result_name": "success", "bodypart_name": "other"})
            if tag == "Foul":
                spadl.append({"t": t, "period": period, "player": a.get("Fouler"), "team": a.get("TeamFouler"), "x": x, "y": y,
                              "type_name": "foul", "result_name": "fail", "bodypart_name": "foot"})
            if tag == "Caution":
                cards.append({"t": t, "period": period, "player": a.get("Player"), "team": a.get("Team"),
                              "card": a.get("CardColor") or a.get("CardRating")})
            if tag == "SendingOff":
                cards.append({"t": t, "period": period, "player": a.get("Player"), "team": a.get("Team"), "card": "red"})
            if tag == "Substitution":
                subs.append({"t": t, "period": period, "team": a.get("Team"), "on": a.get("PlayerIn"), "off": a.get("PlayerOut")})
    # loose balls won after an opponent's misplaced pass or clearance
    seq.sort(key=lambda r: (r[1], r[0]))
    for (t0, h0, k0, p0, tm0, loose), (t1, h1, k1, p1, tm1, _) in zip(seq, seq[1:]):
        if loose and h0 == h1 and k1 in ("play", "other", "shot", "clear") and tm0 and tm1 and tm1 != tm0 and t1 - t0 <= 4:
            stats.append({"t": t1, "period": h1, "type": "recoveries", "player": p1, "team": tm1})
    lengths = {h: clock["end"][h] - clock["start"][h] for h in clock["start"] if h in clock["end"]}
    # Half-time substitutions (and cards) are logged in the interval, before the
    # second-half kick-off, so the period clock puts them late in the first half
    # (e.g. 61'): move them to the start of the second half.
    for rows in (subs, cards):
        for r in rows:
            if r["period"] == 1 and r["t"] > lengths.get(1, float("inf")):
                r["period"], r["t"] = 2, 0.0
    sp = pd.DataFrame(spadl).sort_values(["period", "t"]).reset_index(drop=True)
    return {"stats": pd.DataFrame(stats), "spadl": sp, "goals": pd.DataFrame(goals), "cards": pd.DataFrame(cards),
            "subs": pd.DataFrame(subs), "lengths": lengths}


def sent_off(cards: pd.DataFrame | None) -> list[dict]:
    """Red cards (straight or second yellow) as {player, period, t}."""
    if cards is None or not len(cards):
        return []
    red = cards["card"].astype(str).str.lower().str.contains("red|yellowred|second")
    return cards[red][["player", "period", "t"]].to_dict("records")


def minutes(players: list[dict], subs: pd.DataFrame, lengths: dict, cards: pd.DataFrame | None = None) -> dict:
    """Minutes per player from the starting XI, substitutions and sendings-off
    (as FPL counts them: a player sent off stops accruing minutes)."""
    on, off = {}, {}
    full = sum(lengths.values())
    offset = {1: 0.0, 2: lengths.get(1, 0.0)}
    for r in subs.itertuples():
        on[r.on] = offset[r.period] + r.t
        off[r.off] = offset[r.period] + r.t
    for r in sent_off(cards):
        off[r["player"]] = min(off.get(r["player"], full), offset[r["period"]] + r["t"])
    out = {}
    for p in players:
        start = 0.0 if p["starter"] else on.get(p["id"])
        if start is None:
            continue
        out[p["id"]] = round((off.get(p["id"], full) - start) / 60)
    return out
