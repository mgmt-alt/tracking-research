"""Fantasy points per player for one match, FPL 2026/27 style, bonus included.

Minutes 1 (under 60) or 2; goals GK 10, DEF 6, MID 5, FWD 4; assists 3; clean sheet
GK/DEF 4, MID 1 (60+ minutes); GK 1 per 3 saves; GK/DEF -1 per 2 conceded;
defensive contribution +2 at DEF 10 (clearances, blocks, interceptions, tackles) or
MID/FWD 7; yellow -1, red -3, own goal -2; bonus 3/2/1 from a BPS-style score.
"""

from __future__ import annotations

GOAL = {"GK": 10, "DEF": 6, "MID": 5, "FWD": 4}
CLEAN = {"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}
DEFCON = {"DEF": 10, "MID": 7, "FWD": 7}
BPS_GOAL = {"GK": 12, "DEF": 12, "MID": 18, "FWD": 24}
FIELDS = ["mins", "goals", "assists", "conceded", "saves", "pensSaved", "pensMissed", "yc", "rc", "og",
          "tackles", "cbi", "recoveries"]


def bps(l: dict) -> int:
    back = l["pos"] in ("GK", "DEF")
    return ((6 if l["mins"] > 60 else 3) + BPS_GOAL[l["pos"]] * l["goals"] + 9 * l["assists"]
            + (12 if back and l["mins"] >= 60 and l["conceded"] == 0 else 0) + 2 * l["saves"]
            + 15 * l["pensSaved"] - 6 * l["pensMissed"] - (4 * l["conceded"] if back else 0)
            + 2 * l["tackles"] + l["cbi"] // 2 + l["recoveries"] // 3 - 3 * l["yc"] - 9 * l["rc"] - 6 * l["og"])


def breakdown(l: dict) -> dict:
    """Points by component, before bonus."""
    pos = l["pos"]
    c = {"minutes": 0 if l["mins"] == 0 else (2 if l["mins"] >= 60 else 1),
         "goals": l["goals"] * GOAL[pos], "assists": 3 * l["assists"],
         "clean_sheet": CLEAN[pos] if l["mins"] >= 60 and l["conceded"] == 0 else 0,
         "saves": l["saves"] // 3 if pos == "GK" else 0,
         "conceded": -(l["conceded"] // 2) if pos in ("GK", "DEF") else 0,
         "defcon": 2 if pos in DEFCON and l["cbi"] + l["tackles"] >= DEFCON[pos] else 0,
         "cards": -l["yc"] - 3 * l["rc"], "own_goals": -2 * l["og"],
         "penalties": 5 * l["pensSaved"] - 2 * l["pensMissed"]}
    return c


def match_points(lines: list[dict]) -> dict:
    """{player id: {"total", "bonus", "bps", components...}} for everyone with minutes."""
    lines = [l for l in lines if l["mins"] > 0]
    b = {l["id"]: bps(l) for l in lines}
    out = {}
    for l in lines:
        rank = 1 + sum(1 for x in lines if b[x["id"]] > b[l["id"]])
        bonus = 4 - rank if rank <= 3 else 0
        c = breakdown(l)
        out[l["id"]] = {**c, "bonus": bonus, "bps": b[l["id"]], "total": sum(c.values()) + bonus}
    return out
