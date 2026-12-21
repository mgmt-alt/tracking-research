"""Step 6: gather everything into docs/data.js for the static page.

    python pipeline/site.py J03WMX
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trk import derived as D  # noqa: E402

DEF = ["tackles", "interceptions", "recoveries", "clearances", "blocks"]


def r(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return round(float(np.corrcoef(a, b)[0, 1]), 2) if a.std() > 0 and b.std() > 0 else None


def main(match: str) -> None:
    w = Path("data/work") / match
    cmp_ = pd.read_parquet(w / "compare.parquet")
    phys = pd.read_parquet(w / "physical.parquet")
    vo = pd.read_parquet(w / "vaep_official.parquet")
    vd = pd.read_parquet(w / "vaep_derived.parquet")
    em = json.loads((w / "event_match.json").read_text(encoding="utf-8"))
    goals = json.loads((w / "goals.json").read_text(encoding="utf-8"))
    space = json.loads((w / "space.json").read_text(encoding="utf-8"))
    d = D.run(match)
    a = d["arrays"]
    home = space["home"]
    teams = [home, next(t for t in set(a["team"].values()) if t != home)]

    played = cmp_[(cmp_["mins_official"] > 0) | (cmp_["mins_derived"] > 0)].copy()
    vsum_o = vo.groupby("player_id")["vaep_value"].sum()
    vsum_d = vd.groupby("player_id")["vaep_value"].sum()
    played["vaep_official"] = played["id"].map(vsum_o).fillna(0.0)
    played["vaep_derived"] = played["id"].map(vsum_d).fillna(0.0)
    played = played.merge(phys, on="id", how="left")

    # pass network: derived passes (tracking only), starting XI, team attacking +x
    tr = d["transitions"]
    passes = tr[(tr["same_team"] == 1) & (tr["same_player"] == 0)]
    starters = {p["id"] for p in a["players"] if p["starter"]}
    networks = {}
    for team in teams:
        cols = [i for i, p in enumerate(a["pids"]) if a["team"][p] == team and p in starters]
        att = {h: D.attack_direction(a)[(team, h)] for h in (1, 2)}
        sgn = np.array([att[int(h)] for h in a["period"]])
        nodes = []
        for i in cols:
            p = a["pids"][i]
            x, y = a["X"][:, i] * sgn, a["Y"][:, i] * sgn
            n_pass = int(((passes["pa"] == p)).sum())
            meta = next(q for q in a["players"] if q["id"] == p)
            nodes.append({"id": p, "x": round(float(np.nanmean(x)), 1), "y": round(float(np.nanmean(y)), 1),
                          "n": n_pass, "number": meta["number"], "name": meta["name"]})
        ids = {n["id"] for n in nodes}
        pair = passes[passes["pa"].isin(ids) & passes["pb"].isin(ids)].groupby(["pa", "pb"]).size()
        und = {}
        for (p, q), c in pair.items():
            k = tuple(sorted((p, q)))
            und[k] = und.get(k, 0) + int(c)
        edges = [{"a": k[0], "b": k[1], "n": v} for k, v in und.items() if v >= 4]
        networks[team] = {"nodes": nodes, "edges": edges}


    # defence findings
    defence = []
    for s in DEF + ["passes", "shots"]:
        o, dv = played[f"{s}_official"], played[f"{s}_derived"]
        m = em["stats"][s]
        defence.append({"stat": s, "official": int(o.sum()), "derived": int(dv.sum()), "r": r(o, dv),
                        "match": {k: {"precision": v["precision"], "recall": v["recall"]} for k, v in m.items()},
                        "points": [{"name": x.name, "team": x.team, "o": int(getattr(x, f"{s}_official")),
                                    "d": int(getattr(x, f"{s}_derived"))} for x in played.itertuples()]})
    cbi_o = played[["clearances_official", "blocks_official", "interceptions_official"]].sum(axis=1)
    cbi_d = played[["clearances_derived", "blocks_derived", "interceptions_derived"]].sum(axis=1)

    fp_o, fp_d = played["fp_total_official"].fillna(0), played["fp_total_derived"].fillna(0)
    fantasy = {"exact": int((fp_o == fp_d).sum()), "n": int(len(played)), "mae": round(float((fp_o - fp_d).abs().mean()), 2),
               "r": r(fp_o, fp_d), "defcon_official": int((played["fp_defcon_official"] > 0).sum()),
               "defcon_derived": int((played["fp_defcon_derived"] > 0).sum()),
               "without_defcon_exact": int(((fp_o - played["fp_defcon_official"].fillna(0) - played["fp_bonus_official"].fillna(0))
                                            == (fp_d - played["fp_defcon_derived"].fillna(0) - played["fp_bonus_derived"].fillna(0))).sum())}

    mins_close = int(((played["mins_official"] - played["mins_derived"]).abs() <= 1).sum())
    og, dg = goals["official"], goals["derived"]
    tiles = {"goals": [len(dg), len(og)],
             "scorers": [sum(1 for x, y in zip(og, dg) if x["player"] == y["player"]), len(og)],
             "assists": [sum(1 for x, y in zip(og, dg) if x.get("assist") and x.get("assist") == y.get("assist")),
                         sum(1 for x in og if x.get("assist"))],
             "minutes": [mins_close, int(len(played))],
             "passes_r": r(played["passes_official"], played["passes_derived"]),
             "cbi_r": r(cbi_o, cbi_d), "vaep_r": r(played["vaep_official"], played["vaep_derived"]),
             "offsets": goals["offsets"]}

    cards = []
    for x in played.sort_values(["team", "mins_official"], ascending=[True, False]).itertuples():
        g = lambda k: getattr(x, k) if pd.notna(getattr(x, k, np.nan)) else 0
        cards.append({"id": x.id, "name": x.name, "number": x.number, "team": x.team, "pos": x.pos,
                      "mins": [int(x.mins_official), int(x.mins_derived)],
                      "km": round(float(g("distance")) / 1000, 2), "hsr": int(round(g("hsr"))), "sprints": int(g("sprints")),
                      "top": round(float(g("top_speed")), 1),
                      "vaep": [round(float(x.vaep_official), 2), round(float(x.vaep_derived), 2)],
                      "fp": [int(g("fp_total_official")), int(g("fp_total_derived"))],
                      "fp_parts": {k: [int(g(f"fp_{k}_official")), int(g(f"fp_{k}_derived"))]
                                   for k in ("minutes", "goals", "assists", "clean_sheet", "saves", "conceded", "defcon", "cards", "bonus")},
                      "stats": {s: [int(getattr(x, f"{s}_official")), int(getattr(x, f"{s}_derived"))] for s in DEF + ["passes", "shots", "saves"]},
                      "goals": [int(x.goals_official), int(x.goals_derived)], "assists": [int(x.assists_official), int(x.assists_derived)]})

    names = {p["id"]: p["name"] for p in a["players"]}
    data = {"match": {"id": match, "home": home, "away": teams[1], "date": "2023-05-27", "competition": "Bundesliga 2022/23, matchday 34",
                      "score": [sum(1 for g in og if g["team"] == home), sum(1 for g in og if g["team"] == teams[1])]},
            "tiles": tiles, "fantasy": fantasy, "cards": cards, "networks": networks, "defence": defence,
            "goals": [{"scorer": names.get(g["player"]), "assist": names.get(g.get("assist")), "team": g["team"], "penalty": bool(g.get("penalty")),
                       "period": g["period"], "t": g["t"]} for g in og],
            "space": {**{k: space[k] for k in ("grid", "mean_pc", "share_per_minute", "home")},
                      "press_blocks": [b for b in space["press_blocks"] if b.get("n", 99) >= 20]},
            "moments": [{"scorer": m["scorer"], "assist": m["assist"], "penalty": any(g.get("penalty") and g["player"] == m["goal"]["player"] for g in og), "period": m["period"], "clock": m["clock"],
                         "team": m["goal"]["team"],
                         "frames": [{"t": f["t"], "ball": f["ball"], "players": f["players"],
                                     "pc": [int(round(v * 99)) for v in f["pc"]]} for f in m["frames"]]}
                        for m in space["moments"]]}
    out = Path("docs")
    out.mkdir(exist_ok=True)
    (out / "data.js").write_text("window.DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
                                 encoding="utf-8")
    print(json.dumps({"tiles": tiles, "fantasy": fantasy}, indent=1, default=str))
    print(pd.DataFrame([{k: v for k, v in x.items() if k in ("stat", "official", "derived", "r")} for x in defence]).to_string(index=False))
    print(f"docs/data.js {(out / 'data.js').stat().st_size // 1024} KB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "J03WMX")
