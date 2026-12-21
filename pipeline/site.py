"""Step 6: gather everything into the static page's data files.

    python pipeline/site.py            # every match with outputs in data/work

Writes docs/data/index.js (match list, pooled results over all matches) and
docs/data/<match>.js per match, which the page loads when that match is picked.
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

DEF = ["tackles", "interceptions", "recoveries", "clearances", "blocks"]
ALL = ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
SHORT = {"1. FC Köln": "Köln", "FC Bayern München": "Bayern", "VfL Bochum 1848": "Bochum",
         "Bayer 04 Leverkusen": "Leverkusen", "Fortuna Düsseldorf": "Düsseldorf", "SSV Jahn Regensburg": "Regensburg",
         "F.C. Hansa Rostock": "Rostock", "1. FC Nürnberg": "Nürnberg", "FC St. Pauli": "St. Pauli",
         "1. FC Kaiserslautern": "Kaiserslautern"}


def match_meta(match: str) -> dict:
    f = glob.glob(f"data/raw/*matchinformation*{match}.xml")[0]
    g = ET.parse(f).getroot().find(".//General").attrib
    comp = f"{g['CompetitionName']} {g['Season'].replace('/20', '/')}, matchday {g['MatchDay']}"
    return {"competition": comp, "date": g["KickoffTime"][:10], "result": g.get("Result")}


def r(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return round(float(np.corrcoef(a, b)[0, 1]), 2) if a.std() > 0 and b.std() > 0 else None


def build(match: str) -> tuple[dict, pd.DataFrame, dict]:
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
    mi = match_meta(match)
    data = {"match": {"id": match, "home": home, "away": teams[1], "date": mi["date"], "competition": mi["competition"],
                      "short": {t: SHORT.get(t, t) for t in teams},
                      "score": [sum(1 for g in og if g["team"] == home), sum(1 for g in og if g["team"] == teams[1])]},
            "tiles": tiles, "fantasy": fantasy, "cards": cards, "networks": networks, "defence": defence,
            "goals": [{"scorer": names.get(g["player"]), "assist": names.get(g.get("assist")), "team": g["team"], "penalty": bool(g.get("penalty")),
                       "period": g["period"], "t": g["t"]} for g in og],
            "space": {**{k: space[k] for k in ("grid", "mean_pc", "share_per_minute", "home")},
                      "press_blocks": [b for b in space["press_blocks"] if b.get("n", 99) >= 20]},
            "moments": [{"scorer": m["scorer"], "assist": m["assist"], "penalty": any(g.get("penalty") and g["player"] == m["goal"]["player"] for g in og), "period": m["period"], "clock": m["clock"],
                         "team": m["goal"]["team"],
                         "frames": [{"t": f["t"], "ball": f["ball"], "players": f["players"],
                                     "pc": [int(round(v * 99)) if v == v else None for v in f["pc"]]} for f in m["frames"]]}
                        for m in space["moments"]]}
    played = played.assign(match=match)
    return data, played, em


def pooled(rows: pd.DataFrame, ems: list[dict], datas: list[dict]) -> dict:
    out = {"defence": []}
    for st in DEF + ["passes", "shots"]:
        tp = sum(e["stats"][st]["2.0"]["tp"] for e in ems)
        pred = sum(e["stats"][st]["2.0"]["pred"] for e in ems)
        ref = sum(e["stats"][st]["2.0"]["ref"] for e in ems)
        out["defence"].append({"stat": st, "official": int(rows[f"{st}_official"].sum()), "derived": int(rows[f"{st}_derived"].sum()),
                               "r": r(rows[f"{st}_official"], rows[f"{st}_derived"]),
                               "precision": round(tp / pred, 3) if pred else None, "recall": round(tp / ref, 3) if ref else None})
    cbi = lambda side: rows[[f"clearances_{side}", "blocks_{side}".format(side=side), f"interceptions_{side}"]].sum(axis=1)
    fo, fd = rows["fp_total_official"].fillna(0), rows["fp_total_derived"].fillna(0)
    t = lambda k, i: sum(d["tiles"][k][i] for d in datas)
    out["tiles"] = {"matches": len(datas), "players": int(len(rows)),
                    "goals": [t("goals", 0), t("goals", 1)], "scorers": [t("scorers", 0), t("scorers", 1)],
                    "assists": [t("assists", 0), t("assists", 1)], "minutes": [t("minutes", 0), t("minutes", 1)],
                    "passes_r": r(rows["passes_official"], rows["passes_derived"]), "cbi_r": r(cbi("official"), cbi("derived")),
                    "vaep_r": r(rows["vaep_official"], rows["vaep_derived"])}
    out["fantasy"] = {"exact": int((fo == fd).sum()), "n": int(len(rows)), "mae": round(float((fo - fd).abs().mean()), 2), "r": r(fo, fd),
                      "defcon_official": int((rows["fp_defcon_official"] > 0).sum()),
                      "defcon_derived": int((rows["fp_defcon_derived"] > 0).sum()),
                      "without_defcon_exact": int(((fo - rows["fp_defcon_official"].fillna(0) - rows["fp_bonus_official"].fillna(0))
                                                   == (fd - rows["fp_defcon_derived"].fillna(0) - rows["fp_bonus_derived"].fillna(0))).sum())}
    T, F = out["tiles"], out["fantasy"]
    dd = {x["stat"]: x for x in out["defence"]}
    out["findings"] = [
        f"<b>Goals, scorers and minutes carry over; assists don't.</b> Tracking finds {T['goals'][0]} of {T['goals'][1]} goals and the right scorer for "
        f"{T['scorers'][0]}; {T['minutes'][0]} of {T['minutes'][1]} players' minutes are within 1. But only {T['assists'][0]} of {T['assists'][1]} assists: "
        f"the rule credits only a teammate whose control comes straight before the scorer's. In 8 of the 9 misses an opponent's brief control run sits between "
        f"the pass and the shot: a real deflection, or a defender passing close enough to the ball for tracking to read it as a touch.",
        f"<b>Passes hold up across all seven matches</b> (per-player r {dd['passes']['r']:.2f}); the defensive counts don't: tackles {dd['tackles']['r']:.2f}, "
        f"recoveries {dd['recoveries']['r']:.2f}, clearances {dd['clearances']['r']:.2f}, interceptions {dd['interceptions']['r']:.2f}. "
        f"Interceptions follow DFL's definition, learned from its labels (a low pass cut out near the intended receiver): {dd['interceptions']['derived']} derived "
        f"against {dd['interceptions']['official']} official, down from 1,909 under the first rule, but only {dd['interceptions']['precision']:.0%} of them match an official one in time and player.",
        f"<b>Fantasy totals: {F['exact']} of {F['n']} exactly right</b> (mean gap {F['mae']} points, r {F['r']:.2f}). The defensive-contribution bonus drives it: "
        f"{F['defcon_derived']} player-matches reach its threshold on derived counts against {F['defcon_official']} on official ones (158 before the interception fix); "
        f"tackles, over-counted {dd['tackles']['derived'] / dd['tackles']['official']:.1f}×, now drive it. Without that bonus and the bonus points, "
        f"{F['without_defcon_exact']} of {F['n']} match. The rest differ on assists (10 player-matches), saves (6) and goals conceded (5, from the one missed goal).",
        f"<b>VAEP partly carries over</b> (per-player r {T['vaep_r']:.2f} pooled; each match's model is trained on the other six). A single model's r moves with its random "
        f"validation split, so each rating here is the mean of five models.",
    ]
    out["matches"] = [{"id": d["match"]["id"], "home": d["match"]["home"], "away": d["match"]["away"], "short": d["match"]["short"],
                       "score": d["match"]["score"], "date": d["match"]["date"], "competition": d["match"]["competition"],
                       "tiles": {k: v for k, v in d["tiles"].items() if k != "offsets"}, "fantasy": d["fantasy"]} for d in datas]
    return out


def main(matches: list[str]) -> None:
    out = Path("docs/data")
    out.mkdir(parents=True, exist_ok=True)
    datas, rows, ems = [], [], []
    for m in matches:
        data, played, em = build(m)
        (out / f"{m}.js").write_text("window.MATCHES = window.MATCHES || {}; window.MATCHES[" + json.dumps(m) + "] = "
                                     + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
        datas.append(data); rows.append(played); ems.append(em)
        print(m, json.dumps({"tiles": data["tiles"], "fantasy": data["fantasy"]}, default=str, ensure_ascii=False))
    P = pooled(pd.concat(rows, ignore_index=True), ems, datas)
    (out / "index.js").write_text("window.INDEX = " + json.dumps(P, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(json.dumps({"tiles": P["tiles"], "fantasy": P["fantasy"]}, indent=1, default=str))
    print(pd.DataFrame(P["defence"]).to_string(index=False))
    print({p.name: p.stat().st_size // 1024 for p in out.glob("*.js")})


if __name__ == "__main__":
    ms = sys.argv[1:] or [m for m in ALL if (Path("data/work") / m / "space.json").exists()]
    main(ms)
