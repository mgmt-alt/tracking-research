"""Choose the tackle thresholds leave-one-match-out, as for interceptions: for each
match, pick the thresholds with the best F1 against DFL's tackles (ground duel won
by the player without the ball, not a foul) on the other six, then score that match.
A gain is labelled a tackle when the gaining player has an official tackle within 2 s.
Clearances are decided first by the rules, so they're excluded here."""
import itertools

import numpy as np
import pandas as pd

L = 105.0
g = pd.read_parquet("data/work/gains.parquet")
g = g[~((g["a_from_own_goal"] < 0.4 * L) & (g["v"] > 8) & (g["dx_away"] > 10))].reset_index(drop=True)
lab = []
for m, gm in g.groupby("match", sort=False):
    off = pd.read_parquet(f"data/work/{m}/official_stats.parquet")
    off = off[off["type"] == "tackles"]
    for r in gm.itertuples():
        o = off[(off["player"] == r.pb) & (off["period"] == r.period) & ((off["t"] - r.ts).abs() <= 2.0)]
        lab.append((r.Index, len(o) > 0))
y = pd.Series(dict(lab)).sort_index().to_numpy()
GRID = {"gap": [0.3, 0.5, 0.75, 1.0, 1.5], "run_a": [0.0, 0.16, 0.24, 0.4, 0.6], "d_ab_te": [1.0, 1.5, 2.0, 2.5, 3.5],
        "run_b": [0.0, 0.16, 0.32], "v": [4, 6, 8, 99]}
CUR = {"gap": 1.0, "run_a": 0.24, "d_ab_te": 2.5, "run_b": 0.0, "v": 99}


def pred(df, p):
    return ((df["gap"] <= p["gap"]) & (df["run_a"] >= p["run_a"]) & (df["d_ab_te"] <= p["d_ab_te"])
            & (df["run_b"] >= p["run_b"]) & (df["v"] <= p["v"])).to_numpy()


def f1(yt, yp):
    return 2 * (yt & yp).sum() / max(yt.sum() + yp.sum(), 1)


combos = [dict(zip(GRID, c)) for c in itertools.product(*GRID.values())]
res = []
for m in g["match"].unique():
    tr, te = (g["match"] != m).to_numpy(), (g["match"] == m).to_numpy()
    best = max(combos, key=lambda p: f1(y[tr], pred(g[tr], p)))
    yp, yc = pred(g[te], best), pred(g[te], CUR)
    res.append({"match": m, "labelled": int(y[te].sum()), "derived": int(yp.sum()), "tp": int((y[te] & yp).sum()),
                "current_derived": int(yc.sum()), "current_tp": int((y[te] & yc).sum()), **best})
r = pd.DataFrame(res)
print(r.to_string(index=False))
print(f"out of match: new {r.derived.sum()} derived, {r.tp.sum()} matched | current {r.current_derived.sum()} derived, "
      f"{r.current_tp.sum()} matched | {r.labelled.sum()} labelled gains")
best = max(combos, key=lambda p: f1(y, pred(g, p)))
print("chosen on all seven:", best, "derived", int(pred(g, best).sum()), "tp", int((y & pred(g, best)).sum()))
