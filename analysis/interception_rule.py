"""Choose the interception thresholds leave-one-match-out: for each match, pick the
thresholds with the best F1 against DFL's InterceptedBall on the other six, then
score that match with them. Prints per-match and pooled results and the
thresholds chosen on all seven."""
import itertools

import numpy as np
import pandas as pd

g = pd.read_parquet("data/work/gains.parquet")
y = (g["official"] == "interceptions").to_numpy()
GRID = {"travel": [5, 8, 10, 12, 15], "gap": [0.3, 0.5, 0.8, 1.0], "mate_d": [2, 3, 4, 6, 99], "zmax": [1.0, 1.5, 2.0, 99], "v": [6, 8, 10]}


def pred(df, p):
    return ((df["travel"] >= p["travel"]) & (df["gap"] >= p["gap"]) & (df["mate_d_gain"] <= p["mate_d"])
            & (df["zmax"] <= p["zmax"]) & (df["v"] >= p["v"]) & (df["run_a"] >= 0.16)).to_numpy()


def f1(yt, yp):
    tp = (yt & yp).sum()
    return 2 * tp / max(yt.sum() + yp.sum(), 1)


combos = [dict(zip(GRID, c)) for c in itertools.product(*GRID.values())]
res = []
for m in sorted(g["match"].unique()):
    tr, te = g["match"] != m, g["match"] == m
    best = max(combos, key=lambda p: f1(y[tr], pred(g[tr], p)))
    yp = pred(g[te], best)
    res.append({"match": m, "official_matched": int(y[te].sum()), "derived": int(yp.sum()), "tp": int((y[te] & yp).sum()), **best})
r = pd.DataFrame(res)
print(r.to_string(index=False))
print("pooled out-of-match: derived", r.derived.sum(), "tp", r.tp.sum(), "of", r.official_matched.sum(), "matched official")
best = max(combos, key=lambda p: f1(y, pred(g, p)))
print("chosen on all seven:", best, "derived", int(pred(g, best).sum()), "tp", int((y & pred(g, best)).sum()))
