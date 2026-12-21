"""Official against derived totals per stat per match (players who played), and
how many player-matches reach the defensive-contribution threshold.
    python analysis/totals.py <out.csv>"""
import sys

import pandas as pd

STATS = ["tackles", "interceptions", "recoveries", "clearances", "blocks", "passes", "shots"]
rows = []
for m in ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]:
    c = pd.read_parquet(f"data/work/{m}/compare.parquet")
    c = c[(c.mins_official > 0) | (c.mins_derived > 0)]
    r = {"match": m}
    for s in STATS:
        r[f"{s}_o"], r[f"{s}_d"] = int(c[f"{s}_official"].sum()), int(c[f"{s}_derived"].sum())
    r["defcon_o"] = int((c.fp_defcon_official > 0).sum())
    r["defcon_d"] = int((c.fp_defcon_derived > 0).sum())
    r["fp_exact"] = int((c.fp_total_official.fillna(0) == c.fp_total_derived.fillna(0)).sum())
    r["n"] = len(c)
    rows.append(r)
df = pd.DataFrame(rows)
tot = df.drop(columns="match").sum()
tot["match"] = "all"
df = pd.concat([df, tot.to_frame().T], ignore_index=True)
df.to_csv(sys.argv[1], index=False)
print(df.to_string(index=False))
