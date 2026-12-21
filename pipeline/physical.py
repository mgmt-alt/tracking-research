"""Step 4: physical metrics with floodlight.

    python pipeline/physical.py J03WMX

Per player, from floodlight's DistanceModel and VelocityModel on the 12.5 Hz
positions (central differences, after a 0.4 s rolling mean to take the
jitter out of the speeds): distance, high-speed running (> 19.8 km/h), sprint
distance (> 25.2 km/h), number of sprints (at least 1 s above 25.2 km/h), top
speed, and distance per 5-minute block.

Writes data/work/<match>/physical.parquet and physical_blocks.parquet.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from floodlight import XY
from floodlight.models.kinematics import DistanceModel, VelocityModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trk import derived as D  # noqa: E402

HZ = 12.5
HSR, SPRINT = 19.8 / 3.6, 25.2 / 3.6


def main(match: str) -> None:
    a = D.arrays(match)
    out = Path("data/work") / match
    rows, blocks = [], []
    for h in (1, 2):
        m = a["period"] == h
        X = pd.DataFrame(a["X"][m]).rolling(5, center=True, min_periods=1).mean().to_numpy()
        Y = pd.DataFrame(a["Y"][m]).rolling(5, center=True, min_periods=1).mean().to_numpy()
        X[np.isnan(a["X"][m])] = np.nan
        Y[np.isnan(a["Y"][m])] = np.nan
        xy = XY(xy=np.stack([X, Y], axis=2).reshape(len(X), -1), framerate=HZ)
        dm, vm = DistanceModel(), VelocityModel()
        dm.fit(xy)
        vm.fit(xy)
        dist = np.nan_to_num(dm.distance_covered().property)          # (frames, players), metres per frame
        v = vm.velocity().property                                     # m/s
        v = np.where(v > 12.5, np.nan, v)                              # glitches (no one runs 45 km/h)
        t = a["t"][m]
        for i, p in enumerate(a["pids"]):
            vi = np.nan_to_num(v[:, i])
            fast = vi > SPRINT
            starts = np.flatnonzero(np.diff(np.r_[0, fast.astype(int)]) == 1)
            ends = np.flatnonzero(np.diff(np.r_[fast.astype(int), 0]) == -1)
            n_sprints = int(sum((e - s + 1) >= HZ for s, e in zip(starts, ends)))
            rows.append({"id": p, "period": h, "distance": dist[:, i].sum(), "hsr": dist[vi > HSR, i].sum(),
                         "sprint": dist[fast, i].sum(), "sprints": n_sprints,
                         "top_speed": float(np.nanmax(v[:, i]) * 3.6) if np.isfinite(v[:, i]).any() else 0.0})
            blk = (t // 300).astype(int)
            for b in np.unique(blk):
                blocks.append({"id": p, "period": h, "block": int(b), "distance": dist[blk == b, i].sum(),
                               "hsr": dist[(blk == b) & (vi > HSR), i].sum()})
    phys = pd.DataFrame(rows).groupby("id").agg(distance=("distance", "sum"), hsr=("hsr", "sum"), sprint=("sprint", "sum"),
                                                sprints=("sprints", "sum"), top_speed=("top_speed", "max")).reset_index()
    phys = phys[phys["distance"] > 0]
    phys.to_parquet(out / "physical.parquet")
    pd.DataFrame(blocks).to_parquet(out / "physical_blocks.parquet")
    name = {p["id"]: p["name"] for p in a["players"]}
    show = phys.assign(name=phys["id"].map(name), km=(phys["distance"] / 1000).round(2), hsr_m=phys["hsr"].round(0),
                       top=phys["top_speed"].round(1)).sort_values("km", ascending=False)
    print(show[["name", "km", "hsr_m", "sprints", "top"]].head(8).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "J03WMX")
