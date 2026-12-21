"""Step 3 (VAEP environment): rate actions with VAEP (socceraction).

    .venv-vaep/Scripts/python pipeline/vaep.py J03WMX

Trains VAEP (gradient-boosted, xgboost) on the official SPADL actions of every
other DFL match, then rates this match twice: its official actions and the
actions derived from tracking. Runs in its own environment because socceraction
1.5 needs numpy < 2, while databallpy and floodlight need numpy >= 2.

Writes data/work/<match>/vaep_official.parquet and vaep_derived.parquet.
"""

from __future__ import annotations

import glob
import os
import sys
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import socceraction.spadl.config as cfg
from socceraction.spadl.base import _add_dribbles
from socceraction.vaep import VAEP

warnings.filterwarnings("ignore")
SP = Path("data/work/spadl")
SEEDS = [int(x) for x in os.environ.get("VAEP_SEEDS", "0,1,2,3,4").split(",")]


def home_team(match: str) -> str:
    root = ET.parse(glob.glob(f"data/raw/*matchinformation*{match}.xml")[0]).getroot()
    return next(t.attrib["TeamName"] for t in root.iter("Team") if t.attrib.get("Role") == "home")


def to_ids(a: pd.DataFrame) -> pd.DataFrame:
    a = a.copy()
    a["type_id"] = a["type_name"].map(cfg.actiontypes.index)
    a["result_id"] = a["result_name"].map(cfg.results.index)
    a["bodypart_id"] = a["bodypart_name"].map(cfg.bodyparts.index)
    a = a.sort_values(["period_id", "time_seconds"]).reset_index(drop=True)
    a["action_id"] = range(len(a))
    a = _add_dribbles(a)
    a["type_name"] = a["type_id"].map(dict(enumerate(cfg.actiontypes)))
    a["result_name"] = a["result_id"].map(dict(enumerate(cfg.results)))
    a["bodypart_name"] = a["bodypart_id"].map(dict(enumerate(cfg.bodyparts)))
    return a.reset_index(drop=True)


def game(match: str, a: pd.DataFrame) -> pd.Series:
    return pd.Series({"game_id": int(a["game_id"].iloc[0]), "home_team_id": home_team(match)})


def main(match: str) -> None:
    v = VAEP(nb_prev_actions=3)
    X, Y = [], []
    train = sorted(p.stem.split("_")[0] for p in SP.glob("*_official.parquet") if not p.stem.startswith(match))
    for m in train:
        a = to_ids(pd.read_parquet(SP / f"{m}_official.parquet"))
        g = game(m, a)
        X.append(v.compute_features(g, a))
        Y.append(v.compute_labels(g, a))
    X, Y = pd.concat(X), pd.concat(Y)
    print(f"training on {len(train)} matches, {len(X)} actions; goals scored labels: {int(Y['scores'].sum())}")
    # socceraction draws its validation split (used for early stopping) from np.random,
    # and the per-player totals move noticeably with it (r 0.12-0.36 on J03WMX over
    # seeds 0-4). So VAEP here is the mean of SEEDS models, each with its own split.
    out = Path("data/work") / match
    rated = {"official": [], "derived": []}
    for seed in SEEDS:
        np.random.seed(seed)
        v.fit(X, Y, learner="xgboost", val_size=0.2)
        for side in rated:
            a = to_ids(pd.read_parquet(out / f"spadl_{side}.parquet"))
            rated[side].append(v.rate(game(match, a), a))
    for side, rs in rated.items():
        a = to_ids(pd.read_parquet(out / f"spadl_{side}.parquet"))
        r = sum(rs) / len(rs)
        res = pd.concat([a, r], axis=1)
        res.to_parquet(out / f"vaep_{side}.parquet")
        top = res.groupby("player_id")["vaep_value"].sum().sort_values(ascending=False)
        print(side, len(a), "actions; total VAEP", round(res["vaep_value"].sum(), 2), "| top:", top.head(3).round(2).to_dict())

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "J03WMX")
