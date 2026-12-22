"""Copy a tracklab state file without the tracker's outputs, so another tracker can
re-track the same detections (BoT-SORT against the first run's StrongSORT).

    python strip_state.py state.pklz state_dets.pklz

Detections, re-id embeddings and per-frame metadata are kept; track ids and every
column the tracker or the tracklet stages added are removed. Runs in the
sn-gamestate environment (same pandas as the one that wrote the file).
"""
from __future__ import annotations

import pickle
import sys
import zipfile

DROP_PREFIX = ("track_", "jn_", "hits", "age", "time_since_update", "state", "matched_with", "costs")
DROP = {"track_id", "role", "team", "team_cluster", "jersey_number", "jersey_number_detection",
        "jersey_number_confidence", "embeddings_tracklet"}


def main() -> None:
    src, dst = sys.argv[1:3]
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zo:
        for name in zi.namelist():
            data = zi.read(name)
            if name.endswith(".pkl") and not name.endswith("_image.pkl"):
                df = pickle.loads(data)
                cols = [c for c in df.columns if c in DROP or c.startswith(DROP_PREFIX)]
                df = df.drop(columns=cols)
                print(name, "dropped", cols, "kept", list(df.columns))
                data = pickle.dumps(df)
            zo.writestr(name, data)


if __name__ == "__main__":
    main()
