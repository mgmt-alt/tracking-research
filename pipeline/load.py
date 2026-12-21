"""Step 1: load one DFL match with kloppy.

    python pipeline/load.py J03WMX

kloppy's Sportec tracking parser builds the whole positions file in memory
(over 1.6 GB for a 418 MB file), more than this laptop has free. So the file
is first split, streaming, into 5-minute XML chunks that keep every player's
FrameSet, and kloppy loads each chunk. Frames are joined on DFL's global frame
number N (25 Hz) and kept at 12.5 Hz.

Writes data/work/<match>/:
  tracking.parquet   one row per frame: period, t (s from the period's start),
                     frame N, ball x/y/z, ball state, <player_id>_x/_y, metres
                     from the centre spot
  events.parquet     kloppy's event dataframe (metres from the centre spot)
  players.json       id, name, team, shirt number, position, starter
"""

from __future__ import annotations

import glob
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from kloppy import sportec

RAW = Path("data/raw")
CHUNK_FRAMES = 25 * 300          # 5 minutes at 25 Hz
HZ = 12.5


def files(match: str) -> dict:
    g = lambda pat: glob.glob(str(RAW / f"*{pat}*{match}.xml"))[0]
    return {"meta": g("matchinformation"), "events": g("events_raw"), "positions": g("positions_raw")}


def split_positions(path: str, out: Path) -> list[Path]:
    """Stream the positions XML into chunk files, each holding frames
    [k * CHUNK_FRAMES, (k + 1) * CHUNK_FRAMES) of every FrameSet."""
    out.mkdir(parents=True, exist_ok=True)
    handles: dict[int, object] = {}

    def fh(k):
        if k not in handles:
            f = open(out / f"chunk_{k:03d}.xml", "w", encoding="utf-8")
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n<PutDataRequest><Positions>\n')
            handles[k] = f
        return handles[k]

    meta_xml = None
    for ev, el in ET.iterparse(path, events=("end",)):
        if el.tag == "MetaData" and meta_xml is None:
            meta_xml = ET.tostring(el, encoding="unicode")
        if el.tag != "FrameSet":
            continue
        head = "<FrameSet " + " ".join(f'{k}="{v}"' for k, v in el.attrib.items()) + ">"
        by: dict[int, list[str]] = {}
        for fr in el:
            k = int(fr.attrib["N"]) // CHUNK_FRAMES
            by.setdefault(k, []).append("<Frame " + " ".join(f'{a}="{b}"' for a, b in fr.attrib.items()) + "/>")
        for k, lines in by.items():
            f = fh(k)
            f.write(head + "\n" + "\n".join(lines) + "\n</FrameSet>\n")
        el.clear()
    paths = []
    for k, f in sorted(handles.items()):
        f.write("</Positions></PutDataRequest>\n")
        f.close()
        paths.append(out / f"chunk_{k:03d}.xml")
    if meta_xml:          # kloppy reads the pitch size from the first chunk's MetaData
        for p in paths:
            s = p.read_text(encoding="utf-8").replace("<Positions>\n", "<Positions>\n" + meta_xml + "\n", 1)
            p.write_text(s, encoding="utf-8")
    return paths


def main(match: str) -> None:
    out = Path("data/work") / match
    out.mkdir(parents=True, exist_ok=True)
    f = files(match)
    t0 = time.time()

    ev = sportec.load_event(event_data=f["events"], meta_data=f["meta"], coordinates="sportec")
    ev.to_df().to_parquet(out / "events.parquet")
    players = []
    for team in ev.metadata.teams:
        for p in team.players:
            players.append({"id": p.player_id, "name": p.full_name or p.name, "team": team.name,
                            "ground": str(team.ground), "number": p.jersey_no,
                            "position": str(p.starting_position.code if p.starting_position else ""),
                            "position_name": str(p.starting_position) if p.starting_position else "",
                            "starter": bool(p.starting)})
    (out / "players.json").write_text(json.dumps(players, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"events: {len(ev.records)} in {time.time() - t0:.0f} s", flush=True)

    chunks = sorted((out / "chunks").glob("chunk_*.xml"))
    if not chunks:
        chunks = split_positions(f["positions"], out / "chunks")
    print(f"{len(chunks)} chunks in {time.time() - t0:.0f} s", flush=True)

    parts = []
    for c in chunks:
        tr = sportec.load_tracking(raw_data=str(c), meta_data=f["meta"], sample_rate=1 / 2, only_alive=False,
                                   coordinates="sportec")
        df = tr.to_df(engine="pandas")
        parts.append(df)
        print(f"  {c.name}: {len(df)} frames ({time.time() - t0:.0f} s)", flush=True)
    df = pd.concat(parts, ignore_index=True).drop_duplicates("frame_id").sort_values("frame_id")
    # kloppy's timestamps restart in each chunk; rebuild time from the global frame number
    df["period"] = df["period_id"].astype(int)
    df["t"] = df.groupby("period")["frame_id"].transform(lambda n: (n - n.min()) / 25.0)
    df = df[df.groupby("period")["frame_id"].transform(lambda n: (n - n.min()) % 2 == 0)]
    keep = {"frame_id": "frame", "ball_x": "ball_x", "ball_y": "ball_y", "ball_z": "ball_z", "ball_state": "ball_state"}
    pcols = [c for c in df.columns if c.endswith(("_x", "_y")) and not c.startswith("ball")]
    tdf = df[["period", "t"] + list(keep) + pcols].rename(columns=keep)
    tdf["ball_state"] = tdf["ball_state"].astype(str)
    tdf.reset_index(drop=True).to_parquet(out / "tracking.parquet")
    print(f"tracking: {len(tdf)} frames at {HZ} Hz, {len(pcols) // 2} players, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "J03WMX")
