"""Runtime fixes for tracklab 1.3.24 and sn-gamestate on a 4-minute, 7,200-frame video.

Loaded in every tracklab process through tracking_research.pth (setup.sh), so they
apply to every pipeline run, including runs that load a saved state. Nothing is
patched in other Python processes.

1. Frame reader. tracklab's reader reopens the video and seeks for every frame
   (about 0.16 s a frame, in every module), and seeks to idx - 1, so image idx was
   the previous frame. Replaced by one capture per process that reads straight on
   when frames come in order and returns frame idx, matching detect_rfdetr.py.
2. merge_dataframes. tracklab converts each returned Series to a one-row DataFrame
   and adds new rows one at a time, copying the table each time: quadratic in the
   number of detections (about 108,000 here). Replaced with the same result built
   in one concat. Checked equal to tracklab's on sample data, except that whole
   numbers in object columns are stored as int instead of float.
3. Shirt numbers. sn-gamestate's MMOCR reads every detection crop, about 22 crops a
   second: 80 minutes for this video, which would have taken the run past its cost
   limit. Numbers are voted per track, so it
   reads every JN_EVERY-th frame and people at least JN_MIN_H pixels tall; other
   detections get no reading, as when MMOCR finds no number.
"""
from __future__ import annotations

import os
import sys

JN_EVERY = 10
JN_MIN_H = 60


def _in_tracklab() -> bool:
    return bool(sys.argv) and os.path.basename(sys.argv[0]) == "tracklab"


class _VideoReader:
    def __init__(self):
        self.filename, self.cap, self.pos, self.pid = None, None, -1, None

    def set_filename(self, filename):
        if filename != self.filename:
            self.filename, self.cap = filename, None

    def __getitem__(self, idx):
        import cv2
        if self.cap is None or self.pid != os.getpid():
            self.cap, self.pos, self.pid = cv2.VideoCapture(self.filename), 0, os.getpid()
        if idx != self.pos:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, image = self.cap.read()
        assert ok, f"could not read frame {idx}"
        self.pos = idx + 1
        return image


def _merge_dataframes(main_df, appended_piece):
    import numpy as np
    import pandas as pd
    if isinstance(appended_piece, pd.Series):
        appended_piece = pd.DataFrame(appended_piece).T
    elif isinstance(appended_piece, list):
        if not appended_piece:
            appended_piece = pd.DataFrame()
        elif all(type(s) is pd.Series for s in appended_piece):
            appended_piece = pd.DataFrame(appended_piece)
        else:
            appended_piece = pd.concat([s.to_frame().T if type(s) is pd.Series else s for s in appended_piece])
    new_columns = appended_piece.columns.difference(main_df.columns)
    main_df.loc[:, new_columns] = np.nan
    new_index = appended_piece.index.difference(main_df.index)
    if len(new_index):
        main_df = pd.concat([main_df, pd.DataFrame(np.nan, index=new_index, columns=main_df.columns, dtype=object)])
    main_df.update(appended_piece)
    return main_df


def _patch_mmocr():
    import numpy as np
    from sn_gamestate.jersey import mmocr_api

    if getattr(mmocr_api.MMOCR, "_trk_patched", False):
        return
    original = mmocr_api.MMOCR.process

    def process(self, batch, detections, metadatas):
        ids = detections["image_id"].astype(int).to_numpy()
        h = np.array([float(b[3]) for b in detections["bbox_ltwh"]])
        keep = (ids % JN_EVERY == 0) & (h >= JN_MIN_H)
        detections = detections.copy()
        detections["jersey_number_detection"] = None
        detections["jersey_number_confidence"] = 0.0
        if keep.any():
            sub = dict(batch)
            sub["img"] = [img for img, k in zip(batch["img"], keep) if k]
            out = original(self, sub, detections[keep].copy(), metadatas)
            for col in ("jersey_number_detection", "jersey_number_confidence"):
                detections.loc[out.index, col] = out[col].to_numpy()
        return detections

    mmocr_api.MMOCR.process = process
    mmocr_api.MMOCR._trk_patched = True


def apply() -> None:
    from tracklab.engine import engine
    from tracklab.utils import cv2 as tl_cv2
    if not isinstance(tl_cv2.video_reader, _VideoReader):
        tl_cv2.video_reader = _VideoReader()
    engine.merge_dataframes = _merge_dataframes
    _patch_mmocr()


if _in_tracklab():
    apply()
