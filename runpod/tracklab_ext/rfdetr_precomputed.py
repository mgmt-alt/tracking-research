"""A tracklab bbox detector that reads RF-DETR detections saved by detect_rfdetr.py.

It stands in for sn-gamestate's default YOLO detector, so the game-state
pipeline (PRTReid, StrongSORT, PnLCalib, MMOCR) runs on RF-DETR's person boxes.
Ball detections stay in the parquet for the summary; sn-gamestate tracks people only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from torch.utils.data.dataloader import default_collate

from tracklab.pipeline import ImageLevelModule
import trk_patches  # noqa: F401  frame reader, merge and MMOCR fixes (also loaded by tracking_research.pth)

PERSON = 1


class PrecomputedDetections(ImageLevelModule):
    collate_fn = default_collate
    input_columns = []
    output_columns = ["image_id", "video_id", "category_id", "bbox_ltwh", "bbox_conf"]

    def __init__(self, path: str, min_confidence: float, batch_size: int = 8, **kwargs):
        super().__init__(batch_size)
        df = pd.read_parquet(path)
        df = df[(df["cls"] == PERSON) & (df["conf"] >= min_confidence)]
        self.by_frame = {int(f): g for f, g in df.groupby("frame")}
        self.id = 0

    def preprocess(self, image, detections: pd.DataFrame, metadata: pd.Series) -> Any:
        return int(metadata["frame"])

    def process(self, batch: Any, detections: pd.DataFrame, metadatas: pd.DataFrame):
        out = []
        for i in range(len(metadatas)):
            g = self.by_frame.get(int(metadatas["frame"].values[i]))
            if g is None:
                continue
            for r in g.itertuples():
                out.append(pd.Series(dict(
                    image_id=metadatas["id"].values[i],
                    video_id=metadatas["video_id"].values[i],
                    category_id=1,
                    bbox_ltwh=np.array([r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1], dtype=np.float32),
                    bbox_conf=float(r.conf),
                ), name=self.id))
                self.id += 1
        return out
