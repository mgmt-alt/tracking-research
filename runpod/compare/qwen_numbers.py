"""Shirt numbers per track with a vision-language model (Qwen2.5-VL-7B-Instruct, Apache-2.0).

    python qwen_numbers.py <video> <tracks.parquet> <out.parquet> --model /workspace/weights/qwen25vl7b [--clips clips.json]

For every track (tracks.parquet from summarise.py), the three tallest detections at
least 10 frames apart are cropped from the video and shown to the model together,
with the question below. Tracks with no detection 40 px or taller get no reading.
The answer is kept if it's a whole number from 1 to 99; anything else is no number.
Crops stay in memory and are never written to disk.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

PROMPT = ("These three crops show the same football player in a TV broadcast. What number is on the player's "
          "shirt or shorts? Reply with only the number. If no number can be read clearly, reply none.")
H = 252                 # crop height fed to the model (a multiple of Qwen's 28-px patch)
MIN_H = 40              # smallest person box considered, in pixels
CROPS = 3
GAP = 10                # frames between chosen crops


def pick(g: pd.DataFrame) -> list[int]:
    g = g[g["h"] >= MIN_H].sort_values("h", ascending=False)
    out: list[int] = []
    for i, r in g.iterrows():
        if all(abs(r["frame"] - g.at[j, "frame"]) >= GAP for j in out):
            out.append(i)
        if len(out) == CROPS:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("tracks")
    ap.add_argument("out")
    ap.add_argument("--model", required=True)
    ap.add_argument("--clips")
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--dry", action="store_true", help="select and crop only; no model")
    a = ap.parse_args()

    t = pd.read_parquet(a.tracks)
    if a.clips:
        bounds = np.array([c["start_frame"] for c in json.loads(Path(a.clips).read_text())["clips"]])
        t["clip"] = np.searchsorted(bounds, t["frame"].to_numpy(), side="right") - 1
    else:
        t["clip"] = 0
    chosen: dict[tuple[int, int], list[int]] = {}
    for (c, tid), g in t.groupby(["clip", "track_id"]):
        chosen[(c, tid)] = pick(g)
    need: dict[int, list[int]] = {}
    for idx in (i for v in chosen.values() for i in v):
        need.setdefault(int(t.at[idx, "frame"]), []).append(idx)

    crops: dict[int, Image.Image] = {}
    cap = cv2.VideoCapture(a.video)
    f = 0
    last = max(need) if need else -1
    while f <= last:
        ok, frame = cap.read()
        if not ok:
            break
        for idx in need.get(f, []):
            r = t.loc[idx]
            pad = 0.05 * r["w"]
            x0, y0 = int(max(r["l"] - pad, 0)), int(max(r["top"], 0))
            x1, y1 = int(min(r["l"] + r["w"] + pad, frame.shape[1])), int(min(r["top"] + r["h"], frame.shape[0]))
            im = Image.fromarray(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
            w = max(56, int(round(im.width * H / im.height / 28)) * 28)
            crops[idx] = im.resize((w, H), Image.BICUBIC)
        f += 1
    print(f"{len(crops)} crops from {len(chosen)} tracks", flush=True)
    if a.dry:
        return
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                                               attn_implementation="sdpa", device_map="cuda")
    proc = AutoProcessor.from_pretrained(a.model)
    proc.tokenizer.padding_side = "left"

    todo = [(k, [crops[i] for i in v if i in crops]) for k, v in chosen.items()]
    todo = [(k, ims) for k, ims in todo if ims]
    rows, t0 = [], time.time()
    for b in range(0, len(todo), a.batch):
        batch = todo[b:b + a.batch]
        texts, images = [], []
        for _, ims in batch:
            msg = [{"role": "user", "content": [{"type": "image"} for _ in ims] + [{"type": "text", "text": PROMPT}]}]
            texts.append(proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
            images += ims
        inp = proc(text=texts, images=images, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            gen = model.generate(**inp, max_new_tokens=6, do_sample=False)
        answers = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        for (k, ims), ans in zip(batch, answers):
            m = re.fullmatch(r"\s*(\d{1,2})\s*\.?\s*", ans)
            num = str(int(m.group(1))) if m and 1 <= int(m.group(1)) <= 99 else None
            rows.append({"clip": int(k[0]), "track_id": int(k[1]), "crops": len(ims), "number": num, "raw": ans.strip()[:20]})
        if (b // a.batch) % 10 == 0:
            print(f"{b + len(batch)}/{len(todo)} tracks, {time.time() - t0:.0f} s", flush=True)

    out = pd.DataFrame(rows)
    out.to_parquet(a.out)
    print(f"done: {len(out)} tracks read, {out['number'].notna().sum()} with a number, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
