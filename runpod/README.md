# Part 2 on RunPod: broadcast demo

**Status: ready to start, not run.** Nothing starts until the pod and its cost are approved.

## Match and excerpt

- **Match:** NPL Men's NSW, Manly United FC v St George City FA (one goal, Manly).
- **Excerpt:** video 1:03:40–1:07:40, 4 minutes. It covers the build-up, a Manly corner (about 31:12 on the match clock) and the goal from it (about 31:19). After the goal come the celebration, the broadcast's replays and close-ups, and the restart.
- **Format:** 1920×1080 at 30 fps, re-encoded from the local Football NSW file by `make_excerpt.sh`. The audio is dropped, so no commentary goes to the server or into the clip.
- **Permission:** Football NSW has given written permission for this use: a personal project, processing on a rented GPU server, and publishing a clip.

## What it produces

| File | Contents |
|---|---|
| `demo.mp4` | tracklab's game-state video: player boxes and ellipses with track IDs, team colours, roles and shirt numbers where read, the pitch lines from the calibration, and a live minimap. T-DEED's spotted actions are burned in as captions. |
| `summary.json` | frames with a fresh calibration fit (and with any camera at all, counting carried-over fits); track count and mean/median track length; share of tracks with a shirt number; roles; ball detection coverage; each team's share of the ball (nearest tracked player to RF-DETR's ball); spotted actions by type |
| `tracks.parquet` | per detection: frame, track ID, box, pitch position (m), role, team, shirt number |
| `actions.json` | T-DEED actions with time and confidence (kept at ≥ 0.3) |
| `versions.txt` | commit or version of every repo and checkpoint used |

**No SoccerNet video or data is downloaded or used:**
- sn-gamestate runs on the excerpt through tracklab's external-video dataset, never SoccerNet-GSR.
- Only model weights are fetched: PnLCalib (Zenodo), PRTReid, MMOCR and the T-DEED SoccerNet Ball checkpoint (Google Drive, linked from T-DEED's README).

## Pipeline

1. **Detection:** `detect_rfdetr.py` runs off-the-shelf RF-DETR **large** (COCO weights, Apache-2.0) on every frame and keeps persons and the ball. It runs in its own environment, because rfdetr needs Python 3.10+ and torch 2.2+, while sn-gamestate pins Python 3.9 and torch 1.13.
2. **Game state (TrackLab + sn-gamestate):**
   - `tracklab_ext/rfdetr_precomputed.py` feeds RF-DETR's person boxes into tracklab in place of the default YOLO detector.
   - **PnLCalib:** pitch keypoints and lines, then the camera.
   - **PRTReid:** re-identification, role and team embeddings.
   - **StrongSORT:** tracking.
   - **MMOCR:** shirt numbers, combined into one vote per tracklet.
   - k-means team clustering and team side.
3. **Action spotting:** T-DEED's SoccerNet Ball checkpoint runs on a 25 fps, 796×448 copy of the excerpt, the input it was trained on. It covers 12 classes: pass, drive, header, high pass, out, cross, throw-in, shot, block, tackle, free kick and goal.
4. **Summary and compose:** `summarise.py`, then ffmpeg burns the captions onto tracklab's video.

**Ultralytics (AGPL-3.0) isn't installed.**
- tracklab lists it as a dependency, but the code sn-gamestate runs only imports box conversions, a logger and two version checks from it.
- `shim/ultralytics` provides those in about 30 lines.
- `setup.sh` installs sn-gamestate's lock file with ultralytics filtered out, and stops if a real ultralytics is found.

## The pod

| Setting | Value |
|---|---|
| GPU | one RTX 4090 (24 GB), or an A40 or L40S. Not H100 or newer: sn-gamestate pins torch 1.13 (CUDA 11.7), which has no kernels for them. |
| Template | RunPod PyTorch (Ubuntu 22.04) |
| Volume | 80 GB at `/workspace` |
| Access | SSH, with everything run inside `tmux` |

### Estimated cost

On-demand Secure Cloud prices in December 2026: RTX 4090 about $0.89/h, A40 about $0.59/h, L40S about $1.09/h. Community Cloud is cheaper but less reliable. Check the deploy screen before starting.

| Stage | Time on an RTX 4090 |
|---|---|
| Setup: three environments and the weights | 40–60 min |
| RF-DETR large, 7,200 frames | about 10 min |
| sn-gamestate: calibration at batch size 1, re-id and OCR | 30–60 min |
| T-DEED, summary and compose | about 10 min |
| Buffer for first-run fixes (configs, versions) | 1–2 h |
| **Total** | **about 2.5–4.5 GPU-hours** |

- **GPU:** about **$2–4** on an RTX 4090.
- **Volume:** 80 GB at about $0.10/GB-month comes to a few cents a day.
- **Stop point:** stop and report if it passes 6 hours (about $5.50).
- The pod is terminated as soon as outputs are back, so nothing is billed afterwards.

## Steps

```bash
# laptop: cut the excerpt (local file, Football NSW permission)
bash runpod/make_excerpt.sh "<local match file>"        # -> data/part2/excerpt_19646997.mp4 (+ .sha256)

# laptop -> pod: the runpod folder (there's no git remote) and the excerpt only
scp -r runpod root@<pod>:/workspace/tracking-research/
scp data/part2/excerpt_19646997.mp4 data/part2/excerpt_19646997.mp4.sha256 root@<pod>:/workspace/input/

# pod, in tmux
bash /workspace/tracking-research/runpod/setup.sh
bash /workspace/tracking-research/runpod/run_demo.sh /workspace/input/excerpt_19646997.mp4
#   checks the excerpt's checksum; at the end deletes the excerpt and every frame-level copy

# laptop: copy outputs back, then clean the pod and terminate it
scp -r root@<pod>:/workspace/output/ data/part2/output/
ssh root@<pod> bash /workspace/tracking-research/runpod/cleanup.sh   # fails loudly if any video is left
# then terminate the pod in the RunPod console (this deletes the volume)
```

- **Excerpt deletion:** `run_demo.sh` deletes the excerpt when it finishes. If the run fails part-way, the excerpt stays only while it's being fixed, and `cleanup.sh` removes it before the pod is terminated.
- **Local copy:** the laptop's copy of the excerpt stays in `data/` (never committed). The published clip is `demo.mp4`.

## Known limits

- **Training data:** these models were trained on top-flight European broadcasts. NPL footage is filmed from a single lower camera with more close-ups, so expect fewer calibrated frames and shorter tracks than the papers report. That gap is one of the things the demo measures.
- **Ball:** sn-gamestate tracks people only. The ball comes from RF-DETR's COCO "sports ball" class and is used only for coverage and the share of the ball.
- **Team share:** sn-gamestate's teams are "left" and "right" (by side), not club names. They're mapped to Manly and St George by hand, from the shirt colours in the video.
