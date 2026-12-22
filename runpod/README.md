# Part 2 on RunPod: broadcast demo

**Status: run on 2026-12-22.** One RTX 4090, Secure Cloud on demand at $0.89/h, from 00:47:53 to 05:48:05 UTC. The cost was $4.48 (the account balance went from $10.00 to $5.52), against a stop at $5.50. Only the excerpt and `segments.json` were uploaded. Both were deleted from the pod after the run, and `cleanup.sh` found no footage left. The pod was then terminated and no longer appears in the account.

### Results (`data/part2/output/summary.json`, `minimap.json`)

| | Result |
|---|---|
| Frames with a fresh PnLCalib fit | 43% (3,063 of 7,200 frames). Fits hold where the penalty-box lines are in view and mostly fail in midfield, where few lines show. |
| Minimap | Live for 120 of 240 s. Paused 32% for calibration lapses and 18% for close-ups (the celebration). No camera cuts or replays. |
| Tracks | 1,420 over 4 minutes (median 1.6 s, mean 4.8 s): StrongSORT fragments heavily on this camera |
| Tracks with a shirt number | 6% (MMOCR read every tenth frame, see below) |
| Ball detected (RF-DETR, COCO) | 55% of frames |
| T-DEED actions (≥ 0.3) | 40: drives 15, passes 13, throw-ins 5, headers 2, outs 2, crosses 2, high pass 1. It spotted neither the goal nor any shot, and labelled the corner a throw-in: its SoccerNet Ball training doesn't carry over to this broadcast. |

### What had to change to run (all in this folder)

- **`pnlcalib` import:** sn-gamestate's calibration plugin leaves `pnlcalib` out of its packages, so its folder goes on the path (`setup.sh`).
- **pyarrow:** the sn-gamestate environment needs it for the parquet hand-offs (`setup.sh`).
- **`patches.py`, two sn-gamestate fixes:**
  - `PnLCalib.process` read `metadatas["keypoints"][0]`, a label lookup that works only for frame 0.
  - A singular homography stopped the whole run; it now counts as a failed fit.
- **`tracklab_ext/trk_patches.py`, loaded in every tracklab process:**
  - **Frame reader:** tracklab reopened and seeked the video for every frame, about 0.16 s each. It also seeked to idx − 1, so every image was the previous frame.
  - **Detection merge:** quadratic in the number of detections (about 108,000 here).
  - **MMOCR:** reads every tenth frame and people at least 60 px tall. Every crop would have taken 80 minutes and pushed the run past its cost limit.
- **`run_demo.sh`:**
  - **All-keyframe copy** of the excerpt for tracklab, so seeks are cheap.
  - **Two tracklab runs,** with the state saved after the pitch-keypoint stage, so a later failure doesn't repeat the hour of tracking.
  - **tracklab's own visualisation is off.** Its render pool hung, and `render.py` draws the demo.


## Match and excerpt

- **Match:** NPL Men's NSW, Manly United FC v St George City FA (one goal, Manly).
- **Excerpt:** video 1:03:40–1:07:40, 4 minutes. It covers the build-up, a Manly corner (about 31:12 on the match clock) and the goal from it (about 31:19). After the goal come the celebration, the broadcast's replays and close-ups, and the restart.
- **Format:** 1920×1080 at 30 fps, re-encoded from the local Football NSW file by `make_excerpt.sh`. The audio is dropped, so no commentary goes to the server or into the clip.
- **Permission:** Football NSW has given written permission for this use: a personal project, processing on a rented GPU server, and publishing a clip.

## What it produces

| File | Contents |
|---|---|
| `demo.mp4` | `render.py`: player ellipses in team colours with shirt numbers where read (track IDs otherwise), a live minimap that pauses off the main camera or without calibration, and T-DEED's spotted actions as captions |
| `minimap.json` | when and why the minimap was paused |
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
4. **Summary and render:** `summarise.py` writes the tables, then `render.py` draws the demo (see below).

**Ultralytics (AGPL-3.0) is installed**, as sn-gamestate's lock file pins it, because tracklab's tracker code imports it. Its detector isn't used: detection is RF-DETR. This is a personal, non-commercial project and nothing is distributed.

**Licence files:** checked on 2026-12-21. Every repo that runs here has one:

| Repo | Licence |
|---|---|
| sn-gamestate | GPL-3.0 |
| tracklab | MIT |
| PRTReid and BPBReID (`torchreid`) | Hippocratic License 3.0, with the mass-surveillance, military, law-enforcement and media modules |
| PnLCalib | GPL-2.0-or-later |
| T-DEED | GPL-3.0 |
| MMOCR | Apache-2.0 |
| rf-detr | Apache-2.0 |

The Hippocratic conditions bind the licensee's conduct, for example not supplying law enforcement or the military. Clause 3.1.8 (privacy, with consent) is met through Football NSW's permission for the footage.

## Camera cuts, close-ups and replays

The minimap is meaningful only on the main camera with a working calibration. It's frozen and dimmed, with the reason shown, when:

| Condition | Detected by | Where |
|---|---|---|
| Close-up | the five tallest people in RF-DETR's boxes average over 30% of the frame height (wide play measures 12–19%, celebration close-ups 52–72%), or the centre of the frame is under 40% pitch | pod (`render.py`), laptop (`segments.py`) |
| Hard camera cut | colour-histogram jump in the centre of the frame (graphics at the top and bottom don't count); paused for 1 s | laptop |
| Replay | score bug gone for 3 s or more, starting with a hard cut | laptop |
| No calibration | PnLCalib has had no fresh fit for over 1 s (it carries the last camera over) | pod |

**What this broadcast actually has:**
- **One camera that pans and zooms.** I checked the whole match from its keyframes. There are no hard cuts and no replays: every stretch without the score bug is a graphic (goal scroller, score banner, substitution tag, half-time and full-time cards).
- **In the excerpt,** `segments.py` finds no cuts and no replays.
- **Replay test unvalidated:** with no real replay in this match, the replay test hasn't been checked against one.
- **Pauses in the demo** will come from close-ups (the celebration) and calibration lapses. `minimap.json` records each pause and its reason.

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

# laptop: camera cuts, close-ups and replays (CPU, a few minutes)
python runpod/segments.py data/part2/excerpt_19646997.mp4 data/part2/segments.json   # needs opencv-python

# laptop -> pod: the runpod folder (there's no git remote), the excerpt and its segments only
scp -r runpod root@<pod>:/workspace/tracking-research/
scp data/part2/excerpt_19646997.mp4 data/part2/excerpt_19646997.mp4.sha256 data/part2/segments.json root@<pod>:/workspace/input/

# pod, in tmux
bash /workspace/tracking-research/runpod/setup.sh
bash /workspace/tracking-research/runpod/run_demo.sh /workspace/input/excerpt_19646997.mp4 /workspace/input/segments.json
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
