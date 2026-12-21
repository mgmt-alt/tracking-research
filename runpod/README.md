# Part 2 on RunPod: broadcast demo

**Status: written, not run.** Nothing starts until the match is confirmed and the pod is approved.

## What it produces

From a 3–5 minute excerpt of one NPL match, with the match still to be confirmed:

1. **A short video:** player and ball boxes with track IDs and team colours, shirt numbers where read, a live minimap from the pitch calibration, and spotted actions as captions.
2. **A match summary** for the excerpt:
   - how many frames have a valid pitch calibration
   - how long the average track lasts
   - the share of tracks with a confident shirt number
   - spotted actions by type and team
   - each team's share of the ball
3. **Licences:** a line per repo, added to the top-level README, with the commit used.

The excerpt is the only footage that goes to the pod. It's deleted from the pod at the end (`cleanup.sh`).

**No SoccerNet video is used or downloaded:**
- sn-gamestate's dataset step is switched to an external video, so it never fetches SoccerNet-GSR.
- Only model weights are downloaded.

## The pod

| Setting | Value |
|---|---|
| GPU | one 24 GB card or larger (RTX 4090, A5000, L40S or A40) |
| Template | RunPod PyTorch (CUDA 12.x, Ubuntu 22.04) |
| Volume | 80 GB at `/workspace` (repos, environments, weights, outputs) |
| Access | SSH: VS Code Remote-SSH, with everything run inside `tmux` |

Check the current hourly price when starting. The steps below are expected to take a few GPU-hours, mostly one-off setup and the first full pass.

## Steps

```bash
# 1. on the pod
tmux new -s demo
git clone <this repo> /workspace/tracking-research && cd /workspace/tracking-research/runpod
bash setup.sh                     # clones the repos, builds the environments, records commits in versions.txt

# 2. from the laptop: the confirmed excerpt only
scp excerpt.mp4 root@<pod>:/workspace/input/

# 3. on the pod
bash run_demo.sh /workspace/input/excerpt.mp4      # detection + game state, action spotting, compose
# outputs: /workspace/output/{demo.mp4, summary.json, tracks.parquet}

# 4. back to the laptop, then clean up
scp -r root@<pod>:/workspace/output ./data/part2/
bash cleanup.sh                   # deletes /workspace/input and /workspace/output on the pod
```

`run_demo.sh` isn't written yet. It depends on the sn-gamestate and T-DEED configs at the commits `setup.sh` records, and those get read on the pod first. Its plan:

1. **Detection:** RF-DETR (Apache-2.0, `base`; COCO-pretrained unless a fine-tuned checkpoint is supplied) through a small tracklab detector module. The person and ball classes replace sn-gamestate's default YOLO detector, so no Ultralytics code is used.
2. **Game state:** sn-gamestate with its released weights:
   - pitch calibration: No-Bells-Just-Whistles
   - re-identification, team and role: PRTReid
   - tracking: StrongSORT
   - shirt numbers: MMOCR
   
   The output is per-frame pitch coordinates, team, role and shirt number per track.
3. **Action spotting:** T-DEED with its SoccerNet Ball Action Spotting checkpoint (12 ball actions: pass, drive, header, high pass, out, cross, throw-in, shot, block, tackle, free kick, goal), over the same excerpt.
4. **Compose:** tracklab's visualisation (boxes, IDs, minimap), with the spotted actions burned in as captions by ffmpeg. `summary.json` comes from the tracks and actions.

## Open questions before starting

- **Which match and excerpt.**
- **Permission for this use.** The NPL footage permission was given for a different project. This project is personal, it sends an excerpt to a rented server, and it publishes a short clip of the match in the demo. Check that Football NSW's written permission covers all three.
- **Whether "our RF-DETR detector" means COCO-pretrained RF-DETR or a fine-tune.** A fine-tune would use the NPL training frames prepared earlier, which belong to a different project.
