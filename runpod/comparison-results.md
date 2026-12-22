# Part 2 model comparison: results

**Question:** is the gap on the NPL excerpt caused by the footage, or by the models? The plan is in [`comparison-plan.md`](comparison-plan.md). The run used its cheapest set:
- a control on professional footage
- NBJW calibration
- BoT-SORT tracking
- Qwen2.5-VL-7B for shirt numbers

**Run:** 2026-12-22 on one RTX 4090 (RunPod Secure Cloud). It cost **$3.69**, within the $4.50 cap. That includes $0.37 for a first pod that was replaced because its network failed. Only metrics came back. The NPL excerpt, the SoccerNet clips and every intermediate file were deleted from the pod before it was terminated. No SoccerNet footage is published.

## Results

| Metric | NPL excerpt, first run's models | SoccerNet control, same models | NPL excerpt, alternative model |
|---|---|---|---|
| Pitch calibration, fresh fit (share of frames) | 42.5% (PnLCalib) | **95.0%** (PnLCalib) | 43.3% (NBJW) |
| Track breaks: tracks per tracked player-minute | 26.2 (StrongSORT) | **14.6** (StrongSORT) | 34.2 (BoT-SORT) |
| Track length, median / mean | 1.6 s / 4.8 s | 2.4–2.5 s / 5.6 s | 1.8 s / 3.6 s |
| Tracks with a shirt number, MMOCR | 5.6% | 6.9% (52% of them right) | |
| Tracks with a shirt number, Qwen2.5-VL-7B, "10" discarded | | 28.6% (57% of them right) | 19.9% |
| Ball detected (share of frames) | 54.5% | 65.7% (58% of labelled balls found) | |

## What it shows

- **Calibration: the footage.** The same PnLCalib model fits 95% of professional frames and 43% of NPL frames. A second model, NBJW, does no better on the NPL excerpt (43%). A low stand camera that often shows only midfield gives keypoint models too little to fit.
- **Shirt numbers: the models.** MMOCR reads a number on 6–7% of tracks on both kinds of footage. Qwen2.5-VL-7B reads 20% of NPL tracks and 29% of professional ones, and 57% of its professional readings match the ground truth.
  - **Qwen's "10" problem:** it answers "10" far more often than any shirt shows it. Only 8 of its 200 checkable "10"s were right, so they're discarded.
  - **NPL accuracy is unknown:** without ground truth there, Qwen's accuracy on the NPL excerpt can't be measured.
- **Tracking: both.**
  - **Footage:** identities break 26 times per player-minute on NPL footage, against 15 on professional footage.
  - **Models:** even on professional footage, each real person is split across 4.2 tracks within a 30-second clip.
  - **No help from BoT-SORT:** it breaks identities more often than StrongSORT on the NPL excerpt (34 per player-minute).
- **Ball: mostly the models.** The off-the-shelf COCO detector finds the ball in 55% of NPL frames and 66% of professional ones. Against the professional ground truth it finds 58% of labelled balls.
- **Actions** weren't re-run. The ball-action ground truth (SN-BAS) needs an access request, so the action comparison still rests on T-DEED's published SoccerNet results.

**In short:** better models would fix shirt numbers, and partly tracking and the ball. Better footage would fix calibration.

## Caveats

- **The control is in-domain.** PnLCalib, PRTReid and MMOCR's sn-gamestate setup were built on SoccerNet broadcasts, so the control is the best case for these models. That's the point of a control, but it's an upper bound.
- **Clip length:** the control clips last 30 seconds, so no control track can last longer. Tracks per player-minute is the fairer comparison, not length.
- **Small samples:**
  - **NPL:** four minutes of one match.
  - **Control:** eight 30-second clips from eight matches (seed 0 from the 58 validation clips), with 188 labelled people.
- **Frame rates:** the NPL excerpt is 30 fps; the SoccerNet clips are 25 fps.
- **Different stand-ins:** NBJW and BoT-SORT ran as fresh pipelines from the same saved RF-DETR detections. Loading the first run's full saved state made each frame take about 1.4 s.
  - **NBJW driver:** it needed the same label-lookup fix as PnLCalib, a guard for failed fits, and a calibration batch size of 1. Its code reads only the first frame of each batch (`patches.py`).
  - **BoT-SORT driver:** it ran through a direct loop (`compare/botsort_run.py`). Run inside tracklab, the module managed about 0.1 frames a second here.
- **Thread counts:** the pod showed 120 CPUs but its quota was about 12.75. Until thread counts were capped, every stage slowed to a crawl. This changed run times, not results.

## Files

| File | Purpose |
|---|---|
| `compare/setup_compare.sh` | Pod setup |
| `compare/fetch_sngs.py` | Picks and fetches the control clips |
| `compare/run_compare.sh`, `compare/run_rest.sh`, `compare/run_rest2.sh` | The run: first attempt, then the stages after the restart |
| `compare/metrics.py` | One scoring script for every run, with the ground-truth checks |
| `compare/qwen_numbers.py` | Shirt numbers with Qwen2.5-VL-7B |
| `compare/botsort_run.py` | BoT-SORT driven directly |
| `compare/pool.py` | Pools the two control halves into `comparison.json` |
