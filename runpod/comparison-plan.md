# Part 2 model comparison: plan

Run on 2026-12-22 with the cheapest set below: results in [`comparison-results.md`](comparison-results.md).

**Question:** is the gap on the NPL excerpt caused by the footage (one low stand camera, evening light, lower-league kits), or by the models?

**The cheapest test:**
- **A control:** run the same pipeline on professional footage. If the numbers jump, the footage is the cause.
- **One alternative per weak stage on the NPL excerpt:** if those numbers jump, the models are the cause.


## Metrics (as in the first run)

| Metric | NPL excerpt | SoccerNet control |
|---|---|---|
| Calibration fit rate (frames with a fresh fit) | yes | yes, and against ground-truth pitch lines |
| Track length (median, mean; tracks per visible player) | yes | yes, and against ground-truth identities |
| Shirt-number rate (tracks with a number) | yes, plus spot-checked accuracy | yes, and against ground-truth numbers |
| Ball detected (share of frames) | yes | yes (ball box when labelled) |
| Actions against what happened | the goal and shots are known; full action labels for the 4 minutes would need about 30 min of manual labelling | published T-DEED results on SoccerNet Ball (see below) |

## (a) Control: SoccerNet game-state clips

- **Data:** [SoccerNet/SN-GSR-2025](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025) on Hugging Face. It's open (no access gate) and labelled GPL-3.0.
  - It holds 30-second 1080p clips at 25 fps, with ground truth for pitch lines, player positions, roles, teams and shirt numbers.
  - The validation split is one 11.2 GB zip.
- **Clips:** eight validation clips, chosen at random with a fixed seed, make about 4 minutes and 6,000 frames, close to the NPL excerpt's 7,200.
- **Not published:** only metrics leave the pod. No frames, clips or crops are kept, and the zip is deleted with the pod.
- **Actions:** the ball-action set (SN-BAS) needs an access request ("gated manual" on Hugging Face). Without it, the control for actions is T-DEED's published SoccerNet Ball results. Requesting access is your call.
- **Run:** the same `run_demo.sh`, unchanged apart from the input. A small script scores the output against the ground truth.

## (b) Alternatives per stage, with licences

Most alternatives can reuse the first run's saved state (`state.pklz`: detections, re-id embeddings and tracks, with no images), so only the stage under test is re-run. The excerpt itself is uploaded and deleted again, as before.

| Stage | Candidate | Licence | Notes |
|---|---|---|---|
| Calibration | NBJW-Calib (No Bells Just Whistles) | GPL-2.0 (LICENSE file; GitHub doesn't recognise it) | Built into sn-gamestate (`nbjw_calib`). Same keypoint-then-camera design as PnLCalib, without its line refinement. |
| | TVCalib | MIT | Built into sn-gamestate (`tvcalib`). Segmentation, then per-frame optimisation: slow. |
| Tracking | Deep-EIoU (SoccerNet tracking 2023, 3rd; 85.4 HOTA on the SoccerNet-Tracking test set) | **No licence file** | Can't be used without the authors' permission. |
| | GSR-1, the SoccerNet 2025 game-state winner ([yinmayoo185/SoccernetGSR](https://github.com/yinmayoo185/SoccernetGSR)) | **No licence file** | Same: needs permission. The 2024 winner (Constructor Tech) published no code. |
| | BoT-SORT, Deep OC-SORT | MIT (in tracklab) | Licensed stand-ins for the motion-plus-appearance approach the winners build on. One line of config each. |
| Shirt numbers | mkoshkina jersey-number-pipeline | CC BY-NC 3.0 (non-commercial; fine here) | Legibility classifier, ViTPose and PARSeq per tracklet. Four extra environments (SAM, Centroid-ReID, ViTPose, PARSeq). |
| | Qwen2.5-VL-7B-Instruct (vision-language model) | Apache-2.0 | Reads the 3 largest crops per track. The 3B model is research-only (Qwen research licence), so the 7B is used. |
| | Florence-2-large (OCR) | MIT | A cheaper OCR baseline on the same crops. |
| End to end | Roboflow sports, soccer example | Code MIT. The demo weights are YOLO (ultralytics, AGPL-3.0), trained on DFL Bundesliga Data Shootout (Kaggle) data. | A separate pipeline: player, ball and pitch-keypoint models, ByteTrack, SigLIP team clustering. It has no shirt numbers or actions. |

## GPU time and cost (RTX 4090, Secure Cloud, $0.89/h on 2026-12-22)

Stage times are measured from the first run on 7,200 frames. Setup is now scripted with the fixes, so it should take about 25 minutes rather than an hour.

| Item | GPU time | Cost |
|---|---|---|
| Setup (shared by everything below) | 25 min | $0.37 |
| **Control:** download the 11 GB validation split, then the full pipeline on 6,000 frames | 15 min + 1 h 50 min | $1.86 |
| **NBJW calibration** on the excerpt (keypoints and camera from the saved state) | 40 min | $0.59 |
| TVCalib on the excerpt | about 1 h 30 min (estimated; per-frame optimisation) | $1.34 |
| **BoT-SORT** and **Deep OC-SORT** from saved detections and embeddings | 15 min each | $0.45 |
| Deep-EIoU, GSR-1 | only with the authors' permission | n/a |
| **Qwen2.5-VL-7B** shirt numbers (3 crops × 1,420 tracks) | about 40 min | $0.59 |
| Florence-2 shirt numbers | about 15 min | $0.22 |
| mkoshkina jersey pipeline (setup included) | about 1 h 30 min | $1.34 |
| Roboflow sports end to end (setup included) | about 30 min | $0.45 |
| Buffer for first-run fixes | 1 h | $0.89 |

## Proposed cheapest set

1. **Setup**, once.
2. **The control:** 8 SoccerNet-GSR validation clips through the unchanged pipeline, scored on the same metrics and against ground truth.
3. **The weakest stage on the excerpt:** NBJW calibration. A third of the minimap's pauses come from calibration lapses.
4. **Shirt numbers with Qwen2.5-VL-7B:** only 6% of tracks have a number. A vision-language model tests whether that's MMOCR or the footage.
5. **BoT-SORT:** the cheapest check on whether fragmentation (median track 1.6 s) is StrongSORT or the footage.

That's about **4 hours, roughly $3.60**, or **$4.50 with the buffer**, in a single pod session. The account holds $5.46, so a small top-up is wise before starting.

**How to read it:**
- If the control is much better with the same models, the footage is the main cause.
- If NBJW, the VLM or BoT-SORT are much better on the excerpt, the models are.
- Both can be true. The comparison shows how much each contributes.

The full set adds TVCalib, Deep OC-SORT, Florence-2, the jersey pipeline and Roboflow. That's about 9–10 hours, roughly $8–9, and it would need a top-up.

## Open decisions

- **Ball actions on SoccerNet:** request SN-BAS access, or use the published T-DEED results.
- **Deep-EIoU and GSR-1:** ask their authors for permission, or leave them out.
- **Action labels for the excerpt:** about 30 minutes of manual labelling would let actions be scored against what actually happened, beyond the goal.
- **Roboflow's demo weights:** they're AGPL-3.0 and trained on Kaggle competition data. Running them for a personal comparison is fine; anything trained from them shouldn't be redistributed.
