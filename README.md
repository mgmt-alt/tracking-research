# How close does automated data get to the actual match data?

Personal, non-commercial research. Football event data is rebuilt automatically, then checked against the official record in two settings:
- **From player tracking:** the seven matches of the DFL's open data, with the DFL's own event data as the reference.
- **From broadcast video:** four minutes of an NPL NSW match.

**Results page:** https://mgmt-alt.github.io/tracking-research/ (the same page is `docs/index.html`, which works from disk).

| | |
|---|---|
| **18 of 19** | goals found from tracking alone, all with the right scorer |
| **3.4×** | as many possession changes as the DFL logs as defensive actions |
| **43%** | of broadcast frames get a fresh pitch calibration from open-source models |

[Best-case clip](docs/part2/best_case_57-82s.mp4) (25 s, 5 MB): open-source models on NPL NSW broadcast. It's the longest stretch where the calibration holds, **not a typical one**; over the full four minutes the minimap is paused half the time.

## What this means

**Sample:** the NPL results come from four minutes of one match at one ground, against eight clips from different professional broadcasts. They show what happened on that footage, and other NPL grounds may differ.

On that sample, the open-source models struggled at the first step: working out where the camera is pointing on the pitch. They managed it on 43% of NPL frames and 95% of professional broadcast frames.

The likely causes are the camera and the ground. NPL cameras sit lower in the stand and pan and zoom more, so fewer pitch lines are in shot. NPL grounds also put more in view that isn't part of the match: substitutes along the sideline, spectators close to the pitch, and markings for other pitches. In this clip, a referee was tracked as a player and substitutes in bibs were picked up near the sideline. These are observations from the clip, not counted rates.

Shirt numbers and the ball were missed often on both kinds of footage, which points to the models.

For accurate per-player event data at NPL level, human annotation is still needed today. Accuracy is the constraint, not compute cost: defensive stats fell short even with complete professional tracking data. The four-minute sample was a budget choice for a personal project. The pipeline took about 23 GPU-minutes per minute of footage on one RTX 4090 (detection, calibration, tracking and shirt numbers; action spotting not included), measured on the professional clips without setup or crash restarts: an upper bound from an unoptimised research pipeline.

## What automated data gets right

What's defined by the ball and the clock comes back almost exactly:
- **Goals:** tracking finds 18 of 19, with the right scorer.
- **Minutes:** every player's are within one minute.
- **Passes:** the per-player correlation is 0.95.

All three can be read straight from where the ball and players are.

| Stat | Official | Automated | Per-player r | Event match rate |
|---|---|---|---|---|
| Minutes | – | – | 1.00 | 100% (within 1 minute) |
| Goals | 19 | 18 | 0.97 | 95% (right scorer) |
| Passes | 6,062 | 7,700 | 0.95 | 78% |

These cover 218 player-matches across the seven matches:
- **Per-player r:** each player's automated count against their official count.
- **Event match rate:** official events found for the same player within 2 s.

## What it gets wrong, and why

Everything else agrees far less: assists (6 of 15 found), shots and every defensive stat, with per-player correlations between 0.20 and 0.57.

| Stat | Official | Automated | Per-player r | Event match rate |
|---|---|---|---|---|
| Assists | 15 | 7 | 0.57 | 40% (6 of the 7 are right) |
| Tackles won | 485 | 463 | 0.57 | 22% |
| Recoveries | 722 | 3,973 | 0.47 | 41% |
| Shots | 171 | 217 | 0.33 | 29% |
| Interceptions | 146 | 44 | 0.22 | 6% |
| Clearances | 159 | 297 | 0.22 | 16% |
| Blocks | 37 | 105 | 0.20 | 24% |

Tracking sees **4,535** changes of possession; the DFL logs **1,353** tackles, interceptions and recoveries. Only **14%** of the changes tracking sees have a DFL event by the same player.

Why: a tackle, an interception or a recovery is an operator's judgement about which changes count, and positions alone can't supply it. Even with the definitions learned from the DFL's own labels, only 22% of tackles and 6% of interceptions are matched.

| Match | Possession changes | DFL tackle | DFL interception | DFL recovery | No DFL event | DFL events logged |
|---|---|---|---|---|---|---|
| Köln 1–2 Bayern | 725 | 31 | 15 | 58 | 621 | 236 |
| Bochum 3–0 Leverkusen | 723 | 42 | 6 | 71 | 604 | 211 |
| Düsseldorf 4–0 Regensburg | 583 | 18 | 14 | 35 | 516 | 171 |
| Düsseldorf 3–1 Rostock | 656 | 21 | 8 | 60 | 567 | 201 |
| Düsseldorf 0–1 Nürnberg | 642 | 35 | 1 | 56 | 550 | 181 |
| Düsseldorf 1–0 St. Pauli | 654 | 34 | 7 | 44 | 569 | 202 |
| Düsseldorf 1–2 Kaiserslautern | 552 | 22 | 14 | 27 | 489 | 151 |
| **All** | **4,535** | **203** | **65** | **351** | **3,916** | **1,353** |

## Broadcast video

The footage is four minutes of an NPL NSW broadcast: one camera in the stand, evening light. On it, state-of-the-art open-source models:
- calibrate the pitch on **43%** of frames
- read a shirt number on **6%** of tracks
- don't spot the goal

Tracks last a median 1.6 s.

| What | NPL NSW broadcast (this run) |
|---|---|
| Pitch calibrated (fresh fit) | 43% of frames (3,063 of 7,200) |
| Minimap live | 50% (120 of 240 s); paused 32% for calibration lapses, 18% for close-ups |
| Ball detected | 55% of frames |
| Tracks with a shirt number | 6% (MMOCR on every tenth frame) |
| Tracking | 1,420 tracks; median 1.6 s, mean 4.8 s |
| Actions (≥ 0.3) | 40: 15 drives, 13 passes, 5 throw-ins, 2 headers, 2 outs, 2 crosses, 1 high pass. **No goal or shot.** |

The models:
- **Detection:** RF-DETR large (COCO).
- **Game state:** sn-gamestate on TrackLab, with PnLCalib, PRTReid, StrongSORT and MMOCR.
- **Actions:** T-DEED with its SoccerNet Ball checkpoint.

It ran on one RTX 4090 on RunPod: 5 hours, $4.48.

### Footage or models?

On four minutes of one NPL match, against eight 30-second clips from different professional broadcasts (the SoccerNet game-state validation set, scored against its ground truth; metrics only, no SoccerNet footage shown), calibration worked on 43% of NPL frames and 95% of professional ones, and a second model (NBJW) did no better on NPL: the footage is the likely cause. Shirt numbers (MMOCR: 6% and 7% of tracks) and the ball (detected in 55% and 66% of frames) were missed often on both, which points to the models. Tracking broke on both, more often on NPL (26.2 against 14.6 breaks per player-minute). Other NPL grounds may differ.

| Step | Models tested | What it does |
|---|---|---|
| Detection | RF-DETR | Finds the players, referees and ball in each frame |
| Pitch calibration | PnLCalib, NBJW | Works out where the camera is pointing, so positions on screen can be placed on the pitch |
| Tracking | StrongSORT, BoT-SORT | Follows each player from frame to frame, so they keep the same identity |
| Shirt numbers | MMOCR, Qwen2.5-VL | Reads the number on each player's shirt, to link a track to a named player |
| Action spotting | T-DEED | Spots events such as passes, shots and goals |

Each step depends on the one before it, so a failure at calibration or tracking carries through to everything after.

| Metric | NPL | Professional | NPL, alternative model |
|---|---|---|---|
| Calibration, fresh fit | 42.5% (PnLCalib) | **95.0%** (PnLCalib) | 43.3% (NBJW) |
| Tracks per player-minute (identity breaks) | 26.2 (StrongSORT) | **14.6** (StrongSORT) | 34.2 (BoT-SORT) |
| Tracks with a shirt number, MMOCR | 5.6% | 6.9% (52% right) | |
| Tracks with a shirt number, Qwen2.5-VL-7B | 19.9% | 28.6% | |
| Ball detected | 54.5% | 65.7% (58% of labelled balls) | |

Qwen2.5-VL-7B's readings were 57% right on professional footage. Its "10" readings are discarded (8 of 200 were right), and its accuracy on NPL footage is unknown, as there's no ground truth for it.

One RTX 4090, $3.69; details in [`runpod/comparison-results.md`](runpod/comparison-results.md).

---

<details>
<summary><b>Per match</b></summary>

Each defensive cell is official · automated.

| Match | Goals | Scorers | Assists | Minutes ±1 | Passes r | Tackles | Interceptions | Recoveries | Clearances | Blocks |
|---|---|---|---|---|---|---|---|---|---|---|
| Köln 1–2 Bayern | 3/3 | 3/3 | 2/2 | 32/32 | 0.95 | 100 · 70 | 18 · 7 | 118 · 639 | 38 · 40 | 3 · 11 |
| Bochum 3–0 Leverkusen | 3/3 | 3/3 | 1/3 | 29/29 | 0.93 | 72 · 79 | 10 · 5 | 129 · 630 | 34 · 46 | 6 · 13 |
| Düsseldorf 4–0 Regensburg | 4/4 | 4/4 | 1/2 | 32/32 | 0.94 | 53 · 71 | 39 · 5 | 79 · 499 | 20 · 42 | 6 · 14 |
| Düsseldorf 3–1 Rostock | 4/4 | 4/4 | 2/4 | 32/32 | 0.95 | 61 · 59 | 18 · 6 | 122 · 585 | 16 · 49 | 3 · 13 |
| Düsseldorf 0–1 Nürnberg | 1/1 | 1/1 | 0/1 | 31/31 | 0.96 | 76 · 66 | 4 · 5 | 101 · 568 | 15 · 38 | 8 · 17 |
| Düsseldorf 1–0 St. Pauli | 1/1 | 1/1 | 0/1 | 31/31 | 0.96 | 77 · 65 | 21 · 8 | 104 · 570 | 12 · 50 | 6 · 23 |
| Düsseldorf 1–2 Kaiserslautern | 2/3 | 2/3 | 0/2 | 31/31 | 0.97 | 46 · 53 | 36 · 8 | 69 · 482 | 24 · 32 | 5 · 14 |

On the page, "Explore a match" has each match's per-player scatters and player cards.
</details>

<details>
<summary><b>Frames from the broadcast: where it works and where it fails</b></summary>

| | |
|---|---|
| ![Penalty-box view, all players on the minimap](docs/part2/works_calibrated.jpg) | **Works: 29:24, penalty box in view.** The box lines give PnLCalib enough keypoints. Every player is tracked, coloured by team, and placed on the minimap. |
| ![A pass spotted at 0.84](docs/part2/works_action.jpg) | **Works: 29:59, a pass spotted (0.84).** An open, ground-level pass in a wide shot is close to what T-DEED was trained on. |
| ![The goal, all players tracked](docs/part2/works_goal.jpg) | **Works: 31:19, the goal.** All players are detected and placed near the right goal on the minimap. But T-DEED doesn't call it a goal. |
| ![Centre circle in view, no calibration](docs/part2/fails_midfield.jpg) | **Fails: 32:12, centre circle in view, no calibration.** A low stand camera sees too few clean line intersections in midfield for a keypoint model trained on higher top-flight cameras. |
| ![The corner called a throw-in](docs/part2/fails_corner.jpg) | **Fails: 31:15, the corner called a throw-in (0.83).** The camera is panning fast past substitutes warming up. The goal four seconds later isn't spotted. |
| ![The referee drawn as a Manly player](docs/part2/fails_referee.jpg) | **Fails: 28:26, the referee drawn as a Manly player.** PRTReid's role head didn't recognise this referee's lime kit, so he was clustered with the nearer team. |
</details>

<details>
<summary><b>Method: tracking data</b></summary>

**Matches:** all seven in the Sportec Open DFL dataset: two Bundesliga matches from matchday 34 of 2022/23 and five 2. Bundesliga home matches of Fortuna Düsseldorf.
- **Tracking:** 25 Hz, used at 12.5 Hz.
- **Reference:** the official DFL event data. It's never used to derive an event, only to learn and test the rules.

| Step | Script | What it does |
|---|---|---|
| 1 | `pipeline/load.py` | Loads events, metadata and tracking with **kloppy**. The 418 MB positions file is split, streaming, into 5-minute XML chunks for kloppy, then joined on the DFL's frame number, to fit a laptop's memory. |
| 2 | `pipeline/derive.py` | Derives events from tracking with rules over changes of ball control (`src/trk/rules.py`), plus goals, assists, saves and minutes (`src/trk/derived.py`). Parses the official events with the same definitions (`src/trk/official.py`). Aligns the event clock to the tracking per half. |
| 3 | `pipeline/vaep.py` | **socceraction** VAEP; see the appendix. |
| 4 | `pipeline/physical.py` | **floodlight**: distance, running above 19.8 km/h, sprints, top speed. |
| 5 | `pipeline/space.py` | **databallpy**: pitch control and pressure; see the appendix. |
| 6 | `analysis/gains.py`, `pipeline/site.py` | Labels each possession change with the DFL event, and writes the page data. |

**Definitions:**
- **Goal:** a dead ball in a goal mouth followed by a kick-off. The DFL's ball position freezes a few centimetres short of the line, so the line itself can't be the test.
- **Minutes:** presence on the pitch.
- **Possession change:** the ball moving from near one player to near an opponent, shots excluded.
- **Event match:** the same player's event within 2 s of the official one.
- **Passes:** automated passes exceed official ones (7,700 against 6,062) partly because a lost possession that isn't a tackle, with the ball moving faster than 6 m/s, counts as the loser's failed pass; the stricter learned tackle rule added 560 of them.

**Tackles and interceptions were learned from the DFL's labels, then frozen on 2026-12-21.** The DFL's definitions catalogue isn't public. So each tracked possession change was labelled with the gaining player's DFL event (`analysis/gains.py`). Thresholds were then searched leave-one-match-out (`analysis/tackle_rule.py`, `analysis/interception_rule.py`).
- **Tackles:** the loser had the ball 0.4 s or more, the winner took it within 1.0 s from within 3.5 m, and the ball moved at 8 m/s or less. Out of match: 413 automated, 89 matching. The first rule gave 1,085, with 157 matching.
- **Interceptions:** a low pass of 12 m or more, in flight 0.8 s or more, won near the intended receiver. Out of match: 59 automated, 12 matching. The first rule gave 1,909 against 146 official.
- **Recoveries:** every other ball won from an opponent, which is why they're over-counted.
- **How the learned tackle rule moved other totals:** replayed on the 4,535 possession changes, the stricter rule drops 684 of the first rule's tackles and adds 62, so tackles go from 1,085 to 463. Every possession change that isn't a tackle or an interception is a recovery, so recoveries rise by the same 622, from 3,351 to 3,973. Of the changes that are no longer tackles, those where the ball was moving faster than 6 m/s also count as the loser's failed pass, so passes rise by 560, from 7,140 to 7,700; matched passes went from 73% to 78%, and the per-player r from 0.96 to 0.95. "Tackles won" is the same measure as before, now labelled precisely: the DFL's tackle event is a ground duel won by the player without the ball.

**Limits:**
- **The missed goal** is a stoppage-time penalty after which the match ended without a kick-off.
- **Assists:** in 8 of the 9 misses, an opponent's brief touch sits between the pass and the shot.

**Fixes found while extending from one match to seven:**
- **Kick-off radius:** 3 m to 4 m.
- **Defended goal:** now the goalkeeper's side.
- **Official minutes:** now stop at red cards, and half-time substitutions count from the second-half kick-off.
- **VAEP training files:** these no longer depend on the order the matches are run in.

**Caveats:**
- **Five of the seven matches are Düsseldorf home games.**
- **The learned rules were tuned on the matches they're reported on.** The leave-one-match-out figures are the honest estimate for a new match.

**Running it:**
```
uv venv --python 3.11 .venv && uv pip install --python .venv/Scripts/python.exe -r requirements.txt
uv venv --python 3.11 .venv-vaep && uv pip install --python .venv-vaep/Scripts/python.exe -r requirements-vaep.txt
# put the DFL matchinformation and events_raw XML for all 7 matches in data/raw/
bash pipeline/run_all.sh        # per match: download positions from the PySport mirror, load, derive, VAEP, physical, space
python analysis/gains.py        # label each tracked possession change with the DFL event
python pipeline/site.py         # page data
```
`data/` is never committed.
</details>

<details>
<summary><b>Method: broadcast video</b></summary>

**Footage:** four minutes of NPL Men's NSW, Manly United FC v St George City FA, around Manly's goal from a corner (match clock 28:24–32:23). Football NSW gave written permission for this use: a personal project, processing on a rented GPU server, and publishing a short clip. Only the excerpt went to the server, without audio, and it was deleted after the run. No SoccerNet video is used or shown.

**Pipeline:** `runpod/` holds the setup, the run script and the record of the run.
- **Detection:** RF-DETR large (COCO), in its own environment.
- **Game state:** sn-gamestate on TrackLab 1.3.24, with PnLCalib, PRTReid, StrongSORT and MMOCR.
- **Actions:** T-DEED on a 25 fps copy.
- **Rendering:** the demo is drawn by `runpod/render.py`. It pauses the minimap during close-ups, camera cuts, replays and calibration lapses.

**Model comparison:** run on 2026-12-22; see [`runpod/comparison-results.md`](runpod/comparison-results.md) and the plan in [`runpod/comparison-plan.md`](runpod/comparison-plan.md).

**Bugs found and patched.** Six had to be fixed before the pipeline would run on a 7,200-frame video:
- **sn-gamestate:**
  - `pnlcalib` is missing from the calibration plugin's packages
  - a label lookup (`["keypoints"][0]`) fails with integer image IDs
  - a singular homography ends the run
- **tracklab:**
  - `VideoReader` returns the previous frame
  - `VideoReader` reopens the video for every frame
  - `merge_dataframes` is quadratic in detections

All were patched at run time (`runpod/patches.py`, `runpod/tracklab_ext/trk_patches.py`) and reported upstream:
- sn-gamestate: [#40](https://github.com/SoccerNet/sn-gamestate/pull/40), [#41](https://github.com/SoccerNet/sn-gamestate/pull/41), [comment on #37](https://github.com/SoccerNet/sn-gamestate/pull/37#issuecomment-7942742670)
- tracklab: [#28](https://github.com/TrackingLaboratory/tracklab/pull/28), [#29](https://github.com/TrackingLaboratory/tracklab/issues/29), [#30](https://github.com/TrackingLaboratory/tracklab/issues/30)

**Worked around rather than diagnosed:**
- **tracklab's visualisation pool** hung, so its own video is switched off.
- **MMOCR** reads every tenth frame to stay within the cost limit.
</details>

<details>
<summary><b>Appendix: VAEP, pitch control and pressing</b></summary>

These outputs come from the same tracking data. They sit outside the main question.

- **VAEP:** each on-ball action valued by how it changes the chance of scoring and conceding (socceraction, xgboost).
  - **Training:** each match's model is trained on the official events of the other six; each rating is the mean of five seeded models.
  - **Result:** per-player VAEP from automated actions against official is r 0.40 pooled, ranging from 0.08 to 0.69 by match.
- **Pitch control:** after Fernandez & Born (2018), every 2 s of live play. databallpy's `get_pitch_control_single_frame` returns the away team's control, contrary to its docstring; the code uses 1 minus the value.
- **Pressing:** pressure on the ball carrier after Andrienko et al. (2017), every 1 s.
- **Page:** the appendix has a pass network, mean pitch control, share of the pitch per minute, pressing per 5 minutes, and a replay of each goal with pitch control.
</details>

<details>
<summary><b>Data and licences</b></summary>

**Data:** Sportec Open DFL dataset, © Deutsche Fußball Liga (DFL), **CC BY 4.0**. Bassek, M., Rein, R., Weber, H. & Memmert, D. (2025). An integrated dataset of spatiotemporal and event data in elite soccer. *Scientific Data* 12, 195. doi:10.1038/s41597-025-04505-y.

**Footage:** NPL NSW broadcast supplied by Football NSW, used with its written permission for this personal project, for processing on a rented GPU server and for publishing a short clip.

| Library or repo | Licence | Used for |
|---|---|---|
| kloppy | BSD-3-Clause | loading events, metadata and tracking |
| socceraction, xgboost | MIT, Apache-2.0 | VAEP (appendix) |
| floodlight | MIT | physical metrics |
| databallpy | MIT | pitch control, pressure (appendix) |
| numpy, pandas, scikit-learn | BSD-3-Clause | |
| roboflow/rf-detr | Apache-2.0 | detection (rfdetr 1.13.2, large, COCO weights) |
| SoccerNet/sn-gamestate | GPL-3.0 | game-state pipeline |
| TrackingLaboratory/tracklab | MIT | the framework sn-gamestate runs on |
| mguti97/PnLCalib | GPL-2.0-or-later | pitch calibration (vendored in sn-gamestate) |
| VlSomers/prtreid, bpbreid | Hippocratic License 3.0 | re-identification, team and role |
| open-mmlab/mmocr | Apache-2.0 | shirt numbers |
| arturxe2/T-DEED | GPL-3.0 | action spotting (SoccerNet Ball checkpoint) |
| ultralytics | AGPL-3.0 | installed as tracklab's dependency; its detector isn't used |

**Notes:**
- **SoccerNet weights:** they're trained on SoccerNet data, which is licensed for research only, one reason this project is non-commercial.
- **GPL code:** it's run, not redistributed.
- **Comparison candidates:** their licences are in the comparison plan.
</details>

<details>
<summary><b>Publishing</b></summary>

The page is static, and `docs/` is served by GitHub Pages from branch `master`, folder `/docs`; there's a `.nojekyll` file and every path is relative.
</details>

Personal, non-commercial research. Not affiliated with the DFL, Football NSW or the clubs.
