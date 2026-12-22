# Tracking sees three times the possession changes

Personal, non-commercial research. How much of a football match's event data, and of the fantasy points built on it, can be rebuilt from player and ball positions alone? Part 1 answers that on the seven matches of the DFL's open tracking data. Part 2 runs state-of-the-art open-source models on four minutes of lower-league broadcast footage.

The results are on a static page: open `docs/index.html`, or the GitHub Pages site once it's enabled (see the end). It reads `docs/data/`, so it works from disk, and `docs/index.html#J03WR9` opens a match directly.

## Part 1: seven matches, tracking against official events

**Matches:** all seven in the Sportec Open DFL dataset: two Bundesliga matches from matchday 34 of 2022/23 (Köln 1–2 Bayern, Bochum 3–0 Leverkusen) and five 2. Bundesliga home matches of Fortuna Düsseldorf. That makes 218 player-matches.
- **Tracking:** 25 Hz, used at 12.5 Hz.
- **Reference:** the official DFL event data. It's never used to derive an event, only to learn and test the rules.

### The finding: tracking sees over three times the possession changes the DFL logs

Over the seven matches, tracking sees **4,535 changes of possession**: the ball moving from near one player to near an opponent, shots excluded. The DFL logs **1,353 tackles, interceptions and recoveries**, 3.4 times fewer. Only **14%** of the changes tracking sees have a DFL defensive event by the same player within 2 s.

| Match | Changes in tracking | with a DFL tackle | interception | recovery | no DFL event | DFL events logged |
|---|---|---|---|---|---|---|
| Köln 1–2 Bayern | 725 | 31 | 15 | 58 | 621 | 236 |
| Bochum 3–0 Leverkusen | 723 | 42 | 6 | 71 | 604 | 211 |
| Düsseldorf 4–0 Regensburg | 583 | 18 | 14 | 35 | 516 | 171 |
| Düsseldorf 3–1 Rostock | 656 | 21 | 8 | 60 | 567 | 201 |
| Düsseldorf 0–1 Nürnberg | 642 | 35 | 1 | 56 | 550 | 181 |
| Düsseldorf 1–0 St. Pauli | 654 | 34 | 7 | 44 | 569 | 202 |
| Düsseldorf 1–2 Kaiserslautern | 552 | 22 | 14 | 27 | 489 | 151 |
| **All** | **4,535** | **203** | **65** | **351** | **3,916** | **1,353** |

**Defensive stats need judgement that positions can't supply.**
- **What the DFL's operators log:** a tackle only when the defender wins a ground duel against the player on the ball, an interception only when a pass is read and cut out, a recovery when a loose ball is won.
- **What tracking mostly sees** is none of these: a brief touch, a ball passing close to a defender, a contested bounce.
- **Real DFL events are often missed too.** Only 22% of DFL tackles and 6% of its interceptions are found within 2 s.
- **Learning the definitions doesn't close the gap.** The tackle and interception rules were learned from the DFL's own labels, which made the counts realistic. Agreement on which player and when barely moved.

### What works: goals, minutes and passes

| | Result |
|---|---|
| Goals found from tracking | 18 of 19 |
| Scorers right | 18 of 19 |
| Players' minutes within 1 | 218 of 218 |
| Passes, per-player r | 0.95 (78% of official passes found within 2 s) |

These events are defined by the ball and the clock:
- **Goal:** a dead ball in a goal mouth followed by a kick-off. DFL's ball position freezes a few centimetres short of the line, so the line itself can't be the test.
- **Minutes:** presence on the pitch.
- **Pass:** the ball moving between teammates.

**Limits:**
- **The missed goal** is a stoppage-time penalty in Düsseldorf 1–2 Kaiserslautern, after which the match ended without a kick-off. Tracking also can't tell a goal ruled out after the restart from a real one.
- **Assists are weaker: 6 of 15.** In 8 of the 9 misses, an opponent's brief control run sits between the pass and the shot. That's either a deflection or a defender passing close enough to the ball to read as a touch.

### What doesn't, and why: defensive stats

Each cell is official · derived:

| Match | Tackles | Interceptions | Recoveries | Clearances | Blocks |
|---|---|---|---|---|---|
| Köln 1–2 Bayern | 100 · 70 | 18 · 7 | 118 · 639 | 38 · 40 | 3 · 11 |
| Bochum 3–0 Leverkusen | 72 · 79 | 10 · 5 | 129 · 630 | 34 · 46 | 6 · 13 |
| Düsseldorf 4–0 Regensburg | 53 · 71 | 39 · 5 | 79 · 499 | 20 · 42 | 6 · 14 |
| Düsseldorf 3–1 Rostock | 61 · 59 | 18 · 6 | 122 · 585 | 16 · 49 | 3 · 13 |
| Düsseldorf 0–1 Nürnberg | 76 · 66 | 4 · 5 | 101 · 568 | 15 · 38 | 8 · 17 |
| Düsseldorf 1–0 St. Pauli | 77 · 65 | 21 · 8 | 104 · 570 | 12 · 50 | 6 · 23 |
| Düsseldorf 1–2 Kaiserslautern | 46 · 53 | 36 · 8 | 69 · 482 | 24 · 32 | 5 · 14 |
| **All** | **485 · 463** | **146 · 44** | **722 · 3,973** | **159 · 297** | **37 · 105** |

| Stat | Per-player r | Precision ±2 s | Recall ±2 s |
|---|---|---|---|
| Tackles | 0.57 | 23% | 22% |
| Recoveries | 0.47 | 8% | 41% |
| Clearances | 0.22 | 9% | 16% |
| Interceptions | 0.22 | 18% | 6% |
| Blocks | 0.20 | 9% | 24% |
| *Passes, for comparison* | *0.95* | *62%* | *78%* |

**Tackles and interceptions were learned from DFL's labels, then frozen.** The DFL's definitions catalogue isn't public. So each tracked possession change was labelled with the gaining player's DFL event within 2 s (`analysis/gains.py`). Thresholds were then searched leave-one-match-out, scoring each match with thresholds chosen on the other six, and the thresholds chosen on all seven were kept.
- **Tackles** (`dfl_tackle`):
  - **Rule:** the loser had the ball 0.4 s or more, the winner took it within 1.0 s, the two were within 3.5 m, and the ball moved at 8 m/s or less.
  - **Stability:** the speed limit held in every fold; the gap, distance and loser's control run varied between folds.
  - **Out of match:** 413 derived, 89 matching an official tackle. The first rule gave 1,085 derived with 157 matching.
- **Interceptions** (`dfl_interception`):
  - **Rule:** a low pass (peak height ≤ 1 m) of 12 m or more, in flight 0.8 s or more, won with one of the passer's teammates (the intended receiver) within 6 m.
  - **Stability:** the same thresholds in five of seven folds.
  - **Out of match:** 59 derived, 12 matching. The first rule gave 1,909 derived against 146 official.
- **Recoveries:** every other ball won from an opponent counts as one, which is why they're over-counted 5.5×. Recoveries don't count towards the defensive bonus.
- **Clearances and blocks** were not re-learned. They depend on who actually touched the ball in a crowded box, which the nearest player often isn't.
- **The rules are frozen as of 2026-12-21.** They were learned on the same seven matches they're reported on, and no further tuning will be done. The leave-one-match-out figures above are the honest estimates.

### Fantasy accuracy: the summary

**159 of 218 fantasy totals are exactly right, but only 12 of the 27 players who reached the defensive bonus were the right players.**

| | Result |
|---|---|
| Fantasy totals exactly right | 159 of 218 (mean gap 0.61 points, r 0.88) |
| Players who reached the defensive bonus and were the right players | 12 of 27 |
| Exactly right without the defensive and bonus points | 195 of 218 |
| Defensive bonus reached, official · derived | 27 · 27 |

- **Points are FPL-style,** computed twice: from the official events and from tracking. Cards can't be seen in tracking, so both sides use the official cards.
- **What works carries the score.** With the defensive-contribution bonus and the bonus points left out, 195 of 218 totals match. The rest differ on assists (10 player-matches), saves (6) and goals conceded (5, all from the missed penalty).
- **What doesn't decides the rest.** With the learned rules, the defensive threshold is reached as often on derived counts as on official ones, but mostly by different players: 12 of 27 are the same. The counts were tuned to agree; the judgement of who defended wasn't recovered.
- **Before the learned rules,** 158 player-matches reached the threshold on derived counts and 73 totals were exact.
- **A tracking-only fantasy score** is as good as its goals and minutes, and no better than its defensive counts.

### Other outputs

- **VAEP:** per-player r 0.40 pooled, from 0.08 (Köln–Bayern) to 0.69 (Bochum–Leverkusen).
  - **Training:** each match's model is trained on the official events of the other six.
  - **Seeds:** a single model's r moved between 0.32 and 0.45 with the random seed for its validation split, so each rating is the mean of five models.
- **Physical metrics, pitch control and pressing:** these are on each match's page. For example, in Köln–Bayern Köln held 48% of the pitch in the first half and 52% in the second. Bayern pressed harder in the first half, Köln through most of the second.

**Fixes made while extending to seven matches.** These were found because the seven matches disagreed in ways one match didn't show:
- **Kick-off radius:** the goal rule's kick-off radius went from 3 m to 4 m. Düsseldorf–St. Pauli's only goal was followed by a restart 3.0 m from the spot. The wider radius adds no false goals in any match.
- **Defended goal:** each team's defended goal is now the side of its deepest regular player (the goalkeeper), not the team's mean position. Düsseldorf camped in Kaiserslautern's half for the whole match, so both teams had been given the same goal, and Karbownik's goal was read as an own goal.
- **Official minutes:** these now stop at a red card (Adli, Fazliji). Half-time substitutions, which the DFL logs in the interval, now count from the start of the second half instead of about 61'. In every case the tracking minutes had been right.
- **Tackles and interceptions:** learned from the DFL's labels, as above. The derived SPADL actions that feed VAEP use the same tests.
- **VAEP training files:** these were being rewritten by each match's run with a cruder attack direction, so results depended on run order. Each match now writes only its own.

### Method

| Step | Script | What it does |
|---|---|---|
| 1 | `pipeline/load.py` | Loads events, metadata and tracking with **kloppy**. kloppy's Sportec tracking parser needs more than 1.6 GB for the 418 MB positions file, more than this laptop has free. So the file is split, streaming, into 5-minute XML chunks (every player's frames kept), kloppy loads each chunk, and frames are joined on DFL's global frame number. |
| 2 | `pipeline/derive.py` | Derives events from tracking with a rule set over changes of ball control (`src/trk/rules.py`, reused from the author's earlier DFL rules test, Opta-aligned definitions). Adds goals, assists, saves and minutes (`src/trk/derived.py`). Parses the official events with the same definitions (`src/trk/official.py`; kloppy's event dataframe drops the qualifiers needed). Aligns the event clock to the tracking per half from passes (per-match offsets between −0.5 s and +1.5 s). Computes FPL-style points for both (`src/trk/scoring.py`). |
| 3 | `pipeline/vaep.py` | **socceraction** VAEP (xgboost), trained on the official actions of the six other DFL matches (leave one match out), the mean of five seeded models, rating this match's official and derived actions. It runs in its own environment (`.venv-vaep`), because socceraction 1.5 needs numpy below 2 while floodlight and databallpy need numpy 2. socceraction's kloppy converter doesn't support Sportec data, so SPADL is built in `src/trk/derived.py`. |
| 4 | `pipeline/physical.py` | **floodlight** DistanceModel and VelocityModel: distance, running above 19.8 km/h, sprints (at least 1 s above 25.2 km/h), top speed. |
| 5 | `pipeline/space.py` | **databallpy**: pitch control (Fernandez & Born 2018) every 2 s of live play; pressure on the ball carrier (Andrienko et al.) every 1 s; the three goals at 5 fps with a pitch-control surface per frame. Note: `get_pitch_control_single_frame` returns sigmoid(away − home), so values near 1 mean *away* control, the opposite of what its docstring says. This was checked with a two-player test frame, and the code uses 1 minus the returned value. |
| 6 | `pipeline/site.py` | Writes `docs/data/index.js` (pooled results) and `docs/data/<match>.js` (one per match, loaded when picked). |

**Fantasy scoring:**
- **Points:** minutes 1/2; goals GK 10, DEF 6, MID 5, FWD 4; assists 3; clean sheet GK/DEF 4, MID 1; 1 per 3 saves; −1 per 2 conceded (GK/DEF); yellow −1, red −3, own goal −2.
- **Defensive contribution:** +2 at DEF 10 or MID/FWD 7 clearances, blocks, interceptions and tackles.
- **Bonus:** 3/2/1 from a BPS-style score.
- **Inputs:** positions come from DFL's playing positions. Cards can't be seen in tracking, so both sides use the official cards.

**Caveats:**
- **Seven matches, five of them Düsseldorf home games,** so per-player correlations are still noisy, and one team's style weighs heavily.
- **Tuning on test data:** the rule fixes above, including the learned tackle and interception rules, were made after seeing these matches. The rules are now frozen; the leave-one-match-out figures are the honest estimate of how the learned rules would do on a new match.
- **VAEP's training data is small:** about 6,100–6,400 actions from six matches per model.

### Running it

```
uv venv --python 3.11 .venv && uv pip install --python .venv/Scripts/python.exe -r requirements.txt
uv venv --python 3.11 .venv-vaep && uv pip install --python .venv-vaep/Scripts/python.exe -r requirements-vaep.txt
# put the DFL matchinformation and events_raw XML for all 7 matches in data/raw/
bash pipeline/run_all.sh        # per match: download positions from the PySport mirror, load, derive, VAEP, physical, space
python analysis/gains.py        # label each tracked possession change with the DFL event (the headline figure)
python pipeline/site.py         # page data for every finished match
```

`run_all.sh` downloads each 350–420 MB positions file, loads it, and deletes it and its chunks once `tracking.parquet` exists. VAEP trains on the other matches' official actions, so run derive for every match before VAEP if re-running by hand.

`data/` is never committed.

## Part 2: State-of-the-art open-source models on lower-league broadcast footage

**Footage:** four minutes of NPL Men's NSW, Manly United FC v St George City FA, around Manly's goal from a corner (video 1:03:40–1:07:40, match clock 28:24–32:23). The broadcast is one camera in the stand, in evening light. Football NSW gave written permission for this use: a personal project, processing on a rented GPU server, and publishing a short clip. No SoccerNet video is used or shown.

**Models:**
- **Detection:** off-the-shelf RF-DETR large (COCO).
- **Pitch calibration:** PnLCalib.
- **Re-identification, team and role:** PRTReid.
- **Tracking:** StrongSORT.
- **Shirt numbers:** MMOCR.
- **Ball actions:** T-DEED with its SoccerNet Ball checkpoint.

Everything except RF-DETR comes from the SoccerNet game-state ecosystem (sn-gamestate on tracklab), trained on top-flight European broadcasts.

**Run:** one RTX 4090 on RunPod, 5 hours, **$4.48**, on 2026-12-22. The excerpt was deleted from the server afterwards and the pod terminated. Setup, steps and fixes are in `runpod/README.md`.

### Results

| What | Result on the 4-minute excerpt |
|---|---|
| Pitch calibration | A fresh fit on 42% of frames. It holds when the penalty box is in view and mostly fails in midfield. |
| Minimap | Live for 120 of 240 s. Paused 32% of the time because calibration lapsed and 18% for close-ups. There are no camera cuts or replays in this broadcast. |
| Tracking | 1,420 tracks, with about 15 people visible at a time. The median track lasts 1.6 s (mean 4.8 s), so identities break constantly. |
| Shirt numbers | Read on 6% of tracks. MMOCR ran on every tenth frame to keep within the run's cost limit. |
| Ball | Detected in 55% of frames (RF-DETR's COCO "sports ball"). |
| Ball actions | 40 above 0.3 confidence: 15 drives, 13 passes, 5 throw-ins, 2 headers, 2 balls out, 2 crosses and 1 high pass. **The goal and every shot were missed.** |

### Where it works

| | |
|---|---|
| ![Penalty-box view, all players on the minimap](docs/part2/works_calibrated.jpg) | **29:24, penalty box in view.** The box lines give PnLCalib enough keypoints. Every player is tracked, coloured by team, and placed on the minimap. |
| ![A pass spotted at 0.84](docs/part2/works_action.jpg) | **29:59, a pass spotted (0.84).** An open, ground-level pass in a wide shot is close to what T-DEED was trained on. |
| ![The goal, all players tracked](docs/part2/works_goal.jpg) | **31:19, the goal.** In a crowded box, all players are detected and placed near the right goal on the minimap. The only failure is that T-DEED doesn't call it a goal. |

### Where it fails

| | |
|---|---|
| ![Centre circle in view, no calibration](docs/part2/fails_midfield.jpg) | **32:12, centre circle in view, no calibration.** The likely reason: a low stand camera sees only the circle and the halfway line, too few clean intersections for a keypoint model trained on higher top-flight camera positions. |
| ![The corner called a throw-in](docs/part2/fails_corner.jpg) | **31:15, the corner called a throw-in (0.83).** The camera is panning fast past substitutes warming up in bibs. The likely reason: blur, an off-pitch scene and a ball in the air near the touchline look like a throw-in to T-DEED. The goal four seconds later isn't spotted at all. |
| ![The referee drawn as a Manly player](docs/part2/fails_referee.jpg) | **28:26, the referee drawn as a Manly player.** The likely reason: PRTReid's role head was trained on top-flight referees and didn't recognise this one's lime kit. Classed as a player, he was then put into the team cluster nearer his colours. |

### The best case: 25 seconds

[`docs/part2/best_case_57-82s.mp4`](docs/part2/best_case_57-82s.mp4) (5 MB) is **the best stretch of the four minutes, not a typical one**: 0:57 to 1:22 of the excerpt, about 29:21–29:46 on the match clock. It's the longest run in which the calibration holds, with a fresh fit on 99% of frames, so the minimap stays live throughout. Elsewhere, half the time is paused. The full 4-minute render stays out of the repo.

**Taken together:** the open game-state models run on lower-league footage, and they look right in the stretches that resemble their training data. Across the whole excerpt, though, they produce fragmented identities, a pitch map half the time, few shirt numbers and no goal. Statistics that someone would rely on would need models fine-tuned on this kind of footage.

### Bugs found and patched

Six bugs had to be fixed before the pipeline would run on a 7,200-frame video. All were patched at run time, without forking either repo (`runpod/patches.py`, `runpod/tracklab_ext/trk_patches.py`, `runpod/setup.sh`). The drafts are in `runpod/issues/`; what was filed is listed under "Upstream contributions" below.

| Repo | Bug | Effect |
|---|---|---|
| sn-gamestate | `plugins/calibration` packaging leaves out `pnlcalib` | `modules/calibration=pnlcalib` fails to import |
| sn-gamestate | `PnLCalib.process` reads `metadatas["keypoints"][0]`, a label lookup | `KeyError: 0` when image ids are integers, as with `ExternalVideo`; already fixed in open PR #37 |
| sn-gamestate | No handling of a singular homography in PnLCalib | `LinAlgError` ends the whole run |
| tracklab | `VideoReader` seeks to `idx - 1` | Every image is the previous frame; frames 0 and 1 are both frame 0 |
| tracklab | `VideoReader` reopens the video for every frame | About 0.16 s a frame on an all-keyframe file, far more on normal H.264; every module re-reads |
| tracklab | `merge_dataframes` adds new rows one at a time | Quadratic in detections; the detector step stalls on long videos |

Two other problems were worked around rather than diagnosed:
- **tracklab's visualisation pool** hung after the pipeline finished, so tracklab's own video is switched off.
- **MMOCR on every crop** would have taken about 80 minutes. It reads every tenth frame instead.

### Upstream contributions

The bugs above were reported upstream (2026-12-22):

- **sn-gamestate**
  - [#40](https://github.com/SoccerNet/sn-gamestate/pull/40), pull request: include `pnlcalib` in the calibration plugin's packages.
  - [#41](https://github.com/SoccerNet/sn-gamestate/pull/41), pull request: treat a singular homography in PnLCalib as a failed fit instead of crashing.
  - [Comment on #37](https://github.com/SoccerNet/sn-gamestate/pull/37#issuecomment-7942742670): confirms the existing `.iloc[0]` fix against a full run.
- **tracklab**
  - [#28](https://github.com/TrackingLaboratory/tracklab/pull/28), pull request: `VideoReader` reads frame `idx`, not `idx - 1`.
  - [#29](https://github.com/TrackingLaboratory/tracklab/issues/29), issue: `VideoReader` reopens and seeks the video for every frame (patch included).
  - [#30](https://github.com/TrackingLaboratory/tracklab/issues/30), issue: `merge_dataframes` is quadratic in the number of detections (patch included).

## Data and licences

**Data:** Sportec Open DFL dataset, © Deutsche Fußball Liga (DFL), **CC BY 4.0**. Bassek, M., Rein, R., Weber, H. & Memmert, D. (2025). An integrated dataset of spatiotemporal and event data in elite soccer. *Scientific Data* 12, 195. doi:10.1038/s41597-025-04505-y.

**Part 1 libraries:**

| Library | Licence | Used for |
|---|---|---|
| kloppy | BSD-3-Clause | loading events, metadata and tracking |
| socceraction | MIT | VAEP |
| xgboost | Apache-2.0 | VAEP's classifier |
| floodlight | MIT | physical metrics |
| databallpy | MIT | pitch control, pressure |
| numpy, pandas, scikit-learn | BSD-3-Clause | |

**Part 2 repos.** Licences are from each repo's LICENSE file, checked 2026-12-21. Most weights in this ecosystem are trained on SoccerNet data, which SoccerNet licenses for research only (soccer-net.org FAQ). That's one reason this project is non-commercial.

| Repo | Licence | Role | Used |
|---|---|---|---|
| SoccerNet/sn-gamestate | GPL-3.0 | game-state pipeline: calibration, tracking, shirt numbers, minimap | yes |
| TrackingLaboratory/tracklab | MIT | the framework sn-gamestate runs on | yes (1.3.24) |
| mguti97/No-Bells-Just-Whistles | GPL-2.0 | pitch calibration (alternative) | no |
| mguti97/PnLCalib | GPL-2.0-or-later | pitch calibration (keypoints and lines) | yes, as vendored in sn-gamestate |
| mm4spa/tvcalib | MIT | pitch calibration (alternative) | no |
| VlSomers/prtreid, VlSomers/bpbreid | Hippocratic License 3.0 (mass-surveillance, military, law-enforcement and media modules) | re-identification, team and role | yes |
| KaiyangZhou/deep-person-reid | MIT | re-identification backbone | yes, via prtreid |
| open-mmlab/mmocr | Apache-2.0 | shirt-number reading | yes |
| mkoshkina/jersey-number-pipeline | CC BY-NC 3.0 | shirt numbers (alternative; non-commercial only) | no |
| arturxe2/T-DEED | GPL-3.0 | action spotting | yes (SoccerNet Ball checkpoint) |
| OpenSportsLab/OSL-ActionSpotting | GPL-3.0 | action spotting (alternative) | no |
| SoccerNet/sn-teamspotting | GPL-3.0 | team ball-action spotting | no |
| SoccerNet/sn-calibration, sn-tracking, sn-spotting | no licence file | reference only; not run | no |
| roboflow/rf-detr | Apache-2.0 | player and ball detection (sizes nano to large only) | yes (rfdetr 1.13.2, large, COCO weights) |

The GPL code is run, not redistributed: this repo holds only scripts that call it. Ultralytics (AGPL-3.0) is installed on the pod as tracklab's dependency. Its detector isn't used: detection is RF-DETR.

**Footage:** NPL NSW broadcast footage supplied by Football NSW, used with its written permission for this personal project, for processing on a rented GPU server and for publishing a short clip.

This is a personal, non-commercial research project, not affiliated with the DFL, Football NSW, the clubs or any fantasy game.

## Publishing

The page is static, and `docs/` is set up for GitHub Pages: there's a `.nojekyll` file, and every path is relative. After the first push, in the repository's **Settings → Pages**, choose **Deploy from a branch**, then branch `master` and folder `/docs`. The site is then at `https://<user>.github.io/<repo>/`.
