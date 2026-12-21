# Tracking data alone

Personal, non-commercial research. How much of a football match's event data, and of the fantasy points built on it, can be rebuilt from player and ball positions alone? Part 1 answers that on the seven matches of the DFL's open tracking data. Part 2 (set up, not yet run) will try the same on broadcast video.

The results are on a static page: open `docs/index.html` (it reads `docs/data.js`, so it works from disk).

## Part 1: seven matches, tracking against official events

**Matches:** all seven in the Sportec Open DFL dataset: two Bundesliga matches from matchday 34 of 2022/23 (Köln 1–2 Bayern, Bochum 3–0 Leverkusen) and five 2. Bundesliga home matches of Fortuna Düsseldorf. That makes 218 player-matches.
- **Tracking:** 25 Hz, used at 12.5 Hz.
- **Reference:** the official DFL event data. It's never used to derive anything.
- **Page:** each match has its own view, and `docs/index.html#J03WR9` opens a match directly.

### Findings

1. **Goals, scorers and minutes come back almost exactly.**
   - **Goals:** 18 of 19 found, all 18 with the right scorer.
   - **Minutes:** all 218 player-matches are within 1 minute.
   - **How a goal is recognised:** play restarts with a kick-off after a dead ball whose last live position was in a goal mouth. DFL's ball position freezes a few centimetres short of the line when play stops, so the line itself can't be the test.
   - **The miss** is a penalty in stoppage time (Düsseldorf 1–2 Kaiserslautern), after which the match ended without a kick-off. Tracking alone can't see a goal with no restart. It also can't tell a goal ruled out after the restart from a real one.
2. **Assists don't: 6 of 15.**
   - **Why:** the rule credits only a teammate whose control comes straight before the scorer's. In 8 of the 9 misses, an opponent's brief control run sits between the pass and the shot. That's either a real deflection or a defender passing close enough to the ball to read as a touch.
   - **Possible fix:** ignoring very short opponent runs might recover them, but that would be tuned on these same 15 goals, so it isn't done here.
3. **Passes work across all seven matches; defensive stats don't.** Official against derived totals:

   | Match | Tackles | Interceptions | Recoveries | Clearances | Blocks | Passes | Shots | Def. bonus reached |
   |---|---|---|---|---|---|---|---|---|
   | Köln 1–2 Bayern | 100 · 166 | 18 · 7 | 118 · 543 | 38 · 40 | 3 · 11 | 984 · 1,195 | 21 · 22 | 8 · 14 |
   | Bochum 3–0 Leverkusen | 72 · 181 | 10 · 5 | 129 · 528 | 34 · 46 | 6 · 13 | 728 · 909 | 21 · 33 | 6 · 15 |
   | Düsseldorf 4–0 Regensburg | 53 · 145 | 39 · 5 | 79 · 425 | 20 · 42 | 6 · 14 | 764 · 901 | 27 · 33 | 3 · 11 |
   | Düsseldorf 3–1 Rostock | 61 · 151 | 18 · 6 | 122 · 493 | 16 · 49 | 3 · 13 | 867 · 1,004 | 22 · 27 | 1 · 14 |
   | Düsseldorf 0–1 Nürnberg | 76 · 146 | 4 · 5 | 101 · 488 | 15 · 38 | 8 · 17 | 891 · 1,065 | 26 · 30 | 3 · 10 |
   | Düsseldorf 1–0 St. Pauli | 77 · 165 | 21 · 8 | 104 · 470 | 12 · 50 | 6 · 23 | 925 · 1,042 | 27 · 41 | 4 · 13 |
   | Düsseldorf 1–2 Kaiserslautern | 46 · 131 | 36 · 8 | 69 · 404 | 24 · 32 | 5 · 14 | 903 · 1,024 | 27 · 31 | 2 · 11 |
   | **All** | **485 · 1,085** | **146 · 44** | **722 · 3,351** | **159 · 297** | **37 · 105** | **6,062 · 7,140** | **171 · 217** | **27 · 88** |

   Each cell is official · derived. The last column counts players reaching the defensive-contribution threshold.

   | Stat | Per-player r | Precision ±2 s | Recall ±2 s |
   |---|---|---|---|
   | Passes | 0.96 | 62% | 73% |
   | Tackles | 0.56 | 14% | 31% |
   | Recoveries | 0.48 | 8% | 38% |
   | Clearances | 0.22 | 9% | 16% |
   | Interceptions | 0.22 | 18% | 6% |
   | Blocks | 0.20 | 9% | 24% |
   | Shots | 0.33 | 23% | 29% |

   - **Interceptions now follow DFL's definition** (`dfl_interception` in `src/trk/rules.py`).
     - **The first rule** called any fast opponent ball an interception: 1,909 derived against 146 official, r 0.09.
     - **No definition to copy:** DFL's definitions catalogue isn't public. So the rule was learned from DFL's own labels, comparing the 65 tracked gains DFL logs as `InterceptedBall` with the other 4,470.
     - **The new rule:** a low pass (peak height ≤ 1 m) of 12 m or more, in flight 0.8 s or more, won with one of the passer's teammates, the intended receiver, within 6 m.
     - **Any other ball won from an opponent is a recovery.** That's why derived recoveries rose to 3,351.
     - **Choosing the thresholds:** they were chosen leave-one-match-out, and the same ones won in five of seven folds. Out of match, the rule finds 59 interceptions, of which 12 match an official one.
     - **Result:** 44 against 146, r 0.22. The count is now realistic, but individual events rarely agree, and only 45% of DFL's interceptions correspond to any gain the tracking sees.
   - **Most possession changes in tracking aren't DFL events.** Tracking sees more than three times as many as the DFL logs tackles, interceptions and recoveries; most are brief touches or near-touches. That, not one definition, is why defensive counts don't transfer.
4. **Fantasy points: 123 of 218 totals match exactly** (r 0.85, mean gap 0.95 points), up from 73 before the interception fix.
   - **The defensive-contribution bonus still drives the gap.** 88 player-matches reach its threshold on derived counts against 27 on official ones, down from 158. Tackles, over-counted 2.2×, are now the main cause.
   - **With that bonus and the bonus points taken out, 195 of 218 match.** The rest differ on assists (10 player-matches), saves (6) and goals conceded (5, all from the missed penalty).
   - **A tracking-only fantasy score stands or falls on the defensive rule.**
5. **VAEP partly carries over: per-player r 0.41 pooled,** ranging from 0.20 (Köln–Bayern) to 0.69 (Düsseldorf–Rostock).
   - **Training:** each match's model is trained on the official events of the other six (socceraction, xgboost).
   - **A single model is unstable.** socceraction picks its early-stopping validation split at random, and the pooled r moved between 0.32 and 0.45 across five seeds. So each rating is the mean of five models (seeds 0–4).
   - **The one-match version reported r 0.02 for Köln–Bayern.** That came from one unlucky split together with the next item.
   - **VAEP is only as portable as the event definitions it was trained on.** The derived actions now use the DFL interception rule too, so they're valued the way the DFL defines them.
6. **Team view** (Köln–Bayern, as before):
   - **Pitch control:** Köln held 48% of the pitch in the first half and 52% in the second.
   - **Pressing:** Bayern pressed harder in the first half. Köln pressed harder through most of the second, peaking in stoppage time after Musiala's goal.
   - **Other matches:** the page has the same views for every match.

On this evidence, tracking data supports goals, scorers, minutes and passing stats. It doesn't support assists without better touch detection. Nor does it support defensive counts that match an operator's definitions; those need a model trained on that operator's labels.

**Fixes made while extending to seven matches.** These were found because the seven matches disagreed in ways one match didn't show:
- **Kick-off radius:** the goal rule's kick-off radius went from 3 m to 4 m. Düsseldorf–St. Pauli's only goal was followed by a restart 3.0 m from the spot. The wider radius adds no false goals in any match.
- **Defended goal:** each team's defended goal is now the side of its deepest regular player (the goalkeeper), not the team's mean position. Düsseldorf camped in Kaiserslautern's half for the whole match, so both teams had been given the same goal, and Karbownik's goal was read as an own goal.
- **Official minutes:** these now stop at a red card (Adli, Fazliji). Half-time substitutions, which the DFL logs in the interval, now count from the start of the second half instead of about 61'. In every case the tracking minutes had been right.
- **Interceptions:** now DFL's definition, as described above.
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
- **Tuning on test data:** the rule fixes above, including the interception rule, were made after seeing these matches. They are reported, not hidden, but they were not tested on held-out data.
- **VAEP's training data is small:** about 6,100–6,400 actions from six matches per model.

### Running it

```
uv venv --python 3.11 .venv && uv pip install --python .venv/Scripts/python.exe -r requirements.txt
uv venv --python 3.11 .venv-vaep && uv pip install --python .venv-vaep/Scripts/python.exe -r requirements-vaep.txt
# put the DFL matchinformation and events_raw XML for all 7 matches in data/raw/
bash pipeline/run_all.sh        # per match: download positions from the PySport mirror, load, derive, VAEP, physical, space
python pipeline/site.py         # page data for every finished match
```

`run_all.sh` downloads each 350–420 MB positions file, loads it, and deletes it and its chunks once `tracking.parquet` exists. VAEP trains on the other matches' official actions, so run derive for every match before VAEP if re-running by hand.

`data/` is never committed.

## Part 2: broadcast demo (approved, not yet run)

Pitch calibration, tracking, shirt numbers and action spotting on a 4-minute excerpt of one NPL NSW match: Manly United FC v St George City FA, around Manly's goal from a corner. It uses repos and trained weights from the SoccerNet ecosystem, with off-the-shelf RF-DETR as the detector:

- **PnLCalib:** pitch calibration.
- **TrackLab and sn-gamestate:** tracking, re-identification, teams, shirt numbers and the minimap.
- **T-DEED:** action spotting.

It needs a GPU. The RunPod setup, the steps and the cost estimate are in `runpod/README.md`. The minimap pauses during close-ups, camera cuts, replays and calibration lapses. This broadcast turns out to be a single camera with no replays, so in practice the pauses are close-ups.

**Footage:** Football NSW has given written permission for this use: a personal project, processing on a rented GPU server, and publishing a clip.
- Only the 4-minute excerpt is uploaded to the server, without audio, and it's deleted from the server when the run finishes.
- **No SoccerNet video is included anywhere:** only code and model weights are used, and the SoccerNet datasets are never downloaded.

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
