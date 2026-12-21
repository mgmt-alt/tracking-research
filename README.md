# Tracking data alone

Personal, non-commercial research. How much of a football match's event data, and of the fantasy points built on it, can be rebuilt from player and ball positions alone? Part 1 answers that on open Bundesliga tracking data. Part 2 (not started) will try the same on broadcast video.

The results are on a static page: open `docs/index.html` (it reads `docs/data.js`, so it works from disk).

## Part 1: one match, tracking against official events

**Match:** 1. FC Köln 1–2 FC Bayern München, Bundesliga matchday 34, 27 May 2023 (DFL match J03WMX). Tracking is 25 Hz, used at 12.5 Hz. The official DFL event data is the reference and is never used to derive anything.

### Findings

1. **Goals, scorers and assists come back exactly.** All 3 goals were found from tracking: Coman, Ljubičić (penalty) and Musiala. The scorers are right, and so are both assists (Sané, Gnabry).
   - **How a goal is recognised:** play restarts with a kick-off after a dead ball whose last live position was in a goal mouth. DFL's ball position freezes a few centimetres short of the line when play stops, so the goal line itself can't be the test.
   - **A goal ruled out after a kick-off restart would be miscounted.** Tracking alone can't tell it from a real one.
2. **Minutes agree for all 32 players** (within 1 minute), from presence on the pitch.
3. **Passes work; defensive stats don't.**

   | Stat | Per-player r |
   |---|---|
   | Passes | 0.96 |
   | Tackles | 0.70 |
   | Recoveries | 0.61 |
   | Clearances + blocks + interceptions | 0.50 |
   | Clearances | 0.35 |
   | Interceptions | 0.13 |

   - **Interceptions are the worst case: 332 derived against 18 official.** The rules call any fast ball that ends with an opponent an interception, while DFL's operators log a narrow, judged set.
   - **Event timing is weaker still.** Within ±2 s, the derived events recover 74% of passes but only 24% of tackles.
4. **Fantasy points: 17 of 32 totals match exactly** (r 0.85, mean gap 1.1 points).
   - **Every gap comes from the defensive-contribution bonus and the bonus points that follow it.** With those two taken out, all 32 match.
   - **23 players reach the defensive threshold on derived counts, against 8 on official ones.** A tracking-only fantasy score stands or falls on that one rule.
5. **VAEP doesn't carry over.** Per-player VAEP from derived actions correlates at r 0.02 with VAEP from official actions, and 0.17 on passes alone.
   - **The model was trained on the DFL's events from the six other matches,** so it values each action type the way the DFL defines it.
   - **The derived interceptions inherit the value of the DFL's rare ones.** A VAEP model is only as portable as the event definitions it was trained on.
6. **Team view:**
   - **Pitch control:** Köln held 48% of the pitch in the first half and 52% in the second.
   - **Pressing, measured as pressure on the ball carrier:** Bayern pressed harder in the first half, with 5-minute means of 14–36 against Köln's 10–21. Köln pressed harder through most of the second half, peaking at 40.5 in stoppage time after Musiala's goal.

On this evidence, tracking data supports goals, assists, minutes and passing stats. It doesn't support defensive counts that match an operator's definitions; those need a model trained on that operator's labels.

### Method

| Step | Script | What it does |
|---|---|---|
| 1 | `pipeline/load.py` | Loads events, metadata and tracking with **kloppy**. kloppy's Sportec tracking parser needs more than 1.6 GB for the 418 MB positions file, more than this laptop has free. So the file is split, streaming, into 5-minute XML chunks (every player's frames kept), kloppy loads each chunk, and frames are joined on DFL's global frame number. |
| 2 | `pipeline/derive.py` | Derives events from tracking with a rule set over changes of ball control (`src/trk/rules.py`, reused from the author's earlier DFL rules test, Opta-aligned definitions). Adds goals, assists, saves and minutes (`src/trk/derived.py`). Parses the official events with the same definitions (`src/trk/official.py`; kloppy's event dataframe drops the qualifiers needed). Aligns the event clock to the tracking per half from passes (offsets −0.48 s and −0.23 s). Computes FPL-style points for both (`src/trk/scoring.py`). |
| 3 | `pipeline/vaep.py` | **socceraction** VAEP (xgboost), trained on the official actions of the six other DFL matches, rating this match's official and derived actions. It runs in its own environment (`.venv-vaep`), because socceraction 1.5 needs numpy below 2 while floodlight and databallpy need numpy 2. socceraction's kloppy converter doesn't support Sportec data, so SPADL is built in `src/trk/derived.py`. |
| 4 | `pipeline/physical.py` | **floodlight** DistanceModel and VelocityModel: distance, running above 19.8 km/h, sprints (at least 1 s above 25.2 km/h), top speed. |
| 5 | `pipeline/space.py` | **databallpy**: pitch control (Fernandez & Born 2018) every 2 s of live play; pressure on the ball carrier (Andrienko et al.) every 1 s; the three goals at 5 fps with a pitch-control surface per frame. Note: `get_pitch_control_single_frame` returns sigmoid(away − home), so values near 1 mean *away* control, the opposite of what its docstring says. This was checked with a two-player test frame, and the code uses 1 minus the returned value. |
| 6 | `pipeline/site.py` | Writes `docs/data.js` for the page. |

**Fantasy scoring:**
- **Points:** minutes 1/2; goals GK 10, DEF 6, MID 5, FWD 4; assists 3; clean sheet GK/DEF 4, MID 1; 1 per 3 saves; −1 per 2 conceded (GK/DEF); yellow −1, red −3, own goal −2.
- **Defensive contribution:** +2 at DEF 10 or MID/FWD 7 clearances, blocks, interceptions and tackles.
- **Bonus:** 3/2/1 from a BPS-style score.
- **Inputs:** positions come from DFL's playing positions. Cards can't be seen in tracking, so both sides use the official cards.

**Caveats:**
- **One match.** Per-player correlations over 32 players are noisy.
- **VAEP's training data is small:** about 8,000 actions from 6 matches, with a validation AUC around 0.8.
- **Next step:** extend to all 7 matches, with VAEP trained leave-one-match-out.

### Running it

```
uv venv --python 3.11 .venv && uv pip install --python .venv/Scripts/python.exe -r requirements.txt
uv venv --python 3.11 .venv-vaep && uv pip install --python .venv-vaep/Scripts/python.exe -r requirements-vaep.txt
# put the DFL XML files for the match (matchinformation, events_raw, positions_raw_observed) in data/raw/
python pipeline/load.py J03WMX
python pipeline/derive.py J03WMX
.venv-vaep/Scripts/python pipeline/vaep.py J03WMX
python pipeline/physical.py J03WMX
python pipeline/space.py J03WMX
python pipeline/site.py J03WMX
```

`data/` is never committed.

## Part 2: broadcast demo (not started)

Pitch calibration, tracking, shirt numbers and action spotting on one NPL match. It will use repos and weights from the SoccerNet ecosystem, alongside an RF-DETR detector. It needs a GPU; the RunPod setup is in `runpod/README.md` and hasn't been run. **No SoccerNet video is included anywhere**: only code and model weights are used, and the SoccerNet datasets are never downloaded.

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

| Repo | Licence | Role |
|---|---|---|
| SoccerNet/sn-gamestate | GPL-3.0 | game-state pipeline: calibration, tracking, shirt numbers, minimap |
| TrackingLaboratory/tracklab | MIT | the framework sn-gamestate runs on |
| mguti97/No-Bells-Just-Whistles | GPL-2.0 | pitch calibration (keypoints and lines) |
| mguti97/PnLCalib | GPL-2.0-or-later | pitch calibration (alternative) |
| mm4spa/tvcalib | MIT | pitch calibration (alternative) |
| VlSomers/prtreid, VlSomers/bpbreid | Hippocratic License 3.0 | re-identification, team and role |
| KaiyangZhou/deep-person-reid | MIT | re-identification backbone |
| open-mmlab/mmocr | Apache-2.0 | shirt-number reading |
| mkoshkina/jersey-number-pipeline | CC BY-NC 3.0 | shirt numbers (alternative; non-commercial only) |
| arturxe2/T-DEED | GPL-3.0 | action spotting |
| OpenSportsLab/OSL-ActionSpotting | GPL-3.0 | action spotting (alternative) |
| SoccerNet/sn-teamspotting | GPL-3.0 | team ball-action spotting |
| SoccerNet/sn-calibration, sn-tracking, sn-spotting | no licence file | reference only; not run |
| roboflow/rf-detr | Apache-2.0 | player and ball detection (sizes nano to large only) |

The GPL code is run, not redistributed: this repo holds only scripts that call it.

This is a personal, non-commercial research project, not affiliated with the DFL, Football NSW, the clubs or any fantasy game.
