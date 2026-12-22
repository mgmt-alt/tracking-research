#!/usr/bin/env bash
# Part 2 run on the pod: detection, game state, action spotting, summary, compose.
#
#   bash /workspace/tracking-research/runpod/run_demo.sh /workspace/input/excerpt_19646997.mp4 /workspace/input/segments.json
#
# segments.json comes from runpod/segments.py, run on the laptop (camera cuts,
# close-ups, replays); the minimap pauses on those and when calibration lapses.
#
# Outputs in /workspace/output: rfdetr.parquet, state.pklz, tracks.parquet,
# frames.parquet, actions.json, summary.json, minimap.json, demo.mp4, versions.txt.
# tracklab's own visualisation is off: its render pool hangs, and render.py draws the demo.
# The excerpt and every frame-level copy of it are deleted from the pod when the
# run finishes; cleanup.sh removes the outputs after they're copied back.
set -euo pipefail

IN=${1:?excerpt path}
SEG=${2:?segments.json from segments.py}
W=/workspace
R=$W/tracking-research/runpod
O=$W/output
mkdir -p "$O" "$W/work/gs_dataset"
[ -f "$IN.sha256" ] && (cd "$(dirname "$IN")" && sha256sum -c "$(basename "$IN").sha256")
FPS=$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of csv=p=0 "$IN" | awk -F/ '{print $1/$2}')
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "1/5 RF-DETR large (COCO, off the shelf)"
"$W/envs/rfdetr/bin/python" "$R/detect_rfdetr.py" "$IN" "$O/rfdetr.parquet" --size large --threshold 0.25

log "2/5 game state: PnLCalib, PRTReid, StrongSORT, MMOCR on RF-DETR boxes"
# tracklab seeks to every frame it reads, in every module; an all-keyframe copy makes seeks cheap
ffmpeg -v error -y -i "$IN" -c:v libx264 -preset veryfast -crf 16 -g 1 -keyint_min 1 -vsync 0 -an "$W/work/excerpt_intra.mp4"
cd "$W/repos/sn-gamestate"
# Two runs, so a failure in the later modules doesn't repeat the hour of tracking.
# The frame reader and merge are replaced from tracklab_ext (see rfdetr_precomputed.py).
gs() {   # gs <pipeline> <state args...>
  local pipe=$1; shift
  .venv/bin/tracklab -cn soccernet \
    dataset=youtube dataset.video_path="$W/work/excerpt_intra.mp4" dataset.dataset_path="$W/work/gs_dataset" \
    dataset.eval_set=val dataset.nvid=-1 eval_tracking=False \
    modules/bbox_detector=rfdetr_precomputed modules.bbox_detector.path="$O/rfdetr.parquet" \
    modules.bbox_detector.batch_size=256 modules/pitch=pnlcalib modules/calibration=pnlcalib \
    visualization.save_videos=False "pipeline=$pipe" "$@" \
    hydra.run.dir="$W/work/gamestate_$RANDOM" "hydra.searchpath=[file://$R/configs]"
}
[ -f "$W/work/stage1.pklz" ] || gs "[bbox_detector,reid,track,pitch]" state.save_file="$W/work/stage1.pklz"
gs "[calibration,jersey_number_detect,tracklet_agg,team,team_side]" state.load_file="$W/work/stage1.pklz" state.save_file="$O/state.pklz"

log "3/5 T-DEED action spotting (25 fps, 796x448, as trained)"
ffmpeg -v error -y -i "$IN" -vf "fps=25,scale=796:448" -an -c:v libx264 -crf 18 "$W/work/excerpt_25.mp4"
cd "$W/repos/T-DEED"
.venv/bin/python inference.py --model "$(cat "$W/work/tdeed_model")" --video_path "$W/work/excerpt_25.mp4" \
  --frame_width 796 --frame_height 448 --inference_threshold 0.2
cp inference_output/results_inference.json "$O/tdeed.json"

log "4/5 summary"
"$W/repos/sn-gamestate/.venv/bin/python" "$R/summarise.py" "$O/state.pklz" "$O/rfdetr.parquet" "$O/tdeed.json" "$O" --fps "$FPS"

log "5/5 render: players, minimap (paused off the main camera or without calibration), actions"
cp "$SEG" "$O/segments.json"
"$W/envs/rfdetr/bin/python" "$R/render.py" "$IN" "$O" --segments "$O/segments.json"
cp "$W/versions.txt" "$O/"

log "deleting the excerpt and its frame-level copies from the pod"
rm -f "$IN" "$IN.sha256" "$SEG" "$W/work/excerpt_25.mp4" "$W/work/excerpt_intra.mp4"
rm -rf "$W"/work/gamestate_* "$W/work/stage1.pklz" "$W/repos/T-DEED/inference_output" "$W/repos/sn-gamestate/tmp"
log "done: $(ls "$O")"
