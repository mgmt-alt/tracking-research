#!/usr/bin/env bash
# Remaining comparison stages after the first attempt (see run_compare.sh), with the
# per-process thread count capped: the pod shows 120 CPUs but its quota is about 12.75,
# and uncapped torch/OpenMP threads made every stage crawl.
#   control (first 4 SoccerNet clips, 3,000 frames) -> Qwen on the control -> NBJW on the NPL excerpt
set -uo pipefail
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
W=/workspace; R=$W/tracking-research/runpod; C=$R/compare; I=$W/input; O=$W/output/compare
SG=$W/repos/sn-gamestate; PY=$SG/.venv/bin/python; T=$O/times.txt
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$T"; }
gs() {
  local vid=$1 ds=$2 rf=$3 pipe=$4; shift 4
  (cd "$SG" && .venv/bin/tracklab -cn soccernet dataset=youtube dataset.video_path="$vid" dataset.dataset_path="$ds" \
    dataset.eval_set=val dataset.nvid=-1 eval_tracking=False modules/bbox_detector=rfdetr_precomputed \
    modules.bbox_detector.path="$rf" modules.bbox_detector.batch_size=256 visualization.save_videos=False \
    "pipeline=$pipe" "$@" hydra.run.dir="$W/work/gs_$RANDOM" "hydra.searchpath=[file://$R/configs]")
}
CO=$W/work/ctrl4; mkdir -p "$CO"
log "A control, first 4 clips (3,000 frames)"
if [ ! -s "$O/control.json" ]; then
  [ -s "$CO/clips.json" ] || $PY -c "import json; c=json.load(open('$W/sngs/clips.json')); c['clips']=c['clips'][:4]; c['frames']=sum(x['frames'] for x in c['clips']); json.dump(c, open('$CO/clips.json','w'), indent=1)"
  [ -s "$CO/intra.mp4" ] || ffmpeg -v error -y -i "$W/sngs/control.mp4" -frames:v 3000 -c:v libx264 -preset veryfast -crf 16 -g 1 -keyint_min 1 -vsync 0 -an "$CO/intra.mp4"
  [ -s "$CO/rfdetr.parquet" ] || $PY -c "import pandas as pd; d=pd.read_parquet('$W/work/ctrl/rfdetr.parquet'); d[d.frame<3000].to_parquet('$CO/rfdetr.parquet')"
  [ -s "$CO/stage1.pklz" ] || gs "$CO/intra.mp4" "$W/work/gs_ds_ctrl4" "$CO/rfdetr.parquet" "[bbox_detector,reid,track,pitch]" \
      modules/pitch=pnlcalib modules/calibration=pnlcalib state.save_file="$CO/stage1.pklz"
  [ -s "$CO/state.pklz" ] || gs "$CO/intra.mp4" "$W/work/gs_ds_ctrl4" "$CO/rfdetr.parquet" \
      "[calibration,jersey_number_detect,tracklet_agg,team,team_side]" modules/pitch=pnlcalib modules/calibration=pnlcalib \
      state.load_file="$CO/stage1.pklz" state.save_file="$CO/state.pklz"
  echo '{"predictions": []}' > "$CO/no_actions.json"
  $PY "$R/summarise.py" "$CO/state.pklz" "$CO/rfdetr.parquet" "$CO/no_actions.json" "$CO" --fps 25 > /dev/null
  $PY "$C/metrics.py" "$CO/state.pklz" --fps 25 --label control_pnlcalib_strongsort_mmocr --rfdetr "$CO/rfdetr.parquet" \
      --clips "$CO/clips.json" --gt-dir "$W/sngs" --out "$O/control.json"
fi
log "E Qwen on the control tracks"
if [ ! -s "$O/control_qwen.json" ] && [ -s "$CO/tracks.parquet" ]; then
  [ -s "$CO/qwen.parquet" ] || "$W/envs/qwen/bin/python" "$C/qwen_numbers.py" "$CO/intra.mp4" "$CO/tracks.parquet" "$CO/qwen.parquet" \
      --model "$W/weights/qwen25vl7b" --clips "$CO/clips.json"
  $PY "$C/metrics.py" "$CO/state.pklz" --fps 25 --label control_qwen --qwen "$CO/qwen.parquet" \
      --clips "$CO/clips.json" --gt-dir "$W/sngs" --out "$O/control_qwen.json"
fi
log "D metrics for Qwen on the NPL tracks"
[ -s "$O/npl_qwen.json" ] || $PY "$C/metrics.py" "$I/npl_state.pklz" --fps 30 --label npl_qwen --qwen "$O/npl_qwen.parquet" --out "$O/npl_qwen.json" > /dev/null
log "B NBJW on the NPL excerpt (patched; calibration batch 1)"
if [ ! -s "$O/npl_nbjw.json" ]; then
  gs "$W/work/excerpt_intra.mp4" "$W/work/gs_ds_nbjw2" "$I/npl_rfdetr.parquet" "[bbox_detector,pitch,calibration]" \
      modules/pitch=nbjw_calib modules/calibration=nbjw_calib modules.calibration.batch_size=1 state.save_file="$W/work/npl_nbjw.pklz" \
  && $PY "$C/metrics.py" "$W/work/npl_nbjw.pklz" --fps 30 --label npl_nbjw --out "$O/npl_nbjw.json"
fi
cp "$CO/clips.json" "$O/control_clips.json" 2>/dev/null; cp "$W/versions.txt" "$O/" 2>/dev/null
log "rest done: $(ls "$O" | tr '\n' ' ')"
