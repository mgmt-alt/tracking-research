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
CO=$W/work/ctrl4b; mkdir -p "$CO"
log "A2 control, clips 5-8 (frames 3,000-5,999)"
if [ ! -s "$O/control_b.json" ]; then
  [ -s "$CO/clips.json" ] || $PY -c "import json; c=json.load(open('$W/sngs/clips.json')); c['clips']=[dict(x, start_frame=x['start_frame']-3000) for x in c['clips'][4:]]; c['frames']=sum(x['frames'] for x in c['clips']); json.dump(c, open('$CO/clips.json','w'), indent=1)"
  [ -s "$CO/intra.mp4" ] || ffmpeg -v error -y -i "$W/sngs/control.mp4" -vf "select=gte(n\,3000),setpts=N/25/TB" -frames:v 3000 -c:v libx264 -preset veryfast -crf 16 -g 1 -keyint_min 1 -vsync 0 -an "$CO/intra.mp4"
  [ -s "$CO/rfdetr.parquet" ] || $PY -c "import pandas as pd; d=pd.read_parquet('$W/work/ctrl/rfdetr.parquet'); d[d.frame>=3000].assign(frame=lambda x: x.frame-3000).to_parquet('$CO/rfdetr.parquet')"
  [ -s "$CO/stage1.pklz" ] || gs "$CO/intra.mp4" "$W/work/gs_ds_ctrl4b" "$CO/rfdetr.parquet" "[bbox_detector,reid,track,pitch]" \
      modules/pitch=pnlcalib modules/calibration=pnlcalib state.save_file="$CO/stage1.pklz"
  [ -s "$CO/state.pklz" ] || gs "$CO/intra.mp4" "$W/work/gs_ds_ctrl4b" "$CO/rfdetr.parquet" \
      "[calibration,jersey_number_detect,tracklet_agg,team,team_side]" modules/pitch=pnlcalib modules/calibration=pnlcalib \
      state.load_file="$CO/stage1.pklz" state.save_file="$CO/state.pklz"
  echo '{"predictions": []}' > "$CO/no_actions.json"
  $PY "$R/summarise.py" "$CO/state.pklz" "$CO/rfdetr.parquet" "$CO/no_actions.json" "$CO" --fps 25 > /dev/null
  $PY "$C/metrics.py" "$CO/state.pklz" --fps 25 --label control_b_pnlcalib_strongsort_mmocr --rfdetr "$CO/rfdetr.parquet" \
      --clips "$CO/clips.json" --gt-dir "$W/sngs" --out "$O/control_b.json"
fi
log "E Qwen on the control tracks"
if [ ! -s "$O/control_b_qwen.json" ] && [ -s "$CO/tracks.parquet" ]; then
  [ -s "$CO/qwen.parquet" ] || "$W/envs/qwen/bin/python" "$C/qwen_numbers.py" "$CO/intra.mp4" "$CO/tracks.parquet" "$CO/qwen.parquet" \
      --model "$W/weights/qwen25vl7b" --clips "$CO/clips.json"
  $PY "$C/metrics.py" "$CO/state.pklz" --fps 25 --label control_b_qwen --qwen "$CO/qwen.parquet" \
      --clips "$CO/clips.json" --gt-dir "$W/sngs" --out "$O/control_b_qwen.json"
fi
cp "$CO/clips.json" "$O/control_b_clips.json"; log "rest2 done"
