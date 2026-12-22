#!/usr/bin/env bash
# Model comparison run (runpod/comparison-plan.md, the cheapest set). Inside tmux:
#
#   bash /workspace/tracking-research/runpod/compare/run_compare.sh
#
# Inputs (uploaded from the laptop to /workspace/input):
#   excerpt_19646997.mp4 (+ .sha256)  the NPL excerpt, as in the first run
#   npl_state.pklz, npl_rfdetr.parquet, npl_tracks.parquet   the first run's outputs
# and /workspace/sngs from setup_compare.sh (control.mp4, clips.json, ground truth).
#
# Stages (each skipped when its output exists, so a rerun resumes):
#   0 NPL first run, scored with metrics.py (baseline, no GPU)
#   A control: the first run's pipeline, unchanged, on 8 SoccerNet clips; scored against ground truth
#   B NBJW calibration on the NPL excerpt (pitch + calibration re-run from the saved state)
#   C BoT-SORT on the NPL excerpt (re-tracks the saved detections)
#   D Qwen2.5-VL-7B shirt numbers on the NPL excerpt's tracks
#   E Qwen2.5-VL-7B on the control's tracks, to check its reading against ground truth
# Only metrics and derived tables come back; footage, frames and SoccerNet data are
# deleted at the end (cleanup at the bottom).
set -uo pipefail

W=/workspace
R=$W/tracking-research/runpod
C=$R/compare
I=$W/input
O=$W/output/compare
SG=$W/repos/sn-gamestate
PY=$SG/.venv/bin/python
mkdir -p "$O" "$W/work"
T=$O/times.txt
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$T"; }

gs() {   # gs <video> <dataset dir> <rfdetr parquet> <pipeline> <extra hydra overrides...>
  local vid=$1 ds=$2 rf=$3 pipe=$4; shift 4
  (cd "$SG" && .venv/bin/tracklab -cn soccernet \
    dataset=youtube dataset.video_path="$vid" dataset.dataset_path="$ds" \
    dataset.eval_set=val dataset.nvid=-1 eval_tracking=False \
    modules/bbox_detector=rfdetr_precomputed modules.bbox_detector.path="$rf" \
    modules.bbox_detector.batch_size=256 \
    visualization.save_videos=False "pipeline=$pipe" "$@" \
    hydra.run.dir="$W/work/gs_$RANDOM" "hydra.searchpath=[file://$R/configs]")
}
intra() { [ -s "$2" ] || ffmpeg -v error -y -i "$1" -c:v libx264 -preset veryfast -crf 16 -g 1 -keyint_min 1 -vsync 0 -an "$2"; }

(cd "$I" && sha256sum -c excerpt_19646997.mp4.sha256) || exit 1
NPL_INTRA=$W/work/excerpt_intra.mp4          # same path as the first run: the saved state refers to it
intra "$I/excerpt_19646997.mp4" "$NPL_INTRA"

log "0 NPL first run, scored"
[ -s "$O/npl_firstrun.json" ] || $PY "$C/metrics.py" "$I/npl_state.pklz" --fps 30 --label npl_firstrun \
  --rfdetr "$I/npl_rfdetr.parquet" --out "$O/npl_firstrun.json" > /dev/null

log "B NBJW calibration on the NPL excerpt"
if [ ! -s "$O/npl_nbjw.json" ]; then
  gs "$NPL_INTRA" "$W/work/gs_ds_nbjw" "$I/npl_rfdetr.parquet" "[bbox_detector,pitch,calibration]" \
      modules/pitch=nbjw_calib modules/calibration=nbjw_calib state.save_file="$W/work/npl_nbjw.pklz" \
  && $PY "$C/metrics.py" "$W/work/npl_nbjw.pklz" --fps 30 --label npl_nbjw --out "$O/npl_nbjw.json" > /dev/null
fi

log "C BoT-SORT on the NPL excerpt"
if [ ! -s "$O/npl_botsort.json" ]; then
  gs "$NPL_INTRA" "$W/work/gs_ds_botsort" "$I/npl_rfdetr.parquet" "[bbox_detector,track]" \
      modules/pitch=pnlcalib modules/calibration=pnlcalib modules/track=bot_sort state.save_file="$W/work/npl_botsort.pklz" \
  && $PY "$C/metrics.py" "$W/work/npl_botsort.pklz" --fps 30 --label npl_botsort --out "$O/npl_botsort.json" > /dev/null
fi

log "A control: SoccerNet clips through the unchanged pipeline"
CV=$W/sngs/control.mp4; CI=$W/work/control_intra.mp4; CO=$W/work/ctrl
mkdir -p "$CO"
while tmux has-session -t rfctrl 2>/dev/null; do sleep 10; done
if [ ! -s "$O/control.json" ] && [ -f "$W/sngs/.done" ]; then
  [ -s "$CO/rfdetr.parquet" ] || "$W/envs/rfdetr/bin/python" "$R/detect_rfdetr.py" "$CV" "$CO/rfdetr.parquet" --size large --threshold 0.25
  intra "$CV" "$CI"
  [ -s "$CO/stage1.pklz" ] || gs "$CI" "$W/work/gs_ds_ctrl" "$CO/rfdetr.parquet" "[bbox_detector,reid,track,pitch]" \
      modules/pitch=pnlcalib modules/calibration=pnlcalib state.save_file="$CO/stage1.pklz"
  [ -s "$CO/state.pklz" ] || gs "$CI" "$W/work/gs_ds_ctrl" "$CO/rfdetr.parquet" \
      "[calibration,jersey_number_detect,tracklet_agg,team,team_side]" modules/pitch=pnlcalib modules/calibration=pnlcalib \
      state.load_file="$CO/stage1.pklz" state.save_file="$CO/state.pklz"
  echo '{"predictions": []}' > "$CO/no_actions.json"
  $PY "$R/summarise.py" "$CO/state.pklz" "$CO/rfdetr.parquet" "$CO/no_actions.json" "$CO" --fps 25 > /dev/null
  $PY "$C/metrics.py" "$CO/state.pklz" --fps 25 --label control_pnlcalib_strongsort_mmocr --rfdetr "$CO/rfdetr.parquet" \
      --clips "$W/sngs/clips.json" --gt-dir "$W/sngs" --out "$O/control.json"
fi

log "D Qwen2.5-VL-7B shirt numbers on the NPL tracks"
if [ ! -s "$O/npl_qwen.json" ]; then
  [ -s "$O/npl_qwen.parquet" ] || "$W/envs/qwen/bin/python" "$C/qwen_numbers.py" "$I/excerpt_19646997.mp4" "$I/npl_tracks.parquet" \
      "$O/npl_qwen.parquet" --model "$W/weights/qwen25vl7b"
  $PY "$C/metrics.py" "$I/npl_state.pklz" --fps 30 --label npl_qwen --qwen "$O/npl_qwen.parquet" --out "$O/npl_qwen.json" > /dev/null
fi

log "E Qwen2.5-VL-7B on the control tracks (against ground truth)"
if [ ! -s "$O/control_qwen.json" ] && [ -s "$CO/tracks.parquet" ]; then
  [ -s "$CO/qwen.parquet" ] || "$W/envs/qwen/bin/python" "$C/qwen_numbers.py" "$CV" "$CO/tracks.parquet" "$CO/qwen.parquet" \
      --model "$W/weights/qwen25vl7b" --clips "$W/sngs/clips.json"
  $PY "$C/metrics.py" "$CO/state.pklz" --fps 25 --label control_qwen --qwen "$CO/qwen.parquet" \
      --clips "$W/sngs/clips.json" --gt-dir "$W/sngs" --out "$O/control_qwen.json" > /dev/null
fi

cp "$W/versions.txt" "$O/" 2>/dev/null
cp "$W/sngs/clips.json" "$O/control_clips.json" 2>/dev/null
log "done: $(ls "$O" | tr '\n' ' ')"
