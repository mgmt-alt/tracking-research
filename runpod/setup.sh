#!/usr/bin/env bash
# Part 2 pod setup: clone the repos, build three environments, fetch weights,
# record versions. Run once inside tmux on a fresh pod:
#
#   bash /workspace/tracking-research/runpod/setup.sh
#
# Environments:
#   /workspace/envs/rfdetr               Python 3.11: rfdetr 1.13.2 (Apache-2.0), COCO weights
#   /workspace/repos/sn-gamestate/.venv  Python 3.9: sn-gamestate + tracklab 1.3.24 from its uv.lock,
#                                        PnLCalib, PRTReid, StrongSORT, MMOCR, ultralytics
#   /workspace/repos/T-DEED/.venv        Python 3.11: T-DEED, SoccerNet Ball checkpoint
# No SoccerNet video or dataset is downloaded: only code and model weights.
set -euo pipefail

W=/workspace
R=$W/tracking-research/runpod
mkdir -p "$W/repos" "$W/envs" "$W/input" "$W/output" "$W/work" "$W/weights"
export PATH="$HOME/.local/bin:$PATH"

apt-get update -qq && apt-get install -y -qq ffmpeg tmux git > /dev/null
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv

V=$W/versions.txt
: > "$V"
clone() {   # clone <owner/repo>, record the commit
  local r=$1 d=$W/repos/${1#*/}
  [ -d "$d" ] || git clone --depth 1 "https://github.com/$r.git" "$d"
  echo "$r $(git -C "$d" rev-parse HEAD) $(git -C "$d" log -1 --format=%cs)" >> "$V"
}
clone SoccerNet/sn-gamestate          # GPL-3.0; vendors PnLCalib (GPL-2.0-or-later) in plugins/calibration
clone arturxe2/T-DEED                 # GPL-3.0

# 1. RF-DETR
uv venv --python 3.11 "$W/envs/rfdetr"
uv pip install --python "$W/envs/rfdetr/bin/python" "rfdetr==1.13.2" opencv-python-headless pandas pyarrow
"$W/envs/rfdetr/bin/python" -c "import rfdetr; rfdetr.RFDETRLarge()"     # fetches the COCO checkpoint
echo "rfdetr $("$W/envs/rfdetr/bin/python" -c 'import importlib.metadata as m; print(m.version("rfdetr"))') (pypi)" >> "$V"

# 2. sn-gamestate + tracklab, exactly as sn-gamestate's lock file pins them, including
#    ultralytics (AGPL-3.0), which tracklab's tracker code imports. Its detector isn't used:
#    detection is RF-DETR. Acceptable here: personal, non-commercial, nothing distributed.
cd "$W/repos/sn-gamestate"
uv venv --python 3.9 .venv
uv export --frozen --no-hashes --no-dev --no-emit-project --format requirements-txt > "$W/work/sngs-requirements.txt"
uv pip install --python .venv/bin/python --no-deps -r "$W/work/sngs-requirements.txt"
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/python "$R/patches.py" .                                 # sn-gamestate fixes, see patches.py
uv pip install --python .venv/bin/python pip "pyarrow<18"           # parquet hand-offs (detections, summary)
.venv/bin/mim install "mmcv==2.0.1"                                      # per sn-gamestate README
SP=$(.venv/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
# plugins/calibration's pyproject leaves pnlcalib out of its packages, so its folder goes on the path
printf '%s\n%s\n%s\n' "$R/tracklab_ext" "$W/repos/sn-gamestate/plugins/calibration" "import trk_patches" > "$SP/tracking_research.pth"
.venv/bin/python - <<'EOF'
import importlib.metadata as m
import tracklab.wrappers, rfdetr_precomputed, sn_gamestate.calibration.pnlcalib, torch
print("tracklab", m.version("tracklab"), "ultralytics", m.version("ultralytics"), "torch", torch.__version__, "cuda", torch.cuda.is_available())
EOF
echo "ultralytics $(.venv/bin/python -c 'import importlib.metadata as m; print(m.version("ultralytics"))') (pypi, via sn-gamestate uv.lock; AGPL-3.0)" >> "$V"
echo "tracklab $(.venv/bin/python -c 'import importlib.metadata as m; print(m.version("tracklab"))') (pypi, via sn-gamestate uv.lock)" >> "$V"

# 3. T-DEED (action spotting)
cd "$W/repos/T-DEED"
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python opencv-python-headless SoccerNet wandb gdown
# Checkpoints: the Google Drive folder linked from T-DEED's README. Only the
# SoccerNet Ball challenge checkpoint is used.
.venv/bin/gdown --folder "https://drive.google.com/drive/folders/1sxZalU_hCwL8ITZCU9VqSWE8dB94lJty" -O "$W/weights/tdeed" || true
for m in SoccerNetBall_challenge2 SoccerNetBall_challenge1; do
  ck=$(find "$W/weights/tdeed" -path "*$m*" -name "checkpoint_best.pt" | head -1)
  if [ -n "$ck" ]; then
    mkdir -p "checkpoints/SoccerNetBall/$m"
    cp "$ck" "checkpoints/SoccerNetBall/$m/checkpoint_best.pt"
    echo "$m" > "$W/work/tdeed_model"
    echo "T-DEED checkpoint $m $(sha256sum "$ck" | cut -c1-16)" >> "$V"
    break
  fi
done
[ -f "$W/work/tdeed_model" ] || { echo "T-DEED SoccerNet Ball checkpoint not found in $W/weights/tdeed: download it by hand (README link) into checkpoints/SoccerNetBall/<model>/"; exit 1; }

echo "setup done; versions:"
cat "$V"
