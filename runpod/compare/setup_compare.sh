#!/usr/bin/env bash
# Model comparison: pod setup. Same RF-DETR and sn-gamestate environments as the
# first run (setup.sh, without T-DEED), plus a Qwen2.5-VL environment, plus the
# SoccerNet control clips. Run once inside tmux:
#
#   bash /workspace/tracking-research/runpod/compare/setup_compare.sh
#
# Network-bound steps (SoccerNet clips, Qwen environment and weights) run in the
# background while the sn-gamestate environment builds.
set -euo pipefail

W=/workspace
R=$W/tracking-research/runpod
C=$R/compare
mkdir -p "$W/repos" "$W/envs" "$W/input" "$W/output" "$W/work" "$W/weights" "$W/sngs"
export PATH="$HOME/.local/bin:$PATH"
log() { echo "[$(date +%H:%M:%S)] $*"; }

apt-get update -qq && apt-get install -y -qq ffmpeg tmux git > /dev/null
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv

V=$W/versions.txt
: > "$V"
[ -d "$W/repos/sn-gamestate" ] || git clone --depth 1 https://github.com/SoccerNet/sn-gamestate.git "$W/repos/sn-gamestate"
echo "SoccerNet/sn-gamestate $(git -C "$W/repos/sn-gamestate" rev-parse HEAD)" >> "$V"

# 1. RF-DETR (and remotezip, to fetch only the chosen SoccerNet clips)
log "rfdetr env"
uv venv -q --python 3.11 "$W/envs/rfdetr"
uv pip install -q --python "$W/envs/rfdetr/bin/python" "rfdetr==1.13.2" opencv-python-headless pandas pyarrow remotezip
"$W/envs/rfdetr/bin/python" -c "import rfdetr; rfdetr.RFDETRLarge()" > /dev/null

# 2. background: SoccerNet control clips, and the Qwen environment with its weights
log "background: SoccerNet clips, Qwen env and weights"
( "$W/envs/rfdetr/bin/python" "$C/fetch_sngs.py" "$W/sngs" --clips 8 --seed 0 > "$W/fetch_sngs.log" 2>&1 && echo ok > "$W/sngs/.done" ) &
(
  uv venv -q --python 3.11 "$W/envs/qwen"
  uv pip install -q --python "$W/envs/qwen/bin/python" torch torchvision --index-url https://download.pytorch.org/whl/cu124
  uv pip install -q --python "$W/envs/qwen/bin/python" "transformers==4.51.3" accelerate qwen-vl-utils pandas pyarrow \
      opencv-python-headless pillow "huggingface_hub[hf_transfer]"
  HF_HUB_ENABLE_HF_TRANSFER=1 "$W/envs/qwen/bin/python" -c "
from huggingface_hub import snapshot_download
print(snapshot_download('Qwen/Qwen2.5-VL-7B-Instruct', local_dir='$W/weights/qwen25vl7b', allow_patterns=['*.json','*.safetensors','*.txt','*.model','merges.txt','vocab.json']))"
  echo ok > "$W/envs/qwen/.done"
) > "$W/qwen_setup.log" 2>&1 &

# 3. sn-gamestate + tracklab, as sn-gamestate's lock file pins them (as setup.sh)
log "sn-gamestate env"
cd "$W/repos/sn-gamestate"
uv venv -q --python 3.9 .venv
uv export --frozen --no-hashes --no-dev --no-emit-project --format requirements-txt > "$W/work/sngs-requirements.txt"
uv pip install -q --python .venv/bin/python --no-deps -r "$W/work/sngs-requirements.txt"
uv pip install -q --python .venv/bin/python --no-deps -e .
.venv/bin/python "$R/patches.py" .
uv pip install -q --python .venv/bin/python pip "pyarrow<18" gdown
.venv/bin/mim install "mmcv==2.0.1"
SP=$(.venv/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
printf '%s\n%s\n%s\n' "$R/tracklab_ext" "$W/repos/sn-gamestate/plugins/calibration" "import trk_patches" > "$SP/tracking_research.pth"
.venv/bin/python - <<'EOF'
import importlib.metadata as m
import tracklab.wrappers, rfdetr_precomputed, sn_gamestate.calibration.pnlcalib, sn_gamestate.calibration.nbjw_calib, torch
print("tracklab", m.version("tracklab"), "torch", torch.__version__, "cuda", torch.cuda.is_available())
EOF
echo "tracklab $(.venv/bin/python -c 'import importlib.metadata as m; print(m.version("tracklab"))')" >> "$V"
echo "rfdetr $("$W/envs/rfdetr/bin/python" -c 'import importlib.metadata as m; print(m.version("rfdetr"))')" >> "$V"

# BoT-SORT's re-id weights (OSNet-IBN, MSMT17), from the link in tracklab's bot_sort.yaml
MD=$W/repos/sn-gamestate/pretrained_models
mkdir -p "$MD"
[ -s "$MD/osnet_ibn_x1_0_msmt17.pt" ] || .venv/bin/gdown -q "https://drive.google.com/uc?id=1vduhq5DpN2q1g4fYEZfPI17MJeh9qyrA" -O "$MD/osnet_ibn_x1_0_msmt17.pt" || true
ls -la "$MD/osnet_ibn_x1_0_msmt17.pt" || echo "WARNING: BoT-SORT re-id weights missing"

log "waiting for background jobs"
wait
[ -f "$W/sngs/.done" ] || { echo "SoccerNet fetch failed:"; tail -20 "$W/fetch_sngs.log"; exit 1; }
[ -f "$W/envs/qwen/.done" ] || { echo "Qwen setup failed:"; tail -20 "$W/qwen_setup.log"; exit 1; }
echo "transformers $("$W/envs/qwen/bin/python" -c 'import transformers; print(transformers.__version__)'); Qwen/Qwen2.5-VL-7B-Instruct" >> "$V"
cat "$W/sngs/clips.json" | head -30
log "setup done"
cat "$V"
