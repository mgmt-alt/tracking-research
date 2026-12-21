#!/usr/bin/env bash
# Part 2 pod setup: clone the repos, build their environments, record the commits.
# Written, not yet run. Read each repo's README at the recorded commit before
# relying on a step marked "per README".
set -euo pipefail

W=/workspace
mkdir -p "$W/repos" "$W/input" "$W/output" "$W/weights"
cd "$W/repos"

apt-get update -qq && apt-get install -y -qq ffmpeg tmux git-lfs > /dev/null
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

clone() {   # clone <owner/repo>, record the commit
  local r=$1 d=${1#*/}
  [ -d "$d" ] || git clone --depth 1 "https://github.com/$r.git" "$d"
  echo "$r $(git -C "$d" rev-parse HEAD) $(git -C "$d" log -1 --format=%cs)" >> "$W/versions.txt"
}

: > "$W/versions.txt"
clone SoccerNet/sn-gamestate          # GPL-3.0
clone TrackingLaboratory/tracklab     # MIT
clone arturxe2/T-DEED                 # GPL-3.0
clone roboflow/rf-detr                # Apache-2.0

# sn-gamestate + tracklab (calibration, re-id, tracking, shirt numbers): per README
cd "$W/repos/sn-gamestate"
uv venv --python 3.9 .venv           # per README: check the Python version it pins
source .venv/bin/activate
uv pip install -e . -e ../tracklab
uv pip install "rfdetr==1.*"          # Apache-2.0 sizes only (nano, small, medium, base, large); never rfdetr[plus]
# mmcv/mmocr for shirt numbers: per README (openmim)
deactivate

# T-DEED (action spotting): per README
cd "$W/repos/T-DEED"
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
deactivate

# Weights. sn-gamestate downloads its own on first run into its model folders.
# T-DEED: the SoccerNet Ball Action Spotting checkpoint linked from its README goes in $W/weights/tdeed/.
# Never download SoccerNet videos or datasets.

echo "done; commits in $W/versions.txt"
cat "$W/versions.txt"
