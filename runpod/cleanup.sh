#!/usr/bin/env bash
# Delete all footage-derived files from the pod once the outputs are copied back.
# Run it even if the demo failed part-way. Then terminate the pod in the RunPod
# console, which deletes its volume too.
set -euo pipefail
W=/workspace
rm -rf "$W/input" "$W/output" "$W"/work/gamestate* "$W/work/stage1.pklz" "$W/work/excerpt_25.mp4" "$W/work/excerpt_intra.mp4" \
       "$W/repos/T-DEED/inference_output" "$W/repos/sn-gamestate/tmp" "$W/repos/sn-gamestate/outputs"
left=$(find "$W" -type f \( -iname "*.mp4" -o -iname "*.pklz" \) -not -path "*/.venv/*" -not -path "*/envs/*" | head)
if [ -n "$left" ]; then echo "still on the pod:"; echo "$left"; exit 1; fi
echo "no footage or outputs left on the pod"
