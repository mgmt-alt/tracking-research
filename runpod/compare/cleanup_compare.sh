#!/usr/bin/env bash
# After the outputs are copied back: delete the excerpt, every copy of it, the
# SoccerNet clips and ground truth, and all intermediate state from the pod.
set -u
W=/workspace
rm -rf "$W/input" "$W/sngs" "$W/work" "$W/output" "$W"/repos/sn-gamestate/tmp
ls -la "$W"
