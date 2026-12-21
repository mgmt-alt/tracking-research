#!/usr/bin/env bash
# Delete the footage excerpt and outputs from the pod once they're copied back.
set -euo pipefail
rm -rf /workspace/input /workspace/output
echo "deleted /workspace/input and /workspace/output"
