#!/usr/bin/env bash
# Run Part 1 on all 7 DFL matches, one at a time.
#
#   bash pipeline/run_all.sh            # every match without a space.json yet
#   bash pipeline/run_all.sh J03WN1     # one match
#
# Each positions file (350-420 MB) is downloaded from the PySport mirror of the
# Sportec Open DFL dataset (CC BY 4.0), loaded with kloppy, and deleted with its
# chunks once tracking.parquet exists, so only one raw file is on disk at once.
set -euo pipefail
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
PYV=.venv-vaep/Scripts/python
MIRROR=https://huggingface.co/datasets/pysport/idsse-data/resolve/main
MATCHES=${*:-J03WMX J03WN1 J03WOH J03WOY J03WPY J03WQQ J03WR9}

for m in $MATCHES; do
  w=data/work/$m
  if [ -f "$w/space.json" ] && [ -f "$w/vaep_derived.parquet" ]; then echo "$m done"; continue; fi
  echo "=== $m $(date +%H:%M:%S)"
  if [ ! -f "$w/tracking.parquet" ]; then
    if ! ls data/raw/*positions_raw*"$m".xml >/dev/null 2>&1 && [ ! -d "$w/chunks" ]; then
      com=$(ls data/raw/*matchinformation*"$m".xml | sed -E 's/.*(DFL-COM-[0-9]+).*/\1/')
      f="DFL_04_03_positions_raw_observed_${com}_DFL-MAT-${m}.xml"
      curl -sSfL -o "data/raw/$f.part" "$MIRROR/$f"
      mv "data/raw/$f.part" "data/raw/$f"
    fi
    $PY pipeline/load.py "$m"
  fi
  rm -rf "$w/chunks"
  rm -f data/raw/*positions_raw*"$m".xml
  $PY pipeline/derive.py "$m"
  $PYV pipeline/vaep.py "$m"
  $PY pipeline/physical.py "$m"
  $PY pipeline/space.py "$m"
done
echo "all done $(date +%H:%M:%S)"
