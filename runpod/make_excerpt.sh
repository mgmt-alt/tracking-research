#!/usr/bin/env bash
# On the laptop: cut the Part 2 excerpt from the local match file.
#
#   bash runpod/make_excerpt.sh "<path to the local match .mp4>"
#
# Match: NPL Men's NSW, Manly United FC v St George City FA (fixture 19646997).
# Excerpt: video 1:03:40-1:07:40 (3820-4060 s), 4 minutes around Manly's goal
# (corner at about 31:12 on the match clock, goal at about 31:19, score graphic
# changes at 1:06:41). Re-encoded so it starts on a keyframe; audio dropped, so
# no commentary goes to the server or into the published clip.
set -euo pipefail
SRC=${1:?path to the local match file}
START=3820
DUR=240
OUT=data/part2/excerpt_19646997.mp4
mkdir -p data/part2
ffmpeg -v error -y -ss "$START" -i "$SRC" -t "$DUR" -an \
  -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -r 30 "$OUT"
ffprobe -v error -show_entries format=duration:stream=width,height,r_frame_rate -of compact "$OUT"
(cd "$(dirname "$OUT")" && sha256sum "$(basename "$OUT")") | tee "$OUT.sha256"
