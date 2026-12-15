#!/usr/bin/env bash
# Extract still frames from an episode video at given times (seconds of episode time) into one contact sheet.
# Usage: bash tools/video_frames.sh results/videos/100183_GF.mp4 OUT.png 30 60 100 140 145
# Video time may differ from episode time if the video is sped up; check with ffprobe (duration vs. steps/10).
set -e
video=$1; out=$2; shift 2
tmp=$(mktemp -d)
i=0
for t in "$@"; do
  ffmpeg -loglevel error -ss "$t" -i "$video" -frames:v 1 -vf "scale=480:-1,drawtext=text='t=${t}s':x=8:y=8:fontsize=20:fontcolor=white:box=1:boxcolor=black" "$tmp/$(printf %02d $i).png"
  i=$((i+1))
done
ffmpeg -loglevel error -y -pattern_type glob -i "$tmp/*.png" -vf "tile=${i}x1" -frames:v 1 "$out"
rm -r "$tmp"
echo "wrote $out"
