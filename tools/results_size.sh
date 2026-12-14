#!/usr/bin/env bash
# Summarize what is under results/ by type and size (to decide what goes into git and what into git LFS).
cd "$(dirname "$0")/.."
git lfs version 2>/dev/null || echo "git-lfs: not installed"
du -sh results/* 2>/dev/null
for ext in json log mp4 npz png txt; do
  n=$(find results -name "*.$ext" | wc -l)
  s=$(find results -name "*.$ext" -print0 | du -ch --files0-from=- 2>/dev/null | tail -1 | cut -f1)
  echo "$ext: $n files, $s"
done
echo "files over 20 MB:"; find results -size +20M -exec du -h {} + | head
