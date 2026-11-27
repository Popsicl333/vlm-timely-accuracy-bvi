#!/bin/bash
# Download the SANPO left head-camera frames referenced by PAVE_val85 (public GCS bucket, no auth).
# Usage: bash scripts/download_sanpo.sh   (run from repo root; reads data/frame_list.txt)
set -u
BASE=https://storage.googleapis.com/gresearch/sanpo_dataset/v0/sanpo-real
fetch() {
  s=$1; i=$2; out=data/sanpo_frames/$s/$i.png
  [ -s "$out" ] && return 0
  mkdir -p data/sanpo_frames/$s
  curl -sSf --retry 4 --retry-delay 2 -o "$out.part" "$BASE/$s/camera_head/left/video_frames/$i.png" && mv "$out.part" "$out" || echo "FAIL $s $i"
}
export -f fetch; export BASE
cat data/frame_list.txt | xargs -P 8 -n 2 bash -c 'fetch "$0" "$1"'
