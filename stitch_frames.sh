#!/bin/bash
pkill -9 sm64 2>/dev/null
pkill -9 python3 2>/dev/null
sleep 1

if [ ! -d /tmp/sm64frames ]; then
  echo "No /tmp/sm64frames directory"
  exit 1
fi

n=$(ls /tmp/sm64frames/frame_*.raw 2>/dev/null | wc -l)
echo "Frames: $n"

cd /tmp/sm64frames
for i in $(seq 0 $((n-1))); do
  cat "frame_$(printf "%06d" $i).raw"
done | ffmpeg -y -f rawvideo -pixel_format rgb24 -video_size 640x480 -framerate 30 -i pipe:0 -c:v libx264 -pix_fmt yuv420p /mnt/f/mario64ai/mario_gameplay.mp4

rm -rf /tmp/sm64frames
echo "Done: mario_gameplay.mp4"
