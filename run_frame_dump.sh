#!/bin/bash
# Run sm64 with frame dump, then stitch to video
set -e
MARIO64AI=/mnt/f/mario64ai
BUILD="$MARIO64AI/sm64-port/build/us_pc"

cd "$MARIO64AI"
cp inputs_with_boot.bin "$BUILD/inputs.bin"

pkill -9 sm64 2>/dev/null || true
rm -rf /tmp/sm64frames
mkdir -p /tmp/sm64frames
sleep 1

cd "$BUILD"
export GALLIUM_DRIVER=llvmpipe
export LIBGL_ALWAYS_SOFTWARE=1
# xvfb-run creates display automatically
xvfb-run -a -s "-screen 0 640x480x24" timeout 120 ./sm64.us || true

n=$(ls /tmp/sm64frames/frame_*.raw 2>/dev/null | wc -l)
echo "Frames dumped: $n"

if [ "$n" -gt 0 ]; then
  cd /tmp/sm64frames
  for i in $(seq 0 $((n-1))); do
    cat "frame_$(printf "%06d" $i).raw"
  done | ffmpeg -y -f rawvideo -pixel_format rgb24 -video_size 640x480 -framerate 30 -i pipe:0 -c:v libx264 -pix_fmt yuv420p -preset slow -crf 15 "$MARIO64AI/mario_20M_policy.mp4"
  rm -rf /tmp/sm64frames
  echo "Done: mario_20M_policy.mp4"
else
  echo "No frames - Xvfb may have failed"
fi
