#!/bin/bash
# Record longer video using xvfb-run + x11grab (more reliable than frame dump)
set -e
MARIO64AI=/mnt/f/mario64ai
BUILD="$MARIO64AI/build/us_pc"
CAPTURE_SEC=120

cd "$MARIO64AI"
cp sm64-port/build/us_pc/sm64.us "$BUILD/sm64.us" 2>/dev/null || true
python3 record_agent_inputs.py 2>/dev/null
python3 json_to_inputs_bin.py
python3 prepend_boot_inputs.py
cp inputs_with_boot.bin "$BUILD/inputs.bin"

cd "$BUILD"
export GALLIUM_DRIVER=llvmpipe
export LIBGL_ALWAYS_SOFTWARE=1
# xvfb-run: sm64 renders, ffmpeg grabs in parallel
xvfb-run -a -s "-screen 0 640x480x24" bash -c "
  ./sm64.us &
  SM64_PID=\$!
  sleep 3
  ffmpeg -y -f x11grab -video_size 640x480 -framerate 30 -i \$DISPLAY -t $CAPTURE_SEC \
    -c:v libx264 -preset ultrafast -pix_fmt yuv420p \
    $MARIO64AI/mario_20M_policy.mp4
  kill \$SM64_PID 2>/dev/null || true
"
echo "Done: mario_20M_policy.mp4 ($CAPTURE_SEC seconds)"
