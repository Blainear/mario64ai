#!/bin/bash
# Record agent gameplay: convert inputs, copy to build, run SM64 with Xvfb + ffmpeg capture

MARIO64AI=/mnt/f/mario64ai
BUILD="$MARIO64AI/build/us_pc"
CAPTURE_SEC=120

# 0. Use sm64-port build (has controller fix for boot sequence)
cp "$MARIO64AI/sm64-port/build/us_pc/sm64.us" "$BUILD/sm64.us" 2>/dev/null || true

# 1. Convert JSON -> inputs.bin, prepend boot sequence
cd "$MARIO64AI"
python3 record_agent_inputs.py 2>/dev/null
python3 json_to_inputs_bin.py
python3 prepend_boot_inputs.py

# 2. Copy inputs.bin (with boot) to build directory
cp "$MARIO64AI/inputs_with_boot.bin" "$BUILD/inputs.bin"
echo "Copied inputs to $BUILD/inputs.bin"

# 3. Kill any old Xvfb/ffmpeg
killall Xvfb 2>/dev/null || true
killall ffmpeg 2>/dev/null || true
sleep 1

# 4. Start virtual display (use :199 to avoid conflicts)
export DISPLAY=:199
Xvfb :199 -screen 0 640x480x24 &
sleep 1

# 5. Run SM64 first (reads inputs.bin, exits 2s after inputs end)
cd "$BUILD"
./sm64.us &
SM64_PID=$!
sleep 2

# 6. Run ffmpeg in FOREGROUND so it exits cleanly and writes moov atom
ffmpeg -y -f x11grab -video_size 640x480 -framerate 30 -i :199 -t $CAPTURE_SEC \
  -c:v libx264 -preset ultrafast -pix_fmt yuv420p \
  "$MARIO64AI/mario_20M_policy.mp4"

# 7. Cleanup
kill $SM64_PID 2>/dev/null || true
killall Xvfb 2>/dev/null || true

echo "Recording saved to $MARIO64AI/mario_20M_policy.mp4"
