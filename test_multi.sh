#!/bin/bash
cd ~/mario64ai

pkill -9 sm64.us 2>/dev/null
pkill -9 Xvfb 2>/dev/null
sleep 2

for i in $(seq 0 11); do
    PORT=$((7654+i))
    DISP=$((100+i))
    Xvfb :$DISP -screen 0 320x240x24 -ac +extension GLX >/dev/null 2>&1 &
    sleep 0.3
done
sleep 1

for i in $(seq 0 11); do
    PORT=$((7654+i))
    DISP=$((100+i))
    DISPLAY=:$DISP SM64_RL_PORT=$PORT ./build/us_pc/sm64.us >/tmp/sm64_$i.log 2>&1 &
    sleep 0.3
done

echo "Waiting for SM64 instances..."
sleep 5
echo "SM64 count: $(pgrep -c sm64.us)"

python3 /mnt/f/mario64ai/test_multi_crash.py

echo "SM64 count after: $(pgrep -c sm64.us 2>/dev/null || echo 0)"
for i in $(seq 0 11); do
    if [ -s /tmp/sm64_$i.log ]; then
        echo "--- sm64_$i ---"
        tail -5 /tmp/sm64_$i.log
    fi
done
