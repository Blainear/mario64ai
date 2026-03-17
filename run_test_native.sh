#!/bin/bash
cd ~/mario64ai
pkill -f sm64.us 2>/dev/null || true
pkill -f Xvfb 2>/dev/null || true
sleep 1
Xvfb :100 -screen 0 320x240x24 -ac +extension GLX &>/dev/null &
sleep 2
python3 -u test_env.py 2>&1
