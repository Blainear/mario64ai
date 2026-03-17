#!/bin/bash
# Run from WSL after: cp -r /mnt/f/mario64ai ~/mario64ai
# Updates sm64_path in the Linux copy to use native path (no /mnt/f/)
REPLACE="$HOME/mario64ai/build/us_pc/sm64.us"
sed -i "s|/mnt/f/mario64ai/build/us_pc/sm64.us|$REPLACE|" ~/mario64ai/sm64_rl_env.py
grep -A1 "self.sm64_path" ~/mario64ai/sm64_rl_env.py | head -3
