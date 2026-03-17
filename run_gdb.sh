#!/bin/bash
# Run crash test under GDB to find exact crash location.
# Install GDB first: sudo apt-get install -y gdb
cd "$(dirname "$0")"
gdb -batch -ex "run" -ex "bt" -ex "info registers" -ex "quit" --args python3 crash_test.py 2>&1
