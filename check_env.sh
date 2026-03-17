#!/bin/bash
SM64PID=$(pgrep sm64.us | head -1)
echo "SM64 PID=$SM64PID"
if [ -n "$SM64PID" ]; then
    tr '\0' '\n' < /proc/$SM64PID/environ | grep -iE 'display|cuda|omp|mkl|thread' | sort
fi
