#!/bin/bash
# alive.sh <run dir>: exit 0 while a scripts/play.py process for that run is alive (Windows PID lookup, not MSYS)
wmic process where "name='python.exe'" get CommandLine /format:csv 2>/dev/null | grep -q -- "--run $1 "
