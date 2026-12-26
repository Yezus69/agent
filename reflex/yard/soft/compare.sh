#!/bin/bash
# What yard/stage.py starts in place of its twin: the same game, drawn by our renderer.
args=()
for a in "$@"; do
	if [ "$a" = --headless ]; then
		args+=(--display-driver soft --rendering-driver dummy --audio-driver Dummy --script "$(dirname "$(realpath "$0")")/compare.gd")
	else
		args+=("$a")
	fi
done
exec "${YARD_SOFT:-/home/yezus/agent/runs/lab/worlds/20261223/engine/yardgodot_soft}" "${args[@]}"
