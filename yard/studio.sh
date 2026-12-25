#!/bin/bash
# A room of one's own for whoever builds a game: the same project, with its own play/ folder and its own caches.
# yard/studio.sh <name>   -> prints the folder
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
runs=/home/yezus/agent/runs/lab/worlds/20261223
room=$runs/studio/$1
mkdir -p "$room/play"
cp -n "$here/games/project.godot" "$room/project.godot" || true
for part in yard kit CONTRACT.md; do ln -sfn "$here/games/$part" "$room/$part"; done
ln -sfn "$runs/lib_built" "$room/lib"
echo "$room"
