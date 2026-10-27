#!/bin/bash
# Builds the strict SM64 bridge binary for Linux (headless OpenGL through EGL, TELEMv2, real-time protocol v6)
# from extern/sm64-port and records it in binaries/manifest.json.
set -euo pipefail
A=$(cd "$(dirname "$0")/.." && pwd)
P=$A/extern/sm64-port
V=${VERSION:-us}
[ "$(sha1sum "$P/baserom.$V.z64" | cut -c1-40)" = "$(cut -c1-40 "$P/sm64.$V.sha1")" ] || { echo "baserom.$V.z64 is missing or not the $V ROM"; exit 1; }
make -C "$P" VERSION=$V ENABLE_EGL=1 STRICT_RL=1 RL_TELEM=2 -j"${JOBS:-$(nproc)}"
mkdir -p "$A/binaries"
cp "$P/build/${V}_pc/sm64.$V" "$A/binaries/sm64.$V.strict"
python3 - "$A/binaries/sm64.$V.strict" "$V" "$(git -C "$P" rev-parse HEAD)" "$(git -C "$P" status --porcelain | wc -l)" <<'PY'
import datetime, hashlib, json, pathlib, sys
exe, version, revision, dirty = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]) > 0
sha = hashlib.sha256(exe.read_bytes()).hexdigest()
manifest = {"version": 6, "game_version": version, "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "source_revision": revision, "source_clean": not dirty,
            "artifacts": [{"tag": "strict", "file": exe.name, "sha256": sha, "protocol": 2, "pixels": True, "renderer": "egl", "strict_build": True, "savestate": False,
                           "realtime": True, "rt_protocol": 6, "telemetry": "TELEMv2", "telem_bytes": 64, "seed_handshake": True}]}
(exe.parent / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
print(exe, sha[:16], "source", revision[:10], "dirty" if dirty else "clean")
PY
