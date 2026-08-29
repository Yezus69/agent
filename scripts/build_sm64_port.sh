#!/usr/bin/env bash
# Build and attest the native SM64 RL artifacts on Apple Silicon macOS.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/build_sm64_port.sh [options]

Options:
  --mode MODE       pix, human, strict, rl, or all (default: pix)
  --version VERSION us, jp, eu, or sh (default: us)
  --baserom PATH    copy and validate this legal ROM before building
  --no-auto-find    do not search common locations for a matching ROM
  --jobs N          parallel build jobs (default: all logical CPUs)
  -h, --help        show this help

Every variant is rebuilt from a clean native build directory. The source and
builder repositories must both be clean, and the native checkout must be the
pinned RL commit.
EOF
}

die() {
    printf 'build_sm64_port.sh: %s\n' "$*" >&2
    exit 1
}

require_command() {
    command -v "$1" >/dev/null 2>&1 \
        || die "required command is unavailable: $1"
}

sha1_file() {
    shasum -a 1 "$1" | awk '{ print tolower($1) }'
}

sha256_file() {
    shasum -a 256 "$1" | awk '{ print tolower($1) }'
}

script_dir=$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_root=$(CDPATH='' cd -- "$script_dir/.." && pwd -P)
port_root="$repo_root/extern/sm64-port"
output_root="$repo_root/binaries"
telem_patch="$script_dir/patches/rl_telem_v1.patch"
macos_patch="$script_dir/patches/rl_macos_native.patch"
frame_patch="$script_dir/patches/rl_frame_640x360.patch"
required_native_revision=0eea99a990c3dbb29ea9911dd0f17e8f0a126661

mode=pix
version=us
baserom=""
auto_find=1
jobs=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            [[ $# -ge 2 ]] || die "--mode requires a value"
            mode=$2
            shift 2
            ;;
        --version)
            [[ $# -ge 2 ]] || die "--version requires a value"
            version=$2
            shift 2
            ;;
        --baserom)
            [[ $# -ge 2 ]] || die "--baserom requires a path"
            baserom=$2
            shift 2
            ;;
        --no-auto-find)
            auto_find=0
            shift
            ;;
        --jobs|-j)
            [[ $# -ge 2 ]] || die "$1 requires a value"
            jobs=$2
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown argument: $1"
            ;;
    esac
done

case "$mode" in
    pix|human|strict|rl|all) ;;
    *) die "unsupported mode '$mode' (expected pix, human, strict, rl, or all)" ;;
esac

case "$version" in
    us)
        expected_rom_sha1=9bef1128717f958171a4afac3ed78ee2bb4e86ce
        ;;
    jp)
        expected_rom_sha1=8a20a5c83d6ceb0f0506cfc9fa20d8f438cafe51
        ;;
    eu)
        expected_rom_sha1=4ac5721683d0e0b6bbb561b58a71740845dcea9
        ;;
    sh)
        expected_rom_sha1=3f319ae697533a255a1003d09202379d78d5a2e0
        ;;
    *)
        die "unsupported version '$version' (expected us, jp, eu, or sh)"
        ;;
esac

[[ $(uname -s) == Darwin ]] || die "this wrapper requires macOS"
[[ $(uname -m) == arm64 ]] || die "this wrapper requires Apple Silicon (arm64)"

for command_name in git make python3 shasum sysctl sdl2-config xcrun clang \
    objdump xxd install grep; do
    require_command "$command_name"
done

if [[ -z "$jobs" ]]; then
    jobs=$(sysctl -n hw.ncpu)
fi
case "$jobs" in
    ''|*[!0-9]*) die "--jobs must be a positive integer" ;;
esac
(( jobs > 0 )) || die "--jobs must be a positive integer"

[[ -d "$port_root/.git" || -f "$port_root/.git" ]] \
    || die "native checkout is missing: $port_root"
[[ -f "$telem_patch" ]] || die "tracked TELEMv1 patch is missing: $telem_patch"
[[ -f "$macos_patch" ]] \
    || die "tracked macOS native patch is missing: $macos_patch"
[[ -f "$frame_patch" ]] \
    || die "tracked 640x360 framebuffer patch is missing: $frame_patch"

telem_relative=${telem_patch#"$repo_root/"}
macos_relative=${macos_patch#"$repo_root/"}
frame_relative=${frame_patch#"$repo_root/"}
git -C "$repo_root" ls-files --error-unmatch "$telem_relative" >/dev/null 2>&1 \
    || die "TELEMv1 patch is not tracked by the builder repository"
git -C "$repo_root" ls-files --error-unmatch "$macos_relative" >/dev/null 2>&1 \
    || die "macOS native patch is not tracked by the builder repository"
git -C "$repo_root" ls-files --error-unmatch "$frame_relative" >/dev/null 2>&1 \
    || die "640x360 framebuffer patch is not tracked by the builder repository"

native_revision=$(git -C "$port_root" rev-parse --verify 'HEAD^{commit}') \
    || die "native source revision is unavailable"
[[ "$native_revision" == "$required_native_revision" ]] \
    || die "native source must be $required_native_revision (found $native_revision)"

if [[ -n $(git -C "$port_root" status --porcelain --untracked-files=all) ]]; then
    git -C "$port_root" status --short --untracked-files=all >&2
    die "native source is dirty; restore the pinned clean checkout first"
fi

builder_revision=$(git -C "$repo_root" rev-parse --verify 'HEAD^{commit}') \
    || die "builder source revision is unavailable"
case "$builder_revision" in
    *[!0-9a-fA-F]*|'') die "builder source revision is malformed" ;;
esac
if [[ ${#builder_revision} -ne 40 && ${#builder_revision} -ne 64 ]]; then
    die "builder source revision is malformed"
fi

if [[ -n $(git -C "$repo_root" status --porcelain --untracked-files=all \
        --ignore-submodules=none) ]]; then
    git -C "$repo_root" status --short --untracked-files=all \
        --ignore-submodules=none >&2
    die "builder source is dirty; commit or remove every change before an evidence build"
fi

builder_script_sha256=$(sha256_file "${BASH_SOURCE[0]}")

applied_patches=()
manifest_tmp=""

cleanup() {
    cleanup_status=$?
    cleanup_failed=0
    trap - EXIT HUP INT TERM
    set +e

    if [[ -n "$manifest_tmp" && -f "$manifest_tmp" ]]; then
        rm -f -- "$manifest_tmp"
    fi

    cleanup_index=$((${#applied_patches[@]} - 1))
    while (( cleanup_index >= 0 )); do
        cleanup_patch=${applied_patches[$cleanup_index]}
        if ! git -C "$port_root" apply --reverse --check \
                --whitespace=nowarn "$cleanup_patch"; then
            printf 'build_sm64_port.sh: cannot validate cleanup for %s\n' \
                "$cleanup_patch" >&2
            cleanup_failed=1
        elif ! git -C "$port_root" apply --reverse --whitespace=nowarn \
                "$cleanup_patch"; then
            printf 'build_sm64_port.sh: failed to reverse %s\n' \
                "$cleanup_patch" >&2
            cleanup_failed=1
        fi
        cleanup_index=$((cleanup_index - 1))
    done

    if (( cleanup_failed != 0 )); then
        exit 1
    fi
    exit "$cleanup_status"
}

trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

apply_build_patch() {
    patch_path=$1
    patch_label=$2

    if git -C "$port_root" apply --reverse --check \
            --whitespace=nowarn "$patch_path" 2>/dev/null; then
        die "$patch_label is already applied despite the clean-source gate"
    fi
    if ! git -C "$port_root" apply --check \
            --whitespace=nowarn "$patch_path"; then
        die "$patch_label is not cleanly applicable to $required_native_revision"
    fi
    git -C "$port_root" apply --whitespace=nowarn "$patch_path"
    applied_patches+=("$patch_path")
}

# TELEMv1 extends the bundled protocol-v4 source. The Darwin patch is authored
# against that exact intermediate tree and must remain second in this stack.
apply_build_patch "$telem_patch" "TELEMv1 patch"
apply_build_patch "$macos_patch" "macOS native patch"
apply_build_patch "$frame_patch" "640x360 framebuffer patch"

grep -Fqx '#define RL_FRAME_MAX_W 640' "$port_root/src/pc/rl_bridge.c" \
    || die "640x360 framebuffer patch did not establish its width bound"
grep -Fqx '#define RL_FRAME_MAX_H 360' "$port_root/src/pc/rl_bridge.c" \
    || die "640x360 framebuffer patch did not establish its height bound"

expected_rom="$port_root/baserom.$version.z64"

rom_matches() {
    [[ -f "$1" ]] && [[ $(sha1_file "$1") == "$expected_rom_sha1" ]]
}

if [[ -n "$baserom" ]]; then
    [[ -f "$baserom" ]] || die "supplied ROM does not exist: $baserom"
    rom_matches "$baserom" \
        || die "supplied ROM does not match the expected SM64 $version SHA-1"
    if [[ $(CDPATH='' cd -- "$(dirname -- "$baserom")" && pwd -P)/$(basename -- "$baserom") \
          != "$expected_rom" ]]; then
        cp -f -- "$baserom" "$expected_rom"
    fi
fi

if ! rom_matches "$expected_rom" && (( auto_find != 0 )); then
    rom_names=(
        "baserom.$version.z64"
        "sm64.$version.z64"
        "Super Mario 64.z64"
        "Super Mario 64 (USA).z64"
    )
    rom_roots=("$port_root" "$repo_root" "$PWD" "$repo_root/extern")
    if [[ -n ${HOME:-} ]]; then
        rom_roots+=("$HOME/Downloads" "$HOME/Desktop" "$HOME/Documents")
    fi

    found_rom=""
    for rom_root in "${rom_roots[@]}"; do
        [[ -d "$rom_root" ]] || continue
        for rom_name in "${rom_names[@]}"; do
            rom_candidate="$rom_root/$rom_name"
            if rom_matches "$rom_candidate"; then
                found_rom=$rom_candidate
                break 2
            fi
        done
    done
    if [[ -n "$found_rom" && "$found_rom" != "$expected_rom" ]]; then
        printf 'Found matching baserom: %s\n' "$found_rom"
        cp -f -- "$found_rom" "$expected_rom"
    fi
fi

rom_matches "$expected_rom" \
    || die "missing a legal SM64 $version baserom at $expected_rom"

mkdir -p -- "$output_root"

# Stabilize locale-sensitive host tools and Darwin archive timestamps.
export LC_ALL=C
export TZ=UTC
export ZERO_AR_DATE=1
export COPYFILE_DISABLE=1

built_executable="$port_root/build/${version}_pc/sm64.$version"
built_launcher="$port_root/build/${version}_pc/sm64-darwin-noaslr"
built_tags=()

build_variant() {
    variant_tag=$1
    strict_rl=0
    gfx_dummy=0
    open_gl=1
    case "$variant_tag" in
        strict) strict_rl=1 ;;
        rl)
            gfx_dummy=1
            open_gl=0
            ;;
    esac

    printf 'Building native variant: %s\n' "$variant_tag"
    (
        cd "$port_root"
        # Command-line values outrank ambient make variables. Clearing the
        # recursive flag channels also prevents MAKEFLAGS=-n/-k from staging
        # stale or partial bytes under a valid-looking capability manifest.
        unset MAKEFLAGS MFLAGS GNUMAKEFLAGS
        make clean
        make VERSION="$version" TARGET_N64=0 TARGET_WEB=0 \
            TARGET_WINDOWS=0 TARGET_LINUX=0 TARGET_MACOS=1 \
            HOST_OS=Darwin OS= COMPILER=gcc NOEXTRACT=0 RL_TELEM=1 \
            STRICT_RL="$strict_rl" ENABLE_GFX_DUMMY="$gfx_dummy" \
            ENABLE_OPENGL="$open_gl" ENABLE_DX11=0 ENABLE_DX12=0 \
            'OPT_FLAGS=-O2 -DRL_TELEM=1' -j"$jobs"
    )

    [[ -x "$built_executable" ]] \
        || die "expected native output was not found: $built_executable"
    install -m 0755 "$built_executable" \
        "$output_root/sm64.$version.$variant_tag"
    built_tags+=("$variant_tag")
}

case "$mode" in
    pix)
        build_variant pix
        ;;
    human)
        build_variant human
        ;;
    strict)
        build_variant strict
        ;;
    rl)
        build_variant rl
        ;;
    all)
        build_variant pix
        install -m 0755 "$output_root/sm64.$version.pix" \
            "$output_root/sm64.$version.human"
        built_tags+=(human)
        build_variant strict
        build_variant rl
        ;;
esac

[[ -x "$built_launcher" ]] \
    || die "expected Darwin launcher was not found: $built_launcher"
install -m 0755 "$built_launcher" "$output_root/sm64-darwin-noaslr"
launcher_sha256=$(sha256_file "$output_root/sm64-darwin-noaslr")

manifest_path="$output_root/manifest.json"
manifest_tmp="$output_root/.manifest.json.$$.tmp"
generated_utc=$(date -u '+%Y-%m-%dT%H:%M:%SZ')

python3 - "$manifest_tmp" "$output_root" "$version" "$generated_utc" \
    "$native_revision" "$builder_revision" "$builder_script_sha256" \
    "$launcher_sha256" "${built_tags[@]}" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

(
    manifest_path,
    output_root,
    version,
    generated_utc,
    native_revision,
    builder_revision,
    builder_script_sha256,
    launcher_sha256,
    *tags,
) = sys.argv[1:]

root = Path(output_root)
artifacts = []
for tag in tags:
    artifact_path = root / f"sm64.{version}.{tag}"
    digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    artifacts.append(
        {
            "tag": tag,
            "file": artifact_path.name,
            "sha256": digest,
            "protocol": 2,
            "pixels": tag != "rl",
            "renderer": "dummy" if tag == "rl" else "opengl",
            "strict_build": tag == "strict",
            "savestate": tag != "strict",
            "realtime": tag != "rl",
            "rt_protocol": 0 if tag == "rl" else 4,
            "telemetry": "TELEMv1",
            "telem_bytes": 24,
            "seed_handshake": True,
        }
    )

manifest = {
    "version": 4,
    "game_version": version,
    "generated_utc": generated_utc,
    "source_revision": native_revision.lower(),
    "source_clean": True,
    "builder_source_revision": builder_revision.lower(),
    "builder_source_clean": True,
    "builder_script_sha256": builder_script_sha256.lower(),
    "launcher": {
        "file": "sm64-darwin-noaslr",
        "platform": "darwin",
        "sha256": launcher_sha256.lower(),
    },
    "artifacts": artifacts,
}

Path(manifest_path).write_text(
    json.dumps(manifest, indent=2, ensure_ascii=True) + "\n",
    encoding="utf-8",
)
PY

mv -f -- "$manifest_tmp" "$manifest_path"
manifest_tmp=""

printf 'Build complete: %s\n' "$output_root"
