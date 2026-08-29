param(
    [ValidateSet("pix", "rl", "human", "strict", "all")]
    [string]$Mode = "pix",
    [ValidateSet("us", "jp", "eu", "sh")]
    [string]$Version = "us",
    [string]$Baserom = "",
    [switch]$NoAutoFindBaserom,
    [switch]$Incremental,
    [int]$Jobs = [Environment]::ProcessorCount
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PortRoot = Join-Path $RepoRoot "extern\sm64-port"
$OutputRoot = Join-Path $RepoRoot "binaries"
$Bash = "C:\msys64\usr\bin\bash.exe"
$NativeSafetyPatch = Join-Path $PSScriptRoot "patches\rl_bridge_boot_controller.patch"
$RtFifoPatch = Join-Path $PSScriptRoot "patches\rl_rt_action_fifo.patch"
$RtTaskSignalPatch = Join-Path $PSScriptRoot "patches\rl_rt_task_signal.patch"
$NoAttractDemoPatch = Join-Path $PSScriptRoot "patches\rl_no_attract_demo.patch"
$TelemV1Patch = Join-Path $PSScriptRoot "patches\rl_telem_v1.patch"
$Frame640Patch = Join-Path $PSScriptRoot "patches\rl_frame_640x360.patch"
$BuildModeMarker = Join-Path $OutputRoot ".last-native-build-mode"

function Get-CleanGitRevision([string]$Path, [string]$Label) {
    $Revision = (& git -C $Path rev-parse --verify HEAD 2>$null).Trim()
    if ($LASTEXITCODE -ne 0 -or $Revision -notmatch '^[0-9a-fA-F]{40,64}$') {
        throw "$Label revision is unavailable or malformed."
    }
    $DirtyRows = @(& git -C $Path status --porcelain --untracked-files=all)
    if ($LASTEXITCODE -ne 0) {
        throw "Could not inspect $Label source status."
    }
    if ($DirtyRows.Count -ne 0) {
        throw "$Label source is dirty; commit or remove every tracked/untracked change before an evidence build."
    }
    return $Revision.ToLowerInvariant()
}

function Test-GitPatch([string]$Path, [string]$Patch, [switch]$Reverse) {
    $Arguments = @("-C", $Path, "apply")
    if ($Reverse) {
        $Arguments += "--reverse"
    }
    $Arguments += @("--check", $Patch)
    $PreviousErrorActionPreference = $ErrorActionPreference
    try {
        # A failed check is the probe's normal false result. PowerShell 7 can
        # otherwise promote git's diagnostic stderr to a terminating error.
        $ErrorActionPreference = "Continue"
        & git @Arguments 2>$null
        return $LASTEXITCODE -eq 0
    } finally {
        $ErrorActionPreference = $PreviousErrorActionPreference
    }
}

if (!(Test-Path -LiteralPath $Bash)) {
    throw "MSYS2 bash was not found at $Bash. Install MSYS2 MinGW first."
}
if ($Jobs -lt 1) {
    throw "Jobs must be positive."
}
if ($Incremental -and $Mode -eq "all") {
    throw "-Incremental requires one build mode; different renderer flags need clean builds."
}
if ($Incremental) {
    $ExpectedModeMarker = "$Version`:$Mode"
    $ActualModeMarker = if (Test-Path -LiteralPath $BuildModeMarker -PathType Leaf) {
        (Get-Content -LiteralPath $BuildModeMarker -Raw).Trim()
    } else {
        ""
    }
    if ($ActualModeMarker -ne $ExpectedModeMarker) {
        throw "Incremental native build mode is unpinned or changed " +
            "(expected '$ExpectedModeMarker', found '$ActualModeMarker'). " +
            "Run the mode once without -Incremental so stale renderer flags " +
            "cannot be mislabeled in the capability manifest."
    }
}

# The bridge can emit observations during boot/area transitions, and LOADB
# must never replace the receiving process's renderer/window handles. Recognize
# the *complete* tracked patch with git's reverse check; checking one fixed line
# is insufficient because it can silently accept a partially patched tree.
$BridgeSource = Join-Path $PortRoot "src\pc\rl_bridge.c"
$D3D11Source = Join-Path $PortRoot "src\pc\gfx\gfx_direct3d11.cpp"
$DxgiSource = Join-Path $PortRoot "src\pc\gfx\gfx_dxgi.cpp"
$GfxPcSource = Join-Path $PortRoot "src\pc\gfx\gfx_pc.c"
$BehaviorScriptSource = Join-Path $PortRoot "src\engine\behavior_script.c"
$BehaviorScriptHeader = Join-Path $PortRoot "src\engine\behavior_script.h"
$ControllerHeader = Join-Path $PortRoot "include\PR\os_cont.h"
$NativeSafetySources = @($BridgeSource, $D3D11Source, $DxgiSource, $GfxPcSource)
$MissingNativeSources = @(
    $NativeSafetySources | Where-Object {
        !(Test-Path -LiteralPath $_ -PathType Leaf)
    }
)
if ($MissingNativeSources.Count -ne 0) {
    throw "Native safety source is missing: $($MissingNativeSources -join ', ')"
}
if (!(Test-Path -LiteralPath $NativeSafetyPatch -PathType Leaf)) {
    throw "Tracked native safety patch is missing: $NativeSafetyPatch"
}
if (!(Test-Path -LiteralPath $RtFifoPatch -PathType Leaf)) {
    throw "Tracked real-time FIFO patch is missing: $RtFifoPatch"
}
if (!(Test-Path -LiteralPath $RtTaskSignalPatch -PathType Leaf)) {
    throw "Tracked real-time task-signal patch is missing: $RtTaskSignalPatch"
}
if (!(Test-Path -LiteralPath $NoAttractDemoPatch -PathType Leaf)) {
    throw "Tracked no-attract-demo patch is missing: $NoAttractDemoPatch"
}
if (!(Test-Path -LiteralPath $TelemV1Patch -PathType Leaf)) {
    throw "Tracked TELEMv1 patch is missing: $TelemV1Patch"
}
if (!(Test-Path -LiteralPath $Frame640Patch -PathType Leaf)) {
    throw "Tracked 640x360 framebuffer patch is missing: $Frame640Patch"
}
if (!(Test-Path -LiteralPath $BehaviorScriptSource -PathType Leaf) -or
    !(Test-Path -LiteralPath $BehaviorScriptHeader -PathType Leaf)) {
    throw "Native behavior RNG source/header required by TELEMv1 is missing."
}
if (!(Test-Path -LiteralPath $ControllerHeader -PathType Leaf)) {
    throw "Native controller ABI header is missing."
}

# Capture provenance while both repositories still describe their checked-in
# inputs. Applying the tracked native patches below is an expected build step
# and must not make a clean checkout fail its own evidence gate.
$NativeSourceRevision = Get-CleanGitRevision $PortRoot "Native"
$BuilderSourceRevision = Get-CleanGitRevision $RepoRoot "Builder repository"

$NativeSafetyAppliedByBuild = $false
$RtFifoAppliedByBuild = $false
$RtTaskSignalAppliedByBuild = $false
$NoAttractDemoAppliedByBuild = $false
$TelemV1AppliedByBuild = $false
$Frame640AppliedByBuild = $false
try {

& git -C $PortRoot apply --reverse --check $NativeSafetyPatch 2>$null
$NativeSafetyPatchApplied = $LASTEXITCODE -eq 0
if (!$NativeSafetyPatchApplied) {
    & git -C $PortRoot apply --check $NativeSafetyPatch 2>$null
    if ($LASTEXITCODE -ne 0) {
        throw "Native safety patch is neither fully applied nor cleanly applicable; refusing a partial/diverged source tree."
    }
    & git -C $PortRoot apply $NativeSafetyPatch
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to apply native safety patch."
    }
    $NativeSafetyAppliedByBuild = $true
}

# Protocol v3 replaces the lossy latest-action slot with an exact bounded FIFO.
# Protocol v4 then extends only the server frame header with sealed sparse task
# state. Since the latter changes v3 constants in place, recognize the final
# patch first; otherwise build the ordered v1 -> v3 -> v4 stack.
& git -C $PortRoot apply --reverse --check $RtTaskSignalPatch 2>$null
$RtTaskSignalPatchApplied = $LASTEXITCODE -eq 0
if (!$RtTaskSignalPatchApplied) {
    & git -C $PortRoot apply --reverse --check $RtFifoPatch 2>$null
    $RtFifoPatchApplied = $LASTEXITCODE -eq 0
    if (!$RtFifoPatchApplied) {
        & git -C $PortRoot apply --check $RtFifoPatch 2>$null
        if ($LASTEXITCODE -ne 0) {
            throw "Real-time FIFO patch is neither fully applied nor cleanly applicable."
        }
        & git -C $PortRoot apply $RtFifoPatch
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to apply real-time FIFO patch."
        }
        $RtFifoAppliedByBuild = $true
    }
    & git -C $PortRoot apply --check $RtTaskSignalPatch 2>$null
    if ($LASTEXITCODE -ne 0) {
        throw "Real-time task-signal patch is neither fully applied nor cleanly applicable."
    }
    & git -C $PortRoot apply $RtTaskSignalPatch
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to apply real-time task-signal patch."
    }
    $RtTaskSignalAppliedByBuild = $true
}

# A pixel learner may not absorb SM64's prerecorded title-screen controller
# demo as if it were its own experience. The bridge build freezes only that
# idle timer and exposes demo/credits state solely to post-hoc verification.
& git -C $PortRoot apply --reverse --check $NoAttractDemoPatch 2>$null
$NoAttractDemoPatchApplied = $LASTEXITCODE -eq 0
if (!$NoAttractDemoPatchApplied) {
    & git -C $PortRoot apply --check $NoAttractDemoPatch 2>$null
    if ($LASTEXITCODE -ne 0) {
        throw "No-attract-demo patch is neither fully applied nor cleanly applicable."
    }
    & git -C $PortRoot apply $NoAttractDemoPatch
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to apply no-attract-demo patch."
    }
    $NoAttractDemoAppliedByBuild = $true
}

# TELEMv1 is applied last because its bridge hunks build on the complete
# controller/RT patch stack. It adds the fixed 24-byte little-endian tail and
# the one-shot native seed handshake without exposing either to actor JSON.
$TelemV1PatchApplied = Test-GitPatch $PortRoot $TelemV1Patch -Reverse
if (!$TelemV1PatchApplied) {
    if (!(Test-GitPatch $PortRoot $TelemV1Patch)) {
        throw "TELEMv1 patch is neither fully applied nor cleanly applicable."
    }
    & git -C $PortRoot apply $TelemV1Patch
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to apply TELEMv1 patch."
    }
    $TelemV1AppliedByBuild = $true
}

# The learner's high-resolution observation is a genuine 640x360 native
# framebuffer. Grow every bounded command/RT backing store together; accepting
# only the launcher-side window override would otherwise yield rejected frames.
$Frame640PatchApplied = Test-GitPatch $PortRoot $Frame640Patch -Reverse
if (!$Frame640PatchApplied) {
    if (!(Test-GitPatch $PortRoot $Frame640Patch)) {
        throw "640x360 framebuffer patch is neither fully applied nor cleanly applicable."
    }
    & git -C $PortRoot apply $Frame640Patch
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to apply 640x360 framebuffer patch."
    }
    $Frame640AppliedByBuild = $true
}

# Keep this explicit postcondition even after git accepts the patch.  It makes
# the independent boot-, transition-, camera-, and perception-safety
# requirements reviewable and prevents an accidentally weakened replacement
# patch from passing the build wrapper.
$BridgeSafetySentinels = [ordered]@{
    "canonical MarioState" = 'gMarioState == &gMarioStates[0]'
    "loaded current area" = 'gCurrentArea != NULL'
    "matching MarioState area" = 'gMarioState->area == gCurrentArea'
    "non-null Mario object" = 'gMarioState->marioObj != NULL'
    "matching live Mario object" = 'gMarioState->marioObj == gMarioObject'
    "stable player-one controller" = 'struct Controller *controller = &gControllers[0];'
    "neutral camera telemetry" = 'int cam_yaw = 0;'
    "perception requires valid MarioState" = 'm != NULL && env_flag_enabled("SM64_RL_PERCEPTION")'
    "explicit MarioState validity" = '\"mario_valid\":%s'
    "explicit demo activity" = '\"demo_active\":%s'
    "explicit credits activity" = '\"credits_active\":%s'
    "failure-only RT abort drain" = 'rl_rt_abort_and_drain_transmit(client, &state)'
    "discard staged frame on RT abort" = 'state->staged_valid = 0;'
    "RT protocol v4" = '#define RL_RT_VERSION 4'
    "bounded RT action FIFO" = 'action_queue[RL_RT_ACTION_QUEUE_CAPACITY]'
    "four-action RT FIFO" = '#define RL_RT_ACTION_QUEUE_CAPACITY 4'
    "contiguous RT action sequence" = 'action.sequence != state->last_received_action_sequence + 1'
    "explicit RT FIFO overflow failure" = 'real-time action queue overflow'
    "atomic RT terminal action kind" = '#define RL_RT_KIND_TERMINAL_ACTION 4'
    "initial RT ARM record kind" = '#define RL_RT_KIND_ARM 5'
    "atomic RT terminal assignment" = 'state->terminal_action_sequence = action.sequence;'
    "terminal-action RT drain" = 'rl_rt_drain_through_terminal_frame(client, &state)'
    "initial-batch RT synchronization" = 'while (!state.clock_armed)'
    "RT clock starts only after ARM" = 'state.clock_started = 1;'
    "ARM ends pre-clock receive drain" = 'Do not consume post-ARM bytes before rl_run_realtime marks'
    "RTSTART terminal kind" = '\"terminal_action_kind\":4'
    "RTSTART ARM kind" = '\"arm_kind\":5'
    "RTSTART clock contract" = '\"clock_start\":\"armed_action_batch\"'
    "RTSTART FIFO capacity" = '\"action_queue_capacity\":'
    "sealed RT star count" = 'meta.star_count = rl_rt_star_count()'
    "sealed monotonic RT progress count" = 'meta.progress_count = rl_rt_progress_count()'
    "sealed RT judge flags" = 'meta.judge_flags = (rl_rt_complete()'
    "TELEMv1 fixed byte count" = '#define RL_TELEM_BYTES 24'
    "TELEMv1 capability" = '\"telem\":\"TELEMv1\"'
    "TELEMv1 byte capability" = '\"telem_bytes\":24'
    "required seed capability" = '\"seed_required\":true'
    "one-shot seed latch" = 'bool seeded = false;'
    "full u32 seed storage" = 'uint32_t seed = 0;'
    "full u32 seed range" = 'parsed_seed > UINT32_MAX'
    "full u32 seed text width" = 'seed_end - (line + 5) > 10'
    "full u32 seed conversion" = 'seed = (uint32_t)parsed_seed;'
    "full u32 seed acknowledgment format" = '\"seed\":%llu'
    "full u32 seed acknowledgment value" = '(unsigned long long)seed'
    "native seed delivery" = 'random_seed((u16)seed);'
    "native seed declaration include" = '#include "engine/behavior_script.h"'
    "TELEMv1 command reply classifier" = 'rl_command_has_telem_reply(const char *line)'
    "TELEMv1 error reply tail" = 'rl_send_command_line(client, line'
    "opaque TELEMv1 transmit" = 'rl_send_telem_v1(client)'
    "TELEMv1 reserved byte" = 'wire[9] = 0;'
    "640-wide native framebuffer" = '#define RL_FRAME_MAX_W 640'
    "360-high native framebuffer" = '#define RL_FRAME_MAX_H 360'
}
$BridgeText = Get-Content -LiteralPath $BridgeSource -Raw
$MissingBridgeSafety = @(
    $BridgeSafetySentinels.GetEnumerator() |
        Where-Object { !$BridgeText.Contains($_.Value) } |
        ForEach-Object { $_.Key }
)
if ($MissingBridgeSafety.Count -ne 0) {
    throw "Native bridge safety postcondition failed; missing: $($MissingBridgeSafety -join ', ')."
}

$TelemSeedSentinels = [ordered]@{
    "RNG seed implementation" = @($BehaviorScriptSource, 'void random_seed(u16 seed)')
    "RNG seed declaration" = @($BehaviorScriptHeader, 'void random_seed(u16 seed);')
}
$MissingTelemSeedSafety = @(
    $TelemSeedSentinels.GetEnumerator() |
        Where-Object {
            $SourceText = Get-Content -LiteralPath $_.Value[0] -Raw
            !$SourceText.Contains($_.Value[1])
        } |
        ForEach-Object { $_.Key }
)
if ($MissingTelemSeedSafety.Count -ne 0) {
    throw "Native TELEMv1 seed postcondition failed; missing: $($MissingTelemSeedSafety -join ', ')."
}

$ControllerDefines = [ordered]@{
    "CONT_A" = "0x8000"
    "CONT_B" = "0x4000"
    "CONT_G" = "0x2000"
    "CONT_START" = "0x1000"
    "CONT_E" = "0x0008"
    "CONT_D" = "0x0004"
    "CONT_C" = "0x0002"
    "CONT_F" = "0x0001"
    "A_BUTTON" = "CONT_A"
    "B_BUTTON" = "CONT_B"
    "Z_TRIG" = "CONT_G"
    "START_BUTTON" = "CONT_START"
    "U_CBUTTONS" = "CONT_E"
    "D_CBUTTONS" = "CONT_D"
    "L_CBUTTONS" = "CONT_C"
    "R_CBUTTONS" = "CONT_F"
}
$ControllerHeaderText = Get-Content -LiteralPath $ControllerHeader -Raw
$MissingControllerAbi = @(
    $ControllerDefines.GetEnumerator() |
        Where-Object {
            $Name = [regex]::Escape($_.Key)
            $Value = [regex]::Escape($_.Value)
            $ControllerHeaderText -cnotmatch "(?m)^\s*#define\s+$Name\s+$Value\s*$"
        } |
        ForEach-Object { "$($_.Key)=$($_.Value)" }
)
if ($MissingControllerAbi.Count -ne 0) {
    throw "Native controller ABI postcondition failed; missing: $($MissingControllerAbi -join ', ')."
}

$TitleSource = Join-Path $PortRoot "src\menu\title_screen.c"
$TitleText = Get-Content -LiteralPath $TitleSource -Raw
if (!$TitleText.Contains('level == LEVEL_NONE && rl_bridge_enabled()')) {
    throw "Native title-screen teacher-data guard is missing."
}

# Cross-process savestates intentionally restore game .data/.bss. Every live
# GPU/window object reachable on the pix renderer must therefore reside in the
# excluded .rlstate section of the receiving process.
$RendererSafetySentinels = [ordered]@{
    "D3D11 section attribute header" = @($D3D11Source, '#include "../rl_state.h"')
    "D3D11 device aggregate" = @($D3D11Source, '} d3d RL_NOSAVE;')
    "D3D11 capture texture" = @($D3D11Source, 'd3d_capture_staging RL_NOSAVE;')
    "D3D11 QPC epoch" = @($D3D11Source, 'static LARGE_INTEGER last_time RL_NOSAVE;')
    "DXGI section attribute header" = @($DxgiSource, '#include "../rl_state.h"')
    "DXGI process aggregate" = @($DxgiSource, '} dxgi RL_NOSAVE;')
    "DXGI fast-mode cache" = @($DxgiSource, 'rl_dxgi_fast_cached RL_NOSAVE = -1;')
    "live graphics dimensions" = @($GfxPcSource, 'gfx_current_dimensions RL_NOSAVE;')
    "live window dispatch" = @($GfxPcSource, 'gfx_wapi RL_NOSAVE;')
    "live renderer dispatch" = @($GfxPcSource, 'gfx_rapi RL_NOSAVE;')
}
$MissingRendererSafety = @(
    $RendererSafetySentinels.GetEnumerator() |
        Where-Object {
            $SourceText = Get-Content -LiteralPath $_.Value[0] -Raw
            !$SourceText.Contains($_.Value[1])
        } |
        ForEach-Object { $_.Key }
)
if ($MissingRendererSafety.Count -ne 0) {
    throw "Native renderer safety postcondition failed; missing: $($MissingRendererSafety -join ', ')."
}

$ExpectedSha1 = @{
    "jp" = "8A20A5C83D6CEB0F0506CFC9FA20D8F438CAFE51"
    "us" = "9BEF1128717F958171A4AFAC3ED78EE2BB4E86CE"
    "eu" = "4AC5721683D0E0B6BBB561B58A71740845DCEEA9"
    "sh" = "3F319AE697533A255A1003D09202379D78D5A2E0"
}

function Test-BaseromMatch([string]$Path) {
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) {
        return $false
    }
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA1).Hash.ToUpperInvariant() `
        -eq $ExpectedSha1[$Version]
}

function Find-Baserom {
    $Names = @("baserom.$Version.z64", "sm64.$Version.z64", "Super Mario 64.z64")
    $Roots = @($PortRoot, $RepoRoot, (Get-Location).Path,
               (Join-Path $HOME "Downloads"), (Join-Path $HOME "Desktop"),
               (Join-Path $HOME "Documents")) |
        Where-Object { Test-Path -LiteralPath $_ } | Select-Object -Unique
    foreach ($Root in $Roots) {
        foreach ($Name in $Names) {
            $Candidate = Join-Path $Root $Name
            if (Test-BaseromMatch $Candidate) { return (Resolve-Path $Candidate).Path }
        }
    }
    return ""
}

$ExpectedRom = Join-Path $PortRoot "baserom.$Version.z64"
if ($Baserom) {
    if (!(Test-BaseromMatch $Baserom)) {
        throw "The supplied ROM does not match the expected SM64 $Version SHA-1."
    }
    Copy-Item -LiteralPath $Baserom -Destination $ExpectedRom -Force
}
if (!(Test-BaseromMatch $ExpectedRom) -and !$NoAutoFindBaserom) {
    $Found = Find-Baserom
    if ($Found) {
        Write-Host "Found matching baserom: $Found"
        Copy-Item -LiteralPath $Found -Destination $ExpectedRom -Force
    }
}
if (!(Test-BaseromMatch $ExpectedRom)) {
    throw "Missing a legal SM64 $Version baserom at $ExpectedRom."
}

function Convert-ToMsysPath([string]$Path) {
    $Full = (Resolve-Path -LiteralPath $Path).Path
    return "/$($Full.Substring(0, 1).ToLowerInvariant())$($Full.Substring(2).Replace('\', '/'))"
}

$MsysPort = Convert-ToMsysPath $PortRoot
$BuiltExe = Join-Path $PortRoot "build\$($Version)_pc\sm64.$Version.exe"
New-Item -ItemType Directory -Path $OutputRoot -Force | Out-Null
$BuilderScriptSha256 = (Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()
$BuiltTags = [System.Collections.Generic.List[string]]::new()

function Invoke-Build([string]$Tag, [string]$ExtraFlags, [bool]$Clean) {
    $CleanCommand = if ($Clean) { "make clean >/dev/null 2>&1 || true; " } else { "" }
    $Command = "export PATH=/mingw64/bin:/usr/bin:`$PATH; export OS=Windows_NT; " +
        "cd '$MsysPort'; $CleanCommand" +
        "make VERSION=$Version RL_TELEM=1 " +
        "OPT_FLAGS='-O2 -DRL_TELEM=1' $ExtraFlags -j$Jobs"
    & $Bash -lc $Command
    if ($LASTEXITCODE -ne 0) {
        throw "Native $Tag build failed with exit code $LASTEXITCODE."
    }
    if (!(Test-Path -LiteralPath $BuiltExe -PathType Leaf)) {
        throw "Expected build output was not found: $BuiltExe"
    }
    Copy-Item -LiteralPath $BuiltExe `
        -Destination (Join-Path $OutputRoot "sm64.$Version.$Tag.exe") -Force
    $BuiltTags.Add($Tag)
}

switch ($Mode) {
    "pix" { Invoke-Build "pix" "" (!$Incremental) }
    "human" { Invoke-Build "human" "" (!$Incremental) }
    "rl" { Invoke-Build "rl" "ENABLE_GFX_DUMMY=1" (!$Incremental) }
    "strict" { Invoke-Build "strict" "STRICT_RL=1" (!$Incremental) }
    "all" {
        Invoke-Build "pix" "" $true
        Copy-Item -LiteralPath (Join-Path $OutputRoot "sm64.$Version.pix.exe") `
            -Destination (Join-Path $OutputRoot "sm64.$Version.human.exe") -Force
        $BuiltTags.Add("human")
        Invoke-Build "strict" "STRICT_RL=1" $true
        Invoke-Build "rl" "ENABLE_GFX_DUMMY=1" $true
    }
}

# A consumer must not infer capabilities from a filename.  Record only the
# artifacts built in this invocation; a full `-Mode all` manifest therefore
# describes one internally consistent source revision.
$Artifacts = @()
foreach ($Tag in $BuiltTags) {
    $Path = Join-Path $OutputRoot "sm64.$Version.$Tag.exe"
    $Artifacts += [ordered]@{
        tag = $Tag
        file = (Split-Path $Path -Leaf)
        sha256 = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
        protocol = 2
        pixels = ($Tag -ne "rl")
        renderer = $(if ($Tag -eq "rl") { "dummy" } else { "d3d11" })
        strict_build = ($Tag -eq "strict")
        savestate = ($Tag -ne "strict")
        realtime = ($Tag -ne "rl")
        rt_protocol = $(if ($Tag -eq "rl") { 0 } else { 4 })
        telemetry = "TELEMv1"
        telem_bytes = 24
        seed_handshake = $true
    }
}
$Manifest = [ordered]@{
    version = 4
    game_version = $Version
    generated_utc = [DateTime]::UtcNow.ToString("o")
    source_revision = $NativeSourceRevision
    source_clean = $true
    builder_source_revision = $BuilderSourceRevision
    builder_source_clean = $true
    builder_script_sha256 = $BuilderScriptSha256
    artifacts = $Artifacts
}
$ManifestPath = Join-Path $OutputRoot "manifest.json"
$ManifestTmp = "$ManifestPath.tmp"
$Manifest | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $ManifestTmp -Encoding utf8
Move-Item -LiteralPath $ManifestTmp -Destination $ManifestPath -Force

# make does not reliably rebuild every translation unit when renderer flags
# change. Pin the last single-mode configuration so a later incremental build
# can never label a stale dummy-renderer executable as a pixels artifact.
if ($Mode -ne "all") {
    "$Version`:$Mode" | Set-Content -LiteralPath $BuildModeMarker -Encoding ascii
} elseif (Test-Path -LiteralPath $BuildModeMarker) {
    Remove-Item -LiteralPath $BuildModeMarker -Force
}

Write-Host "Build complete: $OutputRoot"
} finally {
    $CleanupPatches = @(
        @($Frame640AppliedByBuild, $Frame640Patch),
        @($TelemV1AppliedByBuild, $TelemV1Patch),
        @($NoAttractDemoAppliedByBuild, $NoAttractDemoPatch),
        @($RtTaskSignalAppliedByBuild, $RtTaskSignalPatch),
        @($RtFifoAppliedByBuild, $RtFifoPatch),
        @($NativeSafetyAppliedByBuild, $NativeSafetyPatch)
    )
    foreach ($Cleanup in $CleanupPatches) {
        if (!$Cleanup[0]) {
            continue
        }
        & git -C $PortRoot apply --reverse --check $Cleanup[1] 2>$null
        if ($LASTEXITCODE -ne 0) {
            throw "Could not validate build-time native patch cleanup: $($Cleanup[1])"
        }
        & git -C $PortRoot apply --reverse $Cleanup[1]
        if ($LASTEXITCODE -ne 0) {
            throw "Could not restore native source after build: $($Cleanup[1])"
        }
    }
}
