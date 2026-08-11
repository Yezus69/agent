"""CONTRACT — the overnight harness (Asav's mandate 2026-08-07: "i
have wasted lot of time on overnight runs and most of them to date
are essentially useless"). Design rules, in order of importance:

 1. THE CONSUMER RUNS FIRST: --rehearsal executes the ENTIRE pipeline
    (label -> feature-cache -> train -> gate -> report) at 1/100 scale
    and writes a code-hashed pass marker. The real run REFUSES to
    start without a marker matching the current code hash.
 2. HALT LOUDLY, NEVER SILENTLY DEGRADE: labeling quality alarms
    (parse-fail, degenerate NONE-rate, cell collapse) and a llama
    watchdog with bounded retries raise; any raise writes
    overnight-FAILED.json with the reason and kills llama.
 3. RESUMABLE: labels are append-only with a done-set; a crash loses
    at most 500 calls; rerunning continues.
 4. THE MORNING DELIVERABLE IS A GATED DETECTOR, not labels: stages
    T+G run automatically after L; overnight-report.json carries the
    D-COL/D-VIS verdicts (bars in point_distill.py, pre-registered).
 5. Zero fleet: this job touches llama + stored frames + one 4090.
    STOP file: runs/phase1c/STOP (honored between calls, resumable).

Run:  .venv/Scripts/python.exe scripts/core/overnight1.py --rehearsal
      .venv/Scripts/python.exe scripts/core/overnight1.py --run
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import point_distill as PD  # noqa: E402

P1C = REPO / "runs" / "phase1c"
D = P1C / "distill"
LOGF = None


def log(msg: str) -> None:
    line = f"[overnight {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOGF:
        LOGF.write(line + "\n")
        LOGF.flush()


def code_hash() -> str:
    h = hashlib.sha256()
    for f in ("point_distill.py", "overnight1.py", "features.py",
              "vlm.py", "judge.py"):
        h.update((REPO / "scripts" / "core" / f).read_bytes())
    return h.hexdigest()[:16]


def kill_llama() -> None:
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process | Where-Object { $_.Name "
             "-match 'llama' } | ForEach-Object { $_ | "
             "Invoke-CimMethod -MethodName Terminate | Out-Null }"],
            capture_output=True, timeout=30)
    except Exception:
        pass


def preflight(rehearsal: bool) -> dict:
    import torch
    checks = {}
    free_gb = shutil.disk_usage(REPO).free / 2**30
    checks["disk_free_gb"] = round(free_gb, 1)
    assert free_gb >= 20, f"disk {free_gb:.0f} GB < 20"
    names = [torch.cuda.get_device_name(i)
             for i in range(torch.cuda.device_count())]
    checks["gpus"] = names
    assert sum("4090" in n for n in names) >= 2, "need two 4090s"
    inv = PD.frame_inventory(rehearsal=rehearsal)
    checks["frames"] = len(inv)
    assert len(inv) >= (300 if rehearsal else 30_000), "inventory thin"
    PD.D.mkdir(parents=True, exist_ok=True)
    with (PD.D / ".writetest").open("a") as f:
        f.write("ok\n")
    (PD.D / ".writetest").unlink()
    assert not (P1C / "STOP").exists(), "STOP file present"
    if not rehearsal:
        marker = PD.D / "rehearsal-pass.json"
        assert marker.exists(), "NO REHEARSAL MARKER — run --rehearsal"
        m = json.loads(marker.read_text())
        assert m["code_hash"] == code_hash(), \
            "code changed since rehearsal — re-run --rehearsal"
        checks["rehearsal_marker"] = m["date"]
    # llama up + one probe call
    from judge import ensure_server
    from vlm import LlamaVLM
    ensure_server(PD.D / "llama-server.log")
    vlm = LlamaVLM(thinking=False)
    k, p = sorted(inv.items())[0]
    t0 = time.time()
    reply = vlm.vqa(str(p), PD.POINT_PROMPT.format(
        thing=PD.CLASSES[0]), max_new_tokens=8, salt="preflight")
    checks["probe_call_s"] = round(time.time() - t0, 2)
    checks["probe_reply"] = reply[:20]
    assert reply, "empty VLM reply"
    log(f"preflight OK: {checks}")
    return checks


def main() -> int:
    global LOGF
    rehearsal = "--rehearsal" in sys.argv
    if not rehearsal and "--run" not in sys.argv:
        print("pass --rehearsal or --run")
        return 2
    PD.D.mkdir(parents=True, exist_ok=True)
    LOGF = (PD.D / ("rehearsal.log" if rehearsal
                    else "overnight.log")).open("a", encoding="ascii")
    t0 = time.time()
    try:
        checks = preflight(rehearsal)
        inv = PD.frame_inventory(rehearsal=rehearsal)
        if rehearsal:
            # rehearsal labels live in a scratch dir so the real run
            # starts clean
            scratch = P1C / "distill-rehearsal"
            if scratch.exists():
                shutil.rmtree(scratch)
            scratch.mkdir(parents=True)
            PD.D = scratch
        stats = PD.stage_label(inv, log, rehearsal=rehearsal)
        log(f"stage L done: {stats}")
        from harness import pick_4090
        device = pick_4090()
        PD.stage_feats(inv, device, log)
        report = PD.stage_train_gate(device, log, rehearsal=rehearsal)
        report["label_stats"] = stats
        report["preflight"] = checks
        report["wall_h"] = round((time.time() - t0) / 3600, 2)
        out = PD.D / ("rehearsal-report.json" if rehearsal
                      else "overnight-report.json")
        out.write_text(json.dumps(report, indent=1), encoding="ascii")
        log(f"DONE: pass={report['pass']} D_COL={report['D_COL']} "
            f"D_VIS={report['D_VIS']} ({report['wall_h']} h)")
        if rehearsal:
            (P1C / "distill" / "rehearsal-pass.json").write_text(
                json.dumps({"code_hash": code_hash(),
                            "date": time.strftime("%Y-%m-%d %H:%M"),
                            "pipeline_completed": True,
                            "small_n_numbers": {
                                "D_COL": report["D_COL"],
                                "D_VIS": report["D_VIS"]}},
                           indent=1), encoding="ascii")
            log("rehearsal marker written")
        return 0
    except Exception as err:
        (PD.D / "overnight-FAILED.json").write_text(json.dumps({
            "error": str(err), "trace": traceback.format_exc()[-3000:],
            "at": time.strftime("%Y-%m-%d %H:%M"),
            "wall_h": round((time.time() - t0) / 3600, 2)}, indent=1),
            encoding="ascii")
        log(f"FAILED LOUDLY: {err}")
        return 1
    finally:
        kill_llama()
        log("llama killed")


if __name__ == "__main__":
    raise SystemExit(main())
