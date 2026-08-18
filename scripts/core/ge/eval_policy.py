"""Evaluate a policy from FRESH BOOTS, pixels only, and film it.

No savestates, no archive, no telemetry in the policy's input: boot,
reset-script to the world, then the policy acts from the 96px frame at
decision rate for a fixed budget. Native frames and evaluator-side
telemetry are recorded per decision; a control arm (--arm babble) runs
the same protocol with sticky random actions. The comparison
checkpoint-vs-babble, repeated as experience grows, is the
improvement-with-experience measurement.

Two checkpoint kinds are auto-detected: a BC PolicyNet (3-channel)
acts directly; a live-harmony Net (5/8-channel) runs SELF-DRIVE -- its
driver heads command its own command input every ~1.5 s, no VLM
anywhere. The self-drive arm is the entitlement test of NORTHSTAR's
bar: what the weights can do alone, from power-on.

Usage (the emulator fleet must be free -- one pool per machine):
  python scripts/core/ge/eval_policy.py --run runs/ge/main \
      --checkpoint runs/ge/main/bc/bc-latest.pt --out runs/ge/main/eval/<tag> \
      [--envs 4] [--ticks 1500] [--temperature 0.8] [--video]
  python scripts/core/ge/eval_policy.py --run runs/ge/main --arm babble ...
"""

from __future__ import annotations

import collections
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "core"))

from PIL import Image

from rl.adapter import GameState, load_adapter
from rl.config import Config
from rl.ring2 import Ring2Sample
from sm64rl.env.actions import FactoredAction
from sm64rl.env.env_pool import ControllerState
from sm64rl.env.eval_process_factory import (
    EvalSavestateEnvironmentPool, EvalSavestateSm64ProcessFactory)
from sm64rl.env.process_factory import BootLineageLedger
from sm64rl.env.telemetry import parse_telem_v1

from ge.babble import Babble
from ge.explore import (HEADS, NEUTRAL, NEUTRAL_IDX, Tap,
                        action_from_indices, jpg_bytes)


def log(message: str) -> None:
    print(f"[eval {time.strftime('%H:%M:%S')}] {message}", flush=True)


def downscale96(frame: np.ndarray) -> np.ndarray:
    image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
    return np.asarray(image.resize((96, 96), Image.BILINEAR), dtype=np.uint8)


def main(argv: list[str]) -> int:
    def arg(name: str, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    out = Path(arg("--out"))
    checkpoint = arg("--checkpoint")
    arm = arg("--arm", "bc" if checkpoint else "babble")
    n_envs = int(arg("--envs", 4))
    ticks = int(arg("--ticks", 1500))
    temperature = float(arg("--temperature", 0.8))
    seed = int(arg("--seed", 21))
    video = "--video" in argv
    out.mkdir(parents=True, exist_ok=True)

    config = Config()
    adapter = load_adapter(config.game)
    masked = set(adapter.policy_action_mask.keys())

    model = None
    net = None
    device = None
    if checkpoint:
        import torch
        torch.manual_seed(seed)   # a sampled policy is part of the
        # measurement: an unseeded eval cannot be reproduced, so two
        # runs of the same checkpoint were two different experiments
        # (audit 2026-08-18)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        blob = torch.load(checkpoint, map_location=device, weights_only=False)
        sd = blob.get("model", blob)
        w0 = sd.get("conv.0.weight") if hasattr(sd, "get") else None
        if w0 is not None and w0.shape[1] in (5, 8):
            # THE LIVE-HARMONY NET, SELF-DRIVEN. Until this branch
            # existed the trained live Net could not be fresh-boot
            # evaluated at all -- the entitlement test (the bar's first
            # number) was structurally unrunnable against the actual
            # artifact of training. Here the net commands ITSELF: every
            # ~1.5 s (the cadence the wire was trained at) its driver
            # heads predict a command from pixels, and that command
            # feeds its own command input. No VLM, no savestates, no
            # boxes: whatever intelligence shows is IN THE WEIGHTS.
            from ge.agent import (NO_MOTION, PAST_STRIDE, Net, cmd_vec,
                                  drv_stick, gray96, motion_ch,
                                  widen_ckpt)
            net = Net().to(device)
            # widen_ckpt migrates any older checkpoint shape
            # losslessly (5ch conv, 512-wide heads, no GRU)
            gaps = net.load_state_dict(widen_ckpt(dict(sd)),
                                       strict=False)
            if gaps.missing_keys:
                log(f"WARNING: checkpoint lacks "
                    f"{sorted({k.split('.')[0] for k in gaps.missing_keys})}"
                    " -- those heads act untrained")
            net.eval()
            arm = "net-self"
            log(f"policy: {checkpoint} (live Net, self-drive)")
        else:
            from ge.bc import PolicyNet
            model = PolicyNet().to(device)
            model.load_state_dict(sd)
            model.eval()
            log(f"policy: {checkpoint} ({blob.get('rollouts')} rollouts, "
                f"{blob.get('pairs')} pairs)")

    babbles = [Babble(HEADS, NEUTRAL_IDX, masked,
                      np.random.default_rng(seed * 331 + i))
               for i in range(n_envs)]

    root = out / "env"
    root.mkdir(parents=True, exist_ok=True)
    factory = EvalSavestateSm64ProcessFactory(
        REPO, connect_timeout_seconds=float(config.connect_timeout_s))
    ledger = BootLineageLedger(root / "boot-lineages.jsonl")
    tap = Tap()
    pool = EvalSavestateEnvironmentPool.for_size(
        root / "instances", size=n_envs, process_factory=factory,
        lineage_factory=ledger.mint,
        receive_timeout_seconds=float(config.transport_watchdog_s),
        sealed_telemetry_callback=tap)

    scripts = [adapter.new_reset_script(config) for _ in range(n_envs)]
    for i, script in enumerate(scripts):
        script.seed = seed * 131 + i
        script.reset()

    states = [GameState.invalid(n_counters=1, n_channels=3)
              for _ in range(n_envs)]
    playing = [False] * n_envs
    played = [0] * n_envs
    was_alive = [True] * n_envs
    series: list[list[dict]] = [[] for _ in range(n_envs)]
    frame_dirs = []
    for i in range(n_envs):
        d = out / "frames" / f"e{i:02d}"
        if video:
            d.mkdir(parents=True, exist_ok=True)
        frame_dirs.append(d)

    log(f"fleet up: {n_envs} boots, arm={arm}")
    last_obs: list = [None] * n_envs
    motion: list = [None] * n_envs    # gray temporal difference (net arm)
    past: list = [collections.deque(maxlen=3) for _ in range(n_envs)]
    # the student's filmstrip (3 past gray views, teacher cadence)
    mask0 = np.zeros((96, 96, 1), dtype=np.uint8)   # no boxes fresh-boot
    # self-command state per env: [stick_cat, jump_left, grab_left,
    # tick of the last self-command]
    cmd_state = [[0, 0, 0, -999] for _ in range(n_envs)]
    self_cmds = [0] * n_envs
    hid = None    # recurrent state, net arm only
    CMD_EVERY = 15    # ~1.5 s at 10 Hz: the drive cadence the command
    # wire was trained under; commanding faster would feed the net a
    # distribution it has never seen
    pool.start()
    try:
        budget = int(config.reset_max_ticks) * 3 + ticks + 200
        for _ in range(budget):
            actions = []
            obs_index = []
            for i in range(n_envs):
                if not playing[i]:
                    actions.append(scripts[i].act(states[i]))
                elif played[i] >= ticks:
                    actions.append(NEUTRAL)
                elif (model is not None or net is not None) \
                        and last_obs[i] is not None:
                    actions.append(None)   # filled after the batch forward
                    obs_index.append(i)
                else:
                    actions.append(action_from_indices(babbles[i].next()))
            if obs_index and net is not None:
                import torch
                if hid is None:
                    hid = torch.zeros(n_envs, Net.HID, device=device)
                xs, cs = [], []
                for i in obs_index:
                    m = motion[i] if motion[i] is not None else NO_MOTION
                    pg = past[i]
                    xs.append(np.concatenate(
                        [last_obs[i], m, mask0,
                         pg[-1], pg[-2] if len(pg) > 1 else pg[-1],
                         pg[-3] if len(pg) > 2 else pg[-1]], axis=2))
                    sc = cmd_state[i]
                    cs.append(cmd_vec(sc[0], sc[1] > 0, sc[2] > 0))
                x = torch.from_numpy(np.stack(xs)).permute(
                    0, 3, 1, 2).float().to(device)
                c = torch.from_numpy(np.stack(cs)).float().to(device)
                idx_t = torch.as_tensor(obs_index, device=device)
                with torch.no_grad():
                    logits, h2 = net(x, c, hid[idx_t], drive=True)
                    hid[idx_t] = h2

                def pick(name: str, bi: int) -> int:
                    lg = logits[name][bi]
                    if temperature <= 0:
                        return int(lg.argmax())
                    return int(torch.distributions.Categorical(
                        logits=lg / temperature).sample())

                for bi, i in enumerate(obs_index):
                    sc = cmd_state[i]
                    if played[i] - sc[3] >= CMD_EVERY:
                        # the agent commands itself: driver heads ->
                        # its own command input (the proven wire)
                        sc[3] = played[i]
                        sc[0] = drv_stick(pick("drv_go", bi))
                        if pick("drv_jump", bi) == 1:
                            sc[1] = 5
                        if pick("drv_grab", bi) == 1:
                            sc[2] = 3
                        self_cmds[i] += 1
                    row = {name: pick(name, bi)
                           for name in ("stick", "A", "B", "Z")}
                    row["Start"] = 0
                    row["C"] = 0    # the camera stays pinned (L-18)
                    if sc[1] > 0:
                        # press-release-press: held A is ONE jump; the
                        # chain mechanics are the agent's own executor,
                        # same as the live loop
                        row["A"] = sc[1] % 2
                        sc[1] -= 1
                    if sc[2] > 0:
                        row["B"] = 1
                        sc[2] -= 1
                    actions[i] = action_from_indices(row)
            elif obs_index:
                import torch
                x = torch.from_numpy(np.stack(
                    [last_obs[i] for i in obs_index])).permute(0, 3, 1, 2) \
                    .float().to(device)
                picks = model.act(x, temperature=temperature)
                for bi, i in enumerate(obs_index):
                    row = {name: int(picks[name][bi]) for name in picks}
                    row["Start"] = 0
                    actions[i] = action_from_indices(row)

            controls = [ControllerState.from_factored_action(a.as_dict())
                        for a in actions]
            results = pool.step(controls)
            telem = tap.drain()
            for i, result in enumerate(results):
                if getattr(result, "restarted", False):
                    # a crashed emulator comes back as a FRESH BOOT:
                    # the reset script must run again, memory and
                    # command state are meaningless, and the break
                    # must be visible to the scorer -- the old loop
                    # kept scoring a rebooting console as gameplay
                    # (audit 2026-08-18)
                    log(f"e{i}: process restarted - rebooting")
                    playing[i] = False
                    scripts[i].reset()
                    last_obs[i] = None
                    motion[i] = None
                    past[i].clear()
                    cmd_state[i] = [0, 0, 0, -999]
                    if hid is not None:
                        hid[i] = 0.0
                    if series[i]:
                        series[i].append({"t": played[i], "pos": None,
                                          "scene": None,
                                          "alive": False,
                                          "counter": None})
                    continue
                has_frame = (result.loss_mask == 1.0
                             and result.pixels is not None)
                parsed = telem.get(i)
                if not has_frame or parsed is None:
                    continue
                states[i] = adapter.read(Ring2Sample.from_telem_v1(parsed))
                new96 = downscale96(result.pixels)
                if net is not None:
                    motion[i] = (motion_ch(new96, last_obs[i])
                                 if last_obs[i] is not None
                                 else NO_MOTION.copy())
                    if played[i] % PAST_STRIDE == 0 or not past[i]:
                        past[i].append(gray96(new96))
                last_obs[i] = new96
                if not playing[i]:
                    if scripts[i].done and not scripts[i].failed:
                        playing[i] = True
                        was_alive[i] = True
                        cmd_state[i] = [0, 0, 0, -999]
                        if hid is not None:
                            hid[i] = 0.0   # the world starts here
                        if net is not None:
                            # a fresh leg has no filmstrip history
                            # and no motion -- the live loop's settle
                            # semantics, mirrored
                            g0 = gray96(new96)
                            past[i].clear()
                            past[i].extend([g0, g0.copy(), g0.copy()])
                            motion[i] = NO_MOTION.copy()
                        log(f"e{i}: in world after "
                            f"{scripts[i].report()['ticks']} decisions")
                    elif scripts[i].failed:
                        scripts[i].reset()
                    continue
                if was_alive[i] and not states[i].alive:
                    # death -> respawn is a TELEPORT: the live agent
                    # never carries hidden state across one (legs
                    # restart on death, restores zero h), so the eval
                    # must not either -- the old loop walked a stale
                    # memory and a stale command through the respawn
                    # (audit 2026-08-18)
                    cmd_state[i] = [0, 0, 0, -999]
                    if hid is not None:
                        hid[i] = 0.0
                    if net is not None:
                        motion[i] = NO_MOTION.copy()
                        g0 = gray96(new96)
                        past[i].clear()
                        past[i].extend([g0, g0.copy(), g0.copy()])
                was_alive[i] = bool(states[i].alive)
                if played[i] < ticks:
                    played[i] += 1
                    if video:
                        Image.fromarray(result.pixels).save(
                            frame_dirs[i] / f"f{played[i]:05d}.jpg",
                            quality=90)
                    state = states[i]
                    series[i].append({
                        "t": played[i],
                        "pos": ([float(v) for v in state.position]
                                if state.valid else None),
                        "scene": ([int(v) for v in state.scene]
                                  if state.valid else None),
                        "alive": bool(state.alive),
                        "counter": (int(state.counters[0])
                                    if state.valid and state.counters
                                    else None),
                    })
            if all(playing) and all(played[i] >= ticks
                                    for i in range(n_envs)):
                break
    finally:
        try:
            pool.close()
        except Exception as error:
            log(f"pool close: {error}")

    rows = []
    for i in range(n_envs):
        pts = [r for r in series[i] if r["pos"]]
        if not pts:
            rows.append({"env": i, "reached_world": False})
            continue
        # displacement is scored WITHIN alive, same-scene segments: a
        # death respawn, a menu, a process restart, or a scene warp
        # is a TELEPORT, and the old single-reference metric paid it
        # as travel -- dying off a cliff could out-score walking
        # (audit 2026-08-18). Cross-scene progress is what
        # scenes_visited and counter_gain are for.
        segs: list[list] = []
        cur: list = []
        prev = None
        for r in series[i]:
            if r["pos"] is None or not r["alive"]:
                if cur:
                    segs.append(cur)
                cur, prev = [], None
                continue
            if prev is not None and r["scene"] != prev["scene"]:
                segs.append(cur)
                cur = []
            cur.append(r)
            prev = r
        if cur:
            segs.append(cur)
        max_disp, final_disp, path_len = 0.0, 0.0, 0.0
        for sg in segs:
            first = np.array(sg[0]["pos"])
            d = [float(np.linalg.norm(np.array(r["pos"]) - first))
                 for r in sg]
            max_disp = max(max_disp, max(d))
            final_disp = d[-1]
            if len(d) > 1:
                path_len += float(np.sum(np.abs(np.diff(d))))
        scenes = []
        for r in pts:
            key = "-".join(str(v) for v in (r["scene"] or []))
            if key and (not scenes or scenes[-1] != key):
                scenes.append(key)
        counters = [r["counter"] for r in series[i]
                    if r.get("counter") is not None]
        alt = [r["pos"][1] for r in series[i]
               if r["pos"] is not None and r["alive"]]
        rows.append({
            "env": i, "reached_world": True, "decisions": len(pts),
            "max_displacement": round(max_disp, 1),
            "final_displacement": round(final_disp, 1),
            "path_length": round(path_len, 1),
            "scenes_visited": scenes,
            # the bar's own numbers: the star counter and course
            # altitude were invisible to the instrument built to
            # measure exactly them (audit 2026-08-18)
            "counter_gain": (int(max(counters) - counters[0])
                             if counters else 0),
            "max_altitude": round(max(alt), 1) if alt else None,
            "deaths": sum(1 for a, b in zip(pts, pts[1:])
                          if a["alive"] and not b["alive"]),
            **({"self_cmds": self_cmds[i]} if net is not None else {}),
        })
    report = {
        "module": "ge.eval_policy", "arm": arm,
        "checkpoint": checkpoint, "temperature": temperature,
        "ticks": ticks, "n_envs": n_envs,
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "median_max_displacement": (round(float(np.median(
            [r["max_displacement"] for r in rows
             if r.get("reached_world")])), 1) if rows else None),
        # the currency that still measures once the frontier moves
        # indoors: displacement saturates inside rooms and courses
        # (bc-t5, 2026-08-16), scene changes do not
        "median_scenes_visited": (round(float(np.median(
            [len(set(r["scenes_visited"])) for r in rows
             if r.get("reached_world")])), 1)
            if any(r.get("reached_world") for r in rows) else None),
        "scene_change_rate": (round(sum(
            1 for r in rows
            if r.get("reached_world")
            and len(set(r["scenes_visited"])) > 1)
            / max(1, sum(1 for r in rows if r.get("reached_world"))), 3)),
        "counter_gain_total": sum(r.get("counter_gain", 0)
                                  for r in rows),
        "deaths_total": sum(r.get("deaths", 0) for r in rows),
        "median_max_altitude": (round(float(np.median(
            [r["max_altitude"] for r in rows
             if r.get("max_altitude") is not None])), 1)
            if any(r.get("max_altitude") is not None for r in rows)
            else None),
        "rows": rows,
        "disclosure": ("fresh boots, pixels-only policy input; commands "
                       "self-generated by the checkpoint's driver heads"
                       if net is not None else
                       "fresh boots, pixels-only policy input")
                      + "; telemetry used evaluator-side for scoring "
                        "only; displacement scored within alive "
                        "same-scene segments (metric v2, 2026-08-18 -- "
                        "not comparable to earlier eval.json numbers)",
    }
    (out / "eval.json").write_text(json.dumps(report, indent=1),
                                   encoding="ascii")
    log(json.dumps({k: v for k, v in report.items() if k != "rows"}))
    if video:
        for i in range(n_envs):
            if any(frame_dirs[i].glob("f*.jpg")):
                subprocess.run(
                    ["ffmpeg", "-y", "-framerate", "10",
                     "-i", str(frame_dirs[i] / "f%05d.jpg"),
                     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                     str(out / f"e{i:02d}.mp4")],
                    check=True, capture_output=True)
        log("videos written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
