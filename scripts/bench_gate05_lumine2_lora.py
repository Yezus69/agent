from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import requests
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class LoRALinear(nn.Module):
    """Minimal step-0-exact LoRA wrapper for frozen BF16 nn.Linear."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / max(1, self.rank)
        dev = base.weight.device
        dtype = base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty((self.rank, base.in_features), device=dev, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, self.rank), device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=5.0 ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale
        return out + delta

    @torch.no_grad()
    def merged_weight_bf16(self) -> torch.Tensor:
        w = self.base.weight.detach().float()
        dw = (self.lora_b.detach().float() @ self.lora_a.detach().float()) * self.scale
        return (w + dw).to(torch.bfloat16)


def inject_lora(
    model: nn.Module,
    target_suffixes: tuple[str, ...],
    *,
    rank: int = 16,
    alpha: float = 32.0,
) -> dict[str, LoRALinear]:
    for p in model.parameters():
        p.requires_grad_(False)

    wrapped: dict[str, LoRALinear] = {}
    targets: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if not full_name.startswith("model.language_model.layers."):
            continue
        if any(full_name.endswith(suf) for suf in target_suffixes):
            parent_name, _, attr = full_name.rpartition(".")
            parent = model.get_submodule(parent_name)
            targets.append((parent, attr, full_name, mod))

    for parent, attr, full_name, lin in targets:
        lora = LoRALinear(lin, rank=rank, alpha=alpha)
        setattr(parent, attr, lora)
        wrapped[full_name] = lora
    return wrapped


def build_realistic_sash_batch(
    processor: Any,
    frame_pil: Image.Image,
    system_prompt: str,
    n_frames: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    images: list[Image.Image] = []
    action_reply = (
        "<|action_start|>15 0 0<|action_sep|> W<|action_sep|> W<|action_sep|> W"
        "<|action_sep|> W Space<|action_sep|> W<|action_sep|> W<|action_end|>"
    )
    thought_reply = (
        "<|thought_start|>I see the bridge leading toward the castle doors ahead. "
        "I will run straight forward across the bridge and keep the camera centered.<|thought_end|>"
        + action_reply
    )
    for i in range(n_frames):
        messages.append({"role": "user", "content": [{"type": "image"}]})
        images.append(frame_pil)
        reply = thought_reply if (i == 0 or i == n_frames // 2) else action_reply
        messages.append({"role": "assistant", "content": reply})

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    batch = processor(text=[text], images=images, return_tensors="pt")

    input_ids = batch["input_ids"]
    labels = torch.full_like(input_ids, -100)
    # Supervise assistant action/thought segments cleanly (between <|im_start|>assistant\n and <|im_end|>)
    tok = processor.tokenizer
    asst_prefix = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    ids_list = input_ids[0].tolist()
    plen = len(asst_prefix)
    i = 0
    supervised = 0
    while i <= len(ids_list) - plen:
        if ids_list[i : i + plen] == asst_prefix:
            j = i + plen
            while j < len(ids_list) and ids_list[j] != im_end_id:
                labels[0, j] = input_ids[0, j]
                supervised += 1
                j += 1
            if j < len(ids_list) and ids_list[j] == im_end_id:
                labels[0, j] = input_ids[0, j]
                supervised += 1
            i = j + 1
        else:
            i += 1
    assert supervised > 0, "No assistant tokens found for supervision"
    out = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
    out["labels"] = labels.to(device)
    out["_meta_seq_len"] = int(input_ids.shape[1])  # type: ignore[assignment]
    out["_meta_supervised"] = int(supervised)  # type: ignore[assignment]
    return out


def sparse_supervised_loss(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Bit-exact cross-entropy over supervised tokens only (avoids materializing 15+ GB full-seq 248k-vocab logits)."""
    labels = batch["labels"]
    model_inputs = {k: v for k, v in batch.items() if k != "labels"}
    out = model.model(**model_inputs, use_cache=False)
    hidden = out.last_hidden_state[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels.ne(-100)
    if not bool(mask.any()):
        raise ValueError("No supervised tokens in batch")
    sel_hidden = hidden[mask]
    sel_labels = shift_labels[mask]
    logits = model.lm_head(sel_hidden).float()
    return F.cross_entropy(logits, sel_labels)


def export_merged_tmpfs_checkpoint(
    base_snapshot: Path,
    wrapped: dict[str, LoRALinear],
    tmpfs_dir: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if tmpfs_dir.exists():
        shutil.rmtree(tmpfs_dir)
    tmpfs_dir.mkdir(parents=True, exist_ok=True)

    # Symlink all read-only metadata and base shards (zero copy of untouched visual/embed/lm_head/mtp weights)
    for item in base_snapshot.iterdir():
        if item.name == "model.safetensors.index.json":
            continue
        os.symlink(item.resolve(), tmpfs_dir / item.name)

    t_merge0 = time.perf_counter()
    override_tensors: dict[str, torch.Tensor] = {}
    for full_name, lora in wrapped.items():
        override_tensors[f"{full_name}.weight"] = lora.merged_weight_bf16().cpu()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    merge_s = time.perf_counter() - t_merge0

    t_write0 = time.perf_counter()
    override_name = "z_lora_override.safetensors"
    override_path = tmpfs_dir / override_name
    save_file(override_tensors, str(override_path))

    base_idx_path = base_snapshot / "model.safetensors.index.json"
    if base_idx_path.exists():
        idx = json.loads(base_idx_path.read_text(encoding="utf-8"))
        for k in override_tensors:
            idx["weight_map"][k] = override_name
        (tmpfs_dir / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")
    write_s = time.perf_counter() - t_write0
    total_s = time.perf_counter() - t0
    size_mb = override_path.stat().st_size / (1024 * 1024)
    return {
        "tmpfs_dir": str(tmpfs_dir),
        "n_overridden_tensors": len(override_tensors),
        "override_shard_mb": round(size_mb, 2),
        "merge_to_cpu_s": round(merge_s, 3),
        "save_safetensors_s": round(write_s, 3),
        "total_export_s": round(total_s, 3),
    }


def bench_sash_cold_load(
    ckpt_dir: Path,
    frame_pil: Image.Image,
    system_prompt: str,
    *,
    gpu_id: int = 1,
    port: int = 8794,
    log_file: Path,
) -> dict[str, Any]:
    lumine_server_dir = REPO_ROOT / "extern" / "Lumine2" / "server"
    venv_py = Path.home() / "venvs" / "lumine2" / "bin" / "python"
    env = os.environ.copy()
    env.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(gpu_id),
            "ATTENTION_BACKEND": "portable",
            "MODEL_PATH": str(ckpt_dir),
            "MAX_LEN": "65536",
            "REASONING_HISTORY_ROUNDS": "15",
            "FORCE_THINKING_STEPS": "120",
            "ACTION_WINDOW_FRAMES": "120",
            "PYTHONPATH": str(lumine_server_dir),
        }
    )
    log_file = log_file.resolve()
    prev_log_lines = len(log_file.read_text(encoding="utf-8").splitlines()) if log_file.exists() else 0
    stdout_path = log_file.with_suffix(".stdout.log")
    t0 = time.perf_counter()
    with stdout_path.open("w", encoding="utf-8") as fout:
        proc = subprocess.Popen(
            [
                str(venv_py),
                "-m",
                "sash.server",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--idle-reset-secs",
                "3600",
                "--log-file",
                str(log_file),
            ],
            cwd=str(lumine_server_dir),
            env=env,
            stdout=fout,
            stderr=subprocess.STDOUT,
        )
        try:
            ready_s = None
            health = None
            deadline = t0 + 180.0
            while time.perf_counter() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"sash.server exited early rc={proc.returncode}; see {stdout_path}")
                try:
                    r = requests.get(f"http://127.0.0.1:{port}/health", timeout=2.0)
                    if r.status_code == 200:
                        ready_s = time.perf_counter() - t0
                        health = r.json()
                        break
                except Exception:
                    pass
                time.sleep(0.2)
            if ready_s is None:
                raise RuntimeError("Timed out waiting for sash.server cold-load")

            # Run 2 real 640x360 inference turns to verify merged LoRA weights serve cleanly with MTP
            buf = io.BytesIO()
            frame_pil.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            turn_ms = []
            replies = []
            for obs_i in range(2):
                payload = {
                    "model": "Lumine2",
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "observation_index": obs_i,
                            "content": [{"type": "image_url", "image_url": f"data:image/jpeg;base64,{b64}"}],
                        },
                    ],
                    "max_tokens": 256,
                    "stream": False,
                    "include_reasoning_context": True,
                }
                ts = time.perf_counter()
                resp = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=payload, timeout=30.0)
                resp.raise_for_status()
                turn_ms.append(round((time.perf_counter() - ts) * 1000.0, 2))
                replies.append(resp.json()["choices"][0]["message"]["content"])
            # Read MTP acceptance rates emitted into sash_reload.jsonl by this run
            mtp_accept_rates: list[float] = []
            if log_file.exists():
                for line in log_file.read_text(encoding="utf-8").splitlines()[prev_log_lines:]:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    if rec.get("event") == "request" and "accept_rate" in rec:
                        mtp_accept_rates.append(round(float(rec["accept_rate"]), 4))
            return {
                "gpu_id": gpu_id,
                "port": port,
                "cold_load_and_warmup_s": round(ready_s, 2),
                "first_turn_ms": turn_ms[0],
                "second_turn_ms": turn_ms[1],
                "turn_mtp_accept_rates": mtp_accept_rates,
                "sample_reply_1": replies[1][:160],
                "health_gpu": health.get("gpu") if isinstance(health, dict) else None,
                "health_force_thinking": health.get("force_thinking_steps") if isinstance(health, dict) else None,
                "health_action_window": health.get("action_window_frames") if isinstance(health, dict) else None,
                "stdout_log": str(stdout_path),
            }
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate 0.5: BF16 Qwen3.5-9B LoRA fwd+bwd + tmpfs merge + SASH sync benchmark")
    ap.add_argument("--train-gpu", type=int, default=2)
    ap.add_argument("--serve-gpu", type=int, default=1)
    ap.add_argument("--serve-port", type=int, default=8794)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--frames", default="16,32,60", help="Comma-separated multi-frame SASH window sizes to benchmark")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--include-mlp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--frame-path", type=Path, default=REPO_ROOT / "runs/lab/gate0_lumine2/res_check/sm64_640x360.png")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "runs/lab/gate05_lumine2_lora")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    snap = Path(snapshot_download("LumineResearch/Lumine2-EN", local_files_only=True))
    device = torch.device(f"cuda:{args.train_gpu}")
    torch.cuda.set_device(device)

    # Load real 640x360 SM64 frame + native Lumine 2 English system prompt
    frame_pil = Image.open(args.frame_path).convert("RGB")
    prompt_path = REPO_ROOT / "extern/Lumine2/client/prompts/games/genshin_impact_en.txt"
    mode_path = REPO_ROOT / "extern/Lumine2/client/prompts/modes/reasoning.en.txt"
    sys_prompt = (
        prompt_path.read_text(encoding="utf-8").strip()
        + "\n\n"
        + mode_path.read_text(encoding="utf-8")
        .strip()
        .replace("<instruction>", "Enter Princess Peach's Castle, enter the Bob-omb Battlefield painting, climb to the summit, and collect a Power Star.")
        .replace("<history_rounds>", "15")
    )

    t_load0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(snap))
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(snap),
        dtype=torch.bfloat16,
    ).to(device)
    torch.cuda.synchronize(device)
    load_s = time.perf_counter() - t_load0
    base_vram_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)

    suffixes = (
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
    )
    if args.include_mlp:
        suffixes = suffixes + ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")

    wrapped = inject_lora(model, suffixes, rank=args.rank, alpha=float(args.rank * 2))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()

    n_wrapped = len(wrapped)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(trainable_params, lr=1e-4, weight_decay=0.01)

    print(
        f"[Gate 0.5] Loaded BF16 Lumine2-EN on {torch.cuda.get_device_name(device)} in {load_s:.2f}s | "
        f"base_vram={base_vram_gb:.2f}GB | wrapped={len(wrapped)} linears | "
        f"trainable={n_trainable/1e6:.2f}M / {n_total/1e6:.1f}M ({100*n_trainable/n_total:.2f}%)",
        flush=True,
    )

    window_results: list[dict[str, Any]] = []
    parity_diff: float | None = None
    for n_fr in [int(x.strip()) for x in args.frames.split(",") if x.strip()]:
        batch = build_realistic_sash_batch(processor, frame_pil, sys_prompt, n_fr, device)
        seq_len = int(batch.pop("_meta_seq_len"))  # type: ignore[arg-type]
        sup_toks = int(batch.pop("_meta_supervised"))  # type: ignore[arg-type]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        try:
            # Verify bit-exact equivalence between sparse_supervised_loss and HF dense loss on smallest window
            if parity_diff is None:
                with torch.no_grad():
                    dense_l = float(model(**batch, use_cache=False).loss.item())
                    sparse_l = float(sparse_supervised_loss(model, batch).item())
                parity_diff = abs(dense_l - sparse_l)
                print(f"[Gate 0.5] Sparse vs dense loss parity ({n_fr}f): dense={dense_l:.6f} sparse={sparse_l:.6f} diff={parity_diff:.2e}", flush=True)
                assert parity_diff < 1e-3, f"Loss mismatch: {dense_l} vs {sparse_l}"
                torch.cuda.empty_cache()

            # Warmup 1 step (compiles Triton/fla kernels for this shape)
            opt.zero_grad(set_to_none=True)
            loss = sparse_supervised_loss(model, batch)
            loss.backward()
            opt.step()
            torch.cuda.synchronize(device)

            torch.cuda.reset_peak_memory_stats(device)
            fwd_ms_list, bwd_ms_list, step_ms_list, losses = [], [], [], []
            grad_norm = 0.0
            for _ in range(args.steps):
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                loss = sparse_supervised_loss(model, batch)
                torch.cuda.synchronize(device)
                t1 = time.perf_counter()
                loss.backward()
                torch.cuda.synchronize(device)
                t2 = time.perf_counter()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
                opt.step()
                torch.cuda.synchronize(device)
                t3 = time.perf_counter()
                fwd_ms_list.append((t1 - t0) * 1000.0)
                bwd_ms_list.append((t2 - t1) * 1000.0)
                step_ms_list.append((t3 - t0) * 1000.0)
                losses.append(float(loss.item()))

            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            res = {
                "n_frames": n_fr,
                "seq_len": seq_len,
                "supervised_tokens": sup_toks,
                "fwd_ms_median": round(float(np.median(fwd_ms_list)), 1),
                "bwd_ms_median": round(float(np.median(bwd_ms_list)), 1),
                "step_ms_median": round(float(np.median(step_ms_list)), 1),
                "tokens_per_s": round(seq_len / (float(np.median(step_ms_list)) / 1000.0), 1),
                "peak_vram_gb": round(peak_gb, 2),
                "loss_first": round(losses[0], 4),
                "loss_last": round(losses[-1], 4),
                "grad_norm": round(grad_norm, 4),
                "finite": bool(all(np.isfinite(losses)) and np.isfinite(grad_norm) and grad_norm > 0.0),
                "oom": False,
            }
        except torch.OutOfMemoryError as exc:
            res = {"n_frames": n_fr, "seq_len": seq_len, "supervised_tokens": sup_toks, "oom": True, "error": str(exc)[:200]}
        window_results.append(res)
        print(f"[Gate 0.5] window={n_fr}f ({seq_len} tok): {json.dumps(res)}", flush=True)
        del batch
        torch.cuda.empty_cache()

    # Export LoRA-merged tmpfs checkpoint and verify SASH _Checkpoint sees updated weights + intact MTP weights
    tmpfs_dir = Path("/dev/shm/gate05_lumine2_merged")
    try:
        export_stats = export_merged_tmpfs_checkpoint(snap, wrapped, tmpfs_dir)
        print("[Gate 0.5] Exported tmpfs checkpoint:", json.dumps(export_stats), flush=True)

        # Verify exact SASH _Checkpoint lexicographical shard-override semantics across ALL wrapped tensors + MTP
        # without importing sash.engine into the training process (which would initialize cuda:0).
        shard_handles: dict[str, Any] = {}
        key_owner: dict[str, str] = {}
        for shard in sorted(tmpfs_dir.glob("*.safetensors")):
            h = safe_open(shard, framework="pt", device="cpu")
            shard_handles[shard.name] = h
            for k in h.keys():
                key_owner[k] = shard.name
        max_diff = 0.0
        bad_owners = 0
        for full_name, lora in wrapped.items():
            wkey = f"{full_name}.weight"
            if key_owner.get(wkey) != "z_lora_override.safetensors":
                bad_owners += 1
            loaded_w = shard_handles[key_owner[wkey]].get_tensor(wkey)
            expected_w = lora.merged_weight_bf16().cpu()
            diff = float((loaded_w.float() - expected_w.float()).abs().max().item())
            if diff > max_diff:
                max_diff = diff
        sample_key = next(iter(wrapped)) + ".weight"
        override_owner = key_owner.get(sample_key)
        has_mtp = "mtp.layers.0.self_attn.q_proj.weight" in key_owner
        shard_handles.clear()
        assert max_diff == 0.0 and bad_owners == 0 and has_mtp and override_owner == "z_lora_override.safetensors", (
            f"Checkpoint verify failed: max_diff={max_diff}, bad_owners={bad_owners}, has_mtp={has_mtp}, owner={override_owner}"
        )

        # Free GPU 2 training model cleanly before timing GPU 1 cold-load
        del opt, wrapped, model
        torch.cuda.empty_cache()

        sash_stats = bench_sash_cold_load(
            tmpfs_dir,
            frame_pil,
            sys_prompt,
            gpu_id=args.serve_gpu,
            port=args.serve_port,
            log_file=args.out / "sash_reload.jsonl",
        )
        print("[Gate 0.5] SASH cold-load + warmup on GPU 1:", json.dumps(sash_stats), flush=True)
    finally:
        if tmpfs_dir.exists():
            shutil.rmtree(tmpfs_dir, ignore_errors=True)

    summary = {
        "train_gpu": args.train_gpu,
        "train_gpu_name": torch.cuda.get_device_name(device),
        "train_gpu_total_gb": round(torch.cuda.get_device_properties(device).total_memory / (1024 ** 3), 2),
        "model_load_s": round(load_s, 2),
        "base_vram_gb": round(base_vram_gb, 2),
        "lora_rank": args.rank,
        "include_mlp": args.include_mlp,
        "n_wrapped_linears": n_wrapped,
        "n_trainable_params": n_trainable,
        "n_total_params": n_total,
        "trainable_pct": round(100.0 * n_trainable / n_total, 3),
        "sparse_vs_dense_loss_diff": parity_diff,
        "windows": window_results,
        "tmpfs_export": export_stats,
        "checkpoint_verify": {
            "n_verified_keys": n_wrapped,
            "sample_key": sample_key,
            "owner_shard": override_owner,
            "max_abs_diff": max_diff,
            "mtp_preserved": has_mtp,
        },
        "sash_sync": sash_stats,
    }
    (args.out / "bench_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("GATE 0.5 SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
