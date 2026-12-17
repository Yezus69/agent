from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ATTN_GDN_SUFFIXES: tuple[str, ...] = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
)
MLP_SUFFIXES: tuple[str, ...] = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
STRUCTURAL_TOKENS: tuple[str, ...] = (
    "<|action_start|>",
    "<|action_sep|>",
    "<|action_end|>",
    "<|thought_start|>",
    "<|thought_end|>",
    "<|im_end|>",
)


class LoRALinear(nn.Module):
    """Step-0-exact BF16 LoRA linear with zero-VRAM base-reference toggle."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / max(1, self.rank)
        self.enabled: bool = True
        dev = base.weight.device
        dtype = base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty((self.rank, base.in_features), device=dev, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, self.rank), device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=5.0 ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale
        return out + delta

    @torch.no_grad()
    def merged_weight_bf16(self) -> torch.Tensor:
        w = self.base.weight.detach().float()
        dw = (self.lora_b.detach().float() @ self.lora_a.detach().float()) * self.scale
        return (w + dw).to(torch.bfloat16)


def set_lora_enabled(wrapped: dict[str, LoRALinear], enabled: bool) -> None:
    flag = bool(enabled)
    for mod in wrapped.values():
        mod.enabled = flag


def inject_lora(
    model: nn.Module,
    target_suffixes: tuple[str, ...] = ATTN_GDN_SUFFIXES,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    layer_prefix: str = "model.language_model.layers.",
) -> dict[str, LoRALinear]:
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped: dict[str, LoRALinear] = {}
    targets: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if layer_prefix and not full_name.startswith(layer_prefix):
            continue
        if any(full_name.endswith(suf) for suf in target_suffixes):
            parent_name, _, attr = full_name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            targets.append((parent, attr, full_name, mod))
    for parent, attr, full_name, lin in targets:
        lora = LoRALinear(lin, rank=rank, alpha=alpha)
        setattr(parent, attr, lora)
        wrapped[full_name] = lora
    return wrapped


def save_lora_weights(wrapped: dict[str, LoRALinear], path: Path, meta: dict[str, Any] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for name, mod in wrapped.items():
        tensors[f"{name}.lora_a"] = mod.lora_a.detach().cpu().contiguous()
        tensors[f"{name}.lora_b"] = mod.lora_b.detach().cpu().contiguous()
    str_meta = {str(k): str(v) for k, v in (meta or {}).items()}
    save_file(tensors, str(path), metadata=str_meta)
    return path


def load_lora_weights(wrapped: dict[str, LoRALinear], path: Path) -> int:
    loaded = 0
    with safe_open(str(path), framework="pt", device="cpu") as h:
        keys = set(h.keys())
        for name, mod in wrapped.items():
            ka, kb = f"{name}.lora_a", f"{name}.lora_b"
            if ka in keys and kb in keys:
                mod.lora_a.data.copy_(h.get_tensor(ka).to(device=mod.lora_a.device, dtype=mod.lora_a.dtype))
                mod.lora_b.data.copy_(h.get_tensor(kb).to(device=mod.lora_b.device, dtype=mod.lora_b.dtype))
                loaded += 1
    return loaded


def export_merged_tmpfs_checkpoint(
    base_snapshot: Path,
    wrapped: dict[str, LoRALinear],
    tmpfs_dir: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tmpfs_dir = Path(tmpfs_dir)
    if tmpfs_dir.exists():
        shutil.rmtree(tmpfs_dir)
    tmpfs_dir.mkdir(parents=True, exist_ok=True)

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
    if not base_idx_path.exists():
        raise FileNotFoundError(f"Expected sharded safetensors index at {base_idx_path}")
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


def build_sash_training_batch(
    processor: Any,
    clean_system_prompt: str,
    sample: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Assemble exact SASH-layout multi-frame Context-Distillation batch (ZERO Lessons allowed)."""
    if "**Lessons from recent attempts**" in clean_system_prompt:
        raise ValueError("H3/H7 violation: training system prompt must not contain Lessons block")

    prior_thoughts = list(sample.get("prior_thoughts", []))
    lead_in_turns = list(sample.get("lead_in_turns", []))
    supervised_turns = list(sample.get("supervised_turns", []))
    if not supervised_turns:
        raise ValueError("Training sample has no supervised_turns")

    all_turns = prior_thoughts + lead_in_turns + supervised_turns
    n_masked = len(prior_thoughts) + len(lead_in_turns)
    sample_weight = float(sample.get("weight", 1.0))

    messages: list[dict[str, Any]] = [{"role": "system", "content": clean_system_prompt}]
    images: list[Image.Image] = []
    turn_weights: list[float] = []
    for idx, turn in enumerate(all_turns):
        with Image.open(turn["image_path"]) as im:
            img = im.convert("RGB")
        images.append(img)
        reply = str(turn["reply"]).replace("<|im_start|>", "").replace("<|im_end|>", "")
        messages.append({"role": "user", "content": [{"type": "image"}]})
        messages.append({"role": "assistant", "content": reply})
        if idx < n_masked:
            turn_weights.append(0.0)
        else:
            turn_weights.append(float(turn.get("weight", sample_weight)))

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    batch = processor(text=[text], images=images, return_tensors="pt")
    input_ids = batch["input_ids"]
    labels = torch.full_like(input_ids, -100)
    tok_weights = torch.zeros_like(input_ids, dtype=torch.float32)

    tok = processor.tokenizer
    asst_prefix = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    ids_list = input_ids[0].tolist()
    plen = len(asst_prefix)

    i = 0
    turn_i = 0
    supervised_count = 0
    while i <= len(ids_list) - plen:
        if ids_list[i : i + plen] == asst_prefix:
            j = i + plen
            w = turn_weights[turn_i] if turn_i < len(turn_weights) else 0.0
            while j < len(ids_list) and ids_list[j] != im_end_id:
                if w > 0.0:
                    labels[0, j] = input_ids[0, j]
                    tok_weights[0, j] = w
                    supervised_count += 1
                j += 1
            if j < len(ids_list) and ids_list[j] == im_end_id:
                if w > 0.0:
                    labels[0, j] = input_ids[0, j]
                    tok_weights[0, j] = w
                    supervised_count += 1
            turn_i += 1
            i = j + 1
        else:
            i += 1

    if turn_i != len(all_turns):
        raise ValueError(f"Assistant turn count mismatch: found {turn_i}, expected {len(all_turns)}")
    if supervised_count <= 0:
        raise ValueError("No supervised tokens found in batch")

    out: dict[str, Any] = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
    out["labels"] = labels.to(device)
    out["token_weights"] = tok_weights.to(device)
    out["_meta_seq_len"] = int(input_ids.shape[1])
    out["_meta_supervised"] = int(supervised_count)
    out["_meta_n_frames"] = len(all_turns)
    return out


def compute_kl_and_ce_loss(
    lm_head: nn.Module,
    sel_hidden: torch.Tensor,
    ref_hidden: torch.Tensor | None,
    sel_labels: torch.Tensor,
    sel_weights: torch.Tensor,
    *,
    kl_coef: float = 0.04,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, float, float]:
    """Chunked memory-safe exact weighted CE + exact reverse KL(pi_theta || pi_ref) over sparse tokens."""
    n = int(sel_labels.shape[0])
    if n == 0:
        raise ValueError("Empty supervised token set")
    w_sum = sel_weights.float().sum().clamp_min(1e-6)
    ce_num = sel_hidden.new_zeros((), dtype=torch.float32)
    kl_num = sel_hidden.new_zeros((), dtype=torch.float32)
    use_kl = (ref_hidden is not None) and (kl_coef > 0.0)

    for c0 in range(0, n, max(1, int(chunk_size))):
        c1 = min(n, c0 + max(1, int(chunk_size)))
        logits = lm_head(sel_hidden[c0:c1]).float()
        log_p = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(log_p, sel_labels[c0:c1], reduction="none")
        ce_num = ce_num + (nll * sel_weights[c0:c1].float()).sum()
        if use_kl and ref_hidden is not None:
            with torch.no_grad():
                ref_logits = lm_head(ref_hidden[c0:c1]).float()
                ref_log_p = F.log_softmax(ref_logits, dim=-1)
            p = log_p.exp()
            kl_chunk = (p * (log_p - ref_log_p)).sum(dim=-1)
            kl_num = kl_num + kl_chunk.sum()

    ce_loss = ce_num / w_sum
    kl_loss = kl_num / float(n)
    total = ce_loss + float(kl_coef) * kl_loss if use_kl else ce_loss
    return total, float(ce_loss.detach().item()), float(kl_loss.detach().item())


def compute_bounded_npo_loss(
    lm_head: nn.Module,
    sel_hidden: torch.Tensor,
    ref_hidden: torch.Tensor,
    sel_labels: torch.Tensor,
    *,
    exclude_token_ids: Sequence[int] = (),
    beta: float = 0.25,
    kl_coef: float = 0.10,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, float, float]:
    """Bounded Negative Preference Optimization (NPO) + KL anchor on verified bad windows (preserves grammar/MTP)."""
    n = int(sel_labels.shape[0])
    if n == 0:
        raise ValueError("Empty negative token set")
    keep = torch.ones(n, dtype=torch.bool, device=sel_labels.device)
    for tid in exclude_token_ids:
        keep &= sel_labels.ne(int(tid))
    if not bool(keep.any()):
        zero = sel_hidden.sum().float() * 0.0
        return zero, 0.0, 0.0

    sel_h = sel_hidden[keep]
    ref_h = ref_hidden[keep]
    sel_y = sel_labels[keep]
    m = int(sel_y.shape[0])

    npo_num = sel_hidden.new_zeros((), dtype=torch.float32)
    kl_num = sel_hidden.new_zeros((), dtype=torch.float32)
    for c0 in range(0, m, max(1, int(chunk_size))):
        c1 = min(m, c0 + max(1, int(chunk_size)))
        logits = lm_head(sel_h[c0:c1]).float()
        log_p = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            ref_logits = lm_head(ref_h[c0:c1]).float()
            ref_log_p = F.log_softmax(ref_logits, dim=-1)
        idx = sel_y[c0:c1].unsqueeze(-1)
        log_p_y = log_p.gather(-1, idx).squeeze(-1)
        ref_log_p_y = ref_log_p.gather(-1, idx).squeeze(-1)
        log_ratio = (log_p_y - ref_log_p_y).clamp(-8.0, 8.0)
        npo_chunk = -(2.0 / max(1e-3, float(beta))) * F.logsigmoid(-float(beta) * log_ratio)
        npo_num = npo_num + npo_chunk.sum()
        p = log_p.exp()
        kl_num = kl_num + (p * (log_p - ref_log_p)).sum(dim=-1).sum()

    npo_loss = npo_num / float(m)
    kl_loss = kl_num / float(m)
    total = npo_loss + float(kl_coef) * kl_loss
    return total, float(npo_loss.detach().item()), float(kl_loss.detach().item())


def _extract_sparse_hidden(
    model: nn.Module,
    batch: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    labels = batch["labels"]
    weights = batch["token_weights"]
    model_inputs = {k: v for k, v in batch.items() if not k.startswith("_meta") and k not in ("labels", "token_weights")}
    out = model.model(**model_inputs, use_cache=False)
    hidden = out.last_hidden_state[:, :-1, :]
    shift_labels = labels[:, 1:]
    shift_weights = weights[:, 1:]
    mask = shift_labels.ne(-100)
    return hidden[mask], shift_labels[mask], shift_weights[mask]


class PersistentLoRAWorker:
    """Resident GPU-2 BF16 Qwen3.5-9B LoRA trainer driven by JSON-RPC over stdin/stdout."""

    def __init__(self, model_repo: str = "LumineResearch/Lumine2-EN") -> None:
        self.model_repo = str(model_repo)
        self.snap: Path | None = None
        self.processor: Any = None
        self.model: Any = None
        self.wrapped: dict[str, LoRALinear] = {}
        self.trainable_params: list[nn.Parameter] = []
        self.opt: torch.optim.Optimizer | None = None
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.structural_ids: list[int] = []
        self.total_steps = 0

    def handle_init(self, req: dict[str, Any]) -> dict[str, Any]:
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        t0 = time.perf_counter()
        self.snap = Path(snapshot_download(self.model_repo, local_files_only=True))
        self.processor = AutoProcessor.from_pretrained(str(self.snap))
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(self.snap),
            dtype=torch.bfloat16,
        ).to(self.device)
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

        rank = int(req.get("rank", 16))
        alpha = float(req.get("alpha", float(rank * 2)))
        include_mlp = bool(req.get("include_mlp", False))
        suffixes = ATTN_GDN_SUFFIXES + (MLP_SUFFIXES if include_mlp else ())
        self.wrapped = inject_lora(self.model, suffixes, rank=rank, alpha=alpha)
        self.model.config.use_cache = False
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.enable_input_require_grads()
        self.model.train()

        resume_lora = req.get("resume_lora")
        loaded_layers = 0
        if resume_lora and Path(resume_lora).exists():
            loaded_layers = load_lora_weights(self.wrapped, Path(resume_lora))

        self.trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        lr = float(req.get("lr", 5e-5))
        wd = float(req.get("weight_decay", 0.01))
        self.opt = torch.optim.AdamW(self.trainable_params, lr=lr, weight_decay=wd)

        tok = self.processor.tokenizer
        self.structural_ids = [
            int(tid) for t in STRUCTURAL_TOKENS if (tid := tok.convert_tokens_to_ids(t)) is not None and tid >= 0
        ]
        vram_gb = (torch.cuda.memory_allocated(self.device) / (1024 ** 3)) if torch.cuda.is_available() else 0.0
        return {
            "ok": True,
            "load_s": round(time.perf_counter() - t0, 2),
            "base_snapshot": str(self.snap),
            "device_name": torch.cuda.get_device_name(self.device) if torch.cuda.is_available() else "cpu",
            "vram_gb": round(vram_gb, 2),
            "n_wrapped": len(self.wrapped),
            "n_trainable": sum(p.numel() for p in self.trainable_params),
            "loaded_layers": loaded_layers,
        }

    def handle_train_round(self, req: dict[str, Any]) -> dict[str, Any]:
        assert self.model is not None and self.processor is not None and self.opt is not None
        t0 = time.perf_counter()
        clean_sys = str(req["system_prompt"])
        if "**Lessons from recent attempts**" in clean_sys:
            raise ValueError("H3/H7 violation: train_round received unstripped Lessons block")

        pos_samples = list(req.get("samples", []))
        neg_samples = list(req.get("neg_samples", []))
        if not pos_samples:
            return {"ok": True, "skipped": True, "reason": "no_positive_samples", "steps": 0}

        steps = max(1, int(req.get("steps", 20)))
        grad_accum = max(1, int(req.get("grad_accum", 2)))
        lr = float(req.get("lr", 4.5e-5))
        kl_coef = float(req.get("kl_coef", 0.05))
        neg_coef = float(req.get("neg_coef", 0.0))
        npo_beta = float(req.get("npo_beta", 0.25))
        max_grad_norm = float(req.get("max_grad_norm", 1.0))
        max_kl_stop = float(req.get("max_kl_stop", 0.12))

        for g in self.opt.param_groups:
            g["lr"] = lr

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

        ce_vals: list[float] = []
        kl_vals: list[float] = []
        npo_vals: list[float] = []
        grad_norms: list[float] = []
        seq_lens: list[int] = []
        sup_toks_total = 0
        early_stopped_kl = False
        actual_steps = 0

        pos_cursor = 0
        neg_cursor = 0

        self.model.train()
        for _step_i in range(steps):
            self.opt.zero_grad(set_to_none=True)
            step_kl: list[float] = []
            valid_micros = 0

            for _acc in range(grad_accum):
                sample = pos_samples[pos_cursor % len(pos_samples)]
                pos_cursor += 1
                batch = build_sash_training_batch(self.processor, clean_sys, sample, self.device)
                seq_lens.append(int(batch["_meta_seq_len"]))
                sup_toks_total += int(batch["_meta_supervised"])

                ref_hidden: torch.Tensor | None = None
                if kl_coef > 0.0:
                    set_lora_enabled(self.wrapped, False)
                    try:
                        with torch.no_grad():
                            ref_hidden, _, _ = _extract_sparse_hidden(self.model, batch)
                    finally:
                        set_lora_enabled(self.wrapped, True)

                sel_hidden, sel_labels, sel_weights = _extract_sparse_hidden(self.model, batch)
                loss, ce_v, kl_v = compute_kl_and_ce_loss(
                    self.model.lm_head,
                    sel_hidden,
                    ref_hidden,
                    sel_labels,
                    sel_weights,
                    kl_coef=kl_coef,
                )
                (loss / float(grad_accum)).backward()
                ce_vals.append(ce_v)
                kl_vals.append(kl_v)
                step_kl.append(kl_v)
                valid_micros += 1
                del batch, sel_hidden, ref_hidden, sel_labels, sel_weights, loss

            if neg_coef > 0.0 and neg_samples:
                nsample = neg_samples[neg_cursor % len(neg_samples)]
                neg_cursor += 1
                nbatch = build_sash_training_batch(self.processor, clean_sys, nsample, self.device)
                set_lora_enabled(self.wrapped, False)
                try:
                    with torch.no_grad():
                        n_ref_h, _, _ = _extract_sparse_hidden(self.model, nbatch)
                finally:
                    set_lora_enabled(self.wrapped, True)
                n_sel_h, n_sel_y, _ = _extract_sparse_hidden(self.model, nbatch)
                n_loss, npo_v, _nkl = compute_bounded_npo_loss(
                    self.model.lm_head,
                    n_sel_h,
                    n_ref_h,
                    n_sel_y,
                    exclude_token_ids=self.structural_ids,
                    beta=npo_beta,
                    kl_coef=max(kl_coef, 0.08),
                )
                ((float(neg_coef) / float(grad_accum)) * n_loss).backward()
                npo_vals.append(npo_v)
                del nbatch, n_sel_h, n_ref_h, n_sel_y, n_loss

            if valid_micros > 0:
                gn = float(torch.nn.utils.clip_grad_norm_(self.trainable_params, max_grad_norm).item())
                if np.isfinite(gn):
                    self.opt.step()
                    grad_norms.append(gn)
                    actual_steps += 1
                    self.total_steps += 1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if step_kl and float(np.mean(step_kl)) > max_kl_stop and actual_steps >= 4:
                early_stopped_kl = True
                break

        peak_gb = (torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)) if torch.cuda.is_available() else 0.0
        return {
            "ok": True,
            "skipped": False,
            "steps": actual_steps,
            "total_steps": self.total_steps,
            "n_pos_pool": len(pos_samples),
            "n_neg_pool": len(neg_samples),
            "wall_s": round(time.perf_counter() - t0, 2),
            "peak_vram_gb": round(peak_gb, 2),
            "seq_len_mean": round(float(np.mean(seq_lens)), 1) if seq_lens else 0.0,
            "supervised_tokens_total": sup_toks_total,
            "ce_first": round(ce_vals[0], 4) if ce_vals else 0.0,
            "ce_last": round(ce_vals[-1], 4) if ce_vals else 0.0,
            "ce_mean": round(float(np.mean(ce_vals)), 4) if ce_vals else 0.0,
            "kl_first": round(kl_vals[0], 4) if kl_vals else 0.0,
            "kl_last": round(kl_vals[-1], 4) if kl_vals else 0.0,
            "kl_mean": round(float(np.mean(kl_vals)), 4) if kl_vals else 0.0,
            "npo_mean": round(float(np.mean(npo_vals)), 4) if npo_vals else 0.0,
            "grad_norm_mean": round(float(np.mean(grad_norms)), 4) if grad_norms else 0.0,
            "grad_norm_max": round(float(np.max(grad_norms)), 4) if grad_norms else 0.0,
            "early_stopped_kl": early_stopped_kl,
        }

    def handle_export(self, req: dict[str, Any]) -> dict[str, Any]:
        assert self.snap is not None and self.wrapped
        save_lora_path = req.get("save_lora_path")
        lora_saved = None
        if save_lora_path:
            save_lora_weights(self.wrapped, Path(save_lora_path), meta=req.get("meta"))
            lora_saved = str(save_lora_path)
        tmpfs_dir = Path(req["tmpfs_dir"])
        export_stats = export_merged_tmpfs_checkpoint(self.snap, self.wrapped, tmpfs_dir)
        return {"ok": True, "lora_saved": lora_saved, **export_stats}

    def serve_stdio(self) -> None:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                cmd = str(req.get("cmd", ""))
                if cmd == "init":
                    resp = self.handle_init(req)
                elif cmd == "train_round":
                    resp = self.handle_train_round(req)
                elif cmd == "export":
                    resp = self.handle_export(req)
                elif cmd == "shutdown":
                    sys.stdout.write(json.dumps({"ok": True, "shutdown": True}) + "\n")
                    sys.stdout.flush()
                    return
                else:
                    resp = {"ok": False, "error": f"unknown cmd: {cmd}"}
            except Exception as exc:
                import traceback
                traceback.print_exc(file=sys.stderr)
                resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU-2 BF16 Qwen3.5-9B LoRA worker & standalone merger")
    ap.add_argument("--worker", action="store_true", help="Run persistent JSON-RPC worker on stdin/stdout")
    ap.add_argument("--export-lora", type=Path, default=None, help="Standalone: merge saved LoRA safetensors to tmpfs")
    ap.add_argument("--out-tmpfs", type=Path, default=None, help="Standalone: target tmpfs merged directory")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--include-mlp", action="store_true")
    ap.add_argument("--model-repo", default="LumineResearch/Lumine2-EN")
    args = ap.parse_args()

    worker = PersistentLoRAWorker(model_repo=args.model_repo)
    if args.worker:
        worker.serve_stdio()
        return
    if args.export_lora is not None:
        if args.out_tmpfs is None:
            raise SystemExit("--out-tmpfs is required with --export-lora")
        init_res = worker.handle_init(
            {"rank": args.rank, "alpha": args.alpha, "include_mlp": args.include_mlp, "resume_lora": str(args.export_lora)}
        )
        exp_res = worker.handle_export({"tmpfs_dir": str(args.out_tmpfs)})
        print(json.dumps({"init": init_res, "export": exp_res}, indent=2))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
