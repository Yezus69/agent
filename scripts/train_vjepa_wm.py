from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from couch.brain.recap_trainer import ExperienceBank, RecapConfig, RecapTrainer
from couch.brain.value_critic import DistributionalValueNet
from couch.brain.vjepa_wm import LatentWorldModel, WorldModelTrainConfig, train_vjepa_world_model


class _DummyS1:
    def __init__(self, device: torch.device) -> None:
        self.device_obj = device

    def trainable_parameters(self):
        return [torch.nn.Parameter(torch.zeros(1, device=self.device_obj))]


def main() -> None:
    ap = argparse.ArgumentParser(description="Train V-JEPA 2 aligned LatentWorldModel on ExperienceBank (Phase 4B, H1-H7 strict)")
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--vnet-ckpt", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--vjepa-samples", type=int, default=768)
    ap.add_argument("--horizon-ticks", type=int, default=4)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--no-vjepa", action="store_true")
    args = ap.parse_args()

    dev = torch.device(f"cuda:{args.gpu}")
    bank = ExperienceBank(max_episodes=200)
    n_l = bank.load(args.bank)
    print(f"[WM] Loaded {n_l} episodes from {args.bank}", flush=True)

    # Relabel advantages with DistributionalValueNet so pred_adv learns exact action-conditioned advantages
    vnet = DistributionalValueNet().to(dev)
    if args.vnet_ckpt and args.vnet_ckpt.exists():
        vnet.load_state_dict(torch.load(args.vnet_ckpt, map_location=dev, weights_only=True))
    vnet.eval()
    recap = RecapTrainer(_DummyS1(dev), vnet, RecapConfig(value_steps=1, policy_steps=1))  # type: ignore[arg-type]
    if not (args.vnet_ckpt and args.vnet_ckpt.exists()):
        recap.train_value_critic(bank, steps=400)
    adv_stats = recap.relabel_advantages(bank)
    print(f"[WM] Relabeled advantages: opt_frac={adv_stats.get('frac_opt', 0.0):.3f}", flush=True)

    wm = LatentWorldModel(horizon_ticks=args.horizon_ticks).to(dev)
    stats = train_vjepa_world_model(
        bank,
        wm,
        cfg=WorldModelTrainConfig(
            steps=args.steps,
            vjepa_samples=args.vjepa_samples,
            horizon_ticks=args.horizon_ticks,
        ),
        use_vjepa_teacher=not args.no_vjepa,
        device=dev,
    )
    out = args.out.resolve()
    wm.save(out, meta={"bank": str(args.bank), "stats": stats})
    print("[WM] Saved:", out, json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
