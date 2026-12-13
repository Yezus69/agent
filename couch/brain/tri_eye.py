import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForDepthEstimation

DINO_NAME = "facebook/dinov3-vitb16-pretrain-lvd1689m"
DEPTH_NAME = "depth-anything/Depth-Anything-V2-Small-hf"
VJEPA_NAME = "facebook/vjepa2-vitl-fpc64-256"

GRID_H, GRID_W = 15, 20
DEPTH_HW = (210, 280)
VJEPA_HW = (128, 128)
VJEPA_T = 4

_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def _capture_graph(device: torch.device, fn, static_in: torch.Tensor):
    s = torch.cuda.Stream(device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.no_grad(), torch.cuda.stream(s):
        for _ in range(3):
            fn(static_in)
    torch.cuda.current_stream(device).wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(g, stream=s):
        static_out = fn(static_in)
    return g, static_out


class TriEye:
    """Frozen H2-clean real-world physical perception backbone:
    DINOv3-B/16 (240x320 -> 15x20 spatial semantics & correspondence)
    + Depth-Anything-V2-Small (210x280 -> 15x20 relative 3D depth, edges, slopes, temporal delta)
    + V-JEPA 2 ViT-L (T=4 128x128 -> 8x8 spatiotemporal physics & motion).
    """

    def __init__(self, device="cuda:0", batch_size: int = 1, use_vjepa: bool = True, use_cudagraph: bool = True):
        self.device = torch.device(device)
        self.bs = int(batch_size)
        self.use_vjepa = bool(use_vjepa)
        self.use_cg = bool(use_cudagraph) and self.device.type == "cuda"
        self.mean = _MEAN.to(self.device)
        self.std = _STD.to(self.device)

        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.dtype = dtype

        self.dino = AutoModel.from_pretrained(DINO_NAME, dtype=dtype).to(self.device).eval().requires_grad_(False)
        self.depth = AutoModelForDepthEstimation.from_pretrained(DEPTH_NAME, dtype=dtype).to(self.device).eval().requires_grad_(False)
        self.vjepa = (
            AutoModel.from_pretrained(VJEPA_NAME, dtype=dtype).to(self.device).eval().requires_grad_(False)
            if self.use_vjepa
            else None
        )

        self._build_graphs(self.bs)
        self.reset(self.bs)

    def _build_graphs(self, bs: int):
        self.bs = int(bs)
        if not self.use_cg:
            self.cg_dino = self.cg_depth = self.cg_vj = None
            return
        self.in_dino = torch.zeros(bs, 3, 240, 320, device=self.device, dtype=self.dtype)
        self.cg_dino, self.out_dino = _capture_graph(
            self.device, lambda x: self.dino(pixel_values=x).last_hidden_state, self.in_dino
        )

        self.in_depth = torch.zeros(bs, 3, *DEPTH_HW, device=self.device, dtype=self.dtype)
        self.cg_depth, self.out_depth = _capture_graph(
            self.device, lambda x: self.depth(pixel_values=x).predicted_depth, self.in_depth
        )

        if self.vjepa is not None:
            self.in_vj = torch.zeros(bs, VJEPA_T, 3, *VJEPA_HW, device=self.device, dtype=self.dtype)
            self.cg_vj, self.out_vj = _capture_graph(
                self.device,
                lambda x: self.vjepa(pixel_values_videos=x, skip_predictor=True).last_hidden_state,
                self.in_vj,
            )
        else:
            self.cg_vj = None

    def reset(self, n: int | None = None):
        if n is not None and int(n) != self.bs:
            self._build_graphs(int(n))
        self.prev_p = None
        self.prev_d = None
        self.bg_ring = None
        self.cls_ring = None
        self.cls_age = None
        self.ring_idx = 0
        self.cls_ring_idx = 0
        self.vid_buf = (
            torch.zeros(self.bs, VJEPA_T, 3, *VJEPA_HW, device=self.device, dtype=self.dtype)
            if self.use_vjepa
            else None
        )
        self.vid_init = np.zeros(self.bs, dtype=bool)

    @torch.no_grad()
    def encode_static(self, frames: np.ndarray) -> dict[str, torch.Tensor]:
        """Stateless single-batch DINOv3 + Depth pass (for flip augmentation or offline batches)."""
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device, non_blocking=True)
        if x.ndim == 3:
            x = x[None]
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        if tuple(x.shape[-2:]) != (240, 320):
            x = F.interpolate(x, (240, 320), mode="bilinear", align_corners=False)
        x_norm = (x - self.mean) / self.std
        x_dino = x_norm.to(self.dtype)
        x_dep = F.interpolate(x_norm, DEPTH_HW, mode="bilinear", align_corners=False).to(self.dtype)

        b = x_dino.shape[0]
        if self.use_cg and b == self.bs:
            self.in_dino.copy_(x_dino)
            self.cg_dino.replay()
            d_all = self.out_dino.clone()

            self.in_depth.copy_(x_dep)
            self.cg_depth.replay()
            dep_raw = self.out_depth.clone()
        else:
            d_all = self.dino(pixel_values=x_dino).last_hidden_state
            dep_raw = self.depth(pixel_values=x_dep).predicted_depth

        patches = d_all[:, 5:].half()
        cls = d_all[:, 0].half()
        dep_grid = F.interpolate(dep_raw[:, None].float(), (GRID_H, GRID_W), mode="bilinear", align_corners=False)[:, 0]
        dep_med = dep_grid.flatten(1).median(dim=-1).values[:, None, None]
        dep_std = dep_grid.flatten(1).std(dim=-1).clamp_min(1e-3)[:, None, None]
        dep_n = ((dep_grid - dep_med) / dep_std).clamp(-4.0, 4.0)
        return {"p": patches, "cls": cls, "depth_raw": dep_grid, "depth_hi": dep_raw, "depth_n": dep_n, "x_norm": x_norm}

    @torch.no_grad()
    def step(self, frames: np.ndarray, first: np.ndarray | None = None) -> dict[str, torch.Tensor | np.ndarray]:
        """Streaming real-time step across all 3 physical priors + pure-pixel motion/stall cues."""
        b = len(frames)
        if b != self.bs:
            self.reset(b)
        first_np = np.zeros(b, dtype=bool) if first is None else np.asarray(first, dtype=bool)
        first_t = torch.as_tensor(first_np, device=self.device, dtype=torch.bool)

        st = self.encode_static(frames)
        p, cls, d_raw, d_hi, d_n, x_norm = st["p"], st["cls"], st["depth_raw"], st["depth_hi"], st["depth_n"], st["x_norm"]

        # Depth spatial gradients (vertical edges = doorways/pillars/fences, horizontal edges = ledges/slopes/drops)
        gx = F.pad(d_n[:, :, 1:] - d_n[:, :, :-1], (0, 1))
        gy = F.pad(d_n[:, 1:, :] - d_n[:, :-1, :], (0, 0, 0, 1))

        if self.prev_p is None:
            dp = torch.zeros_like(p)
            dd = torch.zeros_like(d_n)
            self.prev_p = p.clone()
            self.prev_d = d_n.clone()
        else:
            prev_p = torch.where(first_t[:, None, None], p, self.prev_p)
            prev_d = torch.where(first_t[:, None, None], d_n, self.prev_d)
            dp = p - prev_p
            dd = (d_n - prev_d).clamp(-3.0, 3.0)
            self.prev_p = p.clone()
            self.prev_d = d_n.clone()

        depth_map = torch.stack([d_n, gx, gy, dd], dim=1).half()  # (B, 4, 15, 20)
        depth_mot = dd[:, 2:10].abs().mean(dim=(1, 2)).cpu().numpy().astype(np.float32)

        # Background-region DINOv3 patch similarity over 4 ticks (muzzle-flash & avatar invariant)
        p_grid = F.normalize(p.float().view(b, GRID_H, GRID_W, -1), dim=-1)
        # Exclude bottom center avatar/weapon (rows 10..14, cols 6..14) and top HUD row (0..1)
        bg = p_grid[:, 2:10].reshape(b, -1, p.shape[-1])
        if self.bg_ring is None:
            self.bg_ring = bg.unsqueeze(0).repeat(4, 1, 1, 1)
            self.ring_idx = 0
            sim4 = np.zeros(b, dtype=np.float32)
        else:
            prev_bg4 = self.bg_ring[self.ring_idx % 4]
            sim4 = torch.quantile((bg * prev_bg4).sum(dim=-1), 0.75, dim=-1).cpu().numpy()
            if first_np.any():
                for k in range(4):
                    self.bg_ring[k, first_t] = bg[first_t]
                sim4[first_np] = 0.0
            self.bg_ring[self.ring_idx % 4] = bg
            self.ring_idx += 1

        # 300-tick (30.0s round-robin) global DINOv3 CLS ring: cos16 (1.6s stall) + loop_sim (max sim over 1.6s..30.0s catches wide loops!)
        cls_u = F.normalize(cls.float(), dim=-1)
        if self.cls_ring is None:
            self.cls_ring = torch.zeros(b, 300, cls_u.shape[-1], device=self.device, dtype=torch.float32)
            self.cls_age = torch.full((b, 300), -1, device=self.device, dtype=torch.int32)
            self.cls_ring_idx = 0
            cos16 = np.zeros(b, dtype=np.float32)
            loop_sim = np.zeros(b, dtype=np.float32)
        else:
            if first_np.any():
                self.cls_age[first_t] = -1
            valid_m = self.cls_age >= 0
            self.cls_age = torch.where(valid_m, self.cls_age + 1, self.cls_age)
            sim_all = torch.bmm(self.cls_ring, cls_u.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0)
            cos16_t = sim_all.masked_fill(self.cls_age != 16, 0.0).amax(dim=-1)
            loop_t = sim_all.masked_fill(self.cls_age < 16, 0.0).amax(dim=-1)
            cos16 = cos16_t.cpu().numpy().astype(np.float32)
            loop_sim = loop_t.cpu().numpy().astype(np.float32)
        slot = self.cls_ring_idx % 300
        self.cls_ring[:, slot] = cls_u
        self.cls_age[:, slot] = 0
        self.cls_ring_idx += 1

        # V-JEPA 2 T=4 streaming video physics
        if self.use_vjepa:
            xv = F.interpolate(x_norm, VJEPA_HW, mode="bilinear", align_corners=False).to(self.dtype)
            reset_v = first_np | (~self.vid_init)
            if reset_v.any():
                rt = torch.as_tensor(reset_v, device=self.device, dtype=torch.bool)
                self.vid_buf[rt] = xv[rt, None].expand(-1, VJEPA_T, -1, -1, -1)
                self.vid_init[reset_v] = True
            keep_v = ~reset_v
            if keep_v.any():
                kt = torch.as_tensor(keep_v, device=self.device, dtype=torch.bool)
                self.vid_buf[kt, :-1] = self.vid_buf[kt, 1:]
                self.vid_buf[kt, -1] = xv[kt]

            if self.use_cg and b == self.bs:
                self.in_vj.copy_(self.vid_buf)
                self.cg_vj.replay()
                vj = self.out_vj.clone().float()
            else:
                vj = self.vjepa(pixel_values_videos=self.vid_buf, skip_predictor=True).last_hidden_state.float()

            # Two temporal tubelets (0: t-3..t-2, 1: t-1..t), 8x8 spatial patches each
            t0_tok, t1_tok = vj[:, :64], vj[:, 64:]
            vj_mot = F.rms_norm(t1_tok - t0_tok, (t1_tok.shape[-1],))
            cos_vj = (F.normalize(t0_tok, dim=-1) * F.normalize(t1_tok, dim=-1)).sum(dim=-1)
            vj_dyn_norm = (1.0 - cos_vj).mean(dim=-1).clamp_min(0.0).cpu().numpy().astype(np.float32)
            vj_mot_grid = vj_mot.view(b, 8, 8, -1).permute(0, 3, 1, 2).half()  # (B, 1024, 8, 8)
            vj_pool = vj_mot.mean(dim=1).half()  # (B, 1024)
        else:
            vj_mot_grid = torch.zeros(b, 1024, 8, 8, device=self.device, dtype=torch.float16)
            vj_pool = torch.zeros(b, 1024, device=self.device, dtype=torch.float16)
            vj_dyn_norm = np.zeros(b, dtype=np.float32)

        # Pure-pixel screen fade detection (solid dark or uniform bright-white transitions; preserves high-contrast dark/white menus!)
        sub = frames[:, ::4, ::4].reshape(b, -1).astype(np.float32)
        lum = sub.mean(axis=1)
        fstd = sub.std(axis=1)
        is_fade = ((lum < 32.0) & (fstd < 18.0)) | ((lum > 232.0) & (fstd < 18.0))

        return {
            "p": p,                    # (B, 300, 768) fp16
            "dp": dp,                  # (B, 300, 768) fp16
            "cls": cls,                # (B, 768) fp16
            "depth_raw": d_raw,        # (B, 15, 20) fp32
            "depth_hi": d_hi,          # (B, H_d, W_d) fp16/fp32 full-res Depth-Anything-V2
            "depth_map": depth_map,    # (B, 4, 15, 20) fp16
            "vj_grid": vj_mot_grid,    # (B, 1024, 8, 8) fp16
            "vj_pool": vj_pool,        # (B, 1024) fp16
            "sim4": sim4,              # (B,) fp32
            "cos16": cos16,            # (B,) fp32
            "loop_sim": loop_sim,      # (B,) fp32
            "depth_mot": depth_mot,    # (B,) fp32
            "vj_dyn": vj_dyn_norm,     # (B,) fp32
            "is_fade": is_fade,        # (B,) bool
        }
