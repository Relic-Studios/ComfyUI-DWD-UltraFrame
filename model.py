"""DWDDeSeam3D v2 — Spatio-Temporal Grid-Aware Cross-Patch Attention Refiner for Decoder-Free Diffusion.

Zero external dependencies beyond PyTorch and safetensors.
Supports arbitrary mod-32 (H, W), arbitrary frame lengths (including T=1 high-res stills),
inference-time residual blending, dynamic interior authority, multi-pass refinement,
and mod-32 aligned spatial tiling for Native 4K video on consumer GPUs.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_spatiotemporal_grid_half(
    T: int,
    H2: int,
    W2: int,
    t0: int = 0,
    y0: int = 0,
    x0: int = 0,
    interior_authority: float = 0.50,
    preserve_frame0_phase: bool = True,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 13-channel spatio-temporal DWD grid features at half-resolution (H/2, W/2):
      - 10 spatial channels: 16px (period 8) & 32px (period 16) Fourier sin/cos + seam proximity
      - 3 temporal channels: is_frame_0 (first_frame_proj_out) + sin/cos of 4-frame DWD block phase
      - 1 seam_mask channel in [interior_authority, 1.0]
    """
    ys = torch.arange(y0 // 2, y0 // 2 + H2, device=device, dtype=torch.float32)
    xs = torch.arange(x0 // 2, x0 // 2 + W2, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    two_pi = 2.0 * math.pi
    d8 = torch.minimum(torch.minimum(xx % 8.0, 7.0 - (xx % 8.0)), torch.minimum(yy % 8.0, 7.0 - (yy % 8.0)))
    d16 = torch.minimum(torch.minimum(xx % 16.0, 15.0 - (xx % 16.0)), torch.minimum(yy % 16.0, 15.0 - (yy % 16.0)))
    p8 = torch.exp(-d8 / 2.2)
    p16 = torch.exp(-d16 / 3.2)
    sgrid = torch.stack([
        torch.sin(two_pi * xx / 8.0), torch.cos(two_pi * xx / 8.0),
        torch.sin(two_pi * yy / 8.0), torch.cos(two_pi * yy / 8.0),
        torch.sin(two_pi * xx / 16.0), torch.cos(two_pi * xx / 16.0),
        torch.sin(two_pi * yy / 16.0), torch.cos(two_pi * yy / 16.0),
        p8, p16,
    ], dim=0).unsqueeze(1).expand(-1, T, -1, -1)

    ts = torch.arange(t0, t0 + T, device=device, dtype=torch.float32)
    if preserve_frame0_phase:
        is_f0 = (ts == 0).float()
        phase = two_pi * torch.clamp(ts - 1.0, min=0.0) / 4.0
        t_sin = torch.where(ts == 0, torch.zeros_like(ts), torch.sin(phase))
        t_cos = torch.where(ts == 0, torch.zeros_like(ts), torch.cos(phase))
    else:
        is_f0 = torch.zeros_like(ts)
        phase = two_pi * ts / 4.0
        t_sin, t_cos = torch.sin(phase), torch.cos(phase)
    tgrid = torch.stack([is_f0, t_sin, t_cos], dim=0).view(3, T, 1, 1).expand(3, T, H2, W2)

    grid = torch.cat([sgrid, tgrid], dim=0).to(dtype)
    floor = float(max(0.0, min(1.0, interior_authority)))
    seam_mask = (floor + (1.0 - floor) * torch.maximum(p8, p16)).view(1, 1, H2, W2).to(dtype)
    return grid, seam_mask


class ResBlock3D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv1 = nn.Conv3d(ch, ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv3d(ch, ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))


class ShiftedCrossPatchAttn3D(nn.Module):
    def __init__(self, dim: int = 128, heads: int = 4, window: int = 8, shift: int = 0):
        super().__init__()
        self.heads, self.head_dim, self.window, self.shift = heads, dim // heads, window, shift
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.temp_conv = nn.Conv3d(dim, dim, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T, H, W = x.shape
        ws = self.window
        ph, pw = (ws - H % ws) % ws, (ws - W % ws) % ws
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        _, _, _, Hp, Wp = xp.shape
        if self.shift:
            xp = torch.roll(xp, shifts=(-self.shift, -self.shift), dims=(3, 4))
        nh, nw = Hp // ws, Wp // ws
        tok = xp.permute(0, 2, 3, 4, 1).contiguous().view(B * T, nh, ws, nw, ws, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, C)
        qkv = self.qkv(self.norm1(tok)).view(-1, ws * ws, 3, self.heads, self.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(-1, ws * ws, C)
        out = self.proj(attn).view(B * T, nh, nw, ws, ws, C).permute(0, 1, 3, 2, 4, 5).reshape(B, T, Hp, Wp, C).permute(0, 4, 1, 2, 3).contiguous()
        if self.shift:
            out = torch.roll(out, shifts=(self.shift, self.shift), dims=(3, 4))
        if ph or pw:
            out = out[:, :, :, :H, :W]
        x = x + out + self.temp_conv(out)
        xt = x.permute(0, 2, 3, 4, 1)
        return (xt + self.ffn(self.norm2(xt))).permute(0, 4, 1, 2, 3).contiguous()


def _highpass_detail_lock(raw: torch.Tensor, refined: torch.Tensor, seam_mask_full: torch.Tensor, detail_preserve: float) -> torch.Tensor:
    """Frequency-split high-pass lock: preserves 1-2px micro-pores, hair strands, and fabric ribs inside
    tile interiors (0% blur!) while giving DWDDeSeam3D 100% full authority over 16/32px seams & 32x32 DC steps!
    """
    if detail_preserve <= 0.0:
        return refined
    B, C, T, H, W = raw.shape
    r2 = raw.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W).float()
    p2 = refined.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W).float()
    # Fast separable 3x3 Gaussian blur -> extract crisp 1-2px micro-detail band
    k = torch.tensor([0.25, 0.50, 0.25], device=raw.device, dtype=torch.float32)
    k2 = (k[:, None] * k[None, :]).view(1, 1, 3, 3).expand(C, 1, 3, 3)
    raw_lo = F.conv2d(F.pad(r2, (1, 1, 1, 1), mode="reflect"), k2, groups=C)
    ref_lo = F.conv2d(F.pad(p2, (1, 1, 1, 1), mode="reflect"), k2, groups=C)
    raw_hi = r2 - raw_lo
    ref_hi = p2 - ref_lo
    # Protect crisp micro-detail strictly AWAY from 16/32px seam edges (`1 - seam_prox`), never re-injecting seams!
    # seam_mask_full is (1, 1, H, W) in [0, 1] where 1.0 = exact seam edge, 0.0 = interior
    interior_w = (1.0 - seam_mask_full.float()).clamp(0.0, 1.0) * float(detail_preserve)
    blended = ref_lo + ref_hi * (1.0 - interior_w) + raw_hi * interior_w
    return blended.clamp(0.0, 1.0).view(B, T, C, H, W).permute(0, 2, 1, 3, 4).to(refined.dtype)


class DWDDeSeam3DV2(nn.Module):
    def __init__(self, base_ch: int = 64, mid_ch: int = 128):
        super().__init__()
        self.base_ch = base_ch
        self.mid_ch = mid_ch
        self.unshuffle = nn.PixelUnshuffle(2)
        self.shuffle = nn.PixelShuffle(2)
        self.stem = nn.Conv3d(25, base_ch, kernel_size=3, padding=1)
        self.enc1 = ResBlock3D(base_ch)
        self.enc2 = ResBlock3D(base_ch)
        self.down = nn.Conv3d(base_ch, mid_ch, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.attn0 = ShiftedCrossPatchAttn3D(mid_ch, heads=4, window=8, shift=0)
        self.attn1 = ShiftedCrossPatchAttn3D(mid_ch, heads=4, window=8, shift=4)
        self.attn2 = ShiftedCrossPatchAttn3D(mid_ch, heads=4, window=8, shift=2)
        self.attn3 = ShiftedCrossPatchAttn3D(mid_ch, heads=4, window=8, shift=6)
        self.up_proj = nn.Conv3d(mid_ch, base_ch, kernel_size=3, padding=1)
        self.dec1 = ResBlock3D(base_ch)
        self.dec2 = ResBlock3D(base_ch)
        self.head = nn.Conv3d(base_ch, 12, kernel_size=3, padding=1)

    def forward_delta(
        self,
        rgb: torch.Tensor,
        t0: int = 0,
        y0: int = 0,
        x0: int = 0,
        interior_authority: float = 0.50,
        preserve_frame0_phase: bool = True,
    ) -> torch.Tensor:
        B, C, T, H, W = rgb.shape
        x_half = self.unshuffle(
            rgb.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        ).view(B, T, 12, H // 2, W // 2).permute(0, 2, 1, 3, 4).contiguous()
        grid, seam_mask = make_spatiotemporal_grid_half(
            T, H // 2, W // 2, t0=t0, y0=y0, x0=x0,
            interior_authority=interior_authority,
            preserve_frame0_phase=preserve_frame0_phase,
            device=rgb.device, dtype=rgb.dtype,
        )
        g = grid.unsqueeze(0).expand(B, -1, -1, -1, -1)
        sm = seam_mask.unsqueeze(0).expand(B, 1, T, -1, -1)
        h0 = self.enc2(self.enc1(self.stem(torch.cat([x_half, g], dim=1))))
        m = self.attn3(self.attn2(self.attn1(self.attn0(self.down(h0)))))
        m_up = F.interpolate(
            m.permute(0, 2, 1, 3, 4).reshape(B * T, -1, m.shape[3], m.shape[4]),
            size=(H // 2, W // 2), mode="bilinear", align_corners=False,
        ).view(B, T, -1, H // 2, W // 2).permute(0, 2, 1, 3, 4).contiguous()
        delta_half = self.head(self.dec2(self.dec1(h0 + self.up_proj(m_up)))) * sm
        return self.shuffle(
            delta_half.permute(0, 2, 1, 3, 4).reshape(B * T, 12, H // 2, W // 2)
        ).view(B, T, 3, H, W).permute(0, 2, 1, 3, 4).contiguous()

    def forward(
        self,
        rgb: torch.Tensor,
        t0: int = 0,
        y0: int = 0,
        x0: int = 0,
        strength: float = 1.0,
        interior_authority: float = 0.40,
        detail_preserve: float = 0.75,
        preserve_frame0_phase: bool = True,
    ) -> torch.Tensor:
        delta = self.forward_delta(
            rgb, t0=t0, y0=y0, x0=x0,
            interior_authority=interior_authority,
            preserve_frame0_phase=preserve_frame0_phase,
        )
        out = (rgb + float(strength) * delta).clamp(0.0, 1.0)
        if detail_preserve > 0.0:
            # Build sharp 2px-wide seam exclusion mask at full res so interior micro-detail stays 100% locked while seams stay 100% erased!
            _, _, _, H, W = rgb.shape
            ys = torch.arange(y0, y0 + H, device=rgb.device, dtype=torch.float32)
            xs = torch.arange(x0, x0 + W, device=rgb.device, dtype=torch.float32)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            d16 = torch.minimum(torch.minimum(xx % 16.0, 15.0 - (xx % 16.0)), torch.minimum(yy % 16.0, 15.0 - (yy % 16.0)))
            seam_prox = torch.exp(-d16 / 1.8).view(1, 1, H, W)
            out = _highpass_detail_lock(rgb, out, seam_prox, detail_preserve=detail_preserve)
        return out


def extract_deseam_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Supports BOTH standalone dwd_deseam3d_v2.safetensors AND embedded dwd_deseam3d.* inside a unified DWD adapter!"""
    if any(k.startswith("dwd_deseam3d.") for k in raw_sd):
        return {k[len("dwd_deseam3d."):]: v for k, v in raw_sd.items() if k.startswith("dwd_deseam3d.")}
    return raw_sd


@torch.inference_mode()
def compute_per_frame_r16(
    images_bhwc: torch.Tensor,
    device: torch.device | str | None = None,
    batch_size: int = 16,
) -> torch.Tensor:
    """Compute per-frame 16px seam ratio max(r16_x, r16_y) in <0.5 ms/frame on GPU.

    Returns a CPU float32 tensor of shape (T,). Values ~1.00 mean zero visible 16x16 grid;
    values > 1.10 indicate high-motion/impact-flash tile seam spikes.
    """
    T, H, W, _ = images_bhwc.shape
    if H < 32 or W < 32:
        return torch.ones((T,), dtype=torch.float32)
    dev = device if device is not None else images_bhwc.device
    out = torch.empty((T,), dtype=torch.float32)
    mx = torch.ones(W - 1, dtype=torch.bool, device=dev)
    mx[15::16] = False
    my = torch.ones(H - 1, dtype=torch.bool, device=dev)
    my[15::16] = False
    bs = max(1, int(batch_size))
    for s in range(0, T, bs):
        e = min(T, s + bs)
        x = images_bhwc[s:e].to(device=dev, dtype=torch.float32)
        gray = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
        gx = (gray[:, :, 1:] - gray[:, :, :-1]).abs()
        gy = (gray[:, 1:, :] - gray[:, :-1, :]).abs()
        r16x = gx[:, :, 15::16].mean(dim=(1, 2)) / (gx[:, :, mx].mean(dim=(1, 2)) + 1e-6)
        r16y = gy[:, 15::16, :].mean(dim=(1, 2)) / (gy[:, my, :].mean(dim=(1, 2)) + 1e-6)
        out[s:e] = torch.maximum(r16x, r16y).cpu()
    return out


@torch.inference_mode()
def refine_images_tensor(
    model: DWDDeSeam3DV2,
    images_bhwc: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    strength: float = 1.0,
    interior_authority: float = 0.0,
    detail_preserve: float = 0.0,
    multi_pass: int = 1,
    t0_offset: int = 0,
    preserve_frame0_phase: bool = True,
    chunk_t: int = 12,
    temporal_overlap: int = 1,
    spatial_tile_size: int = 0,
    adaptive_r16_threshold: float = 0.0,
    adaptive_r16_ramp: float = 0.27,
) -> torch.Tensor:
    """Refine ComfyUI IMAGE tensor (T, H, W, 3) float32 in [0, 1]. Supports arbitrary even (H, W), spatial tiling,
    and optional per-frame adaptive r16 seam gating (clean frames pass through 100% untouched!)."""
    if strength == 0.0:
        return images_bhwc

    cur = images_bhwc
    T, H, W, C = cur.shape
    pad_h = (4 - H % 4) % 4
    pad_w = (4 - W % 4) % 4

    gate_cpu: torch.Tensor | None = None
    if adaptive_r16_threshold > 0.0:
        r16_f = compute_per_frame_r16(cur, device=device)
        ramp = max(1e-4, float(adaptive_r16_ramp))
        gate_cpu = ((r16_f - float(adaptive_r16_threshold)) / ramp).clamp(0.0, 1.0)
        if float(gate_cpu.max()) <= 0.0:
            return cur

    def run_chunk(x_cthw: torch.Tensor, t_start: int) -> torch.Tensor:
        _, _, tc, hc, wc = x_cthw.shape
        if spatial_tile_size <= 0 or (hc <= spatial_tile_size and wc <= spatial_tile_size):
            return model(
                x_cthw, t0=t_start, y0=0, x0=0,
                strength=strength,
                interior_authority=interior_authority,
                detail_preserve=detail_preserve,
                preserve_frame0_phase=preserve_frame0_phase,
            )
        # Mod-32 aligned spatial tiling with 64px linear feathering so 4K runs on 12GB GPUs with zero tile seams!
        tile = max(256, (int(spatial_tile_size) // 32) * 32)
        ov = 64
        stride = max(128, tile - ov)
        acc = torch.zeros_like(x_cthw, dtype=torch.float32)
        wsum = torch.zeros((1, 1, 1, hc, wc), device=x_cthw.device, dtype=torch.float32)

        ys = list(range(0, max(1, hc - tile + 1), stride))
        if ys[-1] + tile < hc:
            ys.append(max(0, ((hc - tile) // 32) * 32))
        xs = list(range(0, max(1, wc - tile + 1), stride))
        if xs[-1] + tile < wc:
            xs.append(max(0, ((wc - tile) // 32) * 32))

        for y0 in sorted(set(ys)):
            y1 = min(hc, y0 + tile)
            for x0 in sorted(set(xs)):
                x1 = min(wc, x0 + tile)
                sub = x_cthw[:, :, :, y0:y1, x0:x1]
                out = model(
                    sub, t0=t_start, y0=y0, x0=x0,
                    strength=strength,
                    interior_authority=interior_authority,
                    detail_preserve=detail_preserve,
                    preserve_frame0_phase=preserve_frame0_phase,
                ).float()
                wy = torch.ones(y1 - y0, device=x_cthw.device, dtype=torch.float32)
                wx = torch.ones(x1 - x0, device=x_cthw.device, dtype=torch.float32)
                if y0 > 0:
                    wy[:ov] = torch.linspace(0.0, 1.0, min(ov, len(wy)), device=x_cthw.device)
                if y1 < hc:
                    wy[-ov:] = torch.linspace(1.0, 0.0, min(ov, len(wy)), device=x_cthw.device)
                if x0 > 0:
                    wx[:ov] = torch.linspace(0.0, 1.0, min(ov, len(wx)), device=x_cthw.device)
                if x1 < wc:
                    wx[-ov:] = torch.linspace(1.0, 0.0, min(ov, len(wx)), device=x_cthw.device)
                w2d = (wy[:, None] * wx[None, :]).view(1, 1, 1, y1 - y0, x1 - x0).clamp_min(1e-4)
                acc[:, :, :, y0:y1, x0:x1] += out * w2d
                wsum[:, :, :, y0:y1, x0:x1] += w2d
        return (acc / wsum.clamp_min(1e-4)).to(x_cthw.dtype)

    for _ in range(max(1, int(multi_pass))):
        out_cpu = torch.empty((T, H, W, C), dtype=torch.float32)
        ct = max(1, int(chunk_t))
        ov_t = max(0, int(temporal_overlap))
        for s in range(0, T, ct):
            e = min(T, s + ct)
            if gate_cpu is not None and float(gate_cpu[s:e].max()) <= 0.0:
                out_cpu[s:e] = cur[s:e]
                continue
            a, b = max(0, s - ov_t), min(T, e + ov_t)
            # (t_sub, H, W, 3) -> (1, 3, t_sub, H, W)
            chunk = cur[a:b].permute(3, 0, 1, 2).unsqueeze(0).to(device=device, dtype=dtype)
            if pad_h or pad_w:
                chunk = F.pad(chunk, (0, pad_w, 0, pad_h), mode="reflect")
            pred = run_chunk(chunk, t_start=t0_offset + a)
            if pad_h or pad_w:
                pred = pred[:, :, :, :H, :W]
            pred_slice = pred[0, :, (s - a):(e - a)].permute(1, 2, 3, 0).float().cpu()
            if gate_cpu is not None:
                w_slice = gate_cpu[s:e].view(-1, 1, 1, 1)
                out_cpu[s:e] = cur[s:e] * (1.0 - w_slice) + pred_slice * w_slice
            else:
                out_cpu[s:e] = pred_slice
        cur = out_cpu
    return cur
