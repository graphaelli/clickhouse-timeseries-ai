#!/usr/bin/env python3
"""Export Chronos-3's numerical forecasting core to ONNX and verify parity against PyTorch.

Design:
- Keeps lightweight, non-tensor/statistical preprocessing (InstanceNorm, patching,
  frame scale features, first-observed position anchoring) and monotone quantile
  unscaling in the caller (TypeScript in browser / Python in parity tests).
- Exports the entire neural network (input patch embedding, REG token, no-text sentinels,
  frame MLP, full Time+Group+FFN encoder with RoPE & SeriesPhase, output patch head)
  using pure standard ONNX ops (no nanmean, sort, scatter_reduce, cumsum, or custom SDPA)
  so it runs cleanly on both onnxruntime-web WebGPU and WASM backends.
- Drops unused weights (aggregation_head, text.projector, text.tags) to shrink browser downloads.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from chronos import Chronos3Pipeline
from chronos.chronos3.layers import GroupSelfAttention, MHA, RMSNorm, SeriesPhase, TimeRoPE
from chronos.chronos3.model import Chronos3Model


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_turn(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + rotate_half(x) * sin


class OnnxMHA(nn.Module):
    """ONNX/WebGPU-friendly mirror of chronos.chronos3.layers.MHA."""

    def __init__(self, mha: MHA):
        super().__init__()
        self.n_heads = mha.n_heads
        self.kv_proj_dim = mha.kv_proj_dim
        self.q = mha.q
        self.k = mha.k
        self.v = mha.v
        self.o = mha.o
        self.q_norm = mha.q_norm
        self.k_norm = mha.k_norm
        self.rope: TimeRoPE | None = mha.rope
        self.logn_gain = mha.logn_gain

    def _rms_norm(self, norm: RMSNorm, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(-1, keepdim=True)
        return norm.weight * (x * torch.rsqrt(var + norm.variance_epsilon))

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        query_logn: torch.Tensor | None = None,
        rotation: tuple[torch.Tensor, torch.Tensor, int] | None = None,
        num_queries: torch.Tensor | None = None,
    ) -> torch.Tensor:
        L, S, _ = hidden_states.shape
        q_in = hidden_states if num_queries is None else hidden_states[:, -num_queries:]
        q_len = q_in.shape[1]

        query = self.q(q_in).reshape(L, q_len, self.n_heads, self.kv_proj_dim)
        key = self.k(hidden_states).reshape(L, S, self.n_heads, self.kv_proj_dim)
        value = self.v(hidden_states).reshape(L, S, self.n_heads, self.kv_proj_dim)

        query = self._rms_norm(self.q_norm, query)
        key = self._rms_norm(self.k_norm, key)

        if self.logn_gain is not None:
            assert query_logn is not None
            ql = query_logn if num_queries is None else query_logn[:, -num_queries:]
            factor = ql.unsqueeze(-1) * self.logn_gain  # (L, q_len, heads)
            query = query * factor.unsqueeze(-1)

        if self.rope is not None:
            assert position_ids is not None
            freqs = position_ids.unsqueeze(-1).float() * self.rope.inv_freq.float()
            emb = torch.cat((freqs, freqs), dim=-1)
            time_cos = emb.cos().unsqueeze(-2)  # (B, T, 1, d_kv)
            time_sin = emb.sin().unsqueeze(-2)
            q_cos = time_cos if num_queries is None else time_cos[:, -num_queries:]
            q_sin = time_sin if num_queries is None else time_sin[:, -num_queries:]
            query = apply_turn(query, q_cos, q_sin)
            key = apply_turn(key, time_cos, time_sin)

        if rotation is not None:
            cos, sin, unturned = rotation
            turned_q = apply_turn(query, cos, sin)
            turned_k = apply_turn(key, cos, sin)
            if unturned > 0:
                positions = (torch.arange(key.shape[0], device=key.device) >= unturned)[:, None, None, None]
                query = torch.where(positions, turned_q, query)
                key = torch.where(positions, turned_k, key)
            else:
                query, key = turned_q, turned_k

        # (L, heads, q_len/S, d_kv)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        # Explicit attention with scale=1.0 (matches Chronos-3 QK-norm design)
        scores = torch.matmul(query, key.transpose(-2, -1)) + mask
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, value)
        out = out.transpose(1, 2).reshape(L, q_len, self.n_heads * self.kv_proj_dim)
        return self.o(out)


class OnnxSeriesPhase(nn.Module):
    def __init__(self, sp: SeriesPhase):
        super().__init__()
        self.signal = sp.signal
        self.variance_epsilon = sp.variance_epsilon
        self.register_buffer("speeds", sp.speeds.float(), persistent=True)
        self.register_buffer("turned", sp.turned, persistent=True)

    def forward(
        self, hidden_states: torch.Tensor, context_mask: torch.Tensor, offset: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = context_mask.shape[1]
        mask = context_mask.unsqueeze(-1).float()
        count = mask.sum(dim=1).clamp(min=1.0).unsqueeze(-1)  # (B, 1, 1)
        x = hidden_states[:, offset : offset + n]
        u = torch.matmul(x, self.signal.T) * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        u = u * mask  # (B, n, heads)
        # Keep n dynamic in ONNX trace (avoid Python float(n) constant-folding!)
        idx = torch.arange(n, device=x.device, dtype=torch.float32)
        n_dyn = torch.ones_like(idx).sum()
        clock = (idx - n_dyn).unsqueeze(-1) * self.speeds  # (n, d_kv/2)
        basis = torch.cat((clock.cos(), clock.sin()), dim=-1)  # (n, d_kv)
        sums = torch.matmul(u.transpose(1, 2), basis)  # (B, heads, d_kv)
        k = self.speeds.shape[0]
        re = 1.0 + sums[..., :k] / count
        im = -sums[..., k:] / count
        r2 = re * re + im * im
        inv = torch.rsqrt(r2.clamp(min=1e-38))
        cos = torch.where(r2 > 0.0, re * inv, torch.ones_like(re))
        sin = im * inv
        cos = torch.where(self.turned, cos, torch.ones_like(cos))
        sin = torch.where(self.turned, sin, torch.zeros_like(sin))
        return torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)


class OnnxEncoderBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        time_attn, group_attn, ff = block.layer
        self.time_norm = time_attn.layer_norm
        self.time_mha = OnnxMHA(time_attn.self_attention)
        self.group_norm = group_attn.layer_norm
        self.group_mha = OnnxMHA(group_attn.self_attention)
        self.series_rope = OnnxSeriesPhase(group_attn.series_rope)
        self.ff_norm = ff.layer_norm
        self.ff_wi = ff.mlp.wi
        self.ff_wo = ff.mlp.wo

    @staticmethod
    def _rms(norm: RMSNorm, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(-1, keepdim=True)
        return norm.weight * (x * torch.rsqrt(var + norm.variance_epsilon))

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        time_mask: torch.Tensor,
        group_time_mask: torch.Tensor,
        time_query_logn: torch.Tensor,
        group_query_logn: torch.Tensor,
        context_mask: torch.Tensor,
        offset: int,
        num_output_positions: torch.Tensor | None = None,
        angles_from_input: bool = False,
    ) -> torch.Tensor:
        block_input = hidden_states

        # 1. Time self-attention
        time_out = self.time_mha(
            self._rms(self.time_norm, hidden_states),
            mask=time_mask,
            position_ids=position_ids,
            query_logn=time_query_logn,
            num_queries=num_output_positions,
        )
        if num_output_positions is not None:
            hidden_states = hidden_states[:, -num_output_positions:]
        hidden_states = hidden_states + time_out

        # 2. Group self-attention (with SeriesPhase RoPE)
        source = block_input if (angles_from_input or num_output_positions is not None) else hidden_states
        angles = self.series_rope(source, context_mask, offset)
        if num_output_positions is not None:
            gtm = group_time_mask[-num_output_positions:]
            gql = group_query_logn[:, -num_output_positions:]
            unturned = 0
        else:
            gtm = group_time_mask
            gql = group_query_logn
            unturned = offset

        h_t = hidden_states.transpose(0, 1)  # (T, B, d_model)
        group_out = self.group_mha(
            self._rms(self.group_norm, h_t),
            mask=gtm,
            query_logn=gql.transpose(0, 1),
            rotation=(angles[0], angles[1], unturned),
        )
        hidden_states = (h_t + group_out).transpose(0, 1)

        # 3. Feed-forward
        ff_in = self._rms(self.ff_norm, hidden_states)
        return hidden_states + self.ff_wo(nn.functional.silu(self.ff_wi(ff_in)))


class Chronos3OnnxCore(nn.Module):
    """Self-contained ONNX-exportable numerical core of Chronos3Model (no text encoder, no agg head)."""

    def __init__(self, model: Chronos3Model):
        super().__init__()
        # Export in pure float32 (can be quantized to fp16/int8 post-export)
        model = model.float().eval()
        cc = model.chronos_config
        self.use_reg_token = cc.use_reg_token
        self.has_text_prefix = model.text_config is not None
        self.num_quantiles = model.num_quantiles
        self.output_patch_size = cc.output_patch_size
        self.logn_ref_time = float(model.config.logn_ref_time)
        self.logn_ref_group = float(model.config.logn_ref_group)
        self.inv_log_time = 1.0 / math.log(self.logn_ref_time)
        self.inv_log_group = 1.0 / math.log(self.logn_ref_group)

        self.input_patch_embedding = model.input_patch_embedding
        if self.use_reg_token:
            self.register_buffer("reg_embed", model.shared.weight[1:2].detach().clone())
        if self.has_text_prefix:
            assert model.text is not None and model.frame is not None
            # Two identical no-text sentinel tokens: [task sentinel, variate sentinel]
            sentinel = model.text.sentinel.weight.detach().clone()  # (1, d_model)
            self.register_buffer("no_text_tokens", torch.cat([sentinel, sentinel], dim=0).unsqueeze(0))  # (1, 2, d)
            self.frame_mlp = model.frame.mlp

        self.blocks = nn.ModuleList([OnnxEncoderBlock(b) for b in model.encoder.block])
        self.final_layer_norm = model.encoder.final_layer_norm
        self.output_patch_embedding = model.output_patch_embedding

    def forward(
        self,
        patched_context: torch.Tensor,       # (B, N_ctx, 3 * patch_size)
        patched_context_mask: torch.Tensor,  # (B, N_ctx) float32 0.0/1.0
        patched_future: torch.Tensor,        # (B, N_out, 3 * patch_size)
        frame_features: torch.Tensor,        # (B, 11) float32
        group_ids: torch.Tensor,             # (B,) int64
        position_ids: torch.Tensor,          # (B, T_total) int64
    ) -> torch.Tensor:
        """Returns raw output head logits shaped (B, num_quantiles, N_out * output_patch_size)."""
        B = patched_context.shape[0]
        N_out = patched_future.shape[1]

        ctx_embeds = self.input_patch_embedding(patched_context)
        fut_embeds = self.input_patch_embedding(patched_future)

        embed_parts = []
        mask_parts = []
        offset = 0

        if self.has_text_prefix:
            no_text = self.no_text_tokens.expand(B, -1, -1)  # (B, 2, d)
            frame_tok = self.frame_mlp(frame_features).unsqueeze(1)  # (B, 1, d)
            embed_parts.extend([no_text, frame_tok])
            mask_parts.append(torch.ones((B, 3), dtype=patched_context_mask.dtype, device=patched_context.device))
            offset = 3

        embed_parts.append(ctx_embeds)
        mask_parts.append(patched_context_mask)

        if self.use_reg_token:
            reg = self.reg_embed.unsqueeze(0).expand(B, 1, -1)
            embed_parts.append(reg)
            mask_parts.append(torch.ones((B, 1), dtype=patched_context_mask.dtype, device=patched_context.device))

        embed_parts.append(fut_embeds)
        mask_parts.append(torch.ones((B, N_out), dtype=patched_context_mask.dtype, device=patched_context.device))

        hidden_states = torch.cat(embed_parts, dim=1)  # (B, T, d_model)
        attention_mask = torch.cat(mask_parts, dim=1)  # (B, T)

        # Additive masks (use -1e9 instead of finfo.min for clean FP16/WebGPU safety)
        neg_inf = -1e9
        time_mask = ((1.0 - attention_mask) * neg_inf)[:, None, None, :]

        same_group = (group_ids.unsqueeze(1) == group_ids.unsqueeze(0)).float()  # (B, B)
        # (T, 1, B_q, B_k): same_group[q, b] * attention_mask[b, t]
        group_keep = same_group.unsqueeze(0) * attention_mask.transpose(0, 1).unsqueeze(1)  # (T, B, B)
        group_time_mask = ((1.0 - group_keep) * neg_inf).unsqueeze(1)  # (T, 1, B, B)

        # Length-scaled attention factors (query_logn)
        T = attention_mask.shape[1]
        n_time = attention_mask[:, : T - N_out].sum(dim=-1, keepdim=True).clamp(min=1.0)
        time_logn = (1.0 + torch.log(n_time / self.logn_ref_time) * self.inv_log_time).expand(B, T)
        n_group = torch.matmul(same_group, attention_mask).clamp(min=1.0)
        group_logn = 1.0 + torch.log(n_group / self.logn_ref_group) * self.inv_log_group

        num_blocks = len(self.blocks)
        for i, block in enumerate(self.blocks):
            is_last = i == num_blocks - 1
            hidden_states = block(
                hidden_states,
                position_ids=position_ids,
                time_mask=time_mask,
                group_time_mask=group_time_mask,
                time_query_logn=time_logn,
                group_query_logn=group_logn,
                context_mask=patched_context_mask,
                offset=offset,
                num_output_positions=N_out if is_last else None,
                angles_from_input=is_last,
            )

        var = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = self.final_layer_norm.weight * (
            hidden_states * torch.rsqrt(var + self.final_layer_norm.variance_epsilon)
        )

        # (B, N_out, Q * P) -> (B, Q, N_out * P)
        raw_out = self.output_patch_embedding(hidden_states)
        raw_out = raw_out.reshape(B, N_out, self.num_quantiles, self.output_patch_size)
        return raw_out.permute(0, 2, 1, 3).reshape(B, self.num_quantiles, N_out * self.output_patch_size)


def prepare_onnx_inputs_numpy(
    context: np.ndarray,           # (B, L_ctx) float32, NaN where missing
    future_covariates: np.ndarray, # (B, L_fut) float32, NaN where unknown
    group_ids: np.ndarray,         # (B,) int64
    cfg: dict,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Reference preprocessing matching Chronos3Model._embed + _prepend_text_tokens (text=None).
    This exact logic is ported 1-to-1 to TypeScript in the browser.
    """
    patch_size = cfg["input_patch_size"]
    time_scale = cfg["time_encoding_scale"]
    use_arcsinh = cfg["use_arcsinh"]
    use_reg = cfg["use_reg_token"]
    has_text = cfg["has_text_prefix"]
    max_ctx = cfg["context_length"]

    ctx = np.asarray(context, dtype=np.float32)[:, -max_ctx:]
    B, L = ctx.shape
    fut = np.asarray(future_covariates, dtype=np.float32)
    L_fut = fut.shape[1]
    N_out = math.ceil(L_fut / patch_size)
    horizon_padded = N_out * patch_size

    # 1. InstanceNorm (loc, scale)
    obs = ~np.isnan(ctx)
    locs = np.zeros((B, 1), dtype=np.float32)
    scales = np.ones((B, 1), dtype=np.float32)
    eps = 1e-5
    for b in range(B):
        vals = ctx[b, obs[b]]
        if vals.size == 0:
            locs[b, 0] = 0.0
            scales[b, 0] = 1.0
        else:
            hi = float(np.max(vals))
            lo = float(np.min(vals))
            if hi == lo:
                locs[b, 0] = hi
                scales[b, 0] = eps
            else:
                m = float(np.mean(vals, dtype=np.float32))
                s = float(np.sqrt(np.mean((vals - m) ** 2, dtype=np.float32)))
                locs[b, 0] = m
                scales[b, 0] = eps if s == 0.0 else s

    scaled_ctx = (ctx - locs) / scales
    if use_arcsinh:
        scaled_ctx = np.arcsinh(scaled_ctx)

    # 2. Frame features (11 floats per row)
    frame_features = np.zeros((B, 11), dtype=np.float32)
    if has_text:
        for b in range(B):
            loc_b = float(locs[b, 0])
            raw_scale = float(scales[b, 0])
            degen = 1.0 if raw_scale < 1e-3 else 0.0
            sc = max(raw_scale, 1e-3)
            frame_features[b, 0] = math.asinh(loc_b / sc)
            frame_features[b, 1] = (1.0 if loc_b > 0 else (-1.0 if loc_b < 0 else 0.0)) * math.log1p(abs(loc_b))
            frame_features[b, 2] = math.log(sc)
            frame_features[b, 3] = degen

            finite_idx = np.flatnonzero(np.isfinite(ctx[b]))
            first = int(finite_idx[0]) if finite_idx.size > 0 else L
            n_span = float(L - first)
            col = 4
            for frac in (1.0, 0.5, 0.25, 0.125):
                k = int(math.floor(n_span * frac))
                window = ctx[b, L - k :] if k > 0 else ctx[b, L:L]
                wvals = window[np.isfinite(window)].astype(np.float64)
                if wvals.size >= 2:
                    wm = float(np.mean(wvals))
                    std_val = float(np.sqrt(np.mean((wvals - wm) ** 2)))
                    sw = np.sort(wvals)
                    last = sw.size - 1
                    def lin_q(p: float) -> float:
                        pos = p * last
                        lo_i = int(math.floor(pos))
                        hi_i = min(lo_i + 1, last)
                        return float(sw[lo_i] + (sw[hi_i] - sw[lo_i]) * (pos - lo_i))
                    iqr_val = lin_q(0.75) - lin_q(0.25)
                else:
                    std_val = 0.0
                    iqr_val = 0.0
                if frac < 1.0:
                    frame_features[b, col] = math.log(max(std_val / sc, 1e-3))
                    col += 1
                frame_features[b, col] = math.log(max(iqr_val / sc, 1e-3))
                col += 1

    # 3. Left-pad context to a multiple of patch_size
    rem = L % patch_size
    pad_left = (patch_size - rem) if rem else 0
    L_pad = L + pad_left
    N_ctx = L_pad // patch_size
    ctx_padded = np.full((B, L_pad), np.nan, dtype=np.float32)
    ctx_padded[:, pad_left:] = scaled_ctx
    ctx_mask_padded = np.zeros((B, L_pad), dtype=np.float32)
    ctx_mask_padded[:, pad_left:] = obs.astype(np.float32)
    ctx_vals = np.where(ctx_mask_padded > 0.0, ctx_padded, 0.0).reshape(B, N_ctx, patch_size)
    ctx_m = ctx_mask_padded.reshape(B, N_ctx, patch_size)
    patched_ctx_mask = (ctx_m.sum(axis=-1) > 0).astype(np.float32)  # (B, N_ctx)

    ctx_time = (np.arange(-L_pad, 0, dtype=np.float32) / time_scale).reshape(1, N_ctx, patch_size)
    ctx_time = np.broadcast_to(ctx_time, (B, N_ctx, patch_size)).copy()
    patched_context = np.concatenate([ctx_time, ctx_vals, ctx_m], axis=-1).astype(np.float32)

    # 4. Future covariates patching
    fut_padded = np.full((B, horizon_padded), np.nan, dtype=np.float32)
    fut_padded[:, :L_fut] = fut
    fut_scaled = (fut_padded - locs) / scales
    if use_arcsinh:
        fut_scaled = np.arcsinh(fut_scaled)
    fut_m = (~np.isnan(fut_scaled)).astype(np.float32)
    fut_vals = np.where(fut_m > 0.0, fut_scaled, 0.0).reshape(B, N_out, patch_size)
    fut_m = fut_m.reshape(B, N_out, patch_size)
    fut_time = (np.arange(0, horizon_padded, dtype=np.float32) / time_scale).reshape(1, N_out, patch_size)
    fut_time = np.broadcast_to(fut_time, (B, N_out, patch_size)).copy()
    patched_future = np.concatenate([fut_time, fut_vals, fut_m], axis=-1).astype(np.float32)

    # 5. Position IDs (with group-anchored text prefix positions if has_text)
    T_series = N_ctx + (1 if use_reg else 0) + N_out
    base_pos = np.broadcast_to(np.arange(T_series, dtype=np.int64), (B, T_series)).copy()
    if has_text:
        row_first = np.full(B, T_series + 1000, dtype=np.int64)
        for b in range(B):
            nz = np.flatnonzero(patched_ctx_mask[b] > 0)
            if nz.size > 0:
                row_first[b] = int(nz[0])
        group_first = np.empty(B, dtype=np.int64)
        for b in range(B):
            g = group_ids[b]
            mins = row_first[group_ids == g]
            m = int(np.min(mins))
            group_first[b] = (N_ctx - 1) if m > T_series else m
        anchor = (group_first - 1)[:, None]
        position_ids = np.concatenate([np.repeat(anchor, 3, axis=1), base_pos], axis=1)
    else:
        position_ids = base_pos

    inputs = {
        "patched_context": patched_context,
        "patched_context_mask": patched_ctx_mask,
        "patched_future": patched_future,
        "frame_features": frame_features,
        "group_ids": np.asarray(group_ids, dtype=np.int64),
        "position_ids": position_ids,
    }
    return inputs, locs, scales


def postprocess_quantiles_numpy(
    raw_out: np.ndarray,  # (B, Q, H_pad)
    locs: np.ndarray,     # (B, 1)
    scales: np.ndarray,   # (B, 1)
    cfg: dict,
) -> np.ndarray:
    """Monotone quantile head + inverse InstanceNorm + exact monotonicity cummax."""
    inc_scale = np.asarray(cfg["quantile_increment_scale"], dtype=np.float64)[:, None]  # (Q, 1)
    m = cfg["median_index"]
    x = raw_out.astype(np.float64)
    median = x[:, m : m + 1, :]
    # Numerically stable softplus: log(1 + exp(x)) = max(x, 0) + log1p(exp(-|x|))
    softplus = np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))
    inc = softplus * inc_scale[None, :, :]
    upper = median + np.cumsum(inc[:, m + 1 :, :], axis=1)
    lower = median - np.cumsum(inc[:, :m, :][:, ::-1, :], axis=1)[:, ::-1, :]
    norm_q = np.concatenate([lower, median, upper], axis=1)
    if cfg["use_arcsinh"]:
        norm_q = np.sinh(norm_q)
    unscaled = norm_q * scales[:, :, None].astype(np.float64) + locs[:, :, None].astype(np.float64)
    unscaled = np.maximum.accumulate(unscaled, axis=1)
    return unscaled.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="amazon/chronos-3-tiny")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--out-dir", default="browser/public/models/chronos-3-tiny")
    parser.add_argument("--quantize", choices=["none", "fp16", "q8"], default="q8")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model}...")
    kwargs = {"revision": args.revision} if args.revision else {}
    pipeline = Chronos3Pipeline.from_pretrained(args.model, device_map="cpu", **kwargs)
    model = pipeline.model
    cc = model.chronos_config

    meta = {
        "model_id": args.model,
        "revision": args.revision or getattr(model.config, "_commit_hash", "unknown"),
        "context_length": cc.context_length,
        "input_patch_size": cc.input_patch_size,
        "output_patch_size": cc.output_patch_size,
        "max_output_patches": cc.max_output_patches,
        "time_encoding_scale": cc.time_encoding_scale,
        "use_arcsinh": cc.use_arcsinh,
        "use_reg_token": cc.use_reg_token,
        "has_text_prefix": model.text_config is not None,
        "quantiles": list(cc.quantiles),
        "median_index": model.median_index,
        "quantile_increment_scale": model.quantile_increment_scale.detach().cpu().float().tolist(),
        "upsampling_factor": pipeline.upsampling_factor,
        "upsampling_max_history": pipeline.upsampling_max_history,
    }
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2) + "\n")

    core = Chronos3OnnxCore(model).eval()
    total_params = sum(p.numel() for p in core.parameters())
    orig_params = sum(p.numel() for p in model.parameters())
    print(f"Core params: {total_params:,} (down from {orig_params:,} with agg_head/text projector stripped)")

    # Dummy inputs with non-trivial dynamic shapes (B=3, N_ctx=5, N_out=2)
    B, N_ctx, N_out = 3, 5, 2
    P = cc.input_patch_size
    T_total = (3 if meta["has_text_prefix"] else 0) + N_ctx + (1 if meta["use_reg_token"] else 0) + N_out
    dummy = (
        torch.randn(B, N_ctx, 3 * P, dtype=torch.float32),
        torch.ones(B, N_ctx, dtype=torch.float32),
        torch.randn(B, N_out, 3 * P, dtype=torch.float32),
        torch.randn(B, 11, dtype=torch.float32),
        torch.tensor([0, 0, 1], dtype=torch.int64),
        torch.arange(T_total, dtype=torch.int64).unsqueeze(0).expand(B, -1).contiguous(),
    )

    fp32_path = out_dir / "model_fp32.onnx"
    print(f"Exporting ONNX to {fp32_path}...")
    torch.onnx.export(
        core,
        dummy,
        str(fp32_path),
        export_params=True,
        opset_version=18,
        dynamo=False,
        do_constant_folding=True,
        input_names=[
            "patched_context",
            "patched_context_mask",
            "patched_future",
            "frame_features",
            "group_ids",
            "position_ids",
        ],
        output_names=["raw_quantiles"],
        dynamic_axes={
            "patched_context": {0: "batch", 1: "num_ctx_patches"},
            "patched_context_mask": {0: "batch", 1: "num_ctx_patches"},
            "patched_future": {0: "batch", 1: "num_out_patches"},
            "frame_features": {0: "batch"},
            "group_ids": {0: "batch"},
            "position_ids": {0: "batch", 1: "seq_len"},
            "raw_quantiles": {0: "batch", 2: "horizon_padded"},
        },
    )
    print(f"Exported FP32 ONNX: {fp32_path.stat().st_size / (1 << 20):.2f} MiB")

    # Verify numerical parity with PyTorch Chronos3Pipeline on BOTH univariate and multivariate+covariates!
    import onnxruntime as ort

    def verify_session(onnx_path: Path, label: str):
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        # Test 1: Univariate (matches examples/forecast.sql, with 4x upsampling like Chronos3Pipeline)
        x1 = np.array([[10.0 + math.sin(i / 5.0) for i in range(64)]], dtype=np.float32)
        pt1, = pipeline.predict(
            [{"target": x1}],
            prediction_length=4,
            symmetric_averaging=False,
            clip_nonnegative=False,
            snap_integers=False,
        )
        # Upsample 4x just like Chronos3Pipeline._predict_upsampled
        r = meta["upsampling_factor"]
        x1_up = np.repeat(x1, r, axis=-1)
        fut1_up = np.full((1, 4 * r), np.nan, dtype=np.float32)
        inp1, loc1, sc1 = prepare_onnx_inputs_numpy(x1_up, fut1_up, np.array([0], dtype=np.int64), meta)
        raw1, = sess.run(None, inp1)
        q1_up = postprocess_quantiles_numpy(raw1, loc1, sc1, meta)[:, :, : 4 * r]
        q1 = q1_up.reshape(1, -1, 4, r).mean(axis=-1)
        diff1 = float(np.max(np.abs(pt1.numpy() - q1)))

        # Test 2: Multivariate + past & known-future covariates (matches examples/multivariate.sql)
        t0 = np.array([10.0 + math.sin(i / 5.0) for i in range(64)], dtype=np.float32)
        t1 = np.array([20.0 + 2.0 * math.sin(i / 5.0) for i in range(64)], dtype=np.float32)
        p0 = np.array([float(i % 7) for i in range(64)], dtype=np.float32)
        k0 = np.array([float((i % 7) < 2) for i in range(68)], dtype=np.float32)
        pt2, = pipeline.predict(
            [{"target": np.stack([t0, t1]), "past_covariates": {"p0": p0, "k0": k0[:64]}, "future_covariates": {"k0": k0[64:]}}],
            prediction_length=4,
            symmetric_averaging=False,
            clip_nonnegative=False,
            snap_integers=False,
        )
        ctx2 = np.stack([t0, t1, p0, k0[:64]])
        fut2 = np.full((4, 4), np.nan, dtype=np.float32)
        fut2[3, :] = k0[64:]
        ctx2_up = np.repeat(ctx2, r, axis=-1)
        fut2_up = np.repeat(fut2, r, axis=-1)
        inp2, loc2, sc2 = prepare_onnx_inputs_numpy(ctx2_up, fut2_up, np.zeros(4, dtype=np.int64), meta)
        raw2, = sess.run(None, inp2)
        q2_up = postprocess_quantiles_numpy(raw2, loc2, sc2, meta)[:2, :, : 4 * r]
        q2 = q2_up.reshape(2, -1, 4, r).mean(axis=-1)
        diff2 = float(np.max(np.abs(pt2.numpy() - q2)))

        # Test 3: Non-upsampled longer horizon (e.g. length=300, horizon=20 without upsampling)
        x3 = np.array([[50.0 + 3.0 * math.sin(i / 12.0) + 0.05 * i for i in range(300)]], dtype=np.float32)
        pt3, = pipeline.predict(
            [{"target": x3}],
            prediction_length=20,
            context_upsampling=False,
            symmetric_averaging=False,
            clip_nonnegative=False,
            snap_integers=False,
        )
        fut3 = np.full((1, 20), np.nan, dtype=np.float32)
        inp3, loc3, sc3 = prepare_onnx_inputs_numpy(x3, fut3, np.array([0], dtype=np.int64), meta)
        raw3, = sess.run(None, inp3)
        q3 = postprocess_quantiles_numpy(raw3, loc3, sc3, meta)[:, :, :20]
        diff3 = float(np.max(np.abs(pt3.numpy() - q3)))

        print(f"[{label}] max abs diff — univariate: {diff1:.6f}, multivariate+cov: {diff2:.6f}, long: {diff3:.6f}")

    verify_session(fp32_path, "FP32 ONNX")

    if args.quantize == "q8":
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q8_path = out_dir / "model_q8.onnx"
        quantize_dynamic(
            str(fp32_path),
            str(q8_path),
            weight_type=QuantType.QUInt8,
        )
        print(f"Exported Q8 ONNX: {q8_path.stat().st_size / (1 << 20):.2f} MiB")
        verify_session(q8_path, "Q8 ONNX")
    elif args.quantize == "fp16":
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        fp16_path = out_dir / "model.onnx"
        m = onnx.load(str(fp32_path))
        graph = m.graph
        # Store large FP32 weight tensors (> 1024 elements) as FP16 initializers + Cast->FP32.
        # This halves download size (~31 MiB, matching HF's native float16 checkpoint precision)
        # while keeping activations/norms/attention in FP32 for universal WebGPU & WASM compatibility.
        fp16_names: dict[str, str] = {}
        new_inits = []
        for init in graph.initializer:
            if init.data_type == TensorProto.FLOAT and math.prod(init.dims) > 1024:
                arr16 = numpy_helper.to_array(init).astype(np.float16)
                fp16_name = init.name + "_fp16"
                new_inits.append(numpy_helper.from_array(arr16, name=fp16_name))
                fp16_names[init.name] = fp16_name
            else:
                new_inits.append(init)
        del graph.initializer[:]
        graph.initializer.extend(new_inits)

        cast_nodes = [
            helper.make_node("Cast", inputs=[fp16_name], outputs=[orig_name], to=TensorProto.FLOAT)
            for orig_name, fp16_name in fp16_names.items()
        ]
        existing_nodes = list(graph.node)
        del graph.node[:]
        graph.node.extend(cast_nodes)
        graph.node.extend(existing_nodes)

        onnx.checker.check_model(m)
        onnx.save(m, str(fp16_path))
        print(f"Exported FP16-weights ONNX: {fp16_path.stat().st_size / (1 << 20):.2f} MiB")
        verify_session(fp16_path, "FP16-weights ONNX")


if __name__ == "__main__":
    main()
