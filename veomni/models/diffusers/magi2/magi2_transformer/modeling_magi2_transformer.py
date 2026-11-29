"""Eager PyTorch port of the MAGI-2 preview transformer for VeOmni training.

Source: ``MAGI-2-preview/inference/model/magi2_preview.py`` (see
``docs/plans/magi2_stone1_source_audit.md`` for line references). Parameter names
and shapes match the released checkpoint so its keys load without renaming.

Deliberate differences from the inference source:
- Fused Triton/FA3/MoE kernels are replaced by their eager math. The FA3 sink
  correction is reproduced as an extra per-head logit in the softmax denominator.
- Tokens are not modality-sorted; per-modality weights are selected per token.
- Reference bf16 casts of residual streams and MHC coefficients are not mirrored;
  compute follows parameter dtype.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from transformers import initialization as init
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import ModelOutput

from veomni.models.modeling_base import VeOmniPreTrainedModel as PreTrainedModel

from .checkpoint_tensor_converter import create_magi2_checkpoint_tensor_converter
from .configuration_magi2_transformer import Magi2TransformerConfig


VIDEO, AUDIO, TEXT, TIME = 0, 1, 2, 3
NUM_MODALITY = 3


def swiglu7(x: torch.Tensor, alpha: float = 1.702, limit: float = 7.0) -> torch.Tensor:
    """Interleaved swiglu7: even columns gate, odd columns linear."""
    return swiglu7_split(x[..., ::2], x[..., 1::2], alpha, limit)


def swiglu7_split(gate: torch.Tensor, linear: torch.Tensor, alpha: float = 1.702, limit: float = 7.0) -> torch.Tensor:
    out_dtype = gate.dtype
    gate = gate.float().clamp(max=limit)
    linear = linear.float().clamp(min=-limit, max=limit)
    return (gate * torch.sigmoid(alpha * gate) * (linear + 1)).to(out_dtype)


class MultiModalityRMSNorm(nn.Module):
    """RMSNorm with ``(1 + w)`` scale; weight is ``[num_modality * dim]`` modality-major."""

    def __init__(self, dim: int, num_modality: int = 1, eps: float = 1e-6, out_dtype: torch.dtype | None = None):
        super().__init__()
        self.dim = dim
        self.num_modality = num_modality
        self.eps = eps
        self.out_dtype = out_dtype
        self.weight = nn.Parameter(torch.zeros(num_modality * dim))

    def forward(self, x: torch.Tensor, modality: torch.Tensor | None = None) -> torch.Tensor:
        out_dtype = self.out_dtype or x.dtype
        x32 = x.float()
        y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        weight = self.weight.float()
        if self.num_modality == 1:
            scale = 1 + weight
        else:
            scale = 1 + weight.view(self.num_modality, self.dim)[modality]
            scale = scale.view(scale.shape[0], *([1] * (x.ndim - 2)), self.dim)
        return (y * scale).to(out_dtype)


class ModalityLinear(nn.Module):
    """Bias-free linear with one ``[out, in]`` block per modality, stored as ``[M * out, in]``."""

    def __init__(self, in_features: int, out_features: int, num_modality: int = 1):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_modality = num_modality
        self.weight = nn.Parameter(torch.empty(num_modality * out_features, in_features))

    def forward(self, x: torch.Tensor, modality: torch.Tensor | None = None) -> torch.Tensor:
        if self.num_modality == 1:
            return F.linear(x, self.weight)
        weight = self.weight.view(self.num_modality, self.out_features, self.in_features)
        out = x.new_zeros(x.shape[0], self.out_features)
        for m in range(self.num_modality):
            idx = (modality == m).nonzero().flatten()
            if idx.numel():
                out = out.index_copy(0, idx, F.linear(x.index_select(0, idx), weight[m]))
        return out


def fourier_rope(coords: torch.Tensor, bands: torch.Tensor) -> torch.Tensor:
    """ElementWiseFourierEmbed: ``coords [L, 9]`` -> ``[L, 6 * num_bands]`` (sin block, then cos block)."""
    coords = coords.float()
    xyz, sizes, refs = coords[:, :3], coords[:, 3:6], coords[:, 6:9]
    scales = (refs - 1) / (sizes - 1)
    scales = torch.where((refs == 1) & (sizes == 1), torch.ones_like(scales), scales)
    if not torch.isfinite(scales).all():
        raise ValueError("coords_mapping yields non-finite RoPE scales (size == 1 with ref != 1).")
    centers = (sizes - 1) / 2
    centers = torch.cat([torch.zeros_like(centers[:, :1]), centers[:, 1:]], dim=1)
    proj = (xyz - centers).unsqueeze(-1) * scales.unsqueeze(-1) * bands.float()
    return torch.cat((proj.sin(), proj.cos()), dim=1).flatten(1)


def apply_rope(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Non-interleaved rotate-half on the first ``rope.shape[-1]`` dims of each head; ``x [L, H, D]``."""
    sin, cos = rope.tensor_split(2, dim=-1)
    cos = torch.cat([cos, cos], dim=-1).unsqueeze(1)
    sin = torch.cat([sin, sin], dim=-1).unsqueeze(1)
    ro_dim = cos.shape[-1]
    x_rot, x_pass = x[..., :ro_dim].float(), x[..., ro_dim:]
    x1, x2 = x_rot.chunk(2, dim=-1)
    rotated = x_rot * cos + torch.cat((-x2, x1), dim=-1) * sin
    return torch.cat([rotated.to(x.dtype), x_pass], dim=-1)


def attention_with_sink(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, segment_ids: torch.Tensor
) -> torch.Tensor:
    """Bidirectional attention within packed segments plus one sink logit per head.

    ``q [L, Hq, D]``, ``k/v [L, Hkv, D]``, ``sinks [1, Hq]`` -> ``[L, Hq, D]``.
    Equivalent to ``out * exp(lse - logaddexp(lse, sink))`` applied after FA3.
    """
    num_heads = q.shape[1]
    if k.shape[1] != num_heads:
        k = k.repeat_interleave(num_heads // k.shape[1], dim=1)
        v = v.repeat_interleave(num_heads // v.shape[1], dim=1)
    q, k, v = (t.transpose(0, 1).float() for t in (q, k, v))
    logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    same_segment = segment_ids[:, None] == segment_ids[None, :]
    logits = logits.masked_fill(~same_segment, float("-inf"))
    sink = sinks.float().view(num_heads, 1, 1).expand(num_heads, logits.shape[1], 1)
    probs = torch.softmax(torch.cat([logits, sink], dim=-1), dim=-1)[..., :-1]
    return torch.matmul(probs, v).transpose(0, 1)


class Magi2Attention(nn.Module):
    def __init__(self, config: Magi2TransformerConfig, num_modality: int):
        super().__init__()
        self.num_heads_q = config.num_heads_q
        self.num_heads_kv = config.num_heads_kv
        self.head_dim = config.head_dim
        q_size = self.num_heads_q * self.head_dim
        kv_size = self.num_heads_kv * self.head_dim
        self.split_sizes = [q_size, kv_size, kv_size]
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, num_modality, config.norm_eps)
        self.linear_g = ModalityLinear(config.hidden_size, self.num_heads_q, num_modality)
        self.linear_qkv = ModalityLinear(config.hidden_size, q_size + 2 * kv_size, num_modality)
        self.linear_proj = ModalityLinear(q_size, config.hidden_size, num_modality)
        self.sinks = nn.Parameter(torch.zeros(config.sink_token_num, self.num_heads_q))
        self.q_norm = MultiModalityRMSNorm(self.head_dim, num_modality, config.norm_eps, out_dtype=torch.float32)
        self.k_norm = MultiModalityRMSNorm(self.head_dim, num_modality, config.norm_eps, out_dtype=torch.float32)

    def forward(self, x, rope, modality, segment_ids):
        length = x.shape[0]
        x = self.pre_norm(x, modality)
        gate = self.linear_g(x, modality)
        q, k, v = self.linear_qkv(x, modality).split(self.split_sizes, dim=-1)
        q = self.q_norm(q.view(length, self.num_heads_q, self.head_dim), modality)
        k = self.k_norm(k.view(length, self.num_heads_kv, self.head_dim), modality)
        v = v.view(length, self.num_heads_kv, self.head_dim)
        out = attention_with_sink(apply_rope(q, rope), apply_rope(k, rope), v, self.sinks, segment_ids)
        out = out * torch.sigmoid(gate.float()).unsqueeze(-1)
        return self.linear_proj(out.reshape(length, -1).to(x.dtype), modality)


class Magi2MLP(nn.Module):
    def __init__(self, config: Magi2TransformerConfig, num_modality: int):
        super().__init__()
        intermediate = config.dense_intermediate_size
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, num_modality, config.norm_eps)
        self.up_gate_proj = ModalityLinear(config.hidden_size, 2 * intermediate, num_modality)
        self.down_proj = ModalityLinear(intermediate, config.hidden_size, num_modality)

    def forward(self, x, modality):
        x = self.pre_norm(x, modality)
        return self.down_proj(swiglu7(self.up_gate_proj(x, modality)), modality)


class Magi2Router(nn.Module):
    """Holds the aux-free selection bias buffers named as in the checkpoint."""

    def __init__(self, num_rows: int):
        super().__init__()
        self.register_buffer("expert_bias", torch.zeros(num_rows))
        self.register_buffer("expert_bias_ema", torch.zeros(num_rows))


class Magi2MultiHeadMoE(nn.Module):
    """Head-indexed MoE: each of ``num_heads`` slices routes top-k among its own ``num_experts``."""

    def __init__(self, config: Magi2TransformerConfig):
        super().__init__()
        self.num_heads = config.moe_num_heads
        self.num_experts = config.moe_num_experts
        self.top_k = config.moe_top_k
        self.route_scale = config.moe_route_scale
        self.route_norm_eps = config.moe_route_norm_eps
        self.d_head = config.hidden_size // self.num_heads
        d_expert = config.moe_expert_intermediate_size
        rows = self.num_heads * self.num_experts
        self.gate = nn.Parameter(torch.empty(rows, self.d_head))
        self.W_gate = nn.Parameter(torch.empty(rows, self.d_head, d_expert))
        self.W_up = nn.Parameter(torch.empty(rows, self.d_head, d_expert))
        self.W_down = nn.Parameter(torch.empty(rows, d_expert, self.d_head))
        self.router = Magi2Router(rows)

    def route(self, x_heads: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x_heads [L, H, d]`` -> scaled probs and per-head expert ids, both ``[H, L, K]``."""
        gate = self.gate.view(self.num_heads, self.num_experts, self.d_head).float()
        scores = torch.sigmoid(torch.einsum("shd,hed->hse", x_heads.float(), gate))
        bias = self.router.expert_bias.view(self.num_heads, 1, self.num_experts)
        indices = torch.topk(scores + bias, self.top_k, dim=-1).indices
        probs = scores.gather(-1, indices)
        probs = probs / probs.sum(-1, keepdim=True).clamp_min(self.route_norm_eps)
        return probs * self.route_scale, indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[0]
        x_heads = x.view(length, self.num_heads, self.d_head)
        probs, indices = self.route(x_heads)
        head_offset = torch.arange(self.num_heads, device=x.device).view(-1, 1, 1) * self.num_experts
        expert_ids = (indices + head_offset).permute(1, 0, 2).reshape(-1)  # (token, head, k) order
        weights = probs.permute(1, 0, 2).reshape(-1)
        rows = torch.arange(length * self.num_heads, device=x.device).repeat_interleave(self.top_k)
        flat_x = x_heads.reshape(-1, self.d_head)
        out = torch.zeros(length * self.num_heads, self.d_head, device=x.device, dtype=torch.float32)
        for expert in expert_ids.unique().tolist():
            select = (expert_ids == expert).nonzero().flatten()
            token_rows = rows[select]
            h = flat_x.index_select(0, token_rows)
            act = swiglu7_split(h @ self.W_gate[expert], h @ self.W_up[expert])
            y = (act @ self.W_down[expert]).float() * weights[select].unsqueeze(-1)
            out = out.index_add(0, token_rows, y)
        return out.view(length, -1).to(x.dtype)


class Magi2MoELayer(nn.Module):
    def __init__(self, config: Magi2TransformerConfig):
        super().__init__()
        hidden = config.hidden_size
        self.shared_size = config.moe_shared_expert_intermediate_size
        self.ms_size = config.moe_modality_specific_expert_intermediate_size
        self.pre_norm = MultiModalityRMSNorm(hidden, NUM_MODALITY, config.norm_eps)
        self.split_linear = ModalityLinear(hidden, hidden)
        self.merge_linear = ModalityLinear(hidden, hidden)
        self.moe_mlp = Magi2MultiHeadMoE(config)
        self.shared_expert_fc1 = ModalityLinear(hidden, 2 * self.shared_size)
        self.shared_expert_fc2 = ModalityLinear(self.shared_size, hidden)
        self.modality_specific_shared_expert_fc1 = ModalityLinear(hidden, 2 * self.ms_size, NUM_MODALITY)
        self.modality_specific_shared_expert_fc2 = ModalityLinear(self.ms_size, hidden, NUM_MODALITY)

    def forward(self, x, modality):
        h = self.pre_norm(x, modality)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(h)))
        shared = swiglu7(self.shared_expert_fc1(h))
        specific = swiglu7(self.modality_specific_shared_expert_fc1(h, modality))
        return routed + self.shared_expert_fc2(shared) + self.modality_specific_shared_expert_fc2(specific, modality)


class Magi2TransformerLayer(GradientCheckpointingLayer):
    """Attention and MLP/MoE sublayers joined by manifold-constrained hyper-connections."""

    def __init__(self, config: Magi2TransformerConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_moe = layer_idx in config.moe_layers
        num_modality = NUM_MODALITY if layer_idx in config.mm_layers else 1
        n, c = config.num_stream, config.hidden_size
        self.num_stream = n
        self.sinkhorn_iters = config.mhc_sinkhorn_iters
        self.sinkhorn_eps = config.mhc_sinkhorn_eps
        self.matmul_scale = 1.0 / math.sqrt(n * c)
        self.attention = Magi2Attention(config, num_modality)
        self.mlp = Magi2MoELayer(config) if self.is_moe else Magi2MLP(config, num_modality)
        for sub in ("attn", "mlp"):
            for kind in ("pre", "post", "res"):
                setattr(self, f"mhc_alpha_{kind}_{sub}", nn.Parameter(torch.full((1,), config.mhc_alpha_init)))
            setattr(self, f"mhc_bias_pre_{sub}", nn.Parameter(torch.zeros(n)))
            setattr(self, f"mhc_bias_post_{sub}", nn.Parameter(torch.zeros(n)))
            setattr(self, f"mhc_bias_res_{sub}", nn.Parameter(torch.zeros(n, n)))
            setattr(self, f"mhc_phi_fused_{sub}", nn.Parameter(torch.empty(n * c, 2 * n + n * n)))
        self.mhc_norm = MultiModalityRMSNorm(n * c, num_modality, config.norm_eps, out_dtype=torch.float32)

    def _mhc_coefficients(self, s: torch.Tensor, modality: torch.Tensor, sub: str):
        n = self.num_stream
        raw = self.mhc_norm(s.reshape(s.shape[0], -1), modality) @ getattr(self, f"mhc_phi_fused_{sub}").float()
        raw_pre, raw_post, raw_res = raw.split([n, n, n * n], dim=-1)

        def affine(kind, value):
            alpha = getattr(self, f"mhc_alpha_{kind}_{sub}").float()
            bias = getattr(self, f"mhc_bias_{kind}_{sub}").float()
            return alpha * self.matmul_scale * value + bias

        h_pre = torch.sigmoid(affine("pre", raw_pre))
        h_post = 2 * torch.sigmoid(affine("post", raw_post))
        m = affine("res", raw_res.view(-1, n, n))
        m = torch.exp(m - m.amax(dim=(-2, -1), keepdim=True))
        for _ in range(self.sinkhorn_iters):
            m = m / (m.sum(dim=-2, keepdim=True) + self.sinkhorn_eps)
            m = m / (m.sum(dim=-1, keepdim=True) + self.sinkhorn_eps)
        return h_pre, h_post, m

    def _sublayer(self, s, modality, sub, fn):
        h_pre, h_post, h_res = self._mhc_coefficients(s, modality, sub)
        dtype = s.dtype
        y = fn(torch.einsum("tn,tnc->tc", h_pre.to(dtype), s))
        return torch.einsum("tij,tjc->tic", h_res.to(dtype), s) + torch.einsum("tn,tc->tnc", h_post.to(dtype), y)

    def forward(self, hidden_states, rope, modality, segment_ids):
        s = hidden_states.view(hidden_states.shape[0], self.num_stream, -1)
        s = self._sublayer(s, modality, "attn", lambda x: self.attention(x, rope, modality, segment_ids))
        s = self._sublayer(s, modality, "mlp", lambda x: self.mlp(x, modality))
        return s.reshape(s.shape[0], -1)


class Magi2PreAdapter(nn.Module):
    def __init__(self, config: Magi2TransformerConfig):
        super().__init__()
        width = config.hidden_size * config.num_stream
        self.in_channels = (config.video_in_channels, config.audio_in_channels, config.text_in_channels)
        self.video_embedder = nn.Linear(config.video_in_channels, width)
        self.audio_embedder = nn.Linear(config.audio_in_channels, width)
        self.text_embedder = nn.Linear(config.text_in_channels, width)
        self.rope = nn.Module()
        num_bands = config.head_dim // 8
        exponent = torch.arange(num_bands, dtype=torch.float32) / num_bands
        self.rope.register_buffer("bands", 1.0 / config.rope_temperature**exponent)

    def forward(self, x, coords, modality):
        embedders = (self.video_embedder, self.audio_embedder, self.text_embedder)
        out = None
        for m, embedder in enumerate(embedders):
            idx = (modality == m).nonzero().flatten()
            if not idx.numel():
                continue
            y = embedder(x.index_select(0, idx)[:, : self.in_channels[m]].to(embedder.weight.dtype))
            if out is None:
                out = y.new_zeros(x.shape[0], y.shape[-1])
            out = out.index_copy(0, idx, y)
        return out, fourier_rope(coords, self.rope.bands)


class Magi2PostAdapter(nn.Module):
    def __init__(self, config: Magi2TransformerConfig):
        super().__init__()
        width = config.hidden_size * config.num_stream
        self.out_channels = config.out_channels
        self.final_norm_video = MultiModalityRMSNorm(width, eps=config.norm_eps)
        self.final_norm_audio = MultiModalityRMSNorm(width, eps=config.norm_eps)
        self.final_linear_video = nn.Linear(width, config.video_in_channels, bias=False)
        self.final_linear_audio = nn.Linear(width, config.audio_in_channels, bias=False)

    def forward(self, x, modality):
        out = torch.zeros(x.shape[0], self.out_channels, device=x.device, dtype=torch.float32)
        heads = (
            (VIDEO, self.final_norm_video, self.final_linear_video),
            (AUDIO, self.final_norm_audio, self.final_linear_audio),
        )
        for m, norm, linear in heads:
            idx = (modality == m).nonzero().flatten()
            if idx.numel():
                y = linear(norm(x.index_select(0, idx).to(norm.weight.dtype))).float()
                out = out.index_copy(0, idx, F.pad(y, (0, self.out_channels - y.shape[-1])))
        return out


class Magi2Block(nn.Module):
    def __init__(self, config: Magi2TransformerConfig):
        super().__init__()
        self.layers = nn.ModuleList(Magi2TransformerLayer(config, i) for i in range(config.num_layers))


@dataclass
class Magi2TransformerOutput(ModelOutput):
    loss: dict[str, torch.Tensor] | None = None
    predictions: list[torch.Tensor] | None = None


def _as_list(value):
    if value is None or isinstance(value, list):
        return value
    return [value]


def output_mask(modality: torch.Tensor, config: Magi2TransformerConfig) -> torch.Tensor:
    """Valid output columns per token: video ``[:video_in]``, audio ``[:audio_in]``, none for text/time."""
    columns = torch.arange(config.out_channels, device=modality.device)
    width = torch.zeros_like(modality)
    width = torch.where(modality == VIDEO, config.video_in_channels, width)
    width = torch.where(modality == AUDIO, config.audio_in_channels, width)
    return columns.unsqueeze(0) < width.unsqueeze(1)


class Magi2TransformerModel(PreTrainedModel):
    """Packed-token MAGI-2 transformer; returns per-sample predictions and an MSE against ``training_target``."""

    config_class = Magi2TransformerConfig
    supports_gradient_checkpointing = True
    _no_split_modules = ["Magi2TransformerLayer"]
    _create_checkpoint_tensor_converter = staticmethod(create_magi2_checkpoint_tensor_converter)

    def __init__(self, config: Magi2TransformerConfig, **kwargs):
        super().__init__(config)
        self.gradient_checkpointing = False
        self.pre_adapter = Magi2PreAdapter(config)
        self.block = Magi2Block(config)
        self.post_adapter = Magi2PostAdapter(config)
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, ModalityLinear)):
            init.normal_(module.weight, mean=0.0, std=std)
            if getattr(module, "bias", None) is not None:
                init.zeros_(module.bias)
        elif isinstance(module, MultiModalityRMSNorm):
            init.zeros_(module.weight)
        elif isinstance(module, Magi2Attention):
            init.zeros_(module.sinks)
        elif isinstance(module, Magi2MultiHeadMoE):
            for param in (module.gate, module.W_gate, module.W_up, module.W_down):
                init.normal_(param, mean=0.0, std=std)
        elif isinstance(module, Magi2Router):
            init.zeros_(module.expert_bias)
            init.zeros_(module.expert_bias_ema)
        elif isinstance(module, Magi2TransformerLayer):
            # Only the MHC alpha init (0.01) is defined by the source; the rest is a training-side choice.
            for sub in ("attn", "mlp"):
                for kind in ("pre", "post", "res"):
                    init.constant_(getattr(module, f"mhc_alpha_{kind}_{sub}"), self.config.mhc_alpha_init)
                    init.zeros_(getattr(module, f"mhc_bias_{kind}_{sub}"))
                init.normal_(getattr(module, f"mhc_phi_fused_{sub}"), mean=0.0, std=std)
        elif isinstance(module, Magi2PreAdapter):
            num_bands = module.rope.bands.numel()
            exponent = torch.arange(num_bands, dtype=torch.float32) / num_bands
            init.copy_(module.rope.bands, 1.0 / self.config.rope_temperature**exponent)

    def run_layers(self, hidden_states, rope, modality, segment_ids):
        # Each layer owns its checkpoint boundary (GradientCheckpointingLayer), as activation offload requires.
        for layer in self.block.layers:
            hidden_states = layer(hidden_states, rope, modality, segment_ids)
        return hidden_states

    def forward_packed(self, x, coords_mapping, modality_mapping, segment_ids, time_token_sequence=None):
        """Single packed sequence: ``x [L, C]``, ``coords [L, 9]``, ``modality [L]`` -> ``[L, out_channels]``."""
        modality = torch.where(modality_mapping == TIME, TEXT, modality_mapping).long()
        if ((modality < 0) | (modality >= NUM_MODALITY)).any():
            raise ValueError("modality_mapping must contain only VIDEO=0, AUDIO=1, TEXT=2 or TIME=3.")
        hidden, rope = self.pre_adapter(x, coords_mapping, modality)
        if time_token_sequence is not None and time_token_sequence.shape[-1] > 0:
            width = time_token_sequence.shape[-1]
            hidden = torch.cat([time_token_sequence.to(hidden.dtype), hidden[:, width:]], dim=-1)
        hidden = self.run_layers(hidden, rope, modality, segment_ids)
        return self.post_adapter(hidden, modality)

    def forward(
        self,
        x: torch.Tensor | list[torch.Tensor],
        coords_mapping: torch.Tensor | list[torch.Tensor],
        modality_mapping: torch.Tensor | list[torch.Tensor],
        time_token_sequence: torch.Tensor | list[torch.Tensor] | None = None,
        training_target: torch.Tensor | list[torch.Tensor] | None = None,
        **kwargs,
    ) -> Magi2TransformerOutput:
        xs, coords, modalities = _as_list(x), _as_list(coords_mapping), _as_list(modality_mapping)
        times, targets = _as_list(time_token_sequence), _as_list(training_target)
        lengths = [sample.shape[0] for sample in xs]
        for name, values in (("coords_mapping", coords), ("modality_mapping", modalities)):
            if [v.shape[0] for v in values] != lengths:
                raise ValueError(f"{name} lengths {[v.shape[0] for v in values]} do not match x lengths {lengths}.")
        device = xs[0].device
        segment_ids = torch.repeat_interleave(
            torch.arange(len(lengths), device=device), torch.tensor(lengths, device=device)
        )
        modality = torch.cat(modalities)
        packed_time = torch.cat(times) if times is not None else None
        prediction = self.forward_packed(torch.cat(xs), torch.cat(coords), modality, segment_ids, packed_time)
        predictions = list(prediction.split(lengths))

        loss = None
        if targets is not None:
            target = torch.cat(targets).to(prediction.device, torch.float32)
            if target.shape != prediction.shape:
                raise ValueError(
                    f"training_target shape {tuple(target.shape)} != prediction {tuple(prediction.shape)}."
                )
            mask = output_mask(torch.where(modality == TIME, TEXT, modality), self.config)
            if not mask.any():
                raise ValueError("training_target has no video or audio tokens to supervise.")
            squared = (prediction - target).pow(2) * mask
            loss = {"mse_loss": squared.sum() / mask.sum()}
        return Magi2TransformerOutput(loss=loss, predictions=predictions)
