"""Configuration for the eager MAGI-2 preview transformer.

Defaults reproduce ``MAGI-2-preview/inference/common/magi2_config.py`` and
``configs/magi2_preview.json``. Reduced toy dimensions live in config files, not here.
"""

from veomni.models.configuration_base import VeOmniPretrainedConfig


class Magi2TransformerConfig(VeOmniPretrainedConfig):
    model_type = "Magi2Transformer"
    condition_model_type = "Magi2ConditionModel"

    def __init__(
        self,
        num_layers: int = 40,
        hidden_size: int = 3072,
        head_dim: int = 128,
        num_query_groups: int = 24,
        video_in_channels: int = 48,
        audio_in_channels: int = 64,
        text_in_channels: int = 5120,
        intermediate_factor: float = 4.0,
        ffn_hidden_size: int | None = None,
        mm_layers: list[int] | None = None,
        moe_layers: list[int] | None = None,
        num_stream: int = 4,
        mhc_alpha_init: float = 0.01,
        mhc_sinkhorn_iters: int = 20,
        mhc_sinkhorn_eps: float = 1e-12,
        sink_token_num: int = 1,
        rope_temperature: float = 10000.0,
        time_channel_dim: int = 64,
        moe_num_heads: int = 12,
        moe_num_experts: int = 256,
        moe_top_k: int = 6,
        moe_route_scale: float = 4.9,
        moe_route_norm_eps: float = 1e-12,
        moe_expert_intermediate_size: int = 1280,
        moe_shared_expert_intermediate_size: int = 1280,
        moe_modality_specific_expert_intermediate_size: int = 1280,
        norm_eps: float = 1e-6,
        initializer_range: float = 0.02,
        router_bias_source: str = "ema",
        condition_model_type: str = "Magi2ConditionModel",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.condition_model_type = condition_model_type
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_query_groups = num_query_groups
        self.video_in_channels = video_in_channels
        self.audio_in_channels = audio_in_channels
        self.text_in_channels = text_in_channels
        self.intermediate_factor = intermediate_factor
        self.ffn_hidden_size = ffn_hidden_size
        # The default pattern is the 40-layer release; a smaller num_layers keeps its prefix.
        self.mm_layers = [i for i in (0, 1, 38, 39) if i < num_layers] if mm_layers is None else list(mm_layers)
        self.moe_layers = [i for i in range(2, 38) if i < num_layers] if moe_layers is None else list(moe_layers)
        self.num_stream = num_stream
        self.mhc_alpha_init = mhc_alpha_init
        self.mhc_sinkhorn_iters = mhc_sinkhorn_iters
        self.mhc_sinkhorn_eps = mhc_sinkhorn_eps
        self.sink_token_num = sink_token_num
        self.rope_temperature = rope_temperature
        self.time_channel_dim = time_channel_dim
        self.moe_num_heads = moe_num_heads
        self.moe_num_experts = moe_num_experts
        self.moe_top_k = moe_top_k
        self.moe_route_scale = moe_route_scale
        self.moe_route_norm_eps = moe_route_norm_eps
        self.moe_expert_intermediate_size = moe_expert_intermediate_size
        self.moe_shared_expert_intermediate_size = moe_shared_expert_intermediate_size
        self.moe_modality_specific_expert_intermediate_size = moe_modality_specific_expert_intermediate_size
        self.norm_eps = norm_eps
        self.initializer_range = initializer_range
        self.router_bias_source = router_bias_source
        self.tie_word_embeddings = False
        self._validate()

    @property
    def num_heads_q(self) -> int:
        return self.hidden_size // self.head_dim

    @property
    def num_heads_kv(self) -> int:
        return self.num_query_groups

    @property
    def dense_intermediate_size(self) -> int:
        # Gated activation sizing from magi2_preview.py TransformerLayer.
        if self.ffn_hidden_size is not None:
            return self.ffn_hidden_size
        return int(self.hidden_size * self.intermediate_factor * 2 / 3) // 128 * 128

    @property
    def out_channels(self) -> int:
        return max(self.video_in_channels, self.audio_in_channels)

    def _validate(self) -> None:
        if self.hidden_size % self.head_dim:
            raise ValueError("hidden_size must be divisible by head_dim.")
        if self.num_heads_q % self.num_heads_kv:
            raise ValueError("num_heads_q must be divisible by num_query_groups.")
        if self.head_dim % 8:
            raise ValueError("head_dim must be divisible by 8 for the 3-axis Fourier RoPE.")
        if self.hidden_size % self.moe_num_heads:
            raise ValueError("hidden_size must be divisible by moe_num_heads.")
        if self.moe_top_k > self.moe_num_experts:
            raise ValueError("moe_top_k cannot exceed moe_num_experts.")
        if self.router_bias_source not in ("ema", "main"):
            raise ValueError("router_bias_source must be 'ema' (inference default) or 'main'.")
        if self.sink_token_num != 1:
            raise ValueError("Only one attention sink per head is supported (MAGI-2 preview default).")
        if self.time_channel_dim > self.hidden_size * self.num_stream:
            raise ValueError("time_channel_dim cannot exceed the multi-stream width.")
        layers = range(self.num_layers)
        for name in ("mm_layers", "moe_layers"):
            outside = [i for i in getattr(self, name) if i not in layers]
            if outside:
                raise ValueError(f"{name} contains layer ids outside [0, {self.num_layers}): {outside}")
        if self.dense_intermediate_size <= 0 and len(self.moe_layers) < self.num_layers:
            raise ValueError("Dense layers need a positive ffn size; set ffn_hidden_size for tiny hidden sizes.")
