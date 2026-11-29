"""Record MAGI-2 preview reference activations for VeOmni parity checks.

Runs in the MAGI-2 inference environment (e.g. the ``sandai/magi-2-preview`` image) with
``MAGI-2-preview`` on ``PYTHONPATH``; VeOmni is not imported. Builds the reference
``Transformer`` at reduced dimensions that its Triton MoE and FA3 kernels accept, fills
weights deterministically, and saves the state dict, packed inputs, per-layer outputs
(packed order), router decisions and the final output. ``compare_reference.py`` replays
them through ``Magi2TransformerModel``.

    python scripts/magi2/capture_reference.py --output /path/reference.pt
"""

import argparse
import importlib.util
import os
from pathlib import Path

import torch
import torch.distributed as dist


# Reference kernel constraints: MoE d_head % 64 == 0, d_expert % 32 == 0; FA3 head_dim 64.
PARITY_MODEL = {
    "num_layers": 4,
    "hidden_size": 256,
    "head_dim": 64,
    "num_query_groups": 4,
    "video_in_channels": 16,
    "audio_in_channels": 24,
    "text_in_channels": 40,
    "mm_layers": [0, 3],
}
PARITY_MOE = {
    "num_experts": 8,
    "top_k": 2,
    "moe_layers": [1, 2],
    "num_heads": 4,
    "expert_intermediate_size": 64,
    "shared_expert_intermediate_size": 64,
    "modality_specific_expert_intermediate_size": 64,
}
TIME_CHANNEL_DIM = 64


def _load_synthetic():
    # synthetic.py depends only on torch, so load it by path without importing veomni.
    path = Path(__file__).resolve().parents[2] / "veomni/models/diffusers/magi2/magi2_transformer/synthetic.py"
    spec = importlib.util.spec_from_file_location("magi2_synthetic", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def _fill_weights(model: torch.nn.Module, seed: int) -> None:
    """Deterministic non-trivial values: zero-init norms, biases and sinks would hide layout bugs."""
    gen = torch.Generator().manual_seed(seed)
    for name, param in model.named_parameters():
        if "mhc_alpha" in name:
            value = torch.full(param.shape, 0.01)
        elif name.endswith("norm.weight") or "mhc_bias" in name or name.endswith("sinks"):
            value = 0.1 * torch.randn(param.shape, generator=gen)
        else:
            value = 0.02 * torch.randn(param.shape, generator=gen)
        param.copy_(value.to(param.dtype))
    for name, buffer in model.named_buffers():
        if name.endswith("expert_bias") or name.endswith("expert_bias_ema"):
            buffer.copy_(0.05 * torch.randn(buffer.shape, generator=gen))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from inference.common.magi2_config import MHCConfig, ModelConfig, MoEConfig
    from inference.infra.parallelism.context_parallel.ulysses_scheduler import ulysses_scheduler
    from inference.model.magi2_preview import Modality, ModalityDispatcher, Transformer, VarlenHandler

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29533")
    dist.init_process_group("nccl", rank=0, world_size=1)
    # The package re-exports ``psm`` as a manager instance; the initializer lives on the module.
    importlib.import_module("inference.infra.distributed.psm").initialize_model_parallel(cp_size=1)
    torch.cuda.set_device(0)

    config = ModelConfig(**PARITY_MODEL, moe_config=MoEConfig(**PARITY_MOE), mhc_config=MHCConfig(num_stream=4))
    config.num_heads_q = config.hidden_size // config.head_dim
    config.num_heads_kv = config.num_query_groups
    # ElementWiseFourierEmbed creates its bands buffer on an explicit CPU device; move afterwards.
    model = Transformer(config).cuda().eval()
    _fill_weights(model, args.seed)

    synthetic = _load_synthetic()
    dims = type("Dims", (), {"time_channel_dim": TIME_CHANNEL_DIM, **PARITY_MODEL})
    samples = [synthetic.build_synthetic_sample(dims, seed=s, audio_len=3 + s) for s in (11, 12)]
    lengths = [len(sample["modality_mapping"]) for sample in samples]
    cu_seqlens = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device="cuda")
    varlen = VarlenHandler(cu_seqlens, cu_seqlens, max(lengths), max(lengths))
    packed = {k: torch.cat([s[k] for s in samples]).cuda() for k in ("x", "coords_mapping", "time_token_sequence")}
    modality_mapping = torch.cat([s["modality_mapping"] for s in samples]).to(torch.int32).cuda()

    with torch.inference_mode():
        final = model(packed["x"], packed["coords_mapping"], modality_mapping, varlen, packed["time_token_sequence"])

        # Drive the (uncompiled) layers directly, mirroring Transformer.forward / TransformerBlock.forward.
        ulysses_scheduler().dispatch(packed["x"])
        cp_sizes = torch.tensor(ulysses_scheduler().cp_split_sizes, device="cuda", dtype=torch.long)
        modality = modality_mapping.clone()
        modality[modality == Modality.TIME] = Modality.TEXT
        dispatcher = ModalityDispatcher(modality, 3)
        idx = [(modality == m).nonzero().flatten() for m in (Modality.VIDEO, Modality.AUDIO, Modality.TEXT)]
        time_idx = (modality_mapping == Modality.TIME).nonzero().flatten()
        hidden, rope = model.pre_adapter(packed["x"], packed["coords_mapping"], *idx, time_idx)
        hidden[:, :TIME_CHANNEL_DIM] = packed["time_token_sequence"].to(hidden.dtype)
        block_input = hidden.clone()

        routes = {}

        def record_route(layer_id):
            def hook(module, inputs):
                x = inputs[0]
                probs, indices = module._route(x.view(x.shape[0], module.config.num_heads, -1))
                inv = dispatcher.inv_permute_mapping
                routes[layer_id] = (probs[:, inv].float().cpu(), indices[:, inv].cpu())

            return hook

        handles = [
            layer.mlp.moe_mlp.register_forward_pre_hook(record_route(i))
            for i, layer in enumerate(model.block.layers)
            if hasattr(layer.mlp, "moe_mlp")
        ]
        layer_inputs, layer_outputs = [], []
        x = dispatcher._permute(hidden.to(torch.bfloat16))
        for layer in model.block.layers:
            layer_inputs.append(dispatcher._inv_permute(x).cpu())
            x = layer(x, rope, varlen, dispatcher, cp_sizes)
            layer_outputs.append(dispatcher._inv_permute(x).cpu())
        for handle in handles:
            handle.remove()

    torch.save(
        {
            "model_config": {**PARITY_MODEL, "time_channel_dim": TIME_CHANNEL_DIM},
            "moe_config": PARITY_MOE,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "samples": samples,
            "block_input": block_input.float().cpu(),
            "rope": rope.float().cpu(),
            "layer_inputs": layer_inputs,
            "layer_outputs": layer_outputs,
            "routes": routes,
            "final": final.float().cpu(),
            "env": {"torch": torch.__version__, "build_info": _build_info()},
        },
        args.output,
    )
    print(f"saved {args.output}: {len(layer_outputs)} layers, final {tuple(final.shape)}")
    dist.destroy_process_group()


def _build_info() -> str:
    path = Path("/etc/magi2-build-info")
    return path.read_text() if path.exists() else "unknown"


if __name__ == "__main__":
    main()
