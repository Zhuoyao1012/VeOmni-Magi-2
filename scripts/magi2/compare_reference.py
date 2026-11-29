"""Compare ``Magi2TransformerModel`` against activations from ``capture_reference.py``.

Loads the reference state dict with ``strict=True`` (key and shape parity), then reports:
- block input (embedders, RoPE, time-token overwrite);
- each layer with teacher forcing: the reference layer input is fed to the eager layer, so
  the error is per-layer rather than accumulated;
- router top-k agreement on the same inputs;
- the free-running final output.
The reference runs bf16 linears and residual streams with fused kernels; the eager model
computes in fp32, so tolerances are bf16-scale and every metric is printed.

    python scripts/magi2/compare_reference.py --reference /path/reference.pt
"""

import argparse
import json

import torch

from veomni.models.diffusers.magi2.magi2_transformer.configuration_magi2_transformer import Magi2TransformerConfig
from veomni.models.diffusers.magi2.magi2_transformer.modeling_magi2_transformer import (
    TEXT,
    TIME,
    Magi2TransformerModel,
)


def _rel_err(got: torch.Tensor, want: torch.Tensor) -> float:
    got, want = got.double(), want.double()
    return float((got - want).norm() / want.norm().clamp_min(1e-12))


def build_model(reference: dict) -> Magi2TransformerModel:
    dims, moe = reference["model_config"], reference["moe_config"]
    config = Magi2TransformerConfig(
        **dims,
        moe_layers=moe["moe_layers"],
        moe_num_heads=moe["num_heads"],
        moe_num_experts=moe["num_experts"],
        moe_top_k=moe["top_k"],
        moe_expert_intermediate_size=moe["expert_intermediate_size"],
        moe_shared_expert_intermediate_size=moe["shared_expert_intermediate_size"],
        moe_modality_specific_expert_intermediate_size=moe["modality_specific_expert_intermediate_size"],
    )
    model = Magi2TransformerModel(config).float()
    state = {k: v.float() if v.is_floating_point() else v for k, v in reference["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.no_grad()
def compare(reference: dict, device: str) -> dict:
    model = build_model(reference).to(device)
    samples = reference["samples"]
    packed = {k: torch.cat([s[k] for s in samples]).to(device) for k in samples[0]}
    modality = torch.where(packed["modality_mapping"] == TIME, TEXT, packed["modality_mapping"]).long()
    lengths = [len(s["modality_mapping"]) for s in samples]
    segment_ids = torch.repeat_interleave(
        torch.arange(len(lengths), device=device), torch.tensor(lengths, device=device)
    )

    report = {}
    hidden, rope = model.pre_adapter(packed["x"], packed["coords_mapping"], modality)
    width = packed["time_token_sequence"].shape[-1]
    hidden = torch.cat([packed["time_token_sequence"], hidden[:, width:]], dim=-1)
    report["block_input_rel_err"] = _rel_err(hidden.cpu(), reference["block_input"])
    report["rope_max_abs_err"] = float((rope.cpu() - reference["rope"]).abs().max())

    layers = []
    for i, layer in enumerate(model.block.layers):
        ref_in = reference["layer_inputs"][i].float().to(device)
        out = layer(ref_in, rope, modality, segment_ids)
        entry = {
            "layer": i,
            "type": "moe" if layer.is_moe else "dense",
            "rel_err": _rel_err(out.cpu(), reference["layer_outputs"][i]),
        }
        if i in reference["routes"]:
            ref_probs, ref_idx = reference["routes"][i]
            # Re-derive the MoE input exactly as the layer does, then route it.
            s = ref_in.view(ref_in.shape[0], layer.num_stream, -1)
            h_pre, h_post, h_res = layer._mhc_coefficients(s, modality, "attn")
            s = torch.einsum("tij,tjc->tic", h_res, s) + torch.einsum(
                "tn,tc->tnc",
                h_post,
                layer.attention(torch.einsum("tn,tnc->tc", h_pre, s), rope, modality, segment_ids),
            )
            m_pre, _, _ = layer._mhc_coefficients(s, modality, "mlp")
            moe_in = layer.mlp.split_linear(layer.mlp.pre_norm(torch.einsum("tn,tnc->tc", m_pre, s), modality))
            moe = layer.mlp.moe_mlp
            probs, idx = moe.route(moe_in.view(moe_in.shape[0], moe.num_heads, moe.d_head))
            same = (idx.sort(-1).values.cpu() == ref_idx.sort(-1).values).all(-1)
            entry["route_set_agreement"] = float(same.float().mean())
            agree = same.unsqueeze(-1).expand_as(ref_probs)
            got_sorted = probs.cpu().gather(-1, idx.cpu().argsort(-1))
            want_sorted = ref_probs.gather(-1, ref_idx.argsort(-1))
            entry["route_prob_max_abs_err_on_agreeing"] = (
                float((got_sorted - want_sorted)[agree].abs().max()) if agree.any() else None
            )
        layers.append(entry)
    report["layers"] = layers

    final = model.forward_packed(
        packed["x"], packed["coords_mapping"], packed["modality_mapping"], segment_ids, packed["time_token_sequence"]
    )
    report["final_rel_err"] = _rel_err(final.cpu(), reference["final"])
    report["reference_env"] = reference.get("env", {})
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    reference = torch.load(args.reference, map_location="cpu", weights_only=False)
    print(json.dumps(compare(reference, args.device), indent=2))


if __name__ == "__main__":
    main()
