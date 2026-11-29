"""Eager MAGI-2 transformer: checkpoint layout, component math and a tiny training step."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from veomni.models.diffusers.magi2.magi2_transformer.configuration_magi2_transformer import Magi2TransformerConfig
from veomni.models.diffusers.magi2.magi2_transformer.modeling_magi2_transformer import (
    Magi2MLP,
    Magi2MoELayer,
    Magi2TransformerModel,
    attention_with_sink,
    fourier_rope,
    swiglu7_split,
)
from veomni.models.diffusers.magi2.magi2_transformer.synthetic import build_synthetic_sample


ROOT = Path(__file__).resolve().parents[3]
TOY_CONFIG = ROOT / "tests/toy_config/magi2_toy/config.json"


def toy_config() -> Magi2TransformerConfig:
    return Magi2TransformerConfig(**json.loads(TOY_CONFIG.read_text()))


def toy_model(seed: int = 0) -> Magi2TransformerModel:
    torch.manual_seed(seed)
    return Magi2TransformerModel(toy_config()).float()


def collate(samples):
    return {key: [sample[key] for sample in samples] for key in samples[0]}


def test_production_state_dict_matches_released_checkpoint_layout():
    with torch.device("meta"):
        model = Magi2TransformerModel(Magi2TransformerConfig())
    shapes = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    # 11 non-layer keys + 4 dense layers x 25 + 36 MoE layers x 35 (index.json of the preview release).
    assert len(shapes) == 1371
    expected = {
        "pre_adapter.video_embedder.weight": (12288, 48),
        "pre_adapter.text_embedder.weight": (12288, 5120),
        "pre_adapter.rope.bands": (16,),
        "post_adapter.final_linear_audio.weight": (64, 12288),
        "block.layers.0.attention.linear_qkv.weight": (9216 * 3, 3072),
        "block.layers.0.attention.q_norm.weight": (128 * 3,),
        "block.layers.0.mhc_norm.weight": (12288 * 3,),
        "block.layers.0.mlp.up_gate_proj.weight": (49152, 3072),
        "block.layers.0.mlp.down_proj.weight": (9216, 8192),
        "block.layers.2.attention.linear_qkv.weight": (9216, 3072),
        "block.layers.2.attention.linear_g.weight": (24, 3072),
        "block.layers.2.attention.sinks": (1, 24),
        "block.layers.2.mhc_phi_fused_attn": (12288, 24),
        "block.layers.2.mhc_bias_res_mlp": (4, 4),
        "block.layers.2.mlp.pre_norm.weight": (9216,),
        "block.layers.2.mlp.moe_mlp.gate": (3072, 256),
        "block.layers.2.mlp.moe_mlp.W_gate": (3072, 256, 1280),
        "block.layers.2.mlp.moe_mlp.W_down": (3072, 1280, 256),
        "block.layers.2.mlp.moe_mlp.router.expert_bias_ema": (3072,),
        "block.layers.2.mlp.shared_expert_fc1.weight": (2560, 3072),
        "block.layers.2.mlp.modality_specific_shared_expert_fc1.weight": (7680, 3072),
        "block.layers.2.mlp.modality_specific_shared_expert_fc2.weight": (9216, 1280),
        "block.layers.39.mlp.up_gate_proj.weight": (49152, 3072),
    }
    assert {key: shapes[key] for key in expected} == expected


def test_layer_types_follow_config_pattern():
    model = toy_model()
    kinds = [type(layer.mlp) for layer in model.block.layers]
    assert kinds == [Magi2MLP, Magi2MoELayer, Magi2MoELayer, Magi2MLP]
    modality_widths = [layer.attention.linear_qkv.num_modality for layer in model.block.layers]
    assert modality_widths == [3, 1, 1, 3]


def test_tiny_forward_backward_update_is_finite():
    model = toy_model()
    batch = collate([build_synthetic_sample(model.config, seed=s) for s in (1, 2)])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    output = model(**batch)
    loss = output.loss["mse_loss"]
    assert torch.isfinite(loss)
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
    optimizer.step()
    changed = [name for name, p in model.named_parameters() if not torch.equal(before[name], p)]
    assert len(changed) == len(before)
    assert [p.shape[0] for p in output.predictions] == [len(m) for m in batch["modality_mapping"]]


def test_gradient_checkpointing_reruns_layers_and_matches_gradients():
    batch = collate([build_synthetic_sample(toy_config(), seed=s) for s in (1, 2)])
    results = []
    for checkpointing in (False, True):
        model = toy_model()
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        calls = []
        for layer in model.block.layers:
            layer.attention.register_forward_hook(lambda *_, calls=calls: calls.append(1))
        loss = model(**batch).loss["mse_loss"]
        forward_calls = len(calls)
        loss.backward()
        results.append(
            (loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters()}, forward_calls, len(calls))
        )
    (loss_ref, grads_ref, fwd_ref, total_ref), (loss_ckpt, grads_ckpt, fwd_ckpt, total_ckpt) = results
    num_layers = toy_config().num_layers
    assert (fwd_ref, total_ref) == (num_layers, num_layers)
    assert (fwd_ckpt, total_ckpt) == (num_layers, 2 * num_layers)  # backward recomputed every layer
    torch.testing.assert_close(loss_ckpt, loss_ref, rtol=0, atol=0)
    for name, grad in grads_ref.items():
        torch.testing.assert_close(grads_ckpt[name], grad, rtol=1e-6, atol=1e-7, msg=name)


def test_packed_samples_do_not_interact():
    model = toy_model().eval()
    samples = [build_synthetic_sample(model.config, seed=s, audio_len=3 + s) for s in (3, 4)]
    with torch.no_grad():
        packed = model(**collate(samples)).predictions
        single = [model(**collate([sample])).predictions[0] for sample in samples]
    for got, want in zip(packed, single):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_text_rows_have_no_output_and_are_excluded_from_loss():
    model = toy_model().eval()
    sample = build_synthetic_sample(model.config, seed=5)
    with torch.no_grad():
        prediction = model(**collate([sample])).predictions[0]
    text = sample["modality_mapping"] == 2
    video = sample["modality_mapping"] == 0
    assert torch.count_nonzero(prediction[text]) == 0
    assert torch.count_nonzero(prediction[video][:, model.config.video_in_channels :]) == 0


def test_attention_sink_matches_fa3_lse_correction():
    torch.manual_seed(0)
    lengths, heads, dim = [5, 3], 4, 16
    q, k, v = (torch.randn(sum(lengths), heads, dim, dtype=torch.float64) for _ in range(3))
    sinks = torch.randn(1, heads, dtype=torch.float64)
    segment_ids = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))

    expected, start = [], 0
    for length in lengths:
        qs, ks, vs = (t[start : start + length].transpose(0, 1) for t in (q, k, v))
        logits = qs @ ks.transpose(-1, -2) / math.sqrt(dim)
        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        out = torch.softmax(logits, dim=-1) @ vs
        sink = sinks.view(heads, 1, 1)
        expected.append((out * torch.exp(lse - torch.logaddexp(lse, sink))).transpose(0, 1))
        start += length
    got = attention_with_sink(q, k, v, sinks, segment_ids)
    torch.testing.assert_close(got.double(), torch.cat(expected), rtol=1e-6, atol=1e-6)


def test_head_indexed_moe_matches_bruteforce_loop():
    model = toy_model()
    moe = model.block.layers[1].mlp.moe_mlp
    with torch.no_grad():
        moe.router.expert_bias.normal_()
    x = torch.randn(7, model.config.hidden_size)
    got = moe(x)

    heads, experts, d_head = moe.num_heads, moe.num_experts, moe.d_head
    want = torch.zeros(7, heads, d_head)
    for s in range(7):
        for h in range(heads):
            xh = x[s, h * d_head : (h + 1) * d_head]
            scores = torch.sigmoid(moe.gate[h * experts : (h + 1) * experts] @ xh)
            biased = scores + moe.router.expert_bias[h * experts : (h + 1) * experts]
            chosen = torch.topk(biased, moe.top_k).indices
            probs = scores[chosen] / scores[chosen].sum() * moe.route_scale
            for e, p in zip(chosen.tolist(), probs):
                gid = h * experts + e
                act = swiglu7_split(xh @ moe.W_gate[gid], xh @ moe.W_up[gid])
                want[s, h] += p * (act @ moe.W_down[gid])
    torch.testing.assert_close(got, want.view(7, -1), rtol=1e-5, atol=1e-5)


def test_mhc_residual_mixing_is_doubly_stochastic():
    model = toy_model()
    layer = model.block.layers[1]
    with torch.no_grad():
        layer.mhc_bias_res_attn.normal_()
    s = torch.randn(6, model.config.num_stream, model.config.hidden_size)
    _, h_post, h_res = layer._mhc_coefficients(s, torch.zeros(6, dtype=torch.long), "attn")
    ones = torch.ones(6, model.config.num_stream)
    torch.testing.assert_close(h_res.sum(-1), ones, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(h_res.sum(-2), ones, rtol=1e-4, atol=1e-4)
    assert ((h_post > 0) & (h_post < 2)).all()


def test_fourier_rope_reference_layout():
    bands = torch.tensor([1.0, 0.5])
    # Video token at (t=1, h=0, w=2) in a (2, 3, 3) grid with ref == size: centred h/w, scale 1.
    coords = torch.tensor([[1.0, 0.0, 2.0, 2.0, 3.0, 3.0, 2.0, 3.0, 3.0]])
    pos = torch.tensor([1.0, -1.0, 1.0])
    proj = pos[:, None] * bands
    expected = torch.cat([proj.sin(), proj.cos()]).flatten().unsqueeze(0)
    torch.testing.assert_close(fourier_rope(coords, bands), expected)
    # Text with Lt > 1 and ref 1 gets zero temporal scale.
    text = torch.tensor([[-3.0, 0.0, 0.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    assert torch.equal(fourier_rope(text, bands)[0, :6], torch.zeros(6))


def test_default_layer_pattern_truncates_to_prefix():
    config = Magi2TransformerConfig(num_layers=13)
    # A 13-layer prefix of the release: two dense multimodal layers, then eleven MoE layers.
    assert config.mm_layers == [0, 1]
    assert config.moe_layers == list(range(2, 13))
    with pytest.raises(ValueError, match="mm_layers"):
        Magi2TransformerConfig(num_layers=13, mm_layers=[0, 1, 38, 39])


def test_converter_skips_layers_beyond_prefix_and_selects_router_bias():
    from veomni.models.diffusers.magi2.magi2_transformer.checkpoint_tensor_converter import (
        Magi2CheckpointTensorConverter,
    )

    prefix = "block.layers.1.mlp.moe_mlp.router."
    raw, ema = torch.zeros(4), torch.ones(4)
    for source, want in (("ema", ema), ("main", raw)):
        converter = Magi2CheckpointTensorConverter(num_layers=2, router_bias_source=source)
        assert converter.should_skip_without_loading("block.layers.2.attention.sinks")
        assert not converter.should_skip_without_loading("block.layers.1.attention.sinks")
        assert not converter.can_handle("pre_adapter.rope.bands")
        assert converter.convert(prefix + "expert_bias", raw) is None
        assert converter.convert(prefix + "expert_bias_ema", ema).tensor is ema
        (result,) = converter.finalize()
        assert result.name == prefix + "expert_bias" and result.tensor is want


def test_truncated_model_loads_prefix_of_saved_checkpoint(tmp_path):
    from tests.tools.training_utils import make_eager_ops_config
    from veomni.models.auto import build_foundation_model
    from veomni.utils.device import get_device_type

    full = toy_model(seed=1)
    with torch.no_grad():
        for layer in full.block.layers:
            if layer.is_moe:
                layer.mlp.moe_mlp.router.expert_bias.normal_()
                layer.mlp.moe_mlp.router.expert_bias_ema.normal_()
    full.save_pretrained(tmp_path)

    config = toy_config()
    config.num_layers, config.mm_layers, config.moe_layers = 2, [0], [1]
    device = get_device_type()
    prefix = build_foundation_model(
        config_path=config,
        weights_path=str(tmp_path),
        torch_dtype="float32",
        init_device=device,
        ops_implementation=make_eager_ops_config(),
    )
    full_state = full.state_dict()
    for name, value in prefix.state_dict().items():
        want = full_state[name]
        if name.endswith("router.expert_bias"):
            want = full_state[name + "_ema"]
        torch.testing.assert_close(value.cpu(), want, rtol=0, atol=0, msg=name)

    # With the bias swap applied to the full model too, prefix layers compute the same hidden states.
    with torch.no_grad():
        for layer in full.block.layers:
            if layer.is_moe:
                layer.mlp.moe_mlp.router.expert_bias.copy_(layer.mlp.moe_mlp.router.expert_bias_ema)
    sample = build_synthetic_sample(config, seed=6)
    modality = sample["modality_mapping"]
    segment_ids = torch.zeros_like(modality)
    with torch.no_grad():
        hidden, rope = full.pre_adapter(sample["x"], sample["coords_mapping"], modality)
        for layer in full.block.layers[:2]:
            hidden = layer(hidden, rope, modality, segment_ids)
        prefix = prefix.cpu().eval()
        got, rope = prefix.pre_adapter(sample["x"], sample["coords_mapping"], modality)
        got = prefix.run_layers(got, rope, modality, segment_ids)
    torch.testing.assert_close(got, hidden, rtol=1e-6, atol=1e-6)


def test_registry_resolves_toy_config_in_fresh_process():
    script = (
        "from veomni.models import MODEL_CONFIG_REGISTRY, MODELING_REGISTRY\n"
        "cfg = MODEL_CONFIG_REGISTRY['Magi2Transformer']()\n"
        f"config = cfg.from_pretrained({str(TOY_CONFIG.parent)!r})\n"
        "model = MODELING_REGISTRY['Magi2Transformer']()._from_config(config)\n"
        "print(type(model).__name__, config.num_layers)\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=ROOT, check=True)
    assert result.stdout.strip().splitlines()[-1] == "Magi2TransformerModel 4"


@pytest.mark.skipif(
    "MAGI2_REFERENCE_PT" not in __import__("os").environ,
    reason="set MAGI2_REFERENCE_PT to a file from scripts/magi2/capture_reference.py",
)
def test_matches_captured_reference_within_bf16_tolerance():
    sys.path.insert(0, str(ROOT / "scripts/magi2"))
    from compare_reference import compare

    reference = torch.load(__import__("os").environ["MAGI2_REFERENCE_PT"], map_location="cpu", weights_only=False)
    report = compare(reference, "cuda" if torch.cuda.is_available() else "cpu")
    # The reference runs bf16 linears/residuals with fused kernels; the eager model computes in fp32.
    assert report["rope_max_abs_err"] == 0.0
    assert report["block_input_rel_err"] < 1e-3
    for layer in report["layers"]:
        assert layer["rel_err"] < 1e-2, layer
        if "route_set_agreement" in layer:
            assert layer["route_set_agreement"] >= 0.98, layer
            assert layer["route_prob_max_abs_err_on_agreeing"] < 5e-3, layer
    assert report["final_rel_err"] < 2e-2
