# MAGI-2 preview (Stone 1: eager training integration)

Status: correctness-first integration of the MAGI-2 preview transformer
(`MAGI-2-preview/inference/model/magi2_preview.py`). It is a small-scale training
path, not a production recipe: no MAGI-2 training objective, CP/EP, fused kernels
or throughput claims. Plan and progress: `docs/plans/magi2_stone1_plan.md`;
source audit with line references: `docs/plans/magi2_stone1_source_audit.md`.

## What is implemented

- `Magi2Transformer` (`veomni/models/diffusers/magi2/magi2_transformer/`): an eager
  PyTorch port of the preview transformer with release parameter names and shapes.
  Defaults reproduce the 40-layer preview config (hidden 3072, 4-stream MHC,
  dense multimodal layers 0, 1, 38, 39, head-indexed MoE in layers 2–37).
- Packed inputs, one tensor per sample (the DiT collator keeps per-sample lists):
  `x [L, C]` (zero-padded to the widest modality), `coords_mapping [L, 9]`,
  `modality_mapping [L]` (video 0, audio 1, text 2, time 3),
  `time_token_sequence [L, time_channel_dim]`, optional `training_target [L, out]`.
  Samples are packed into one sequence; attention never crosses samples.
- Output: per-sample predictions `[L_i, max(video_in, audio_in)]`; text rows are zero.
  With `training_target`, the loss is `mse_loss` over video/audio columns only.
- Checkpoint loading: release keys load directly through VeOmni's loader. A
  `num_layers` smaller than 40 loads a layer prefix (deeper layers are skipped by name
  without being read). `router_bias_source: ema` (default, as in MAGI-2 inference)
  copies `expert_bias_ema` into the routing bias; `main` keeps the raw bias.
- Gradient checkpointing per layer (`GradientCheckpointingLayer`).

## Not implemented / limitations

- **Objective:** the source defines no training loss, target, timestep sampling or
  optimizer. The test objective is MSE against random targets and only validates
  wiring and gradients. No MAGI-2 condition model is provided; training uses
  already-embedded packed tensors.
- **Numerics:** compute follows parameter dtype; the reference's bf16 casts of residual
  streams, MHC coefficients and MoE accumulation are not mirrored.
- **Performance:** attention materializes `[heads, L, L]` and the MoE loops over
  selected experts. Intended for small correctness runs only.
- **Parallelism:** FSDP2 wrapping uses `Magi2TransformerLayer` as the block. Ulysses
  SP, context parallelism and expert parallelism are not implemented; FSDP mixed
  precision does not yet exempt the reference's fp32 parameters (norms, MHC, router,
  adapters).
- **Release weights:** loading the 228 GB release is not yet exercised.

## Toy configuration and tests

`tests/toy_config/magi2_toy/config.json`: 4 layers (dense-mm, MoE, MoE, dense-mm),
hidden 64, head_dim 32, 2 query heads, 4 MHC streams, 2 MoE heads x 8 experts, top-2.
The `magi2` dummy dataset produces synthetic packed samples with the preview data
proxy's coordinate and time-embedding conventions.

```bash
pytest tests/models/diffusers/test_magi2.py            # component math, layout, loading
pytest tests/models/diffusers/test_magi2_training.py   # DiTTrainer steps + DCP resume (accelerator)
```

`test_magi2_training.py` trains six steps through `tests/train_scripts/train_dit_test.py`,
saves a DCP checkpoint at step 3, resumes in a fresh process and requires identical
loss and grad norm for steps 4–6. It has two cases: one process with `fsdp_mode=ddp`
(VeOmni enables FSDP only for world size > 1), and two processes with FSDP2, meta init
and one FSDP unit per `Magi2TransformerLayer` (bf16 params, fp32 reduce). Both passed on
H100 PCIe (2026-11-27); the FSDP2 case skips with fewer than two GPUs.

## Reference parity

`scripts/magi2/capture_reference.py` runs the MAGI-2 reference at reduced dimensions in
its own environment and saves weights, inputs, per-layer outputs and router decisions;
`scripts/magi2/compare_reference.py` loads them into `Magi2TransformerModel`
(`strict=True`) and reports per-layer (teacher-forced) and final errors.

```bash
# In the MAGI-2 environment (e.g. sandai/magi-2-preview), MAGI-2-preview on PYTHONPATH:
python scripts/magi2/capture_reference.py --output reference.pt
# In the VeOmni environment:
python scripts/magi2/compare_reference.py --reference reference.pt
```

Result on one H100 PCIe (2026-11-27), reference = local `MAGI-2-preview` source inside
`sandai/magi-2-preview:2712106` (FA3 with sinks, Triton MoE, `magi_compile`), random
deterministic weights at 4 layers / hidden 256 / head_dim 64 / 4 MoE heads x 8 experts:

| Check | Result |
| --- | --- |
| Reference `state_dict` into eager model | `strict=True` load succeeds |
| RoPE | exact |
| Block input (embedders + time overwrite) | rel err 1.4e-4 |
| Per layer, teacher-forced (dense, MoE, MoE, dense) | rel err 4.3e-3, 3.3e-3, 3.1e-3, 3.0e-3 |
| Router top-k sets | 99.5% agree (1 of 204 token-head decisions), probs within 4.6e-4 |
| Final output | rel err 6.8e-3 |

The reference computes in bf16, the eager model in fp32, so errors are at bf16 rounding
scale; this is not bitwise parity and does not use the released weights. With a captured
file, `MAGI2_REFERENCE_PT=reference.pt pytest tests/models/diffusers/test_magi2.py` checks
these bounds.

## Interfaces preserved for Stone 2

- **Layer contract.** `Magi2TransformerLayer(hidden [L, n*c], rope [L, 6*head_dim/8], modality [L], segment_ids [L])`.
  Everything except attention is token-wise, so Ulysses SP can shard tokens and exchange
  heads only around `attention_with_sink` (24 query heads). `segment_ids` maps to
  `cu_seqlens` for a varlen kernel; the sink is one logit per head in the softmax denominator.
- **Expert parallelism is over MoE heads, not tokens.** Expert tensors are
  `[moe_num_heads * num_experts, ...]` head-major; the reference EP rank `r` owns rows
  `[r * ceil(H/ep) * E, (r + 1) * ceil(H/ep) * E)` (zero-padded past `H * E`) and exchanges
  `(S, H, D) -> (S * ep, H / ep, D)`. Keep this layout so release checkpoints shard without
  re-ordering.
- **Precision.** The reference keeps norms, MHC parameters, router gate/bias, sinks and
  adapters in fp32. Under FSDP2 mixed precision they currently run in bf16; exempting them
  needs MHC parameters grouped in a submodule without changing checkpoint keys.
- **Kernels.** The eager attention (`[H, L, L]`) and per-expert MoE loop are correctness
  paths; production needs varlen attention with sinks and a grouped-GEMM MoE with backward
  (the reference Triton MoE is forward-only).
- **Objective.** The model consumes `training_target` but owns no noise/timestep sampling;
  a MAGI-2 condition model and objective need an authoritative training specification.

