# MAGI-2 Preview Source Audit (Stone 1, work package 0)

Read-only audit of `MAGI-2-preview` for the eager VeOmni re-implementation. Checkpoint keys/shapes/dtypes were cross-checked against the public safetensors index and shard headers (header-only reads, no weights downloaded).

Citation prefixes (paths under `MAGI-2-preview/`):
P = `inference/model/magi2_preview.py`, C = `inference/common/magi2_config.py`, K = `inference/infra/checkpoint/magi2_checkpointing.py`, R = `inference/flash_mh_moe/route.py`, F = `inference/flash_mh_moe/triton/mh_moe_fwd.py`, D = `inference/pipeline/preview_data_proxy.py`, S = `inference/pipeline/sampler.py`, J = `configs/magi2_preview.json`.

## 1. Architecture config

| Field | Default | Cite |
|---|---|---|
| num_layers | 40 | C:124, J:11 |
| hidden_size `c` | 3072 | C:125 |
| head_dim | 128 | C:126 |
| num_heads_q | hidden_size // head_dim = 24 | C:348-350 |
| num_heads_kv | num_query_groups = 24 (no effective GQA) | C:127, C:351 |
| video / audio / text in_channels | 48 / 64 / 5120 | C:128-130 |
| params_dtype | bf16 | C:131 |
| dense FFN | int(c*4*2/3)//128*128 = 8192 | C:132, P:2956-2962 |
| mm_layers (3-modality weights) | [0, 1, 38, 39] | C:133 |
| activation | `swiglu7` only | C:134-135, P:65-104 |
| attn_softcap | -1.0 | C:136, P:2416 |
| attn gating / sinks / sink_token_num | must be True / True / 1 | C:92-98, P:3173-3181 |
| mhc enable / num_stream `n` / alpha_init | True / 4 / 0.01 | C:101-104 |
| moe num_experts `E` (per MoE head) | 256 | C:108 |
| moe top_k | 6 | C:109 |
| moe score_func / route_norm / route_scale | sigmoid / True / 4.90 | C:110-112 |
| moe_layers | 2..37 | C:113 |
| expert / shared / modality-specific intermediate | 1280 each | C:114-116 |
| moe num_heads `Hm` | 12 (d_head 256) | C:117, P:2506 |

Hard-coded: RMSNorm eps 1e-6, all norms `(1 + w)` parameterized with zero init (P:504, P:524, P:2331); MHC Sinkhorn 20 iterations, eps 1e-12 (P:3014). Embedders, head, norms, MHC params, router gate and sinks are fp32; other linears bf16.

Layer composition: 0, 1, 38, 39 are dense FFN with 3-modality weights everywhere; 2–37 are MoE with single-modality attention/MHC weights but a 3-modality MoE pre-norm and modality-specific shared expert (P:2918, P:2939-2973).

## 2. Forward contract

`Transformer.forward(x, coords_mapping, modality_mapping, varlen_handler, time_token_sequence=None)` (P:3206-3248), with packed length L:

- `x` [L, Cmax] fp32: video patches, audio, text, ref-image tokens, optional time token, each zero-padded to the widest modality; embedders slice `[:, :in_channels]` (D:100-112, D:215-226, P:2857-2873).
- `modality_mapping` [L] int: VIDEO=0, AUDIO=1, TEXT=2, TIME=3; TIME is remapped to TEXT first (P:71-78, P:3224-3230).
- `coords_mapping` [L, 9] fp32: (t, h, w, T, H, W, refT, refH, refW) (P:741, P:786-833, D:276-330).
- `varlen_handler`: cu_seqlens per packed sample; bidirectional attention within a sample only (P:2067-2072, P:2156-2158).
- `time_token_sequence` [L, 64]: `sinusoidal_embedding_1d(64, t)` (P:2075-2087).

Conditioning: no adaLN. `x[:, :64] = time_token_sequence` after embedding, before blocks (P:3236-3237).
Output: [L, 64] fp32 in packed order. Video rows use columns 0..47, audio 0..63, text rows zero (P:2894-2912). Semantics are flow-matching velocity at inference: x0 = x_t - sigma * v (S:745-746).

## 3. Layer structure

State between layers: [L, n*c] bf16, viewed as S [L, n, c] (P:3025-3027). The reference sorts tokens by modality inside the block (P:3138-3143, P:1472-1520); every op except attention is token-wise, so an eager version can use per-token modality selection instead.

**Multi-modality RMSNorm** (P:571-591, P:615-623): `y = x.float() * rsqrt(mean(x^2) + 1e-6) * (1 + w[mod])`, weight stored flat as [M*dim], modality-major.

**Per-layer** (P:3017-3042):
```
(hp, hq, hr) = MHC_coeffs(S, phi_attn); a_in = sum_i h_pre_i * S_i
S' = MHC_merge(S, Attention(a_in), h_post, h_res)
(mp, mq, mr) = MHC_coeffs(S', phi_mlp); m_in = sum_i m_pre_i * S'_i
S'' = MHC_merge(S', MLP_or_MoE(m_in), m_post, m_res)
```

**MHC** (P:1586-1601, P:1715-1738, P:1806-1809, P:1928-2038), k = 1/sqrt(n*c):
```
z = RMSNorm_mhc(S.view(L, n*c)) (fp32; per-modality in mm layers)
H = z @ Phi   (Phi [n*c, 2n + n^2]); split [n, n, n^2]
h_pre  = sigmoid(a_pre  * k * H_pre  + b_pre)
h_post = 2 * sigmoid(a_post * k * H_post + b_post)
M = a_res * k * H_res + b_res;  M = exp(M - max M)
repeat 20: M /= M.sum(-2) + 1e-12;  M /= M.sum(-1) + 1e-12
S_new[t, i] = sum_j M[t, i, j] * S[t, j] + h_post[t, i] * y[t]
```
h_post/h_res come from the pre-sublayer state. Reference casts h_* to bf16 before mixing.

**Attention** (P:2326-2423): pre_norm -> `g = linear_g(x)` [L, Hq] -> `linear_qkv` contiguous split q|k|v -> q_norm/k_norm RMSNorm over head_dim (one weight per modality, shared across heads, fp32 out) -> RoPE -> varlen non-causal softmax with one learnable sink logit per head (`o = sum exp(l) v / (sum exp(l) + exp(sink))`, scale 1/sqrt(head_dim)) -> `o * sigmoid(g)` per head -> linear_proj. All linears bias-free. Grouped linear weight [M*out, in], modality order VIDEO, AUDIO, TEXT (P:145-206).

**Dense MLP** (P:2437-2474): pre_norm -> up_gate_proj [2*F] -> swiglu7 with interleaved gate = u[..., 0::2], lin = u[..., 1::2] -> down_proj.
`swiglu7(g, l) = (g' * sigmoid(1.702 g')) * (clamp(l, -7, 7) + 1)`, g' = clamp(g, max=7), fp32 math (P:86-98).

**MoE** (P:2699-2806, R:39-159, F:50-181):
```
h = pre_norm(m_in)  (3 modalities)
X = split_linear(h).view(L, Hm, dh)
logits[h, s, e] = <X[s, h], gate.view(Hm, E, dh)[h, e]>  (fp32)
score = sigmoid(logits); sel = topk(score + expert_bias, k)  (bias for selection only)
p = gather(score, sel); p = p / max(sum p, 1e-12) * route_scale
Y[s, h] = sum_k p * down(swiglu7(X W_gate[gid], X W_up[gid]))   gid = h*E + e
out = merge_linear(Y) + shared_fc2(swiglu7(shared_fc1(h))) + ms_fc2[mod](swiglu7(ms_fc1[mod](h)))
```
Expert gate/up are separate tensors (not interleaved); shared experts use interleaved swiglu7 on fc1 output. Expert tensors are [in, out] layout: W_gate/W_up [Hm*E, dh, de], W_down [Hm*E, de, dh]. No aux loss, no capacity/dropping.

## 4. Embedding, RoPE, head

PreAdapter (P:2819-2876): per-modality `nn.Linear(in, n*c, bias=True)` fp32 (time/ref-special tokens use text).
RoPE (P:701-783, P:1127-1157): `bands = 1/10000^(i/16)`, i < 16 (buffer, stored in checkpoint). Per token `pos = (t,h,w) - center` (center (size-1)/2 for h/w, 0 for t), `scale = (ref-1)/(size-1)` (1 when both 1); `emb = [sin(pos*scale*band) (3x16), cos(...) (3x16)]`. Applied non-interleaved rotate_half to the first 96 = 0.75*head_dim dims of each head; the remaining dims are unrotated. Text tokens with Lt > 1 get zero rotation (scale_t = 0).
PostAdapter (P:2879-2912): video RMSNorm(n*c) -> Linear(n*c, 48); audio RMSNorm(n*c) -> Linear(n*c, 64); full 4-stream width, no stream sum.

## 5. Fused kernels

| Op | Eager reference in source |
|---|---|
| Triton multi-head / grouped RMSNorm (P:209-492) | yes, P:571, P:615 |
| Triton MHC ops (P:1534-1925) | yes, P:1599-1601, P:1715-1738, P:1809, P:1937-1939 |
| FA3 varlen + sinks (external `magi_attn_extensions`, P:34-39, P:2100-2310) | no; eager masked softmax with sink logit |
| `infra::magi2_mh_moe` Triton MoE (forward only, no autograd) | routing yes (R:39-159); expert GEMM documented by `_scatter_back` (F:189-215) |
| `magi_compile` on TransformerBlock (P:3111-3122) | strip for eager |
| EP all-to-all / Ulysses CP | identity at world size 1 |

## 6. Checkpoint

HF-style `model.safetensors.index.json` + 56 shards, 1371 keys (11 non-layer + 4x25 dense + 36x35 MoE), 228 GB bf16 total (K:126-153). Loader drops keys absent from the model then loads `strict=True`, so a `num_layers=k` truncation works with the stock loader (K:248-262). Default replaces `expert_bias` with `expert_bias_ema` (K:220-245).

Per-layer keys (prefix `block.layers.{i}.`, M = 3 in mm layers else 1):
`attention.{pre_norm.weight [3072M] F32, linear_g.weight [24M,3072], linear_qkv.weight [9216M,3072], linear_proj.weight [3072M,3072], q_norm.weight/k_norm.weight [128M] F32, sinks [1,24] F32}`;
`mhc_alpha_{pre,post,res}_{attn,mlp} [1]`, `mhc_bias_{pre,post}_{attn,mlp} [4]`, `mhc_bias_res_{attn,mlp} [4,4]`, `mhc_phi_fused_{attn,mlp} [12288,24]`, `mhc_norm.weight [12288M]` (all F32);
dense: `mlp.pre_norm.weight [9216]`, `mlp.up_gate_proj.weight [49152,3072]`, `mlp.down_proj.weight [9216,8192]`;
MoE: `mlp.pre_norm.weight [9216]`, `mlp.split_linear.weight / merge_linear.weight [3072,3072]`, `mlp.moe_mlp.gate [3072,256] F32`, `mlp.moe_mlp.W_gate / W_up [3072,256,1280]`, `mlp.moe_mlp.W_down [3072,1280,256]`, `mlp.moe_mlp.router.expert_bias / expert_bias_ema [3072] F32`, `mlp.shared_expert_fc1.weight [2560,3072] / fc2.weight [3072,1280]`, `mlp.modality_specific_shared_expert_fc1.weight [7680,3072] / fc2.weight [9216,1280]`.
Non-layer: `pre_adapter.{video,audio,text}_embedder.{weight,bias}`, `pre_adapter.rope.bands [16]`, `post_adapter.final_norm_{video,audio}.weight [12288]`, `post_adapter.final_linear_{video [48,12288], audio [64,12288]}`.

(head, expert) layout: dim 0 of the six `moe_mlp.*` tensors is Hm*E head-major. EP rank r reads rows `[r*rows_local, (r+1)*rows_local)`, `rows_local = ceil(Hm/ep)*E`, zero-padded past Hm*E (K:129-193). EP all-to-all is over MoE heads, not tokens (P:3277-3299). Single-rank eager needs no transform.

## 7. Reference capture

Clean boundaries: `pre_adapter` output, post-time-overwrite block input, `block` output. `TransformerLayer` is not compiled (only `TransformerBlock`), so a driver can loop `block.layers[i]` eagerly and record each output (un-permute before comparison). Router outputs: call `layer.mlp.moe_mlp._route(x_heads)` on captured `split_linear` output. `MAGI2_MHC_BACKEND=torch` and grad-enabled mode select eager MHC; `MAGI2_DETERMINISTIC=1` makes MoE scatter deterministic.

Blockers for running the reference: Hopper GPU plus `flash_attn_interface` (FA3), `magi_attn_extensions`, `magi_compiler`; full model 228 GB needs EP (shipped cp=8, ep=8); an 11-MoE-layer prefix is still multi-GPU (~3.1B params per MoE layer).

## 8. Unknowns

1. Sink formula lives in external `correct_out_lse_with_sink` (P:2167); the GPT-OSS-style form above is inferred.
2. GQA mapping for num_query_groups < Hq is untested by the shipped config.
3. No training loss/target, timestep sampling, weighting, optimizer, init (except MHC alpha 0.01), expert_bias update rule, or load-balance loss in the source.
4. Reference numerics: bf16 residual streams, bf16 h_* casts, bf16 MoE atomic accumulation; an fp32 eager model differs at ~1e-2 relative unless casts are mirrored.
5. Tiny-config constraints: dense FFN formula yields 0 for hidden < 48; RoPE needs head_dim % 8 == 0; moe hidden divisible by moe heads.
6. Zero text RoPE for Lt > 1 appears intentional but is unconfirmed.
7. `add_time_token` path is off in J; whether training used it is unknown.
8. Effect of `magi_compile` on hooks is unverified.
9. Non-stable modality argsort: compare captures in un-permuted order.
