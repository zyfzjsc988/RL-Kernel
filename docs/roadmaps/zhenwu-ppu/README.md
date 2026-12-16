# [RFC][Zhenwu PPU][Qwen3] Native baselines, WS1/WS2 consistency and verl integration

**Status** Proposed · **Updated** 2026-12-16 · **Scope** Fork planning document  
**References** [Umbrella #915](https://github.com/RL-Align/RL-Kernel/issues/915) · [Hardware tracker #918](https://github.com/RL-Align/RL-Kernel/issues/918) · [Model RFC #923](https://github.com/RL-Align/RL-Kernel/issues/923)  
**Execution** [Task tracker and first run](tasks.md)

## 1. Motivation and scope

Can Zhenwu PPU 810E reproduce the selected-token scores used by verl before each optimizer update? Measure the native gap first. Then isolate the earliest divergent operation and evaluate the cost of enforcing consistent arithmetic. NVIDIA H20 provides an independent comparison profile.

A uses native verl 0.9.1 and SGLang 0.5.12. B keeps the same stack and binds validated RL-Kernel implementations on both sides. Record partial coverage as diagnostic. No hardware results are claimed here.

## 2. Checkpoint fingerprint

| Checkpoint | Training | First rollout profile | Required identity checks |
| --- | --- | --- | --- |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | FSDP, then Megatron | TP1 | Embedding/head tying, Q/K normalization, head dimensions |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) | Megatron | TP2 | Expert count, top-k, normalization and expert shard map |

Pin revision, config, weight shard hashes, tokenizer and chat template before scoring. Add independent profiles. Preserve the [8B fingerprint](../../../rl_engine/models/qwen3/spec.py). The [0.6B smoke fixture](../../../configs/experiments/cross_config/cross_config_s1_distributed_smoke.json) uses vLLM and score-only FSDP. Reuse its input conventions and validate SGLang separately.

## 3. Architecture and consistency boundaries

- **WS1** Compare embedding, RMSNorm, QKV, Q/K norm, RoPE, attention, output projection, SwiGLU, LM head and selected-token log-softmax. For MoE capture router scores, expert IDs, weights and grouped GEMM. Replay the first divergence with identical operands.
- **WS2** Verify TP partition and reduction order, vocabulary-parallel scoring, EP dispatch, inverse permutation and combine. Compare every participating rank with an ordered reference. Include uneven token counts and empty experts.
- **Integration** Capture actual rollout scores, forced KV-cache decode, actor recompute and the training forward before the first update. Verify weight synchronization again after the update.

## 4. Numerical contract

For each valid response token compare log p(actor) − log p(rollout) at the same prefix and weight version. Use temperature 1 without truncation or penalties for isolation. Align raw versus processed scores explicitly. Report token count, mean absolute delta, p99, max, first mismatch and fraction of exp(delta) outside the configured clip bounds.

Strict within-profile acceptance requires zero selected-token bit mismatches at the original common dtype, zero unexpected fallbacks and complete coverage of the declared paths. Reject empty masks, missing scores, non-finite values and stale weights. Keep cross-device tolerances separate. Freeze them on disjoint calibration data using repeated H20 runs and higher-precision references before evaluating held-out fixtures.

## 5. Acceptance matrix and claim order

| Phase | Work | Evidence required to advance |
| --- | --- | --- |
| M0 | A01–A02 · Native | Four 5-step runs with independent recompute |
| M1 | B01–B04 · Replay | Two within-device and two cross-device comparisons per trainer |
| M2 | C01–C02 · Platform | Verified backend selection and negative fallback tests |
| M3 | D01–D03 · Dense | Operator ablation, gradients, one update and rescore |
| M4 | E01–E03 · MoE | Routing attribution and full natural-routing verification |
| M5 | F01–F02 · GRPO | Matched 100-step runs with accuracy and runtime evidence |

Run Dense convergence after D03 independently of MoE. For each model and trainer compare native and integrated runs on each device. Mark unsupported cells explicitly. Extend 0.6B to 1,740 steps only after reviewing the matched 100-step evidence.

## 6. How to contribute

Claim one [task](tasks.md) and link its PR and evidence. Update the matrix when a profile passes. Keep fixture payloads and private environment details outside the repository.
