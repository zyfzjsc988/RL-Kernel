# Zhenwu PPU task tracker

[Roadmap and acceptance rules](README.md) · Start with A01. A02, B01, B02 and C01 can then proceed independently.

| ID | Phase | Task | Depends on | Acceptance criteria | Status | Owner |
| --- | --- | --- | --- | --- | --- | --- |
| A01 | M0 | Pin native profiles | - | Record source SHAs, runtime, driver, Torch, Triton, seeds, checkpoint hashes and resolved configs. Explain every device-specific difference. | Proposed | — |
| A02 | M0 | Run native GRPO | A01 | Run both trainers on H20 and 810E for five steps each. Verify independent old log probabilities and nonempty valid scores every step. | Proposed | — |
| B01 | M1 | Export replay fixture | A01 | Round-trip tokens, response boundaries, masks, positions, sampling settings, weight version and scores losslessly before optimization. | Proposed | — |
| B02 | M1 | Build CPU comparator | A01 | Test padding, off-by-one shifts, empty masks, dtype mismatch, NaN and a known single-token perturbation. Locate its exact index. | Proposed | — |
| B03 | M1 | Bind SGLang and verl scoring | A02 B01 B02 | Compare forced incremental decode and teacher forcing. Check first and last response targets against preceding logits. Retain original sampled scores separately. | Proposed | — |
| B04 | M1 | Generate four-way report | B03 | Repeat each profile three times. Change batch size and order separately, restore sample IDs and report positional drift and tail errors. | Proposed | — |
| C01 | M2 | Detect Zhenwu PPU | A01 | Test CUDA-compatible PPU, NVIDIA, CPU and unknown devices. Ensure PPU never dispatches to SM90-only kernels. | Proposed | — |
| C02 | M2 | Register first verified backend | C01 B04 | Record implementation IDs and hit counts. Force an unsupported shape and verify diagnostic fallback reporting and strict rejection. | Proposed | — |
| D01 | M3 | Add 0.6B profile and layer probes | B04 | Keep 8B tests green. Save inputs at first drift and reproduce the operator against FP32. Record a passing regression if no drift occurs. | Proposed | — |
| D02 | M3 | Ablate one operator at a time | D01 C02 | Compare native, train-only, rollout-only and both replacements. Report error, memory and latency including neutral or negative results. | Proposed | — |
| D03 | M3 | Verify a Dense update | D02 | Freeze advantages, reference scores, optimizer and clipping. Compare loss, gradients and parameter deltas against frozen tolerances. Rescore synchronized weights. | Proposed | — |
| E01 | M4 | Validate MoE layout | D03 | Try eight devices with TP2 PP1 CP1 EP8 ETP1 and rollout TP2. Check groups, expert ownership and memory headroom before committing to the layout. | Proposed | — |
| E02 | M4 | Isolate router drift | E01 | Compare natural routing, fixed IDs, then fixed IDs plus weights. Report top-k set/order changes, boundary margins and per-expert outputs. | Proposed | — |
| E03 | M4 | Restore natural routing | E02 | Check uneven dispatch, empty experts, inverse mapping and combine on all ranks. Repeat D03 with natural routing including near ties. | Proposed | — |
| F01 | M5 | Run matched training | D03 Dense or E03 MoE | Run 100 steps per supported model, trainer, device and kernel mode. Screen one seed then repeat paired seeds. Disable tensor dumps for timing. | Proposed | — |
| F02 | M5 | Publish evidence and long-run decision | F01 | Report paired accuracy intervals, reward, valid tokens/s, peak memory and fallbacks. Record the decision for matched 1,740-step Dense runs. | Proposed | — |

## A02 · First run

Run from the [hardware plugin checkout](https://github.com/zyfzjsc988/verl-hardware-plugin/tree/feat/ppu-verl-091) with VERL_SOURCE, MODEL_DIR and DATA_DIR exported. Use fresh output directories and set HARDWARE to nvidia on H20 or ppu on 810E. This proposed command requires hardware validation.

```bash
set -euo pipefail
export HARDWARE="${HARDWARE:?set ppu or nvidia}"
export PPU_DEVICE=810E TRAIN_STEPS=5 EVAL_PROTOCOL=matched
for backend in fsdp megatron; do
  TRAIN_BACKEND="$backend" OUTPUT_DIR="$PWD/native-$HARDWARE-$backend-5" \
    bash scripts/accelerators/ppu/run_qwen3_0_6b_grpo.sh \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    algorithm.rollout_correction.bypass_mode=False
done
```

Archive resolved arguments and logs. Native probability differences are a sanity check. B03 supplies independent token-level log scores.

## F01 · Evaluation protocol

Use BF16 GSM8K GRPO. Keep thinking enabled and sample four responses per validation prompt at temperature 0.6, top-p 0.95 and top-k 20. Predeclare the allowed accuracy regression and performance budget. Bootstrap paired prompt-level mean@4 differences for a 95% interval per seed. Mark an interval crossing the decision boundary inconclusive.

## Evidence for each task

Attach the task ID, PR, source revisions, hardware topology, replay command, sanitized report, failure IDs and decision. Move from Proposed to In progress to Verified only with evidence. Document missing prerequisites for blocked profiles.
