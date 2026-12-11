# Beyond Zooming: RL pilot

RL fine-tuning pilot for [beyond-zooming](https://github.com/jorgetyrakowski/beyond-zooming) (MAI final project,
team 11), point 4 of its plan: can GRPO teach DeepEyes-7B *when* to call a restoration tool? This repository holds
the code and the reports; data, checkpoints and per-question results are not included.

Status: finished 2026-12-09. Both arms (A: with the restore tool, C1: zoom only) were trained for 50 steps and
evaluated at steps 25 and 50 on the 1000-question MME-RealWorld OCR set, clean and motion blur 2.

Reports (4 pages, with the comparison to the zero-shot decision of Experiment B):
[English](docs/rl_pilot_report.pdf) · [繁體中文](docs/rl_pilot_report_zh.pdf)

## Result in short

- **A learns to use the restore tool; C1 barely moves.** On motion-blurred images A50 reaches 73.2 against 61.3 for
  the untrained model with the same prompt (+11.9, p = 4e-20) and 62.1 for C1-50 (+11.1, p = 3e-15).
  Training alone (C1) gives +2.6; the tool alone without training gives +1.8; together +13.7 over the zoom-only
  baseline (59.5).
- **The model does not read blur better.** A50 given only the zoom tool scores 60.9 on blurred images.
- **It does not beat the fixed pipeline.** Deblurring every blurred image before the model sees it (no training,
  experiment O2 of beyond-zooming, rerun in our environment) scores 78.3, 5.1 above A50 (p = 0.0002). That pipeline knows which images are blurred;
  a real one would need a detector (not measured here).
- **"Restore only when needed" is not learned.** A25 restores 14% of clean images and 81% of blurred ones, and is
  level with C1 on clean images. By step 50 A restores every clean image too (98% zoom, then restore) and loses
  1.5 on clean images against C1-50 (p = 0.044). The reward is indifferent to a restore call, so nothing pushes it
  back down.
- About half of A's gain is the model adapting to the new tool's output format (see "What RL changed").

## Design

| | |
|---|---|
| Start point | DeepEyes-7B (continued training, not Qwen2.5-VL from scratch) |
| Data | 600 train / 100 val MME-RealWorld "OCR with Complex Context" questions, 120 / 20 per category. Only images that no question of the 1000-question eval set uses; train and val share no image; input images ≤ 4 MP |
| Degradation | half motion blur severity 2 (the repo's `degrade.py`), half clean, alternating within each category |
| Tool (variant A) | `image_restore_tool`, no arguments: the whole image is replaced by its Restormer-deblurred version (`deblur_motion`, the released `motion_deblurring.pth`, not retrained; precomputed). The observation is the restored full image; later zooms crop it |
| Control (C1) | same questions, images and settings, zoom tool only |
| Reward | `0.8·correct − 0.2·format_error + 1.2·(correct ∧ zoomed)`: DeepEyes' form, but only zoom calls count as tool use, so a restore call earns nothing by itself. Correctness = the eval's `extract_choice` on the final `<answer>` |
| Training | GRPO, 24 questions × 8 rollouts per step, lr 1e-6, no KL, max 5 turns, 2 epochs = 50 steps, 3 × NVIDIA L20X (140 GB), one seed per arm. A took 5.9 h (2026-12-08 15:16–21:08), C1 3.6 h (12-08 22:12 – 12-09 01:46) |
| Evaluation | beyond-zooming's `run.py` with `patches/beyond-zooming.patch`, vLLM 0.34, `--max-model-len 65536` for every model (the restore tool adds a second full image, which overflows 32k). Paired exact McNemar tests on the same 1000 questions |

Training and evaluation agree by construction: the prompt text is the eval prompt (`bz_rl/prompts_rl.py` builds it from
beyond-zooming's `src/prompts.py`), and the tool env (`DeepEyes/verl/workers/agent/envs/mm_process_engine/bz_toolbox.py`) maps boxes and
crops exactly like beyond-zooming's `src/agent.py` (checked byte for byte on sample images).

## Results

### 1000-question OCR eval

Accuracy (%), restore-call rate in brackets. Δ = against the untrained model with the same prompt (paired McNemar).

| Model | Prompt | Clean | Δ clean | Motion blur 2 | Δ blur |
|---|---|---|---|---|---|
| untrained | zoom | 88.8 | | 59.5 | |
| untrained | zoom + restore | 87.5 (21%) | | 61.3 (88%) | |
| C1 step 25 | zoom | 89.5 | +0.7 (p 0.28) | 61.0 | +1.5 (p 0.16) |
| C1 step 50 | zoom | 89.6 | +0.8 (p 0.22) | 62.1 | +2.6 (p 0.015) |
| A step 25 | zoom + restore | 89.8 (14%) | +2.3 (p 0.001) | 69.1 (81%) | +7.8 (p 9e-10) |
| A step 50 | zoom + restore | 88.1 (100%) | +0.6 (p 0.54) | 73.2 (100%) | +11.9 (p 4e-20) |
| A step 50 | zoom | 89.7 | +0.9 (p 0.25) | 60.9 | +1.4 (p 0.27) |
| no training, whole image deblurred first (O2, our rerun) | zoom | — | | 78.3 | |

The untrained zoom-prompt numbers are within 0.1 of the original repo's (88.7 / 59.5).

| Pair | Clean | Motion blur 2 |
|---|---|---|
| A50 vs C1-50 | −1.5 (+17/−32, p 0.044) | +11.1 (+158/−47, p 3e-15) |
| A25 vs C1-50 | +0.2 (+20/−18, p 0.87) | +7.0 (+124/−54, p 2e-7) |
| A50 vs A25 | −1.7 (+14/−31, p 0.016) | +4.1 (+67/−26, p 3e-5) |
| A50 vs whole image deblurred first | — | −5.1 (+65/−116, p 0.0002) |

### Validation during training (100 questions: 50 clean, 50 blurred)

| Step | 0 | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|
| A clean acc | 88 | 86 | 88 | 88 | 86 | 82 |
| A clean restore rate | 74% | 54% | 62% | 100% | 100% | 100% |
| A blurred acc | 66 | 70 | 72 | 74 | 80 | 78 |
| A blurred format errors | 8% | 4% | 0% | 0% | 0% | 0% |
| C1 clean acc | 88 | 88 | 88 | 90 | 88 | 88 |
| C1 blurred acc | 60 | 62 | 68 | 70 | 70 | 68 |

50 questions per cell: steps apart by less than ~10 points are within noise. Per-step training curves are in
`logs/pilot_{A,C1}/reward.jsonl` (written during training) and in the report.

### Against the success criteria set before training

1. Training is stable: **met.** No collapse; format errors on blurred images went from 8% to 0 by about step 12.
2. Restore calls rise on blurred images and stay rare on clean ones: **met at step 25, not at step 50.**
3. Blurred accuracy moves from 59.5 toward the whole-image ceiling (~78) without a clear loss on clean images:
   **partly.** 73.2 at step 50, 5.1 short of the ceiling; clean −1.5 against C1 at step 50, level at step 25.
   C1 shows the gain comes from the tool, not from training on blurred images.

## What RL changed (`python3 scripts/analyze_gain.py`)

The restorer is frozen and its outputs are cached, so A sees exactly the same restored pixels as the untrained model.
What changed is how the model works with them. Splitting the 1000 blurred questions by what the untrained model did
(restore prompt), and counting A50's net gain in each group:

| Untrained model on this question | n | Untrained acc | A50 acc | Net questions |
|---|---|---|---|---|
| restored, then broke the next tool call (no answer) | 95 | 8.4 | 70.5 | +59 |
| restored, then zoomed | 450 | 64.2 | 72.2 | +36 |
| restored, answered without zooming | 331 | 69.5 | 75.5 | +20 |
| zoomed only | 123 | 69.1 | 72.4 | +4 |

1. **Output format for the new tool (about 6 of the 11.9 points).** DeepEyes was trained with the zoom tool only and
   never saw a tool return a whole image. After the restore result, 95 times it wrote its next call starting with
   `<|im_start|>` instead of `<tool_call>`; the call cannot be parsed and the question ends unanswered. These
   rollouts score lowest, and they disappear early in training.
2. **Always zoom after restoring (about 2 points).** The untrained model answered from the restored full image
   without zooming on 33.1% of questions; the zoom bonus in the reward makes A50 zoom on every question.
3. **Better use of the same restored crop (about 4 points).** On 313 questions both models restored, then zoomed at
   the same place (boxes covering ≥ 50% of each other): 65.5 → 73.5. Zoom placement itself did not improve (first
   zoom at the place the model zooms on the clean image: 59.6% untrained, 60.7% A50). A50's answers agree more often
   with the fixed pipeline's (78.3% vs 73.5%) and less often with the blurred-only answers (64.9% vs 67.1%): a hint,
   not checked against the reasoning text, that the untrained model sometimes keeps its first guess from the blurred
   image. Part of this may be familiarity with the benchmark; C1's +2.6 bounds that.

What did not change: reading blurred images (A50, zoom only: 60.9) and zoom placement. The fixed pipeline zooms at
the clean-image place 68.3% of the time against 60.7% for A50, and is more accurate when it does (82.9 vs 77.1);
that is where the remaining 5.1 points sit. Why the same restored image is used less well when it arrives as a tool
result (the blurred original stays in the context, for example) is not tested.

## Limits

- Train and test come from the same benchmark, and the tool's restorer matches the one degradation used:
  optimistic. No out-of-distribution test (V\*, HR-Bench, other severities or degradations).
- One degradation: the model decides *whether* to restore, never *which* restorer or *where*.
- One seed per arm; RL run-to-run variance is unknown.
- The fixed pipeline is an oracle on which images are blurred.

## Layout

| Path | What |
|---|---|
| `scripts/setup.sh` | clones beyond-zooming @060cf90 and DeepEyes @11d20c6 into `third_party/` and applies the two patches |
| `patches/beyond-zooming.patch` | evaluation side: the `prompt_global` policy (`src/agent.py`), `RESTORE_TOOL_GLOBAL` (`src/prompts.py`), per-model temp dirs (`run.py`) |
| `patches/deepeyes.patch` | training side: `bz_toolbox.py` (tool envs), `reward_score/bz_ocr.py` (reward), three registration lines (env, reward dispatch, `restore_path` passed into `origin_multi_modal_data`) |
| `scripts/env.sh` | paths and environments used by every script; all of them can be overridden (`BZ_UPSTREAM`, `BZ_DEEPEYES`, `BZ_DATA`, `BZ_CKPT`, `BZ_TRAIN_ENV`, `BZ_EVAL_ENV`, `HF_HOME`, `DEEPEYES_MODEL`) |
| `scripts/setup_train_env.sh` | training env (vllm 0.8.2, torch 2.6, the patched DeepEyes installed editable) |
| `scripts/build_pilot_data.py` | `select` → manifest, `images --shard i/n` → degraded and deblurred PNGs, `parquet` → `train_{A,C1}`, `val_{A,C1}` |
| `scripts/train_pilot.sh A\|C1` | training (`SMOKE=1` = 2 steps, `VAL_ONLY=1` = step-0 validation only, `GPUS` = the 3 GPUs to use) |
| `scripts/merge_ckpt.sh <ckpt>/global_step_N` | FSDP shards → HuggingFace weights in `actor/huggingface` (this verl saves no weights there); config files copied from the base model |
| `scripts/serve_eval.sh`, `scripts/eval_pilot.sh`, `scripts/eval_pilot_split.sh` | serve a model (64k context) and run the 1000-question eval, clean and motion blur 2 (split = one server per condition) |
| `scripts/compare_eval.py` | accuracy, tool rates and paired McNemar against the untrained model for every eval file |
| `scripts/analyze_gain.py` | the breakdown in "What RL changed" |
| `bz_rl/prompts_rl.py` | training prompts, built from the eval prompts |
| `docs/` | the reports |

## Reproduce

```bash
bash scripts/setup.sh
# beyond-zooming (third_party/beyond-zooming): create its eval env (vllm 0.34) as envs/eval,
# download MME-RealWorld and the restorer weights, as described in its README
bash scripts/setup_train_env.sh                       # envs/deepeyes-rl
huggingface-cli download ChenShawn/DeepEyes-7B
PY=envs/eval/bin/python

# data: 600 train / 100 val questions, degraded and deblurred images, parquets in data/pilot
$PY scripts/build_pilot_data.py select
RESTORE_DEVICE=cuda $PY scripts/build_pilot_data.py images
$PY scripts/build_pilot_data.py parquet

# train both arms on 3 GPUs, then merge the saved steps
GPUS=0,1,2 bash scripts/train_pilot.sh A
GPUS=0,1,2 bash scripts/train_pilot.sh C1
for s in pilot_A/global_step_25 pilot_A/global_step_50 pilot_C1/global_step_25 pilot_C1/global_step_50; do
  bash scripts/merge_ckpt.sh ckpt/$s
done

# evaluate one model: serve it, then run both conditions (A with "restore", the base model and C1 with "zoom")
bash scripts/serve_eval.sh ckpt/pilot_A/global_step_50/actor/huggingface deepeyes-A50 0 18901 &
bash scripts/eval_pilot.sh 18901 restore

# compare and analyse (results in third_party/beyond-zooming/results/rl_eval)
python3 scripts/compare_eval.py
python3 scripts/analyze_gain.py
```

The base model is evaluated the same way (served as `deepeyes-base`, both prompts). `analyze_gain.py` compares with
the forced whole-image restoration run committed in beyond-zooming (78.0); the numbers above use our rerun (78.3),
which `BZ_FORCED=<file>` selects.
