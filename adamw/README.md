# FSDP AdamW on a GRPO learner step

This replay isolates the effect of selecting fused AdamW for the default CUDA
FP32 update in verl. Both arms use the same seeded synthetic trajectories,
randomly initialized models, BF16 mixed precision, activation checkpointing,
TileLang linear cross entropy and packed causal SDPA. No pretrained weights,
datasets or running services are required.

A step includes old-policy log probabilities and entropy, grouped GRPO
advantages, the actor forward and loss, backward, gradient clipping and one
optimizer update. Generation, reward computation, weight transfer to a
serving engine, startup, parity checks and warmup are outside the timer.

## Prepare the checkouts

Start in the directory containing this README in a clone of the benchmark
branch. The fork used as `origin` must contain the change commit. Run the
blocks below in the same Bash shell with fresh checkout and log directories.
The change was developed on another revision. Applying that one commit to
the measured upstream base reproduces the two source trees.

```bash
set -euo pipefail
base=95bf1ca38de7806a27c69efdf74e35532e8d7347
change=bca8bdfc0530032db982b3657876ebdb947da63c
fork=$(git remote get-url origin)
git clone --no-checkout --depth 1 https://github.com/verl-project/verl.git baseline
git -C baseline fetch --no-tags --depth 1 origin "$base"
git -C baseline checkout --detach "$base"
git -C baseline fetch --no-tags --depth 2 "$fork" "$change"
git -C baseline worktree add --detach ../grpo-default-actor "$base"
git -C grpo-default-actor cherry-pick --no-commit "$change"
git -C grpo-default-actor diff --cached --stat
mkdir scratch logs
```

The controller hashes every Python file under `verl/`. Only
`verl/workers/engine/fsdp/transformer_impl.py` changes in that manifest.
The expected SHA-256 digests in the first `SP1` record are

| Tree | Manifest SHA-256 |
| --- | --- |
| baseline | `ff4a350ffcf523934918a4d2d16df86bf99d4417c44ffab735cbf2b5dca55106` |
| grpo-default-actor | `275641451f2437f3836417268935b3d3e6049183dbdd256b677462758f5160bf` |

## Environment

The reference run used Linux x86-64, Python 3.12.3, PyTorch 2.12.1+cu130,
CUDA 13.0, NCCL 2.29.7 and one RTX PRO 6000 Blackwell Server Edition (SM120). FSDP1 uses `NO_SHARD`
with one rank. These measurements cover a single GPU. Use a dedicated
BF16-capable CUDA device with a working toolkit, `nvcc`, a C++ compiler,
NCCL and `nvidia-smi`. TileLang must resolve as the automatic fused backend.
Allow at least 10 GiB of free scratch space in addition to the environment
and compiler cache. The controller checks for 18 GiB free device memory,
or 44 GiB for the long-input run. Those checks are lower bounds.

Use an isolated environment. The following command pins the principal
packages used by the replay. The controller adds the selected checkout to
each worker's import path. Leave Python assertions enabled.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --torch-backend cu130 \
  torch==2.12.1 tilelang==0.1.16 apache-tvm-ffi==0.1.12 torch-c-dlpack-ext==0.1.5 \
  transformers==5.24.1 tokenizers==0.23.3 tensordict==0.14.3 numpy==2.6.0 \
  accelerate==1.16.0 peft==0.22.0 datasets==5.2.0 ray==2.61.0 \
  omegaconf==2.3.1 einops==0.8.2 codetiming==1.4.0 pillow==13.0.0 \
  psutil==7.2.2 pydantic==2.14.4
unset PYTHONPATH PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 RAY_USAGE_STATS_ENABLED=0
export TOKENIZERS_PARALLELISM=false TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
nvcc --version
python -B -c 'import torch, tilelang, transformers, tensordict
assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
print(torch.__version__, tilelang.__version__, transformers.__version__, tensordict.__version__)'
```

## Reproduce the measured cases

Each rank gets two groups of four completions. Token counts include prompts
and responses across all eight sequences in one packed microbatch. Uneven
cases use one fewer token than the specified budget. The main run launches
fresh workers for every model and length. The uneven run reuses the workers
within each arm, so compare its peaks within the same case order.

```bash
learner=(python -B fsdp1_repeat/run_grpo.py
  --base baseline --head grpo-default-actor --expect-fused-adamw
  --gpus 1 --inner sdpa --math-check --scratch "$PWD/scratch"
  --warmup 4 --steps 12 --rounds 2)

"${learner[@]}" --min-free-gib 18 --isolate-cases \
  --models qwen3,llama --tokens 1024,4096 2>&1 | tee logs/adamw.log

"${learner[@]}" --min-free-gib 18 --uneven \
  --models llama-mha,qwen3-small --tokens 256,2048 2>&1 | tee logs/edgeAdamW.log

python -B fsdp1_repeat/verify_log.py --source-dir "$PWD" \
  logs/adamw.log logs/edgeAdamW.log
```

Each pair runs baseline first in round one and candidate first in round two.
The untimed parity step alone forces math SDPA. Warmup and measured steps use
native SDPA dispatch. After warmup the worker restores initial weights and
resets AdamW moments and step counters. Each arm contributes 24 timed steps.
The baseline must call the foreach update and the candidate must call fused
AdamW. Both must use the same TileLang head shapes.

### Observed learner results

Wall time is the mean of the two synchronized per-round step times. The
reduction is `100 × (1 − candidate / baseline)`. The paired range shows
the two individual reductions. Peak memory is the maximum allocated across
rounds in GiB. Numbers are descriptive measurements from this setup.

| Model | Actual tokens | Baseline ms | Candidate ms | Time saved | Paired range | Baseline GiB | Candidate GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3, 596M | 1024 | 254.89 | 228.99 | 10.16% | 8.91–11.38% | 13.388 | 11.512 |
| Qwen3, 596M | 4096 | 265.77 | 242.82 | 8.64% | 5.89–11.26% | 13.388 | 11.591 |
| Llama, 383M | 1024 | 133.51 | 117.00 | 12.37% | 10.35–14.35% | 8.630 | 7.507 |
| Llama, 383M | 4096 | 140.71 | 132.19 | 6.05% | 4.90–7.22% | 8.630 | 7.602 |
| Llama MHA, 149M | 255 | 69.05 | 62.31 | 9.75% | 9.60–9.90% | 3.391 | 2.994 |
| Llama MHA, 149M | 2047 | 69.53 | 62.75 | 9.76% | 8.59–10.91% | 4.500 | 4.147 |
| Qwen3 small, 250M | 255 | 80.89 | 71.35 | 11.79% | 10.20–13.35% | 7.872 | 7.268 |
| Qwen3 small, 250M | 2047 | 84.98 | 75.40 | 11.28% | 10.44–12.10% | 9.735 | 9.178 |

Across these eight cases the clipped gradient hashes matched before the
untimed optimizer update in both rounds. The maximum absolute difference in
the first pair's updated weights was 3.73e-9. Across the measured trajectories
the largest absolute loss and old-policy entropy differences were 0 and
1.53e-5. The largest relative gradient-norm difference was 0.1714%.
Both 4096-token cases showed smaller percentage gains than their 1024-token
counterparts. Results can vary with model size, token count and device.

## Optimizer and checkpoint checks

These separate linear-model probes exercise both FSDP versions and restore
each optimizer state into an optimizer constructed with the other dispatch
setting. Both passed eight steps and exact next-update checks after restore.
The largest absolute parameter difference between update paths was 1.02e-8.

```bash
probe=(env PYTHONPATH="$PWD/grpo-default-actor" python -B -m torch.distributed.run
  --standalone --nproc-per-node=1)
"${probe[@]}" default_actor_evidence/probe_adamw.py \
  --strategies fsdp --steps 8 --width 2048 2>&1 | tee logs/optim.log
"${probe[@]}" default_actor_evidence/probe_adamw.py \
  --strategies fsdp2 --steps 8 --width 2048 2>&1 | tee logs/optim2.log
```

## Additional diagnostics

At 16,384 packed tokens, the two rounds reduced step time by 3.48% and 1.42%
on Qwen3 (817.39 to 797.31 ms on average) and 5.49% and 2.52% on the scaled
Llama (357.13 to 342.80 ms). First-step clipped gradients matched and the
largest absolute weight difference was 7.45e-9. The table above excludes
these cases. The long-input replay uses 16384 total tokens per rank
and shares a worker across the two models within an arm. The untimed
`sameGrad` control first repeats a fixed backward pass without updating any
weights. It then feeds identical clipped gradient buffers to the two optimizers
for four updates and compares parameters and moments. It loads the pinned
worker in `fsdp1_evidence/` to reproduce its fixture.

```bash
"${probe[@]}" adamw-isolated/probe.py 2>&1 | tee logs/sameGrad.log
"${learner[@]}" --min-free-gib 44 --models qwen3,llama \
  --tokens 16384 2>&1 | tee logs/longAdamW.log
python -B fsdp1_repeat/verify_log.py --source-dir "$PWD" logs/longAdamW.log
```

On the same Blackwell GPU, the fixed-parameter control measured up to 1.01%
relative L2 drift in clipped gradients with native SDPA and zero with math SDPA.
Across four updates with identical gradients, the largest absolute differences
were 5.96e-8 for parameters, 1.75e-10 for first moments and 8.60e-13 for second
moments. An earlier, separate H20 run failed the native-attention gradient
comparison on Llama at 4096 tokens (0.693% relative L2, gate 0.5%). It stopped
before the reverse order and supplies no speed claim. The Blackwell control
cannot establish the cause of that failure.

These scripts and the implementation were developed with OpenAI Codex.
Keep the complete local logs for verification. They include host paths and
device metadata, so review them before sharing. The verifier checks script
and source digests, launch order, worker and device consistency, numerical
thresholds and timing arithmetic. It relies on logged summaries for tensors
removed from scratch. Exit 0 indicates a complete passing replay, 1 indicates
incomplete or inconsistent evidence and 3 marks a numerical threshold failure.
Only report measurements from complete passing runs.

[Per-step event times, trajectory diagnostics and per-round measurements](samples.csv)
include the short, uneven and long inputs. Peak allocations and synchronized
mean wall times are per round and repeated for each of its 12 steps.
