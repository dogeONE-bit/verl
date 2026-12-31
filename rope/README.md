# Packed BF16 QK rotary embedding on a GRPO learner

The experiment uses a single NVIDIA RTX PRO 6000 Blackwell Server Edition.
The upstream base, software, seeds, attention adapter and measurement scope match
the [FSDP replay](../adamw/README.md). Both arms here keep the **upstream**
AdamW implementation. Only the rotary embedding change is applied.

Start at the root of a fresh clone of this benchmark branch with the contributor
fork as `origin`. Follow the environment block in the FSDP replay and install
pytest. The following commands use the same worker and verifier as the FSDP
replay. They compare the baseline with the RoPE commit applied to that baseline.

```bash
set -euo pipefail
base=95bf1ca38de7806a27c69efdf74e35532e8d7347
change=b77f57915f1203a72cf1d9da1ab20d5660240980
fork=$(git remote get-url origin)
git clone --no-checkout --depth 1 https://github.com/verl-project/verl.git baseline
git -C baseline fetch --no-tags --depth 1 origin "$base"
git -C baseline checkout --detach "$base"
git -C baseline fetch --no-tags --depth 2 "$fork" "$change"
git -C baseline worktree add --detach ../grpo-rope "$base"
git -C grpo-rope cherry-pick --no-commit "$change"
mkdir scratch logs
tools="$PWD/adamw/fsdp1_repeat"
candidate=(env PYTHONPATH="$PWD/grpo-rope:$tools")
"${candidate[@]}" python -B -m torch.distributed.run --standalone --nproc-per-node=1 \
  rope/probe.py 2>&1 | tee logs/dispatch.log
python -B "$tools/run_grpo.py" --base baseline --head grpo-rope --gpus 1 \
  --inner sdpa --math-check --scratch "$PWD/scratch" --isolate-cases \
  --models qwen3,llama --tokens 1024,4096 --warmup 4 --steps 12 --rounds 2 \
  2>&1 | tee logs/rope.log
python -B "$tools/verify_log.py" --source-dir "$PWD" logs/rope.log
"${candidate[@]}" python -B -m pytest -q grpo-rope/tests/models/test_tilelang_rope.py
```

The replay pins the exact commit tested on the GPU. A [test-only move](https://github.com/dogeONE-bit/verl/commit/0568cb28fc4994fd9ef5c2631c3671244394ae57)
puts the same six tests under the GPU unit workflow. On the PR branch run
`python -B -m pytest -q tests/workers/engine/test_tilelang_rope.py`.

## Timing

A is upstream and B uses the packed QK kernel. Wall time is the synchronized
mean per learner step across both orders. Event time is the median of the
24 CUDA event intervals per arm. The two order columns give the individual
reductions in mean wall time. Negative values indicate slower execution.
Tokens are the total across eight trajectories. Individual CUDA timings are
in [samples.csv](samples.csv), including the slow steps.

| Model | Tokens | A → B wall ms | Saved | AB | BA | A → B event ms | Both peaks GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 596M | 1024 | 244.39 → 233.47 | 4.47% | 6.44% | 2.36% | 230.41 → 219.04 | 13.39 |
| Qwen3 596M | 4096 | 267.76 → 260.77 | 2.61% | 7.04% | −2.01% | 252.27 → 238.21 | 13.39 |
| Scaled Llama 383M | 1024 | 133.05 → 130.36 | 2.02% | 1.94% | 2.08% | 133.33 → 130.52 | 8.63 |
| Scaled Llama 383M | 4096 | 142.44 → 137.73 | 3.30% | 3.99% | 2.61% | 141.81 → 137.03 | 8.63 |

The Qwen3 4096-token wall-time result changed direction between orders. The
timings are descriptive of these runs, with no claim about rollout throughput,
distributed scaling, other hardware or statistical significance.

## Validation

The separate two-layer GRPO probe ran Qwen3 and Llama under native and math
SDPA. Each run observed six fused forward calls and two backward calls, including
checkpoint recomputation. Both rotation outputs and both adjoints matched the
eager expressions exactly. All six pytest cases passed on the test host.
Four checked forward and backward on CUDA, and two checked per-model dispatch on CPU.

For the full-model untimed first update, pre-step clipped gradients had a
maximum absolute difference below 3.68e-7 and relative L2 error below 3.71e-7 on
Qwen3 at 4096 tokens. The other three gradient comparisons were bitwise exact.
The remaining first-step checks including updated weights matched exactly.
The timed trajectories used native SDPA. Absolute loss differences were zero,
maximum old-policy entropy difference was 9.54e-6 and maximum relative
gradient-norm difference was 0.205% or less.

OpenAI Codex assisted with implementation, testing and documentation.
