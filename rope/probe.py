"""Validate real GRPO learner RoPE dispatch and eager equality outside timing."""

import gc
import json
import os
from collections import Counter
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_grpo as bench
import torch
import torch.distributed as dist
import worker as w
from torch.nn.attention import SDPBackend, sdpa_kernel

from verl.workers.engine.fsdp.models import rope

root = Path(__file__).resolve().parent.parent
real = rope._rotate


def check(case):
    engine = w.make_engine(case)
    actor = w.FSDPActorConfig(
        rollout_n=w.options.answers,
        use_fused_kernels=True,
        fsdp_config=engine.engine_config,
        optim=engine.optimizer_config,
    )
    loss = partial(w.ppo_loss, config=actor)
    fixture = w.replay(case, 0)
    w.layout = w.make_layout(fixture[0])
    for mode in ("math", "native"):
        counts = Counter()

        def observe(q, k, cos, sin, backward, counts=counts):
            result = real(q, k, cos, sin, backward)
            counts["backward" if backward else "forward"] += 1
            assert q.shape == (1, case["heads"], case["tokens"], case["dim"])
            assert k.shape == (1, case["kv"], case["tokens"], case["dim"])
            for x, y in zip((q, k), result, strict=True):
                if backward:
                    a, b = (x * sin[:, None]).chunk(2, dim=-1)
                    expected = x * cos[:, None] + torch.cat((b, -a), dim=-1)
                else:
                    a, b = x.chunk(2, dim=-1)
                    expected = x * cos[:, None] + torch.cat((-b, a), dim=-1) * sin[:, None]
                torch.testing.assert_close(y, expected, atol=0, rtol=0)
            return result

        with (
            sdpa_kernel(SDPBackend.MATH) if mode == "math" else w.contextlib.nullcontext(),
            patch.object(rope, "_rotate", observe),
            w.instrument(engine) as lce,
        ):
            stats = w.learner_step(engine, actor, loss, fixture, verify=True)
        assert counts == {"forward": 3 * case["layers"], "backward": case["layers"]}, counts
        assert stats["grad_norm"] > 0 and stats["old_entropy"] > 0
        assert [x["phase"] for x in lce] == ["old", "actor"]
        print(
            "ROPE "
            + json.dumps(
                {
                    "event": "exact",
                    "case": case,
                    "sdpa": mode,
                    "calls": counts,
                    "max_abs": 0,
                    "lce": lce,
                    "loss": stats["loss"],
                    "grad_norm": stats["grad_norm"],
                    "kernel_cache": rope._kernel.cache_info()._asdict(),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    assert __debug__ and torch.cuda.is_available()
    assert Path(rope.__file__).resolve().is_relative_to(root / "grpo-rope")
    assert os.environ["WORLD_SIZE"] == "1"
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    w.device, w.dtype = torch.device("cuda", 0), torch.bfloat16
    w.rank, w.world = 0, 1
    bench.args = w.options = SimpleNamespace(
        groups=2,
        answers=4,
        seed=7331,
        prompt_ratio=1 / 3,
        cpu_smoke=False,
        models="qwen3,llama",
        tokens="1024",
        uneven=False,
        min_free_gib=9,
    )
    w.inner = "sdpa"
    w.kernel_backend = w.resolve_fused_kernel_backend("auto")
    assert w.kernel_backend == "tilelang"
    dist.init_process_group("nccl")
    try:
        print("ROPE " + json.dumps({"event": "hardware", "devices": w.hardware()}), flush=True)
        w.mesh = dist.init_device_mesh("cuda", (1,), mesh_dim_names=("fsdp",))
        w.AttentionInterface.register("sp1_packed_sdpa", w.packed_sdpa)
        for case in bench.create_cases():
            check(dict(case, layers=2))
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        dist.destroy_process_group()
