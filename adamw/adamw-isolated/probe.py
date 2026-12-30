"""Single-rank FSDP1 GRPO diagnostics. No timing and no model download.

From the directory containing grpo-default-actor and fsdp1_evidence:
PYTHONPATH="$PWD/grpo-default-actor:$PWD/grpo-deps/site-packages" \
  torchrun --standalone --nproc-per-node=1 adamw-isolated/probe.py

The CPU dry run (--cpu-check) uses a tiny model, forces native fused CPU AdamW
for the second optimizer, and never runs TileLang. It is only a wiring check.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.nn.attention import SDPBackend, sdpa_kernel
from verl.workers.config.optimizer import build_optimizer

WORKER_SHA = "ab1c77a376b42df5075789d4b5b02613ce1d839ad96ca20ba84dd498236fdd7b"
PATCH_SHA = "8ff6ffd65107fc6ca5cb06eab69990f45dcd43c41ed79c5b807621a20c56a2fa"
REPLAY_SHA = "33059c3ddd9c81b428995a978d38c4ebece675f6a1edd99535a207bd0ebbedc2"


def emit(event, **data):
    print(
        "ISOLATED", json.dumps(dict(event=event, **data), allow_nan=False), flush=True
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(args):
    spec = importlib.util.spec_from_file_location("h20_worker", args.worker)
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    assert sha(args.worker) == WORKER_SHA
    assert sha(w.impl.__file__) == PATCH_SHA
    w.options = SimpleNamespace(
        seed=7331, answers=4, cpu_smoke=args.cpu_check, min_free_gib=18
    )
    w.rank, w.world = dist.get_rank(), dist.get_world_size()
    assert w.world == 1 and w.rank == 0
    w.device = torch.device("cpu" if args.cpu_check else "cuda:0")
    w.inner, w.dtype = "sdpa", torch.float32 if args.cpu_check else torch.bfloat16
    w.kernel_backend = (
        "disabled" if args.cpu_check else w.resolve_fused_kernel_backend("auto")
    )
    assert args.cpu_check or w.kernel_backend == "tilelang"
    w.mesh = dist.init_device_mesh(w.device.type, (1,), mesh_dim_names=("fsdp",))
    w.AttentionInterface.register("sp1_packed_sdpa", w.packed_sdpa)
    emit(
        "environment",
        cpu_check=args.cpu_check,
        torch=torch.__version__,
        device=w.hardware(),
        worker_sha=WORKER_SHA,
        patch_sha=PATCH_SHA,
        probe_sha=sha(__file__),
        backend=w.kernel_backend,
    )
    return w


@torch.no_grad()
def distances(left, right):
    # Compare in bounded chunks, including the complete tied embedding matrix.
    rows = []
    for x, y in zip(left, right, strict=True):
        for a, b in zip(
            x.reshape(-1).split(2**22), y.reshape(-1).split(2**22), strict=True
        ):
            delta = a.float() - b.float()
            rows.append(
                torch.stack((delta.abs().max(), delta.norm(), a.float().norm()))
            )
    all_rows = torch.stack(rows).double()
    max_abs = all_rows[:, 0].max().item()
    rel_l2 = (all_rows[:, 1].norm() / all_rows[:, 2].norm().clamp_min(1e-30)).item()
    return {"max_abs": max_abs, "rel_l2": rel_l2}


def diagnose(args, w):
    case = {
        "arch": "llama",
        "hidden": 1024,
        "dim": 64,
        "intermediate": 4096,
        "heads": 16,
        "kv": 8,
        "layers": 16,
        "vocab": 128256,
        "tie": True,
        "tokens": 4096,
        "groups": 2,
        "ratio": 1 / 3,
        "uniform": True,
    }
    if args.cpu_check:
        case.update(
            hidden=64,
            dim=16,
            intermediate=192,
            heads=4,
            kv=4,
            layers=2,
            vocab=256,
            tokens=128,
        )
    engine = w.make_engine(case)
    actor = w.FSDPActorConfig(
        rollout_n=4,
        use_fused_kernels=not args.cpu_check,
        fsdp_config=engine.engine_config,
        optim=engine.optimizer_config,
    )
    loss = partial(w.ppo_loss, config=actor)
    params = list(engine.module.parameters())
    # The builder call matches the upstream 95bf1ca version of _build_optimizer.
    base = build_optimizer(params, engine.optimizer_config)
    head = engine.optimizer
    if args.cpu_check:
        head = build_optimizer(
            params,
            replace(engine.optimizer_config, override_optimizer_config={"fused": True}),
        )
    assert (
        base.param_groups[0]["fused"] is None and head.param_groups[0]["fused"] is True
    )
    engine.optimizer = base
    fixtures = [w.replay(case, i) for i in range(max(12, args.steps))]
    w.layout = w.make_layout(fixtures[0][0])
    digest = hashlib.sha256()
    for td, rollouts, _ in fixtures[:12]:
        digest.update(td["input_ids"].values().numpy().tobytes())
        digest.update(rollouts.batch["token_level_rewards"].numpy().tobytes())
    assert args.cpu_check or digest.hexdigest() == REPLAY_SHA
    emit(
        "fixture",
        sha=digest.hexdigest(),
        case=case,
        num_params=sum(p.numel() for p in params),
    )

    def backward(i):
        # Use the same loss/backward + gradient clipping. Suppress only the actual update.
        with (
            w.instrument(engine) as calls,
            patch.object(base, "step", return_value=None) as no_update,
        ):
            out = w.learner_step(engine, actor, loss, fixtures[i], verify=True)
        assert no_update.call_count == 1
        if not args.cpu_check:
            assert [v["rows"] for v in calls] == [case["tokens"]] * 2
        return out

    # A/A control: no AdamW update of either kind occurs during these trials.
    initial = [p.detach().clone() for p in params]
    for backend, count in (("auto", args.repeats), ("math", args.math_repeats)):
        if not count:
            continue
        context = sdpa_kernel(SDPBackend.MATH) if backend == "math" else nullcontext()
        with context:
            reference = backward(0)
            grad_ref = [p.grad.detach().clone() for p in params]
            emit(
                "repeat_reference",
                backend=backend,
                norm=reference["grad_norm"],
                loss=reference["loss"],
            )
            for rep in range(1, count):
                trial = backward(0)
                forward = {
                    key: torch.equal(x, trial["tensors"][key])
                    for key, x in reference["tensors"].items()
                }
                metrics = distances(grad_ref, [p.grad for p in params])
                emit(
                    "repeat",
                    backend=backend,
                    rep=rep,
                    norm=trial["grad_norm"],
                    loss=trial["loss"],
                    outputs_equal=forward,
                    clipped_gradients=metrics,
                )
            del grad_ref
    assert (
        not base.state
        and not head.state
        and all(torch.equal(p, q) for p, q in zip(params, initial, strict=True))
    )

    # Use one backward per step. Both optimizers consume the very same clipped buffers.
    # The reference trajectory supplies the next GRPO gradient, while each optimizer keeps
    # its own moment estimates and weights from the previous update.
    head_weights = initial
    del initial
    for i in range(args.steps):
        out = backward(i)
        shared = [p.grad.detach().clone() for p in params]
        with patch.object(
            torch, "_foreach_addcdiv_", wraps=torch._foreach_addcdiv_
        ) as foreach:
            base.step()
        assert args.cpu_check or foreach.call_count > 0
        assert all(torch.equal(p.grad, g) for p, g in zip(params, shared, strict=True))
        baseline_weights = [p.detach().clone() for p in params]
        with torch.no_grad():
            for p, saved in zip(params, head_weights, strict=True):
                p.copy_(saved)
        with patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as fused:
            head.step()
        assert fused.call_count > 0 and all(
            torch.equal(p.grad, g) for p, g in zip(params, shared, strict=True)
        )
        errors = {"weights": distances(baseline_weights, params)}
        for key in ("exp_avg", "exp_avg_sq"):
            errors[key] = distances(
                [base.state[p][key] for p in params],
                [head.state[p][key] for p in params],
            )
        emit(
            "shared_gradient",
            step=i,
            norm=out["grad_norm"],
            gradient_unchanged=True,
            foreach_calls=foreach.call_count,
            fused_calls=fused.call_count,
            errors=errors,
        )
        assert all(stat["max_abs"] <= 2e-7 for stat in errors.values()), errors
        with torch.no_grad():
            for p, ref, next_head in zip(
                params, baseline_weights, head_weights, strict=True
            ):
                next_head.copy_(p)
                p.copy_(ref)
        del shared, baseline_weights, foreach, fused
    emit("done", cpu_check=args.cpu_check, steps=args.steps)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--worker",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "fsdp1_evidence/worker.py",
    )
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--math-repeats", type=int, default=2)
    ap.add_argument("--cpu-check", action="store_true")
    args = ap.parse_args()
    assert __debug__ and int(os.environ["WORLD_SIZE"]) == 1
    if not args.cpu_check:
        torch.cuda.set_device(0)
    dist.init_process_group("gloo" if args.cpu_check else "nccl")
    try:
        diagnose(args, load(args))
    finally:
        dist.destroy_process_group()
