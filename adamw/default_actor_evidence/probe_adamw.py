"""Supplementary optimizer checks. No model downloads. Keep separate from the GRPO benchmark.

From the patched checkout:
PYTHONPATH=. torchrun --standalone --nproc-per-node=1 ../default_actor_evidence/probe_adamw.py
PYTHONPATH=. torchrun --standalone --nproc-per-node=2 ../default_actor_evidence/probe_adamw.py

--cpu-check uses only Gloo, explicitly requests fused CPU AdamW, and reports no performance data.
"""

import argparse
import hashlib
import json
import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig
from verl.workers.config.optimizer import build_optimizer
from verl.workers.engine.fsdp import transformer_impl as impl
from verl.workers.engine.fsdp.utils import fsdp_utils


def emit(kind, **fields):
    if dist.get_rank() == 0:
        print("ADAMW", json.dumps(dict(kind=kind, **fields), allow_nan=False), flush=True)


def collect(item):
    items = [None] * dist.get_world_size()
    dist.all_gather_object(items, item)
    return items


def local(x):
    return x.to_local() if hasattr(x, "to_local") else x


def make_engine(strategy, device, mesh, width, base):
    torch.manual_seed(220)
    # Independent linear maps keep the gradients identical even as parameters drift.
    model = nn.Linear(width, width + 1, bias=True, device=device)
    if strategy == "fsdp":
        model = FSDP(model, device_id=device, device_mesh=mesh)
    else:
        fully_shard(
            model, mesh=mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        )
    eng = object.__new__(impl.FSDPEngine)
    eng.module = model
    eng.scaler = None
    eng.engine_config = FSDPEngineConfig(strategy=strategy)
    cfg = FSDPOptimizerConfig(lr=1e-5, weight_decay=0.01, clip_grad=1.0)
    if device.type == "cpu" and not base:
        # Explicit CPU selection only to exercise DTensor optimizer compatibility.
        cfg = replace(cfg, override_optimizer_config={"fused": True})
    eng.optimizer_config = cfg
    # At upstream 95bf1ca the entire FSDP optimizer constructor is this single builder call.
    eng.optimizer = build_optimizer(model.parameters(), cfg) if base else eng._build_optimizer(model)
    assert eng.optimizer.param_groups[0]["fused"] is (None if base else True)
    return eng


def step(eng, x, cotangent):
    eng.optimizer_zero_grad()
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        y = eng.module(x)
    y.backward(cotangent.to(y.dtype))
    cuda = x.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        initial = torch.cuda.memory_allocated()
    with (
        patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as f,
        patch.object(torch, "_foreach_addcdiv_", wraps=torch._foreach_addcdiv_) as m,
    ):
        norm = eng.optimizer_step()
    stats = dict(gradient_norm=norm, fused_calls=f.call_count, foreach_addcdiv_calls=m.call_count)
    if cuda:
        torch.cuda.synchronize()
        stats["incremental_peak_bytes"] = torch.cuda.max_memory_allocated() - initial
    if eng.optimizer.param_groups[0]["fused"]:
        assert stats["fused_calls"] > 0 and not stats["foreach_addcdiv_calls"]
    elif cuda:
        assert not stats["fused_calls"] and stats["foreach_addcdiv_calls"] > 0
    return stats


def compare(a, b):
    diffs = {}
    for x, y in zip(a.module.parameters(), b.module.parameters(), strict=True):
        torch.testing.assert_close(local(x.grad), local(y.grad), rtol=0, atol=0)
        pairs = [("parameters", x.detach(), y.detach())]
        for k in ("exp_avg", "exp_avg_sq", "step"):
            pairs.append((k, a.optimizer.state[x][k], b.optimizer.state[y][k]))
        for key, p, q in pairs:
            u, v = local(p), local(q)
            if key == "step":
                assert u.item() == v.item()
            elif u.numel():
                torch.testing.assert_close(u, v, rtol=1e-5, atol=2e-7)
                diffs[key] = max(diffs.get(key, 0.0), (u - v).abs().max().item())
    return diffs


@torch.no_grad()
def check_resume(eng, initial_fused):
    cfg = replace(eng.optimizer_config, override_optimizer_config={"fused": initial_fused})
    target = build_optimizer(eng.module.parameters(), cfg)
    snapshot = deepcopy(eng.optimizer.state_dict())
    target.load_state_dict(snapshot)
    assert target.param_groups[0]["fused"] is eng.optimizer.param_groups[0]["fused"]
    params = list(eng.module.parameters())
    prior = [local(p).clone() for p in params]
    eng.optimizer.step()
    expected = [local(p).clone() for p in params]
    for p, old in zip(params, prior, strict=True):
        local(p).copy_(old)
    target.step()
    for p, reference in zip(params, expected, strict=True):
        torch.testing.assert_close(local(p), reference, rtol=0, atol=0)
        for k, v in target.state[p].items():
            torch.testing.assert_close(local(v), local(eng.optimizer.state[p][k]), rtol=0, atol=0)
    return dict(
        constructed_fused=initial_fused,
        restored_fused=target.param_groups[0]["fused"],
        step_device=str(next(iter(target.state.values()))["step"].device),
        exact_resume=True,
    )


def run(args, device):
    mesh = init_device_mesh(device.type, (dist.get_world_size(),), mesh_dim_names=("fsdp",))
    for strategy in args.strategies:
        base = make_engine(strategy, device, mesh, args.width, True)
        head = make_engine(strategy, device, mesh, args.width, False)
        gen = torch.Generator(device=device).manual_seed(1300 + dist.get_rank())
        for i in range(args.steps):
            x = torch.randn(7, args.width, generator=gen, device=device)
            grad = torch.randn(7, args.width + 1, generator=gen, device=device)
            r0 = step(base, x, grad)
            r1 = step(head, x, grad)
            assert r0["gradient_norm"] == r1["gradient_norm"] and r0["gradient_norm"] > 0
            comparisons = compare(base, head)
            emit("step", strategy=strategy, step=i, ranks=collect(dict(base=r0, head=r1, max_abs=comparisons)))
        resumes = [check_resume(base, True), check_resume(head, None)]
        emit("resume", strategy=strategy, ranks=collect(resumes))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cpu-check", action="store_true")
    p.add_argument("--strategies", nargs="+", choices=("fsdp", "fsdp2"), default=["fsdp", "fsdp2"])
    p.add_argument("--width", type=int, default=2048)
    p.add_argument("--steps", type=int, default=8)
    args = p.parse_args()
    if args.cpu_check:
        device = torch.device("cpu")
        fsdp_utils.get_device_id = lambda: device
        dist.init_process_group("gloo")
    else:
        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    try:
        devices = collect("CPU check only" if args.cpu_check else str(torch.cuda.get_device_properties(device).uuid))
        if not args.cpu_check:
            assert len(set(devices)) == dist.get_world_size()
        emit(
            "environment",
            devices=devices,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            cpu_check=args.cpu_check,
            width=args.width,
            steps=args.steps,
            source_sha256=hashlib.sha256(Path(impl.__file__).read_bytes()).hexdigest(),
        )
        run(args, device)
        emit("pass", cpu_check=args.cpu_check)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
