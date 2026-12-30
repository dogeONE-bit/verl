"""One isolated checkout and one FSDP1 learner process per rank. Use run_grpo.py."""

import contextlib
import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
import time
import types
from datetime import timedelta
from functools import partial
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import transformers
import verl
from tensordict import TensorDict
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import (
    AttentionInterface,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from verl import DataProto
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import response_from_nested, response_to_nested
from verl.utils.tensor.torch_functional import entropy_from_logits
from verl.workers.config import FSDPActorConfig, FSDPOptimizerConfig
from verl.workers.config.engine import FSDPEngineConfig
from verl.workers.config.model import resolve_fused_kernel_backend
from verl.workers.engine.fsdp import transformer_impl as impl
from verl.workers.engine.fsdp.models.monkey_patch import apply_monkey_patch
from verl.workers.utils.losses import ppo_loss


def load_advantage():
    # v1.__init__ starts importing the unrelated Ray/TQ service stack. Provide
    # its package path and the single DAPO metric key needed to import utils.
    # The actual tq_schema, utils, trainer_utils and algorithm come from this checkout.
    pkg = "verl.trainer.ppo.v1"
    directory = Path(verl.__file__).parent / "trainer/ppo/v1"
    namespace = types.ModuleType(pkg)
    namespace.__path__ = [str(directory)]
    sys.modules[pkg] = namespace
    metrics = types.ModuleType(pkg + ".streaming_dataloader")
    metrics.DAPO_FILTERED_REWARD_COUNTS_KEY = "_dapo_filtered_reward_counts"
    sys.modules[metrics.__name__] = metrics
    from verl.trainer.ppo.v1.tq_schema import trajectory_key
    from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories

    return compute_advantage_for_multi_trajectories, trajectory_key


compute_advantage, trajectory_key = load_advantage()


def report(kind, **info):
    if rank == 0:
        line = json.dumps(
            dict(event=kind, arm=options.arm, round=options.round, **info),
            allow_nan=False,
        )
        print("SP1 " + line, flush=True)
        with Path(options.result).open("a") as f:
            print(line, file=f)


def collect(record):
    output = [None] * world
    dist.all_gather_object(output, record)
    return output


def local(x):
    return x.to_local() if hasattr(x, "to_local") else x


def hardware():
    if options.cpu_smoke:
        import verl.utils.tensor.seqlen_balancing as balance
        from verl.workers.engine.fsdp.utils import fsdp_utils

        impl.get_device_id = lambda: torch.device("cpu")
        impl.get_device_name = balance.get_device_name = lambda: "cpu"
        fsdp_utils.get_device_id = lambda: torch.device("cpu")
        return collect({"rank": rank, "device": "CPU smoke only"})
    assert torch.cuda.is_bf16_supported() and dist.get_backend() == "nccl"
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,pci.bus_id,name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    )

    def norm(x):
        return x.strip().lower().removeprefix("gpu-").replace("-", "")

    cards = {
        norm(parts[0]): parts[1:]
        for parts in (line.split(", ") for line in rows.strip().splitlines())
    }
    uid = norm(str(torch.cuda.get_device_properties(device).uuid))
    assert re.fullmatch("[a-f0-9]{32}", uid) and uid in cards, (uid, rows)
    bus, name, driver, total = cards[uid]
    free = torch.cuda.mem_get_info()[0]
    info = collect(
        {
            "rank": rank,
            "uuid": uid,
            "bus": bus,
            "name": name,
            "free": free,
            "total": total,
            "driver": driver,
            "nccl": torch.cuda.nccl.version(),
        }
    )
    assert (
        len({item["uuid"] for item in info})
        == len({item["bus"] for item in info})
        == world
    )
    assert free >= options.min_free_gib * 2**30, (free, options.min_free_gib)
    return info


def packed_sdpa(
    module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs
):
    # Packing always isolates documents. Right padding cannot affect earlier
    # valid tokens under a causal mask. The map uses the engine's dynamic order.
    assert attention_mask is None and dropout == 0.0 and query.size(2) == layout.count

    def batch(x):
        flat = x.transpose(1, 2).squeeze(0)
        if layout.indices is not None:
            shape = (layout.rows * layout.width, *flat.shape[1:])
            flat = flat.new_zeros(shape).index_copy_(0, layout.indices, flat)
        return flat.reshape(layout.rows, layout.width, *flat.shape[1:]).transpose(1, 2)

    out = F.scaled_dot_product_attention(
        batch(query),
        batch(key),
        batch(value),
        is_causal=True,
        scale=scaling,
        enable_gqa=query.size(1) != key.size(1),
    )
    flat = out.transpose(1, 2).flatten(0, 1)
    if layout.indices is not None:
        flat = flat.index_select(0, layout.indices)
    return flat.unsqueeze(0), None


def make_layout(data):
    micros, _ = impl.prepare_micro_batches(
        data=data, dp_group=dist.group.WORLD, same_micro_num_in_dp=True
    )
    assert len(micros) == 1, "choose <= 16384 local packed tokens"
    pos = micros[0]["position_ids"]
    lengths = pos.offsets().diff().tolist()
    width = max(lengths)
    mask = torch.arange(width) < torch.tensor(lengths)[:, None]
    indices = (
        None
        if all(n == width for n in lengths)
        else mask.flatten().nonzero().squeeze(1).to(device)
    )
    return SimpleNamespace(
        indices=indices,
        width=width,
        rows=len(lengths),
        count=sum(lengths),
        positions=pos.values().to(device),
        lengths=lengths,
    )


def make_engine(case):
    torch.manual_seed(options.seed)
    cfg, cls = (
        (Qwen3Config, Qwen3ForCausalLM)
        if case["arch"] == "qwen3"
        else (LlamaConfig, LlamaForCausalLM)
    )
    config = cfg(
        hidden_size=case["hidden"],
        head_dim=case["dim"],
        intermediate_size=case["intermediate"],
        tie_word_embeddings=case["tie"],
        num_attention_heads=case["heads"],
        num_key_value_heads=case["kv"],
        num_hidden_layers=case["layers"],
        max_position_embeddings=65536,
        vocab_size=case["vocab"],
        use_cache=False,
        attention_dropout=0.0,
        attn_implementation="sdpa" if inner == "sdpa" else "flash_attention_2",
    )
    model = cls(config).to(device).train()
    if inner == "sdpa":
        model.config._attn_implementation = "sp1_packed_sdpa"
    apply_monkey_patch(
        model,
        ulysses_sp_size=1,
        use_remove_padding=True,
        use_fused_kernels=not options.cpu_smoke,
        fused_kernels_backend=kernel_backend,
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    engine = object.__new__(impl.FSDPEngineWithLMHead)
    engine.parameter_count = sum(p.numel() for p in model.parameters())
    engine.model_config = SimpleNamespace(
        lora_rank=0,
        enable_activation_offload=False,
        enable_gradient_checkpointing=True,
        use_fused_kernels=not options.cpu_smoke,
    )
    engine.optimizer_config = FSDPOptimizerConfig(
        lr=1e-6, weight_decay=0.01, clip_grad=1.0, betas=(0.9, 0.999)
    )
    engine.engine_config = FSDPEngineConfig(
        batch_invariant=False,
        entropy_checkpointing=False,
        entropy_from_logits_with_chunking=False,
        strategy="fsdp",
        use_no_sync_for_gradient_accumulation=False,
        use_fused_kernels=not options.cpu_smoke,
        fsdp_size=-1,
        wrap_policy={"min_num_params": 0},
        use_orig_params=False,
        reshard_after_forward=True,
        mixed_precision={
            "param_dtype": "fp32",
            "reduce_dtype": "fp32",
            "buffer_dtype": "fp32",
        }
        if options.cpu_smoke
        else None,
    )
    if options.cpu_smoke:
        engine.compute_entropy_from_logits = entropy_from_logits
    engine._autocast_dtype = dtype
    engine.use_ulysses_sp = False
    engine.ulysses_sequence_parallel_size = 1
    engine.ulysses_device_mesh = engine.ulysses_parallel_group = None
    engine.device_mesh = mesh
    engine.pad_to_length = False
    engine.scaler = None
    engine.rank = rank
    if options.cpu_smoke:
        # CPU tensors cannot participate in FSDP's GPU-only initial module broadcast.
        # Every rank creates the same seeded weights for the developer smoke instead.
        original_init = FSDP.__init__

        def cpu_init(self, *a, **kw):
            kw["sync_module_states"] = False
            original_init(self, *a, **kw)

        with patch.object(FSDP, "__init__", cpu_init):
            module = engine._build_fsdp_module(model)
    else:
        module = engine._build_fsdp_module(model)
    assert isinstance(module, FSDP) and impl.fsdp_version(module) == 1
    assert engine._autocast_dtype == dtype and not module._use_orig_params
    assert sum(isinstance(x, FSDP) for x in module.modules()) == 1 + case["layers"]
    assert module.sharding_strategy.name == ("NO_SHARD" if world == 1 else "FULL_SHARD")
    engine.optimizer = engine._build_optimizer(module)
    engine.module = module
    return engine


def replay(case, index):
    answers = options.answers
    batch = case["groups"] * answers
    count = case["tokens"]
    assert count % batch == 0 and 8 * batch <= count <= 16384
    width = count // batch
    prompt = max(1, min(width - 3, round(width * case["ratio"])))
    sizes = [width - prompt] * batch
    if not case["uniform"]:
        delta = max(1, (width - prompt) // 10)
        for i in range(0, batch - 1, 2):
            jump = min(sizes[i] - 2, delta * (1 + i // 2 % 2))
            sizes[i] -= jump
            sizes[i + 1] += jump
        sizes[0] -= 1
    size = torch.tensor(sizes)
    rng = torch.Generator().manual_seed(options.seed + 10000 * rank + index)
    prompts = torch.randint(
        1, case["vocab"], (case["groups"], prompt), generator=rng
    ).repeat_interleave(answers, 0)
    responses = torch.randint(1, case["vocab"], (batch, max(sizes)), generator=rng)
    mask = (torch.arange(max(sizes)) < size[:, None]).long()
    selected = responses.gather(1, (size - 1)[:, None])
    scores = ((selected - prompts[:, -1:]) % 101).float() / 100
    # Keep singleton ties from making a whole group uninformative.
    scores = scores * 0.9 + 0.1 * torch.arange(answers).repeat(case["groups"])[
        :, None
    ] / (answers - 1)
    rewards = torch.zeros_like(mask, dtype=torch.float32).scatter_(
        1, (size - 1)[:, None], scores
    )
    uid = np.array(
        [f"r{rank}s{index}g{j // answers}" for j in range(batch)], dtype=object
    )
    keys = [trajectory_key(name, j % answers, 0) for j, name in enumerate(uid)]
    dense = DataProto.from_dict(
        tensors={"token_level_rewards": rewards, "response_mask": mask},
        non_tensors={"uid": uid},
    )
    full = torch.cat([prompts, responses], 1)
    positions = torch.arange(full.size(1)).expand_as(full)

    def jagged(tensor, lengths):
        return tu.nested_tensor_from_tensor_list(
            [x[:n] for x, n in zip(tensor, lengths.tolist())]
        )

    response_mask = jagged(mask, size)
    td = TensorDict(
        {
            "input_ids": jagged(full, size + prompt),
            "position_ids": jagged(positions, size + prompt),
            "prompts": jagged(prompts, torch.full_like(size, prompt)),
            "responses": jagged(responses, size),
            "response_mask": response_mask,
            "loss_mask": response_mask,
        },
        batch_size=[batch],
    )
    tu.assign_non_tensor(
        td,
        use_dynamic_bsz=True,
        max_token_len_per_gpu=16384,
        use_remove_padding=True,
        use_fused_kernels=not options.cpu_smoke,
        calculate_entropy=True,
        temperature=1.0,
        global_batch_size=batch * world,
        compute_loss=False,
        return_model_output=False,
    )
    return td, dense, keys


def learner_step(engine, actor, loss_fn, fixture, verify=False):
    template, rollouts, keys = fixture
    data = template.clone(recurse=False)
    mask = data["response_mask"]
    engine.module.eval()
    output = engine.infer_batch(data)["model_output"]
    old = response_from_nested(output["log_probs"].cpu(), mask)
    entropy = response_from_nested(output["entropy"].cpu(), mask)
    fields = TensorDict(
        {"entropy": entropy, "response_mask": mask, "old_log_probs": old},
        batch_size=[len(keys)],
    ).to_padded_tensor()
    entropy_mean = agg_loss(
        fields["entropy"],
        fields["response_mask"],
        actor.loss_agg_mode,
        loss_scale_factor=actor.loss_scale_factor,
    ).item()
    adv = compute_advantage(
        rollouts,
        batch_keys=keys,
        adv_estimator=AdvantageEstimator.GRPO,
        num_repeat=options.answers,
        norm_adv_by_std_in_grpo=True,
    ).batch["advantages"]
    data["old_log_probs"] = old
    data["advantages"] = response_to_nested(adv, mask)
    tu.assign_non_tensor(
        data,
        calculate_entropy=actor.calculate_entropy or actor.entropy_coeff != 0,
        compute_loss=True,
        return_model_output=verify,
    )
    engine.module.train()
    result = engine.train_batch(data, loss_function=loss_fn)
    values = {
        "loss": sum(result["loss"]),
        "old_entropy": entropy_mean,
        "grad_norm": result["metrics"]["grad_norm"],
    }
    if verify:
        current = response_from_nested(result["model_output"]["log_probs"].cpu(), mask)
        values["tensors"] = {
            "old_logp": old.values(),
            "entropy": entropy.values(),
            "advantages": adv,
            "actor_logp": current.values(),
        }
        assert (
            adv[:, 0].view(-1, options.answers).mean(-1).abs() < 1e-4
        ).all() and adv.norm() > 0
        assert entropy_mean > 0 and values["grad_norm"] > 0
    return values


@contextlib.contextmanager
def instrument(engine):
    calls = []

    def verify_positions(module, args, kwargs):
        assert torch.equal(kwargs["position_ids"].flatten(), layout.positions)

    handle = engine.module.register_forward_pre_hook(verify_positions, with_kwargs=True)
    try:
        if options.cpu_smoke:
            yield calls
        else:
            import verl.workers.kernel.linear_cross_entropy.tilelang as backend

            original = backend.linear_cross_entropy

            def observe(hidden, weight, labels, *a, **kw):
                assert hidden.device == weight.device == labels.device == device
                assert hidden.dtype == weight.dtype == torch.bfloat16
                calls.append(
                    {
                        "phase": "actor" if torch.is_grad_enabled() else "old",
                        "rows": labels.numel(),
                        "vocab": weight.size(0),
                        "hidden": hidden.size(-1),
                    }
                )
                return original(hidden, weight, labels, *a, **kw)

            with patch.object(backend, "linear_cross_entropy", observe):
                yield calls
            assert {entry["phase"] for entry in calls} == {"old", "actor"}, calls
    finally:
        handle.remove()


def state_parity(model, snapshot, stats, case_id):
    """Stream every FP32 element. No duplicate GPU model or optimizer is kept."""
    root = Path(options.scratch) / f"state.{case_id}.{rank}"
    write = options.arm == "base"
    results = {}
    specs = []
    local_params = [local(p.detach()) for p in model.parameters()]
    gradients = [local(p.grad.detach()) for p in model.parameters()]
    changed = int(
        torch.stack(
            [
                torch.count_nonzero(t != w.to(device))
                for t, w in zip(local_params, snapshot)
            ]
        ).sum()
    )
    assert changed > 0
    items = {k: [v] for k, v in stats["tensors"].items()}
    items.update({"gradients": gradients, "updated_weights": local_params})
    items.update(
        {k: [torch.tensor(stats[k])] for k in ("grad_norm", "loss", "old_entropy")}
    )
    with root.open("wb" if write else "rb") as stream:
        for name, tensors in items.items():
            sha = hashlib.sha256()
            reference_hash = hashlib.sha256()
            maximum = delta2 = norm2 = 0.0
            for value in tensors:
                specs.append([name, list(value.shape)])
                for flat in value.reshape(-1).split(2**22):
                    x = flat.float().cpu().contiguous()
                    assert torch.isfinite(x).all(), name
                    array = x.numpy()
                    sha.update(memoryview(array).cast("B"))
                    if write:
                        array.tofile(stream)
                        y = x
                    else:
                        y = torch.from_numpy(
                            np.fromfile(stream, dtype=np.float32, count=x.numel())
                        )
                        assert y.shape == x.shape
                        reference_hash.update(memoryview(y.numpy()).cast("B"))
                        diff = x - y
                        maximum = max(maximum, float(diff.abs().max()))
                        delta2 += float(diff.double().square().sum())
                    norm2 += float(y.double().square().sum())
            results[name] = {"sha256": sha.hexdigest(), "ref_norm": math.sqrt(norm2)}
            if name in ("gradients", "updated_weights"):
                assert norm2 > 0
            if not write:
                relative = math.sqrt(delta2) / max(1e-20, math.sqrt(norm2))
                results[name].update(
                    max_abs=maximum,
                    rel_l2=relative,
                    ref_sha256=reference_hash.hexdigest(),
                )
        if not write:
            assert stream.read(1) == b""
    index = root.with_suffix(root.suffix + ".json")
    if write:
        index.write_text(json.dumps(specs))
    else:
        assert specs == json.loads(index.read_text())
        index.unlink()
        root.unlink()
    return {"changed": changed, "checks": results}


def tensor_hash(tensors):
    digest = hashlib.sha256()
    for value in tensors:
        for flat in local(value.detach()).reshape(-1).split(2**22):
            array = flat.float().cpu().contiguous().numpy()
            digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def sdpa_state():
    return {
        "math": torch.backends.cuda.math_sdp_enabled(),
        "flash": torch.backends.cuda.flash_sdp_enabled(),
        "efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
    }


def check_step_number(engine, expected):
    state = engine.optimizer.state
    assert len(state) == len(list(engine.module.parameters()))
    assert all(s["step"].item() == expected for s in state.values())
    return expected


def restore(engine, snapshot):
    engine.optimizer_zero_grad()
    with torch.no_grad():
        for p, x in zip(engine.module.parameters(), snapshot):
            local(p).copy_(x)
        for state in engine.optimizer.state.values():
            for value in state.values():
                local(value).zero_()
        # Out of band. Verify all local weights and AdamW moments, not a sample.
        assert all(p.grad is None for p in engine.module.parameters())
        weights = [
            torch.count_nonzero(local(p) != x.to(device))
            for p, x in zip(engine.module.parameters(), snapshot, strict=True)
        ]
        moments = [
            torch.count_nonzero(local(st[key]))
            for st in engine.optimizer.state.values()
            for key in ("exp_avg", "exp_avg_sq")
        ]
        assert torch.stack(weights + moments).sum().item() == 0
        check_step_number(engine, 0)


def run_case(case_id, case):
    global layout
    engine = make_engine(case)
    model = engine.module
    actor = FSDPActorConfig(
        rollout_n=options.answers,
        use_fused_kernels=not options.cpu_smoke,
        fsdp_config=engine.engine_config,
        optim=engine.optimizer_config,
    )
    assert actor.strategy == actor.engine.strategy == "fsdp"
    assert (
        actor.entropy_coeff == 0
        and not actor.calculate_entropy
        and not actor.use_kl_loss
    )
    assert (
        actor.loss_agg_mode == "token-mean" and actor.policy_loss.loss_mode == "vanilla"
    )
    loss_fn = partial(ppo_loss, config=actor)
    snapshot = [local(p.detach()).to("cpu", copy=True) for p in model.parameters()]
    trainable = engine.parameter_count
    local_count = sum(t.numel() for t in snapshot)
    assert local_count * world == trainable
    fixtures = [replay(case, i) for i in range(max(options.steps, options.warmup))]
    data, dense, keys = fixtures[0]
    layout = make_layout(data)
    replay_hash = hashlib.sha256()
    for sample, rollouts, _ in fixtures:
        replay_hash.update(sample["input_ids"].values().numpy().tobytes())
        replay_hash.update(rollouts.batch["token_level_rewards"].numpy().tobytes())
    probe = {
        "rank": rank,
        "local_params": local_count,
        "fsdp_version": impl.fsdp_version(model),
        "sharding_strategy": model.sharding_strategy.name,
        "use_orig_params": model._use_orig_params,
        "flat_buffers": len(snapshot),
        "uid": keys,
        "fixture_sha256": replay_hash.hexdigest(),
        "initial_weights_sha256": tensor_hash(snapshot),
        "response_tokens": int(dense.batch["response_mask"].sum()),
        "lengths": layout.lengths,
    }
    report("case", index=case_id, case=case, params=trainable, by_rank=collect(probe))
    pre_update = []

    def before_optimizer(optimizer, args, kwargs):
        # The hook runs after clipping, before the optimizer can modify anything.
        pre_update.append(tensor_hash(p.grad for p in model.parameters()))

    native = sdpa_state()
    if options.math_check:
        assert inner == "sdpa", "--math-check requires --inner sdpa"
    with (
        sdpa_kernel(SDPBackend.MATH)
        if options.math_check
        else contextlib.nullcontext(),
        engine.optimizer.register_step_pre_hook(before_optimizer),
        instrument(engine) as calls,
        patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as fused,
        patch.object(
            torch, "_foreach_addcdiv_", wraps=torch._foreach_addcdiv_
        ) as foreach,
    ):
        flags = sdpa_state()
        if options.math_check:
            assert flags == {
                "math": True,
                "flash": False,
                "efficient": False,
                "cudnn": False,
            }
        stats = learner_step(engine, actor, loss_fn, fixtures[0], verify=True)
    assert sdpa_state() == native and len(pre_update) == 1
    check_step_number(engine, 1)
    group = engine.optimizer.param_groups[0]
    dispatch = {
        "fused_calls": fused.call_count,
        "foreach_calls": foreach.call_count,
        "fused": group.get("fused"),
        "foreach": group.get("foreach"),
    }
    del fused, foreach
    state = state_parity(model, snapshot, stats, case_id) if options.round == 0 else {}
    if state:
        assert pre_update[0] == state["checks"]["gradients"]["sha256"], (
            "optimizer modified a gradient"
        )
    stats.update(
        pre_optimizer_gradient_sha256=pre_update[0],
        check_sdpa=flags,
        native_sdpa=native,
    )
    del stats["tensors"]
    report(
        "check",
        index=case_id,
        by_rank=collect(
            {"rank": rank, "tilelang": calls, "optimizer": dispatch, **stats, **state}
        ),
    )
    restore(engine, snapshot)
    for x in fixtures[: options.warmup]:
        learner_step(engine, actor, loss_fn, x)
    check_step_number(engine, options.warmup)
    if not options.cpu_smoke:
        torch.cuda.synchronize()
    restore(engine, snapshot)
    assert sdpa_state() == native
    audit = {
        "rank": rank,
        "initial_weights_and_moments_restored": True,
        "warmup": options.warmup,
        "active_sdpa": sdpa_state(),
    }
    if options.cpu_smoke:
        steps = [
            learner_step(engine, actor, loss_fn, x) for x in fixtures[: options.steps]
        ]
        report(
            "cpu_smoke_only",
            index=case_id,
            by_rank=collect(
                {
                    **audit,
                    "steps": steps,
                    "final_step": check_step_number(engine, options.steps),
                }
            ),
        )
        return
    events = [torch.cuda.Event(enable_timing=True) for _ in range(options.steps + 1)]
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_mem = torch.cuda.memory_allocated()
    begin = time.perf_counter()
    steps = []
    events[0].record()
    for i, x in enumerate(fixtures[: options.steps]):
        steps.append(learner_step(engine, actor, loss_fn, x))
        events[i + 1].record()
    torch.cuda.synchronize()
    wall = (time.perf_counter() - begin) * 1e3 / options.steps
    record = {
        **audit,
        "final_step": check_step_number(engine, options.steps),
        "wall_ms": wall,
        "ms": [a.elapsed_time(b) for a, b in itertools.pairwise(events)],
        "start_bytes": start_mem,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "reserved_bytes": torch.cuda.max_memory_reserved(),
        "steps": steps,
    }
    report("timed", index=case_id, by_rank=collect(record))


if __name__ == "__main__":
    import gc

    options = SimpleNamespace(**json.loads(Path(sys.argv[1]).read_text()))
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world == options.gpus in (1, 2)
    source = Path(options.checkout).resolve()
    assert Path(verl.__file__).resolve() == source / "verl/__init__.py"
    assert Path(impl.__file__).resolve().is_relative_to(source)
    if options.cpu_smoke:
        device = torch.device("cpu")
        dtype = torch.float32
        inner = "sdpa"
    else:
        assert torch.cuda.is_available() and torch.cuda.device_count() >= world
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        device = torch.device("cuda", torch.cuda.current_device())
        dtype = torch.bfloat16
        inner = options.inner
        if inner == "auto":
            inner = "fa2" if transformers.utils.is_flash_attn_2_available() else "sdpa"
    kernel_backend = (
        "disabled" if options.cpu_smoke else resolve_fused_kernel_backend("auto")
    )
    if not options.cpu_smoke:
        assert kernel_backend == "tilelang", kernel_backend
    dist.init_process_group(
        "gloo" if options.cpu_smoke else "nccl", timeout=timedelta(seconds=300)
    )
    try:
        info = hardware()
        mesh = dist.init_device_mesh(device.type, (world,), mesh_dim_names=("fsdp",))
        AttentionInterface.register("sp1_packed_sdpa", packed_sdpa)
        report(
            "setup",
            source=str(source),
            devices=info,
            pids=collect(os.getpid()),
            backend=dist.get_backend(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            transformers=transformers.__version__,
            inner=inner,
            check_backend="math" if options.math_check else "native",
            comparison="AA" if options.aa else "AB",
            resolved_backend=kernel_backend,
            tilelang=None if options.cpu_smoke else metadata.version("tilelang"),
            sp=1,
            dp=world,
            old_entropy=True,
            actor_entropy=False,
            checkpoint=True,
            lr=1e-6,
            strategy="fsdp",
            loss="vanilla",
            adv_estimator="grpo",
            uses_tq_service=False,
        )
        for idx, case in enumerate(options.cases, start=options.first):
            run_case(idx, case)
            gc.collect()
            if not options.cpu_smoke:
                torch.cuda.empty_cache()
        report("done", cpu_smoke=options.cpu_smoke)
    finally:
        dist.destroy_process_group()
