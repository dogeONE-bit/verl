"""Paired FSDP1 GRPO learner steps from independent verl source trees.

Example from a directory with two snapshots and the pinned Linux dependencies:
  PYTHONPATH="$PWD/grpo-deps/site-packages" python fsdp1_repeat/run_grpo.py \
    --base baseline --head candidate --gpus 1 --scratch /root/autodl-tmp \
    --models qwen3,llama --tokens 1024,4096 --warmup 4 --steps 12 --rounds 2 --expect-fused-adamw --isolate-cases

The first pair writes rank-local FP32 verification tensors to scratch. They
are consumed by the second arm and removed. Every round starts fresh processes.
The input uses grouped, synthetic trajectories, without Ray services or generation.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = ("base", "head")
# architecture, hidden, head dimension, MLP, Q heads, KV heads, layers, vocab, tied
PRESETS = {
    "qwen3": ("qwen3", 1024, 128, 3072, 16, 8, 28, 151936, True),
    "llama": ("llama", 1024, 64, 4096, 16, 8, 16, 128256, True),
    "qwen3-small": ("qwen3", 1024, 128, 3072, 16, 8, 6, 151936, True),
    "llama-small": ("llama", 1024, 64, 4096, 16, 8, 6, 128256, True),
    "llama-mha": ("llama", 1024, 64, 3072, 16, 16, 6, 32768, False),
    "tiny-qwen3": ("qwen3", 64, 16, 192, 4, 2, 2, 256, True),
    "tiny-llama": ("llama", 64, 16, 192, 4, 4, 2, 256, False),
}


def emit(kind, **payload):
    print("SP1 " + json.dumps(dict(event=kind, **payload), allow_nan=False), flush=True)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def sources(root):
    result = {
        str(file.relative_to(root)): digest(file.read_bytes())
        for file in sorted((root / "verl").rglob("*.py"))
    }
    assert "verl/__init__.py" in result
    return result


def compare_sources(roots):
    a, b = (sources(root) for root in roots)
    changed = {
        key: [a.get(key), b.get(key)]
        for key in sorted(a.keys() | b.keys())
        if a.get(key) != b.get(key)
    }
    if args.aa:
        assert not changed, "A/A must load the same baseline twice"
    elif not args.cpu_smoke:
        assert changed, "No Python source changes in the candidate checkout"
    emit(
        "sources",
        changed=changed,
        base_sha256=digest(json.dumps(a, sort_keys=True).encode()),
        head_sha256=digest(json.dumps(b, sort_keys=True).encode()),
        scripts={
            p.name: digest(p.read_bytes())
            for p in (ROOT / "run_grpo.py", ROOT / "worker.py")
        },
    )


def create_cases():
    cases = []
    for label in args.models.split(","):
        spec = PRESETS[label]
        arch, h, d, i, q, k, layers, v, tie = spec
        if args.cpu_smoke:
            assert label.startswith("tiny-"), (
                "Use --models tiny-qwen3,tiny-llama --tokens 128"
            )
        assert not (not args.cpu_smoke and label.startswith("tiny-"))
        for length in map(int, args.tokens.split(",")):
            batch = args.groups * args.answers
            assert length % batch == 0 and batch * 8 <= length <= 16384, (length, batch)
            cases.append(
                {
                    "label": label,
                    "arch": arch,
                    "hidden": h,
                    "dim": d,
                    "intermediate": i,
                    "heads": q,
                    "kv": k,
                    "layers": layers,
                    "vocab": v,
                    "tie": tie,
                    "tokens": length,
                    "groups": args.groups,
                    "ratio": args.prompt_ratio,
                    "uniform": not args.uneven,
                }
            )
    return cases


def estimate(case):
    h = case["hidden"]
    block = (
        2 * h * case["dim"] * (case["heads"] + case["kv"])
        + 3 * h * case["intermediate"]
        + 2 * h
    )
    if case["arch"] == "qwen3":
        block += 2 * case["dim"]
    return h * case["vocab"] * (1 if case["tie"] else 2) + case["layers"] * block + h


def batches(cases):
    if args.isolate_cases:
        for index, case in enumerate(cases):
            yield index, [case]
    else:
        yield 0, cases


def scratch_estimate(cases):
    return max(
        sum(estimate(case) * 8 + 2**20 for case in batch) for _, batch in batches(cases)
    )


def execute(root, arm, wave, folder, cases, first):
    result = folder / f"{arm}-{wave}-{first}.jsonl"
    payload = dict(
        vars(args),
        arm=arm,
        round=wave,
        checkout=str(root),
        scratch=str(folder),
        result=str(result),
        cases=cases,
        first=first,
    )
    config = folder / f"{arm}-{wave}-{first}.json"
    config.write_text(json.dumps(payload))
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={args.gpus}",
        str(ROOT / "worker.py"),
        str(config),
    ]
    env = os.environ.copy()
    site = env.get("PYTHONPATH")
    env.update(
        PYTHONPATH=str(root) + (os.pathsep + site if site else ""),
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        RAY_USAGE_STATS_ENABLED="0",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        TORCH_NCCL_ASYNC_ERROR_HANDLING="1",
        PYTHONUNBUFFERED="1",
    )
    emit("launch", arm=arm, round=wave, first=first, count=len(cases), command=cmd)
    subprocess.run(cmd, check=True, env=env)
    records = [json.loads(line) for line in result.read_text().splitlines()]
    event = "cpu_smoke_only" if args.cpu_smoke else "timed"
    assert [x["event"] for x in records] == ["setup"] + ["case", "check", event] * len(
        cases
    ) + ["done"]
    assert all(x["arm"] == arm and x["round"] == wave for x in records)
    assert records[-1]["cpu_smoke"] is args.cpu_smoke
    assert Path(records[0]["source"]) == root
    return records


def verify_pair(a, b, index, case, wave):
    ia = 1 + index * 3
    ca, va, ta = a[ia : ia + 3]
    cb, vb, tb = b[ia : ia + 3]
    assert all(record["index"] == index for record in (ca, va, ta, cb, vb, tb))
    assert ca["case"] == cb["case"] == case and ca["params"] == cb[
        "params"
    ] == estimate(case)
    assert (
        ca["by_rank"] == cb["by_rank"]
        and len({x["fixture_sha256"] for x in ca["by_rank"]}) == args.gpus
    )
    assert all(
        len(record["by_rank"]) == args.gpus for record in (ca, va, ta, cb, vb, tb)
    )
    errors = []
    failures = []
    for rank in range(args.gpus):
        left, right = va["by_rank"][rank], vb["by_rank"][rank]
        assert left["rank"] == right["rank"] == rank
        shard = ca["by_rank"][rank]
        assert shard["fsdp_version"] == 1 and not shard["use_orig_params"]
        assert shard["flat_buffers"] == case["layers"] + 1
        assert shard["sharding_strategy"] == (
            "NO_SHARD" if args.gpus == 1 else "FULL_SHARD"
        )
        assert len(shard["initial_weights_sha256"]) == 64
        assert left["native_sdpa"] == right["native_sdpa"]
        for row in (left, right):
            expected_flags = (
                {"math": True, "flash": False, "efficient": False, "cudnn": False}
                if args.math_check
                else row["native_sdpa"]
            )
            assert row["check_sdpa"] == expected_flags
            assert len(row["pre_optimizer_gradient_sha256"]) == 64
            if wave == 0:
                assert (
                    row["pre_optimizer_gradient_sha256"]
                    == row["checks"]["gradients"]["sha256"]
                )
                assert 0 < row["changed"] <= shard["local_params"]
        if args.aa:
            assert (
                left["optimizer"] == right["optimizer"]
                and left["tilelang"] == right["tilelang"]
            )
        if not args.cpu_smoke:
            for row in (left, right):
                assert {x["phase"] for x in row["tilelang"]} == {"old", "actor"}
                assert all(x["rows"] > 0 for x in row["tilelang"])
            if args.expect_fused_adamw:
                baseline, candidate = left["optimizer"], right["optimizer"]
                assert baseline["foreach_calls"] > 0 and baseline["fused_calls"] == 0, (
                    baseline
                )
                assert candidate["fused"] is True and candidate["fused_calls"] > 0, (
                    candidate
                )
                assert candidate["foreach_calls"] == 0, candidate
                assert left["tilelang"] == right["tilelang"]
        if wave == 0:
            checks = right["checks"]
            assert set(checks) == {
                "gradients",
                "updated_weights",
                "old_logp",
                "actor_logp",
                "entropy",
                "advantages",
                "grad_norm",
                "loss",
                "old_entropy",
            }
            for k, val in checks.items():
                ref = left["checks"][k]
                assert ref["ref_norm"] == val["ref_norm"]
                assert ref["sha256"] == val["ref_sha256"], (
                    "FP32 verification snapshot differs from baseline"
                )
                assert math.isfinite(val["max_abs"]) and math.isfinite(val["rel_l2"])
                if k == "updated_weights":
                    ok = val["max_abs"] <= 2.5e-6
                elif k == "advantages":
                    ok = val["max_abs"] == 0
                elif k in ("gradients", "grad_norm"):
                    ok = val["max_abs"] <= 1e-6 or val["rel_l2"] < 0.005
                else:
                    ok = val["max_abs"] <= 1e-5 or val["rel_l2"] < 5e-5
                if not ok:
                    failures.append(
                        {
                            "rank": rank,
                            "field": k,
                            "max_abs": val["max_abs"],
                            "rel_l2": val["rel_l2"],
                        }
                    )
        x, y = ta["by_rank"][rank], tb["by_rank"][rank]
        assert x["rank"] == y["rank"] == rank
        for report in (x, y):
            assert report["initial_weights_and_moments_restored"] is True
            assert report["active_sdpa"] == left["native_sdpa"]
            assert (
                report["warmup"] == args.warmup and report["final_step"] == args.steps
            )
            assert len(report["steps"]) == args.steps
        x, y = x["steps"], y["steps"]
        err = {
            key: max(abs(xx[key] - yy[key]) for xx, yy in zip(x, y))
            for key in ("loss", "old_entropy", "grad_norm")
        }
        if not (err["loss"] < 1e-4 and err["old_entropy"] < 1e-3):
            failures.append({"rank": rank, "field": "trajectory", **err})
        err["grad_norm_max_relative"] = max(
            abs(xx["grad_norm"] - yy["grad_norm"]) / xx["grad_norm"]
            for xx, yy in zip(x, y)
        )
        for step in x + y:
            assert all(
                math.isfinite(step[k]) for k in ("loss", "old_entropy", "grad_norm")
            )
            assert step["grad_norm"] > 0 and step["old_entropy"] > 0
        errors.append(err)
    emit(
        "trajectory",
        index=index,
        round=wave,
        case=case,
        max_abs_by_rank=errors,
        threshold_violations=failures,
    )
    return failures


def compare_environment(records):
    setup = records[0]
    assert setup["strategy"] == "fsdp"
    assert setup["check_backend"] == ("math" if args.math_check else "native")
    assert setup["comparison"] == ("AA" if args.aa else "AB")
    assert (
        setup["old_entropy"]
        and not setup["actor_entropy"]
        and setup["adv_estimator"] == "grpo"
    )
    if args.math_check:
        assert setup["inner"] == "sdpa"
    expected = "gloo" if args.cpu_smoke else "nccl"
    assert (
        setup["backend"] == expected and setup["dp"] == args.gpus and setup["sp"] == 1
    )
    if not args.cpu_smoke:
        assert setup["cuda"] and setup["tilelang"]
        assert len({x["uuid"] for x in setup["devices"]}) == args.gpus
    return {
        k: v
        for k, v in setup.items()
        if k not in ("arm", "round", "source", "devices", "pids")
    } | {
        "devices": [
            {k: v for k, v in x.items() if k != "free"} for x in setup["devices"]
        ]
    }


def summarize(history, cases):
    for idx, case in enumerate(cases):
        wall, peak, events = ({k: [] for k in ARMS} for _ in range(3))
        for pair in history:
            for arm in ARMS:
                rows = pair[arm][3 + 3 * idx]["by_rank"]
                for val in rows:
                    assert (
                        val["wall_ms"] > 0
                        and len(val["ms"]) == args.steps
                        and min(val["ms"]) > 0
                    )
                    assert (
                        0
                        < val["start_bytes"]
                        <= val["peak_bytes"]
                        <= val["reserved_bytes"]
                    )
                wall[arm].append(max(x["wall_ms"] for x in rows))
                peak[arm].append(max(x["peak_bytes"] for x in rows))
                events[arm].extend(max(v) for v in zip(*(x["ms"] for x in rows)))
        avg = {k: statistics.mean(wall[k]) for k in ARMS}
        paired = [100 * (1 - y / x) for x, y in zip(wall["base"], wall["head"])]
        emit(
            "summary",
            case=case,
            n=args.steps * args.rounds,
            per_round_max_rank_wall_ms=wall,
            mean_ms=avg,
            peak_bytes={k: max(peak[k]) for k in ARMS},
            median_event_ms={k: statistics.median(events[k]) for k in ARMS},
            paired_reduction_pct=paired,
            step_reduction_pct=100 * (1 - avg["head"] / avg["base"]),
            throughput_gain_pct=100 * (avg["base"] / avg["head"] - 1),
        )


def run():
    assert __debug__ and not os.getenv("PYTHONOPTIMIZE"), (
        "Python assertions are required"
    )
    roots = {k: Path(getattr(args, k)).resolve() for k in ARMS}
    assert args.groups >= 1 and args.answers >= 2 and 0 < args.prompt_ratio < 1
    assert min(args.warmup, args.steps, args.rounds) > 0
    failures = []
    cases = create_cases()
    compare_sources(roots.values())
    required = scratch_estimate(cases)
    emit("config", args=vars(args), cases=cases, scratch_estimate_bytes=required)
    history = []
    reference = None
    pids = set()
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="grpo-") as tmp:
        folder = Path(tmp).resolve()
        available = shutil.disk_usage(folder).free
        assert available > required + 2**26, (
            available,
            required,
            "Use fewer cases or change --scratch",
        )
        for wave in range(args.rounds):
            records = {arm: [None] for arm in ARMS}
            for first, group in batches(cases):
                for arm in ARMS if wave % 2 == 0 else ARMS[::-1]:
                    launched = execute(roots[arm], arm, wave, folder, group, first)
                    env = compare_environment(launched)
                    if reference is None:
                        reference = env
                    assert reference == env, (reference, env)
                    workers = launched[0]["pids"]
                    assert len(set(workers)) == args.gpus and pids.isdisjoint(workers)
                    pids.update(workers)
                    records[arm].extend(launched[1:-1])
                for idx, case in enumerate(group, start=first):
                    for failure in verify_pair(
                        records["base"], records["head"], idx, case, wave
                    ):
                        failures.append({"index": idx, "round": wave, **failure})
                assert not list(folder.glob("state.*"))
            history.append(records)
    if failures:
        emit(
            "threshold_failure", comparison="AA" if args.aa else "AB", failures=failures
        )
        sys.exit(3)
    if not args.cpu_smoke and not args.aa:
        summarize(history, cases)
    mode = (
        "CPU smoke only"
        if args.cpu_smoke
        else ("CUDA A/A diagnostic" if args.aa else "CUDA FSDP1 GRPO")
    )
    emit("completed", mode=mode, gpus=args.gpus)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--base", required=True)
    p.add_argument("--head")
    p.add_argument(
        "--aa",
        action="store_true",
        help="Run the same baseline twice with independent processes and no performance claim.",
    )
    p.add_argument(
        "--math-check",
        action="store_true",
        help="Restrict only the untimed parity step to the math SDPA backend.",
    )
    p.add_argument(
        "--isolate-cases",
        action="store_true",
        help="Start fresh distributed workers per case and arm, pairing AB then BA within each case.",
    )
    p.add_argument("--scratch")
    p.add_argument("--gpus", type=int, choices=[1, 2], default=1)
    p.add_argument("--models", default="qwen3,llama")
    p.add_argument("--tokens", default="1024,4096")
    p.add_argument("--groups", type=int, default=2)
    p.add_argument("--answers", type=int, default=4)
    p.add_argument("--prompt-ratio", type=float, default=1 / 3)
    p.add_argument("--uneven", action="store_true")
    p.add_argument("--inner", choices=("auto", "sdpa", "fa2"), default="auto")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--rounds", type=int)
    p.add_argument("--seed", type=int, default=7331)
    p.add_argument("--min-free-gib", type=float, default=18)
    p.add_argument(
        "--expect-fused-adamw",
        action="store_true",
        help="On CUDA, verify the native foreach to fused AdamW dispatch and identical LCE shapes.",
    )
    p.add_argument("--cpu-smoke", action="store_true")
    args = p.parse_args()
    if args.aa:
        if args.head or args.expect_fused_adamw or args.rounds not in (None, 1):
            p.error(
                "A/A requires only --base and one pair, without --expect-fused-adamw"
            )
        args.head = args.base
        args.rounds = 1
    elif not args.head:
        p.error("A/B requires --head")
    elif args.rounds is None:
        args.rounds = 2
    if args.math_check and args.inner != "sdpa":
        p.error(
            "--math-check requires --inner sdpa so both timed arms always use native SDPA dispatch"
        )
    run()
