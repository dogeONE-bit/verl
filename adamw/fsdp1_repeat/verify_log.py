"""Offline replay of SP1 validation and timing arithmetic.

Pass one full invocation per log. Status 0 indicates a complete log satisfying
the original checks. Status 3 indicates a real threshold failure captured in
an otherwise complete log. Status 1 indicates missing or inconsistent evidence.
CPU smoke logs are rejected unless --allow-cpu-smoke is set explicitly.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_grpo as bench


def sha(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)


def finite(kv):
    result = dict(kv)
    assert len(result) == len(kv), "duplicate JSON field"
    for x in result.values():
        if isinstance(x, float):
            assert math.isfinite(x)
    return result


def reject(x):
    raise ValueError(f"nonfinite JSON constant {x}")


def read(path):
    raw = path.read_bytes()
    records = []
    for i, line in enumerate(raw.decode().splitlines(), 1):
        assert "Traceback (most recent call last)" not in line, f"traceback line {i}"
        if line.startswith("SP1 "):
            records.append(
                json.loads(line[4:], object_pairs_hook=finite, parse_constant=reject)
            )
    assert records, "missing SP1 records"
    return iter(records), bench.digest(raw)


def take(stream, kind, **keys):
    record = next(stream, None)
    assert record is not None, f"truncated log before {kind}"
    assert record["event"] == kind, (record["event"], kind)
    for k, v in keys.items():
        assert record[k] == v, (k, record[k], v)
    return record


def check_source(raw, args, root):
    scripts = {
        f.name: bench.digest(f.read_bytes())
        for f in (bench.ROOT / "run_grpo.py", bench.ROOT / "worker.py")
    }
    assert raw["scripts"] == scripts, "worker or controller script hash mismatch"
    assert sha(raw["base_sha256"]) and sha(raw["head_sha256"])
    if args.aa:
        assert (
            args.rounds == 1 and not args.expect_fused_adamw and args.base == args.head
        )
        assert not raw["changed"] and raw["base_sha256"] == raw["head_sha256"]
    elif not args.cpu_smoke:
        assert args.rounds >= 2, "at least AB and BA required for performance"
        assert raw["changed"] and raw["base_sha256"] != raw["head_sha256"]
        if args.expect_fused_adamw:
            assert set(raw["changed"]) == {
                "verl/workers/engine/fsdp/transformer_impl.py"
            }, "unrelated actor changes"
    if root:
        with patch.object(bench, "emit") as out:
            bench.compare_sources(
                [root / Path(getattr(args, arm)).name for arm in bench.ARMS]
            )
            assert (
                out.call_count == 1
                and {"event": "sources", **out.call_args.kwargs} == raw
            ), "checkout mismatch"


def validate_launch(stream, arm, wave, args, cases, first, pids):
    launch = take(stream, "launch", arm=arm, round=wave, first=first, count=len(cases))
    assert Path(launch["command"][-1]).name == f"{arm}-{wave}-{first}.json"
    assert f"--nproc-per-node={args.gpus}" in launch["command"]
    setup = take(stream, "setup", arm=arm, round=wave)
    workers = setup["pids"]
    assert len(workers) == len(set(workers)) == args.gpus and pids.isdisjoint(workers)
    assert all(isinstance(pid, int) and pid > 0 for pid in workers)
    pids.update(workers)
    assert Path(setup["source"]).name == Path(getattr(args, arm)).name
    assert setup["lr"] == 1e-6 and setup["checkpoint"] and setup["loss"] == "vanilla"
    assert len(setup["devices"]) == args.gpus
    if not args.cpu_smoke:
        assert setup["resolved_backend"] == "tilelang"
        assert len({x["bus"].lower() for x in setup["devices"]}) == args.gpus
        for n, d in enumerate(setup["devices"]):
            assert (
                d["rank"] == n
                and re.fullmatch("[a-f0-9]{32}", d["uuid"])
                and int(d["uuid"], 16)
            )
            assert re.fullmatch(
                r"[a-fA-F0-9]{4,8}:[a-fA-F0-9]{2}:[a-fA-F0-9]{2}\.[0-7]", d["bus"]
            )
            assert d["nccl"][0] >= 2 and d["free"] >= args.min_free_gib * 2**30
    records = [setup]
    for idx, case in enumerate(cases, start=first):
        keys = {"arm": arm, "round": wave, "index": idx}
        c = take(stream, "case", **keys)
        check = take(stream, "check", **keys)
        timed = take(stream, "cpu_smoke_only" if args.cpu_smoke else "timed", **keys)
        records.extend([c, check, timed])
        for rank, shard in enumerate(c["by_rank"]):
            assert (
                shard["rank"] == rank
                and shard["local_params"] * args.gpus == c["params"]
            )
            assert sha(shard["initial_weights_sha256"]) and sha(shard["fixture_sha256"])
            assert sum(shard["lengths"]) == case["tokens"] - int(not case["uniform"])
            assert (
                len(shard["lengths"]) == len(shard["uid"]) == args.groups * args.answers
            )
            row = check["by_rank"][rank]
            assert (
                sha(row["pre_optimizer_gradient_sha256"])
                and row["grad_norm"] > 0
                and row["old_entropy"] > 0
            )
            if not args.cpu_smoke:
                assert [x["phase"] for x in row["tilelang"]] == ["old", "actor"]
                for call in row["tilelang"]:
                    assert (
                        call["vocab"] == case["vocab"]
                        and call["hidden"] == case["hidden"]
                    )
                    assert call["rows"] == sum(shard["lengths"])
                d = timed["by_rank"][rank]
                assert len(d["ms"]) == args.steps and all(
                    math.isfinite(x) and x > 0 for x in d["ms"]
                )
                assert 0 < d["start_bytes"] <= d["peak_bytes"] <= d["reserved_bytes"]
                assert d["wall_ms"] > 0
            if wave == 0:
                for value in row["checks"].values():
                    assert sha(value["sha256"]) and value["ref_norm"] >= 0
                    if arm == "head":
                        assert value["max_abs"] >= 0 and value["rel_l2"] >= 0
                        if value["sha256"] == value["ref_sha256"]:
                            assert value["max_abs"] == value["rel_l2"] == 0
                assert row["checks"]["gradients"]["ref_norm"] > 0
    records.append(take(stream, "done", arm=arm, round=wave, cpu_smoke=args.cpu_smoke))
    return records


def verify(path, options):
    stream, digest = read(path)
    src = take(stream, "sources")
    config = take(stream, "config")
    args = bench.args = SimpleNamespace(**config["args"])
    assert options.allow_cpu_smoke or not args.cpu_smoke, (
        "CPU smoke is not CUDA evidence"
    )
    assert args.gpus in (1, 2) and min(args.steps, args.rounds, args.warmup) > 0
    if not args.cpu_smoke:
        assert args.steps >= 12, "need at least 12 measured learner steps per arm"
    check_source(src, args, options.source_dir)
    cases = bench.create_cases()
    assert (
        cases == config["cases"]
        and bench.scratch_estimate(cases) == config["scratch_estimate_bytes"]
    )
    pids = set()
    common = None
    history = []
    violations = []
    reports = []
    for wave in range(args.rounds):
        pair = {arm: [None] for arm in bench.ARMS}
        for first, group in bench.batches(cases):
            for arm in bench.ARMS if wave % 2 == 0 else bench.ARMS[::-1]:
                records = validate_launch(stream, arm, wave, args, group, first, pids)
                env = bench.compare_environment(records)
                if common is None:
                    common = env
                assert common == env, "changed launch environment"
                pair[arm].extend(records[1:-1])
            for idx, case in enumerate(group, start=first):
                with patch.object(bench, "emit") as capture:
                    bad = bench.verify_pair(pair["base"], pair["head"], idx, case, wave)
                assert capture.call_count == 1
                trajectory = take(stream, "trajectory")
                assert trajectory == {
                    "event": "trajectory",
                    **capture.call_args.kwargs,
                }, "trajectory arithmetic mismatch"
                violations.extend({"index": idx, "round": wave, **x} for x in bad)
                if wave:
                    for arm in bench.ARMS:
                        assert (
                            history[0][arm][1 + 3 * idx]["by_rank"]
                            == pair[arm][1 + 3 * idx]["by_rank"]
                        ), "replay changed"
                reports.append(
                    {
                        "index": idx,
                        "round": wave,
                        "errors": trajectory["max_abs_by_rank"],
                    }
                )
        history.append(pair)
    summaries = []
    if violations:
        take(
            stream,
            "threshold_failure",
            comparison="AA" if args.aa else "AB",
            failures=violations,
        )
    else:
        if not args.cpu_smoke and not args.aa:
            with patch.object(bench, "emit") as capture:
                bench.summarize(history, cases)
            for call in capture.call_args_list:
                observed = take(stream, "summary")
                assert observed == {"event": "summary", **call.kwargs}, (
                    "timing arithmetic mismatch"
                )
                summaries.append(observed)
        mode = (
            "CPU smoke only"
            if args.cpu_smoke
            else ("CUDA A/A diagnostic" if args.aa else "CUDA FSDP1 GRPO")
        )
        take(stream, "completed", mode=mode, gpus=args.gpus)
    assert next(stream, None) is None, "multiple runs or trailing records"
    result = {
        "log": str(path),
        "sha256": digest,
        "cpu_smoke": args.cpu_smoke,
        "isolated_cases": args.isolate_cases,
        "distinct_workers": len(pids),
        "comparison": "AA" if args.aa else "AB",
        "check_sdpa": "math" if args.math_check else "native",
        "trajectories": reports,
        "threshold_violations": violations,
        "summaries": summaries,
        "checkout_hashes_checked": bool(options.source_dir),
    }
    print(json.dumps(result, allow_nan=False))
    return 3 if violations else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Optional local directory containing the original source snapshots",
    )
    parser.add_argument("--allow-cpu-smoke", action="store_true")
    opts = parser.parse_args()
    if not __debug__:
        parser.error("assertions required")
    statuses = []
    for log in opts.logs:
        try:
            statuses.append(verify(log, opts))
        except (
            OSError,
            KeyError,
            ValueError,
            AssertionError,
            AttributeError,
            ArithmeticError,
            IndexError,
            TypeError,
        ) as e:
            print(f"REJECT {log}: {e!r}", file=sys.stderr)
            statuses.append(1)
    sys.exit(1 if 1 in statuses else max(statuses))
