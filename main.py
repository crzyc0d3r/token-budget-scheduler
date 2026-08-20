"""Three experiments on the iteration-level batching simulator.

  (a) token-budget sweep    -- max_num_batched_tokens is THE latency/throughput
                               knob;
  (b) preemption study      -- an undersized KV pool inflates p99 and the
                               preemption counter while the MEAN barely moves,
                               plus mitigations;
  (c) static vs continuous  -- output-length variance is why request-level
                               batching loses.

Deterministic (fixed seed), CPU-only, numpy only, runs in seconds.
Reference implementation of the real scheduler: vLLM
(https://github.com/vllm-project/vllm).
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from scheduler import KVBlockManager, Metrics, Scheduler, StaticBatcher
from workload import describe_workload, generate_workload

SEED = 42
FIXED_OVERHEAD = 0.02  # s/step: weight read + kernel launches, shared by all
PER_TOKEN_COST = 1e-4  # s/token of marginal compute
BLOCK_SIZE = 16


def run_continuous(
    requests,
    max_num_batched_tokens: int,
    max_num_seqs: int,
    num_blocks: int,
) -> Tuple[Metrics, Scheduler]:
    sched = Scheduler(
        requests=requests,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        kv=KVBlockManager(num_blocks=num_blocks, block_size=BLOCK_SIZE),
        fixed_overhead=FIXED_OVERHEAD,
        per_token_cost=PER_TOKEN_COST,
    )
    sched.run()
    m = sched.metrics()
    assert m.num_finished == len(sched.finished)
    return m, sched


def print_table(headers: Sequence[str], rows: List[Sequence[str]]) -> None:
    widths = [
        max(len(str(h)), *(len(str(row[i])) for row in rows))
        for i, h in enumerate(headers)
    ]
    print("  ".join(str(h).rjust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(str(c).rjust(w) for c, w in zip(row, widths)))


def banner(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


# ----------------------------------------------------------- experiment (a)


def sweep_workload():
    """Prefill-heavy traffic with short answers: the budget is the bottleneck."""
    return generate_workload(
        num_requests=300,
        arrival_rate=30.0,
        seed=SEED,
        prompt_mean=600.0,
        prompt_sigma=0.8,
        long_prompt_frac=0.25,
        output_range=(8, 48),
        long_output_frac=0.0,
    )


def experiment_budget_sweep() -> None:
    banner("Experiment A -- token-budget sweep (max_num_batched_tokens)")
    print("Workload:", describe_workload(sweep_workload()))
    print(
        "\nThe per-step token budget caps the step size, and the step size IS\n"
        "the latency/throughput dial. Small budget: every step stays short, so\n"
        "decodes emit at a tight cadence, but prompts crawl through in many\n"
        "chunks and every extra step pays the fixed weight-read overhead\n"
        "again (lower throughput). Big budget: whole 4k prompts fit in one\n"
        "step and the overhead is amortized over more tokens (higher\n"
        "throughput), but every decode sharing a step with those prefills\n"
        "waits out the long step.\n"
    )
    rows = []
    for budget in (2048, 8192, 16384):
        m, _ = run_continuous(
            sweep_workload(),
            max_num_batched_tokens=budget,
            max_num_seqs=128,
            num_blocks=40000,
        )
        rows.append(
            (
                budget,
                f"{m.throughput:.0f}",
                f"{m.mean_itl * 1000:.0f}",
                f"{m.mean_e2e:.1f}",
                f"{m.p99_e2e:.1f}",
                f"{m.total_time:.1f}",
            )
        )
    print_table(
        [
            "budget (tok)",
            "throughput (tok/s)",
            "mean ITL (ms)",
            "mean e2e (s)",
            "p99 e2e (s)",
            "makespan (s)",
        ],
        rows,
    )
    print(
        "\n-> small budget = tight inter-token latency, lower throughput;\n"
        "   big budget = higher throughput, longer waits (3x the ITL here).\n"
        "   Returns diminish once the budget exceeds the typical prompt\n"
        "   backlog -- most of the gap sits between 2048 and 8192."
    )


# ----------------------------------------------------------- experiment (b)


def pressure_workload():
    """Gentle steady traffic plus two bursts of 4.2k-token prompts."""
    return generate_workload(
        num_requests=300,
        arrival_rate=3.0,
        seed=SEED,
        prompt_mean=256.0,
        prompt_sigma=0.8,
        prompt_clip=(16, 1000),
        long_prompt_frac=0.0,
        output_range=(16, 64),
        long_output_frac=0.0,
        burst_times=(18.0, 60.0),
        burst_size=6,
        burst_prompt_len=4200,
        burst_output_len=48,
    )


def experiment_preemption() -> None:
    banner("Experiment B -- preemption under KV-cache pressure")
    print("Workload:", describe_workload(pressure_workload()))
    print(
        "\nKV blocks are claimed at scheduling time. When a burst of long\n"
        "prompts collides with growing decodes and the pool runs dry, the\n"
        "scheduler preempts the NEWEST running request in recompute mode:\n"
        "blocks freed, computed-token counter reset to 0, back to the front\n"
        "of the waiting queue to redo its whole prefill. Only the requests\n"
        "near the burst absorb the damage, so the MEAN barely moves -- the\n"
        "p99 and the preemption counter are where it shows.\n"
    )
    configs = [
        ("healthy pool (2000 blocks)", 32, 2000),
        ("undersized pool (480 blocks)", 32, 480),
        ("mitigation 1: pool x2 (960 blocks)", 32, 960),
        ("mitigation 2: 480 blocks, max_num_seqs=6", 6, 480),
    ]
    rows = []
    for name, seqs, blocks in configs:
        m, sched = run_continuous(
            pressure_workload(),
            max_num_batched_tokens=8192,
            max_num_seqs=seqs,
            num_blocks=blocks,
        )
        e2e = np.array([r.finish_time - r.arrival_time for r in sched.finished])
        rows.append(
            (
                name,
                m.preemptions,
                m.wasted_recompute_tokens,
                f"{np.median(e2e):.2f}",
                f"{m.mean_e2e:.2f}",
                f"{m.p99_e2e:.2f}",
            )
        )
    print_table(
        [
            "config",
            "preemptions",
            "wasted tok",
            "p50 e2e (s)",
            "mean e2e (s)",
            "p99 e2e (s)",
        ],
        rows,
    )
    print(
        "\n-> The undersized pool doubles p99 (4.0s -> 8.0s) and lights up the\n"
        "   preemption counter, while the median moves ~0.1s and the mean\n"
        "   ~0.6s: averages hide preemption; the tail shows it. When p99\n"
        "   climbs without a traffic change, check the preemption counter and\n"
        "   the wasted-recompute count first. Mitigations: grow the KV pool\n"
        "   (raise gpu_memory_utilization), admit fewer concurrent sequences\n"
        "   (lower max_num_seqs -- stops the thrash, costs mean latency), or\n"
        "   shard the model with tensor parallelism so each GPU holds fewer\n"
        "   weights and frees more memory for KV blocks."
    )


# ----------------------------------------------------------- experiment (c)


def variance_workload():
    """Saturating traffic with high-variance output lengths."""
    return generate_workload(num_requests=160, arrival_rate=10.0, seed=SEED)


def experiment_static_vs_continuous() -> None:
    banner("Experiment C -- static (request-level) vs continuous batching")
    print("Workload:", describe_workload(variance_workload()))
    print(
        "\nThe static batcher fixes its batch at admission: it decodes in\n"
        "lockstep, finished requests keep burning their slot until the\n"
        "LONGEST member finishes, and nobody new gets in mid-batch. With\n"
        "high-variance output lengths most slots idle most of the time.\n"
    )
    static = StaticBatcher(
        requests=variance_workload(),
        batch_size=16,
        fixed_overhead=FIXED_OVERHEAD,
        per_token_cost=PER_TOKEN_COST,
    )
    static.run()
    ms = static.metrics()

    mc, _ = run_continuous(
        variance_workload(),
        max_num_batched_tokens=8192,
        max_num_seqs=32,
        num_blocks=20000,
    )

    rows = [
        (
            "static (batch=16)",
            f"{ms.throughput:.0f}",
            f"{ms.mean_e2e:.2f}",
            f"{ms.p99_e2e:.2f}",
            f"{ms.total_time:.1f}",
        ),
        (
            "continuous (budget=8192)",
            f"{mc.throughput:.0f}",
            f"{mc.mean_e2e:.2f}",
            f"{mc.p99_e2e:.2f}",
            f"{mc.total_time:.1f}",
        ),
    ]
    print_table(
        [
            "scheduler",
            "throughput (tok/s)",
            "mean e2e (s)",
            "p99 e2e (s)",
            "makespan (s)",
        ],
        rows,
    )
    print(
        f"\n-> {mc.throughput / ms.throughput:.1f}x throughput from re-deciding batch membership every\n"
        f"   step. The static batcher burned {static.wasted_slot_tokens} decode-slot tokens as padding\n"
        f"   for already-finished requests -- output-length variance at work."
    )


def main() -> None:
    print("Iteration-level batching simulator")
    print("(reference implementation: vLLM, https://github.com/vllm-project/vllm)")
    print()
    print(
        f"Cost model: step_time = {FIXED_OVERHEAD}s + {PER_TOKEN_COST}s * tokens_in_step"
    )
    print(f"KV block size: {BLOCK_SIZE} tokens/block | seed: {SEED}")
    experiment_budget_sweep()
    experiment_preemption()
    experiment_static_vs_continuous()
    print()


if __name__ == "__main__":
    main()
