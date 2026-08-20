"""Synthetic workload generator for the batching simulator.

Produces the kinds of traffic that make scheduling interesting:
  * Poisson arrivals (exponential inter-arrival times);
  * mixed prompt lengths: a lognormal body plus an optional slice of ~4k-token
    prompts (the ones that force chunked prefill under a tight token budget);
  * high-variance output lengths: mostly short answers with a long-generation
    minority. This variance is exactly why static batching wastes slots -- a
    fixed batch runs at the pace of its longest member;
  * optional bursts of long-context requests (traffic spikes), used to stress
    the KV block pool in the preemption experiment.

Note: draws are made conditionally (a mask is only sampled when its fraction
is > 0), so the random stream -- and therefore the base traffic -- is stable
when a feature is disabled.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from scheduler import Request


def generate_workload(
    num_requests: int = 160,
    arrival_rate: float = 10.0,
    seed: int = 42,
    prompt_mean: float = 256.0,
    prompt_sigma: float = 1.0,
    prompt_clip: Tuple[int, int] = (16, 3000),
    long_prompt_frac: float = 0.10,
    long_prompt_range: Tuple[int, int] = (3800, 4300),
    output_range: Tuple[int, int] = (4, 64),
    long_output_frac: float = 0.30,
    long_output_range: Tuple[int, int] = (256, 768),
    burst_times: Sequence[float] = (),
    burst_size: int = 6,
    burst_prompt_len: int = 4200,
    burst_output_len: int = 48,
) -> List[Request]:
    """Return a fresh list of Request objects (deterministic for a given seed)."""
    rng = np.random.default_rng(seed)
    n = num_requests

    inter_arrival = rng.exponential(1.0 / arrival_rate, size=n)
    arrivals = np.cumsum(inter_arrival)

    # Prompt lengths: lognormal body ...
    prompts = rng.lognormal(mean=np.log(prompt_mean), sigma=prompt_sigma, size=n)
    prompts = np.clip(prompts, *prompt_clip).astype(int)
    # ... with an optional slice of ~4k prompts mixed in.
    if long_prompt_frac > 0:
        mask = rng.random(n) < long_prompt_frac
        prompts[mask] = rng.integers(*long_prompt_range, size=int(mask.sum()))

    # Output lengths: short-answer majority, optional long-generation minority.
    outputs = rng.integers(*output_range, size=n)
    if long_output_frac > 0:
        mask = rng.random(n) < long_output_frac
        outputs[mask] = rng.integers(*long_output_range, size=int(mask.sum()))

    requests = [
        Request(
            req_id=i,
            arrival_time=float(arrivals[i]),
            prompt_len=int(prompts[i]),
            output_len=int(outputs[i]),
        )
        for i in range(n)
    ]

    # Optional bursts: a cluster of long-context requests landing together.
    req_id = n
    for burst_t in burst_times:
        for j in range(burst_size):
            requests.append(
                Request(
                    req_id=req_id,
                    arrival_time=float(burst_t + 0.05 * j),
                    prompt_len=burst_prompt_len,
                    output_len=burst_output_len,
                )
            )
            req_id += 1
    return requests


def describe_workload(requests: List[Request]) -> str:
    prompts = np.array([r.prompt_len for r in requests])
    outputs = np.array([r.output_len for r in requests])
    span = max(r.arrival_time for r in requests)
    return (
        f"{len(requests)} requests over {span:.1f}s | "
        f"prompt tokens: mean {prompts.mean():.0f}, max {prompts.max()} | "
        f"output tokens: mean {outputs.mean():.0f}, max {outputs.max()}, "
        f"std {outputs.std():.0f}"
    )
