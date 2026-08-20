"""Discrete-time simulator of iteration-level (continuous) batching in LLM serving.

Models the scheduler step of a modern serving engine. Reference implementation:
vLLM (https://github.com/vllm-project/vllm), in particular its V1 scheduler,
where prefill and decode are treated uniformly as "tokens to compute" and batch
membership is re-decided before every forward pass.

Key ideas modeled here:
  * A per-step token budget (`max_num_batched_tokens`) and a concurrency cap
    (`max_num_seqs`).
  * Uniform token handout: a fresh 4096-token prompt asks for 4096 tokens, a
    mid-generation request asks for 1 -- same line of code. Chunked prefill
    falls out naturally when the budget cannot fit a whole prompt.
  * KV-cache blocks are claimed at SCHEDULING time (reserved while deciding,
    not after the forward pass).
  * Recompute-mode preemption: when the block pool runs dry, the newest
    running request is evicted, its blocks freed, its computed-token counter
    reset to zero, and it is pushed to the FRONT of the waiting queue. It must
    redo its whole prefill when readmitted.

Everything is CPU-only and deterministic. The "forward pass" is a cost model:
    step_time = fixed_overhead + per_token_cost * tokens_in_step
The fixed overhead stands in for the cost that is shared by every token in the
step (reading the model weights once, kernel launches, scheduling itself).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class RequestState(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Request:
    """One inference request as the scheduler sees it.

    `output_len` is the true total number of output tokens the request will
    produce. The scheduler never reads it directly while scheduling -- it only
    learns a request is done when the emission logic hits the stop condition,
    which mirrors how a serving engine cannot know generation length upfront.
    """

    req_id: int
    arrival_time: float
    prompt_len: int
    output_len: int

    # Scheduler-visible progress counters.
    num_computed_tokens: int = 0  # tokens whose KV has been computed
    num_tokens: int = 0  # current target: prompt_len + tokens emitted so far

    state: RequestState = RequestState.WAITING

    # Bookkeeping for metrics.
    first_token_time: Optional[float] = None
    finish_time: Optional[float] = None
    token_times: List[float] = field(default_factory=list)
    num_preemptions: int = 0

    def __post_init__(self) -> None:
        self.num_tokens = self.prompt_len

    @property
    def num_output_tokens(self) -> int:
        return len(self.token_times)

    @property
    def remaining_tokens(self) -> int:
        """Tokens still to compute to reach the current target."""
        return self.num_tokens - self.num_computed_tokens

    @property
    def is_decode(self) -> bool:
        """True once prefill (or re-prefill) is done and it needs 1 token/step."""
        return self.remaining_tokens == 1 and self.num_computed_tokens >= self.prompt_len

    def __hash__(self) -> int:  # so requests can key dicts
        return self.req_id

    def __eq__(self, other: object) -> bool:
        return self is other


class KVBlockManager:
    """Fixed pool of KV-cache blocks, each holding `block_size` tokens.

    Blocks are claimed while the scheduler is deciding what to run (before the
    forward pass) and released when a request finishes or is preempted.
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks = num_blocks
        self._held: Dict[int, int] = {}  # req_id -> blocks held

    def blocks_held(self, req: Request) -> int:
        return self._held.get(req.req_id, 0)

    def blocks_needed(self, req: Request, total_tokens: int) -> int:
        """Extra blocks needed to cover `total_tokens` tokens of KV for `req`."""
        target = math.ceil(total_tokens / self.block_size)
        return max(0, target - self.blocks_held(req))

    def try_claim(self, req: Request, total_tokens: int) -> bool:
        """Claim blocks so `req` can hold KV for `total_tokens` tokens.

        Returns False (claiming nothing) if the pool cannot supply them.
        """
        needed = self.blocks_needed(req, total_tokens)
        if needed > self.free_blocks:
            return False
        self.free_blocks -= needed
        self._held[req.req_id] = self.blocks_held(req) + needed
        return True

    def release(self, req: Request) -> None:
        self.free_blocks += self._held.pop(req.req_id, 0)

    @property
    def used_blocks(self) -> int:
        return self.num_blocks - self.free_blocks


@dataclass
class Metrics:
    num_finished: int
    total_time: float
    output_tokens: int
    throughput: float  # output tokens / second
    mean_e2e: float
    p99_e2e: float
    mean_itl: float  # mean inter-token latency
    preemptions: int
    wasted_recompute_tokens: int


class Scheduler:
    """Iteration-level scheduler: batch membership is re-decided every step.

    The step() method implements the four-phase loop:
      (a) fix the budget (max_num_batched_tokens, max_num_seqs);
      (b) RUNNING requests claim budget first, decode tokens before prefill
          tokens, chunking any prefill that does not fit;
      (c) claim KV blocks for the tokens just assigned, preempting the newest
          running request (recompute mode) if the pool cannot supply them;
      (d) leftover budget admits WAITING requests.
    Then the cost model advances the clock and caught-up requests emit a token.
    """

    def __init__(
        self,
        requests: List[Request],
        max_num_batched_tokens: int,
        max_num_seqs: int,
        kv: KVBlockManager,
        fixed_overhead: float = 0.02,
        per_token_cost: float = 1e-4,
    ) -> None:
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_num_seqs = max_num_seqs
        self.kv = kv
        self.fixed_overhead = fixed_overhead
        self.per_token_cost = per_token_cost

        self.pending: deque[Request] = deque(
            sorted(requests, key=lambda r: r.arrival_time)
        )
        self.waiting: deque[Request] = deque()
        self.running: List[Request] = []
        self.finished: List[Request] = []

        self.clock = 0.0
        self.total_steps = 0
        self.total_cumulative_preemption_cnt = 0
        self.wasted_recompute_tokens = 0

    # ------------------------------------------------------------------ utils

    def _admit_arrivals(self) -> None:
        while self.pending and self.pending[0].arrival_time <= self.clock:
            req = self.pending.popleft()
            req.state = RequestState.WAITING
            self.waiting.append(req)

    def _preempt_newest(self) -> Request:
        """Recompute-mode preemption of the most recently admitted request.

        All its blocks are freed and its computed-token counter is reset, so
        the whole prefill (plus already-emitted output tokens) must be redone
        when it is readmitted. It goes to the FRONT of the waiting queue so it
        is the first to come back.
        """
        victim = self.running.pop()  # newest = last admitted
        self.kv.release(victim)
        self.wasted_recompute_tokens += victim.num_computed_tokens
        victim.num_computed_tokens = 0
        victim.state = RequestState.WAITING
        victim.num_preemptions += 1
        self.waiting.appendleft(victim)
        self.total_cumulative_preemption_cnt += 1
        return victim

    def _finish(self, req: Request) -> None:
        req.state = RequestState.FINISHED
        req.finish_time = self.clock
        self.kv.release(req)
        self.running.remove(req)
        self.finished.append(req)

    # ------------------------------------------------------------------- step

    def step(self) -> bool:
        """Run one scheduling step. Returns False when no progress is possible."""
        self._admit_arrivals()
        if not self.running and not self.waiting:
            if not self.pending:
                return False  # everything finished
            # Idle: jump to the next arrival.
            self.clock = self.pending[0].arrival_time
            self._admit_arrivals()

        # (a) Fix the budget for this step.
        budget = self.max_num_batched_tokens
        scheduled: Dict[Request, int] = {}

        # (b) RUNNING requests claim budget first. The handout is uniform for
        # prefill and decode -- same line of code -- but the budget is filled
        # with pending DECODE tokens first, then the remainder goes to
        # prefills (chunking any prefill that does not fit).
        decodes = [r for r in self.running if r.is_decode]
        prefills = [r for r in self.running if not r.is_decode]
        for req in decodes + prefills:
            if budget <= 0:
                break
            if req.state is not RequestState.RUNNING:
                continue  # was preempted while we handled an earlier request
            # Uniform handout: a fresh 4096-token prompt asks for 4096 tokens,
            # a mid-generation request asks for 1.
            num_new = min(req.remaining_tokens, budget)
            if num_new <= 0:
                continue
            # (c) Claim KV blocks for the tokens just assigned -- at
            # scheduling time. If the pool cannot supply them, preempt the
            # newest running request and retry.
            preempted_self = False
            while not self.kv.try_claim(req, req.num_computed_tokens + num_new):
                victim = self._preempt_newest()
                budget += scheduled.pop(victim, 0)  # refund its tokens
                if victim is req:
                    preempted_self = True
                    break
            if preempted_self:
                continue
            scheduled[req] = num_new
            budget -= num_new

        # (d) Leftover budget admits WAITING requests (respecting max_num_seqs
        # and KV availability). No preemption on behalf of waiting requests.
        while self.waiting and budget > 0 and len(self.running) < self.max_num_seqs:
            req = self.waiting[0]
            num_new = min(req.remaining_tokens, budget)
            if num_new <= 0:
                break
            if not self.kv.try_claim(req, req.num_computed_tokens + num_new):
                break  # pool cannot host even the first chunk right now
            self.waiting.popleft()
            req.state = RequestState.RUNNING
            self.running.append(req)
            scheduled[req] = num_new
            budget -= num_new

        tokens_in_step = sum(scheduled.values())
        if tokens_in_step == 0:
            if self.pending:
                # Nothing runnable right now; skip ahead to the next arrival.
                self.clock = max(self.clock, self.pending[0].arrival_time)
                return True
            if self.waiting or self.running:
                raise RuntimeError(
                    "Scheduler stalled: KV pool too small to host any request. "
                    "Increase num_blocks or block_size."
                )
            return False

        # Forward pass cost model: the fixed weight-read overhead is shared by
        # everything in the step, each token adds a marginal cost.
        step_time = self.fixed_overhead + self.per_token_cost * tokens_in_step
        self.clock += step_time
        self.total_steps += 1

        # Apply progress; every request that has caught up with its target
        # emits one token (num_tokens += 1), finishing when output_len is hit.
        for req, num_new in scheduled.items():
            req.num_computed_tokens += num_new
            if req.num_computed_tokens == req.num_tokens:
                if req.first_token_time is None:
                    req.first_token_time = self.clock
                req.token_times.append(self.clock)
                if req.num_output_tokens >= req.output_len:
                    self._finish(req)
                else:
                    req.num_tokens += 1
        return True

    # -------------------------------------------------------------------- run

    def run(self, max_steps: int = 2_000_000) -> None:
        for _ in range(max_steps):
            if not self.step():
                break
        else:
            raise RuntimeError("Simulation did not converge within max_steps.")

    def metrics(self) -> Metrics:
        return compute_metrics(
            self.finished,
            total_time=self.clock,
            preemptions=self.total_cumulative_preemption_cnt,
            wasted_recompute_tokens=self.wasted_recompute_tokens,
        )


def compute_metrics(
    finished: List[Request],
    total_time: float,
    preemptions: int = 0,
    wasted_recompute_tokens: int = 0,
) -> Metrics:
    import numpy as np

    e2e = np.array([r.finish_time - r.arrival_time for r in finished])
    itl: List[float] = []
    for r in finished:
        if len(r.token_times) > 1:
            itl.extend(
                b - a for a, b in zip(r.token_times[:-1], r.token_times[1:])
            )
    output_tokens = sum(r.num_output_tokens for r in finished)
    return Metrics(
        num_finished=len(finished),
        total_time=total_time,
        output_tokens=output_tokens,
        throughput=output_tokens / total_time if total_time > 0 else 0.0,
        mean_e2e=float(e2e.mean()) if len(e2e) else 0.0,
        p99_e2e=float(np.percentile(e2e, 99)) if len(e2e) else 0.0,
        mean_itl=float(np.mean(itl)) if itl else 0.0,
        preemptions=preemptions,
        wasted_recompute_tokens=wasted_recompute_tokens,
    )


class StaticBatcher:
    """Request-level (static) batching baseline.

    A batch of up to `batch_size` requests is formed from whatever has arrived,
    prefilled together, then decoded in lockstep. The batch shape is fixed:
    requests that finish early keep occupying (and paying for) their slot until
    the LONGEST member of the batch is done, and no new request can be admitted
    mid-batch. This is exactly the waste that iteration-level batching removes.
    """

    def __init__(
        self,
        requests: List[Request],
        batch_size: int,
        fixed_overhead: float = 0.02,
        per_token_cost: float = 1e-4,
    ) -> None:
        self.queue: deque[Request] = deque(
            sorted(requests, key=lambda r: r.arrival_time)
        )
        self.batch_size = batch_size
        self.fixed_overhead = fixed_overhead
        self.per_token_cost = per_token_cost
        self.finished: List[Request] = []
        self.clock = 0.0
        self.wasted_slot_tokens = 0  # padded decode slots for finished members

    def run(self) -> None:
        while self.queue:
            if self.queue[0].arrival_time > self.clock:
                self.clock = self.queue[0].arrival_time
            batch: List[Request] = []
            while (
                self.queue
                and len(batch) < self.batch_size
                and self.queue[0].arrival_time <= self.clock
            ):
                batch.append(self.queue.popleft())

            # Prefill every prompt in the batch together; each request emits
            # its first token at the end of the prefill pass.
            prefill_tokens = sum(r.prompt_len for r in batch)
            self.clock += self.fixed_overhead + self.per_token_cost * prefill_tokens
            for r in batch:
                r.state = RequestState.RUNNING
                r.num_computed_tokens = r.prompt_len
                r.first_token_time = self.clock
                r.token_times.append(self.clock)

            # Decode in lockstep until the longest member is done. Every slot
            # pays the per-token cost every step (fixed batch shape).
            max_out = max(r.output_len for r in batch)
            for _ in range(1, max_out):
                active = sum(1 for r in batch if r.num_output_tokens < r.output_len)
                self.clock += self.fixed_overhead + self.per_token_cost * len(batch)
                self.wasted_slot_tokens += len(batch) - active
                for r in batch:
                    if r.num_output_tokens < r.output_len:
                        r.token_times.append(self.clock)

            # The batch only releases its slots now; requests are recorded as
            # finished at the time their own last token was emitted.
            for r in batch:
                r.state = RequestState.FINISHED
                r.finish_time = r.token_times[-1]
                self.finished.append(r)

    def metrics(self) -> Metrics:
        return compute_metrics(self.finished, total_time=self.clock)
