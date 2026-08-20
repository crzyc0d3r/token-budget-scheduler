# token-budget-scheduler

A discrete-time, CPU-only simulator of **iteration-level (continuous) batching**
in LLM serving engines, focused on the scheduler step. The design is modeled
after the scheduler in [vLLM](https://github.com/vllm-project/vllm) (its V1
scheduler in particular), which serves as the reference implementation for
everything simulated here. Pure Python + numpy, deterministic, runs in seconds.

## What it does, and why

A serving engine's forward pass processes a *batch of tokens*, not a batch of
requests. Iteration-level scheduling exploits that: **batch membership is
re-decided before every forward pass.** A request that finishes leaves its slot
in the very next step; a request that just arrived can join mid-flight. This is
the single biggest throughput lever in modern LLM serving, and this project
lets you watch it work — and watch it fail — without a GPU.

The simulator models the four decisions the scheduler makes every step:

1. **Fix a token budget.** Each step may compute at most
   `max_num_batched_tokens` tokens across all requests, with at most
   `max_num_seqs` requests in flight. The budget is *the* latency/throughput
   knob: small budgets keep every step short, so decoding requests emit tokens
   at a tight cadence (low inter-token latency), but each extra step re-pays
   the fixed cost of reading the model weights (lower throughput). Big budgets
   amortize that fixed cost over more tokens (higher throughput), but a decode
   sharing a step with a 4k-token prefill waits out the whole step.

2. **Hand out tokens uniformly.** Prefill and decode are not different code
   paths: every request asks for `num_tokens - num_computed_tokens` tokens. A
   fresh 4096-token prompt asks for 4096; a mid-generation request asks for 1 —
   same line of code. **Chunked prefill** falls out naturally: when the budget
   cannot fit a whole prompt, the request gets part of it now and the rest next
   step. Within a step, pending decode tokens are served first; prefills get
   the remainder.

3. **Claim KV-cache blocks while deciding.** KV memory is a fixed pool of
   fixed-size blocks, and blocks are reserved at *scheduling* time — before the
   forward pass runs — not after. If the pool cannot supply blocks, the
   scheduler **preempts** the newest running request in *recompute mode*: all
   its blocks are freed, its computed-token counter resets to zero, and it goes
   to the **front** of the waiting queue. When readmitted it must redo its
   entire prefill — those recomputed tokens are pure waste, and the simulator
   counts them.

4. **Admit waiting requests with the leftover budget**, respecting
   `max_num_seqs` and KV availability.

After the pass, every request that has caught up with its target emits one
token; a request finishes when it reaches its (scheduler-invisible) stop point.
Step duration follows a simple cost model:
`step_time = fixed_overhead + per_token_cost * tokens_in_step`.

### Why p99 (plus the preemption counter) is the first thing to check

Preemption is invisible in averages. A recompute-preempted request pays for its
prefill twice (or more) and drags everyone queued behind it, but only a handful
of requests near the pressure event are affected — the median barely moves, the
mean moves a little, and **p99 blows up**. So when tail latency climbs *without
a traffic change*, the first two dashboards to check are the cumulative
preemption counter and the wasted-recompute-token count. If they are climbing,
the KV pool is the bottleneck, and the knobs are: a bigger pool (raise
`gpu_memory_utilization`), fewer concurrent sequences (lower `max_num_seqs`),
or tensor parallelism (shard the weights so each GPU has more memory left for
KV blocks). Experiment B reproduces exactly this signature.

### Why mixed prefill+decode steps are even legal

`selective_batching.py` demonstrates the numerical argument: per-token ops
(layer norm, QKV/output projections, MLP) don't care which request a token
belongs to, so every scheduled token from every request is flattened into one
`(total_tokens, hidden)` matrix and run through them **once**. Attention is the
only op that mixes positions, so the stream is split at the attention boundary,
causal attention runs per request against that request's own KV-cache length,
and the outputs merge back into the flat stream. The script asserts the result
is numerically identical to computing each request separately.

## Code map

| File | Responsibility |
| --- | --- |
| `scheduler.py` | Core simulation: `Request` lifecycle, `KVBlockManager` (block pool, claim-at-scheduling-time, free on finish/preempt), `Scheduler.step()` (budget → decode-first handout → chunked prefill → KV claim → recompute preemption → admission → cost model → token emission), metrics, and the `StaticBatcher` baseline |
| `selective_batching.py` | Numpy proof that one flat mixed prefill+decode token stream equals per-request computation (per-token ops once; attention split per request) |
| `workload.py` | Synthetic traffic: Poisson arrivals, lognormal prompt lengths with a ~4k slice, high-variance output lengths, optional long-prompt bursts |
| `main.py` | The three experiments: token-budget sweep, preemption study with mitigations, static-vs-continuous comparison |
| `requirements.txt` | numpy (the only dependency) |

## The scheduling step

```mermaid
flowchart TD
    W["waiting queue"] -->|"leftover budget admits<br/>(respect max_num_seqs + KV)"| C
    subgraph STEP["one scheduler step"]
        B["fix token budget<br/>max_num_batched_tokens"] --> D["hand budget to RUNNING requests<br/>decode tokens first"]
        D --> P["remainder to prefills<br/>chunk any prompt that does not fit"]
        P --> K{"KV blocks available<br/>at scheduling time?"}
        K -- yes --> C["claim blocks"]
        K -- no --> PR["preempt newest running request<br/>free blocks, reset computed tokens"]
        C --> F["forward pass<br/>one flat token stream"]
        F --> E["caught-up requests emit 1 token<br/>finish at stop condition"]
    end
    PR -->|"front of queue<br/>(recompute mode)"| W
    E --> B
```

## Running it

```bash
pip install -r requirements.txt   # just numpy
python main.py                    # the three experiments (~1s, CPU only)
python selective_batching.py      # flat-stream equivalence proof
```

Everything is seeded, so the numbers are reproducible. What to expect:

- **Experiment A** (budget sweep, 2048/8192/16384 on the same prefill-heavy
  workload): throughput rises with the budget while mean inter-token latency
  roughly triples — the trade, in one table.
- **Experiment B** (undersized KV pool): the preemption counter and wasted
  recompute tokens light up, p99 doubles, the median moves ~0.1s. Reruns with a
  2x pool and with a lower `max_num_seqs` show both mitigations, and the output
  notes tensor parallelism as the third knob.
- **Experiment C** (static vs continuous on high-variance output lengths):
  the continuous scheduler wins on throughput by ~4x, driven by the padded
  decode slots the static batcher burns waiting for its longest member.

## Limitations

This is a scheduling simulator, not a serving engine: the forward pass is a
linear cost model, there is no prefix caching, no priority scheduling, and
preemption implements only recompute mode (not swap-out). For the real thing,
see [vLLM](https://github.com/vllm-project/vllm).
