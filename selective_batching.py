"""Why mixed prefill+decode steps are legal: selective batching, in numpy.

Iteration-level scheduling puts prompts mid-prefill (many tokens) and requests
mid-decode (one token each) into the SAME forward pass. This works because a
transformer layer splits into two kinds of ops:

  * Per-token ops (layer norm, the QKV/output projections, the MLP) do not care
    which request a token belongs to. Flatten every scheduled token from every
    request into one (total_tokens, hidden) matrix and run them ONCE over the
    flat stream -- one big matmul instead of many small ones.
  * Attention is the only op that mixes information across positions, so it is
    the only op that must respect request boundaries. Split the flat stream at
    the attention boundary, run causal attention per request against that
    request's own KV-cache length, then merge the outputs back into the flat
    stream and continue.

This file builds both paths -- the flat "selective batching" path and a naive
per-request path -- and asserts they are numerically equivalent.

Reference implementation of the real thing: vLLM
(https://github.com/vllm-project/vllm).
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

HIDDEN = 32
RNG = np.random.default_rng(7)


# --------------------------------------------------------------- basic ops


def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-6) * gamma + beta


def mlp(x: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    return np.maximum(x @ w1, 0.0) @ w2


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def causal_attention(
    q: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    k_new: np.ndarray,
    v_new: np.ndarray,
) -> np.ndarray:
    """Causal attention for one request.

    The new tokens attend to the request's OWN KV cache plus the new tokens up
    to and including themselves. New token j may look at
    `len(k_cache) + j + 1` keys.
    """
    k_full = np.concatenate([k_cache, k_new], axis=0)
    v_full = np.concatenate([v_cache, v_new], axis=0)
    cached, new = len(k_cache), len(q)
    scores = q @ k_full.T / np.sqrt(q.shape[-1])
    allowed = np.arange(cached + new)[None, :] <= (cached + np.arange(new))[:, None]
    scores = np.where(allowed, scores, -np.inf)
    return softmax(scores) @ v_full


# --------------------------------------------------------- transformer layer


class Weights:
    """One shared set of layer weights (tiny dims, float64)."""

    def __init__(self) -> None:
        s = 1.0 / np.sqrt(HIDDEN)
        self.ln1_g = RNG.normal(1.0, 0.02, HIDDEN)
        self.ln1_b = RNG.normal(0.0, 0.02, HIDDEN)
        self.wq = RNG.normal(0.0, s, (HIDDEN, HIDDEN))
        self.wk = RNG.normal(0.0, s, (HIDDEN, HIDDEN))
        self.wv = RNG.normal(0.0, s, (HIDDEN, HIDDEN))
        self.wo = RNG.normal(0.0, s, (HIDDEN, HIDDEN))
        self.ln2_g = RNG.normal(1.0, 0.02, HIDDEN)
        self.ln2_b = RNG.normal(0.0, 0.02, HIDDEN)
        self.w1 = RNG.normal(0.0, s, (HIDDEN, 4 * HIDDEN))
        self.w2 = RNG.normal(0.0, 0.5 / np.sqrt(HIDDEN), (4 * HIDDEN, HIDDEN))


def layer_per_token_front(w: Weights, x: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Everything before attention: per-token, order-independent."""
    h = layer_norm(x, w.ln1_g, w.ln1_b)
    return h @ w.wq, h @ w.wk, h @ w.wv


def layer_per_token_back(w: Weights, x: np.ndarray, attn_out: np.ndarray) -> np.ndarray:
    """Everything after attention: also per-token."""
    h = x + attn_out @ w.wo  # residual
    return h + mlp(layer_norm(h, w.ln2_g, w.ln2_b), w.w1, w.w2)


# ------------------------------------------------------------------- request


class SchedResult:
    """A request as it appears inside one scheduling step.

    `k_cache`/`v_cache` hold KV for tokens computed in EARLIER steps;
    `x_new` holds the hidden states of the tokens scheduled THIS step.
    """

    def __init__(self, name: str, cached_len: int, new_len: int) -> None:
        self.name = name
        self.k_cache = RNG.normal(size=(cached_len, HIDDEN))
        self.v_cache = RNG.normal(size=(cached_len, HIDDEN))
        self.x_new = RNG.normal(size=(new_len, HIDDEN))


# ----------------------------------------------------------------- two paths


def run_selective_batching(w: Weights, reqs: List[SchedResult]) -> np.ndarray:
    """Flat path: per-token ops once over ALL tokens, attention per request."""
    flat_x = np.concatenate([r.x_new for r in reqs], axis=0)
    lens = [len(r.x_new) for r in reqs]
    bounds = np.cumsum(lens)[:-1]

    # Per-token ops run ONCE over the flat (total_tokens, hidden) stream, no
    # matter how many requests contributed tokens or whether those tokens are
    # prefill or decode.
    q, k, v = layer_per_token_front(w, flat_x)

    # Split at the attention boundary: attention is the only op that must know
    # about request boundaries and each request's own KV-cache length.
    attn_chunks = []
    for r, qi, ki, vi in zip(
        reqs, np.split(q, bounds), np.split(k, bounds), np.split(v, bounds)
    ):
        attn_chunks.append(causal_attention(qi, r.k_cache, r.v_cache, ki, vi))
    attn_out = np.concatenate(attn_chunks, axis=0)  # merge back

    # Back to one flat stream for the rest of the layer.
    return layer_per_token_back(w, flat_x, attn_out)


def run_per_request(w: Weights, reqs: List[SchedResult]) -> np.ndarray:
    """Naive path: run the whole layer separately for every request."""
    outs = []
    for r in reqs:
        q, k, v = layer_per_token_front(w, r.x_new)
        attn = causal_attention(q, r.k_cache, r.v_cache, k, v)
        outs.append(layer_per_token_back(w, r.x_new, attn))
    return np.concatenate(outs, axis=0)


# ----------------------------------------------------------------------- main


def main() -> None:
    w = Weights()
    # One step of a mixed batch, exactly what an iteration-level scheduler
    # produces: a fresh prefill, a chunked-prefill continuation, and decodes.
    reqs = [
        SchedResult("fresh prefill      (cache  0, new 7)", cached_len=0, new_len=7),
        SchedResult("chunked prefill    (cache  5, new 3)", cached_len=5, new_len=3),
        SchedResult("decode             (cache 12, new 1)", cached_len=12, new_len=1),
        SchedResult("decode, long ctx   (cache 30, new 1)", cached_len=30, new_len=1),
    ]
    total = sum(len(r.x_new) for r in reqs)

    print("Selective batching: one flat token stream, per-request attention")
    print("-" * 66)
    for r in reqs:
        print(f"  {r.name}")
    print(f"  -> flattened into a single ({total}, {HIDDEN}) matrix")
    print()

    batched = run_selective_batching(w, reqs)
    reference = run_per_request(w, reqs)

    max_err = float(np.abs(batched - reference).max())
    print(f"  per-token ops ran once over all {total} tokens (1 matmul each)")
    print(f"  attention ran per request against its own KV length")
    print(f"  max |batched - per_request| = {max_err:.3e}")
    assert np.allclose(batched, reference, atol=1e-9), "paths diverged!"
    print("  PASS: flat mixed prefill+decode step == per-request computation")


if __name__ == "__main__":
    main()
