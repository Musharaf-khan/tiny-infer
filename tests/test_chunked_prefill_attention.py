"""G6 slice 1: chunked-prefill attention op.

The op is the contract the FlashAttention-style kernel (slice 2) must satisfy, so it is
pinned against an independent oracle that shares no code with it: no SDPA, no gather
helper, just a per-row fp64 softmax loop over the paged cache. Cases cover the shapes
that bite: whole-prompt prefills, chunks starting mid-block, chunks landing exactly on
block boundaries, single-token chunks, GQA 1 and 8, head_dim 64 and 128, and shuffled
physical blocks. The engine cases prove the model wiring did not change behaviour: with
a token budget that forces chunked prefill (and with prefix caching on, which exercises
the ctx > 0 path), greedy output must still be token-identical to HuggingFace.
"""
import pytest
import torch

from conftest import hf_greedy, make_engine, random_prompts
from tiny_infer import ops

MAX_NEW = 8


def oracle(q, k_chunk, v_chunk, k_cache, v_cache, block_table, ctx, scale):
    """Per-query-row fp64 softmax over keys 0..ctx+j. Builds the full K/V by direct
    slot indexing; shares nothing with the op under test."""
    n, Hq, hd = q.shape
    _, bs, Hkv, _ = k_cache.shape
    total = ctx + n
    g = Hq // Hkv
    K = torch.empty(total, Hq, hd, dtype=torch.float64)
    V = torch.empty(total, Hq, hd, dtype=torch.float64)
    flat_k = k_cache.view(-1, Hkv, hd).double()
    flat_v = v_cache.view(-1, Hkv, hd).double()
    for t in range(ctx):
        slot = int(block_table[t // bs]) * bs + t % bs
        K[t] = flat_k[slot].repeat_interleave(g, dim=0)
        V[t] = flat_v[slot].repeat_interleave(g, dim=0)
    K[ctx:] = k_chunk.double().repeat_interleave(g, dim=1)
    V[ctx:] = v_chunk.double().repeat_interleave(g, dim=1)
    out = torch.empty(n, Hq, hd, dtype=torch.float64)
    for j in range(n):
        scores = torch.einsum("hd,thd->ht", q[j].double(), K[:ctx + j + 1]) * scale
        p = torch.softmax(scores, dim=-1)
        out[j] = torch.einsum("ht,thd->hd", p, V[:ctx + j + 1])
    return out


def _case_tensors(hq, hkv, hd, bs, ctx, n, seed):
    g = torch.Generator().manual_seed(seed)
    total = ctx + n
    nblocks = (total + bs - 1) // bs
    nb = nblocks + 5                       # spare physical blocks so the table can shuffle
    kc = torch.randn(nb, bs, hkv, hd, generator=g)
    vc = torch.randn(nb, bs, hkv, hd, generator=g)
    perm = torch.randperm(nb, generator=g)[:nblocks]
    table = perm.to(torch.int32)
    q = torch.randn(n, hq, hd, generator=g)
    k_chunk = torch.randn(n, hkv, hd, generator=g)
    v_chunk = torch.randn(n, hkv, hd, generator=g)
    # The fresh chunk's K/V also live in the cache at their slots (rope_kv_write wrote them
    # there before _attention runs); write them in so the oracle's cache path agrees.
    flat_k = kc.view(-1, hkv, hd)
    flat_v = vc.view(-1, hkv, hd)
    for j in range(n):
        slot = int(table[(ctx + j) // bs]) * bs + (ctx + j) % bs
        flat_k[slot] = k_chunk[j]
        flat_v[slot] = v_chunk[j]
    return q, k_chunk, v_chunk, kc, vc, table


# (name, hq, hkv, hd, block_size, ctx, n)
CASES = [
    ("whole_prompt_1tok", 8, 2, 64, 16, 0, 1),
    ("whole_prompt_odd", 8, 2, 64, 16, 0, 33),
    ("ctx_mid_block", 8, 2, 64, 16, 17, 5),
    ("chunk_one_block", 8, 2, 64, 16, 16, 16),
    ("gqa_1", 8, 8, 64, 16, 48, 7),
    ("gqa_8_long", 32, 4, 64, 16, 100, 40),
    ("hd128_ctx_31", 16, 2, 128, 16, 31, 17),
    ("small_blocks", 8, 2, 64, 4, 9, 3),
]


@pytest.mark.parametrize("name,hq,hkv,hd,bs,ctx,n", CASES, ids=[c[0] for c in CASES])
def test_chunked_prefill_matches_oracle(name, hq, hkv, hd, bs, ctx, n):
    q, k_chunk, v_chunk, kc, vc, table = _case_tensors(
        hq, hkv, hd, bs, ctx, n, seed=hq * 1000 + hkv * 100 + hd + ctx + n)
    scale = hd ** -0.5
    got = ops.chunked_prefill_attention(q, k_chunk, v_chunk, kc, vc, table, ctx, scale)
    want = oracle(q, k_chunk, v_chunk, kc, vc, table, ctx, scale)
    assert got.shape == (n, hq, hd)
    assert torch.allclose(got.double(), want, atol=1e-5), \
        f"[{name}] max|err| {(got.double() - want).abs().max().item():.2e}"


def test_chunked_prefill_dispatcher_matches_ref():
    """The dispatcher (use_custom=False) is the reference today; the kernel hooks in here."""
    q, k_chunk, v_chunk, kc, vc, table = _case_tensors(8, 2, 64, 16, 20, 6, seed=7)
    scale = 64 ** -0.5
    got = ops.chunked_prefill_attention(q, k_chunk, v_chunk, kc, vc, table, 20, scale,
                                        use_custom=False)
    want = ops.chunked_prefill_attention_ref(q, k_chunk, v_chunk, kc, vc, table, 20, scale)
    assert torch.equal(got, want)


# ---------------------------------------------------------------- engine wiring
def run(engine, prompts, max_new=MAX_NEW):
    from tiny_infer.sequence import SamplingParams
    params = SamplingParams(max_tokens=max_new, ignore_eos=True)
    return [s.output_ids for s in engine.generate(prompts, params)]


def test_engine_chunked_prefill_matches_hf(hf_model):
    """Tiny token budget forces multi-chunk prefills through the new op call site."""
    prompts = random_prompts(4, 20, 40, seed=21)
    expected = [hf_greedy(hf_model, p, MAX_NEW) for p in prompts]
    eng = make_engine(hf_model, max_num_batched_tokens=7, block_size=4)
    assert run(eng, prompts) == expected


def test_engine_chunked_prefill_with_prefix_cache_matches_hf(hf_model):
    """Shared prefix + tiny budget: second prompt's chunks take the ctx > 0 path."""
    shared = random_prompts(1, 30, 31, seed=22)[0]
    prompts = [shared + p for p in random_prompts(4, 2, 10, seed=23)]
    expected = [hf_greedy(hf_model, p, MAX_NEW) for p in prompts]
    eng = make_engine(hf_model, enable_prefix_caching=True, max_num_batched_tokens=7)
    assert run(eng, prompts) == expected
