"""T5: chunked-prefill edge cases and prefix-cache eviction.

Chunked prefill splits a prompt across steps at the token budget; the split points
land inside blocks, on block boundaries, on the budget itself, or one token past
it. Prefix caching shares full blocks across requests and evicts them LRU when
the free list runs dry. None of that may change WHICH tokens come out, so every
engine case below is checked token-identical against HuggingFace generate().
"""
import pytest

from conftest import hf_greedy, make_engine, random_prompts
from tiny_infer.block_manager import BlockManager, NoFreeBlocksError
from tiny_infer.config import EngineConfig
from tiny_infer.scheduler import Scheduler
from tiny_infer.sequence import SamplingParams, Sequence

MAX_NEW = 8


def run(engine, prompts, max_new=MAX_NEW):
    params = SamplingParams(max_tokens=max_new, ignore_eos=True)
    return [s.output_ids for s in engine.generate(prompts, params)]


def prompt_of(n, seed):
    return random_prompts(1, n, n + 1, seed=seed)[0]


# ---------------------------------------------------------------- chunked prefill
# (prompt_len, budget, block_size): chunk boundaries at the budget, one token
# past it, exactly two chunks, one token per step, a 1-token prompt, and chunk
# splits landing exactly on block boundaries.
CHUNK_CASES = [
    ("exact_budget", 7, 7, 4),            # whole prompt fits in one chunk
    ("budget_plus_one", 8, 7, 4),         # second chunk is a single token
    ("two_full_chunks", 14, 7, 4),        # 7 + 7, chunk split mid-block
    ("one_token_budget", 6, 1, 4),        # one prefill token per step
    ("single_token_prompt", 1, 7, 4),     # prefill is a single token, like a decode
    ("block_boundary_prompt", 8, 7, 4),   # prompt ends on a block boundary
    ("chunk_on_block_boundary", 16, 8, 4),  # every chunk ends on a block boundary
    ("budget_equals_block", 10, 4, 4),    # every chunk is exactly one block
]


@pytest.mark.parametrize("name,prompt_len,budget,block_size", CHUNK_CASES,
                         ids=[c[0] for c in CHUNK_CASES])
def test_chunked_prefill_edges_match_hf(hf_model, name, prompt_len, budget, block_size):
    prompt = prompt_of(prompt_len, seed=100 + prompt_len)
    expected = hf_greedy(hf_model, prompt, MAX_NEW)
    eng = make_engine(hf_model, max_num_batched_tokens=budget, block_size=block_size)
    got = run(eng, [prompt])
    assert got == [expected], f"[{name}] diverged at token " \
        f"{next(j for j in range(len(expected)) if got[0][j] != expected[j])}"


def fake_step(sched, out):
    """Pretend the model ran: advance computed tokens, append a token to sequences that finished prefill."""
    for s, n in out.scheduled:
        s.num_computed_tokens += n
        if s.num_computed_tokens == s.num_tokens:
            s.token_ids.append(7)


def _mk_sched(num_blocks=64, block_size=4, **kw):
    cfg = EngineConfig(block_size=block_size, num_blocks=num_blocks, **kw)
    bm = BlockManager(num_blocks, block_size, mode=cfg.kv_mode, max_model_len=cfg.max_model_len, watermark=0)
    return Scheduler(cfg, bm)


def test_chunk_exactly_budget_is_one_step():
    sch = _mk_sched(max_num_batched_tokens=10)
    s = Sequence([1] * 10, SamplingParams())
    sch.add(s)
    out = sch.schedule()
    assert out.scheduled == [(s, 10)]


def test_chunk_budget_plus_one_splits_10_and_1():
    sch = _mk_sched(max_num_batched_tokens=10)
    s = Sequence([1] * 11, SamplingParams())
    sch.add(s)
    out = sch.schedule()
    assert out.scheduled == [(s, 10)]
    fake_step(sch, out)
    out = sch.schedule()
    assert out.scheduled == [(s, 1)]


def test_decode_then_prefill_chunk_uses_leftover_budget_exactly():
    """A running decode takes 1 token of budget; a 9-token prefill behind it gets exactly 9."""
    sch = _mk_sched(max_num_batched_tokens=10)
    a = Sequence([1] * 4, SamplingParams())
    sch.add(a)
    fake_step(sch, sch.schedule())               # a prefilled, now decoding
    long = Sequence([2] * 9, SamplingParams())
    sch.add(long)
    out = sch.schedule()
    assert out.scheduled == [(a, 1), (long, 9)]


# ------------------------------------------------- chunked prefill + prefix caching
def test_chunked_prefill_with_prefix_caching_matches_hf(hf_model):
    """Shared 30-token system prompt, chunked at a 7-token budget, prefix cache on."""
    shared = random_prompts(1, 30, 31, seed=7)[0]
    prompts = [shared + p for p in random_prompts(6, 2, 10, seed=8)]
    expected = [hf_greedy(hf_model, p, 12) for p in prompts]
    eng = make_engine(hf_model, enable_prefix_caching=True, max_num_batched_tokens=7)
    first = run(eng, prompts[:1], 12)            # warm the cache, chunked
    rest = run(eng, prompts[1:], 12)
    assert first + rest == expected
    assert eng.bm.stats()["prefix_hit_rate"] > 0.5


def test_partial_prefix_hit_shares_only_matching_blocks(hf_model):
    """Prompts share the first 8 tokens (2 blocks) then diverge: only those hit."""
    shared = random_prompts(1, 8, 9, seed=11)[0]
    prompts = [shared + p for p in random_prompts(4, 4, 8, seed=12)]
    expected = [hf_greedy(hf_model, p, MAX_NEW) for p in prompts]
    eng = make_engine(hf_model, enable_prefix_caching=True)
    first = run(eng, prompts[:1])
    rest = run(eng, prompts[1:])
    assert first + rest == expected
    # each follow-up prompt hit exactly the 2 shared blocks (8 tokens), no more
    assert eng.bm.prefix_hit_tokens == 8 * 3
    assert eng.bm.prefix_query_tokens == sum(len(p) for p in prompts)


# ---------------------------------------------------------------- prefix eviction
def seq(n, start=10):
    return Sequence(list(range(start, start + n)), SamplingParams())


def test_lru_evicts_oldest_cached_block_first():
    bm = BlockManager(3, 4, enable_prefix_caching=True, watermark=0)
    cached = []
    for start in (10, 20, 30):                   # three 1-block prefixes fill the pool
        s = seq(4, start)
        bm.allocate(s)
        cached.append(s.block_table[0])          # capture before free() clears the table
        s.num_computed_tokens = 4
        bm.register_full_blocks(s)
        bm.free(s)
    assert len(bm.evictable) == 3
    d = seq(4, start=40)                         # needs 1 block, free list is empty
    bm.allocate(d)
    assert d.block_table == [cached[0]]          # the oldest cached block was evicted
    assert len(bm.evictable) == 2
    assert bm.hash_to_block.get(bm._block_hash(None, list(range(10, 14)))) is None
    assert bm._block_hash(None, list(range(20, 24))) in bm.hash_to_block
    assert bm._block_hash(None, list(range(30, 34))) in bm.hash_to_block


def test_prefix_rehit_refreshes_lru_order():
    """Re-hitting a cached prefix moves it to the back of the LRU queue, so the
    next two evictions take the untouched prefixes first."""
    bm = BlockManager(4, 4, enable_prefix_caching=True, watermark=0)
    for start in (10, 20, 30):                   # cache a, b, c; one free block left
        s = seq(4, start)
        bm.allocate(s)
        s.num_computed_tokens = 4
        bm.register_full_blocks(s)
        bm.free(s)
    touch = Sequence(list(range(10, 14)) + [999], SamplingParams())   # re-hits a's block
    bm.allocate(touch)
    assert touch.num_computed_tokens == 4
    bm.free(touch)                               # a is now the most recently used
    bm.allocate(seq(4, start=40))                # takes the spare free block, no eviction
    bm.allocate(seq(4, start=50))                # evicts b (oldest untouched)
    assert bm._block_hash(None, list(range(20, 24))) not in bm.hash_to_block
    assert bm._block_hash(None, list(range(30, 34))) in bm.hash_to_block
    assert bm._block_hash(None, list(range(10, 14))) in bm.hash_to_block
    bm.allocate(seq(4, start=60))                # evicts c next; a still survives
    assert bm._block_hash(None, list(range(30, 34))) not in bm.hash_to_block
    assert bm._block_hash(None, list(range(10, 14))) in bm.hash_to_block


def test_live_shared_block_is_never_evicted():
    """While a sequence holds a cached block (ref_count > 0), a new allocation
    that needs a block fails instead of stealing it; the block is still cached
    once the holder frees it."""
    bm = BlockManager(3, 4, enable_prefix_caching=True, watermark=0)
    a = seq(8)
    bm.allocate(a)
    a_blocks = list(a.block_table)               # free() clears the table
    a.num_computed_tokens = 8
    bm.register_full_blocks(a)
    bm.free(a)
    holder = Sequence(list(range(10, 18)) + [999], SamplingParams())   # hits both of a's blocks
    bm.allocate(holder)
    assert holder.num_computed_tokens == 8
    assert bm.num_free_blocks == 0 and not bm.evictable
    big = seq(4, start=500)
    assert not bm.can_allocate(big)
    with pytest.raises(NoFreeBlocksError):
        bm.allocate(big)
    bm.free(holder)
    h0 = bm._block_hash(None, list(range(10, 14)))   # block hashes chain: block 1 hashes under block 0
    h1 = bm._block_hash(h0, list(range(14, 18)))
    assert h0 in bm.hash_to_block
    assert h1 in bm.hash_to_block
    bm.allocate(big)                             # now the freed block is reusable
    assert len(big.block_table) == 1


def test_short_prompt_gets_no_prefix_hit():
    """A prompt shorter than one block has no full block to hash, so nothing hits."""
    bm = BlockManager(16, 4, enable_prefix_caching=True, watermark=0)
    a = seq(8)
    bm.allocate(a)
    a.num_computed_tokens = 8
    bm.register_full_blocks(a)
    bm.free(a)
    b = Sequence(list(range(10, 13)), SamplingParams())   # same first 3 tokens, no full block
    bm.allocate(b)
    assert b.num_computed_tokens == 0
    assert len(bm.evictable) == 2                # both cached blocks untouched by the miss


def test_single_block_prompt_is_fully_recomputed():
    """A prompt that is exactly one cached block still computes it: the last block
    is always recomputed so the engine has logits to sample from."""
    bm = BlockManager(16, 4, enable_prefix_caching=True, watermark=0)
    a = seq(4)
    bm.allocate(a)
    a.num_computed_tokens = 4
    bm.register_full_blocks(a)
    bm.free(a)
    b = seq(4)
    bm.allocate(b)
    assert b.num_computed_tokens == 0
    assert b.block_table != a.block_table
    assert bm._block_hash(None, list(range(10, 14))) in bm.hash_to_block  # cache entry survives


def test_partial_prefix_hit_at_block_manager_level():
    """Shares the first two blocks, diverges in the third: only two hit."""
    bm = BlockManager(16, 4, enable_prefix_caching=True, watermark=0)
    a = seq(12)
    bm.allocate(a)
    a_blocks = list(a.block_table)               # free() clears the table
    a.num_computed_tokens = 12
    bm.register_full_blocks(a)
    bm.free(a)
    b = Sequence(list(range(10, 18)) + list(range(900, 904)), SamplingParams())
    bm.allocate(b)
    assert b.num_computed_tokens == 8
    assert b.block_table[:2] == a_blocks[:2]
    assert b.block_table[2] != a_blocks[2]
    assert bm.prefix_hit_tokens == 8
