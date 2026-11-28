"""G5 slice 1: async scheduling.

The worker thread computes the next step's schedule while the GPU runs this step's
forward. Correctness oracle: async on must be token-identical to async off (and to HF),
in every configuration that changes how tokens are computed -- including EOS finishes
mid-stream, recompute-preemption under a tiny KV pool, prefix-cache hits, aborts between
steps, and temperature sampling. No token may be lost or duplicated across the
speculate -> repair boundary.
"""
import asyncio

import pytest
import torch

from conftest import hf_greedy, make_engine, random_prompts
from tiny_infer.block_manager import BlockManager
from tiny_infer.config import EngineConfig
from tiny_infer.scheduler import Scheduler
from tiny_infer.sequence import SamplingParams, Sequence

MAX_NEW = 24


@pytest.fixture(scope="module")
def reference(hf_model):
    prompts = random_prompts(10)
    return prompts, [hf_greedy(hf_model, p, MAX_NEW) for p in prompts]


def run(engine, prompts, max_new=MAX_NEW):
    params = SamplingParams(max_tokens=max_new, ignore_eos=True)
    return [s.output_ids for s in engine.generate(prompts, params)]


CONFIGS = {
    "default": {"async_scheduling": True},
    "tiny_budget_chunked": {"async_scheduling": True, "max_num_batched_tokens": 7},
    "prefix_caching": {"async_scheduling": True, "enable_prefix_caching": True},
    "contiguous": {"async_scheduling": True, "kv_mode": "contiguous", "num_blocks": 1024},
    "one_at_a_time": {"async_scheduling": True, "max_num_seqs": 1},
}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_async_matches_hf(hf_model, reference, name):
    prompts, expected = reference
    eng = make_engine(hf_model, **CONFIGS[name])
    got = run(eng, prompts)
    assert got == expected, f"[{name}] async diverged from HF"
    assert eng.spec_used > 0, f"[{name}] speculation never ran"


def test_async_matches_sync_sampled(hf_model, reference):
    """Temperature sampling: same seed, same draw order, same tokens, async on and off."""
    prompts, _ = reference
    params = SamplingParams(max_tokens=16, temperature=0.8, top_p=0.9, ignore_eos=True)
    on = [s.output_ids for s in make_engine(hf_model, async_scheduling=True).generate(prompts, params)]
    off = [s.output_ids for s in make_engine(hf_model).generate(prompts, params)]
    assert on == off
    assert all(len(o) == 16 for o in on)


def test_async_eos_finish_matches_sync(hf_model):
    """Regression: sequences that finish mid-stream must be dropped from the speculative
    schedule, not run for one more (phantom) token and not lose their last token."""
    from conftest import make_hf_tiny_llama
    hf = make_hf_tiny_llama(seed=0)
    with torch.no_grad():                               # make EOS (id 2) win on some steps
        hf.lm_head.weight[2] = hf.lm_head.weight[10:30].mean(0) * 6
    prompts = random_prompts(10, seed=5)
    params = SamplingParams(max_tokens=24)              # EOS ends sequences (no ignore_eos)
    on = [s.output_ids for s in make_engine(hf, async_scheduling=True).generate(prompts, params)]
    off = [s.output_ids for s in make_engine(hf).generate(prompts, params)]
    assert on == off
    assert any(len(o) < 24 for o in on), "test did not exercise an EOS finish"


def test_async_preemption_matches_hf(hf_model, reference):
    """A pool too small for everyone forces recompute-preemption mid-generation; the
    speculative schedule must never preempt, and the fallback must stay token-identical."""
    prompts, expected = reference
    eng = make_engine(hf_model, async_scheduling=True, num_blocks=40, block_size=4)
    got = run(eng, prompts)
    assert eng.scheduler.num_preemptions > 0, "test did not exercise preemption"
    assert got == expected
    assert eng.spec_used > 0, "speculation never ran under KV pressure"


def test_async_prefix_caching_matches_hf(hf_model):
    shared = random_prompts(1, 30, 31, seed=7)[0]                 # a shared "system prompt"
    prompts = [shared + p for p in random_prompts(6, 2, 10, seed=8)]
    expected = [hf_greedy(hf_model, p, 12) for p in prompts]
    eng = make_engine(hf_model, async_scheduling=True, enable_prefix_caching=True)
    first = run(eng, prompts[:1], 12)                             # warm the cache
    rest = run(eng, prompts[1:], 12)
    assert first + rest == expected
    assert eng.bm.stats()["prefix_hit_rate"] > 0.5
    assert eng.spec_used > 0


def test_async_abort_between_steps(hf_model):
    """A client disconnect between steps aborts its request through the AsyncEngine inbox;
    the next step must drop the aborted row from the pending speculative schedule, not
    index into its freed block table, and the surviving streams must stay token-identical."""
    from tiny_infer.async_engine import AsyncEngine

    prompts = random_prompts(3, seed=11)
    params = SamplingParams(max_tokens=32, ignore_eos=True)
    on = make_engine(hf_model, async_scheduling=True)
    aeng = AsyncEngine(on)
    out: dict[str, list[int]] = {}

    async def drain(gen, rid):
        toks: list[int] = []
        out[rid] = toks
        try:
            async for ev in gen:
                if ev.token_id is not None:
                    toks.append(ev.token_id)
                if ev.finished:
                    break
        except asyncio.CancelledError:
            pass  # partial tokens stay in out[rid]; generate()'s finally files the abort

    async def collect():
        tasks = {f"r{i}": asyncio.create_task(drain(aeng.generate(p, params, f"r{i}"), f"r{i}"))
                 for i, p in enumerate(prompts)}
        await asyncio.sleep(0.05)          # mid-generation: a speculative schedule is pending
        was_running = not tasks["r1"].done()
        tasks["r1"].cancel()
        await asyncio.gather(tasks["r0"], tasks["r2"])
        return was_running

    was_running = asyncio.run(asyncio.wait_for(collect(), timeout=120))
    aeng.shutdown()
    off = [s.output_ids for s in make_engine(hf_model).generate(prompts, params)]
    assert out["r0"] == off[0] and out["r2"] == off[2], "surviving streams diverged"
    if was_running:
        assert len(out["r1"]) < 32, "aborted stream ran to completion"


def test_schedule_allow_preempt_false():
    """The speculative mode returns a partial batch instead of preempting, and the
    default mode still preempts the newest running sequence to fit the blocked one."""
    cfg = EngineConfig(model="", device="cpu", dtype="float32", block_size=4, max_model_len=64,
                       max_num_seqs=4, max_num_batched_tokens=64, num_blocks=6)
    bm = BlockManager(6, 4)
    sch = Scheduler(cfg, bm)
    seqs = []
    for i in range(3):
        s = Sequence([10 + i] * 8, SamplingParams(max_tokens=4), request_id=f"s{i}")
        sch.add(s)
        seqs.append(s)
    out = sch.schedule()
    assert len(out.scheduled) == 3 and not out.preempted
    # Simulate one decode step's progress for the first sequence: it generated a token,
    # so it now needs a 9th slot, but the pool is full.
    a = seqs[0]
    a.token_ids.append(99)
    a.num_computed_tokens = 8
    before = sch.num_preemptions
    spec = sch.schedule(allow_preempt=False)
    assert spec.preempted == [] and sch.num_preemptions == before
    assert all(s is not a for s, _ in spec.scheduled), "blocked sequence must not be scheduled"
    eager = sch.schedule()
    assert eager.preempted == [seqs[2]] and sch.num_preemptions == before + 1
