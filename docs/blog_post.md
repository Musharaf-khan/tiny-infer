# I built a tiny vLLM from scratch (and put my own CUDA kernels in it)

*All numbers are from a Tesla T4. Raw data is in the repo's `results/` folder.*

In my last post I wrote 25 CUDA kernels on a free T4 and got matrix multiply to cuBLAS parity. Kernels that beat PyTorch in a microbenchmark are nice. But the question that kept bugging me was simpler: **does any of it show up when a real user asks a real model a question?**

To answer it I needed a real serving engine to put the kernels in. So I wrote one: tiny-infer, about 1,500 lines of Python and 480 of CUDA. It serves TinyLlama-1.1B over an OpenAI-compatible streaming API.

## An LLM request is two jobs in a trench coat

When you send a prompt, the model does two very different things.

- **Prefill** reads your whole prompt in one big parallel pass and builds the KV cache. It's a fat matrix multiply and keeps the GPU's math units busy. It decides how long you wait for the first token.
- **Decode** produces one token at a time. Each token needs a pass over *all* the weights, which is 2.2 GB for TinyLlama, to do very little math. A T4 moves 320 GB/s, so one decode step can't take less than about 7 ms, however many FLOPs the GPU has.

That second fact is the whole game. **Reading the weights costs the same whether one user or sixty-four users share the step.** Serving them together is nearly free, up to a point. Serving them one at a time wastes almost the entire GPU.

## Step 1: the naive server (built to lose)

One request, one `generate()` call, one lock. At 1 user it's fine. At 16 users the 16th person waits for 15 other complete answers before getting a first token: p99 time-to-first-token went from 112 ms at 1 user to 77 seconds at 16, while throughput stayed flat at 33 tok/s.

## Step 2: continuous batching

The fix sounds obvious: put everyone in the same batch. The obvious version, static batching, has a catch. The batch only ends when its **longest** member finishes, so everyone who finished early leaves a seat empty. Newcomers wait for the whole batch.

Continuous batching (from the Orca paper) rebuilds the batch **every token**:

```text
every step:
  give each running user 1 token of work      (decode first: keep streams smooth)
  continue any half-done long prompts          (chunked prefill)
  admit new users while memory allows          (first come, first served)
  ONE forward pass for everybody → one new token each
  finished users leave now; their seats are refilled next step
```

All of a step's tokens go into one packed tensor. Every weight matrix is read once and multiplied against everyone's tokens. Result at 16 users: **7.75x** the throughput of the naive server, with median time-to-first-token at 144 ms instead of 37 seconds.

## Step 3: the memory problem, and paging

Each token a user has seen costs 22 KiB of KV cache: 2 × 22 layers × 4 KV heads × 64 dims × 2 bytes. The simple design reserves room for the *maximum* length up front, 2,048 tokens or 44 MiB per user. Most answers are far shorter, so most of that reservation sits empty, and you run out of memory while memory is free.

PagedAttention borrows the operating-system trick: cut the cache into 16-token **blocks**, give each user a **block table** (logical block → physical block), and allocate only when the current block fills. Waste drops to under one block per user.

Same GPU, same 1 GiB pool, same kernels, only the allocator changed:

| | Users at once | KV waste |
|---|---:|---:|
| reserve max length | 23 | 79.7% |
| paged | 143 | 1.5% |

Paging also made two more features cheap:
- **Prefix caching:** identical system prompts share physical blocks.
- **Preemption:** when memory runs out mid-answer, the newest request gives its blocks back and is recomputed later.

## Step 4: my kernels, in the hot path

Two kernels from the last project went into decode, adapted to it:

1. **Fused residual-add + RMSNorm.** It replaces 9 separate PyTorch ops with one kernel launch, 45 times per token (twice per layer, plus the final norm).
2. **A paged decode-attention kernel.** My old attention kernel was built for prefill, with many query rows sharing each K/V tile. Decode has *one* query row, so there's nothing to share, and the job turned into pure streaming. Three things mattered:
   - reading K/V straight through the block table;
   - letting all 8 query heads that share a KV head (grouped-query attention) use each K/V row loaded once;
   - splitting long contexts across thread blocks (Flash-Decoding) so 40 SMs have work even at batch 1.

Before writing them, I profiled one decode step at 32 users: 80 ms, and **32 ms of it was copying**. My PyTorch fallback gathered every sequence's K/V out of the blocks and repeated it 8 times so the attention call saw one K/V per query head. The kernel reads each K/V row once, straight through the block table, and shares it across the 8 heads.

| | PyTorch ops | My kernels |
|---|---:|---:|
| decode step at 32 users | 80 ms | **29 ms** |
| copying K/V | 32 ms | 0.5 ms |
| output tok/s at 64 users | 341 | **939** |

At the op level, the RMSNorm kernel is 10x faster, all of it launch overhead. One launch replaces nine ops, and at decode sizes the data is tiny. The attention kernel is up to 6.7x faster. Output tokens were identical with and without the kernels at every batch size.

The end-to-end gain is smaller than the op-level gain, and Amdahl's law says why: about half of the remaining step is the weight-reading GEMMs, which my kernels don't touch.

## Step 5: losing to vLLM, honestly

Before the kernels, tiny-infer ran at 26–38% of vLLM's throughput. After them, **58–71%**, and its time-to-first-token is actually lower than vLLM's. The remaining gap is all decode, and the profiler gives three reasons:

1. **Overhead at small batch.** At batch 1 my decode step is 16.6 ms against a 6.9 ms weight-read floor. vLLM's log shows it captured CUDA graphs. My engine launches every op eagerly from Python, so that's the likely cause; a batch-1 profile would prove it.
2. **My attention kernel still uses only 15% of the T4's bandwidth.** Smaller split-K partitions are already measured to be faster.
3. **Everything runs in one Python process.** The decode step takes 45 ms offline but 62 ms behind the HTTP server at 64 users.

The full breakdown is in the repo.

## What I'd tell myself at the start

- **Measure before you build.** The benchmark harness came before the engine. Every claim has a script.
- **Have a correctness oracle from day one.** Every feature, including preemption and recompute, must reproduce HuggingFace's tokens exactly. It caught bugs that throughput numbers never would.
- **Decode is a bandwidth problem.** Almost every serving trick (batching, paging, GQA, quantised KV) is a way to read fewer bytes per useful token.

Code, benchmarks and the T4 notebook that produces every number: github.com/Musharaf-khan/tiny-infer

## Update: what changed since the first post (Nov 2026)

*This section was added after the post above. Same rule applies: every number here is measured, and anything unmeasured says so.*

The engine in the post is still the same design, but five pieces of the "what I'd do next" list have landed since, and one of them has a measured number. The headline has not changed: the only same-sweep vLLM comparison is still **58–71% of vLLM's throughput**, with lower time-to-first-token. What follows is what moved, and what is still only a landing, not a win.

### The 128-token partition switch, measured end to end

The post ended with a suspicion: smaller split-K partitions were already measured faster at the op level (1.48–3.38x), and the attention kernel sat at 15% of the T4's bandwidth. In November the default switched from 512 to 128 tokens (`--attention-partition-size 512` switches back), and the same serving sweep was run twice on the same Colab T4, once per partition size:

| Users | Output tok/s, 128 | Output tok/s, 512 | 128 / 512 |
|---:|---:|---:|---:|
| 1 | 67.9 | 58.5 | **1.16x** |
| 4 | 204.4 | 181.1 | **1.13x** |
| 16 | 587.8 | 534.3 | **1.10x** |
| 32 | 858.1 | 744.2 | **1.15x** |

Latency moved the same way: inter-token latency p99 and time-per-output-token p50 were lower for 128 at every concurrency tested, except ITL p99 at 4 users (38.9 vs 38.7 ms), which is a wash. No errors in either sweep. The gain is smaller than the op-level 1.48–3.38x, as expected: attention is one part of a decode step. One provenance note: the raw results file from that Colab run was not retained, so these numbers are transcribed from the notebook output, not re-derived from a file in `results/`.

What this does *not* change: read against the original vLLM column, the 128 numbers would put tiny-infer at roughly 68–84% of vLLM. That mixes two sweeps on different days, so it is an indication, not a measurement. Until a same-sweep vLLM rerun happens, the honest headline stays 58–71%.

### Four slices that landed, none of them measured yet

The other four changes are code, not numbers. Each is behind an opt-in flag, CPU-tested, and awaiting a T4 run before anyone claims it helps:

1. **CUDA graphs for decode steps (`--cuda-graphs`).** The post guessed the batch-1 gap (16.6 ms step vs a 6.9 ms weight-read floor) was eager launch overhead. One graph is now captured per batch-size bucket and replayed for decode-only steps, with an eager fallback. Whether it closes the batch-1 gap is **GPU verification pending (Colab T4)**.
2. **Engine in its own process (`--engine-process`).** The post measured 44.9 ms per decode step offline but 61.8 ms TPOT through the HTTP server at 64 users. The engine can now run in a separate process over localhost IPC, with detokenisation in the server process. Whether the split closes any of that gap is **GPU verification pending (Colab T4)**.
3. **Fused RoPE + KV-cache write kernel.** One kernel now does the rotary embedding and writes the K/V straight into the paged cache, replacing the separate ops, with the old PyTorch code kept as the correctness oracle. The other half of the unfused glue, fused SiLU-mul, is still open; the glue totals 0.8 ms per batch-32 step. The kernel itself is **GPU verification pending (Colab T4)**.
4. **Async scheduling (`--async-scheduling`).** The next step's schedule is now prepared on a worker thread while the GPU runs this step's forward, assuming no sequence finishes in the current step and never preempting; a bad guess falls back to a fresh synchronous schedule. The overlap itself is **GPU verification pending (Colab T4)**.

### What else moved

- The test suite grew from 29 tests to **94 passed, 1 skipped**, all CPU-runnable. The oracle discipline from the post is unchanged: greedy output must be identical to HuggingFace, including across the new features (graph replay, the engine-process split, the fused kernel, async scheduling).
- The codebase grew with it: about 2,400 lines of engine Python and about 540 lines of CUDA/C++, up from the ~1,500 and ~480 the post quoted.
- The honest negatives are unchanged, and worth repeating: the attention kernel still runs at 15% of bandwidth (no new step profile has been taken since the partition switch), and none of the four slices above has a GPU number yet. They are landings, not wins.

### What would change the headline

In order: a same-sweep vLLM rerun with the 128-token default; GPU measurements of the four slices above (decode step time with `--cuda-graphs` at batch 1/4/16/32, TPOT through HTTP with `--engine-process`, the fused RoPE kernel vs the unfused path, decode step time with `--async-scheduling`); then fused SiLU-mul, context-length bucketing for the graphs, and reconnect handling for a dropped engine connection. Until those measurements exist, the numbers in the post above are the measured state of the engine.
