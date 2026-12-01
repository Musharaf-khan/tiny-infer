"""The ops the decode path spends its non-GEMM time in, each with two implementations:

    *_ref    plain PyTorch, numerically identical to HuggingFace's Llama (the correctness oracle)
    kernel   Project 1 CUDA kernels, registered as torch.library custom ops (torch.ops.tiny_infer.*)

The model calls the dispatchers below; use_custom=True routes to the CUDA kernels.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_KERNELS_LOADED = False


# ---------------------------------------------------------------------------- references
def rms_norm_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Exactly HF LlamaRMSNorm: statistics in fp32, cast back, then scale in the model dtype."""
    dt = x.dtype
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return w * h.to(dt)


def fused_add_rms_norm_ref(x, residual, w, eps):
    residual = x + residual
    return rms_norm_ref(residual, w, eps), residual


def rope_kv_write_ref(q, k, v, cos, sin, positions, slot_mapping, k_cache, v_cache):
    """Exactly what LlamaModel.forward did before G4: HF-style RoPE on q and k (rotate_half is
    cat((-x[..., h:], x[..., :h]))), then scatter k/v into the paged cache at slot_mapping.
    The correctness oracle for the fused kernel. Returns (q, k) with RoPE applied."""
    h = q.shape[-1] // 2

    def rotate(x):
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

    c = cos[positions].unsqueeze(1)      # [T, 1, hd]
    s = sin[positions].unsqueeze(1)
    q = q * c + rotate(q) * s
    k = k * c + rotate(k) * s
    k_cache.view(-1, k.shape[1], k.shape[2]).index_copy_(0, slot_mapping, k)
    v_cache.view(-1, v.shape[1], v.shape[2]).index_copy_(0, slot_mapping, v.contiguous())
    return q, k


def chunked_prefill_attention_ref(q, k_chunk, v_chunk, k_cache, v_cache, block_table, ctx, scale):
    """One sequence's chunked-prefill attention over a paged KV cache.

    q: [n, Hq, hd] (RoPE'd chunk queries); k_chunk, v_chunk: [n, Hkv, hd] (RoPE'd chunk K/V,
    already written to the cache at this chunk's slots); k_cache/v_cache: [num_blocks,
    block_size, Hkv, hd]; block_table: int32 [max_blocks] mapping logical blocks to physical
    blocks; ctx: tokens already cached before this chunk. Returns [n, Hq, hd].

    Query row j sits at absolute position ctx + j and attends to keys 0..ctx+j: the cached
    prefix is gathered out of the block pool, the fresh chunk comes from k_chunk/v_chunk
    directly (no round-trip back through the cache; the values are identical to what the
    cache holds at those slots, they were just written there). This is the oracle for the
    G6 FlashAttention-style kernel: same values, same causal-with-offset mask. It still
    materialises a dense [total, Hkv, hd] K/V copy (plus a GQA repeat_interleave) per
    layer per sequence-chunk; the kernel's job is to stream the paged K/V straight from
    the pool instead.
    """
    n, Hq, hd = q.shape
    _, bs, Hkv, _ = k_cache.shape
    g = Hq // Hkv
    qs = q.transpose(0, 1).unsqueeze(0)                                     # [1, Hq, n, hd]
    if ctx == 0:     # whole prompt in this step: attend to the fresh K/V directly
        ks = k_chunk.transpose(0, 1).unsqueeze(0).repeat_interleave(g, 1)
        vs = v_chunk.transpose(0, 1).unsqueeze(0).repeat_interleave(g, 1)
        o = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, scale=scale)
        return o.squeeze(0).transpose(0, 1)
    total = ctx + n
    pos = torch.arange(ctx, device=q.device)
    slots = block_table.long()[pos // bs] * bs + pos % bs
    ks = torch.cat([k_cache.view(-1, Hkv, hd)[slots], k_chunk], dim=0)       # [total, Hkv, hd]
    vs = torch.cat([v_cache.view(-1, Hkv, hd)[slots], v_chunk], dim=0)
    ks = ks.transpose(0, 1).unsqueeze(0).repeat_interleave(g, 1)
    vs = vs.transpose(0, 1).unsqueeze(0).repeat_interleave(g, 1)
    qpos = torch.arange(ctx, total, device=q.device)
    mask = torch.arange(total, device=q.device)[None, :] <= qpos[:, None]   # causal with offset
    o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask, scale=scale)
    return o.squeeze(0).transpose(0, 1)


def paged_decode_attention_ref(q, k_cache, v_cache, block_tables, context_lens, scale, max_context_len):
    """Gather each sequence's K/V out of the block pool into a padded dense tensor, then SDPA.

    q: [B, Hq, hd]; k_cache/v_cache: [num_blocks, block_size, Hkv, hd];
    block_tables: int32 [B, max_blocks]; context_lens: int32 [B]. Returns [B, Hq, hd].
    This materializes a [B, Hq, L, hd] copy of the cache: the extra HBM traffic the kernel avoids.
    """
    B, Hq, hd = q.shape
    _, bs, Hkv, _ = k_cache.shape
    L = int(max_context_len)
    pos = torch.arange(L, device=q.device)
    slots = block_tables.long()[:, pos // bs] * bs + pos % bs                  # [B, L]
    k = k_cache.view(-1, Hkv, hd)[slots].transpose(1, 2)                         # [B, Hkv, L, hd]
    v = v_cache.view(-1, Hkv, hd)[slots].transpose(1, 2)
    g = Hq // Hkv
    k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
    lens = context_lens.long()
    if bool((lens == L).all()):
        mask = None                                                              # no padding: same call HF makes
    else:
        mask = (pos[None, :] < lens[:, None])[:, None, None, :]                  # [B, 1, 1, L]
    o = F.scaled_dot_product_attention(q.unsqueeze(2), k, v, attn_mask=mask, scale=scale)
    return o.squeeze(2)


# ---------------------------------------------------------------------------- kernel loading
def load_kernels(verbose: bool = False) -> bool:
    """JIT-compile and register the CUDA ops (first call ~1-2 min; cached afterwards)."""
    global _KERNELS_LOADED
    if _KERNELS_LOADED:
        return True
    if hasattr(torch.ops, "tiny_infer") and hasattr(torch.ops.tiny_infer, "rms_norm"):
        _KERNELS_LOADED = True
        return True
    from .kernels import build_extension
    build_extension(verbose=verbose)
    _KERNELS_LOADED = True
    return True


def kernels_available() -> bool:
    return _KERNELS_LOADED


def _use_kernel(use_custom: bool, *tensors) -> bool:
    if not use_custom:
        return False
    if not _KERNELS_LOADED:
        raise RuntimeError("use_custom_kernels=True but kernels are not loaded; call ops.load_kernels()")
    return all(t.is_cuda and t.dtype == torch.float16 for t in tensors)


# ---------------------------------------------------------------------------- dispatchers
def rms_norm(x, w, eps, use_custom=False):
    if _use_kernel(use_custom, x, w):
        x = x.contiguous()
        out = torch.empty_like(x)
        torch.ops.tiny_infer.rms_norm(out, x, w, eps)
        return out
    return rms_norm_ref(x, w, eps)


def fused_add_rms_norm(x, residual, w, eps, use_custom=False):
    """Returns (norm(x + residual), x + residual). The kernel does it in place in one pass."""
    if _use_kernel(use_custom, x, residual, w):
        x, residual = x.contiguous(), residual.contiguous()
        torch.ops.tiny_infer.fused_add_rms_norm(x, residual, w, eps)
        return x, residual
    return fused_add_rms_norm_ref(x, residual, w, eps)


def chunked_prefill_attention(q, k_chunk, v_chunk, k_cache, v_cache, block_table, ctx, scale,
                              use_custom=False):
    """Dispatch point for the G6 FlashAttention-style kernel. Slice 1 (Dec 1, 2026) extracts the
    prefill path into this seam and pins it with tests; the CUDA kernel lands in slice 2 and
    hooks in here (torch.ops.tiny_infer.chunked_prefill_attention, same arguments plus the
    output tensor), with no call-site change. Until then this is the PyTorch reference above,
    on CPU and on GPU alike; use_custom is accepted now so the signature is already final."""
    return chunked_prefill_attention_ref(q, k_chunk, v_chunk, k_cache, v_cache, block_table, ctx,
                                         scale)


def paged_decode_attention(q, k_cache, v_cache, block_tables, context_lens, scale, max_context_len,
                           use_custom=False, partition_size: int = 128):
    if _use_kernel(use_custom, q, k_cache, v_cache):
        q = q.contiguous()
        out = torch.empty_like(q)
        torch.ops.tiny_infer.paged_decode_attention(
            out, q, k_cache, v_cache, block_tables, context_lens, float(scale), int(max_context_len),
            int(partition_size))
        return out
    return paged_decode_attention_ref(q, k_cache, v_cache, block_tables, context_lens, scale, max_context_len)


def rope_kv_write(q, k, v, cos, sin, positions, slot_mapping, k_cache, v_cache, use_custom=False):
    """Fused RoPE + KV-cache write (G4 slice 1). Returns (q, k) with RoPE applied; the RoPE'd k
    and the raw v are written into the paged cache at slot_mapping. On CPU, or without custom
    kernels, this is the plain PyTorch path the model used before G4, so behaviour is identical.
    The kernel mutates q and k in place; the reference returns new tensors."""
    if use_custom:
        if not _KERNELS_LOADED:
            raise RuntimeError("use_custom_kernels=True but kernels are not loaded; call ops.load_kernels()")
        if (all(t.is_cuda and t.dtype == torch.float16 for t in (q, k, v, cos, sin, k_cache, v_cache))
                and positions.is_cuda and slot_mapping.is_cuda
                and positions.dtype == torch.int64 and slot_mapping.dtype == torch.int64):
            q, k = q.contiguous(), k.contiguous()
            v = v.contiguous()
            torch.ops.tiny_infer.rope_kv_write(
                q, k, v, cos, sin, positions, slot_mapping, k_cache, v_cache)
            return q, k
    return rope_kv_write_ref(q, k, v, cos, sin, positions, slot_mapping, k_cache, v_cache)
