# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Thin ctypes veneer over libTritonCPURuntime for the TLE-CPU subset.

Exposes ``flash_attn_decode_bf16`` as a host callable operating on torch
tensors (no JIT compilation). Analogous to ``triton.language.extra.cuda.
libdevice``: a regular Python function dispatching straight into the
pre-compiled C runtime. The named TLE micro-kernels used inside @triton.jit
kernels live in ``tle_ops`` instead; this module is for the coarse-grained
decode attention that FlagGems calls directly from the host.
"""
import ctypes
from pathlib import Path

import triton as _triton

_rt = None


def _get_rt():
    """Lazily dlopen libTritonCPURuntime and bind ``flash_attn_decode_bf16``.

    Deferred to first call rather than import time: on macOS the runtime's
    OpenMP symbols are left undefined (dynamic_lookup) and resolved from the
    libomp that PyTorch loads, so the library can only be opened once torch is
    imported. Opening it eagerly here would break ``import triton`` in
    torch-free processes.
    """
    global _rt
    if _rt is not None:
        return _rt
    # libTritonCPURuntime lives in triton._C alongside libtriton. Use the
    # triton package location rather than __file__ (this module is symlinked
    # from third_party/cpu/language/cpu/ into triton/language/extra/cpu/).
    c_dir = Path(_triton.__file__).parent / "_C"
    # macOS may emit a .dylib while Linux emits .so; accept either.
    lib_path = None
    for name in ("libTritonCPURuntime.so", "libTritonCPURuntime.dylib"):
        candidate = c_dir / name
        if candidate.exists():
            lib_path = candidate
            break
    if lib_path is None:
        raise ImportError(
            f"libTritonCPURuntime not found in {c_dir}. Build triton-cpu first."
        )
    rt = ctypes.CDLL(str(lib_path))
    # Must match runtime_flash_attn_decode.cpp:
    #   void flash_attn_decode_bf16(const uint16_t *Q, *K, *V; uint16_t *Out;
    #       int64_t seq_len, head_dim; float sm_scale;
    #       int64_t num_heads, num_kv_heads, stride_kn, stride_vn, stride_kh, stride_vh)
    rt.flash_attn_decode_bf16_strided.argtypes = (
        [ctypes.c_void_p] * 4
        + [ctypes.c_int64, ctypes.c_int64, ctypes.c_float]
        + [ctypes.c_int64] * 6
    )
    rt.flash_attn_decode_bf16_strided.restype = None
    _rt = rt
    return _rt


def _validate_decode(seq_len, head_dim, hq, hkv, stride_k, stride_v):
    if not 0 < head_dim <= 256 or head_dim % 4:
        raise ValueError("head_dim must be a multiple of 4 in [4, 256]")
    if hkv <= 0 or hq <= 0 or hq % hkv:
        raise ValueError("query heads must be a positive multiple of KV heads")
    if seq_len <= 0 or min(stride_k, stride_v) < 0:
        raise ValueError("invalid KV length or sequence stride")


def flash_attn_decode_bf16(q, k, v, out, seq_len, head_dim, sm_scale,
                           n_heads_q, n_heads_kv, stride_k, stride_v):
    """M=1 Flash Attention decode. BF16 inputs, online softmax, GQA.

    Args:
        q:          [Hq, D] bf16
        k, v:       [Hkv, seq_len, D] bf16
        out:        [Hq, D] bf16 (written in-place)
        seq_len:    int, length of k/v
        head_dim:   int, D
        sm_scale:   float, 1/sqrt(D) typically
        n_heads_q:  int, Hq
        n_heads_kv: int, Hkv (GQA: Hq >= Hkv, group size = Hq / Hkv)
        stride_k:   int, k's seq-dim stride in elements
        stride_v:   int, v's seq-dim stride in elements
    """
    import torch

    _validate_decode(seq_len, head_dim, n_heads_q, n_heads_kv, stride_k, stride_v)
    for t in (q, k, v, out):
        if t.device.type != "cpu" or t.dtype != torch.bfloat16 or t.layout != torch.strided:
            raise ValueError("decode requires strided CPU BF16 tensors")
    for t in (q, out):
        if t.shape != (n_heads_q, head_dim) or not t.is_contiguous():
            raise ValueError("Q and output must be contiguous [Hq, D]")
    for t, stride in ((k, stride_k), (v, stride_v)):
        if (t.ndim != 3 or t.shape[0] != n_heads_kv or t.shape[1] < seq_len
                or t.shape[2] != head_dim or t.stride(2) != 1 or t.stride(1) != stride):
            raise ValueError("KV tensor shape or stride mismatch")
    _get_rt().flash_attn_decode_bf16_strided(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
        seq_len, head_dim, sm_scale,
        n_heads_q, n_heads_kv, stride_k, stride_v, k.stride(0), v.stride(0),
    )
