# Experimental Apple CPU SME2 kernels

The CPU backend supports ordinary Arm kernels and per-kernel streaming
code in the same process. The streaming path requires Darwin arm64, SME2,
and a reported maximum streaming vector length of 64 bytes
(`hw.optional.arm.sme_max_svl_b`). The packed layout assumes that the
active streaming length is 512 bits. It was validated on Apple M5 Pro.

Use `enable_sme2=True` on a specific launch only. A request on an
unsupported target fails before lowering. With the option omitted the
existing NEON and SVE2/I8MM selection applies, including on CIX P1.
Request the optional single-program C entry on ordinary kernels only.
The streaming ABI and this additional C entry cannot be combined on one
kernel.

## W8 full-K lowering

The CPU dot conversion pass recognizes zero-initialized, packed INT8
16x128-by-128x16 loop reductions. It keeps the INT32 accumulator in ZA across
K groups, instead of spilling each partial dot into general vector registers.
A loop with an observable side effect or unsupported initial state must not
be silently rewritten. Tests compare with an independent INT64 PyTorch dot
and verify observable stores and generated SMOPA instructions.

`sme_vector_bits=512` adds LLVM `vscale_range(4,4)` to explicitly opted-in
kernels. It is intended for validated packed kernels, not arbitrary vector
code. BF16 output conversion preserves round-to-nearest-even behavior.

Apple supports streaming SME without ordinary SVE. The compiler excludes
non-streaming SVE features and rejects assembly containing explicit Z/P
operands before SMSTART or after SMSTOP. This is a conservative check, not a
general control-flow proof; it rejects unsupported code rather than launching
an illegal instruction. The ordinary CPU fallback remains available.

The port preserves the base branch's A720 store workaround, Arm assembler
feature mapping and fixed-width packed-loop buffering. Earlier G128 lowering
is retained as shared compiler infrastructure; Qwen-Image uses W8A8 weights.

## Build and regression

Build this checkout using the standard Triton source build with matching LLVM,
Python development headers, pybind11 and the pinned SLEEF submodule. Build
artifacts from another checkout do not validate this source tree. On macOS,
configure `TRITON_LOCAL_LIBOMP_PATH` and `TRITON_SYS_PATH` to an OpenMP prefix
with `include/omp.h` and `lib/libomp.dylib`; use the PyTorch-compatible runtime.

```bash
make PYTHON=/path/to/python3.11
python -m pytest -s --tb=short --device cpu \
  python/test/unit/cpu/test_opt.py \
  python/test/unit/cpu/test_target_info.py \
  python/test/unit/cpu/test_sme2_streaming.py \
  python/test/unit/cpu/test_sve2_i8mm.py
```

The numerical tests also exercise the ordinary cache entry before and
after a streaming request. On unsupported hosts the same test checks that
a rejected request leaves the ordinary launch usable.
