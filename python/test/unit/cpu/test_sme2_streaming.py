import platform

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.cpu.target_info import get_darwin_sme_max_bits, supplement_aarch64_features


def has_darwin_sme2() -> bool:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    return "sme2" in supplement_aarch64_features(()) and get_darwin_sme_max_bits() == 512


requires_darwin_sme2 = pytest.mark.skipif(
    not has_darwin_sme2(), reason="requires Apple Arm SME2"
)


@triton.jit
def _streaming_store_kernel(output):
    tl.store(output, 73)


@triton.jit
def _sme2_g128_dot_kernel(lhs, rhs, output):
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 128)
    cols = tl.arange(0, 16)
    a = tl.load(lhs + rows[:, None] * 128 + reduction[None, :])
    b = tl.load(rhs + reduction[:, None] * 16 + cols[None, :])
    result = tl.dot(a, b, out_dtype=tl.int32)
    tl.store(output + rows[:, None] * 16 + cols[None, :], result)


@triton.jit
def _sme2_g128_grouped_packed_kernel(
    lhs_data,
    lhs_scale,
    lhs_zero_point,
    rhs_data,
    rhs_scale,
    rhs_weighted_sum,
    output,
    K: tl.constexpr,
    OFFSET: tl.constexpr,
    EXTRA_DOT: tl.constexpr,
    REUSE_SCALE: tl.constexpr,
):
    groups = K // 128
    lhs_lanes = tl.arange(0, 2048)
    rhs_lanes = tl.arange(0, 1024)
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 16)
    result0 = tl.zeros((16, 16), tl.float32)
    result1 = tl.zeros((16, 16), tl.float32)
    if REUSE_SCALE:
        saved_scale = tl.load(rhs_scale + cols)
        tl.store(rhs_scale + cols, 0.)
    for group in tl.range(0, groups, loop_unroll_factor=1):
        lhs_packed0 = tl.load(
            lhs_data + group * 2048 + lhs_lanes
        ).reshape((4, 8, 16, 4))
        lhs_packed1 = tl.load(
            lhs_data + groups * 2048 + group * 2048 + lhs_lanes
        ).reshape((4, 8, 16, 4))
        lhs0 = lhs_packed0.permute(2, 0, 1, 3).reshape((16, 128))
        lhs1 = lhs_packed1.permute(2, 0, 1, 3).reshape((16, 128))
        rhs_packed = tl.load(
            rhs_data + group * 1024 + rhs_lanes
        ).reshape((4, 8, 16, 2))
        rhs_low = (rhs_packed << 4).to(tl.int8)
        rhs_high = (rhs_packed & 0xF0).to(tl.int8)
        rhs = (
            tl.join(rhs_low, rhs_high)
            .reshape((4, 8, 16, 4))
            .permute(0, 1, 3, 2)
            .reshape((128, 16))
        )
        scale = saved_scale if REUSE_SCALE else tl.load(rhs_scale + group * 16 + cols)
        result0 += tl.dot(lhs0, rhs, out_dtype=tl.int32).to(tl.float32) * scale[None, :]
        result1 += tl.dot(lhs1, rhs, out_dtype=tl.int32).to(tl.float32) * scale[None, :]

    if EXTRA_DOT:
        # A second ZA user must not corrupt either panel of the reduction.
        inner = tl.arange(0, 128)
        a = tl.load(lhs_data + rows[:, None] * 128 + inner[None, :])
        b = tl.load(lhs_data + inner[:, None] * 16 + cols[None, :])
        extra = tl.dot(a, b, out_dtype=tl.int32)
        tl.store(output + 512 + rows[:, None] * 16 + cols[None, :], extra.to(tl.bfloat16))

    weighted_sum = tl.load(rhs_weighted_sum + cols) + OFFSET
    scale0 = tl.load(lhs_scale + rows)
    scale1 = tl.load(lhs_scale + 16 + rows)
    zero0 = tl.load(lhs_zero_point + rows)
    zero1 = tl.load(lhs_zero_point + 16 + rows)
    result0 -= zero0[:, None] * weighted_sum[None, :]
    result1 -= zero1[:, None] * weighted_sum[None, :]
    result0 *= scale0[:, None] * (1.0 / 16.0)
    result1 *= scale1[:, None] * (1.0 / 16.0)
    tl.store(output + rows[:, None] * 16 + cols[None, :], result0.to(tl.bfloat16))
    tl.store(output + (16 + rows[:, None]) * 16 + cols[None, :], result1.to(tl.bfloat16))


def _pack_g128_lhs(lhs: torch.Tensor) -> torch.Tensor:
    m, k = lhs.shape
    return (
        lhs.reshape(m // 16, 16, k // 128, 4, 8, 4)
        .permute(0, 2, 3, 4, 1, 5)
        .contiguous()
        .reshape(-1)
    )


@triton.jit
def _sme2_w8_packed_full_k(lhs, rhs, output, side, K: tl.constexpr,
                          INITIAL: tl.constexpr, SIDE_EFFECT: tl.constexpr, REUSE_LHS: tl.constexpr):
    lanes = tl.arange(0, 2048)
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 16)
    acc = tl.full((16, 16), INITIAL, tl.int32)
    if REUSE_LHS:
        saved_a = tl.load(lhs + lanes).reshape(32, 16, 4)
        tl.store(lhs + lanes, 0)
    for group in tl.range(0, K // 128, loop_unroll_factor=1):
        a = saved_a if REUSE_LHS else tl.load(lhs + group * 2048 + lanes).reshape(32, 16, 4)
        b = tl.load(rhs + group * 2048 + lanes).reshape(32, 16, 4)
        a = a.permute(1, 0, 2).reshape(16, 128)
        b = b.permute(0, 2, 1).reshape(128, 16)
        acc += tl.dot(a, b, out_dtype=tl.int32)
        if SIDE_EFFECT:
            tl.store(side + group, group + 7)
    tl.store(output + rows[:, None] * 16 + cols[None, :], acc)


@requires_darwin_sme2
@pytest.mark.parametrize("k,initial,side_effect,reuse", [
    (128, 0, False, False), (256, 0, False, False), (4096, 0, False, False),
    (256, 7, False, False), (256, 0, True, False), (256, 0, False, True),
])
def test_sme2_w8_packed_full_k(k, initial, side_effect, reuse):
    torch.manual_seed(491)
    lhs = torch.randint(-128, 128, (16, k), dtype=torch.int8)
    rhs = torch.randint(-128, 128, (16, k), dtype=torch.int8)
    def pack(x):
        return x.reshape(16, k // 128, 32, 4).permute(1, 2, 0, 3).contiguous()
    output = torch.empty((16, 16), dtype=torch.int32)
    side = torch.full((k // 128,), -1, dtype=torch.int32)
    args = (pack(lhs), pack(rhs), output, side)
    meta = dict(K=k, INITIAL=initial, SIDE_EFFECT=side_effect, REUSE_LHS=reuse,
                enable_sme2=True, enable_fast_math=False)
    if side_effect:
        # The fusion correctly declines the observable store. LLVM's generic
        # locally-streaming fallback currently leaks an SVE zero into the
        # prologue; reject that unsafe binary, then verify the ordinary CPU
        # fallback preserves both the integer result and the store.
        with pytest.raises(RuntimeError, match="Unsafe non-streaming SVE"):
            _sme2_w8_packed_full_k.warmup(*args, grid=(1,), **meta)
        meta['enable_sme2'] = False
    compiled = _sme2_w8_packed_full_k.warmup(*args, grid=(1,), **meta)
    if initial == 0 and not side_effect and not reuse:
        # Full K stays in ZA; one static body has 32 MOPA instructions.
        assert compiled.asm["asm"].count("smopa") == 32
        if k > 128:
            assert len(compiled.asm["asm"].splitlines()) < 1500
    elif not reuse:
        # Reject variants whose state/effects the loop rewrite cannot preserve.
        assert "smopa" not in compiled.asm["asm"]
    _sme2_w8_packed_full_k[(1,)](*args, **meta)
    if reuse:
        assert torch.count_nonzero(args[0][0]) == 0
        lhs = lhs[:, :128].repeat(1, k // 128)
    expected = lhs.to(torch.int64) @ rhs.to(torch.int64).T + initial
    assert torch.equal(output.to(torch.int64), expected)
    assert torch.equal(side, torch.arange(k // 128, dtype=torch.int32) + 7
                       if side_effect else torch.full_like(side, -1))


def _pack_g128_rhs(rhs: torch.Tensor) -> torch.Tensor:
    k, n = rhs.shape
    q4 = (
        rhs.reshape(k // 128, 4, 8, 4, n // 16, 16)
        .permute(4, 0, 1, 2, 5, 3)
        .contiguous()
    )
    low0 = (q4[..., 0].to(torch.int16) & 15).to(torch.uint8)
    high0 = ((q4[..., 1].to(torch.int16) & 15) << 4).to(torch.uint8)
    low1 = (q4[..., 2].to(torch.int16) & 15).to(torch.uint8)
    high1 = ((q4[..., 3].to(torch.int16) & 15) << 4).to(torch.uint8)
    return torch.stack((low0 | high0, low1 | high1), dim=-1).reshape(-1)


@triton.jit
def _sme2_w8_four_za_kernel(lhs, rhs, output, K: tl.constexpr):
    lanes = tl.arange(0, 2048)
    rows, cols = tl.arange(0, 16), tl.arange(0, 16)
    c00 = tl.zeros((16, 16), tl.int32)
    c01 = tl.zeros((16, 16), tl.int32)
    c10 = tl.zeros((16, 16), tl.int32)
    c11 = tl.zeros((16, 16), tl.int32)
    for group in tl.range(0, K // 128, loop_unroll_factor=1):
        a0 = tl.load(lhs + group * 2048 + lanes).reshape(32, 16, 4)
        a1 = tl.load(lhs + 16 * K + group * 2048 + lanes).reshape(32, 16, 4)
        b0 = tl.load(rhs + group * 2048 + lanes).reshape(32, 16, 4)
        b1 = tl.load(rhs + 16 * K + group * 2048 + lanes).reshape(32, 16, 4)
        a0, a1 = a0.permute(1, 0, 2).reshape(16, 128), a1.permute(1, 0, 2).reshape(16, 128)
        b0, b1 = b0.permute(0, 2, 1).reshape(128, 16), b1.permute(0, 2, 1).reshape(128, 16)
        c00 += tl.dot(a0, b0, out_dtype=tl.int32)
        c01 += tl.dot(a0, b1, out_dtype=tl.int32)
        c10 += tl.dot(a1, b0, out_dtype=tl.int32)
        c11 += tl.dot(a1, b1, out_dtype=tl.int32)
    offset = rows[:, None] * 32 + cols[None, :]
    tl.store(output + offset, c00)
    tl.store(output + offset + 16, c01)
    tl.store(output + offset + 512, c10)
    tl.store(output + offset + 528, c11)


@requires_darwin_sme2
@pytest.mark.parametrize('k', [256, 4096])
def test_sme2_w8_four_za_full_k(k):
    torch.manual_seed(817)
    lhs, rhs = [torch.randint(-128, 128, (32, k), dtype=torch.int8) for _ in range(2)]
    def pack(x):
        return x.reshape(2, 16, k // 128, 32, 4).permute(0, 2, 3, 1, 4).contiguous()
    output = torch.empty((32, 32), dtype=torch.int32)
    args = (pack(lhs), pack(rhs), output)
    meta = dict(K=k, enable_sme2=True, enable_fast_math=False)
    compiled = _sme2_w8_four_za_kernel.warmup(*args, grid=(1,), **meta)
    assembly = compiled.asm['asm']
    assert assembly.count('smopa') == 128
    for tile in range(4):
        assert f'smopa\tza{tile}.s' in assembly
    _sme2_w8_four_za_kernel[(1,)](*args, **meta)
    assert torch.equal(output.to(torch.int64), lhs.to(torch.int64) @ rhs.to(torch.int64).T)


def test_streaming_does_not_change_ordinary_launches():
    output = torch.zeros(1, dtype=torch.int32)
    normal = _streaming_store_kernel[(1,)](output)
    assert output.item() == 73 and "smstart" not in normal.asm["asm"]
    output.zero_()
    if has_darwin_sme2():
        streaming = _streaming_store_kernel[(1,)](output, enable_sme2=True)
        assert "smstart" in streaming.asm["asm"] and output.item() == 73
        assert streaming.hash != normal.hash
        with pytest.raises(ValueError, match="second C entry"):
            _streaming_store_kernel.warmup(output, grid=(1,), enable_sme2=True,
                                           enable_single_program_entry=True)
    else:
        with pytest.raises(RuntimeError, match="Apple Arm SME2"):
            _streaming_store_kernel.warmup(output, grid=(1,), enable_sme2=True)
        assert output.item() == 0
    output.zero_()
    again = _streaming_store_kernel[(1,)](output)
    assert again.hash == normal.hash and output.item() == 73


@requires_darwin_sme2
@pytest.mark.parametrize("bits", [0, 512])
def test_sme2_streaming_kernel_abi(bits):
    output = torch.zeros(1, dtype=torch.int32)
    compiled = _streaming_store_kernel.warmup(
        output,
        grid=(1,),
        enable_sme2=True,
        sme_vector_bits=bits,
    )
    assembly = compiled.asm["asm"]
    assert "smstart" in assembly
    assert "smstop" in assembly
    assert ("vscale_range(4,4)" in compiled.asm["llir"].replace(" ", "")) == bool(bits)

    _streaming_store_kernel[(1,)](output, enable_sme2=True, sme_vector_bits=bits)
    assert output.item() == 73


@requires_darwin_sme2
def test_sme2_g128_dot_lowering():
    torch.manual_seed(0)
    lhs = torch.randint(-8, 8, (16, 128), dtype=torch.int8)
    rhs = torch.randint(-8, 8, (128, 16), dtype=torch.int8)
    output = torch.empty((16, 16), dtype=torch.int32)
    compiled = _sme2_g128_dot_kernel.warmup(
        lhs, rhs, output, grid=(1,), enable_sme2=True
    )
    assembly = compiled.asm["asm"]
    assert assembly.count("smopa") == 32

    _sme2_g128_dot_kernel[(1,)](lhs, rhs, output, enable_sme2=True)
    expected = lhs.to(torch.int32) @ rhs.to(torch.int32)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@requires_darwin_sme2
@pytest.mark.parametrize("k,offset,extra,reuse", [
    (128, 0., False, False), (256, 0., False, False), (256, 1., True, False), (256, 0., False, True),
])
def test_sme2_g128_group_loop_lowering(k, offset, extra, reuse):
    torch.manual_seed(1)
    m, n = 32, 16
    lhs = torch.randint(-128, 128, (m, k), dtype=torch.int8)
    rhs = torch.randint(-8, 8, (k, n), dtype=torch.int8)
    groups = k // 128
    lhs_scale = torch.randint(1, 5, (m,), dtype=torch.float32) / 8
    lhs_zero_point = torch.randint(-4, 5, (m,), dtype=torch.float32)
    rhs_scale = torch.randint(1, 5, (groups, n), dtype=torch.float32) / 8
    if reuse:
        rhs_scale[1:] = rhs_scale[0]
    rhs_weighted_sum = torch.zeros(n, dtype=torch.float32)
    for group in range(groups):
        begin = group * 128
        end = begin + 128
        rhs_weighted_sum += (
            rhs[begin:end].to(torch.float32).sum(dim=0)
            * 16
            * rhs_scale[group]
        )
    output = torch.empty((m + (16 if extra else 0), n), dtype=torch.bfloat16)
    args = (
        _pack_g128_lhs(lhs),
        lhs_scale,
        lhs_zero_point,
        _pack_g128_rhs(rhs),
        rhs_scale.flatten().clone(),
        rhs_weighted_sum,
        output,
    )
    meta = {"K": k, "OFFSET": offset, "EXTRA_DOT": extra, "REUSE_SCALE": reuse, "enable_sme2": True}
    if extra:
        meta.update(enable_fp_fusion=False, enable_fast_math=False)
    compiled = _sme2_g128_grouped_packed_kernel.warmup(
        *args, grid=(1,), **meta
    )
    assert compiled.asm["asm"].count("smopa") == (96 if extra else 64)
    if extra:
        assert "llvm.aarch64.sve.fmla" not in compiled.asm["llir"]
        assert "llvm.aarch64.sve.fmls" not in compiled.asm["llir"]

    _sme2_g128_grouped_packed_kernel[(1,)](*args, **meta)
    if reuse:
        assert torch.count_nonzero(args[4][:n]) == 0
    expected = torch.zeros((m, n), dtype=torch.float32)
    for group in range(groups):
        begin = group * 128
        end = begin + 128
        dot = lhs[:, begin:end].to(torch.int32) @ rhs[begin:end].to(torch.int32)
        expected += dot.to(torch.float32) * rhs_scale[group]
    expected *= lhs_scale[:, None]
    expected -= (
        lhs_zero_point[:, None]
        * (rhs_weighted_sum[None, :] + offset)
        * lhs_scale[:, None]
        * (1.0 / 16.0)
    )
    if extra:
        panel = args[0][:2048].int()
        expected_extra = panel.view(16, 128) @ panel.view(128, 16)
        torch.testing.assert_close(output[m:], expected_extra.to(torch.bfloat16), rtol=0, atol=0)
    torch.testing.assert_close(output[:m], expected.to(torch.bfloat16), rtol=0, atol=0)
