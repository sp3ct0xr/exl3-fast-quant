"""
Block-packed symmetric accumulation for the calibration Hessians: H += x^T x stored as the upper triangle in
PACK_BLOCK x PACK_BLOCK blocks (diagonal blocks kept whole), which halves the memory of a captured Hessian and
lets the accumulation skip the lower-triangle tiles. The full matrix is only reconstructed when a tensor is
finalized for quantization (see finalize_capture_H).

Block (bi, bj) with bi <= bj lives at index bi * nb - bi * (bi - 1) / 2 + (bj - bi), row-major over the upper
triangle of the nb x nb block grid.
"""

import torch
import triton
import triton.language as tl

PACK_BLOCK = 64


def num_blocks(n: int) -> int:
    nb = -(-n // PACK_BLOCK)
    return nb * (nb + 1) // 2


def packed_numel(n: int) -> int:
    return num_blocks(n) * PACK_BLOCK * PACK_BLOCK


def resolve_H_count(hd: dict) -> int | float:
    """Resolve optional deferred GPU `count_t` scalar tensor into plain `hd['count']` once."""
    ct = hd.pop("count_t", None)
    if ct is not None:
        hd["count"] = hd["count"] + int(ct.item())
    return hd["count"]


def merge_H_count(dst: dict, src: dict) -> None:
    """Zero-sync merge of Hessian sample counts (`count` + optional GPU `count_t`) from `src` into `dst`."""
    dst["count"] = dst["count"] + src["count"]
    sct = src.get("count_t")
    if sct is not None:
        dct = dst.get("count_t")
        if dct is None:
            dst["count_t"] = sct.to(dst["H"].device).clone()
        else:
            dct.add_(sct.to(dct.device))


# Fixed launch geometry: candidates verified for <=1e-5 relative error and <101,376 B SMEM on GB10 (sm_121).
_BK = 32
_FLUSH = 64
_GROUP_M = 4
_NUM_WARPS = 4
_NUM_STAGES = 3


@triton.jit
def _tri_from_pid(pid, nb):
    """Closed-form upper-triangular row-major index: pid -> (bi, bj) with 0 <= bi <= bj < nb."""
    pid64 = pid.to(tl.int64)
    nb64 = nb.to(tl.int64)
    total = (nb64 * (nb64 + 1)) >> 1
    r = total - 1 - pid64
    disc = (8 * r + 1).to(tl.float64)
    k = ((tl.sqrt(disc) - 1.0) * 0.5).to(tl.int64)
    k = tl.where(((k + 1) * (k + 2)) >> 1 <= r, k + 1, k)
    k = tl.where((k * (k + 1)) >> 1 > r, k - 1, k)
    rem = r - ((k * (k + 1)) >> 1)
    bi = (nb64 - 1 - k).to(tl.int32)
    bj = (nb64 - 1 - rem).to(tl.int32)
    return bi, bj


@triton.jit
def _swizzled_tri_from_pid(pid, nb, GROUP_M: tl.constexpr):
    """L2-friendly GROUP_M-band swizzled upper-triangle index -> (bi, bj, canonical_packed_idx)."""
    pid64 = pid.to(tl.int64)
    bi_raw, _ = _tri_from_pid(pid64, nb)
    r0 = (bi_raw // GROUP_M) * GROUP_M
    h = tl.minimum(GROUP_M, nb - r0)
    r0_64 = r0.to(tl.int64)
    nb64 = nb.to(tl.int64)
    band_start = r0_64 * nb64 - ((r0_64 * (r0_64 - 1)) >> 1)
    local = pid64 - band_start
    tri = (h.to(tl.int64) * (h + 1)) >> 1
    in_tri = local < tri
    lbi, lbj = _tri_from_pid(tl.where(in_tri, local, 0), h)
    lr = tl.where(in_tri, 0, local - tri)
    h64 = h.to(tl.int64)
    bi = tl.where(in_tri, r0 + lbi, r0 + (lr % h64).to(tl.int32))
    bj = tl.where(in_tri, r0 + lbj, r0 + h + (lr // h64).to(tl.int32))
    bi64 = bi.to(tl.int64)
    packed_idx = bi64 * nb64 - ((bi64 * (bi64 - 1)) >> 1) + (bj - bi).to(tl.int64)
    return bi, bj, packed_idx


@triton.jit
def _syrk_packed_kernel(
    x_ptr, out_ptr, mask_ptr, T, n, nb, stride_t,
    B: tl.constexpr, BK: tl.constexpr, FLUSH: tl.constexpr,
    IEEE: tl.constexpr, HAS_MASK: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    bi, bj, packed_idx = _swizzled_tri_from_pid(pid, nb, GROUP_M)
    offs_i = bi * B + tl.arange(0, B)
    offs_j = bj * B + tl.arange(0, B)
    offs_k = tl.arange(0, BK)
    mask_i = offs_i < n
    mask_j = offs_j < n

    # Two (B, B) fp32 accumulators (acc + part) with FLUSH > BK keep accumulated fp32 precision without compiler
    # folding (note: stays within GB10's 101,376 B SMEM ceiling at B=64 for both bf16/fp16 and fp32 IEEE=True)
    acc = tl.zeros((B, B), dtype = tl.float32)
    part = tl.zeros((B, B), dtype = tl.float32)
    stride_t64 = stride_t.to(tl.int64)
    offs_i64 = offs_i.to(tl.int64)
    offs_j64 = offs_j.to(tl.int64)
    for k0 in range(0, T, BK):
        kk = k0 + offs_k
        kk64 = kk.to(tl.int64)
        mask_k = kk < T
        if HAS_MASK:
            rm = tl.load(mask_ptr + kk, mask = mask_k, other = False)
            mask_row = mask_k & rm
        else:
            mask_row = mask_k
        a = tl.load(x_ptr + kk64[:, None] * stride_t64 + offs_i64[None, :], mask = mask_row[:, None] & mask_i[None, :], other = 0.0)
        b = tl.load(x_ptr + kk64[:, None] * stride_t64 + offs_j64[None, :], mask = mask_row[:, None] & mask_j[None, :], other = 0.0)
        if IEEE:
            part = tl.dot(tl.trans(a), b, part, input_precision = "ieee")
        else:
            part = tl.dot(tl.trans(a), b, part)
        if (k0 // BK) % (FLUSH // BK) == (FLUSH // BK) - 1:
            acc += part
            part = tl.zeros((B, B), dtype = tl.float32)
    acc += part

    oi = tl.arange(0, B)
    out = out_ptr + packed_idx * (B * B) + oi[:, None] * B + oi[None, :]
    tl.store(out, tl.load(out) + acc)


def accumulate_(packed: torch.Tensor, x: torch.Tensor, row_mask: torch.Tensor | None = None):
    """packed += x^T x over the rows of x (T, n), fp32 accumulation. Optional bool `row_mask` (T,) zeroes
    excluded rows in the load mask without a host sync. Half/bfloat16 inputs run on the tensor cores (their
    products are exact in fp32); fp32 inputs take the IEEE path"""
    assert x.dim() == 2 and packed.dtype == torch.float and packed.is_cuda and x.device == packed.device and packed.is_contiguous()
    T, n = x.shape
    assert packed.numel() == packed_numel(n), "packed Hessian size"
    has_mask = row_mask is not None
    if has_mask:
        assert row_mask.shape == (T,) and row_mask.dtype == torch.bool and row_mask.device == packed.device
        if row_mask.stride(0) != 1:
            row_mask = row_mask.contiguous()
    if x.dtype not in (torch.half, torch.bfloat16, torch.float):
        x = x.float()
    if x.stride(1) != 1:
        x = x.contiguous()
    if T == 0 or n == 0:
        return
    mask_arg = row_mask if has_mask else x
    with torch.cuda.device(packed.device):
        _syrk_packed_kernel[(num_blocks(n),)](
            x, packed, mask_arg, T, n, -(-n // PACK_BLOCK), x.stride(0),
            B = PACK_BLOCK, BK = _BK, FLUSH = _FLUSH,
            IEEE = x.dtype == torch.float, HAS_MASK = has_mask, GROUP_M = _GROUP_M,
            num_warps = _NUM_WARPS, num_stages = _NUM_STAGES,
        )


@triton.jit
def _unpack_packed_kernel(packed_ptr, out_ptr, n, nb, B: tl.constexpr):
    """Single-launch symmetric unpack directly into (n, n), clipping boundary blocks in-kernel."""
    pid = tl.program_id(0).to(tl.int64)
    bi, bj = _tri_from_pid(pid, nb)
    oi = tl.arange(0, B)
    ri = bi * B + oi
    rj = bj * B + oi
    blk = tl.load(packed_ptr + pid * (B * B) + oi[:, None] * B + oi[None, :])
    n64 = n.to(tl.int64)
    mask_ij = (ri < n)[:, None] & (rj < n)[None, :]
    tl.store(out_ptr + ri.to(tl.int64)[:, None] * n64 + rj.to(tl.int64)[None, :], blk, mask = mask_ij)
    if bi != bj:
        mask_ji = (rj < n)[:, None] & (ri < n)[None, :]
        tl.store(out_ptr + rj.to(tl.int64)[:, None] * n64 + ri.to(tl.int64)[None, :], tl.trans(blk), mask = mask_ji)


def unpack(packed: torch.Tensor, n: int) -> torch.Tensor:
    """Full symmetric (n, n) matrix from the block-packed upper triangle, built directly into an (n, n)
    allocation in a single Triton launch when on CUDA"""
    B = PACK_BLOCK
    nb = -(-n // B)
    assert packed.numel() == packed_numel(n), "packed Hessian size"
    if packed.is_cuda:
        if not packed.is_contiguous():
            packed = packed.contiguous()
        out = torch.empty((n, n), dtype = packed.dtype, device = packed.device)
        if n > 0:
            with torch.cuda.device(packed.device):
                _unpack_packed_kernel[(nb * (nb + 1) // 2,)](
                    packed, out, n, nb, B = B, num_warps = 8,
                )
        return out
    blocks = packed.view(nb * (nb + 1) // 2, B, B)
    full = torch.empty((nb * B, nb * B), dtype = packed.dtype, device = packed.device)
    fv = full.view(nb, B, nb, B)
    start = 0
    for bi in range(nb):
        row = blocks[start : start + nb - bi]                        # blocks (bi, bi..nb-1)
        fv[bi, :, bi:, :] = row.permute(1, 0, 2)
        if bi + 1 < nb:
            fv[bi + 1:, :, bi, :] = row[1:].transpose(1, 2)           # mirrored into the lower triangle
        start += nb - bi
    return full if nb * B == n else full[:n, :n].contiguous()


def pack(full: torch.Tensor) -> torch.Tensor:
    """Block-packed upper triangle of a symmetric (n, n) matrix (the inverse of unpack)"""
    B = PACK_BLOCK
    n = full.shape[0]
    nb = -(-n // B)
    if nb * B != n:
        padded = torch.zeros((nb * B, nb * B), dtype = full.dtype, device = full.device)
        padded[:n, :n] = full
        full = padded
    fv = full.view(nb, B, nb, B)
    packed = torch.empty(packed_numel(n), dtype = full.dtype, device = full.device)
    blocks = packed.view(-1, B, B)
    start = 0
    for bi in range(nb):
        blocks[start : start + nb - bi] = fv[bi, :, bi:, :].permute(1, 0, 2)
        start += nb - bi
    return packed
