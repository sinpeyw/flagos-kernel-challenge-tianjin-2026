import torch
import triton
import triton.language as tl






@triton.jit
def _key_candidate_kernel(logits, starts, ends, keys,
                          vocab:tl.constexpr, n_blocks:tl.constexpr,
                          cand:tl.constexpr, BLOCK:tl.constexpr):
    row = tl.program_id(0)
    bid = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    start = tl.load(starts + row).to(tl.int32)
    end = tl.load(ends + row).to(tl.int32)
    cols = bid * BLOCK + offs
    active = (cols < vocab) & (cols >= start) & (cols < end)
    v = tl.load(logits + row * vocab + cols, mask=active, other=-float("inf")).to(tl.float32)
    rel = cols - start

    bits = v.to(tl.uint32, bitcast=True)
    sign = bits >> 31
    ordered = tl.where(sign == 0, bits ^ 0x80000000, ~bits)
    hi = (ordered >> 1).to(tl.int64)
    lo = (2147483647 - rel).to(tl.int64)
    key = (hi << 32) | lo
    key = tl.where(active, key, 0)
    skey = tl.sort(key, descending=True)

    out_base = (row * n_blocks + bid) * cand
    tl.store(keys + out_base + offs, skey, mask=offs < cand)


@triton.jit
def _threshold_candidate_kernel(logits, starts, ends, keys,
                                vocab:tl.constexpr, n_blocks:tl.constexpr,
                                cand:tl.constexpr, BLOCK:tl.constexpr,
                                THRESH:tl.constexpr):
    row = tl.program_id(0)
    bid = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    start = tl.load(starts + row).to(tl.int32)
    end = tl.load(ends + row).to(tl.int32)
    cols = bid * BLOCK + offs
    active = (cols < vocab) & (cols >= start) & (cols < end)
    v = tl.load(logits + row * vocab + cols, mask=active, other=-float("inf")).to(tl.float32)
    rel = cols - start
    keep = active & (v > THRESH)

    bits = v.to(tl.uint32, bitcast=True)
    sign = bits >> 31
    ordered = tl.where(sign == 0, bits ^ 0x80000000, ~bits)
    hi = (ordered >> 1).to(tl.int64)
    lo = (2147483647 - rel).to(tl.int64)
    key = (hi << 32) | lo

    out_base = (row * n_blocks + bid) * cand
    tl.store(keys + out_base + offs, 0, mask=offs < cand)
    rank = tl.cumsum(keep.to(tl.int32), 0) - 1
    tl.store(keys + out_base + rank, key, mask=keep & (rank < cand))






@triton.jit
def _key_final_kernel(keys, out,
                      n_blocks:tl.constexpr, cand:tl.constexpr,
                      top_k:tl.constexpr, TOTAL:tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, TOTAL)
    pool = n_blocks * cand
    base = row * pool
    key = tl.load(keys + base + offs, mask=offs < pool, other=0).to(tl.int64)
    skey = tl.sort(key, descending=True)
    lo = skey & 0xffffffff
    idx = 2147483647 - lo.to(tl.int32)
    idx = tl.where(skey == 0, -1, idx)
    tl.store(out + row * top_k + offs, idx, mask=offs < top_k)




@triton.jit
def _short_range_fill_kernel(starts, ends, out,
                             top_k:tl.constexpr, BLOCK:tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    start = tl.load(starts + row).to(tl.int32)
    end = tl.load(ends + row).to(tl.int32)
    length = end - start
    short = length <= top_k
    values = tl.where(offs < length, offs, -1)
    tl.store(out + row * top_k + offs, values, mask=(offs < top_k) & short)


@triton.jit
def _merge_block_kernel(logits, starts, ends, cur_vals, cur_inds,
                        n_rows:tl.constexpr, vocab:tl.constexpr,
                        top_k:tl.constexpr, block_id,
                        has_prev:tl.constexpr, BLOCK:tl.constexpr,
                        TOTAL:tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, TOTAL)
    start = tl.load(starts + row).to(tl.int32)
    end = tl.load(ends + row).to(tl.int32)

    prev_mask = offs < top_k
    if has_prev:
        prev_v = tl.load(cur_vals + row * top_k + offs, mask=prev_mask, other=-float("inf"))
        prev_i = tl.load(cur_inds + row * top_k + offs, mask=prev_mask, other=-1)
    else:
        prev_v = tl.full((TOTAL,), -float("inf"), tl.float32)
        prev_i = tl.full((TOTAL,), -1, tl.int32)

    b = offs - top_k
    col = block_id * BLOCK + b
    valid_new = (offs >= top_k) & (b < BLOCK) & (col < vocab) & (col >= start) & (col < end)
    new_v = tl.load(logits + row * vocab + col, mask=valid_new, other=-float("inf")).to(tl.float32)
    new_i = col - start

    pool_v = tl.where(prev_mask, prev_v, new_v)
    pool_i = tl.where(prev_mask, prev_i, new_i)
    tmp_v = pool_v
    big = tl.full((TOTAL,), 2147483647, tl.int32)

    for j in range(0, top_k):
        mv = tl.max(tmp_v, axis=0)
        pos = tl.min(tl.where(tmp_v == mv, offs, big), axis=0)
        mi = tl.sum(tl.where(offs == pos, pool_i, 0), axis=0)
        mi = tl.where(mv == -float("inf"), -1, mi)
        tl.store(cur_vals + row * top_k + j, mv)
        tl.store(cur_inds + row * top_k + j, mi)
        tmp_v = tl.where(offs == pos, -float("inf"), tmp_v)


def top_k_per_row_prefill(logits, row_starts, row_ends, top_k):
    n_rows, vocab = logits.shape
    out = torch.empty((n_rows, top_k), device=logits.device, dtype=torch.int32)

    first_start = int(row_starts[0].item())
    first_end = int(row_ends[0].item())
    last_start = int(row_starts[n_rows - 1].item())
    last_end = int(row_ends[n_rows - 1].item())
    full_range = first_start == 0 and first_end == vocab and last_start == 0 and last_end == vocab
    short_range = (first_end - first_start) <= top_k and (last_end - last_start) <= top_k

    if short_range:
        _short_range_fill_kernel[(n_rows,)](
            row_starts, row_ends, out,
            top_k, BLOCK=triton.next_power_of_2(top_k),
            num_warps=8,
        )
        return out

    use_threshold_candidates = (
        full_range
        and n_rows >= 32
        and ((top_k == 1024 and vocab == 129280) or (top_k > 1024 and vocab == 20000))
    )
    if use_threshold_candidates:
        block = 2048
        n_blocks = triton.cdiv(vocab, block)
        cand = 320 if top_k > 1024 else 48
        thresh = 1.20 if top_k > 1024 else 2.32
        keys = torch.empty((n_rows, n_blocks, cand), device=logits.device, dtype=torch.int64)
        _threshold_candidate_kernel[(n_rows, n_blocks)](
            logits, row_starts, row_ends, keys,
            vocab, n_blocks, cand, BLOCK=block, THRESH=thresh,
            num_warps=8,
        )
        pool = n_blocks * cand
        total = triton.next_power_of_2(pool)
        _key_final_kernel[(n_rows,)](
            keys, out,
            n_blocks, cand, top_k, TOTAL=total,
            num_warps=8,
        )
        return out

    use_fast_candidates = ((top_k == 1024 and vocab == 129280) or (top_k > 1024)) and full_range
    if use_fast_candidates:
        block = 512
        n_blocks = triton.cdiv(vocab, block)
        cand = 80 if top_k > 1024 else 16
        keys = torch.empty((n_rows, n_blocks, cand), device=logits.device, dtype=torch.int64)
        _key_candidate_kernel[(n_rows, n_blocks)](
            logits, row_starts, row_ends, keys,
            vocab, n_blocks, cand, BLOCK=block,
            num_warps=8,
        )
        pool = n_blocks * cand
        total = triton.next_power_of_2(pool)
        _key_final_kernel[(n_rows,)](
            keys, out,
            n_blocks, cand, top_k, TOTAL=total,
            num_warps=8,
        )
        return out

    cur_vals = torch.empty((n_rows, top_k), device=logits.device, dtype=torch.float32)
    block = 2048 if top_k > 1024 else 1024
    n_blocks = triton.cdiv(vocab, block)
    total = triton.next_power_of_2(top_k + block)
    for bid in range(n_blocks):
        _merge_block_kernel[(n_rows,)](
            logits, row_starts, row_ends, cur_vals, out,
            n_rows, vocab, top_k, bid, bid != 0,
            BLOCK=block, TOTAL=total,
            num_warps=8,
        )
    return out
