import torch
import triton
import triton.language as tl




















@triton.jit
def _topk6_softplus_renorm_bm2_kernel(x, bias, w_out, i_out, tei_out,
                                      n_tokens:tl.constexpr, n_experts:tl.constexpr,
                                      scale:tl.constexpr, BLOCK:tl.constexpr,
                                      BM:tl.constexpr):
    pid = tl.program_id(0)
    rs = tl.arange(0, BM)
    rows = pid * BM + rs
    offs = tl.arange(0, BLOCK)
    xv = tl.load(x + rows[:, None] * n_experts + offs[None, :]).to(tl.float32)
    sp = tl.where(xv > 20.0, xv, tl.log(1.0 + tl.exp(xv)))
    orig = tl.sqrt(sp)
    bv = tl.load(bias + offs).to(tl.float32)
    choose = orig + bv[None, :]
    big = tl.full((BM, BLOCK), 2147483647, tl.int32)

    mv0 = tl.max(choose, axis=1)
    i0 = tl.min(tl.where(choose == mv0[:, None], offs[None, :], big), axis=1)
    w0 = mv0 - tl.load(bias + i0).to(tl.float32)
    choose = tl.where(offs[None, :] == i0[:, None], -float("inf"), choose)

    mv1 = tl.max(choose, axis=1)
    i1 = tl.min(tl.where(choose == mv1[:, None], offs[None, :], big), axis=1)
    w1 = mv1 - tl.load(bias + i1).to(tl.float32)
    choose = tl.where(offs[None, :] == i1[:, None], -float("inf"), choose)

    mv2 = tl.max(choose, axis=1)
    i2 = tl.min(tl.where(choose == mv2[:, None], offs[None, :], big), axis=1)
    w2 = mv2 - tl.load(bias + i2).to(tl.float32)
    choose = tl.where(offs[None, :] == i2[:, None], -float("inf"), choose)

    mv3 = tl.max(choose, axis=1)
    i3 = tl.min(tl.where(choose == mv3[:, None], offs[None, :], big), axis=1)
    w3 = mv3 - tl.load(bias + i3).to(tl.float32)
    choose = tl.where(offs[None, :] == i3[:, None], -float("inf"), choose)

    mv4 = tl.max(choose, axis=1)
    i4 = tl.min(tl.where(choose == mv4[:, None], offs[None, :], big), axis=1)
    w4 = mv4 - tl.load(bias + i4).to(tl.float32)
    choose = tl.where(offs[None, :] == i4[:, None], -float("inf"), choose)

    mv5 = tl.max(choose, axis=1)
    i5 = tl.min(tl.where(choose == mv5[:, None], offs[None, :], big), axis=1)
    w5 = mv5 - tl.load(bias + i5).to(tl.float32)

    inv = scale / tl.maximum(w0 + w1 + w2 + w3 + w4 + w5, 1.0e-20)
    base = rows * 6
    tl.store(w_out + base + 0, w0 * inv)
    tl.store(w_out + base + 1, w1 * inv)
    tl.store(w_out + base + 2, w2 * inv)
    tl.store(w_out + base + 3, w3 * inv)
    tl.store(w_out + base + 4, w4 * inv)
    tl.store(w_out + base + 5, w5 * inv)
    tl.store(i_out + base + 0, i0.to(tl.int32))
    tl.store(i_out + base + 1, i1.to(tl.int32))
    tl.store(i_out + base + 2, i2.to(tl.int32))
    tl.store(i_out + base + 3, i3.to(tl.int32))
    tl.store(i_out + base + 4, i4.to(tl.int32))
    tl.store(i_out + base + 5, i5.to(tl.int32))
    tl.store(tei_out + base + 0, base + 0)
    tl.store(tei_out + base + 1, base + 1)
    tl.store(tei_out + base + 2, base + 2)
    tl.store(tei_out + base + 3, base + 3)
    tl.store(tei_out + base + 4, base + 4)
    tl.store(tei_out + base + 5, base + 5)


@triton.jit
def _topk6_nobias_renorm_kernel(x, w_out, i_out, tei_out,
                                n_tokens:tl.constexpr, n_experts:tl.constexpr,
                                scale:tl.constexpr, BLOCK:tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    choose = tl.load(x + row * n_experts + offs).to(tl.float32)
    big = tl.full((BLOCK,), 2147483647, tl.int32)

    v0 = tl.max(choose, axis=0)
    i0 = tl.min(tl.where(choose == v0, offs, big), axis=0)
    w0 = tl.sqrt(tl.where(v0 > 20.0, v0, tl.log(1.0 + tl.exp(v0))))
    choose = tl.where(offs == i0, -float("inf"), choose)

    v1 = tl.max(choose, axis=0)
    i1 = tl.min(tl.where(choose == v1, offs, big), axis=0)
    w1 = tl.sqrt(tl.where(v1 > 20.0, v1, tl.log(1.0 + tl.exp(v1))))
    choose = tl.where(offs == i1, -float("inf"), choose)

    v2 = tl.max(choose, axis=0)
    i2 = tl.min(tl.where(choose == v2, offs, big), axis=0)
    w2 = tl.sqrt(tl.where(v2 > 20.0, v2, tl.log(1.0 + tl.exp(v2))))
    choose = tl.where(offs == i2, -float("inf"), choose)

    v3 = tl.max(choose, axis=0)
    i3 = tl.min(tl.where(choose == v3, offs, big), axis=0)
    w3 = tl.sqrt(tl.where(v3 > 20.0, v3, tl.log(1.0 + tl.exp(v3))))
    choose = tl.where(offs == i3, -float("inf"), choose)

    v4 = tl.max(choose, axis=0)
    i4 = tl.min(tl.where(choose == v4, offs, big), axis=0)
    w4 = tl.sqrt(tl.where(v4 > 20.0, v4, tl.log(1.0 + tl.exp(v4))))
    choose = tl.where(offs == i4, -float("inf"), choose)

    v5 = tl.max(choose, axis=0)
    i5 = tl.min(tl.where(choose == v5, offs, big), axis=0)
    w5 = tl.sqrt(tl.where(v5 > 20.0, v5, tl.log(1.0 + tl.exp(v5))))

    inv = scale / tl.maximum(w0 + w1 + w2 + w3 + w4 + w5, 1.0e-20)
    base = row * 6
    tl.store(w_out + base + 0, w0 * inv)
    tl.store(w_out + base + 1, w1 * inv)
    tl.store(w_out + base + 2, w2 * inv)
    tl.store(w_out + base + 3, w3 * inv)
    tl.store(w_out + base + 4, w4 * inv)
    tl.store(w_out + base + 5, w5 * inv)
    tl.store(i_out + base + 0, i0.to(tl.int32))
    tl.store(i_out + base + 1, i1.to(tl.int32))
    tl.store(i_out + base + 2, i2.to(tl.int32))
    tl.store(i_out + base + 3, i3.to(tl.int32))
    tl.store(i_out + base + 4, i4.to(tl.int32))
    tl.store(i_out + base + 5, i5.to(tl.int32))
    tl.store(tei_out + base + 0, base + 0)
    tl.store(tei_out + base + 1, base + 1)
    tl.store(tei_out + base + 2, base + 2)
    tl.store(tei_out + base + 3, base + 3)
    tl.store(tei_out + base + 4, base + 4)
    tl.store(tei_out + base + 5, base + 5)




@triton.jit
def _topk6_softplus_renorm_kernel(x, bias, w_out, i_out, tei_out,
                                  n_tokens:tl.constexpr, n_experts:tl.constexpr,
                                  scale:tl.constexpr, BLOCK:tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    xv = tl.load(x + row * n_experts + offs).to(tl.float32)
    sp = tl.where(xv > 20.0, xv, tl.log(1.0 + tl.exp(xv)))
    orig = tl.sqrt(sp)
    bv = tl.load(bias + offs).to(tl.float32)
    choose = orig + bv
    big = tl.full((BLOCK,), 2147483647, tl.int32)

    mv0 = tl.max(choose, axis=0)
    i0 = tl.min(tl.where(choose == mv0, offs, big), axis=0)
    w0 = mv0 - tl.load(bias + i0).to(tl.float32)
    choose = tl.where(offs == i0, -float("inf"), choose)

    mv1 = tl.max(choose, axis=0)
    i1 = tl.min(tl.where(choose == mv1, offs, big), axis=0)
    w1 = mv1 - tl.load(bias + i1).to(tl.float32)
    choose = tl.where(offs == i1, -float("inf"), choose)

    mv2 = tl.max(choose, axis=0)
    i2 = tl.min(tl.where(choose == mv2, offs, big), axis=0)
    w2 = mv2 - tl.load(bias + i2).to(tl.float32)
    choose = tl.where(offs == i2, -float("inf"), choose)

    mv3 = tl.max(choose, axis=0)
    i3 = tl.min(tl.where(choose == mv3, offs, big), axis=0)
    w3 = mv3 - tl.load(bias + i3).to(tl.float32)
    choose = tl.where(offs == i3, -float("inf"), choose)

    mv4 = tl.max(choose, axis=0)
    i4 = tl.min(tl.where(choose == mv4, offs, big), axis=0)
    w4 = mv4 - tl.load(bias + i4).to(tl.float32)
    choose = tl.where(offs == i4, -float("inf"), choose)

    mv5 = tl.max(choose, axis=0)
    i5 = tl.min(tl.where(choose == mv5, offs, big), axis=0)
    w5 = mv5 - tl.load(bias + i5).to(tl.float32)

    inv = scale / tl.maximum(w0 + w1 + w2 + w3 + w4 + w5, 1.0e-20)
    base = row * 6
    tl.store(w_out + base + 0, w0 * inv)
    tl.store(w_out + base + 1, w1 * inv)
    tl.store(w_out + base + 2, w2 * inv)
    tl.store(w_out + base + 3, w3 * inv)
    tl.store(w_out + base + 4, w4 * inv)
    tl.store(w_out + base + 5, w5 * inv)
    tl.store(i_out + base + 0, i0.to(tl.int32))
    tl.store(i_out + base + 1, i1.to(tl.int32))
    tl.store(i_out + base + 2, i2.to(tl.int32))
    tl.store(i_out + base + 3, i3.to(tl.int32))
    tl.store(i_out + base + 4, i4.to(tl.int32))
    tl.store(i_out + base + 5, i5.to(tl.int32))
    tl.store(tei_out + base + 0, base + 0)
    tl.store(tei_out + base + 1, base + 1)
    tl.store(tei_out + base + 2, base + 2)
    tl.store(tei_out + base + 3, base + 3)
    tl.store(tei_out + base + 4, base + 4)
    tl.store(tei_out + base + 5, base + 5)


@triton.jit
def _topk_softplus_norenorm_kernel(x, bias, w_out, i_out, tei_out,
                                   n_tokens:tl.constexpr, n_experts:tl.constexpr,
                                   topk:tl.constexpr, scale:tl.constexpr,
                                   BLOCK:tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    xv = tl.load(x + row * n_experts + offs).to(tl.float32)
    sp = tl.where(xv > 20.0, xv, tl.log(1.0 + tl.exp(xv)))
    orig = tl.sqrt(sp)
    bv = tl.load(bias + offs).to(tl.float32)
    choose = orig + bv

    big = tl.full((BLOCK,), 2147483647, tl.int32)
    for k in range(0, topk):
        mv = tl.max(choose, axis=0)
        cand = tl.where(choose == mv, offs, big)
        idx = tl.min(cand, axis=0)
        ww = mv - tl.load(bias + idx).to(tl.float32)
        if scale != 1.0:
            ww = ww * scale
        tl.store(w_out + row * topk + k, ww)
        tl.store(i_out + row * topk + k, idx.to(tl.int32))
        tl.store(tei_out + row * topk + k, row * topk + k)
        choose = tl.where(offs == idx, -float("inf"), choose)


@triton.jit
def _topk_nobias_kernel(x, w_out, i_out, tei_out,
                        n_tokens:tl.constexpr, n_experts:tl.constexpr,
                        topk:tl.constexpr, renorm:tl.constexpr,
                        scale:tl.constexpr, BLOCK:tl.constexpr,
                        BLOCKK:tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    ks = tl.arange(0, BLOCKK)
    kmask = ks < topk
    xv = tl.load(x + row * n_experts + offs).to(tl.float32)
    choose = xv

    denom = tl.full((), 0.0, tl.float32)
    out_w = tl.full((BLOCKK,), 0.0, tl.float32)
    out_i = tl.full((BLOCKK,), 0, tl.int32)
    big = tl.full((BLOCK,), 2147483647, tl.int32)
    for k in range(0, topk):
        mv = tl.max(choose, axis=0)
        cand = tl.where(choose == mv, offs, big)
        idx = tl.min(cand, axis=0)
        sp = tl.where(mv > 20.0, mv, tl.log(1.0 + tl.exp(mv)))
        ww = tl.sqrt(sp)
        out_w = tl.where(ks == k, ww, out_w)
        out_i = tl.where(ks == k, idx.to(tl.int32), out_i)
        if renorm:
            denom += ww
        choose = tl.where(offs == idx, -float("inf"), choose)

    if renorm:
        out_w = out_w / tl.maximum(denom, 1.0e-20)
    if scale != 1.0:
        out_w = out_w * scale
    tl.store(w_out + row * topk + ks, out_w, mask=kmask)
    tl.store(i_out + row * topk + ks, out_i, mask=kmask)
    tl.store(tei_out + row * topk + ks, row * topk + ks, mask=kmask)


@triton.jit
def _topk_softplus_kernel(x, bias, w_out, i_out, tei_out,
                          n_tokens:tl.constexpr, n_experts:tl.constexpr,
                          topk:tl.constexpr, renorm:tl.constexpr,
                          scale:tl.constexpr, BLOCK:tl.constexpr,
                          BLOCKK:tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    ks = tl.arange(0, BLOCKK)
    kmask = ks < topk
    xv = tl.load(x + row * n_experts + offs).to(tl.float32)
    sp = tl.where(xv > 20.0, xv, tl.log(1.0 + tl.exp(xv)))
    orig = tl.sqrt(sp)
    bv = tl.load(bias + offs).to(tl.float32)
    choose = orig + bv

    denom = tl.full((), 0.0, tl.float32)
    out_w = tl.full((BLOCKK,), 0.0, tl.float32)
    out_i = tl.full((BLOCKK,), 0, tl.int32)
    big = tl.full((BLOCK,), 2147483647, tl.int32)
    for k in range(0, topk):
        mv = tl.max(choose, axis=0)
        cand = tl.where(choose == mv, offs, big)
        idx = tl.min(cand, axis=0)
        ww = mv - tl.load(bias + idx).to(tl.float32)
        out_w = tl.where(ks == k, ww, out_w)
        out_i = tl.where(ks == k, idx.to(tl.int32), out_i)
        if renorm:
            denom += ww
        choose = tl.where(offs == idx, -float("inf"), choose)

    if renorm:
        out_w = out_w / tl.maximum(denom, 1.0e-20)
    if scale != 1.0:
        out_w = out_w * scale
    tl.store(w_out + row * topk + ks, out_w, mask=kmask)
    tl.store(i_out + row * topk + ks, out_i, mask=kmask)
    tl.store(tei_out + row * topk + ks, row * topk + ks, mask=kmask)


@triton.jit
def _hash_softplus_kernel(x, input_ids, tid2eid, w_out, i_out, tei_out,
                          n_tokens:tl.constexpr, n_experts:tl.constexpr,
                          topk:tl.constexpr, renorm:tl.constexpr,
                          scale:tl.constexpr, BLOCKK:tl.constexpr):
    row = tl.program_id(0)
    ks = tl.arange(0, BLOCKK)
    kmask = ks < topk
    tid = tl.load(input_ids + row).to(tl.int64)
    ids = tl.load(tid2eid + tid * topk + ks, mask=kmask, other=0).to(tl.int32)
    xv = tl.load(x + row * n_experts + ids, mask=kmask, other=-float("inf")).to(tl.float32)
    sp = tl.where(xv > 20.0, xv, tl.log(1.0 + tl.exp(xv)))
    ww = tl.sqrt(sp)
    if renorm:
        ww = ww / tl.maximum(tl.sum(ww, axis=0), 1.0e-20)
    if scale != 1.0:
        ww = ww * scale
    tl.store(w_out + row * topk + ks, ww, mask=kmask)
    tl.store(i_out + row * topk + ks, ids, mask=kmask)
    tl.store(tei_out + row * topk + ks, row * topk + ks, mask=kmask)


def topk_softplus_sqrt(gating_output, topk, renormalize, routed_scaling_factor,
                       correction_bias=None, input_ids=None, tid2eid=None):
    n_tokens = gating_output.shape[0]
    n_experts = gating_output.shape[1]
    w = torch.empty((n_tokens, topk), device=gating_output.device, dtype=torch.float32)
    idx = torch.empty((n_tokens, topk), device=gating_output.device, dtype=torch.int32)
    tei = torch.empty((n_tokens, topk), device=gating_output.device, dtype=torch.int32)
    if n_tokens == 0:
        return w, idx, tei
    if tid2eid is not None and input_ids is not None:
        _hash_softplus_kernel[(n_tokens,)](
            gating_output, input_ids, tid2eid, w, idx, tei,
            n_tokens, n_experts, topk, bool(renormalize), float(routed_scaling_factor),
            BLOCKK=triton.next_power_of_2(topk),
            num_warps=1,
            num_stages=1,
        )
    elif correction_bias is not None and renormalize and topk == 6:
        block = 256 if n_experts <= 256 else 512
        if n_tokens >= 4096 and n_experts <= 256:
            _topk6_softplus_renorm_bm2_kernel[(triton.cdiv(n_tokens, 32),)](
                gating_output, correction_bias, w, idx, tei,
                n_tokens, n_experts, float(routed_scaling_factor),
                BLOCK=block, BM=32,
                num_warps=8,
                num_stages=1,
            )
        elif n_tokens >= 1024 and n_experts <= 256:
            _topk6_softplus_renorm_bm2_kernel[(triton.cdiv(n_tokens, 8),)](
                gating_output, correction_bias, w, idx, tei,
                n_tokens, n_experts, float(routed_scaling_factor),
                BLOCK=block, BM=8,
                num_warps=8,
                num_stages=1,
            )
        elif n_tokens >= 128 and n_experts <= 256:
            _topk6_softplus_renorm_bm2_kernel[(triton.cdiv(n_tokens, 4),)](
                gating_output, correction_bias, w, idx, tei,
                n_tokens, n_experts, float(routed_scaling_factor),
                BLOCK=block, BM=4,
                num_warps=8,
                num_stages=1,
            )
        else:
            _topk6_softplus_renorm_kernel[(n_tokens,)](
                gating_output, correction_bias, w, idx, tei,
                n_tokens, n_experts, float(routed_scaling_factor),
                BLOCK=block,
                num_warps=8 if n_tokens <= 32 else 4,
                num_stages=1,
            )
    elif correction_bias is not None and not renormalize:
        block = 256 if n_experts <= 256 else 512
        _topk_softplus_norenorm_kernel[(n_tokens,)](
            gating_output, correction_bias, w, idx, tei,
            n_tokens, n_experts, topk, float(routed_scaling_factor),
            BLOCK=block,
            num_warps=4 if n_experts <= 256 else 8,
            num_stages=1,
        )
    elif correction_bias is None and renormalize and topk == 6:
        block = 256 if n_experts <= 256 else 512
        _topk6_nobias_renorm_kernel[(n_tokens,)](
            gating_output, w, idx, tei,
            n_tokens, n_experts, float(routed_scaling_factor),
            BLOCK=block,
            num_warps=4,
            num_stages=1,
        )
    elif correction_bias is None:
        block = 256 if n_experts <= 256 else 512
        _topk_nobias_kernel[(n_tokens,)](
            gating_output, w, idx, tei,
            n_tokens, n_experts, topk, bool(renormalize), float(routed_scaling_factor),
            BLOCK=block, BLOCKK=triton.next_power_of_2(topk),
            num_warps=4 if n_experts <= 256 else 8,
            num_stages=1,
        )
    else:
        block = 256 if n_experts <= 256 else 512
        _topk_softplus_kernel[(n_tokens,)](
            gating_output, correction_bias, w, idx, tei,
            n_tokens, n_experts, topk, bool(renormalize), float(routed_scaling_factor),
            BLOCK=block, BLOCKK=triton.next_power_of_2(topk),
            num_warps=4 if n_experts <= 256 else 8,
            num_stages=1,
        )
    return w, idx, tei
