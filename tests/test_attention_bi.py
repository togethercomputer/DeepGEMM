"""
Batch invariance and determinism tests for DeepGEMM attention kernels.
"""

import torch
import random
import deep_gemm
from deep_gemm.testing import calc_diff, get_arch_major
from deep_gemm.utils import (
    per_token_cast_to_fp8, per_token_cast_to_fp4,
    per_custom_dims_cast_to_fp8, cast_back_from_fp4, ceil_div,
)

from generators import (
    get_ue8m0_usage, get_kernel_types, generate_normal, MajorTypeAB,
)


def check_determinism(run_fn, num_runs=5):
    results = [run_fn() for _ in range(num_runs)]
    all_match = True
    for i, r in enumerate(results[1:], 1):
        if not torch.equal(results[0], r):
            diff = (results[0].float() - r.float()).abs()
            print(f"    run 0 vs {i}: diff={diff.max().item():.6e}, "
                  f"mismatched={(results[0] != r).sum().item()}/{r.numel()}")
            all_match = False
    return all_match


# ─── skip_head_mid ─────────────────────────────────────────────────────────

def apply_skip_head_mid(d, head_splits):
    left, mid, right = head_splits
    m, n = d.shape
    num_heads = n // (left + right)
    d = d.view(m, num_heads, -1)
    d_left = d[:, :, :left]
    d_right = d[:, :, -right:]
    d_mid = torch.zeros((m, num_heads, mid), dtype=d.dtype, device=d.device)
    return torch.cat([d_left, d_mid, d_right], dim=2).view(m, -1)


def test_skip_head_mid():
    print("=== skip_head_mid ===")
    head_splits = (128, 64, 128)
    n, k = 32768, 512

    for kernel_type in get_kernel_types(torch.float8_e4m3fn):
        use_ue8m0 = get_ue8m0_usage(kernel_type)
        disable_ue8m0_cast = not use_ue8m0

        # Determinism
        a, b, _, d, _ = generate_normal(128, n, k, MajorTypeAB.KMajor, MajorTypeAB.KMajor,
                                         False, torch.bfloat16, kernel_type, use_ue8m0=use_ue8m0)
        def run_det():
            d_copy = apply_skip_head_mid(d.clone(), head_splits)
            deep_gemm.fp8_gemm_nt_skip_head_mid(a, b, d_copy, head_splits, disable_ue8m0_cast=disable_ue8m0_cast)
            return d_copy
        ok = check_determinism(run_det, 3)
        print(f"  Determinism (n={n},k={k}): {'PASS' if ok else 'FAIL'}")

        # Batch invariance: M=128 vs M=1
        a128, b, _, d128, _ = generate_normal(128, n, k, MajorTypeAB.KMajor, MajorTypeAB.KMajor,
                                               False, torch.bfloat16, kernel_type, use_ue8m0=use_ue8m0)
        d128 = apply_skip_head_mid(d128, head_splits)
        deep_gemm.fp8_gemm_nt_skip_head_mid(a128, b, d128, head_splits, disable_ue8m0_cast=disable_ue8m0_cast)

        a1, _, _, d1, _ = generate_normal(1, n, k, MajorTypeAB.KMajor, MajorTypeAB.KMajor,
                                           False, torch.bfloat16, kernel_type, use_ue8m0=use_ue8m0)
        a1[0][:1].copy_(a128[0][:1])
        a1[1][:1].copy_(a128[1][:1])
        d1 = apply_skip_head_mid(d1, head_splits)
        deep_gemm.fp8_gemm_nt_skip_head_mid(a1, b, d1, head_splits, disable_ue8m0_cast=disable_ue8m0_cast)

        match = torch.equal(d1[0], d128[0])
        if not match:
            diff = (d1[0].float() - d128[0].float()).abs()
            print(f"  Batch invariance: FAIL diff={diff.max().item():.6e}")
        else:
            print(f"  Batch invariance: PASS")
        break  # one kernel_type is enough
    print()


# ─── mqa_logits ────────────────────────────────────────────────────────────

def test_mqa_logits():
    print("=== mqa_logits ===")
    is_fp4 = get_arch_major() == 10
    seq_len, seq_len_kv = 2048, 4096
    num_heads, head_dim = 64, 128

    q = torch.randn(seq_len, num_heads, head_dim, device='cuda', dtype=torch.bfloat16)
    kv = torch.randn(seq_len_kv, head_dim, device='cuda', dtype=torch.bfloat16)
    weights = torch.randn(seq_len, num_heads, device='cuda', dtype=torch.float32)
    ks = torch.zeros(seq_len, dtype=torch.int, device='cuda')
    ke = torch.arange(seq_len, dtype=torch.int, device='cuda') + (seq_len_kv - seq_len)

    if is_fp4:
        q_fp4 = per_token_cast_to_fp4(q.view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
        q_in = (q_fp4[0].view(seq_len, num_heads, head_dim // 2), q_fp4[1].view(seq_len, num_heads))
        kv_fp4 = per_token_cast_to_fp4(kv.view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
        kv_in = (kv_fp4[0].view(seq_len_kv, head_dim // 2), kv_fp4[1].view(seq_len_kv))
    else:
        q_in = q.to(torch.float8_e4m3fn), None
        kv_in = per_custom_dims_cast_to_fp8(kv, (0,), False)

    kwargs = dict(q=q_in, kv=kv_in, weights=weights,
                  cu_seq_len_k_start=ks, cu_seq_len_k_end=ke,
                  clean_logits=False, max_seqlen_k=0, logits_dtype=torch.float)

    # Determinism
    def run_det():
        return deep_gemm.fp8_fp4_mqa_logits(**kwargs).clone()
    ok = check_determinism(run_det, 3)
    print(f"  Determinism: {'PASS' if ok else 'FAIL'}")

    # Batch invariance: compare token 0's logits when computed with
    # seq_len=2048 vs seq_len=512. Token 0 must have IDENTICAL ks/ke
    # in both runs (same KV range to attend to).
    small_seq = 512

    # Use fixed ks/ke for ALL tokens (same KV range regardless of position)
    # so token 0 sees the same range in both batch sizes
    fixed_ke_val = 2048  # all tokens attend to KV[0:2048]
    ks_full = torch.zeros(seq_len, dtype=torch.int, device='cuda')
    ke_full = torch.full((seq_len,), fixed_ke_val, dtype=torch.int, device='cuda')
    ks_small = torch.zeros(small_seq, dtype=torch.int, device='cuda')
    ke_small = torch.full((small_seq,), fixed_ke_val, dtype=torch.int, device='cuda')

    # Same query data for token 0 in both
    q_small = torch.randn(small_seq, num_heads, head_dim, device='cuda', dtype=torch.bfloat16)
    q_small[0] = q[0]  # same token 0
    w_full = torch.randn(seq_len, num_heads, device='cuda', dtype=torch.float32)
    w_small = torch.randn(small_seq, num_heads, device='cuda', dtype=torch.float32)
    w_small[0] = w_full[0]  # same weights for token 0

    if is_fp4:
        q_full_fp4 = per_token_cast_to_fp4(q[:seq_len].view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
        q_full_in = (q_full_fp4[0].view(seq_len, num_heads, head_dim // 2), q_full_fp4[1].view(seq_len, num_heads))
        q_sm_fp4 = per_token_cast_to_fp4(q_small.view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
        q_sm_in = (q_sm_fp4[0].view(small_seq, num_heads, head_dim // 2), q_sm_fp4[1].view(small_seq, num_heads))
    else:
        q_full_in = q[:seq_len].to(torch.float8_e4m3fn), None
        q_sm_in = q_small.to(torch.float8_e4m3fn), None

    kwargs_full_bi = dict(q=q_full_in, kv=kv_in, weights=w_full,
                          cu_seq_len_k_start=ks_full, cu_seq_len_k_end=ke_full,
                          clean_logits=False, max_seqlen_k=0, logits_dtype=torch.float)
    kwargs_small_bi = dict(q=q_sm_in, kv=kv_in, weights=w_small,
                           cu_seq_len_k_start=ks_small, cu_seq_len_k_end=ke_small,
                           clean_logits=False, max_seqlen_k=0, logits_dtype=torch.float)

    logits_full = deep_gemm.fp8_fp4_mqa_logits(**kwargs_full_bi)
    logits_small = deep_gemm.fp8_fp4_mqa_logits(**kwargs_small_bi)

    # Compare token 0's logits up to fixed_ke_val
    match = torch.equal(logits_full[0, :fixed_ke_val], logits_small[0, :fixed_ke_val])
    if not match:
        diff = (logits_full[0, :fixed_ke_val].float() - logits_small[0, :fixed_ke_val].float()).abs()
        print(f"  Batch invariance: FAIL diff_max={diff.max().item():.6e}, "
              f"mismatched={diff.count_nonzero().item()}/{fixed_ke_val}")
    else:
        print(f"  Batch invariance: PASS")
    print()


# ─── paged_mqa_logits ─────────────────────────────────────────────────────

def test_paged_mqa_logits():
    print("=== paged_mqa_logits ===")
    is_fp4 = get_arch_major() == 10
    block_kv = 64 if get_arch_major() == 10 else 64
    num_heads, head_dim = 64, 128
    max_model_len = 16384

    # Shared KV cache
    num_total_blocks = 2048
    kv_cache_bf16 = torch.randn(num_total_blocks, block_kv, 1, head_dim, device='cuda', dtype=torch.bfloat16)

    if is_fp4:
        kv_scaled, sf = per_token_cast_to_fp4(kv_cache_bf16.view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
        kv_fp = torch.empty(num_total_blocks, block_kv * (head_dim // 2 + 4), device='cuda', dtype=torch.uint8)
        kv_fp[:, :block_kv * head_dim // 2] = kv_scaled.view(num_total_blocks, block_kv * head_dim // 2).view(torch.uint8)
        kv_fp[:, block_kv * head_dim // 2:] = sf.view(num_total_blocks, block_kv).view(torch.uint8)
        kv_in = kv_fp.view(num_total_blocks, block_kv, 1, head_dim // 2 + 4)
    else:
        amax = kv_cache_bf16.abs().float().amax(dim=3, keepdim=True).clamp(1e-4)
        sf = amax / 448.0
        kv_fp8 = (kv_cache_bf16 * (1.0 / sf)).to(torch.float8_e4m3fn)
        kv_fp = torch.empty(num_total_blocks, block_kv * (head_dim + 4), device='cuda', dtype=torch.uint8)
        kv_fp[:, :block_kv * head_dim] = kv_fp8.view(num_total_blocks, block_kv * head_dim).view(torch.uint8)
        kv_fp[:, block_kv * head_dim:] = sf.view(num_total_blocks, block_kv).view(torch.uint8)
        kv_in = kv_fp.view(num_total_blocks, block_kv, 1, head_dim + 4)

    # Create batch=16 and batch=1 with same token 0
    batch_full = 16
    q_full = torch.randn(batch_full, 1, num_heads, head_dim, device='cuda', dtype=torch.bfloat16)
    weights_full = torch.randn(batch_full, num_heads, device='cuda', dtype=torch.float)
    context_lens_full = torch.randint(1000, 2000, (batch_full,), device='cuda', dtype=torch.int)
    num_blocks_per = ceil_div(context_lens_full, block_kv)
    block_table_full = torch.empty(batch_full, num_blocks_per.max().item(), device='cuda', dtype=torch.int)
    pool = torch.randperm(num_total_blocks, device='cuda', dtype=torch.int)
    offset = 0
    for i, nb in enumerate(num_blocks_per.tolist()):
        block_table_full[i, :nb] = pool[offset:offset + nb]
        offset += nb

    if is_fp4:
        q_fp4 = per_token_cast_to_fp4(q_full.view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
        q_full_in = (q_fp4[0].view(batch_full, 1, num_heads, head_dim // 2), q_fp4[1].view(batch_full, 1, num_heads))
    else:
        q_full_in = q_full.to(torch.float8_e4m3fn), None

    meta_full = deep_gemm.get_paged_mqa_logits_metadata(context_lens_full.view(-1, 1), block_kv, deep_gemm.get_num_sms())
    kwargs_full = dict(q=q_full_in, kv_cache=kv_in, weights=weights_full,
                       context_lens=context_lens_full.view(-1, 1), block_table=block_table_full,
                       schedule_meta=meta_full, max_context_len=max_model_len,
                       clean_logits=False, logits_dtype=torch.float)

    # Determinism
    def run_det():
        return deep_gemm.fp8_fp4_paged_mqa_logits(**kwargs_full).clone()
    ok = check_determinism(run_det, 3)
    print(f"  Determinism (batch={batch_full}): {'PASS' if ok else 'FAIL'}")

    # Batch invariance: batch=16 vs batch=1 (same token 0)
    logits_full = deep_gemm.fp8_fp4_paged_mqa_logits(**kwargs_full)

    q_single = q_full[0:1]
    weights_single = weights_full[0:1]
    context_lens_single = context_lens_full[0:1]
    block_table_single = block_table_full[0:1]

    if is_fp4:
        q_s_fp4 = per_token_cast_to_fp4(q_single.view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
        q_single_in = (q_s_fp4[0].view(1, 1, num_heads, head_dim // 2), q_s_fp4[1].view(1, 1, num_heads))
    else:
        q_single_in = q_single.to(torch.float8_e4m3fn), None

    meta_single = deep_gemm.get_paged_mqa_logits_metadata(context_lens_single.view(-1, 1), block_kv, deep_gemm.get_num_sms())
    kwargs_single = dict(q=q_single_in, kv_cache=kv_in, weights=weights_single,
                         context_lens=context_lens_single.view(-1, 1), block_table=block_table_single,
                         schedule_meta=meta_single, max_context_len=max_model_len,
                         clean_logits=False, logits_dtype=torch.float)
    logits_single = deep_gemm.fp8_fp4_paged_mqa_logits(**kwargs_single)

    # Compare token 0's logits
    ctx0 = context_lens_full[0].item()
    match = torch.equal(logits_full[0, :ctx0], logits_single[0, :ctx0])
    if not match:
        diff = (logits_full[0, :ctx0].float() - logits_single[0, :ctx0].float()).abs()
        print(f"  Batch invariance: FAIL diff_max={diff.max().item():.6e}, "
              f"mismatched={diff.count_nonzero().item()}/{ctx0}")
    else:
        print(f"  Batch invariance: PASS")
    print()


# ─── HyperConnection GEMM ──────────────────────────────────────────────────

def test_hc_prenorm():
    print("=== HC prenorm GEMM (tf32_hc_prenorm_gemm) ===")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    m, n, k = 4096, 24, 7168
    a = torch.randn(m, k, dtype=torch.bfloat16, device='cuda')
    b = torch.randn(n, k, dtype=torch.float, device='cuda')

    # Determinism
    def run_det():
        d = torch.empty(m, n, dtype=torch.float, device='cuda')
        s = torch.empty(m, dtype=torch.float, device='cuda')
        deep_gemm.tf32_hc_prenorm_gemm(a, b, d, s)
        return torch.cat([d.view(-1), s])
    ok = check_determinism(run_det, 3)
    print(f"  Determinism: {'PASS' if ok else 'FAIL'}")

    # Batch invariance: M=4096 vs M=1
    d_full = torch.empty(m, n, dtype=torch.float, device='cuda')
    s_full = torch.empty(m, dtype=torch.float, device='cuda')
    deep_gemm.tf32_hc_prenorm_gemm(a, b, d_full, s_full)

    d1 = torch.empty(1, n, dtype=torch.float, device='cuda')
    s1 = torch.empty(1, dtype=torch.float, device='cuda')
    deep_gemm.tf32_hc_prenorm_gemm(a[0:1].contiguous(), b, d1, s1)

    match_d = torch.equal(d1[0], d_full[0])
    match_s = torch.equal(s1[0], s_full[0])
    if match_d and match_s:
        print(f"  Batch invariance: PASS")
    else:
        if not match_d:
            diff = (d1[0].float() - d_full[0].float()).abs()
            print(f"  Batch invariance D: FAIL diff={diff.max().item():.6e}")
        if not match_s:
            diff = (s1[0].float() - s_full[0].float()).abs()
            print(f"  Batch invariance S: FAIL diff={diff.max().item():.6e}")
    print()


# ─── Einsum ────────────────────────────────────────────────────────────────

def test_einsum():
    print("=== Einsum ===")

    # bmk,bnk->mn (used in mHC: accumulate across batch)
    print("  bmk,bnk->mn:")
    s, m, n, k = 4096, 128, 384, 128
    a = torch.randn(s, m, k, dtype=torch.bfloat16, device='cuda')
    b = torch.randn(s, n, k, dtype=torch.bfloat16, device='cuda')

    def run_bmk():
        d = torch.zeros(m, n, dtype=torch.float, device='cuda')
        deep_gemm.einsum('bmk,bnk->mn', a, b, d, c=d)
        return d
    ok = check_determinism(run_bmk, 3)
    print(f"    Determinism: {'PASS' if ok else 'FAIL'}")

    # bhr,hdr->bhd (used in mHC: per-head projection)
    print("  bhr,hdr->bhd:")
    b_size, h, r, d_size = 128, 8, 4096, 1024
    x = torch.randn(b_size, h, r, device='cuda', dtype=torch.bfloat16)
    y = torch.randn(h, d_size, r, device='cuda', dtype=torch.bfloat16)

    def run_bhr():
        z = torch.empty(b_size, h, d_size, device='cuda', dtype=torch.bfloat16)
        deep_gemm.einsum('bhr,hdr->bhd', x, y, z)
        return z
    ok = check_determinism(run_bhr, 3)
    print(f"    Determinism: {'PASS' if ok else 'FAIL'}")

    # Batch invariance for bhr,hdr->bhd: b=128 vs b=1
    z_full = run_bhr()
    x1 = x[0:1].contiguous()
    z1 = torch.empty(1, h, d_size, device='cuda', dtype=torch.bfloat16)
    deep_gemm.einsum('bhr,hdr->bhd', x1, y, z1)
    match = torch.equal(z1[0], z_full[0])
    if not match:
        diff = (z1[0].float() - z_full[0].float()).abs()
        print(f"    Batch invariance: FAIL diff={diff.max().item():.6e}")
    else:
        print(f"    Batch invariance: PASS")

    # FP8 bhr,hdr->bhd
    print("  FP8 bhr,hdr->bhd:")
    from deep_gemm.utils.math import per_block_cast_to_fp8, per_token_cast_to_fp8, ceil_div
    x_fp8 = per_token_cast_to_fp8(x.view(-1, r), use_ue8m0=True)
    x_fp8 = x_fp8[0].view(b_size, h, r), x_fp8[1].view(b_size, h, ceil_div(r, 128))
    y_fp8 = (torch.empty_like(y, dtype=torch.float8_e4m3fn),
             torch.empty(h, ceil_div(d_size, 128), ceil_div(r, 128), device='cuda', dtype=torch.float))
    for i in range(h):
        y_fp8[0][i], y_fp8[1][i] = per_block_cast_to_fp8(y[i], use_ue8m0=True)

    def run_fp8_bhr():
        z = torch.empty(b_size, h, d_size, device='cuda', dtype=torch.bfloat16)
        deep_gemm.fp8_einsum('bhr,hdr->bhd', x_fp8, y_fp8, z)
        return z
    ok = check_determinism(run_fp8_bhr, 3)
    print(f"    Determinism: {'PASS' if ok else 'FAIL'}")

    z_full = run_fp8_bhr()
    x1_fp8 = (x_fp8[0][0:1].contiguous(), x_fp8[1][0:1].contiguous())
    z1 = torch.empty(1, h, d_size, device='cuda', dtype=torch.bfloat16)
    deep_gemm.fp8_einsum('bhr,hdr->bhd', x1_fp8, y_fp8, z1)
    match = torch.equal(z1[0], z_full[0])
    if not match:
        diff = (z1[0].float() - z_full[0].float()).abs()
        print(f"    Batch invariance: FAIL diff={diff.max().item():.6e}")
    else:
        print(f"    Batch invariance: PASS")
    print()


# ─── Main ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(42)
    random.seed(42)

    print(f"DeepGEMM {deep_gemm.__version__}, SM {get_arch_major()}.0")
    print()

    for fn in [test_skip_head_mid, test_mqa_logits, test_paged_mqa_logits,
               test_hc_prenorm, test_einsum]:
        try:
            fn()
        except Exception as e:
            print(f"  CRASHED: {e}")
            import traceback
            traceback.print_exc()
            print()

    print("All tests complete.")
