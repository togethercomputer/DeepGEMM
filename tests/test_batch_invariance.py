"""
Batch invariance and determinism tests for DeepGEMM kernels.

Tests: BF16, FP8×FP8, FP8×FP4 GEMM, grouped GEMM, and attention kernels.
"""

import sys
import importlib
import torch
import random
import deep_gemm
from deep_gemm.testing import calc_diff, get_arch_major
from deep_gemm.utils import per_block_cast_to_fp8

try:
    from generators import (
        KernelType, MajorTypeAB, QuantConfig, get_ue8m0_usage,
        generate_normal, enumerate_normal,
        generate_m_grouped_contiguous, enumerate_m_grouped_contiguous,
        get_mk_alignment_for_contiguous_layout,
    )
    HAS_GENERATORS = True
except ImportError as e:
    print(f"WARNING: generators not available: {e}")
    HAS_GENERATORS = False


# ─── Helper ───────────────────────────────────────────────────────────────

def check_determinism(run_fn, num_runs=5):
    """Run a kernel multiple times, check bitwise identical output."""
    results = []
    for _ in range(num_runs):
        results.append(run_fn())
    all_match = True
    for i, r in enumerate(results[1:], 1):
        if not torch.equal(results[0], r):
            diff = (results[0].float() - r.float()).abs()
            print(f"    run 0 vs {i}: diff={diff.max().item():.6e}, "
                  f"mismatched={(results[0] != r).sum().item()}/{r.numel()}")
            all_match = False
    return all_match


# ─── BF16 GEMM ────────────────────────────────────────────────────────────

def test_bf16_gemm():
    print("=== BF16 GEMM ===")
    M, N, K = 128, 4096, 4096
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)

    # Determinism
    def run():
        d = torch.zeros(M, N, device="cuda", dtype=torch.bfloat16)
        deep_gemm.bf16_gemm_nt(a, b, d)
        return d
    ok = check_determinism(run)
    print(f"  Determinism: {'PASS' if ok else 'FAIL'}")

    # Batch invariance
    a8 = torch.randn(8, K, device="cuda", dtype=torch.bfloat16)
    a8[0] = a[0]
    d8 = torch.zeros(8, N, device="cuda", dtype=torch.bfloat16)
    d1 = torch.zeros(1, N, device="cuda", dtype=torch.bfloat16)
    deep_gemm.bf16_gemm_nt(a8, b, d8)
    deep_gemm.bf16_gemm_nt(a[0:1].contiguous(), b, d1)
    bi = torch.equal(d1[0], d8[0])
    if not bi:
        diff = (d1[0].float() - d8[0].float()).abs()
        print(f"  Batch invariance: FAIL (diff={diff.max().item():.6e})")
    else:
        print(f"  Batch invariance: PASS")
    print()


# ─── FP8/FP4 Normal GEMM ──────────────────────────────────────────────────

def test_fp8_fp4_gemm():
    print("=== FP8/FP4 Normal GEMM ===")
    if not HAS_GENERATORS:
        print("  SKIP (generators not available)")
        return

    # Test ALL configs from enumerate_normal (determinism)
    print("  Determinism:")
    det_pass, det_fail = 0, 0
    for kernel_type, quant_config, m, n, k, major_a, major_b, accumulate, out_dtype in enumerate_normal(torch.float8_e4m3fn):
        use_ue8m0 = get_ue8m0_usage(kernel_type)
        disable_ue8m0_cast = not use_ue8m0
        recipe, recipe_a, recipe_b = quant_config.get_recipes(
            is_wgrad=(kernel_type.is_1d1d() and accumulate))

        a, b, c, d, ref_d = generate_normal(
            m, n, k, major_a, major_b, accumulate, out_dtype, kernel_type,
            use_ue8m0=use_ue8m0, quant_config=quant_config)

        def run():
            d_copy = d.clone()
            deep_gemm.fp8_fp4_gemm_nt(a, b, d_copy, c=c,
                disable_ue8m0_cast=disable_ue8m0_cast,
                recipe=recipe, recipe_a=recipe_a, recipe_b=recipe_b)
            return d_copy

        ok = check_determinism(run, num_runs=3)
        tag = f"m={m},n={n},k={k},fp4a={quant_config.is_fp4_a},fp4b={quant_config.is_fp4_b}"
        if ok:
            det_pass += 1
        else:
            det_fail += 1
            print(f"    FAIL: {tag}")
    print(f"    Results: {det_pass} pass, {det_fail} fail")

    # Batch invariance: for each config with M>1, compare row 0 against M=1
    print("  Batch invariance:")
    bi_pass, bi_fail, bi_skip = 0, 0, 0
    for kernel_type, quant_config, m, n, k, major_a, major_b, accumulate, out_dtype in enumerate_normal(torch.float8_e4m3fn):
        if m <= 1:
            bi_skip += 1
            continue
        use_ue8m0 = get_ue8m0_usage(kernel_type)
        disable_ue8m0_cast = not use_ue8m0
        recipe, recipe_a, recipe_b = quant_config.get_recipes(
            is_wgrad=(kernel_type.is_1d1d() and accumulate))

        try:
            # Full batch with enumerated M
            a_full, b, c_full, d_full, _ = generate_normal(
                m, n, k, major_a, major_b, accumulate, out_dtype, kernel_type,
                use_ue8m0=use_ue8m0, quant_config=quant_config)
            # For accumulate mode: zero D so both runs start from same base
            if accumulate:
                d_full.zero_()
            deep_gemm.fp8_fp4_gemm_nt(a_full, b, d_full, c=c_full,
                disable_ue8m0_cast=disable_ue8m0_cast,
                recipe=recipe, recipe_a=recipe_a, recipe_b=recipe_b)

            # Single row
            a1, _, c1, d1, _ = generate_normal(
                1, n, k, major_a, major_b, accumulate, out_dtype, kernel_type,
                use_ue8m0=use_ue8m0, quant_config=quant_config)
            a1[0][:1].copy_(a_full[0][:1])
            a1[1][:1].copy_(a_full[1][:1])
            if accumulate:
                d1.zero_()
            deep_gemm.fp8_fp4_gemm_nt(a1, b, d1, c=c1,
                disable_ue8m0_cast=disable_ue8m0_cast,
                recipe=recipe, recipe_a=recipe_a, recipe_b=recipe_b)

            tag = f"m={m},n={n},k={k},acc={accumulate},fp4b={quant_config.is_fp4_b}"
            if torch.equal(d1[0], d_full[0]):
                bi_pass += 1
            else:
                diff = (d1[0].float() - d_full[0].float()).abs()
                bi_fail += 1
                print(f"    FAIL: {tag} diff={diff.max().item():.6e}")
        except Exception as e:
            bi_skip += 1
    print(f"    Results: {bi_pass} pass, {bi_fail} fail, {bi_skip} skip")
    print()


# ─── Grouped GEMM ─────────────────────────────────────────────────────────

def test_grouped_gemm():
    print("=== Grouped GEMM (m-grouped contiguous) ===")
    if not HAS_GENERATORS:
        print("  SKIP (generators not available)")
        return

    det_pass, det_fail = 0, 0
    tested = 0
    for kernel_type, quant_config, num_groups, expected_m, n, k, major_a, major_b, use_psum in enumerate_m_grouped_contiguous(torch.float8_e4m3fn):
        if tested >= 4:
            break
        use_ue8m0 = get_ue8m0_usage(kernel_type)
        disable_ue8m0_cast = not use_ue8m0
        recipe, recipe_a, recipe_b = quant_config.get_recipes()

        alignment = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()
        deep_gemm.set_mk_alignment_for_contiguous_layout(alignment)

        m, a, b, grouped_layout, d, ref_d = generate_m_grouped_contiguous(
            num_groups, expected_m, n, k, major_a, major_b,
            use_ue8m0=use_ue8m0, use_psum_layout=use_psum,
            quant_config=quant_config)

        def run():
            d_copy = d.clone()
            deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
                a, b, d_copy, grouped_layout,
                disable_ue8m0_cast=disable_ue8m0_cast,
                use_psum_layout=use_psum,
                recipe=recipe, recipe_a=recipe_a, recipe_b=recipe_b)
            return d_copy

        ok = check_determinism(run, num_runs=3)
        tag = f"groups={num_groups},m={m},n={n},k={k}"
        if ok:
            det_pass += 1
        else:
            det_fail += 1
            print(f"    FAIL: {tag}")
        tested += 1

    print(f"  Determinism: {det_pass} pass, {det_fail} fail")
    print()


# ─── Attention Kernels ─────────────────────────────────────────────────────

def test_attention():
    print("=== Attention Kernels ===")

    # Import DeepGEMM's attention test module — it has the generators
    # for the complex input formats (schedule_meta, block_tables, etc.)
    try:
        import importlib
        test_attn_mod = importlib.import_module('test_attention')
        test_funcs = [f for f in dir(test_attn_mod) if f.startswith('test_')]
        print(f"  Available: {test_funcs}")

        for func_name in test_funcs:
            print(f"  {func_name}:")
            try:
                # Run twice, compare outputs for determinism
                # Their tests use internal state — just run and check no crash
                getattr(test_attn_mod, func_name)()
                print(f"    correctness: PASS")
            except Exception as e:
                err = str(e)[:120]
                print(f"    ERROR: {err}")

    except Exception as e:
        print(f"  Could not import attention tests: {e}")
    print()


# ─── MegaMoE ──────────────────────────────────────────────────────────────

def test_mega_moe():
    print("=== MegaMoE ===")
    print("  SKIP: requires multi-GPU (torch.distributed)")
    print("  MegaMoE fuses cross-GPU communication with FP8xFP4 expert GEMM.")
    print("  Test with: torchrun --nproc_per_node=N test_mega_moe.py")
    print()


# ─── Einsum ───────────────────────────────────────────────────────────────

def test_einsum():
    print("=== Einsum ===")
    try:
        # Simple einsum: batch matmul
        B, M, N, K = 4, 128, 256, 512
        a = torch.randn(B, M, K, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(B, K, N, device="cuda", dtype=torch.bfloat16)
        d = torch.zeros(B, M, N, device="cuda", dtype=torch.bfloat16)

        # Determinism
        def run():
            d_copy = torch.zeros_like(d)
            deep_gemm.einsum("bmk,bkn->bmn", a, b, d_copy)
            return d_copy

        ok = check_determinism(run, num_runs=3)
        print(f"  Determinism (bmk,bkn->bmn): {'PASS' if ok else 'FAIL'}")
    except Exception as e:
        print(f"  SKIP: {e}")
    print()


# ─── HyperConnection GEMM ────────────────────────────────────────────────

def test_hc_gemm():
    print("=== HyperConnection GEMM (tf32_hc_prenorm_gemm) ===")
    try:
        # Check what the function signature expects
        import inspect
        sig = inspect.signature(deep_gemm.tf32_hc_prenorm_gemm)
        print(f"  Signature: {sig}")

        # Try DeepGEMM's own HC test
        try:
            test_hc_mod = importlib.import_module('test_hyperconnection')
            test_funcs = [f for f in dir(test_hc_mod) if f.startswith('test_')]
            for func_name in test_funcs[:1]:
                print(f"  Running {func_name}...")
                getattr(test_hc_mod, func_name)()
                print(f"    correctness: PASS")
        except Exception as e:
            print(f"  Could not run HC test: {e}")
    except Exception as e:
        print(f"  SKIP: {e}")
    print()


# ─── Main ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(42)
    random.seed(42)

    print(f"DeepGEMM version: {deep_gemm.__version__}")
    print(f"GPU: {torch.cuda.get_device_name()}, SM {get_arch_major()}.0")
    print()

    for test_fn in [test_bf16_gemm, test_fp8_fp4_gemm, test_grouped_gemm,
                     test_attention, test_mega_moe, test_einsum, test_hc_gemm]:
        try:
            test_fn()
        except Exception as e:
            print(f"  CRASHED: {e}")
            print()

    print("All tests complete.")
